//! Ergonomic [`ModuleBuilder`] and [`FunctionBuilder`] APIs for programmatic IR construction.

use wz_target::{CallingConv, TargetSpec};

use crate::func::{
    Function, FunctionMeta, Linkage, RegionKind, StackSlot, ValueRange, Visibility,
};
use crate::ids::{BlockId, DataId, FuncId, InstId, RegionId, SlotId, ValueId};
use crate::inst::{
    AsmData, AtomicOrder, AtomicRmwOp, CallData, CallTarget, ConstData, EhAux, EhClause, FCmpPred,
    GlobalRef, ICmpPred, Inst, InstFlags, Opcode, ShuffleMask, Signature, SwitchData, TrapCode,
    ValueFlags,
};
use crate::module::{DataReloc, DataRelocKind, DataSection, Module};
use crate::types::TypeId;

/// Ergonomic builder wrapping a [`Module`].
#[derive(Debug)]
pub struct ModuleBuilder {
    module: Module,
}

impl ModuleBuilder {
    /// Creates a new builder for `target`.
    pub fn new(target: TargetSpec) -> Self {
        Self {
            module: Module::new(target),
        }
    }

    /// Borrows the underlying [`Module`].
    #[inline]
    pub fn module(&self) -> &Module {
        &self.module
    }

    /// Mutably borrows the underlying [`Module`].
    #[inline]
    pub fn module_mut(&mut self) -> &mut Module {
        &mut self.module
    }

    /// Consumes the builder and returns the completed [`Module`].
    #[inline]
    pub fn finish(self) -> Module {
        self.module
    }

    /// Declares an external function.
    pub fn declare_extern(&mut self, name: impl Into<String>, sig: Signature) -> FuncId {
        self.module.declare_extern_func(name, sig)
    }

    /// Adds a static data object and returns its [`DataId`].
    pub fn add_data(
        &mut self,
        name: impl Into<String>,
        align: u32,
        section: DataSection,
        bytes: Vec<u8>,
    ) -> DataId {
        self.module.add_data_object(name, align, section, bytes)
    }

    /// Attaches a pointer-width static relocation to an existing [`DataObject`](crate::DataObject).
    pub fn add_data_reloc(&mut self, data: DataId, offset: u32, target: GlobalRef, addend: i64) {
        self.add_data_reloc_with_kind(data, offset, target, addend, DataRelocKind::AbsPtr);
    }

    /// Attaches a static relocation with an explicit [`DataRelocKind`] to an existing
    /// [`DataObject`](crate::DataObject).
    pub fn add_data_reloc_with_kind(
        &mut self,
        data: DataId,
        offset: u32,
        target: GlobalRef,
        addend: i64,
        kind: DataRelocKind,
    ) {
        self.module.data_objects[data.index()]
            .relocs
            .push(DataReloc {
                offset,
                target,
                addend,
                kind,
            });
    }

    /// Appends a module-level `global_asm!` block.
    pub fn add_global_asm(&mut self, asm: impl Into<String>) {
        self.module.global_asm.push(asm.into());
    }

    /// Adds a function symbol alias referencing `target`.
    pub fn add_alias(
        &mut self,
        name: impl Into<String>,
        target: FuncId,
        linkage: Linkage,
        visibility: Visibility,
    ) {
        self.module.add_alias(name, target, linkage, visibility);
    }

    /// Defines a new function (creating its entry block `bb0` if desired via [`FunctionBuilder`])
    /// and returns its [`FuncId`].
    pub fn declare_function(
        &mut self,
        name: impl Into<String>,
        params: Vec<TypeId>,
        returns: Vec<TypeId>,
        calling_conv: CallingConv,
    ) -> FuncId {
        let sig = Signature::new(params, returns, calling_conv);
        self.module.define_function(name, sig, None)
    }

    /// Defines a new function from a full [`Signature`] (including ABI attributes such as
    /// `sret` / `byval` / `zext` / `sext`) with default metadata.
    pub fn declare_function_sig(&mut self, name: impl Into<String>, sig: Signature) -> FuncId {
        self.module.define_function(name, sig, None)
    }

    /// Defines a new function with explicit [`FunctionMeta`].
    pub fn declare_function_with_meta(
        &mut self,
        name: impl Into<String>,
        sig: Signature,
        meta: FunctionMeta,
    ) -> FuncId {
        self.module.define_function(name, sig, Some(meta))
    }

    /// Opens a [`FunctionBuilder`] to populate the body of defined function `id`.
    pub fn build_function(&mut self, id: FuncId) -> FunctionBuilder<'_> {
        let func = self
            .module
            .defined_func_mut(id)
            .expect("FuncId must reference a defined function");
        FunctionBuilder::new(func)
    }
}

/// Ergonomic SSA instruction builder targeting a single [`Function`].
#[derive(Debug)]
pub struct FunctionBuilder<'a> {
    func: &'a mut Function,
    cur_block: BlockId,
}

impl<'a> FunctionBuilder<'a> {
    /// Creates a builder positioned at `bb0` (if present) or `BlockId::INVALID`.
    pub fn new(func: &'a mut Function) -> Self {
        let cur_block = if func.blocks.is_empty() {
            BlockId::INVALID
        } else {
            BlockId::new(0)
        };
        Self { func, cur_block }
    }

    /// Borrows the underlying [`Function`].
    #[inline]
    pub fn func(&self) -> &Function {
        self.func
    }

    /// Mutably borrows the underlying [`Function`].
    #[inline]
    pub fn func_mut(&mut self) -> &mut Function {
        self.func
    }

    /// Returns the function's parameter [`ValueId`]s.
    #[inline]
    pub fn params(&self) -> &[ValueId] {
        &self.func.params
    }

    /// Returns parameter `idx`'s [`ValueId`].
    #[inline]
    pub fn param(&self, idx: usize) -> ValueId {
        self.func.params[idx]
    }

    /// Creates a new basic block and returns its [`BlockId`].
    pub fn create_block(&mut self) -> BlockId {
        self.func.create_block()
    }

    /// Sets the active insertion block.
    #[inline]
    pub fn switch_to_block(&mut self, bb: BlockId) {
        self.cur_block = bb;
    }

    /// Returns the currently active insertion block.
    #[inline]
    pub fn current_block(&self) -> BlockId {
        self.cur_block
    }

    /// Marks `bb` as cold.
    pub fn set_block_cold(&mut self, bb: BlockId, cold: bool) {
        self.func.blocks[bb.index()].cold = cold;
    }

    /// Associates `bb` with optional structural `region`.
    pub fn set_block_region(&mut self, bb: BlockId, region: RegionId) {
        self.func.blocks[bb.index()].region = region;
    }

    /// Allocates an unnamed stack slot with `size` bytes and `align` alignment.
    pub fn create_slot(&mut self, size: u32, align: u32) -> SlotId {
        self.func.create_slot(StackSlot::new(size, align))
    }

    /// Allocates a named stack slot.
    pub fn create_named_slot(
        &mut self,
        name: impl Into<String>,
        size: u32,
        align: u32,
        addr_taken: bool,
    ) -> SlotId {
        self.func.create_slot(StackSlot {
            size,
            align,
            addr_taken,
            name: Some(name.into()),
        })
    }

    /// Creates a structural region.
    pub fn create_region(&mut self, parent: RegionId, kind: RegionKind) -> RegionId {
        self.func.create_region(parent, kind)
    }

    /// Adds [`ValueFlags`] onto `val`.
    pub fn add_value_flags(&mut self, val: ValueId, flags: ValueFlags) {
        self.func.values[val.index()].flags = self.func.values[val.index()].flags.union(flags);
    }

    /// Attaches conditional branch weights `(true_weight, false_weight)` to `bb`.
    pub fn set_branch_weight(&mut self, bb: BlockId, true_weight: u32, false_weight: u32) {
        self.func.set_branch_weight(bb, true_weight, false_weight);
    }

    /// Attaches a known unsigned [`ValueRange`] to SSA integer value `val`.
    pub fn set_value_range(&mut self, val: ValueId, range: ValueRange) {
        self.func.set_value_range(val, range);
    }

    /// Attaches or updates dereferenceability metadata `(bytes, align)` for parameter
    /// `param_idx` (clamping `align = align.max(1)` and dropping entries when `bytes == 0`).
    pub fn set_param_deref(&mut self, param_idx: u32, bytes: u32, align: u32) {
        self.func.set_param_deref(param_idx, bytes, align);
    }

    /// Recomputes cached CFG edges and finishes building this function.
    pub fn finish(self) {
        self.func.recompute_cfg();
    }

    // -----------------------------------------------------------------------
    // Internal emission helpers
    // -----------------------------------------------------------------------

    fn emit_val(
        &mut self,
        op: Opcode,
        flags: InstFlags,
        ty: TypeId,
        val_flags: ValueFlags,
        words: &[u32],
        aux: u16,
    ) -> (InstId, ValueId) {
        let bb = self.cur_block;
        debug_assert!(bb.is_valid(), "must switch_to_block before emitting");
        let inst_id = InstId::from_usize(self.func.insts.len());
        let val_id = self.func.alloc_value(inst_id.raw(), ty, val_flags);
        let (ops_start, ops_len) = self.func.push_operands(words);
        let inst = Inst {
            op,
            flags,
            result: val_id,
            ops_start,
            ops_len,
            aux,
        };
        let actual_id = self.func.append_inst(bb, inst);
        debug_assert_eq!(actual_id, inst_id);
        (actual_id, val_id)
    }

    fn emit_void(&mut self, op: Opcode, flags: InstFlags, words: &[u32], aux: u16) -> InstId {
        let bb = self.cur_block;
        debug_assert!(bb.is_valid(), "must switch_to_block before emitting");
        let (ops_start, ops_len) = self.func.push_operands(words);
        let inst = Inst {
            op,
            flags,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux,
        };
        self.func.append_inst(bb, inst)
    }

    fn emit_const(&mut self, op: Opcode, ty: TypeId, data: ConstData) -> ValueId {
        let bb = self.cur_block;
        debug_assert!(bb.is_valid(), "must switch_to_block before emitting");
        let const_idx = self.func.aux_consts.len() as u32;
        self.func.aux_consts.push(data);
        let inst_id = InstId::from_usize(self.func.insts.len());
        let val_id = self.func.alloc_value(inst_id.raw(), ty, ValueFlags::CONST);
        let inst = Inst {
            op,
            flags: InstFlags::NONE,
            result: val_id,
            ops_start: const_idx,
            ops_len: 0,
            aux: 0,
        };
        self.func.append_inst(bb, inst);
        val_id
    }

    // -----------------------------------------------------------------------
    // Constants, Phi & Pair Extraction
    // -----------------------------------------------------------------------

    /// Emits an integer constant (`I1`..`I128`).
    pub fn const_int(&mut self, ty: TypeId, bits: u128) -> ValueId {
        let masked = match ty.int_bits() {
            Some(128) => bits,
            Some(w) => bits & ((1u128 << w) - 1),
            None => bits,
        };
        self.emit_const(Opcode::ConstInt, ty, ConstData::Int(masked))
    }

    /// Emits an IEEE-754 float constant from raw bit representation.
    pub fn const_float_bits(&mut self, ty: TypeId, bits: u128) -> ValueId {
        self.emit_const(Opcode::ConstFloat, ty, ConstData::Float(bits))
    }

    /// Emits an `F32` constant.
    pub fn const_f32(&mut self, val: f32) -> ValueId {
        self.const_float_bits(TypeId::F32, val.to_bits() as u128)
    }

    /// Emits an `F64` constant.
    pub fn const_f64(&mut self, val: f64) -> ValueId {
        self.const_float_bits(TypeId::F64, val.to_bits() as u128)
    }

    /// Emits a zero constant of type `ty`.
    pub fn const_zero(&mut self, ty: TypeId) -> ValueId {
        self.emit_val(
            Opcode::ConstZero,
            InstFlags::NONE,
            ty,
            ValueFlags::CONST,
            &[],
            0,
        )
        .1
    }

    /// Emits an `undef` value of type `ty`.
    pub fn const_undef(&mut self, ty: TypeId) -> ValueId {
        self.emit_val(
            Opcode::ConstUndef,
            InstFlags::NONE,
            ty,
            ValueFlags::NONE,
            &[],
            0,
        )
        .1
    }

    /// Emits a `poison` value of type `ty`.
    pub fn const_poison(&mut self, ty: TypeId) -> ValueId {
        self.emit_val(
            Opcode::ConstPoison,
            InstFlags::NONE,
            ty,
            ValueFlags::NONE,
            &[],
            0,
        )
        .1
    }

    /// Emits a fixed-width SIMD vector constant from raw little-endian bytes.
    pub fn const_vec(&mut self, ty: TypeId, raw_bytes: &[u8]) -> ValueId {
        let mut bytes = [0u8; 64];
        let len = raw_bytes.len().min(64);
        bytes[..len].copy_from_slice(&raw_bytes[..len]);
        self.emit_const(
            Opcode::ConstVec,
            ty,
            ConstData::Vec {
                bytes,
                len: len as u8,
            },
        )
    }

    /// Emits an explicit block-header `Phi` node with initial `(pred_bb, val)` pairs.
    pub fn phi(&mut self, ty: TypeId, incomings: &[(BlockId, ValueId)]) -> (InstId, ValueId) {
        let mut words = Vec::with_capacity(incomings.len() * 2);
        for &(bb, v) in incomings {
            words.push(bb.raw());
            words.push(v.raw());
        }
        self.emit_val(
            Opcode::Phi,
            InstFlags::NONE,
            ty,
            ValueFlags::NONE,
            &words,
            0,
        )
    }

    /// Appends an incoming `(pred_bb, val)` pair to an existing `Phi` instruction.
    pub fn add_phi_incoming(&mut self, phi_inst: InstId, pred_bb: BlockId, val: ValueId) {
        let inst = self.func.insts[phi_inst.index()];
        debug_assert_eq!(inst.op, Opcode::Phi);
        let mut words = self.func.inst_raw_operands(&inst).to_vec();
        words.push(pred_bb.raw());
        words.push(val.raw());
        let (ops_start, ops_len) = self.func.push_operands(&words);
        self.func.insts[phi_inst.index()].ops_start = ops_start;
        self.func.insts[phi_inst.index()].ops_len = ops_len;
    }

    /// Extracts element `idx` from a pair-typed SSA value (`0` or `1`) or from a
    /// `token`-typed multi-output [`Opcode::InlineAsm`] value.
    pub fn extract_result(&mut self, pair_val: ValueId, idx: u16) -> ValueId {
        let pair_ty = self
            .func
            .value_type(pair_val)
            .expect("extract_result operand must be valid");
        let res_ty = if let Some((t0, t1)) = pair_ty.pair_elements() {
            assert!(idx <= 1, "extract_result pair index {idx} out of range");
            if idx == 0 { t0 } else { t1 }
        } else if let Some((elem, count)) = pair_ty.multi_elements() {
            assert!(
                (idx as usize) < (count as usize),
                "extract_result multi index {idx} out of range (len {count})"
            );
            elem
        } else if pair_ty == TypeId::TOKEN {
            let meta = self
                .func
                .value_meta(pair_val)
                .expect("extract_result token must be valid");
            assert!(
                !meta.flags.contains(ValueFlags::IS_PARAM),
                "extract_result token cannot be a parameter"
            );
            let def_inst = self.func.insts[meta.def as usize];
            assert_eq!(
                def_inst.op,
                Opcode::InlineAsm,
                "extract_result on token requires InlineAsm producer"
            );
            let outputs = self.func.aux_asm[def_inst.aux as usize].output_types();
            *outputs
                .get(idx as usize)
                .expect("extract_result index out of range for InlineAsm outputs")
        } else {
            panic!("extract_result operand must have pair type or inline_asm token type");
        };
        self.emit_val(
            Opcode::ExtractResult,
            InstFlags::NONE,
            res_ty,
            ValueFlags::NONE,
            &[pair_val.raw()],
            idx,
        )
        .1
    }

    // -----------------------------------------------------------------------
    // CFG Terminators
    // -----------------------------------------------------------------------

    /// Emits `Jump(target)`.
    pub fn jump(&mut self, target: BlockId) -> InstId {
        self.emit_void(Opcode::Jump, InstFlags::NONE, &[target.raw()], 0)
    }

    /// Emits `Branch(cond, then_bb, else_bb)`.
    pub fn branch(&mut self, cond: ValueId, then_bb: BlockId, else_bb: BlockId) -> InstId {
        self.emit_void(
            Opcode::Branch,
            InstFlags::NONE,
            &[cond.raw(), then_bb.raw(), else_bb.raw()],
            0,
        )
    }

    /// Emits `Switch(scrutinee, default_bb, cases)`.
    pub fn switch(
        &mut self,
        scrutinee: ValueId,
        default_bb: BlockId,
        cases: Vec<(u128, BlockId)>,
    ) -> InstId {
        let aux = self.func.aux_switches.len() as u16;
        self.func.aux_switches.push(SwitchData { cases });
        self.emit_void(
            Opcode::Switch,
            InstFlags::NONE,
            &[scrutinee.raw(), default_bb.raw()],
            aux,
        )
    }

    /// Emits `Return(vals...)`.
    pub fn ret(&mut self, vals: &[ValueId]) -> InstId {
        let words: Vec<u32> = vals.iter().map(|v| v.raw()).collect();
        self.emit_void(Opcode::Return, InstFlags::NONE, &words, 0)
    }

    /// Emits `Unreachable`.
    pub fn unreachable(&mut self) -> InstId {
        self.emit_void(Opcode::Unreachable, InstFlags::NONE, &[], 0)
    }

    /// Emits `Trap(code)`.
    pub fn trap(&mut self, code: TrapCode) -> InstId {
        self.emit_void(Opcode::Trap, InstFlags::NONE, &[], code as u16)
    }

    // -----------------------------------------------------------------------
    // Calls & Exception Handling
    // -----------------------------------------------------------------------

    /// Emits a direct `Call`. Pass `ret_ty = TypeId::VOID` for void callees.
    pub fn call(
        &mut self,
        callee: FuncId,
        args: &[ValueId],
        ret_ty: TypeId,
        fixed_arg_count: Option<u16>,
        funclet: Option<ValueId>,
    ) -> Option<ValueId> {
        let aux = self.func.aux_calls.len() as u16;
        self.func.aux_calls.push(CallData {
            target: CallTarget::Direct(callee),
            fixed_arg_count,
            funclet,
        });
        let words: Vec<u32> = args.iter().map(|v| v.raw()).collect();
        if ret_ty.is_void() {
            self.emit_void(Opcode::Call, InstFlags::NONE, &words, aux);
            None
        } else {
            Some(
                self.emit_val(
                    Opcode::Call,
                    InstFlags::NONE,
                    ret_ty,
                    ValueFlags::NONE,
                    &words,
                    aux,
                )
                .1,
            )
        }
    }

    /// Emits an `IndirectCall` through `callee_ptr`.
    pub fn indirect_call(
        &mut self,
        callee_ptr: ValueId,
        sig: Signature,
        args: &[ValueId],
        fixed_arg_count: Option<u16>,
        funclet: Option<ValueId>,
    ) -> Option<ValueId> {
        let ret_ty = sig.call_result_type().unwrap_or(TypeId::VOID);
        let aux = self.func.aux_calls.len() as u16;
        self.func.aux_calls.push(CallData {
            target: CallTarget::Indirect(sig),
            fixed_arg_count,
            funclet,
        });
        let mut words = Vec::with_capacity(1 + args.len());
        words.push(callee_ptr.raw());
        words.extend(args.iter().map(|v| v.raw()));
        if ret_ty.is_void() {
            self.emit_void(Opcode::IndirectCall, InstFlags::NONE, &words, aux);
            None
        } else {
            Some(
                self.emit_val(
                    Opcode::IndirectCall,
                    InstFlags::NONE,
                    ret_ty,
                    ValueFlags::NONE,
                    &words,
                    aux,
                )
                .1,
            )
        }
    }

    /// Emits a direct `TailCall` terminator.
    pub fn tail_call(
        &mut self,
        callee: FuncId,
        args: &[ValueId],
        fixed_arg_count: Option<u16>,
    ) -> InstId {
        let aux = self.func.aux_calls.len() as u16;
        self.func.aux_calls.push(CallData {
            target: CallTarget::Direct(callee),
            fixed_arg_count,
            funclet: None,
        });
        let words: Vec<u32> = args.iter().map(|v| v.raw()).collect();
        self.emit_void(Opcode::TailCall, InstFlags::NONE, &words, aux)
    }

    /// Emits an indirect `TailCall` terminator.
    pub fn indirect_tail_call(
        &mut self,
        callee_ptr: ValueId,
        sig: Signature,
        args: &[ValueId],
        fixed_arg_count: Option<u16>,
    ) -> InstId {
        let aux = self.func.aux_calls.len() as u16;
        self.func.aux_calls.push(CallData {
            target: CallTarget::Indirect(sig),
            fixed_arg_count,
            funclet: None,
        });
        let mut words = Vec::with_capacity(1 + args.len());
        words.push(callee_ptr.raw());
        words.extend(args.iter().map(|v| v.raw()));
        self.emit_void(Opcode::TailCall, InstFlags::NONE, &words, aux)
    }

    /// Emits a direct `Invoke` terminator.
    #[allow(clippy::too_many_arguments)]
    pub fn invoke(
        &mut self,
        callee: FuncId,
        args: &[ValueId],
        ret_ty: TypeId,
        normal_bb: BlockId,
        unwind_bb: BlockId,
        fixed_arg_count: Option<u16>,
        funclet: Option<ValueId>,
    ) -> (InstId, Option<ValueId>) {
        let aux = self.func.aux_calls.len() as u16;
        self.func.aux_calls.push(CallData {
            target: CallTarget::Direct(callee),
            fixed_arg_count,
            funclet,
        });
        let mut words = Vec::with_capacity(2 + args.len());
        words.push(normal_bb.raw());
        words.push(unwind_bb.raw());
        words.extend(args.iter().map(|v| v.raw()));
        if ret_ty.is_void() {
            let id = self.emit_void(Opcode::Invoke, InstFlags::NONE, &words, aux);
            (id, None)
        } else {
            let (id, val) = self.emit_val(
                Opcode::Invoke,
                InstFlags::NONE,
                ret_ty,
                ValueFlags::NONE,
                &words,
                aux,
            );
            (id, Some(val))
        }
    }

    /// Emits an indirect `Invoke` terminator.
    #[allow(clippy::too_many_arguments)]
    pub fn indirect_invoke(
        &mut self,
        callee_ptr: ValueId,
        sig: Signature,
        args: &[ValueId],
        normal_bb: BlockId,
        unwind_bb: BlockId,
        fixed_arg_count: Option<u16>,
        funclet: Option<ValueId>,
    ) -> (InstId, Option<ValueId>) {
        let ret_ty = sig.call_result_type().unwrap_or(TypeId::VOID);
        let aux = self.func.aux_calls.len() as u16;
        self.func.aux_calls.push(CallData {
            target: CallTarget::Indirect(sig),
            fixed_arg_count,
            funclet,
        });
        let mut words = Vec::with_capacity(3 + args.len());
        words.push(normal_bb.raw());
        words.push(unwind_bb.raw());
        words.push(callee_ptr.raw());
        words.extend(args.iter().map(|v| v.raw()));
        if ret_ty.is_void() {
            let id = self.emit_void(Opcode::Invoke, InstFlags::NONE, &words, aux);
            (id, None)
        } else {
            let (id, val) = self.emit_val(
                Opcode::Invoke,
                InstFlags::NONE,
                ret_ty,
                ValueFlags::NONE,
                &words,
                aux,
            );
            (id, Some(val))
        }
    }

    /// Emits an Itanium `LandingPad` producing `ty` (typically `TypeId::pair(PTR, I32)`).
    pub fn landingpad(
        &mut self,
        ty: TypeId,
        personality: FuncId,
        is_cleanup: bool,
        clauses: Vec<EhClause>,
    ) -> (InstId, ValueId) {
        let aux = self.func.aux_eh.len() as u16;
        self.func.aux_eh.push(EhAux::LandingPad {
            personality,
            is_cleanup,
            clauses,
        });
        self.emit_val(
            Opcode::LandingPad,
            InstFlags::NONE,
            ty,
            ValueFlags::NONE,
            &[],
            aux,
        )
    }

    /// Emits an Itanium `Resume(exn_val)` terminator.
    pub fn resume(&mut self, exn_val: ValueId) -> InstId {
        self.emit_void(Opcode::Resume, InstFlags::NONE, &[exn_val.raw()], 0)
    }

    /// Emits a Windows MSVC SEH `CatchSwitch` terminator returning a `Token`.
    pub fn catch_switch(
        &mut self,
        parent_pad: Option<ValueId>,
        handlers: Vec<BlockId>,
        unwind_dest: Option<BlockId>,
    ) -> (InstId, ValueId) {
        let aux = self.func.aux_eh.len() as u16;
        self.func.aux_eh.push(EhAux::CatchSwitch {
            parent_pad,
            handlers,
            unwind_dest,
        });
        self.emit_val(
            Opcode::CatchSwitch,
            InstFlags::NONE,
            TypeId::TOKEN,
            ValueFlags::NONE,
            &[],
            aux,
        )
    }

    /// Emits a Windows MSVC SEH `CatchPad` returning a `Token`.
    pub fn catch_pad(&mut self, switch_token: ValueId, args: &[ValueId]) -> (InstId, ValueId) {
        let mut words = Vec::with_capacity(1 + args.len());
        words.push(switch_token.raw());
        words.extend(args.iter().map(|v| v.raw()));
        self.emit_val(
            Opcode::CatchPad,
            InstFlags::NONE,
            TypeId::TOKEN,
            ValueFlags::NONE,
            &words,
            0,
        )
    }

    /// Emits a Windows MSVC SEH `CleanupPad` returning a `Token`.
    pub fn cleanup_pad(
        &mut self,
        parent_pad: Option<ValueId>,
        args: &[ValueId],
    ) -> (InstId, ValueId) {
        let mut flags = InstFlags::NONE;
        let mut words = Vec::with_capacity(args.len() + usize::from(parent_pad.is_some()));
        if let Some(p) = parent_pad {
            flags = InstFlags::HAS_PARENT_PAD;
            words.push(p.raw());
        }
        words.extend(args.iter().map(|v| v.raw()));
        self.emit_val(
            Opcode::CleanupPad,
            flags,
            TypeId::TOKEN,
            ValueFlags::NONE,
            &words,
            0,
        )
    }

    /// Emits a Windows MSVC SEH `CatchRet(pad_token, target_bb)` terminator.
    pub fn catch_ret(&mut self, pad_token: ValueId, target_bb: BlockId) -> InstId {
        self.emit_void(
            Opcode::CatchRet,
            InstFlags::NONE,
            &[pad_token.raw(), target_bb.raw()],
            0,
        )
    }

    /// Emits a Windows MSVC SEH `CleanupRet(pad_token, unwind_dest)` terminator.
    pub fn cleanup_ret(&mut self, pad_token: ValueId, unwind_dest: Option<BlockId>) -> InstId {
        if let Some(dest) = unwind_dest {
            self.emit_void(
                Opcode::CleanupRet,
                InstFlags::HAS_UNWIND_DEST,
                &[pad_token.raw(), dest.raw()],
                0,
            )
        } else {
            self.emit_void(Opcode::CleanupRet, InstFlags::NONE, &[pad_token.raw()], 0)
        }
    }

    // -----------------------------------------------------------------------
    // Integer, Bitwise, Comparison, Conversion & Float Operations
    // -----------------------------------------------------------------------

    /// Emits a binary same-type operation (`Add`, `Sub`, `Mul`, `And`, `FAdd`, etc.).
    pub fn binop(&mut self, op: Opcode, flags: InstFlags, lhs: ValueId, rhs: ValueId) -> ValueId {
        let ty = self.func.value_type(lhs).expect("lhs must be valid");
        self.emit_val(op, flags, ty, ValueFlags::NONE, &[lhs.raw(), rhs.raw()], 0)
            .1
    }

    /// Emits a unary same-type operation (`Neg`, `Not`, `Clz`, `FAbs`, `VecPopcnt`, etc.).
    pub fn unop(&mut self, op: Opcode, flags: InstFlags, operand: ValueId) -> ValueId {
        let ty = self
            .func
            .value_type(operand)
            .expect("operand must be valid");
        self.emit_val(op, flags, ty, ValueFlags::NONE, &[operand.raw()], 0)
            .1
    }

    /// Emits `Add` (wrapping).
    pub fn add(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.binop(Opcode::Add, InstFlags::NONE, a, b)
    }
    /// Emits `Sub` (wrapping).
    pub fn sub(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.binop(Opcode::Sub, InstFlags::NONE, a, b)
    }
    /// Emits `Mul` (wrapping).
    pub fn mul(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.binop(Opcode::Mul, InstFlags::NONE, a, b)
    }
    /// Emits `Neg` (wrapping).
    pub fn neg(&mut self, a: ValueId) -> ValueId {
        self.unop(Opcode::Neg, InstFlags::NONE, a)
    }
    /// Emits `SDiv`.
    pub fn sdiv(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.binop(Opcode::SDiv, InstFlags::NONE, a, b)
    }
    /// Emits `UDiv`.
    pub fn udiv(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.binop(Opcode::UDiv, InstFlags::NONE, a, b)
    }
    /// Emits `SRem`.
    pub fn srem(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.binop(Opcode::SRem, InstFlags::NONE, a, b)
    }
    /// Emits `URem`.
    pub fn urem(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.binop(Opcode::URem, InstFlags::NONE, a, b)
    }

    /// Emits `AddOverflow`/`SubOverflow`/`MulOverflow` returning `(T, I1)`.
    pub fn int_overflow(&mut self, op: Opcode, signed: bool, a: ValueId, b: ValueId) -> ValueId {
        let ty = self.func.value_type(a).expect("lhs must be valid");
        let pair_ty = TypeId::pair(ty, TypeId::I1).expect("int pair valid");
        let flags = if signed {
            InstFlags::SIGNED
        } else {
            InstFlags::NONE
        };
        self.emit_val(op, flags, pair_ty, ValueFlags::NONE, &[a.raw(), b.raw()], 0)
            .1
    }

    /// Emits `AddCarry(a, b, carry_in: I1) -> (T, I1)`.
    pub fn add_carry(&mut self, a: ValueId, b: ValueId, carry_in: ValueId) -> ValueId {
        let ty = self.func.value_type(a).expect("lhs must be valid");
        let pair_ty = TypeId::pair(ty, TypeId::I1).expect("int pair valid");
        self.emit_val(
            Opcode::AddCarry,
            InstFlags::NONE,
            pair_ty,
            ValueFlags::NONE,
            &[a.raw(), b.raw(), carry_in.raw()],
            0,
        )
        .1
    }

    /// Emits `SubBorrow(a, b, borrow_in: I1) -> (T, I1)`.
    pub fn sub_borrow(&mut self, a: ValueId, b: ValueId, borrow_in: ValueId) -> ValueId {
        let ty = self.func.value_type(a).expect("lhs must be valid");
        let pair_ty = TypeId::pair(ty, TypeId::I1).expect("int pair valid");
        self.emit_val(
            Opcode::SubBorrow,
            InstFlags::NONE,
            pair_ty,
            ValueFlags::NONE,
            &[a.raw(), b.raw(), borrow_in.raw()],
            0,
        )
        .1
    }

    /// Emits `ICmp(pred, a, b)`.
    pub fn icmp(&mut self, pred: ICmpPred, a: ValueId, b: ValueId) -> ValueId {
        let op_ty = self.func.value_type(a).expect("lhs must be valid");
        let res_ty = op_ty.vec_mask_type().unwrap_or(TypeId::I1);
        self.emit_val(
            Opcode::ICmp,
            InstFlags::NONE,
            res_ty,
            ValueFlags::NONE,
            &[a.raw(), b.raw()],
            pred as u16,
        )
        .1
    }

    /// Emits `Select(cond, true_val, false_val)`.
    pub fn select(&mut self, cond: ValueId, true_val: ValueId, false_val: ValueId) -> ValueId {
        let ty = self.func.value_type(true_val).expect("true_val valid");
        self.emit_val(
            Opcode::Select,
            InstFlags::NONE,
            ty,
            ValueFlags::NONE,
            &[cond.raw(), true_val.raw(), false_val.raw()],
            0,
        )
        .1
    }

    /// Emits a conversion/cast opcode (`Trunc`, `ZExt`, `SExt`, `PtrToInt`, `IntToPtr`,
    /// `Bitcast`, `FPTrunc`, `FPExt`, `SIToFP`, `UIToFP`, `FPToSI`, `FPToUI`,
    /// `FPToSISat`, `FPToUISat`).
    pub fn cast(&mut self, op: Opcode, val: ValueId, dst_ty: TypeId) -> ValueId {
        self.emit_val(
            op,
            InstFlags::NONE,
            dst_ty,
            ValueFlags::NONE,
            &[val.raw()],
            0,
        )
        .1
    }

    /// Emits `Fma(a, b, c) -> (a * b) + c`.
    pub fn fma(&mut self, a: ValueId, b: ValueId, c: ValueId) -> ValueId {
        let ty = self.func.value_type(a).expect("a valid");
        self.emit_val(
            Opcode::Fma,
            InstFlags::NONE,
            ty,
            ValueFlags::NONE,
            &[a.raw(), b.raw(), c.raw()],
            0,
        )
        .1
    }

    /// Emits `FCmp(pred, a, b)`.
    pub fn fcmp(&mut self, pred: FCmpPred, a: ValueId, b: ValueId) -> ValueId {
        let op_ty = self.func.value_type(a).expect("lhs valid");
        let res_ty = op_ty.vec_mask_type().unwrap_or(TypeId::I1);
        self.emit_val(
            Opcode::FCmp,
            InstFlags::NONE,
            res_ty,
            ValueFlags::NONE,
            &[a.raw(), b.raw()],
            pred as u16,
        )
        .1
    }

    // -----------------------------------------------------------------------
    // Memory, Lifetimes & Atomics
    // -----------------------------------------------------------------------

    /// Emits `AddrOfSlot(slot) -> Ptr`.
    pub fn addr_of_slot(&mut self, slot: SlotId) -> ValueId {
        self.emit_val(
            Opcode::AddrOfSlot,
            InstFlags::NONE,
            TypeId::PTR,
            ValueFlags::NONE,
            &[slot.raw()],
            0,
        )
        .1
    }

    /// Emits `AddrOfGlobal(DataId) -> Ptr`.
    pub fn addr_of_data(&mut self, data: DataId) -> ValueId {
        self.emit_val(
            Opcode::AddrOfGlobal,
            InstFlags::NONE,
            TypeId::PTR,
            ValueFlags::NONE,
            &[data.raw()],
            0,
        )
        .1
    }

    /// Emits `AddrOfGlobal(FuncId) -> Ptr`.
    pub fn addr_of_func(&mut self, func: FuncId) -> ValueId {
        self.emit_val(
            Opcode::AddrOfGlobal,
            InstFlags::GLOBAL_IS_FUNC,
            TypeId::PTR,
            ValueFlags::NONE,
            &[func.raw()],
            0,
        )
        .1
    }

    /// Emits `PtrOffset(base, byte_offset) -> Ptr`.
    pub fn ptr_offset(&mut self, base: ValueId, byte_offset: ValueId) -> ValueId {
        self.emit_val(
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            ValueFlags::NONE,
            &[base.raw(), byte_offset.raw()],
            0,
        )
        .1
    }

    /// Emits a typed `Load`.
    pub fn load(&mut self, ptr: ValueId, ty: TypeId, align: u32) -> ValueId {
        self.load_with_flags(ptr, ty, align, InstFlags::NONE)
    }

    /// Emits a typed `Load` with explicit `VOLATILE` / `NONTEMPORAL` flags.
    pub fn load_with_flags(
        &mut self,
        ptr: ValueId,
        ty: TypeId,
        align: u32,
        flags: InstFlags,
    ) -> ValueId {
        self.emit_val(
            Opcode::Load,
            flags,
            ty,
            ValueFlags::NONE,
            &[ptr.raw(), align],
            0,
        )
        .1
    }

    /// Emits a typed `Store`.
    pub fn store(&mut self, ptr: ValueId, val: ValueId, align: u32) -> InstId {
        self.store_with_flags(ptr, val, align, InstFlags::NONE)
    }

    /// Emits a typed `Store` with explicit `VOLATILE` / `NONTEMPORAL` flags.
    pub fn store_with_flags(
        &mut self,
        ptr: ValueId,
        val: ValueId,
        align: u32,
        flags: InstFlags,
    ) -> InstId {
        self.emit_void(Opcode::Store, flags, &[ptr.raw(), val.raw(), align], 0)
    }

    /// Emits `Memcpy(dst, src, len, align, volatile)`.
    pub fn memcpy(
        &mut self,
        dst: ValueId,
        src: ValueId,
        len: ValueId,
        align: u32,
        volatile: bool,
    ) -> InstId {
        let flags = if volatile {
            InstFlags::VOLATILE
        } else {
            InstFlags::NONE
        };
        self.emit_void(
            Opcode::Memcpy,
            flags,
            &[dst.raw(), src.raw(), len.raw(), align],
            0,
        )
    }

    /// Emits `Memmove(dst, src, len, align, volatile)`.
    pub fn memmove(
        &mut self,
        dst: ValueId,
        src: ValueId,
        len: ValueId,
        align: u32,
        volatile: bool,
    ) -> InstId {
        let flags = if volatile {
            InstFlags::VOLATILE
        } else {
            InstFlags::NONE
        };
        self.emit_void(
            Opcode::Memmove,
            flags,
            &[dst.raw(), src.raw(), len.raw(), align],
            0,
        )
    }

    /// Emits `Memset(dst, byte, len, align, volatile)`.
    pub fn memset(
        &mut self,
        dst: ValueId,
        byte: ValueId,
        len: ValueId,
        align: u32,
        volatile: bool,
    ) -> InstId {
        let flags = if volatile {
            InstFlags::VOLATILE
        } else {
            InstFlags::NONE
        };
        self.emit_void(
            Opcode::Memset,
            flags,
            &[dst.raw(), byte.raw(), len.raw(), align],
            0,
        )
    }

    /// Emits `LifetimeStart(slot)`.
    pub fn lifetime_start(&mut self, slot: SlotId) -> InstId {
        self.emit_void(Opcode::LifetimeStart, InstFlags::NONE, &[slot.raw()], 0)
    }

    /// Emits `LifetimeEnd(slot)`.
    pub fn lifetime_end(&mut self, slot: SlotId) -> InstId {
        self.emit_void(Opcode::LifetimeEnd, InstFlags::NONE, &[slot.raw()], 0)
    }

    /// Emits `AtomicLoad(ptr, ty, align, order)`.
    pub fn atomic_load(
        &mut self,
        ptr: ValueId,
        ty: TypeId,
        align: u32,
        order: AtomicOrder,
    ) -> ValueId {
        self.emit_val(
            Opcode::AtomicLoad,
            InstFlags::NONE,
            ty,
            ValueFlags::NONE,
            &[ptr.raw(), align],
            order as u16,
        )
        .1
    }

    /// Emits `AtomicStore(ptr, val, align, order)`.
    pub fn atomic_store(
        &mut self,
        ptr: ValueId,
        val: ValueId,
        align: u32,
        order: AtomicOrder,
    ) -> InstId {
        self.emit_void(
            Opcode::AtomicStore,
            InstFlags::NONE,
            &[ptr.raw(), val.raw(), align],
            order as u16,
        )
    }

    /// Emits `AtomicRmw(op, ptr, val, align, order)`.
    pub fn atomic_rmw(
        &mut self,
        op: AtomicRmwOp,
        ptr: ValueId,
        val: ValueId,
        align: u32,
        order: AtomicOrder,
    ) -> ValueId {
        let ty = self.func.value_type(val).expect("val valid");
        let flags = InstFlags::NONE.with_atomic_order(order);
        self.emit_val(
            Opcode::AtomicRmw,
            flags,
            ty,
            ValueFlags::NONE,
            &[ptr.raw(), val.raw(), align],
            op as u16,
        )
        .1
    }

    /// Emits `AtomicCmpXchg(ptr, expected, desired, align, success, failure, weak) -> (T, I1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn atomic_cmpxchg(
        &mut self,
        ptr: ValueId,
        expected: ValueId,
        desired: ValueId,
        align: u32,
        success_order: AtomicOrder,
        failure_order: AtomicOrder,
        weak: bool,
    ) -> ValueId {
        let ty = self.func.value_type(expected).expect("expected valid");
        let pair_ty = TypeId::pair(ty, TypeId::I1).expect("cmpxchg pair valid");
        let aux = (success_order as u16) | ((failure_order as u16) << 8);
        let flags = if weak {
            InstFlags::WEAK
        } else {
            InstFlags::NONE
        };
        self.emit_val(
            Opcode::AtomicCmpXchg,
            flags,
            pair_ty,
            ValueFlags::NONE,
            &[ptr.raw(), expected.raw(), desired.raw(), align],
            aux,
        )
        .1
    }

    /// Emits `Fence(order, single_thread)`.
    pub fn fence(&mut self, order: AtomicOrder, single_thread: bool) -> InstId {
        let flags = if single_thread {
            InstFlags::SINGLE_THREAD
        } else {
            InstFlags::NONE
        };
        self.emit_void(Opcode::Fence, flags, &[], order as u16)
    }

    // -----------------------------------------------------------------------
    // Native Wide SIMD (V128 / V256 / V512)
    // -----------------------------------------------------------------------

    /// Emits `VecSplat(scalar) -> vec_ty`.
    pub fn vec_splat(&mut self, scalar: ValueId, vec_ty: TypeId) -> ValueId {
        self.emit_val(
            Opcode::VecSplat,
            InstFlags::NONE,
            vec_ty,
            ValueFlags::NONE,
            &[scalar.raw()],
            0,
        )
        .1
    }

    /// Emits `VecExtractLane(vec, lane) -> scalar`.
    pub fn vec_extract_lane(&mut self, vec: ValueId, lane: u8) -> ValueId {
        let vec_ty = self.func.value_type(vec).expect("vec valid");
        let (_, lane_ty, _) = vec_ty.vec_info().expect("must be vector");
        self.emit_val(
            Opcode::VecExtractLane,
            InstFlags::NONE,
            lane_ty.scalar_type(),
            ValueFlags::NONE,
            &[vec.raw()],
            lane as u16,
        )
        .1
    }

    /// Emits `VecInsertLane(vec, lane, scalar) -> vec`.
    pub fn vec_insert_lane(&mut self, vec: ValueId, lane: u8, scalar: ValueId) -> ValueId {
        let vec_ty = self.func.value_type(vec).expect("vec valid");
        self.emit_val(
            Opcode::VecInsertLane,
            InstFlags::NONE,
            vec_ty,
            ValueFlags::NONE,
            &[vec.raw(), scalar.raw()],
            lane as u16,
        )
        .1
    }

    /// Emits `VecShuffle(a, b, mask) -> vec`.
    pub fn vec_shuffle(&mut self, a: ValueId, b: ValueId, mask: &[u8]) -> ValueId {
        let vec_ty = self.func.value_type(a).expect("vec valid");
        let aux = self.func.aux_shuffles.len() as u16;
        let sm = ShuffleMask::from_slice(mask).expect("shuffle mask <= 64 lanes");
        self.func.aux_shuffles.push(sm);
        self.emit_val(
            Opcode::VecShuffle,
            InstFlags::NONE,
            vec_ty,
            ValueFlags::NONE,
            &[a.raw(), b.raw()],
            aux,
        )
        .1
    }

    /// Emits `VecSwizzle(table, indices) -> vec`.
    pub fn vec_swizzle(&mut self, table: ValueId, indices: ValueId) -> ValueId {
        let vec_ty = self.func.value_type(table).expect("table valid");
        self.emit_val(
            Opcode::VecSwizzle,
            InstFlags::NONE,
            vec_ty,
            ValueFlags::NONE,
            &[table.raw(), indices.raw()],
            0,
        )
        .1
    }

    /// Emits a horizontal vector reduction (`VecReduceAdd`/`Min`/`Max`/`UMin`/`UMax`/`And`/`Or`/`Xor`).
    pub fn vec_reduce(&mut self, op: Opcode, vec: ValueId) -> ValueId {
        let vec_ty = self.func.value_type(vec).expect("vec valid");
        let (_, lane_ty, _) = vec_ty.vec_info().expect("must be vector");
        self.emit_val(
            op,
            InstFlags::NONE,
            lane_ty.scalar_type(),
            ValueFlags::NONE,
            &[vec.raw()],
            0,
        )
        .1
    }

    /// Emits `VecPopcnt(vec) -> vec`.
    pub fn vec_popcnt(&mut self, vec: ValueId) -> ValueId {
        self.unop(Opcode::VecPopcnt, InstFlags::NONE, vec)
    }

    /// Emits `VecSDot(acc_opt, a, b) -> V*(I32)`.
    pub fn vec_sdot(&mut self, acc: Option<ValueId>, a: ValueId, b: ValueId) -> ValueId {
        let a_ty = self.func.value_type(a).expect("a valid");
        let (width, _, _) = a_ty.vec_info().expect("a must be vector");
        let res_ty = TypeId::vec(width, crate::types::LaneType::I32);
        if let Some(acc_v) = acc {
            self.emit_val(
                Opcode::VecSDot,
                InstFlags::NONE,
                res_ty,
                ValueFlags::NONE,
                &[acc_v.raw(), a.raw(), b.raw()],
                0,
            )
            .1
        } else {
            self.emit_val(
                Opcode::VecSDot,
                InstFlags::NONE,
                res_ty,
                ValueFlags::NONE,
                &[a.raw(), b.raw()],
                0,
            )
            .1
        }
    }

    /// Emits `VecUDot(acc_opt, a, b) -> V*(I32)`.
    pub fn vec_udot(&mut self, acc: Option<ValueId>, a: ValueId, b: ValueId) -> ValueId {
        let a_ty = self.func.value_type(a).expect("a valid");
        let (width, _, _) = a_ty.vec_info().expect("a must be vector");
        let res_ty = TypeId::vec(width, crate::types::LaneType::I32);
        if let Some(acc_v) = acc {
            self.emit_val(
                Opcode::VecUDot,
                InstFlags::NONE,
                res_ty,
                ValueFlags::NONE,
                &[acc_v.raw(), a.raw(), b.raw()],
                0,
            )
            .1
        } else {
            self.emit_val(
                Opcode::VecUDot,
                InstFlags::NONE,
                res_ty,
                ValueFlags::NONE,
                &[a.raw(), b.raw()],
                0,
            )
            .1
        }
    }

    /// Emits `VecSadZero(acc_opt, x) -> V*(I64)`.
    /// Each `u64` lane sums the corresponding 8 unsigned byte lanes of `x`,
    /// optionally added to `acc`.
    pub fn vec_sad_zero(&mut self, acc: Option<ValueId>, x: ValueId) -> ValueId {
        let x_ty = self.func.value_type(x).expect("x valid");
        let (width, _, _) = x_ty.vec_info().expect("x must be vector");
        let res_ty = TypeId::vec(width, crate::types::LaneType::I64);
        if let Some(acc_v) = acc {
            self.emit_val(
                Opcode::VecSadZero,
                InstFlags::NONE,
                res_ty,
                ValueFlags::NONE,
                &[acc_v.raw(), x.raw()],
                0,
            )
            .1
        } else {
            self.emit_val(
                Opcode::VecSadZero,
                InstFlags::NONE,
                res_ty,
                ValueFlags::NONE,
                &[x.raw()],
                0,
            )
            .1
        }
    }

    /// Emits `VecMovemask(vec) -> dst_ty` (`I16`, `I32`, or `I64`).
    pub fn vec_movemask(&mut self, vec: ValueId, dst_ty: TypeId) -> ValueId {
        self.emit_val(
            Opcode::VecMovemask,
            InstFlags::NONE,
            dst_ty,
            ValueFlags::NONE,
            &[vec.raw()],
            0,
        )
        .1
    }

    /// Emits `VecSelect(mask, true_vec, false_vec, msb_select) -> Vec`.
    pub fn vec_select(
        &mut self,
        mask: ValueId,
        true_vec: ValueId,
        false_vec: ValueId,
        msb_select: bool,
    ) -> ValueId {
        let vec_ty = self.func.value_type(true_vec).expect("true_vec valid");
        let flags = if msb_select {
            InstFlags::MSB_SELECT
        } else {
            InstFlags::NONE
        };
        self.emit_val(
            Opcode::VecSelect,
            flags,
            vec_ty,
            ValueFlags::NONE,
            &[mask.raw(), true_vec.raw(), false_vec.raw()],
            0,
        )
        .1
    }

    /// Emits `VecMaskedLoad(ptr, mask, passthru, align) -> Vec`.
    pub fn vec_masked_load(
        &mut self,
        ptr: ValueId,
        mask: ValueId,
        passthru: ValueId,
        align: u32,
    ) -> ValueId {
        let vec_ty = self.func.value_type(passthru).expect("passthru valid");
        self.emit_val(
            Opcode::VecMaskedLoad,
            InstFlags::NONE,
            vec_ty,
            ValueFlags::NONE,
            &[ptr.raw(), mask.raw(), passthru.raw(), align],
            0,
        )
        .1
    }

    /// Emits `VecMaskedStore(ptr, mask, val, align)`.
    pub fn vec_masked_store(
        &mut self,
        ptr: ValueId,
        mask: ValueId,
        val: ValueId,
        align: u32,
    ) -> InstId {
        self.emit_void(
            Opcode::VecMaskedStore,
            InstFlags::NONE,
            &[ptr.raw(), mask.raw(), val.raw(), align],
            0,
        )
    }

    // -----------------------------------------------------------------------
    // Inline Assembly
    // -----------------------------------------------------------------------

    /// Emits `InlineAsm`. Pass `ret_ty = TypeId::VOID` if the asm has no SSA output.
    pub fn inline_asm(&mut self, data: AsmData, ret_ty: TypeId) -> Option<ValueId> {
        let aux = self.func.aux_asm.len() as u16;
        self.func.aux_asm.push(data);
        if ret_ty.is_void() {
            self.emit_void(Opcode::InlineAsm, InstFlags::NONE, &[], aux);
            None
        } else {
            Some(
                self.emit_val(
                    Opcode::InlineAsm,
                    InstFlags::NONE,
                    ret_ty,
                    ValueFlags::NONE,
                    &[],
                    aux,
                )
                .1,
            )
        }
    }
}
