use super::*;
use crate::cx::align_up;
use wz_target::Arch;

/// What rustc promises about an element address relative to its base pointer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GepBounds {
    /// Nothing: the address wraps around.
    Unknown,
    /// The address stays inside the object the base points into.
    #[cfg_attr(not(wz_rustc_1_101_plus), allow(dead_code))]
    Inside,
    /// Inside the object, and not below the base.
    #[cfg_attr(not(wz_rustc_1_101_plus), allow(dead_code))]
    InsideForward,
}

impl GepBounds {
    /// The no-wrap flags of `index * stride` that follow for an unsigned index.
    fn product_flags(self) -> InstFlags {
        match self {
            Self::Unknown | Self::Inside => InstFlags::NONE,
            Self::InsideForward => InstFlags::NUW,
        }
    }
}

impl<'a, 'tcx> WzBuilder<'a, 'tcx> {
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn invoke_inner(
        &mut self,
        llty: WzFnSig,
        _fn_attrs: Option<&CodegenFnAttrs>,
        fn_abi: Option<&FnAbi<'tcx, Ty<'tcx>>>,
        llfn: WzValue,
        return_slot: Option<WzValue>,
        args: &[WzValue],
        then: WzBasicBlock,
        catch: WzBasicBlock,
        funclet: Option<&WzFunclet>,
        instance: Option<Instance<'tcx>>,
    ) -> WzValue {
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
                fn_abi,
                llfn,
                return_slot,
                args,
                None,
                false,
                funclet,
                instance,
            );
            self.apply_call_return_nonnull(fn_abi, ret);
            self.br(then);
            return ret;
        }
        let ret = self.emit_call_or_invoke(
            llty,
            fn_abi,
            llfn,
            return_slot,
            args,
            Some((then, catch)),
            false,
            funclet,
            instance,
        );
        self.apply_call_return_nonnull(fn_abi, ret);
        ret
    }

    pub(super) fn atomic_load_inner(
        &mut self,
        ty: WzType,
        ptr: WzValue,
        order: AtomicOrdering,
        size: Size,
    ) -> WzValue {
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

    pub(super) fn atomic_store_inner(
        &mut self,
        val: WzValue,
        ptr: WzValue,
        order: AtomicOrdering,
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

    pub(crate) fn gep_stride(&mut self, stride: Size, ptr: WzValue, index: WzValue) -> WzValue {
        self.gep_stride_with_bounds(stride, ptr, index, GepBounds::Unknown)
    }

    pub(crate) fn gep_stride_with_bounds(
        &mut self,
        stride: Size,
        ptr: WzValue,
        index: WzValue,
        bounds: GepBounds,
    ) -> WzValue {
        let mut st = self.cx.state.borrow_mut();
        let base = match Self::try_materialize_simple_in(&mut st, self.func, ptr) {
            Some(v) => v,
            None => {
                drop(st);
                let v = self.materialize_ir(ptr);
                st = self.cx.state.borrow_mut();
                v
            }
        };
        let idx_raw = match Self::try_materialize_simple_in(&mut st, self.func, index) {
            Some(v) => v,
            None => {
                drop(st);
                let v = self.materialize_ir(index);
                st = self.cx.state.borrow_mut();
                v
            }
        };
        let idx_ty = st
            .module
            .defined_func(self.func)
            .and_then(|f| f.value_type(idx_raw))
            .unwrap_or(TypeId::INVALID);
        let idx64 = match idx_ty.int_bits() {
            Some(64) => idx_raw,
            Some(w) if w < 64 => {
                self.emit_val_in(
                    &mut st,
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
                self.emit_val_in(
                    &mut st,
                    Opcode::Trunc,
                    InstFlags::NONE,
                    TypeId::I64,
                    ValueFlags::NONE,
                    &[idx_raw.raw()],
                    0,
                )
                .1
            }
            None => self.coerce_ir_value_in(&mut st, idx_raw, TypeId::I64),
        };
        let stride_bytes = stride.bytes();
        if stride_bytes == 0 {
            return self.ssa(base, TypeId::PTR);
        }
        let byte_off = if stride_bytes == 1 {
            idx64
        } else if stride_bytes.is_power_of_two() {
            let shift = st.materialize_hoisted_const(
                self.func,
                HoistedConstKey::Int(TypeId::I64, u128::from(stride_bytes.trailing_zeros())),
            );
            self.emit_val_in(
                &mut st,
                Opcode::Shl,
                bounds.product_flags(),
                TypeId::I64,
                ValueFlags::NONE,
                &[idx64.raw(), shift.raw()],
                0,
            )
            .1
        } else {
            let s = st.materialize_hoisted_const(
                self.func,
                HoistedConstKey::Int(TypeId::I64, u128::from(stride_bytes)),
            );
            self.emit_val_in(
                &mut st,
                Opcode::Mul,
                bounds.product_flags(),
                TypeId::I64,
                ValueFlags::NONE,
                &[idx64.raw(), s.raw()],
                0,
            )
            .1
        };
        let base_nonnull = bounds != GepBounds::Unknown
            && st.module.defined_func(self.func).is_some_and(|f| {
                f.value_meta(base).is_some_and(|m| {
                    (m.ty == TypeId::PTR && m.flags.contains(ValueFlags::NON_NULL))
                        || (!m.flags.contains(ValueFlags::IS_PARAM)
                            && f.insts
                                .get(m.def as usize)
                                .is_some_and(|i| i.op == Opcode::AddrOfSlot))
                })
            });
        let res_flags = if base_nonnull {
            ValueFlags::NON_NULL
        } else {
            ValueFlags::NONE
        };
        let (_, res) = self.emit_val_in(
            &mut st,
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            res_flags,
            &[base.raw(), byte_off.raw()],
            0,
        );
        self.ssa(res, TypeId::PTR)
    }

    #[cfg(not(wz_rustc_1_101_plus))]
    pub(super) fn gep_ty_indices(
        &mut self,
        ty: WzType,
        mut ptr: WzValue,
        indices: &[WzValue],
    ) -> WzValue {
        let mut cur_ty = ty;
        for (i, &idx) in indices.iter().enumerate() {
            if i == 0 {
                let (sz, _) = self.cx.state.borrow().type_size_align(cur_ty);
                ptr = self.gep_stride(Size::from_bytes(sz), ptr, idx);
            } else {
                enum Step {
                    Array(WzType, u64),
                    StructField(WzType, u64),
                    Done,
                }
                let step = match cur_ty {
                    WzType::Agg(aid) => match &self.cx.state.borrow().agg_types[aid.0 as usize] {
                        crate::repr::AggTypeDef::Array { elem, .. } => {
                            let elem = *elem;
                            let (esz, _) = self.cx.state.borrow().type_size_align(elem);
                            Step::Array(elem, esz)
                        }
                        crate::repr::AggTypeDef::SoftVec { elem, .. } => {
                            let elem = WzType::Ir(*elem);
                            let (esz, _) = self.cx.state.borrow().type_size_align(elem);
                            Step::Array(elem, esz)
                        }
                        crate::repr::AggTypeDef::Struct { fields, .. } => {
                            let fidx = self.cx.const_to_opt_uint(idx).unwrap_or(0) as usize;
                            if let Some(&(off, fty)) = fields.get(fidx) {
                                Step::StructField(fty, off)
                            } else {
                                Step::Done
                            }
                        }
                        crate::repr::AggTypeDef::Opaque { .. } => Step::Done,
                    },
                    WzType::Ir(ir) => {
                        if let Some((_, lane, _)) = ir.vec_info() {
                            Step::Array(WzType::Ir(lane.scalar_type()), u64::from(lane.bytes()))
                        } else {
                            Step::Done
                        }
                    }
                    WzType::Void => Step::Done,
                };
                match step {
                    Step::Array(elem, esz) => {
                        ptr = self.gep_stride(Size::from_bytes(esz), ptr, idx);
                        cur_ty = elem;
                    }
                    Step::StructField(fty, off) => {
                        if off > 0 {
                            ptr = self.ptradd(ptr, self.const_usize(off));
                        }
                        cur_ty = fty;
                    }
                    Step::Done => break,
                }
            }
        }
        ptr
    }

    pub(crate) fn vector_splat_u64(&mut self, num_elts: u64, elt: WzValue) -> WzValue {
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

    pub(super) fn try_lower_aarch64_vdup_n_call(
        &mut self,
        inst: Instance<'tcx>,
        scalar_arg: WzValue,
        logical_ret_ty: WzType,
    ) -> Option<WzValue> {
        let def_id = inst.def_id();
        let tcx = self.tcx();
        if !matches!(
            tcx.def_kind(def_id),
            rustc_hir::def::DefKind::Fn | rustc_hir::def::DefKind::AssocFn
        ) {
            return None;
        }
        let item_name = tcx.item_name(def_id);
        let name = item_name.as_str();
        let is_q = match name {
            "vdup_n_s8" | "vdup_n_u8" | "vdup_n_s16" | "vdup_n_u16" | "vdup_n_s32"
            | "vdup_n_u32" => false,
            "vdupq_n_s8" | "vdupq_n_u8" | "vdupq_n_s16" | "vdupq_n_u16" | "vdupq_n_s32"
            | "vdupq_n_u32" | "vdupq_n_s64" | "vdupq_n_u64" => true,
            _ => return None,
        };
        if tcx.crate_name(def_id.krate).as_str() != "core"
            || !rustc_middle::ty::print::with_no_trimmed_paths!(tcx.def_path_str(def_id))
                .contains("::neon::")
        {
            return None;
        }
        if is_q {
            let WzType::Ir(vty) = logical_ret_ty else {
                return None;
            };
            let (width, lane, _) = vty.vec_info()?;
            if width != wz_ir::VecWidth::V128 {
                return None;
            }
            let elem = match lane {
                wz_ir::LaneType::I8 => TypeId::I8,
                wz_ir::LaneType::I16 => TypeId::I16,
                wz_ir::LaneType::I32 => TypeId::I32,
                wz_ir::LaneType::I64 => TypeId::I64,
                _ => return None,
            };
            let s = self.ensure_scalar(scalar_arg, elem);
            let v = self.emit_inst(Opcode::VecSplat, vty, &[s.raw()], 0, InstFlags::NONE);
            return Some(self.ssa(v, vty));
        }
        let WzType::Agg(agg_id) = logical_ret_ty else {
            return None;
        };
        let (elem, count) = match self.cx.state.borrow().agg_types.get(agg_id.0 as usize) {
            Some(&AggTypeDef::SoftVec { elem, count })
                if matches!(elem, TypeId::I8 | TypeId::I16 | TypeId::I32)
                    && elem.byte_size(8).map(|b| u64::from(b) * count) == Some(8) =>
            {
                (elem, count as usize)
            }
            _ => return None,
        };
        let elem_val = if matches!(scalar_arg, WzValue::Const(_))
            && self.cx.val_ty(scalar_arg) == WzType::Ir(elem)
        {
            scalar_arg
        } else {
            let s = self.ensure_scalar(scalar_arg, elem);
            self.ssa(s, elem)
        };
        let elems = vec![elem_val; count];
        Some(
            self.cx
                .state
                .borrow_mut()
                .intern_agg_val(logical_ret_ty, elems),
        )
    }

    pub(super) fn load_with_flags(
        &mut self,
        ty: WzType,
        ptr: WzValue,
        align: Align,
        flags: InstFlags,
    ) -> WzValue {
        match ty {
            WzType::Void => WzValue::Zst,
            WzType::Ir(ir_ty) if ir_ty.is_memory_type() => {
                let mut st = self.cx.state.borrow_mut();
                let p = match Self::try_materialize_simple_in(&mut st, self.func, ptr) {
                    Some(v) => v,
                    None => {
                        drop(st);
                        let v = self.materialize_ir(ptr);
                        st = self.cx.state.borrow_mut();
                        v
                    }
                };
                let al = to_ir_align(align).bytes();
                let (_, res) = self.emit_val_in(
                    &mut st,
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
            WzType::Ir(multi_ty) if multi_ty.is_multi() => {
                let (elem, count) = multi_ty.multi_elements().unwrap();
                let (se, ae) = self.cx.state.borrow().type_size_align(WzType::Ir(elem));
                let stride = align_up(se, u64::from(ae));
                self.load_elements(ty, (WzType::Ir(elem), count.into(), stride), ptr, align, flags)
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
                        self.load_elements(ty, (elem, count, stride), ptr, align, flags)
                    }
                    AggTypeDef::SoftVec { elem, count } => {
                        // Use one exact-width load even for unaligned NEON groups.
                        if self.cx.target.arch == Arch::AArch64
                            && !flags.contains(InstFlags::VOLATILE)
                            && elem.is_int()
                            && self.is_packed_64bit_soft_vec(ty)
                        {
                            let bits = self.load_with_flags(WzType::Ir(TypeId::I64), ptr, align, flags);
                            return self.bitcast(bits, ty);
                        }
                        let esz = elem.byte_size(self.cx.target.pointer_bytes() as u32).unwrap_or(1);
                        self.load_elements(ty, (WzType::Ir(elem), count, esz.into()), ptr, align, flags)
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

    fn load_elements(
        &mut self,
        ty: WzType,
        (elem, count, stride): (WzType, u64, u64),
        ptr: WzValue,
        align: Align,
        flags: InstFlags,
    ) -> WzValue {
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

    pub(super) fn store_value_with_flags(
        &mut self,
        val: WzValue,
        ptr: WzValue,
        align: Align,
        flags: InstFlags,
    ) {
        if val == WzValue::Zst {
            return;
        }
        let val_ty = {
            let mut st = self.cx.state.borrow_mut();
            if !flags.contains(InstFlags::VOLATILE)
                && Self::is_undef_or_poison_value_in(&st, self.func, val)
            {
                return;
            }
            let val_ty = st.val_ty_in(val);
            if let WzType::Ir(ir_ty) = val_ty
                && ir_ty.is_memory_type()
            {
                let p = match Self::try_materialize_simple_in(&mut st, self.func, ptr) {
                    Some(v) => v,
                    None => {
                        drop(st);
                        let v = self.materialize_ir(ptr);
                        st = self.cx.state.borrow_mut();
                        v
                    }
                };
                let v = match Self::try_materialize_simple_in(&mut st, self.func, val) {
                    Some(v) => v,
                    None => {
                        drop(st);
                        let v = self.materialize_ir(val);
                        st = self.cx.state.borrow_mut();
                        v
                    }
                };
                let v = self.coerce_ir_value_in(&mut st, v, ir_ty);
                let al = to_ir_align(align).bytes();
                self.emit_void_in(&mut st, Opcode::Store, flags, &[p.raw(), v.raw(), al], 0);
                return;
            }
            val_ty
        };
        match val_ty {
            WzType::Void => {}
            WzType::Ir(ir_ty) if ir_ty.is_memory_type() => unreachable!(),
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
            WzType::Ir(multi_ty) if multi_ty.is_multi() => {
                let (elem, count) = multi_ty.multi_elements().unwrap();
                let (se, ae) = self.cx.state.borrow().type_size_align(WzType::Ir(elem));
                let stride = align_up(se, u64::from(ae));
                for idx in 0..u64::from(count) {
                    let off = idx * stride;
                    let ep = if off == 0 {
                        ptr
                    } else {
                        self.inbounds_ptradd(ptr, self.cx.const_usize(off))
                    };
                    let eal = align.restrict_for_offset(Size::from_bytes(off));
                    let e = self.extract_value(val, idx);
                    self.store_value_with_flags(e, ep, eal, flags);
                }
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

    pub(super) fn is_packed_64bit_soft_vec(&self, ty: WzType) -> bool {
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
            if let Some(packed) = self.pack_neon_splat(&elems, elem, dst_ty) {
                return packed;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_forward_address_promises_an_unwrapped_product() {
        assert_eq!(GepBounds::InsideForward.product_flags(), InstFlags::NUW);
        assert_eq!(GepBounds::Inside.product_flags(), InstFlags::NONE);
        assert_eq!(GepBounds::Unknown.product_flags(), InstFlags::NONE);
    }
}
