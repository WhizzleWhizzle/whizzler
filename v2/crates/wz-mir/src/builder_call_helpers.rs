//! Call-target resolution and scalar type helpers split out of `builder.rs`.

use wz_ir::{FuncId, GlobalRef, InstFlags, Module, Opcode, TypeId, ValueFlags};

use crate::repr::{ConstDef, WzValue};

/// Resolve a direct callee `FuncId` from either a constant global function address
/// or a same-function SSA `AddrOfGlobal` instruction defining a function pointer.
pub(super) fn resolve_direct_call_func(
    fn_val: WzValue,
    cur_func: FuncId,
    consts: &[ConstDef],
    module: &Module,
) -> Option<FuncId> {
    match fn_val {
        WzValue::Const(cid) => match consts[cid.0 as usize] {
            ConstDef::GlobalAddr {
                gref: GlobalRef::Func(fid),
                offset: 0,
            } => Some(fid),
            _ => None,
        },
        WzValue::Ssa { func, val, .. } if func == cur_func => {
            module.defined_func(cur_func).and_then(|f| {
                let meta = f.value_meta(val)?;
                if meta.flags.contains(ValueFlags::IS_PARAM) {
                    return None;
                }
                let def_inst = f.insts.get(meta.def as usize)?;
                if def_inst.op == Opcode::AddrOfGlobal
                    && def_inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
                {
                    f.inst_raw_operands(def_inst)
                        .first()
                        .copied()
                        .map(FuncId)
                } else {
                    None
                }
            })
        }
        _ => None,
    }
}

#[inline]
pub(super) const fn int_ty_for_bits(bits: u32) -> Option<TypeId> {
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

impl super::WzBuilder<'_, '_> {
    /// Broadcast a repeated scalar without a tree of per-lane shifts and ORs.
    pub(super) fn pack_neon_splat(
        &mut self,
        lanes: &[WzValue],
        elem: TypeId,
        dst: TypeId,
    ) -> Option<wz_ir::ValueId> {
        if self.cx.target.arch != wz_target::Arch::AArch64 || dst != TypeId::I64 {
            return None;
        }
        let vty = match (elem, lanes.len()) {
            (TypeId::I8, 8) => TypeId::V128_I8,
            (TypeId::I16, 4) => TypeId::V128_I16,
            (TypeId::I32, 2) => TypeId::V128_I32,
            _ => return None,
        };
        let first = lanes[0];
        if !lanes[1..].iter().all(|&x| x == first) {
            return None;
        }
        let scalar = self.ensure_scalar(first, elem);
        let vec = self.emit_inst(Opcode::VecSplat, vty, &[scalar.raw()], 0, InstFlags::NONE);
        let bits = self.emit_inst(
            Opcode::Bitcast,
            TypeId::V128_I64,
            &[vec.raw()],
            0,
            InstFlags::NONE,
        );
        Some(self.emit_inst(
            Opcode::VecExtractLane,
            dst,
            &[bits.raw()],
            0,
            InstFlags::NONE,
        ))
    }

    /// Attaches a non-wrapping, strictly-narrower Rust ABI `WrappingRange` to an integer SSA value.
    pub(super) fn apply_int_range(&mut self, val: WzValue, range: rustc_abi::WrappingRange) {
        if !self.cx.emit_opt_meta || range.start > range.end {
            return;
        }
        if let WzValue::Ssa { func, val: vid, .. } = val {
            let mut st = self.cx.state.borrow_mut();
            if let Some(f) = st.module.defined_func_mut(func)
                && let Some(meta) = f.value_meta(vid)
                && let Some(bits) = meta.ty.int_bits()
            {
                let claimed = meta.flags.contains(ValueFlags::IS_PARAM)
                    || f.inst_links
                        .get(meta.def as usize)
                        .is_some_and(|l| l.block.is_valid());
                if !claimed {
                    return;
                }
                let max_val = if bits == 128 {
                    u128::MAX
                } else {
                    (1u128 << bits) - 1
                };
                if range.end <= max_val && (range.start > 0 || range.end < max_val) {
                    f.set_value_range(vid, wz_ir::ValueRange::new(range.start, range.end));
                }
            }
        }
    }

    /// Marks a loaded pointer scalar with `ValueFlags::NON_NULL` or an integer scalar with
    /// `func.value_ranges` when its rustc ABI `valid_range` is strictly narrower than full width.
    pub(super) fn apply_scalar_nonnull(&mut self, loaded: WzValue, scalar: rustc_abi::Scalar) {
        if !self.cx.emit_opt_meta || scalar.is_always_valid(self.cx) {
            return;
        }
        let range = scalar.valid_range(self.cx);
        match scalar.primitive() {
            rustc_abi::Primitive::Pointer(_) if !range.contains(0) => {
                if let WzValue::Ssa { func, val, .. } = loaded {
                    let mut st = self.cx.state.borrow_mut();
                    if let Some(f) = st.module.defined_func_mut(func)
                        && let Some(meta) = f.values.get_mut(val.index())
                        && meta.ty == TypeId::PTR
                    {
                        meta.flags = meta.flags.union(ValueFlags::NON_NULL);
                    }
                }
            }
            rustc_abi::Primitive::Int(..) => {
                self.apply_int_range(loaded, range);
            }
            _ => {}
        }
    }

    /// Propagates rustc ABI `NonNull` and integer `valid_range` return metadata onto direct or
    /// pair call/invoke results.
    pub(super) fn apply_call_return_nonnull<'tcx>(
        &mut self,
        fn_abi: Option<&rustc_target::callconv::FnAbi<'tcx, rustc_middle::ty::Ty<'tcx>>>,
        ret: WzValue,
    ) {
        if !self.cx.emit_opt_meta {
            return;
        }
        let Some(abi) = fn_abi else {
            return;
        };
        let scalar_ptr_nonnull = |sc: rustc_abi::Scalar| -> bool {
            !sc.is_always_valid(self.cx)
                && matches!(sc.primitive(), rustc_abi::Primitive::Pointer(_))
                && !sc.valid_range(self.cx).contains(0)
        };
        let scalar_int_range = |sc: rustc_abi::Scalar| -> Option<rustc_abi::WrappingRange> {
            (!sc.is_always_valid(self.cx)
                && matches!(sc.primitive(), rustc_abi::Primitive::Int(..)))
            .then(|| sc.valid_range(self.cx))
        };
        let mark_ptr = |module: &mut Module, v: WzValue| {
            if let WzValue::Ssa { func, val, .. } = v
                && let Some(f) = module.defined_func_mut(func)
                && let Some(meta) = f.values.get_mut(val.index())
                && meta.ty == TypeId::PTR
            {
                meta.flags = meta.flags.union(ValueFlags::NON_NULL);
            }
        };
        match &abi.ret.mode {
            rustc_target::callconv::PassMode::Direct(attrs) => {
                let nonnull = attrs.contains(rustc_target::callconv::ArgAttribute::NonNull)
                    || matches!(
                        abi.ret.layout.backend_repr,
                        rustc_abi::BackendRepr::Scalar(sc) if scalar_ptr_nonnull(sc)
                    );
                if nonnull {
                    let mut st = self.cx.state.borrow_mut();
                    mark_ptr(&mut st.module, ret);
                } else if let rustc_abi::BackendRepr::Scalar(sc) = abi.ret.layout.backend_repr
                    && let Some(vr) = scalar_int_range(sc)
                {
                    self.apply_int_range(ret, vr);
                }
            }
            rustc_target::callconv::PassMode::Pair(a_attrs, b_attrs) => {
                let (sc_a, sc_b, rng_a, rng_b) = match abi.ret.layout.backend_repr {
                    rustc_abi::BackendRepr::ScalarPair { a, b, .. } => (
                        scalar_ptr_nonnull(a),
                        scalar_ptr_nonnull(b),
                        scalar_int_range(a),
                        scalar_int_range(b),
                    ),
                    _ => (false, false, None, None),
                };
                let nn_a =
                    a_attrs.contains(rustc_target::callconv::ArgAttribute::NonNull) || sc_a;
                let nn_b =
                    b_attrs.contains(rustc_target::callconv::ArgAttribute::NonNull) || sc_b;
                if (nn_a || nn_b || rng_a.is_some() || rng_b.is_some())
                    && let WzValue::Agg(agg_id) = ret
                {
                    let elems: Option<(WzValue, WzValue)> = {
                        let st = self.cx.state.borrow();
                        st.agg_vals
                            .get(agg_id.0 as usize)
                            .filter(|av| av.elems.len() == 2)
                            .map(|av| (av.elems[0], av.elems[1]))
                    };
                    if let Some((e0, e1)) = elems {
                        if nn_a || nn_b {
                            let mut st = self.cx.state.borrow_mut();
                            if nn_a {
                                mark_ptr(&mut st.module, e0);
                            }
                            if nn_b {
                                mark_ptr(&mut st.module, e1);
                            }
                        }
                        if let Some(vr) = rng_a {
                            self.apply_int_range(e0, vr);
                        }
                        if let Some(vr) = rng_b {
                            self.apply_int_range(e1, vr);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}
