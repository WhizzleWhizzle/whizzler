//! Original clean-room MIR-to-`wz-ir` value, place, type, and ABI handle model.
//!
//! Defines [`ValRepr`], [`PlaceRef`], and [`PlaceProjector`] alongside the
//! lightweight `Copy` handles required by `rustc_codegen_ssa::traits::BackendTypes`.

use wz_ir::{Align, BlockId, FuncId, GlobalRef, Signature, SlotId, TypeId, ValueId};

/// Flat two-type lowering value representation (Spec 04 §2.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValRepr {
    /// Zero-sized types (`()`, `[T; 0]`, `PhantomData`, uninhabited markers).
    /// Produces zero IR instructions on load, store, copy, or pass.
    ZeroSized,

    /// Single SSA register value (`I1..I128`, `F16..F128`, `Ptr`, `V128/V256/V512`).
    Immediate(ValueId),

    /// Two-scalar aggregate matching `BackendRepr::ScalarPair`.
    Pair(ValueId, ValueId),

    /// Memory-backed aggregate, array, unsized value, or address-taken local.
    ByRef(PlaceRef),
}

/// Addressable memory location representation (Spec 04 §2.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaceRef {
    /// Directly backed by a function-local `wz-ir` stack slot at offset `0`.
    /// Avoids emitting `AddrOfSlot` until a memory op, projection, or address-of occurs.
    Stack(SlotId, Align),

    /// General addressable memory location with optional unsized metadata
    /// (slice element length or `dyn Trait` vtable pointer).
    Address {
        ptr: ValueId,
        meta: Option<ValueId>,
        align: Align,
    },
}

impl PlaceRef {
    /// Returns the known alignment of this place.
    #[inline]
    pub const fn align(self) -> Align {
        match self {
            Self::Stack(_, align) | Self::Address { align, .. } => align,
        }
    }

    /// Returns the unsized metadata value, if any.
    #[inline]
    pub const fn meta(self) -> Option<ValueId> {
        match self {
            Self::Stack(_, _) => None,
            Self::Address { meta, .. } => meta,
        }
    }
}

/// Pure, stateless projection alignment & offset helper (Spec 04 §2.2).
pub struct PlaceProjector;

impl PlaceProjector {
    /// Computes effective alignment when projecting by constant byte `delta`,
    /// clamped by `field_align` (never assuming stronger alignment than the container).
    #[inline]
    pub const fn offset_align(base_align: Align, delta: u64, field_align: Align) -> Align {
        let from_delta = Align::from_offset(delta);
        base_align.min(from_delta).min(field_align)
    }

    /// Computes effective alignment when indexing dynamically by `elem_stride`.
    #[inline]
    pub const fn index_align(base_align: Align, elem_stride: u64) -> Align {
        base_align.min(Align::from_offset(elem_stride))
    }

    /// Projects a [`PlaceRef`] by constant byte offset `delta`, preserving lazy
    /// [`PlaceRef::Stack`] when `delta == 0` and no metadata is attached.
    pub fn project_offset(
        place: PlaceRef,
        delta: u64,
        field_align: Align,
        materialize_slot: impl FnOnce(SlotId) -> ValueId,
        emit_ptr_offset: impl FnOnce(ValueId, u64) -> ValueId,
    ) -> PlaceRef {
        let eff_align = Self::offset_align(place.align(), delta, field_align);
        match place {
            PlaceRef::Stack(slot, _) if delta == 0 => PlaceRef::Stack(slot, eff_align),
            PlaceRef::Stack(slot, _) => {
                let base = materialize_slot(slot);
                let ptr = emit_ptr_offset(base, delta);
                PlaceRef::Address {
                    ptr,
                    meta: None,
                    align: eff_align,
                }
            }
            PlaceRef::Address { ptr, meta, .. } => {
                let ptr = if delta == 0 {
                    ptr
                } else {
                    emit_ptr_offset(ptr, delta)
                };
                PlaceRef::Address {
                    ptr,
                    meta,
                    align: eff_align,
                }
            }
        }
    }

    /// Projects a [`PlaceRef`] by a dynamic element index with `elem_stride`.
    pub fn project_index(
        place: PlaceRef,
        idx: ValueId,
        elem_stride: u64,
        materialize_slot: impl FnOnce(SlotId) -> ValueId,
        emit_scaled_offset: impl FnOnce(ValueId, ValueId, u64) -> ValueId,
    ) -> PlaceRef {
        let eff_align = Self::index_align(place.align(), elem_stride);
        let (base, meta) = match place {
            PlaceRef::Stack(slot, _) => (materialize_slot(slot), None),
            PlaceRef::Address { ptr, meta, .. } => (ptr, meta),
        };
        let ptr = emit_scaled_offset(base, idx, elem_stride);
        PlaceRef::Address {
            ptr,
            meta,
            align: eff_align,
        }
    }
}

/// Interned handle for non-primitive aggregate / non-native vector types.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AggTypeId(pub u32);

/// Definition of an interned aggregate or soft-vector type.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum AggTypeDef {
    /// Struct or ABI `CastTarget` layout with explicit field byte offsets.
    Struct {
        fields: Vec<(u64, WzType)>,
        size: u64,
        align: u32,
        packed: bool,
    },
    /// Homogeneous array `[elem; count]`.
    Array { elem: WzType, count: u64 },
    /// Non-native SIMD vector (e.g. `<4 x u8>`, `<2 x i32>`, `<3 x f32>`, `<16 x i64>`).
    SoftVec { elem: TypeId, count: u64 },
    /// Opaque memory blob of known byte size & alignment.
    Opaque { size: u64, align: u32 },
}

/// Lightweight `Copy` backend type implementing `BackendTypes::Type`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum WzType {
    /// Void (no value).
    Void,
    /// Native `wz-ir` scalar, pointer, vector, or 2-element pair type.
    Ir(TypeId),
    /// Interned aggregate, array, soft-vector, or opaque memory type.
    Agg(AggTypeId),
}

impl WzType {
    /// Returns the underlying native [`TypeId`] if `self` is [`Self::Ir`].
    #[inline]
    pub const fn as_ir(self) -> Option<TypeId> {
        match self {
            Self::Ir(ty) => Some(ty),
            _ => None,
        }
    }
}

/// Interned handle for a lowered function ABI signature (`BackendTypes::FunctionSignature`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct WzFnSig(pub u32);

/// Explicit ABI parameter lowering descriptor attached to a [`WzFnSigDef`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParamAbi {
    /// Hidden indirect return pointer (`sret`).
    SRet { align: u32 },
    /// Single direct scalar/vector register value (with optional zext/sext).
    Direct {
        ir_ty: TypeId,
        zext: bool,
        sext: bool,
        nonnull: bool,
        noalias: bool,
        readonly: bool,
    },
    /// Indirect by-value parameter (`on_stack: true` => `byval`, `false` => caller slot pointer).
    ByVal {
        size: u64,
        align: u32,
        on_stack: bool,
        noalias: bool,
        readonly: bool,
    },
    /// Cast-target register sequence expanded into `units.len()` consecutive IR parameters.
    Cast {
        cast_ty: WzType,
        units: Vec<TypeId>,
        offsets: Vec<u64>,
    },
}

/// Explicit ABI return lowering descriptor attached to a [`WzFnSigDef`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RetAbi {
    /// Void / ignored return.
    Void,
    /// Indirect return through `ParamAbi::SRet` (param 0).
    Indirect { align: u32 },
    /// Single direct IR return value.
    Direct {
        ir_ty: TypeId,
        zext: bool,
        sext: bool,
    },
    /// Two-value direct IR return (`ScalarPair` or 2-unit `CastTarget`).
    Pair(TypeId, TypeId),
    /// 3- or 4-unit homogeneous direct IR return (e.g., ARM64 AAPCS64 HFA/HVA
    /// such as `CGRect` / `[f64; 4]` returned in `d0..d3`).
    MultiDirect { elem: TypeId, count: u8 },
    /// Multi-unit `CastTarget` (>4 units, heterogeneous, or non-native SIMD direct return).
    /// Lowered via an implicit hidden sret pointer in `wz-ir`.
    MultiCastSret {
        cast_ty: WzType,
        units: Vec<TypeId>,
        offsets: Vec<u64>,
        size: u64,
        align: u32,
    },
}

/// Complete lowered signature stored per [`WzFnSig`] in `WzCodegenCx`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WzFnSigDef {
    /// Verified `wz-ir` signature (direct params & `<= 2` direct returns).
    pub ir_sig: Signature,
    /// Mapping from each `rustc_codegen_ssa` logical `llarg_idx` to `(ir_param_start, ir_param_len, WzType)`.
    pub logical_params: Vec<(usize, usize, WzType)>,
    /// Detailed wz-mir ABI bookkeeping for every parameter (value packing/unpacking).
    /// Backends MUST read `ir_sig.param_attrs` / `ir_sig.ret_attrs` instead: the
    /// `wz_ir::Signature` is the source of truth for `sret` / `byval` / `zext` / `sext`.
    pub param_abis: Vec<ParamAbi>,
    /// Return ABI descriptor.
    pub ret_abi: RetAbi,
    /// Original `rustc_codegen_ssa` return `WzType` (for `val_ty` of call results).
    pub logical_ret_ty: WzType,
    /// Fixed argument count boundary for variadic calls (required on `AppleAapcs64`).
    pub fixed_arg_count: Option<u16>,
    /// Whether an extra hidden sret pointer was prepended purely for >2-unit `CastTarget` returns.
    pub synthetic_sret: bool,
}

/// Interned handle for a compile-time constant stored in `WzCodegenCx`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct ConstId(pub u32);

/// Interned handle for an SSA compound aggregate/pair/soft-vector value.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AggValId(pub u32);

/// Compile-time constant definition interned in `WzCodegenCx`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ConstDef {
    Int {
        ty: TypeId,
        bits: u128,
    },
    Float {
        ty: TypeId,
        bits: u128,
    },
    Zero(WzType),
    Undef(WzType),
    Poison(WzType),
    NullPtr,
    IntToPtr {
        addr: u128,
    },
    GlobalAddr {
        gref: GlobalRef,
        offset: i64,
    },
    Vec {
        ty: TypeId,
        payload: Box<([u8; 64], u8)>,
    },
    Struct {
        ty: WzType,
        fields: Vec<WzValue>,
        packed: bool,
    },
    SoftVec {
        ty: WzType,
        elems: Vec<WzValue>,
    },
    Zst,
}

/// SSA compound value interned in `WzCodegenCx` (used for `Pair`, multi-unit `CastTarget`,
/// and `SoftVec` values manipulated via `insert_value`/`extract_value` or lane ops).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AggValDef {
    pub ty: WzType,
    pub elems: Vec<WzValue>,
}

/// Lightweight `Copy` value handle implementing `BackendTypes::Value`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum WzValue {
    /// Zero-sized / void value.
    Zst,
    /// SSA register value defined inside `func`.
    Ssa {
        func: FuncId,
        val: ValueId,
        ty: WzType,
    },
    /// Lazy stack-slot pointer (avoids premature `AddrOfSlot`; preserves exact `SlotId` for lifetimes).
    SlotAddr {
        func: FuncId,
        slot: SlotId,
        align: Align,
    },
    /// Module-level / compile-time constant (materialized on demand in function `bb0`).
    Const(ConstId),
    /// Compound SSA aggregate / pair / soft-vector value.
    Agg(AggValId),
}

/// Basic block handle (`BackendTypes::BasicBlock`) carrying its owning [`FuncId`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct WzBasicBlock {
    pub func: FuncId,
    pub block: BlockId,
}

/// Exception-handling funclet handle (`BackendTypes::Funclet`) for Windows MSVC SEH.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WzFunclet {
    pub pad_token: WzValue,
}

/// Debug scope handle (`BackendTypes::DIScope`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct WzDebugScope(pub u32);

/// Debug source location handle (`BackendTypes::DILocation`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct WzDebugLoc(pub u32);

/// Debug variable handle (`BackendTypes::DIVariable`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct WzDebugVar(pub u32);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn place_projector_preserves_lazy_stack_at_zero_and_clamps_align() {
        let stack = PlaceRef::Stack(SlotId::new(3), Align::EIGHT);
        let p0 = PlaceProjector::project_offset(
            stack,
            0,
            Align::FOUR,
            |_| unreachable!("zero offset should stay lazy"),
            |_, _| unreachable!(),
        );
        assert_eq!(p0, PlaceRef::Stack(SlotId::new(3), Align::FOUR));

        let mut materialized = false;
        let mut offset_emitted = 0u64;
        let p1 = PlaceProjector::project_offset(
            stack,
            6,
            Align::EIGHT,
            |s| {
                materialized = true;
                assert_eq!(s, SlotId::new(3));
                ValueId::new(10)
            },
            |base, delta| {
                assert_eq!(base, ValueId::new(10));
                offset_emitted = delta;
                ValueId::new(11)
            },
        );
        assert!(materialized);
        assert_eq!(offset_emitted, 6);
        // Offset 6 has trailing-zero alignment 2, clamped against base 8 and field 8 -> 2.
        assert_eq!(
            p1,
            PlaceRef::Address {
                ptr: ValueId::new(11),
                meta: None,
                align: Align::TWO,
            }
        );
    }

    #[test]
    fn place_projector_index_computes_stride_alignment() {
        let addr = PlaceRef::Address {
            ptr: ValueId::new(1),
            meta: Some(ValueId::new(2)),
            align: Align::SIXTEEN,
        };
        let projected = PlaceProjector::project_index(
            addr,
            ValueId::new(3),
            12,
            |_| unreachable!(),
            |base, idx, stride| {
                assert_eq!(base, ValueId::new(1));
                assert_eq!(idx, ValueId::new(3));
                assert_eq!(stride, 12);
                ValueId::new(9)
            },
        );
        // gcd(16, 12) = 4.
        assert_eq!(
            projected,
            PlaceRef::Address {
                ptr: ValueId::new(9),
                meta: Some(ValueId::new(2)),
                align: Align::FOUR,
            }
        );
    }
}
