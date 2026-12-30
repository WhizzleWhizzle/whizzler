//! Constant and static data lowering (`ConstCodegenMethods`, `StaticCodegenMethods`).
//!
//! Converts `rustc` compile-time constants, `ConstAllocation` memory blobs, vtables,
//! string slices, and statics into `wz-ir` [`DataObject`]s with exact [`DataReloc`]s
//! and BLAKE3 content-addressed `.rodata` deduplication.

use rustc_abi::{self as abi, HasDataLayout, Size};
use rustc_codegen_ssa::traits::{
    BaseTypeCodegenMethods, ConstCodegenMethods, MiscCodegenMethods, StaticCodegenMethods,
};
use rustc_hir::def_id::DefId;
use rustc_middle::mir::interpret::{AllocId, ConstAllocation, GlobalAlloc, Scalar};
use rustc_session::PointerAuthSchema;
use wz_ir::{
    DataId, DataReloc, DataRelocKind, DataSection, GlobalRef, Linkage, TypeId, Visibility,
};

use crate::cx::{WzCodegenCx, align_up};
use crate::repr::{AggTypeDef, ConstDef, WzType, WzValue};
use crate::types::scalar_to_lane;

impl<'tcx> WzCodegenCx<'tcx> {
    /// Resolves a `rustc` [`AllocId`] to a [`GlobalRef`] (function or static data object).
    pub fn resolve_alloc_id(&self, alloc_id: AllocId) -> GlobalRef {
        if let Some(&gref) = self.alloc_id_cache.borrow().get(&alloc_id) {
            return gref;
        }
        let gref = match self.tcx.global_alloc(alloc_id) {
            GlobalAlloc::Function { instance } => GlobalRef::Func(self.get_fn(instance)),
            GlobalAlloc::Static(def_id) => GlobalRef::Data(self.static_data(def_id)),
            GlobalAlloc::Memory(alloc) => {
                GlobalRef::Data(self.intern_const_allocation(alloc, None))
            }
            GlobalAlloc::VTable(ty, dyn_ty) => {
                let principal = dyn_ty
                    .principal()
                    .map(|p| self.tcx.instantiate_bound_regions_with_erased(p));
                let vtable_alloc_id = self.tcx.vtable_allocation((ty, principal));
                let vtable_alloc = self.tcx.global_alloc(vtable_alloc_id).unwrap_memory();
                GlobalRef::Data(self.intern_const_allocation(vtable_alloc, Some("vtable")))
            }
            GlobalAlloc::TypeId { ty } => {
                let hash = self.tcx.type_id_hash(ty).as_u128();
                let bytes = hash.to_le_bytes().to_vec();
                GlobalRef::Data(self.intern_rodata_bytes(&bytes, 8, &[], Some("typeid")))
            }
        };
        self.alloc_id_cache.borrow_mut().insert(alloc_id, gref);
        gref
    }

    /// Lowers a `ConstAllocation` (bytes + nested pointer provenances) into `(bytes, relocs, align)`.
    pub fn lower_const_allocation(
        &self,
        alloc: ConstAllocation<'_>,
    ) -> (Vec<u8>, Vec<DataReloc>, u32) {
        let inner = alloc.inner();
        let align = (inner.align.bytes() as u32).max(1);
        let ptr_bytes = self.data_layout().pointer_size().bytes() as usize;
        let mut bytes = inner
            .inspect_with_uninit_and_ptr_outside_interpreter(0..inner.len())
            .to_vec();
        let mut relocs = Vec::new();

        for &(offset, prov) in inner.provenance().ptrs().iter() {
            // `GlobalAlloc::TypeId` provenance tags compile-time `TypeId` hash bytes in
            // `ConstAllocation` (not a runtime symbol relocation); preserve the raw bytes as-is.
            let galloc = self.tcx.global_alloc(prov.alloc_id());
            if matches!(galloc, GlobalAlloc::TypeId { .. }) {
                continue;
            }
            let off = offset.bytes() as usize;
            let addend = if off + ptr_bytes <= bytes.len() {
                let val = match ptr_bytes {
                    4 => u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as i32 as i64,
                    8 => u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()) as i64,
                    _ => 0,
                };
                // Zero the raw bytes at relocation slot so wz-obj and wz-ir::Interpreter
                // both observe clean relocation-resolved values.
                bytes[off..off + ptr_bytes].fill(0);
                val
            } else {
                0
            };
            // Constant ZST allocations (`&() as *const ()`, etc.) do not emit data
            // objects — materialize their aligned dangling address directly as bytes.
            if let GlobalAlloc::Memory(zalloc) = galloc
                && zalloc.inner().len() == 0
                && off + ptr_bytes <= bytes.len()
            {
                let addr = zalloc.inner().align.bytes().wrapping_add(addend as u64);
                bytes[off..off + ptr_bytes].copy_from_slice(&addr.to_le_bytes()[..ptr_bytes]);
                continue;
            }
            let target = self.resolve_alloc_id(prov.alloc_id());
            relocs.push(DataReloc {
                offset: offset.bytes() as u32,
                target,
                addend,
                kind: DataRelocKind::AbsPtr,
            });
        }

        (bytes, relocs, align)
    }

    /// Interns an immutable read-only byte + relocation blob via BLAKE3 content hash.
    pub fn intern_rodata_bytes(
        &self,
        bytes: &[u8],
        align: u32,
        relocs: &[DataReloc],
        kind: Option<&str>,
    ) -> DataId {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"wz-rodata-v1\0");
        hasher.update(&align.to_le_bytes());
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
        hasher.update(&(relocs.len() as u64).to_le_bytes());
        for r in relocs {
            hasher.update(&r.offset.to_le_bytes());
            match r.target {
                GlobalRef::Data(did) => {
                    hasher.update(&[0u8]);
                    hasher.update(&did.raw().to_le_bytes());
                }
                GlobalRef::Func(fid) => {
                    hasher.update(&[1u8]);
                    hasher.update(&fid.raw().to_le_bytes());
                }
            }
            hasher.update(&r.addend.to_le_bytes());
            hasher.update(&[r.kind as u8]);
        }
        let digest = *hasher.finalize().as_bytes();

        let mut st = self.state.borrow_mut();
        if let Some(&existing) = st.rodata_dedup.get(&digest) {
            // Upgrade alignment if a later consumer requires stricter alignment.
            let obj = &mut st.module.data_objects[existing.index()];
            if align > obj.align {
                obj.align = align;
            }
            return existing;
        }
        let name = match kind {
            Some("str" | "vtable" | "typeid" | "rodata") => st.next_anon_name(kind.unwrap()),
            Some(other) => st.next_anon_name(&format!("rodata_{other}")),
            None => st.next_anon_name("rodata"),
        };
        let did = st.module.add_data_object(
            name.clone(),
            align.max(1),
            DataSection::Rodata,
            bytes.to_vec(),
        );
        {
            let obj = &mut st.module.data_objects[did.index()];
            obj.linkage = Linkage::Internal;
            obj.visibility = Visibility::Hidden;
            obj.writable = false;
            obj.relocs.extend_from_slice(relocs);
        }
        st.data_by_name.insert(name, did);
        st.rodata_dedup.insert(digest, did);
        did
    }

    /// Interns a `ConstAllocation` as a deduplicated immutable `.rodata` `DataObject`
    /// (or a dedicated writable `.data`/`.bss` `DataObject` when the allocation is mutable).
    pub fn intern_const_allocation(
        &self,
        alloc: ConstAllocation<'_>,
        kind: Option<&str>,
    ) -> DataId {
        let (bytes, relocs, align) = self.lower_const_allocation(alloc);
        if alloc.inner().mutability == rustc_ast::Mutability::Mut {
            let all_zero = relocs.is_empty() && bytes.iter().all(|&b| b == 0);
            let section = if all_zero {
                DataSection::Bss
            } else {
                DataSection::Data
            };
            let prefix = kind.unwrap_or("mutdata");
            let mut st = self.state.borrow_mut();
            let name = st.next_anon_name(prefix);
            let did = st
                .module
                .add_data_object(name.clone(), align.max(1), section, bytes);
            {
                let obj = &mut st.module.data_objects[did.index()];
                obj.linkage = Linkage::Internal;
                obj.visibility = Visibility::Hidden;
                obj.writable = true;
                obj.relocs = relocs;
            }
            st.data_by_name.insert(name, did);
            return did;
        }
        self.intern_rodata_bytes(&bytes, align, &relocs, kind)
    }

    /// Attempts to extract raw little-endian scalar bytes for packing constant vectors.
    fn const_scalar_bytes(&self, val: WzValue) -> Option<(TypeId, Vec<u8>)> {
        let WzValue::Const(cid) = val else {
            return None;
        };
        let st = self.state.borrow();
        match &st.consts[cid.0 as usize] {
            ConstDef::Int { ty, bits } => {
                let sz = ty.byte_size(self.target.pointer_bytes() as u32)? as usize;
                Some((*ty, bits.to_le_bytes()[..sz].to_vec()))
            }
            ConstDef::Float { ty, bits } => {
                let sz = ty.byte_size(self.target.pointer_bytes() as u32)? as usize;
                Some((*ty, bits.to_le_bytes()[..sz].to_vec()))
            }
            ConstDef::Zero(WzType::Ir(ty))
            | ConstDef::Undef(WzType::Ir(ty))
            | ConstDef::Poison(WzType::Ir(ty)) => {
                let sz = ty.byte_size(self.target.pointer_bytes() as u32)? as usize;
                Some((*ty, vec![0u8; sz]))
            }
            _ => None,
        }
    }
}

impl<'tcx> ConstCodegenMethods for WzCodegenCx<'tcx> {
    fn const_null(&self, t: Self::Type) -> Self::Value {
        match t {
            WzType::Void => WzValue::Zst,
            WzType::Ir(TypeId::PTR) => self.state.borrow_mut().intern_const(ConstDef::NullPtr),
            WzType::Ir(ir) if ir.is_int() => self
                .state
                .borrow_mut()
                .intern_const(ConstDef::Int { ty: ir, bits: 0 }),
            WzType::Ir(ir) if ir.is_float() => self
                .state
                .borrow_mut()
                .intern_const(ConstDef::Float { ty: ir, bits: 0 }),
            other => self.state.borrow_mut().intern_const(ConstDef::Zero(other)),
        }
    }

    fn const_undef(&self, t: Self::Type) -> Self::Value {
        if t == WzType::Void {
            return WzValue::Zst;
        }
        self.state.borrow_mut().intern_const(ConstDef::Undef(t))
    }

    fn const_poison(&self, t: Self::Type) -> Self::Value {
        if t == WzType::Void {
            return WzValue::Zst;
        }
        self.state.borrow_mut().intern_const(ConstDef::Poison(t))
    }

    fn const_bool(&self, val: bool) -> Self::Value {
        self.state.borrow_mut().intern_const(ConstDef::Int {
            ty: TypeId::I1,
            bits: u128::from(val),
        })
    }

    fn const_i8(&self, i: i8) -> Self::Value {
        self.state.borrow_mut().intern_const(ConstDef::Int {
            ty: TypeId::I8,
            bits: (i as u8) as u128,
        })
    }

    fn const_i16(&self, i: i16) -> Self::Value {
        self.state.borrow_mut().intern_const(ConstDef::Int {
            ty: TypeId::I16,
            bits: (i as u16) as u128,
        })
    }

    fn const_i32(&self, i: i32) -> Self::Value {
        self.state.borrow_mut().intern_const(ConstDef::Int {
            ty: TypeId::I32,
            bits: (i as u32) as u128,
        })
    }

    fn const_i64(&self, i: i64) -> Self::Value {
        self.state.borrow_mut().intern_const(ConstDef::Int {
            ty: TypeId::I64,
            bits: (i as u64) as u128,
        })
    }

    fn const_int(&self, t: Self::Type, i: i64) -> Self::Value {
        self.const_uint_big(t, (i as i128) as u128)
    }

    fn const_u8(&self, i: u8) -> Self::Value {
        self.state.borrow_mut().intern_const(ConstDef::Int {
            ty: TypeId::I8,
            bits: u128::from(i),
        })
    }

    fn const_u32(&self, i: u32) -> Self::Value {
        self.state.borrow_mut().intern_const(ConstDef::Int {
            ty: TypeId::I32,
            bits: u128::from(i),
        })
    }

    fn const_u64(&self, i: u64) -> Self::Value {
        self.state.borrow_mut().intern_const(ConstDef::Int {
            ty: TypeId::I64,
            bits: u128::from(i),
        })
    }

    fn const_u128(&self, i: u128) -> Self::Value {
        self.state.borrow_mut().intern_const(ConstDef::Int {
            ty: TypeId::I128,
            bits: i,
        })
    }

    fn const_usize(&self, i: u64) -> Self::Value {
        let ty = self.type_isize();
        self.const_uint(ty, i)
    }

    fn const_uint(&self, t: Self::Type, i: u64) -> Self::Value {
        self.const_uint_big(t, u128::from(i))
    }

    fn const_uint_big(&self, t: Self::Type, u: u128) -> Self::Value {
        match t {
            WzType::Ir(TypeId::PTR) => {
                if u == 0 {
                    self.state.borrow_mut().intern_const(ConstDef::NullPtr)
                } else {
                    self.state
                        .borrow_mut()
                        .intern_const(ConstDef::IntToPtr { addr: u })
                }
            }
            WzType::Ir(ir) if ir.is_int() => {
                let bits = match ir.int_bits() {
                    Some(128) => u,
                    Some(w) => u & ((1u128 << w) - 1),
                    None => u,
                };
                self.state
                    .borrow_mut()
                    .intern_const(ConstDef::Int { ty: ir, bits })
            }
            WzType::Ir(ir) if ir.is_float() => self
                .state
                .borrow_mut()
                .intern_const(ConstDef::Float { ty: ir, bits: u }),
            _ => self.const_null(t),
        }
    }

    fn const_real(&self, t: Self::Type, val: f64) -> Self::Value {
        let ir = t.as_ir().unwrap_or(TypeId::F64);
        let bits = match ir {
            TypeId::F32 => u128::from((val as f32).to_bits()),
            TypeId::F64 => u128::from(val.to_bits()),
            TypeId::F16 => u128::from(f32_to_f16_bits(val as f32)),
            TypeId::F128 => wz_ir::interp::f64_to_f128_bits(val),
            _ => u128::from(val.to_bits()),
        };
        self.state
            .borrow_mut()
            .intern_const(ConstDef::Float { ty: ir, bits })
    }

    fn const_str(&self, s: &str) -> (Self::Value, Self::Value) {
        let did = self.intern_rodata_bytes(s.as_bytes(), 1, &[], Some("str"));
        let ptr = self.state.borrow_mut().intern_const(ConstDef::GlobalAddr {
            gref: GlobalRef::Data(did),
            offset: 0,
        });
        let len = self.const_usize(s.len() as u64);
        (ptr, len)
    }

    fn const_struct(&self, elts: &[Self::Value], packed: bool) -> Self::Value {
        let mut fields = Vec::with_capacity(elts.len());
        let mut offset = 0u64;
        let mut max_align = 1u32;
        {
            let st = self.state.borrow();
            for &e in elts {
                let ety = self.val_ty_with_state(&st, e);
                let (sz, al) = st.type_size_align(ety);
                let field_align = if packed { 1 } else { al };
                offset = align_up(offset, field_align as u64);
                fields.push((offset, ety));
                offset += sz;
                max_align = max_align.max(field_align);
            }
        }
        let total_size = if packed {
            offset
        } else {
            align_up(offset, max_align as u64)
        };
        let ty = self.state.borrow_mut().intern_agg_type(AggTypeDef::Struct {
            fields,
            size: total_size,
            align: max_align,
            packed,
        });
        self.state.borrow_mut().intern_const(ConstDef::Struct {
            ty,
            fields: elts.to_vec(),
            packed,
        })
    }

    fn const_vector(&self, elts: &[Self::Value]) -> Self::Value {
        if elts.is_empty() {
            return WzValue::Zst;
        }
        let elem_ty = self.val_ty(elts[0]);
        let elem_ir = elem_ty.as_ir().unwrap_or(TypeId::I8);
        let count = elts.len() as u64;
        let vec_ty = self.vector_type(elem_ir, count);

        if let WzType::Ir(ir_vec) = vec_ty
            && let Some((width, lane, _)) = ir_vec.vec_info()
            && scalar_to_lane(elem_ir) == Some(lane)
        {
            let mut raw = [0u8; 64];
            let mut cursor = 0usize;
            let mut all_const = true;
            for &e in elts {
                if let Some((_, bytes)) = self.const_scalar_bytes(e) {
                    let end = cursor + bytes.len();
                    if end <= width.bytes() as usize {
                        raw[cursor..end].copy_from_slice(&bytes);
                        cursor = end;
                    } else {
                        all_const = false;
                        break;
                    }
                } else {
                    all_const = false;
                    break;
                }
            }
            if all_const && cursor == width.bytes() as usize {
                return self.state.borrow_mut().intern_const(ConstDef::Vec {
                    ty: ir_vec,
                    payload: Box::new((raw, width.bytes() as u8)),
                });
            }
        }

        self.state.borrow_mut().intern_const(ConstDef::SoftVec {
            ty: vec_ty,
            elems: elts.to_vec(),
        })
    }

    fn const_to_opt_uint(&self, v: Self::Value) -> Option<u64> {
        let u = self.const_to_opt_u128(v, false)?;
        u64::try_from(u).ok()
    }

    fn const_to_opt_u128(&self, v: Self::Value, sign_ext: bool) -> Option<u128> {
        let WzValue::Const(cid) = v else {
            return None;
        };
        let st = self.state.borrow();
        match &st.consts[cid.0 as usize] {
            ConstDef::Int { ty, bits } => {
                let w = ty.int_bits()?;
                if sign_ext && w < 128 {
                    let shift = 128 - w;
                    Some(((((*bits) << shift) as i128) >> shift) as u128)
                } else {
                    Some(*bits)
                }
            }
            ConstDef::Zero(WzType::Ir(ty)) if ty.is_int() || ty.is_ptr() => Some(0),
            ConstDef::NullPtr => Some(0),
            ConstDef::IntToPtr { addr } => Some(*addr),
            _ => None,
        }
    }

    fn scalar_to_backend_with_pac(
        &self,
        cv: Scalar,
        _layout: abi::Scalar,
        llty: Self::Type,
        _schema: Option<&PointerAuthSchema>,
    ) -> Self::Value {
        match cv {
            Scalar::Int(int) => {
                let bits = int.to_bits(int.size());
                match llty {
                    WzType::Ir(TypeId::PTR) => {
                        if bits == 0 {
                            self.state.borrow_mut().intern_const(ConstDef::NullPtr)
                        } else {
                            self.state
                                .borrow_mut()
                                .intern_const(ConstDef::IntToPtr { addr: bits })
                        }
                    }
                    WzType::Ir(ir) if ir.is_float() => self
                        .state
                        .borrow_mut()
                        .intern_const(ConstDef::Float { ty: ir, bits }),
                    WzType::Ir(ir) if ir.is_int() => {
                        let masked = match ir.int_bits() {
                            Some(128) => bits,
                            Some(w) => bits & ((1u128 << w) - 1),
                            None => bits,
                        };
                        self.state.borrow_mut().intern_const(ConstDef::Int {
                            ty: ir,
                            bits: masked,
                        })
                    }
                    _ => self.const_uint_big(llty, bits),
                }
            }
            Scalar::Ptr(ptr, _size) => {
                let (prov, offset) = ptr.prov_and_relative_offset();
                let galloc = self.tcx.global_alloc(prov.alloc_id());
                if let Some(raw_addr) = match galloc {
                    GlobalAlloc::TypeId { .. } => Some(offset.bytes() as u128),
                    GlobalAlloc::Memory(alloc) if alloc.inner().len() == 0 => {
                        let ptr_bits = self.data_layout().pointer_size().bits();
                        let mask = if ptr_bits >= 128 {
                            u128::MAX
                        } else {
                            (1u128 << ptr_bits) - 1
                        };
                        Some(
                            (alloc.inner().align.bytes() as u128)
                                .wrapping_add(offset.bytes() as u128)
                                & mask,
                        )
                    }
                    _ => None,
                } {
                    return match llty {
                        WzType::Ir(ir) if ir.is_int() => {
                            let masked = match ir.int_bits() {
                                Some(128) => raw_addr,
                                Some(w) => raw_addr & ((1u128 << w) - 1),
                                None => raw_addr,
                            };
                            self.state.borrow_mut().intern_const(ConstDef::Int {
                                ty: ir,
                                bits: masked,
                            })
                        }
                        WzType::Ir(TypeId::PTR) => {
                            if raw_addr == 0 {
                                self.state.borrow_mut().intern_const(ConstDef::NullPtr)
                            } else {
                                self.state
                                    .borrow_mut()
                                    .intern_const(ConstDef::IntToPtr { addr: raw_addr })
                            }
                        }
                        _ => self.const_uint_big(llty, raw_addr),
                    };
                }
                let gref = self.resolve_alloc_id(prov.alloc_id());
                self.state.borrow_mut().intern_const(ConstDef::GlobalAddr {
                    gref,
                    offset: offset.bytes() as i64,
                })
            }
        }
    }

    fn const_ptr_byte_offset(&self, val: Self::Value, offset: Size) -> Self::Value {
        let delta = offset.bytes() as i64;
        if delta == 0 {
            return val;
        }
        let WzValue::Const(cid) = val else {
            return val;
        };
        let def = self.state.borrow().consts[cid.0 as usize].clone();
        match def {
            ConstDef::GlobalAddr { gref, offset: base } => {
                self.state.borrow_mut().intern_const(ConstDef::GlobalAddr {
                    gref,
                    offset: base.wrapping_add(delta),
                })
            }
            ConstDef::NullPtr => self.state.borrow_mut().intern_const(ConstDef::IntToPtr {
                addr: offset.bytes() as u128,
            }),
            ConstDef::IntToPtr { addr } => {
                self.state.borrow_mut().intern_const(ConstDef::IntToPtr {
                    addr: addr.wrapping_add(offset.bytes() as u128),
                })
            }
            _ => val,
        }
    }
}

impl<'tcx> WzCodegenCx<'tcx> {
    fn val_ty_with_state(&self, st: &crate::cx::ModuleState, v: WzValue) -> WzType {
        match v {
            WzValue::Zst => WzType::Void,
            WzValue::Ssa { ty, .. } => ty,
            WzValue::SlotAddr { .. } => WzType::Ir(TypeId::PTR),
            WzValue::Const(cid) => match &st.consts[cid.0 as usize] {
                ConstDef::Int { ty, .. }
                | ConstDef::Float { ty, .. }
                | ConstDef::Vec { ty, .. } => WzType::Ir(*ty),
                ConstDef::Zero(ty)
                | ConstDef::Undef(ty)
                | ConstDef::Poison(ty)
                | ConstDef::Struct { ty, .. }
                | ConstDef::SoftVec { ty, .. } => *ty,
                ConstDef::NullPtr | ConstDef::IntToPtr { .. } | ConstDef::GlobalAddr { .. } => {
                    WzType::Ir(TypeId::PTR)
                }
                ConstDef::Zst => WzType::Void,
            },
            WzValue::Agg(aid) => st.agg_vals[aid.0 as usize].ty,
        }
    }
}

impl<'tcx> StaticCodegenMethods for WzCodegenCx<'tcx> {
    fn static_addr_of(&self, alloc: ConstAllocation<'_>, kind: Option<&str>) -> Self::Value {
        if alloc.inner().len() == 0 {
            return self.state.borrow_mut().intern_const(ConstDef::IntToPtr {
                addr: alloc.inner().align.bytes() as u128,
            });
        }
        let did = self.intern_const_allocation(alloc, kind);
        self.state.borrow_mut().intern_const(ConstDef::GlobalAddr {
            gref: GlobalRef::Data(did),
            offset: 0,
        })
    }

    fn codegen_static(&mut self, def_id: DefId) {
        let Ok(alloc) = self.tcx.eval_static_initializer(def_id) else {
            return;
        };
        let (bytes, relocs, align) = self.lower_const_allocation(alloc);
        let did = self.static_data(def_id);
        let is_nested = matches!(
            self.tcx.def_kind(def_id),
            rustc_hir::def::DefKind::Static { nested: true, .. }
        );
        let (_, is_writable) = self.static_align_and_writable(def_id, Some(alloc));
        let is_tls = !is_nested && self.tcx.is_thread_local_static(def_id);
        let all_zero = relocs.is_empty() && bytes.iter().all(|&b| b == 0);

        let mut st = self.state.borrow_mut();
        let is_avail_extern =
            st.module.data_objects[did.index()].linkage == wz_ir::Linkage::AvailableExternally;
        if is_avail_extern {
            st.extern_data.insert(did);
        } else {
            st.extern_data.remove(&did);
            st.dllimport_data.remove(&did);
        }
        let obj = &mut st.module.data_objects[did.index()];
        obj.align = obj.align.max(align);
        obj.section = if is_tls {
            DataSection::Tls
        } else if !is_writable {
            DataSection::Rodata
        } else if all_zero {
            DataSection::Bss
        } else {
            DataSection::Data
        };
        obj.writable = !matches!(obj.section, DataSection::Rodata);
        obj.bytes = bytes;
        obj.relocs = relocs;
    }
}

/// IEEE-754 binary32 -> binary16 bit conversion (round-to-nearest-even).
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (14 - new_exp);
        return sign | (mant as u16);
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}
