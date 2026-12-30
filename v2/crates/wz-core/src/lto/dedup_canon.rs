#[allow(unused_imports)]
use std::collections::{HashMap, HashSet, VecDeque};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicUsize, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex};

#[allow(unused_imports)]
use rustc_hash::{FxHashMap, FxHashSet};
#[allow(unused_imports)]
use wz_ir::{
    AbiExt, AsmOperandKind, BlockId, CallTarget, ConstData, DataId, DataObject, DataReloc,
    DataSection, EhAux, EhClause, ExternFunc, FuncAlias, FuncEntry, FuncId, Function,
    FunctionMeta, GlobalRef, InstFlags, Linkage, Module, Opcode, ParamKind, RegionKind, Signature,
    TypeId, ValueId, Visibility,
};
#[allow(unused_imports)]
use wz_target::{CallingConv, CpuFeatures, OptLevel};

#[allow(unused_imports)]
use crate::pre_lto::{ModuleSymbolSummary, WzModuleMeta};
#[allow(unused_imports)]
use super::*;

/// Full module input for demand-driven cross-crate LTO or lazy `.rlib` materialization.
#[derive(Debug, Clone)]
pub struct LtoInputModule {
    pub crate_name: String,
    pub is_local: bool,
    pub ir: Module,
    pub meta: WzModuleMeta,
}

#[inline]
pub(super) fn is_local_linkage(linkage: Linkage) -> bool {
    matches!(linkage, Linkage::Internal | Linkage::Private)
}

#[inline]
pub(super) fn is_rust_mangled(name: &str) -> bool {
    name.starts_with("_R") || name.starts_with("_ZN")
}

#[inline]
pub(super) fn is_rust_or_promoted_mangled(name: &str) -> bool {
    is_rust_mangled(name)
        || name.starts_with("__wz_sfn_")
        || name.starts_with("__wzdedup_")
        || name.starts_with(THIN_CLONED_FN_PREFIX)
}

#[inline]
pub(super) fn mask_int_bits(v: u128, bits: u8) -> u128 {
    if bits >= 128 {
        v
    } else {
        v & ((1u128 << bits) - 1)
    }
}

pub(super) struct DedupEncoder {
    buf: Vec<u8>,
}

impl DedupEncoder {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(256),
        }
    }

    #[inline]
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    #[inline]
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u128(&mut self, v: u128) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn str(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.buf.extend_from_slice(s.as_bytes());
    }

    fn bytes(&mut self, b: &[u8]) {
        self.u32(b.len() as u32);
        self.buf.extend_from_slice(b);
    }

    fn visibility(&mut self, vis: Visibility) {
        let tag = match vis {
            Visibility::Default => 0u8,
            Visibility::Hidden => 1,
            Visibility::Protected => 2,
        };
        self.u8(tag);
    }

    fn calling_conv(&mut self, cc: CallingConv) {
        let tag = match cc {
            CallingConv::C => 0u8,
            CallingConv::Rust => 1,
            CallingConv::SysV64 => 2,
            CallingConv::Win64 => 3,
            CallingConv::Aapcs64 => 4,
            CallingConv::AppleAapcs64 => 5,
            CallingConv::Fast => 6,
            CallingConv::Tail => 7,
            CallingConv::Cold => 8,
            CallingConv::PreserveMost => 9,
            CallingConv::PreserveAll => 10,
            CallingConv::Naked => 11,
            CallingConv::Wasm => 12,
            CallingConv::Vectorcall => 13,
            CallingConv::EfiApi => 14,
            CallingConv::PreserveNone => 15,
        };
        self.u8(tag);
    }

    fn cpu_features(&mut self, feat: CpuFeatures) {
        match feat {
            CpuFeatures::AArch64(wz_target::Arm64Features {
                neon,
                dotprod,
                lse,
                fp16,
                crc,
                sha2,
                rcpc,
                sve,
                sve2,
                f32mm,
                f64mm,
                i8mm,
                sve2_aes,
                sve2_sm4,
                sve2_sha3,
                sve2_bitperm,
                lse2,
            }) => {
                self.u8(0);
                for b in [
                    neon,
                    dotprod,
                    lse,
                    fp16,
                    crc,
                    sha2,
                    rcpc,
                    sve,
                    sve2,
                    f32mm,
                    f64mm,
                    i8mm,
                    sve2_aes,
                    sve2_sm4,
                    sve2_sha3,
                    sve2_bitperm,
                    lse2,
                ] {
                    self.bool(b);
                }
            }
            CpuFeatures::X86_64(wz_target::X86_64Features {
                sse3,
                ssse3,
                sse41,
                sse42,
                popcnt,
                bmi1,
                bmi2,
                lzcnt,
                f16c,
                avx,
                avx2,
                fma,
                avx512f,
                avx512bw,
                avx512dq,
                avx512vl,
                avx512vbmi,
                avx512vpopcntdq,
                avx_vnni,
                avx512_vnni,
                avx512_bf16,
                avx512_vbmi2,
                avx_ifma,
                avx512_ifma,
                cx16,
                xsave_xgetbv,
            }) => {
                self.u8(1);
                for b in [
                    sse3,
                    ssse3,
                    sse41,
                    sse42,
                    popcnt,
                    bmi1,
                    bmi2,
                    lzcnt,
                    f16c,
                    avx,
                    avx2,
                    fma,
                    avx512f,
                    avx512bw,
                    avx512dq,
                    avx512vl,
                    avx512vbmi,
                    avx512vpopcntdq,
                    avx_vnni,
                    avx512_vnni,
                    avx512_bf16,
                    avx512_vbmi2,
                    avx_ifma,
                    avx512_ifma,
                    cx16,
                    xsave_xgetbv,
                ] {
                    self.bool(b);
                }
            }
            CpuFeatures::Wasm32(wz_target::WasmFeatures {
                simd128,
                bulk_memory,
                sign_ext,
                nontrapping_fptoint,
                mutable_globals,
                multivalue,
                reference_types,
                tail_call,
                relaxed_simd,
                atomics,
                exception_handling,
            }) => {
                self.u8(2);
                for b in [
                    simd128,
                    bulk_memory,
                    sign_ext,
                    nontrapping_fptoint,
                    mutable_globals,
                    multivalue,
                    reference_types,
                    tail_call,
                    relaxed_simd,
                    atomics,
                    exception_handling,
                ] {
                    self.bool(b);
                }
            }
        }
    }

    fn abi_ext(&mut self, ext: AbiExt) {
        let tag = match ext {
            AbiExt::None => 0u8,
            AbiExt::Zext => 1,
            AbiExt::Sext => 2,
        };
        self.u8(tag);
    }

    fn signature(&mut self, sig: &Signature) {
        self.calling_conv(sig.calling_conv);
        self.bool(sig.variadic);
        self.u32(sig.params.len() as u32);
        for &ty in &sig.params {
            self.u16(ty.raw());
        }
        self.u32(sig.returns.len() as u32);
        for &ty in &sig.returns {
            self.u16(ty.raw());
        }
        self.u32(sig.param_attrs.len() as u32);
        for pa in &sig.param_attrs {
            self.abi_ext(pa.ext);
            match pa.kind {
                ParamKind::Plain => self.u8(0),
                ParamKind::SRet => self.u8(1),
                ParamKind::ByVal { size, align } => {
                    self.u8(2);
                    self.u32(size);
                    self.u32(align);
                }
                ParamKind::Block { last } => self.u8(3 + u8::from(last)),
            }
        }
        self.u32(sig.ret_attrs.len() as u32);
        for ra in &sig.ret_attrs {
            self.abi_ext(ra.ext);
        }
    }
}

pub(super) struct DedupGlobalContext<'set, 's> {
    pub(super) local_func_names: &'set FxHashSet<&'s str>,
    pub(super) local_data_names: &'set FxHashSet<&'s str>,
}

pub(super) const DEDUP_TAG_SELF_FUNC: u8 = 0xF0;
pub(super) const DEDUP_TAG_GLOBAL_FUNC: u8 = 0xF1;
pub(super) const DEDUP_TAG_INDIRECT_CALL: u8 = 0xF2;
pub(super) const DEDUP_TAG_GLOBAL_DATA: u8 = 0xD1;
pub(super) const DEDUP_TAG_LOCAL_RODATA: u8 = 0xD2;

pub(super) fn compute_block_order(func: &Function) -> Vec<BlockId> {
    let n = func.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut stack: Vec<(usize, Vec<BlockId>, usize)> = Vec::new();

    let push_succs = |f: &Function, bb_idx: usize| -> Vec<BlockId> {
        let last = f.blocks[bb_idx].last_inst;
        if last.is_invalid() || last.index() >= f.insts.len() {
            return Vec::new();
        }
        let mut succs = Vec::new();
        f.for_each_terminator_succ(&f.insts[last.index()], |target| {
            if target.is_valid() && target.index() < f.blocks.len() {
                succs.push(target);
            }
        });
        succs
    };

    visited[0] = true;
    stack.push((0, push_succs(func, 0), 0));
    while let Some((node, succs, next_edge)) = stack.last_mut() {
        if *next_edge < succs.len() {
            let target = succs[*next_edge].index();
            *next_edge += 1;
            if !visited[target] {
                visited[target] = true;
                let t_succs = push_succs(func, target);
                stack.push((target, t_succs, 0));
            }
        } else {
            postorder.push(BlockId::from_usize(*node));
            stack.pop();
        }
    }
    postorder.reverse();
    // Append any unreachable blocks in deterministic index order so every block is compared.
    if postorder.len() < n {
        for (bi, &seen) in visited.iter().enumerate() {
            if !seen {
                postorder.push(BlockId::from_usize(bi));
            }
        }
    }
    postorder
}

pub(super) fn encode_dedup_func_ref(
    m: &LtoInputModule,
    self_fid: FuncId,
    fid: FuncId,
    ctx: &DedupGlobalContext<'_, '_>,
    allow_self: bool,
    enc: &mut DedupEncoder,
) -> Option<()> {
    if allow_self && fid == self_fid {
        enc.u8(DEDUP_TAG_SELF_FUNC);
        return Some(());
    }
    let entry = m.ir.func_index.get(fid.index()).copied()?;
    match entry {
        FuncEntry::Defined(cfi) => {
            let callee = m.ir.functions.get(cfi as usize)?;
            // Refuse to deduplicate across non-self local helper references: each module
            // could bind that name to a different private definition (and `m_dup` cannot
            // link to `m_can`'s internal helper).
            if is_local_linkage(callee.meta.linkage)
                || ctx.local_func_names.contains(callee.name.as_str())
            {
                return None;
            }
            enc.u8(DEDUP_TAG_GLOBAL_FUNC);
            enc.str(&callee.name);
            Some(())
        }
        FuncEntry::Extern(ei) => {
            let ext = m.ir.extern_funcs.get(ei as usize)?;
            if ctx.local_func_names.contains(ext.name.as_str()) {
                return None;
            }
            enc.u8(DEDUP_TAG_GLOBAL_FUNC);
            enc.str(&ext.name);
            match &ext.import_module {
                None => enc.u8(0),
                Some(im) => {
                    enc.u8(1);
                    enc.str(im);
                }
            }
            Some(())
        }
    }
}

pub(super) const DEDUP_MAX_RODATA_DEPTH: usize = 4;

pub(super) fn is_safe_anon_rodata_name(name: &str) -> bool {
    name.starts_with("__wz_str_")
        || name.starts_with("__wz_rodata_")
        || name.starts_with("__wz_lut_")
        || name.starts_with("__wz_typeid_")
        || name.starts_with("__wz_vtable_")
        || name.starts_with("__wz_thin_ro_")
        || name.starts_with("__wz_sro_")
        || name.starts_with("__wz_shrod_")
}

pub(super) fn is_unnamed_dedup_rodata_name(name: &str) -> bool {
    is_safe_anon_rodata_name(name) || name.starts_with("anon.") || name.starts_with(".L")
}

pub(super) struct DedupRefEnv<'env, 's> {
    m: &'env LtoInputModule,
    self_fid: FuncId,
    alias_links: &'env FxHashMap<DataId, Linkage>,
    used_set: &'env FxHashSet<&'s str>,
    ctx: &'env DedupGlobalContext<'env, 's>,
    post_opt_mode: bool,
}

pub(super) fn encode_dedup_data_ref(
    did: DataId,
    env: &DedupRefEnv<'_, '_>,
    depth: usize,
    visiting: &mut Vec<DataId>,
    enc: &mut DedupEncoder,
) -> Option<()> {
    let data = env.m.ir.data_objects.get(did.index())?;
    let is_alias = env.alias_links.contains_key(&did);
    let is_ext = (env.m.meta.extern_data.contains(&did) && !is_alias)
        || data.linkage == Linkage::AvailableExternally;
    if is_ext {
        if env.ctx.local_data_names.contains(data.name.as_str()) {
            return None;
        }
        enc.u8(DEDUP_TAG_GLOBAL_DATA);
        enc.str(&data.name);
        return Some(());
    }
    let eff_link = env.alias_links.get(&did).copied().unwrap_or(data.linkage);
    if is_local_linkage(eff_link) {
        // Allow local data references for immutable `.rodata` constants matched by exact
        // alignment, byte payload, and recursively canonicalized `DataReloc` targets
        // (e.g. `&'static core::panic::Location` pointing at a filename string literal).
        if is_alias
            || data.section != DataSection::Rodata
            || data.writable
            || env.m.meta.data_link_sections.contains_key(&did)
            || env.used_set.contains(data.name.as_str())
            || (env.post_opt_mode && !is_unnamed_dedup_rodata_name(&data.name))
        {
            return None;
        }
        if !data.relocs.is_empty() {
            if data.bytes.is_empty() || depth >= DEDUP_MAX_RODATA_DEPTH || visiting.contains(&did) {
                return None;
            }
            enc.u8(DEDUP_TAG_LOCAL_RODATA);
            enc.u32(data.align);
            enc.bytes(&data.bytes);
            let mut order: Vec<usize> = (0..data.relocs.len()).collect();
            order.sort_by_key(|&i| {
                let r = &data.relocs[i];
                (r.offset, r.kind as u8, r.addend)
            });
            enc.u32(order.len() as u32);
            visiting.push(did);
            for i in order {
                let r = &data.relocs[i];
                enc.u32(r.offset);
                enc.u8(r.kind as u8);
                enc.u128(r.addend as u128);
                if encode_dedup_global_ref_inner(r.target, env, depth + 1, visiting, enc).is_none()
                {
                    visiting.pop();
                    return None;
                }
            }
            visiting.pop();
            return Some(());
        }
        enc.u8(DEDUP_TAG_LOCAL_RODATA);
        enc.u32(data.align);
        enc.bytes(&data.bytes);
        enc.u32(0);
        Some(())
    } else {
        if env.ctx.local_data_names.contains(data.name.as_str()) {
            return None;
        }
        enc.u8(DEDUP_TAG_GLOBAL_DATA);
        enc.str(&data.name);
        Some(())
    }
}

pub(super) fn encode_dedup_global_ref_inner(
    gref: GlobalRef,
    env: &DedupRefEnv<'_, '_>,
    depth: usize,
    visiting: &mut Vec<DataId>,
    enc: &mut DedupEncoder,
) -> Option<()> {
    match gref {
        GlobalRef::Func(fid) => {
            enc.u8(0);
            encode_dedup_func_ref(env.m, env.self_fid, fid, env.ctx, false, enc)
        }
        GlobalRef::Data(did) => {
            enc.u8(1);
            encode_dedup_data_ref(did, env, depth, visiting, enc)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_dedup_global_ref<'env, 's>(
    m: &'env LtoInputModule,
    self_fid: FuncId,
    gref: GlobalRef,
    alias_links: &'env FxHashMap<DataId, Linkage>,
    used_set: &'env FxHashSet<&'s str>,
    ctx: &'env DedupGlobalContext<'env, 's>,
    post_opt_mode: bool,
    enc: &mut DedupEncoder,
) -> Option<()> {
    let env = DedupRefEnv {
        m,
        self_fid,
        alias_links,
        used_set,
        ctx,
        post_opt_mode,
    };
    let mut visiting = Vec::new();
    encode_dedup_global_ref_inner(gref, &env, 0, &mut visiting, enc)
}

pub(super) fn canonicalize_func_for_dedup<'a, 's>(
    m: &'a LtoInputModule,
    func: &'a Function,
    alias_links: &'a FxHashMap<DataId, Linkage>,
    used_set: &'a FxHashSet<&'s str>,
    ctx: &'a DedupGlobalContext<'a, 's>,
    post_opt_mode: bool,
) -> Option<Vec<u8>> {
    let mut enc = DedupEncoder::new();

    // 1. Exact signature, metadata (ignoring only `linkage` and positive inline hints),
    //    alignment, param deref, param flags.
    enc.signature(&func.sig);
    enc.calling_conv(func.meta.calling_conv);
    enc.cpu_features(func.meta.target_features);
    enc.bool(func.meta.no_inline);
    enc.visibility(func.meta.visibility);
    enc.bool(func.meta.address_significant);
    match func.meta.personality {
        None => enc.u8(0),
        Some(pers) => {
            enc.u8(1);
            encode_dedup_func_ref(m, func.id, pers, ctx, false, &mut enc)?;
        }
    }
    enc.u32(m.meta.fn_aligns.get(&func.id).copied().unwrap_or(0));
    enc.u32(func.param_deref.len() as u32);
    for &(pi, bytes, align) in &func.param_deref {
        enc.u32(pi);
        enc.u32(bytes);
        enc.u32(align);
    }
    enc.u32(func.params.len() as u32);
    for &p in &func.params {
        enc.u16(func.value_meta(p).map_or(0, |vm| vm.flags.raw()));
    }

    // 2. Deterministic RPO (+ unreachable tail) block, SSA value, and instruction numbering.
    let order = compute_block_order(func);
    let mut canon_bb: Vec<Option<u32>> = vec![None; func.blocks.len()];
    for (idx, &bb) in order.iter().enumerate() {
        canon_bb[bb.index()] = Some(idx as u32);
    }

    let mut canon_val: Vec<u32> = vec![u32::MAX; func.values.len()];
    let mut next_val: u32 = 0;
    for &p in &func.params {
        if p.is_valid() && p.index() < canon_val.len() {
            canon_val[p.index()] = next_val;
            next_val += 1;
        }
    }
    let mut canon_inst: Vec<u32> = vec![u32::MAX; func.insts.len()];
    let mut next_inst: u32 = 0;
    for &bb in &order {
        for iid in func.block_insts(bb) {
            if iid.index() < canon_inst.len() {
                canon_inst[iid.index()] = next_inst;
                next_inst += 1;
            }
            let res = func.insts[iid.index()].result;
            if res.is_valid() && res.index() < canon_val.len() {
                canon_val[res.index()] = next_val;
                next_val += 1;
            }
        }
    }

    let mut slot_remap: Vec<u32> = vec![u32::MAX; func.slots.len()];
    let mut canon_slots: Vec<(u32, u32, bool, bool)> = Vec::new();
    let mut intern_slot = |raw_slot: u32| -> Option<u32> {
        let idx = raw_slot as usize;
        if idx >= slot_remap.len() {
            return None;
        }
        if slot_remap[idx] == u32::MAX {
            let cid = canon_slots.len() as u32;
            slot_remap[idx] = cid;
            let s = &func.slots[idx];
            canon_slots.push((s.size, s.align, s.addr_taken, s.scalable));
        }
        Some(slot_remap[idx])
    };

    let map_val = |raw: u32| -> u32 {
        let vid = ValueId::new(raw);
        if vid.is_valid() && vid.index() < canon_val.len() {
            canon_val[vid.index()]
        } else {
            u32::MAX
        }
    };
    let map_bb = |raw: u32| -> Option<u32> {
        let bb = BlockId::new(raw);
        canon_bb.get(bb.index()).copied().flatten()
    };

    // Canonicalize only semantic `RegionKind::EhScope` regions so non-semantic
    // `Loop`/`Cold` regions never block cross-partition function deduplication.
    let mut eh_entries: Vec<(u32, bool, usize)> = Vec::new();
    for (ri, reg) in func.regions.iter().enumerate() {
        if let RegionKind::EhScope {
            pad_inst,
            is_funclet,
        } = reg.kind
        {
            let ci = canon_inst.get(pad_inst.index()).copied().unwrap_or(u32::MAX);
            if ci == u32::MAX {
                return None;
            }
            eh_entries.push((ci, is_funclet, ri));
        }
    }
    eh_entries.sort_unstable();
    let mut eh_region_map: Vec<u32> = vec![u32::MAX; func.regions.len()];
    for (new_idx, &(_, _, orig_ri)) in eh_entries.iter().enumerate() {
        eh_region_map[orig_ri] = new_idx as u32;
    }
    let map_eh_region = |mut rid: wz_ir::RegionId| -> u32 {
        let mut steps = 0usize;
        let max_steps = func.regions.len();
        while rid.is_valid() && rid.index() < func.regions.len() && steps < max_steps {
            let mapped = eh_region_map[rid.index()];
            if mapped != u32::MAX {
                return mapped;
            }
            rid = func.regions[rid.index()].parent;
            steps += 1;
        }
        u32::MAX
    };

    // 3. Emit alias scope entries, exact slot count, blocks, flags, and instruction sequences.
    enc.bool(func.has_alias_scopes());
    if let Some(scopes) = func.alias_scopes.as_deref().filter(|_| func.has_alias_scopes()) {
        enc.u32(scopes.entries.len() as u32);
        for entry in &scopes.entries {
            enc.u32(map_bb(entry.raw()).unwrap_or(u32::MAX));
        }
    }
    enc.u32(func.slots.len() as u32);
    enc.u32(order.len() as u32);
    for &bb in &order {
        let blk = &func.blocks[bb.index()];
        enc.u32(map_eh_region(blk.region));

        let insts: Vec<_> = func.block_insts(bb).collect();
        enc.u32(insts.len() as u32);
        for iid in insts {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            enc.u16(inst.op as u16);
            enc.u16(inst.flags.raw());
            if func.has_alias_scopes() {
                let (scope, noalias) = func.inst_alias_scope(iid);
                enc.u32(scope as u32);
                enc.u32((scope >> 32) as u32);
                enc.u32(noalias as u32);
                enc.u32((noalias >> 32) as u32);
            }

            let res_ty = if inst.result.is_valid() {
                let ty = func.value_type(inst.result)?;
                let rflags = func.value_meta(inst.result).map_or(0, |vm| vm.flags.raw());
                enc.u16(ty.raw());
                enc.u16(rflags);
                Some(ty)
            } else {
                enc.u16(TypeId::VOID.raw());
                enc.u16(0);
                None
            };

            match inst.op {
                Opcode::ConstInt => {
                    let bits = res_ty.and_then(TypeId::int_bits).unwrap_or(128);
                    let c = match func.aux_consts.get(inst.ops_start as usize)? {
                        ConstData::Int(v) => mask_int_bits(*v, bits),
                        _ => return None,
                    };
                    enc.u128(c);
                }
                Opcode::ConstFloat => {
                    let c = match func.aux_consts.get(inst.ops_start as usize)? {
                        ConstData::Float(v) => *v,
                        _ => return None,
                    };
                    enc.u128(c);
                }
                Opcode::ConstVec => match func.aux_consts.get(inst.ops_start as usize)? {
                    ConstData::Vec { bytes, len } => {
                        let n = (*len as usize).min(64);
                        enc.bytes(&bytes[..n]);
                    }
                    _ => return None,
                },
                Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::Unreachable => {}
                Opcode::Trap | Opcode::Fence => {
                    enc.u16(inst.aux);
                }
                Opcode::Phi => {
                    let raw_incs = func.phi_incomings(&inst);
                    let mut incs: Vec<(u32, u32)> = Vec::with_capacity(raw_incs.len());
                    for (pred, val) in raw_incs {
                        let cpred = canon_bb.get(pred.index()).copied().flatten()?;
                        incs.push((cpred, map_val(val.raw())));
                    }
                    incs.sort_unstable();
                    enc.u32(incs.len() as u32);
                    for (cp, cv) in incs {
                        enc.u32(cp);
                        enc.u32(cv);
                    }
                }
                Opcode::Jump => {
                    enc.u32(map_bb(*ops.first()?)?);
                }
                Opcode::Branch => {
                    enc.u32(map_val(*ops.first()?));
                    enc.u32(map_bb(*ops.get(1)?)?);
                    enc.u32(map_bb(*ops.get(2)?)?);
                }
                Opcode::Switch => {
                    enc.u32(map_val(*ops.first()?));
                    enc.u32(map_bb(*ops.get(1)?)?);
                    let sw = func.aux_switches.get(inst.aux as usize)?;
                    let mut sorted_cases: Vec<(u128, u32)> = Vec::with_capacity(sw.cases.len());
                    for &(k, tgt) in &sw.cases {
                        sorted_cases.push((k, map_bb(tgt.raw())?));
                    }
                    sorted_cases.sort_unstable_by_key(|&(k, _)| k);
                    enc.u32(sorted_cases.len() as u32);
                    for (k, ctgt) in sorted_cases {
                        enc.u128(k);
                        enc.u32(ctgt);
                    }
                }
                Opcode::Call | Opcode::TailCall | Opcode::IndirectCall | Opcode::Invoke => {
                    let cd = func.aux_calls.get(inst.aux as usize)?;
                    match &cd.target {
                        CallTarget::Direct(callee) => {
                            let allow_self = matches!(
                                inst.op,
                                Opcode::Call | Opcode::TailCall | Opcode::Invoke
                            );
                            encode_dedup_func_ref(m, func.id, *callee, ctx, allow_self, &mut enc)?;
                        }
                        CallTarget::Indirect(sig) => {
                            enc.u8(DEDUP_TAG_INDIRECT_CALL);
                            enc.signature(sig);
                        }
                    }
                    match cd.fixed_arg_count {
                        None => enc.u8(0),
                        Some(n) => {
                            enc.u8(1);
                            enc.u16(n);
                        }
                    }
                    match cd.funclet {
                        None => enc.u8(0),
                        Some(tok) => {
                            enc.u8(1);
                            enc.u32(map_val(tok.raw()));
                        }
                    }
                    if inst.op == Opcode::Invoke {
                        enc.u32(map_bb(*ops.first()?)?);
                        enc.u32(map_bb(*ops.get(1)?)?);
                        let args = ops.get(2..)?;
                        enc.u32(args.len() as u32);
                        for &w in args {
                            enc.u32(map_val(w));
                        }
                    } else {
                        enc.u32(ops.len() as u32);
                        for &w in ops {
                            enc.u32(map_val(w));
                        }
                    }
                }
                Opcode::LandingPad => match func.aux_eh.get(inst.aux as usize)? {
                    EhAux::LandingPad {
                        personality,
                        is_cleanup,
                        clauses,
                    } => {
                        encode_dedup_func_ref(m, func.id, *personality, ctx, false, &mut enc)?;
                        enc.bool(*is_cleanup);
                        enc.u32(clauses.len() as u32);
                        for clause in clauses {
                            match clause {
                                EhClause::Catch(gref) => {
                                    enc.u8(0);
                                    encode_dedup_global_ref(
                                        m,
                                        func.id,
                                        *gref,
                                        alias_links,
                                        used_set,
                                        ctx,
                                        post_opt_mode,
                                        &mut enc,
                                    )?;
                                }
                                EhClause::CatchAll => enc.u8(1),
                                EhClause::Filter(grefs) => {
                                    enc.u8(2);
                                    enc.u32(grefs.len() as u32);
                                    for &gref in grefs {
                                        encode_dedup_global_ref(
                                            m,
                                            func.id,
                                            gref,
                                            alias_links,
                                            used_set,
                                            ctx,
                                            post_opt_mode,
                                            &mut enc,
                                        )?;
                                    }
                                }
                            }
                        }
                    }
                    _ => return None,
                },
                Opcode::CatchSwitch => match func.aux_eh.get(inst.aux as usize)? {
                    EhAux::CatchSwitch {
                        parent_pad,
                        handlers,
                        unwind_dest,
                    } => {
                        match parent_pad {
                            None => enc.u8(0),
                            Some(p) => {
                                enc.u8(1);
                                enc.u32(map_val(p.raw()));
                            }
                        }
                        enc.u32(handlers.len() as u32);
                        for &h in handlers {
                            enc.u32(map_bb(h.raw())?);
                        }
                        match unwind_dest {
                            None => enc.u8(0),
                            Some(u) => {
                                enc.u8(1);
                                enc.u32(map_bb(u.raw())?);
                            }
                        }
                    }
                    _ => return None,
                },
                Opcode::CatchRet => {
                    enc.u32(map_val(*ops.first()?));
                    enc.u32(map_bb(*ops.get(1)?)?);
                }
                Opcode::CleanupRet => {
                    enc.u32(map_val(*ops.first()?));
                    if inst.flags.contains(InstFlags::HAS_UNWIND_DEST) {
                        enc.u32(map_bb(*ops.get(1)?)?);
                    }
                }
                Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                    let cs = intern_slot(*ops.first()?)?;
                    enc.u32(cs);
                }
                Opcode::AddrOfGlobal => {
                    let raw = *ops.first()?;
                    let gref = if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                        GlobalRef::Func(FuncId::new(raw))
                    } else {
                        GlobalRef::Data(DataId::new(raw))
                    };
                    encode_dedup_global_ref(
                        m,
                        func.id,
                        gref,
                        alias_links,
                        used_set,
                        ctx,
                        post_opt_mode,
                        &mut enc,
                    )?;
                }
                Opcode::Load | Opcode::AtomicLoad => {
                    enc.u16(inst.aux);
                    enc.u32(map_val(*ops.first()?));
                    enc.u32(ops.get(1).copied().unwrap_or(0));
                }
                Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicNotify => {
                    enc.u16(inst.aux);
                    enc.u32(map_val(*ops.first()?));
                    enc.u32(map_val(*ops.get(1)?));
                    enc.u32(ops.get(2).copied().unwrap_or(0));
                }
                Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicCmpXchg
                | Opcode::AtomicWait
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore => {
                    enc.u16(inst.aux);
                    enc.u32(map_val(*ops.first()?));
                    enc.u32(map_val(*ops.get(1)?));
                    enc.u32(map_val(*ops.get(2)?));
                    enc.u32(ops.get(3).copied().unwrap_or(0));
                }
                Opcode::VecShuffle => {
                    enc.u32(map_val(*ops.first()?));
                    enc.u32(map_val(*ops.get(1)?));
                    let shuf = func.aux_shuffles.get(inst.aux as usize)?;
                    enc.bytes(shuf.as_slice());
                }
                Opcode::SveOp => {
                    let sve = func.aux_sve.get(inst.aux as usize)?;
                    enc.u16(sve.op);
                    enc.u8(sve.pred_mode);
                    enc.u8(sve.flags);
                    enc.u32(sve.imm as u32);
                    enc.u32(ops.len() as u32);
                    for &w in ops {
                        enc.u32(map_val(w));
                    }
                }
                Opcode::InlineAsm | Opcode::InlineAsmBr => {
                    let asm = func.aux_asm.get(inst.aux as usize)?;
                    enc.str(&asm.template);
                    enc.bool(asm.options.pure_asm);
                    enc.bool(asm.options.nomem);
                    enc.bool(asm.options.readonly);
                    enc.bool(asm.options.preserves_flags);
                    enc.bool(asm.options.noreturn);
                    enc.bool(asm.options.nostack);
                    enc.bool(asm.options.att_syntax);
                    enc.bool(asm.options.may_unwind);
                    enc.u32(asm.clobbers.len() as u32);
                    for cl in &asm.clobbers {
                        enc.str(cl);
                    }
                    enc.u32(asm.operands.len() as u32);
                    for op in &asm.operands {
                        match op {
                            AsmOperandKind::In { constraint, value } => {
                                enc.u8(0);
                                enc.str(constraint);
                                enc.u32(map_val(value.raw()));
                            }
                            AsmOperandKind::Out { constraint, ty } => {
                                enc.u8(1);
                                enc.str(constraint);
                                enc.u16(ty.raw());
                            }
                            AsmOperandKind::InOut {
                                constraint,
                                in_value,
                                out_ty,
                            } => {
                                enc.u8(2);
                                enc.str(constraint);
                                enc.u32(map_val(in_value.raw()));
                                enc.u16(out_ty.raw());
                            }
                            AsmOperandKind::LateOut { constraint, ty } => {
                                enc.u8(3);
                                enc.str(constraint);
                                enc.u16(ty.raw());
                            }
                            AsmOperandKind::InLateOut {
                                constraint,
                                in_value,
                                out_ty,
                            } => {
                                enc.u8(4);
                                enc.str(constraint);
                                enc.u32(map_val(in_value.raw()));
                                enc.u16(out_ty.raw());
                            }
                            AsmOperandKind::Sym(gref) => {
                                enc.u8(5);
                                encode_dedup_global_ref(
                                    m,
                                    func.id,
                                    *gref,
                                    alias_links,
                                    used_set,
                                    ctx,
                                    post_opt_mode,
                                    &mut enc,
                                )?;
                            }
                            AsmOperandKind::Const(c) => {
                                enc.u8(6);
                                enc.u128(*c as u128);
                            }
                            AsmOperandKind::Label(idx) => {
                                enc.u8(7);
                                enc.u16(*idx);
                            }
                        }
                    }
                    if inst.op == Opcode::InlineAsmBr {
                        enc.u32(ops.len() as u32);
                        for (i, &w) in ops.iter().enumerate() {
                            if i == 0 && w == BlockId::INVALID.raw() {
                                enc.u32(w);
                            } else {
                                enc.u32(map_bb(w)?);
                            }
                        }
                    }
                }
                _ => {
                    enc.u16(inst.aux);
                    enc.u32(ops.len() as u32);
                    for &w in ops {
                        enc.u32(map_val(w));
                    }
                }
            }
        }
    }

    // 4. Canonical stack-slot descriptors in first-encounter order.
    enc.u32(canon_slots.len() as u32);
    for (size, align, addr_taken, scalable) in canon_slots {
        enc.u32(size);
        enc.u32(align);
        enc.bool(addr_taken);
        enc.bool(scalable);
    }

    // 5. Semantic EH-scope regions only (`Loop`/`Cold` regions, `branch_weights`, and
    //    `value_ranges` are excluded so identical bodies dedup cleanly; winners clear
    //    `value_ranges` and propagate non-cold status).
    enc.u32(eh_entries.len() as u32);
    for &(ci, is_funclet, orig_ri) in &eh_entries {
        enc.u32(map_eh_region(func.regions[orig_ri].parent));
        enc.u32(ci);
        enc.bool(is_funclet);
    }

    Some(enc.buf)
}

/// Strips a trailing `__wzm<digits>_f<digits>(_<digits>)?` suffix appended by
/// `disambiguate_internal_symbols` so post-optimization deduplication recognizes
/// copies of the same original Rust symbol across modules.
pub(super) fn strip_wzm_suffix(name: &str) -> &str {
    let Some((prefix, rest)) = name.rsplit_once("__wzm") else {
        return name;
    };
    let mut parts = rest.split('_');
    let (Some(m_part), Some(f_part)) = (parts.next(), parts.next()) else {
        return name;
    };
    let ok_m = !m_part.is_empty() && m_part.bytes().all(|b| b.is_ascii_digit());
    let ok_f = f_part
        .strip_prefix('f')
        .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()));
    let ok_tail = match (parts.next(), parts.next()) {
        (None, None) => true,
        (Some(n_part), None) => !n_part.is_empty() && n_part.bytes().all(|b| b.is_ascii_digit()),
        _ => false,
    };
    if ok_m && ok_f && ok_tail {
        prefix
    } else {
        name
    }
}

