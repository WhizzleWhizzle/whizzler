//! Pre-late bisimulation Identical Code Folding (ICF) (`06-wz-opt.md` §4.2).
//!
//! Collapses structurally bisimilar defined functions across a [`Module`] via:
//! 1. **Phase 1 — Structural Hash Partitioning**: BLAKE3 structural hashing over
//!    alpha-canonicalized RPO IR (ignoring local `BlockId`/`ValueId`/`SlotId`
//!    names and abstracting defined callee identities so self- and mutually-
//!    recursive SCCs bucket together).
//! 2. **Phase 2 — Moore/Hopcroft Fixed-Point Partition Refinement**: Iteratively
//!    refines equivalence classes until every defined callee reference in two
//!    co-classed functions resolves to the exact same equivalence class.
//! 3. **Phase 3 — Address-Significance Folding Policy**:
//!    - Non-`address_significant` duplicates are removed cleanly from
//!      `Module::functions`/`func_index` with full `FuncId` remapping and
//!      zero-byte [`Module::add_alias`] emission for exported symbols.
//!    - `address_significant` duplicates are replaced under `-Os`/`-Oz` with a
//!      minimal 1-instruction `TailCall(canon, params...)` thunk (preserving
//!      distinct function-pointer identity), and left untouched under `-O2`/`-O3`.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AbiExt, AsmOperandKind, BlockId, CallData, CallTarget, ConstData, DataId, DataRelocKind,
    DataSection, EhAux, EhClause, FuncEntry, FuncId, Function, GlobalRef, Inst, InstFlags,
    Linkage, Module, Opcode, ParamKind, Signature, TypeId, ValueId, Visibility,
};
use wz_runtime::ContentCache;
use wz_target::{CallingConv, CpuFeatures, ObjectFormat, OptLevel};

use crate::analysis::CfgInfo;
use crate::optimize_for_size;
use crate::passes::util::mask_bits;
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses};

/// Pre-late bisimulation Identical Code Folding pass (`ModulePass`).
#[derive(Clone, Copy, Debug, Default)]
pub struct BisimulationIcfPass;

impl ModulePass for BisimulationIcfPass {
    fn name(&self) -> &'static str {
        "bisimulation-icf"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        _analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        if matches!(cfg.level, OptLevel::None | OptLevel::Less) {
            return Ok(PreservedAnalyses::ALL);
        }
        if module.functions.len() < 2 {
            return Ok(PreservedAnalyses::ALL);
        }

        // Phase 0: Cheap structural pre-bucket (O(N), zero allocations per unique function).
        // Two functions can only have identical canonical IR if they share the exact
        // parameter/return arity, variadic flag, block count, slot count, and live inst count.
        let is_coff = module.target.object_format() == ObjectFormat::Coff;
        type PreKey<'a> = (&'a [wz_ir::TypeId], &'a [wz_ir::TypeId], bool, usize, usize, u32, u32);
        fn pre_key(func: &Function) -> PreKey<'_> {
            let succs: u32 = func.blocks.iter().map(|b| u32::from(b.succ_len)).sum();
            let preds: u32 = func.blocks.iter().map(|b| u32::from(b.pred_len)).sum();
            (
                func.sig.params.as_slice(),
                func.sig.returns.as_slice(),
                func.sig.variadic,
                func.blocks.len(),
                func.slots.len(),
                succs,
                preds,
            )
        }
        let mut pre_counts: FxHashMap<PreKey<'_>, u32> =
            FxHashMap::with_capacity_and_hasher(module.functions.len(), Default::default());
        let mut eligible_count = 0usize;
        for func in &module.functions {
            if is_icf_eligible(func, is_coff) {
                *pre_counts.entry(pre_key(func)).or_insert(0) += 1;
                eligible_count += 1;
            }
        }
        if eligible_count < 2 {
            return Ok(PreservedAnalyses::ALL);
        }
        let candidates: Vec<usize> = module
            .functions
            .iter()
            .enumerate()
            .filter_map(|(fi, func)| {
                (is_icf_eligible(func, is_coff) && pre_counts[&pre_key(func)] >= 2).then_some(fi)
            })
            .collect();
        if candidates.len() < 2 {
            return Ok(PreservedAnalyses::ALL);
        }

        // Phase 1: Structural canonicalization & BLAKE3 hash partitioning (candidates only).
        let mut canon_by_fid: FxHashMap<FuncId, CanonicalFunc> = FxHashMap::default();
        let mut hash_buckets: FxHashMap<[u8; 32], Vec<FuncId>> = FxHashMap::default();
        let mut hash_bucket_order: Vec<[u8; 32]> = Vec::new();

        let cand_count = candidates.len();
        if cfg.threads > 1 && cand_count >= 32 {
            let workers = cfg.threads.min(cand_count / 8).max(1);
            let chunk_size = cand_count.div_ceil(workers);
            let module_ref: &Module = &*module;
            let chunk_results: Vec<Vec<(FuncId, [u8; 32], CanonicalFunc)>> =
                std::thread::scope(|scope| {
                    let mut chunks: Vec<&[usize]> = candidates.chunks(chunk_size).collect();
                    let first_chunk = if chunks.is_empty() {
                        &[][..]
                    } else {
                        chunks.remove(0)
                    };
                    let mut handles = Vec::with_capacity(chunks.len());
                    for chunk in chunks {
                        handles.push(scope.spawn(move || {
                            let mut local = Vec::with_capacity(chunk.len());
                            for &fi in chunk {
                                let func = &module_ref.functions[fi];
                                let canon = canonicalize_function(module_ref, func);
                                let hash = *blake3::hash(&canon.static_body).as_bytes();
                                local.push((func.id, hash, canon));
                            }
                            local
                        }));
                    }
                    let mut all = Vec::with_capacity(handles.len() + 1);
                    let mut first_local = Vec::with_capacity(first_chunk.len());
                    for &fi in first_chunk {
                        let func = &module_ref.functions[fi];
                        let canon = canonicalize_function(module_ref, func);
                        let hash = *blake3::hash(&canon.static_body).as_bytes();
                        first_local.push((func.id, hash, canon));
                    }
                    all.push(first_local);
                    for h in handles {
                        all.push(h.join().expect("icf phase-1 worker panicked"));
                    }
                    all
                });
            // Insert sequentially in `0..module.functions.len()` order for 100% deterministic ordering.
            for chunk in chunk_results {
                for (fid, hash, canon) in chunk {
                    let entry = hash_buckets.entry(hash).or_insert_with(|| {
                        hash_bucket_order.push(hash);
                        Vec::new()
                    });
                    entry.push(fid);
                    canon_by_fid.insert(fid, canon);
                }
            }
        } else {
            for &fi in &candidates {
                let func = &module.functions[fi];
                let canon = canonicalize_function(module, func);
                let hash = *blake3::hash(&canon.static_body).as_bytes();
                let entry = hash_buckets.entry(hash).or_insert_with(|| {
                    hash_bucket_order.push(hash);
                    Vec::new()
                });
                entry.push(func.id);
                canon_by_fid.insert(func.id, canon);
            }
        }

        // Exact byte-level verification within each hash bucket (eliminates any hash collision)
        // to construct initial equivalence classes.
        let mut multi_classes: Vec<Vec<FuncId>> = Vec::new();
        for hash in hash_bucket_order {
            let members = &hash_buckets[&hash];
            if members.len() < 2 {
                continue;
            }
            let mut sub_groups: Vec<Vec<FuncId>> = Vec::new();
            for &fid in members {
                let body = &canon_by_fid[&fid].static_body;
                if let Some(group) = sub_groups
                    .iter_mut()
                    .find(|g| &canon_by_fid[&g[0]].static_body == body)
                {
                    group.push(fid);
                } else {
                    sub_groups.push(vec![fid]);
                }
            }
            for mut g in sub_groups {
                if g.len() >= 2 {
                    g.sort_unstable();
                    multi_classes.push(g);
                }
            }
        }

        if multi_classes.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Phase 2: Moore/Hopcroft fixed-point partition refinement.
        let final_classes = refine_partitions(module, &canon_by_fid, multi_classes);
        if final_classes.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Phase 3: Address-significance folding policy + clean FuncId compaction/remapping.
        match apply_folding(module, cfg.level, final_classes) {
            FoldOutcome::Unchanged => Ok(PreservedAnalyses::ALL),
            FoldOutcome::ThunksOnly => Ok(PreservedAnalyses::EFFECTS),
            FoldOutcome::Removed => Ok(PreservedAnalyses::NONE),
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 1: Eligibility & Alpha-Canonical Structural Serialization
// ---------------------------------------------------------------------------

fn is_icf_eligible(func: &Function, is_coff: bool) -> bool {
    if func.blocks.is_empty()
        || func.meta.pin_identity
        || func.name == super::multiversion::V3_PROBE_NAME
    {
        return false;
    }
    if func.sig.calling_conv == CallingConv::Naked || func.meta.calling_conv == CallingConv::Naked {
        return false;
    }
    if is_coff && matches!(func.meta.linkage, Linkage::LinkOnceOdr | Linkage::WeakOdr) {
        // On PE/COFF every weak/linkonce symbol must remain the leader of its own
        // COMDAT section so link.exe can deduplicate it independently across CGUs.
        return false;
    }
    matches!(
        func.meta.linkage,
        Linkage::Internal
            | Linkage::Private
            | Linkage::External
            | Linkage::LinkOnceOdr
            | Linkage::WeakOdr
    )
}

struct CanonicalFunc {
    /// Deterministic byte stream of all alpha-canonicalized metadata, CFG, slots, and instructions
    /// (with defined callee identities abstracted so mutually recursive SCCs bucket together).
    static_body: Vec<u8>,
    /// Ordered list of defined `FuncId`s referenced at abstracted positions inside `static_body`.
    defined_callee_refs: Vec<FuncId>,
}

struct ByteEncoder {
    buf: Vec<u8>,
}

impl ByteEncoder {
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
        };
        self.u8(tag);
    }

    fn cpu_features(&mut self, feat: CpuFeatures) {
        match feat {
            CpuFeatures::AArch64(a) => {
                self.u8(0);
                self.bool(a.neon);
                self.bool(a.dotprod);
                self.bool(a.lse);
                self.bool(a.fp16);
                self.bool(a.crc);
                self.bool(a.sha2);
                self.bool(a.rcpc);
            }
            CpuFeatures::X86_64(x) => {
                self.u8(1);
                self.bool(x.sse3);
                self.bool(x.ssse3);
                self.bool(x.sse41);
                self.bool(x.sse42);
                self.bool(x.popcnt);
                self.bool(x.bmi1);
                self.bool(x.bmi2);
                self.bool(x.lzcnt);
                self.bool(x.f16c);
                self.bool(x.avx);
                self.bool(x.avx2);
                self.bool(x.fma);
                self.bool(x.avx512f);
                self.bool(x.avx512bw);
                self.bool(x.avx512dq);
                self.bool(x.avx512vl);
                self.bool(x.avx512vbmi);
                self.bool(x.avx512vpopcntdq);
                self.bool(x.xsave_xgetbv);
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
            }
        }
        self.u32(sig.ret_attrs.len() as u32);
        for ra in &sig.ret_attrs {
            self.abi_ext(ra.ext);
        }
    }
}

const TAG_DIRECT_DEFINED: u8 = 0xD1;
const TAG_DIRECT_EXTERN: u8 = 0xE1;
const TAG_INDIRECT_CALL: u8 = 0xC1;
const TAG_ADDR_DEFINED_UNNAMED: u8 = 0xA1;
const TAG_ADDR_EXACT_FUNC: u8 = 0xA2;
const TAG_ADDR_DATA: u8 = 0xA3;
const TAG_ADDR_DATA_CANON: u8 = 0xA4;
const MAX_CANON_DATA_DEPTH: u8 = 4;

fn encode_func_ref(
    module: &Module,
    enc: &mut ByteEncoder,
    defined_refs: &mut Vec<FuncId>,
    fid: FuncId,
    is_address_observable: bool,
) {
    if let Some(callee) = module.defined_func(fid) {
        if is_address_observable && callee.meta.address_significant {
            // Taking the address of an `address_significant` function observes its exact
            // pointer identity, so two functions taking addresses of distinct `address_significant`
            // functions must NEVER be merged even if those targets are bisimilar.
            enc.u8(TAG_ADDR_EXACT_FUNC);
            enc.u32(fid.raw());
        } else {
            enc.u8(if is_address_observable {
                TAG_ADDR_DEFINED_UNNAMED
            } else {
                TAG_DIRECT_DEFINED
            });
            enc.signature(&callee.sig);
            defined_refs.push(fid);
        }
    } else {
        enc.u8(TAG_DIRECT_EXTERN);
        enc.u32(fid.raw());
    }
}

fn is_unnamed_rodata_name(name: &str) -> bool {
    name.starts_with("__wz_str_")
        || name.starts_with("__wz_rodata_")
        || name.starts_with("__wz_lut_")
        || name.starts_with("__wz_typeid_")
        || name.starts_with("__wz_vtable_")
        || name.starts_with("__wz_thin_ro_")
        || name.starts_with("__wz_sro_")
        || name.starts_with("__wz_shrod_")
        || name.starts_with("anon.")
        || name.starts_with(".L")
}

fn encode_data_ref(
    module: &Module,
    enc: &mut ByteEncoder,
    defined_refs: &mut Vec<FuncId>,
    did: DataId,
    depth: u8,
    visiting: &mut Vec<DataId>,
    can_canon_rodata: bool,
) {
    if can_canon_rodata
        && depth < MAX_CANON_DATA_DEPTH
        && !visiting.contains(&did)
        && let Some(d) = module.data_objects.get(did.index())
        && d.section == DataSection::Rodata
        && !d.writable
        && !d.bytes.is_empty()
        && matches!(d.linkage, Linkage::Internal | Linkage::Private)
        && is_unnamed_rodata_name(&d.name)
    {
        enc.u8(TAG_ADDR_DATA_CANON);
        enc.u32(d.align);
        enc.u32(d.bytes.len() as u32);
        enc.buf.extend_from_slice(&d.bytes);
        enc.u32(d.relocs.len() as u32);
        visiting.push(did);
        let mut reloc_order: Vec<usize> = (0..d.relocs.len()).collect();
        reloc_order.sort_unstable_by_key(|&i| d.relocs[i].offset);
        for ri in reloc_order {
            let reloc = &d.relocs[ri];
            enc.u32(reloc.offset);
            enc.u128(reloc.addend as u64 as u128);
            match reloc.kind {
                DataRelocKind::AbsPtr => enc.u8(0),
                DataRelocKind::ImgRel32 => enc.u8(1),
            }
            match reloc.target {
                GlobalRef::Data(target_did) => {
                    encode_data_ref(
                        module,
                        enc,
                        defined_refs,
                        target_did,
                        depth + 1,
                        visiting,
                        true,
                    );
                }
                GlobalRef::Func(fid) => {
                    encode_func_ref(module, enc, defined_refs, fid, true);
                }
            }
        }
        visiting.pop();
        return;
    }
    enc.u8(TAG_ADDR_DATA);
    enc.u32(did.raw());
}

fn encode_global_ref(
    module: &Module,
    enc: &mut ByteEncoder,
    defined_refs: &mut Vec<FuncId>,
    gref: GlobalRef,
    is_address_observable: bool,
    can_canon_rodata: bool,
) {
    match gref {
        GlobalRef::Data(did) => {
            let mut visiting = Vec::new();
            encode_data_ref(
                module,
                enc,
                defined_refs,
                did,
                0,
                &mut visiting,
                can_canon_rodata,
            );
        }
        GlobalRef::Func(fid) => {
            encode_func_ref(module, enc, defined_refs, fid, is_address_observable);
        }
    }
}

fn canonicalize_function(module: &Module, func: &Function) -> CanonicalFunc {
    let mut enc = ByteEncoder::new();
    let mut defined_refs: Vec<FuncId> = Vec::new();

    // 1. Signature, CPU features, unwind model, personality, and parameter flags.
    enc.signature(&func.sig);
    enc.cpu_features(func.meta.target_features);
    enc.bool(module.target.uses_seh());
    enc.bool(module.target.uses_compact_unwind());
    enc.bool(module.target.uses_eh_frame());
    match func.meta.personality {
        None => enc.u8(0),
        Some(pers) => {
            enc.u8(1);
            encode_func_ref(module, &mut enc, &mut defined_refs, pers, false);
        }
    }
    for &p in &func.params {
        let flags = func.value_meta(p).map_or(0, |m| m.flags.raw());
        enc.u16(flags);
    }

    // 2. Deterministic RPO block & SSA value numbering (2-pass for loop backedge Phis).
    let cfg = CfgInfo::compute(func);
    let rpo = cfg.rpo();

    let mut canon_bb: Vec<Option<u32>> = vec![None; func.blocks.len()];
    for (idx, &bb) in rpo.iter().enumerate() {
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
    for &bb in rpo {
        for iid in func.block_insts(bb) {
            let res = func.insts[iid.index()].result;
            if res.is_valid() && res.index() < canon_val.len() {
                canon_val[res.index()] = next_val;
                next_val += 1;
            }
        }
    }

    let mut slot_remap: Vec<u32> = vec![u32::MAX; func.slots.len()];
    let mut canon_slots: Vec<(u32, u32, bool)> = Vec::new();
    let mut intern_slot = |raw_slot: u32| -> u32 {
        let idx = raw_slot as usize;
        if idx >= slot_remap.len() {
            return u32::MAX;
        }
        if slot_remap[idx] == u32::MAX {
            let cid = canon_slots.len() as u32;
            slot_remap[idx] = cid;
            let s = &func.slots[idx];
            canon_slots.push((s.size, s.align, s.addr_taken));
        }
        slot_remap[idx]
    };

    let map_val = |raw: u32| -> u32 {
        let vid = ValueId::new(raw);
        if vid.is_valid() && vid.index() < canon_val.len() {
            canon_val[vid.index()]
        } else {
            u32::MAX
        }
    };
    let map_bb = |raw: u32| -> u32 {
        let bb = BlockId::new(raw);
        if bb.is_valid() && bb.index() < canon_bb.len() {
            canon_bb[bb.index()].unwrap_or(u32::MAX)
        } else {
            u32::MAX
        }
    };

    // 3. Emit RPO basic blocks and canonicalized instructions.
    enc.u32(rpo.len() as u32);
    for &bb in rpo {
        let insts: Vec<_> = func.block_insts(bb).collect();
        enc.u32(insts.len() as u32);

        for iid in insts {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            enc.u16(inst.op as u16);
            enc.u16(inst.flags.raw());

            let res_ty = if inst.result.is_valid() {
                let ty = func.value_type(inst.result).unwrap_or(TypeId::INVALID);
                enc.u16(ty.raw());
                Some(ty)
            } else {
                enc.u16(TypeId::VOID.raw());
                None
            };

            match inst.op {
                Opcode::ConstInt => {
                    let bits = res_ty.and_then(TypeId::int_bits).unwrap_or(128);
                    let c = match func.aux_consts.get(inst.ops_start as usize) {
                        Some(ConstData::Int(v)) => mask_bits(*v, bits),
                        _ => 0,
                    };
                    enc.u128(c);
                }
                Opcode::ConstFloat => {
                    let c = match func.aux_consts.get(inst.ops_start as usize) {
                        Some(ConstData::Float(v)) => *v,
                        _ => 0,
                    };
                    enc.u128(c);
                }
                Opcode::ConstVec => {
                    if let Some(ConstData::Vec { bytes, len }) =
                        func.aux_consts.get(inst.ops_start as usize)
                    {
                        let n = (*len as usize).min(64);
                        enc.bytes(&bytes[..n]);
                    } else {
                        enc.u32(0);
                    }
                }
                Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::Unreachable => {}
                Opcode::Trap | Opcode::Fence => {
                    enc.u16(inst.aux);
                }
                Opcode::Phi => {
                    let mut incs: Vec<(u32, u32)> = func
                        .phi_incomings(&inst)
                        .into_iter()
                        .filter_map(|(pred, val)| {
                            let cpred = canon_bb.get(pred.index()).copied().flatten()?;
                            Some((cpred, map_val(val.raw())))
                        })
                        .collect();
                    incs.sort_unstable();
                    enc.u32(incs.len() as u32);
                    for (cp, cv) in incs {
                        enc.u32(cp);
                        enc.u32(cv);
                    }
                }
                Opcode::Jump => {
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_bb));
                }
                Opcode::Branch => {
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(1).copied().map_or(u32::MAX, map_bb));
                    enc.u32(ops.get(2).copied().map_or(u32::MAX, map_bb));
                }
                Opcode::Switch => {
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(1).copied().map_or(u32::MAX, map_bb));
                    if let Some(sw) = func.aux_switches.get(inst.aux as usize) {
                        let mut sorted_cases: Vec<(u128, u32)> = sw
                            .cases
                            .iter()
                            .map(|&(k, tgt)| (k, map_bb(tgt.raw())))
                            .collect();
                        sorted_cases.sort_unstable_by_key(|&(k, _)| k);
                        enc.u32(sorted_cases.len() as u32);
                        for (k, ctgt) in sorted_cases {
                            enc.u128(k);
                            enc.u32(ctgt);
                        }
                    } else {
                        enc.u32(0);
                    }
                }
                Opcode::Call | Opcode::TailCall | Opcode::IndirectCall | Opcode::Invoke => {
                    if let Some(cd) = func.aux_calls.get(inst.aux as usize) {
                        match &cd.target {
                            CallTarget::Direct(callee) => {
                                encode_func_ref(
                                    module,
                                    &mut enc,
                                    &mut defined_refs,
                                    *callee,
                                    false,
                                );
                            }
                            CallTarget::Indirect(sig) => {
                                enc.u8(TAG_INDIRECT_CALL);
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
                    }
                    if inst.op == Opcode::Invoke {
                        enc.u32(ops.first().copied().map_or(u32::MAX, map_bb));
                        enc.u32(ops.get(1).copied().map_or(u32::MAX, map_bb));
                        let args = ops.get(2..).unwrap_or(&[]);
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
                Opcode::LandingPad => {
                    if let Some(EhAux::LandingPad {
                        personality,
                        is_cleanup,
                        clauses,
                    }) = func.aux_eh.get(inst.aux as usize)
                    {
                        encode_func_ref(module, &mut enc, &mut defined_refs, *personality, false);
                        enc.bool(*is_cleanup);
                        enc.u32(clauses.len() as u32);
                        for clause in clauses {
                            match clause {
                                EhClause::Catch(gref) => {
                                    enc.u8(0);
                                    encode_global_ref(
                                        module,
                                        &mut enc,
                                        &mut defined_refs,
                                        *gref,
                                        true,
                                        false,
                                    );
                                }
                                EhClause::CatchAll => enc.u8(1),
                                EhClause::Filter(grefs) => {
                                    enc.u8(2);
                                    enc.u32(grefs.len() as u32);
                                    for &gref in grefs {
                                        encode_global_ref(
                                            module,
                                            &mut enc,
                                            &mut defined_refs,
                                            gref,
                                            true,
                                            false,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                Opcode::CatchSwitch => {
                    if let Some(EhAux::CatchSwitch {
                        parent_pad,
                        handlers,
                        unwind_dest,
                    }) = func.aux_eh.get(inst.aux as usize)
                    {
                        match parent_pad {
                            None => enc.u8(0),
                            Some(p) => {
                                enc.u8(1);
                                enc.u32(map_val(p.raw()));
                            }
                        }
                        enc.u32(handlers.len() as u32);
                        for &h in handlers {
                            enc.u32(map_bb(h.raw()));
                        }
                        match unwind_dest {
                            None => enc.u8(0),
                            Some(u) => {
                                enc.u8(1);
                                enc.u32(map_bb(u.raw()));
                            }
                        }
                    }
                }
                Opcode::CatchRet => {
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(1).copied().map_or(u32::MAX, map_bb));
                }
                Opcode::CleanupRet => {
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_val));
                    if inst.flags.contains(InstFlags::HAS_UNWIND_DEST) {
                        enc.u32(ops.get(1).copied().map_or(u32::MAX, map_bb));
                    }
                }
                Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                    let cs = ops.first().copied().map_or(u32::MAX, &mut intern_slot);
                    enc.u32(cs);
                }
                Opcode::AddrOfGlobal => {
                    if let Some(&raw) = ops.first() {
                        let gref = if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                            GlobalRef::Func(FuncId::new(raw))
                        } else {
                            GlobalRef::Data(wz_ir::DataId::new(raw))
                        };
                        encode_global_ref(module, &mut enc, &mut defined_refs, gref, true, true);
                    }
                }
                Opcode::Load | Opcode::AtomicLoad => {
                    enc.u16(inst.aux);
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(1).copied().unwrap_or(0)); // align
                }
                Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
                    enc.u16(inst.aux);
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(1).copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(2).copied().unwrap_or(0)); // align
                }
                Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicCmpXchg
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore => {
                    enc.u16(inst.aux);
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(1).copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(2).copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(3).copied().unwrap_or(0)); // align
                }
                Opcode::VecShuffle => {
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(1).copied().map_or(u32::MAX, map_val));
                    if let Some(shuf) = func.aux_shuffles.get(inst.aux as usize) {
                        enc.bytes(shuf.as_slice());
                    } else {
                        enc.u32(0);
                    }
                }
                Opcode::InlineAsm => {
                    if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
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
                                    encode_global_ref(
                                        module,
                                        &mut enc,
                                        &mut defined_refs,
                                        *gref,
                                        true,
                                        false,
                                    );
                                }
                                AsmOperandKind::Const(c) => {
                                    enc.u8(6);
                                    enc.u128(*c as u128);
                                }
                            }
                        }
                    }
                }
                _ => {
                    // All remaining opcodes: aux + pure ValueId operands.
                    enc.u16(inst.aux);
                    enc.u32(ops.len() as u32);
                    for &w in ops {
                        enc.u32(map_val(w));
                    }
                }
            }
        }
    }

    // 4. Append canonical stack-slot descriptors in first-encounter order.
    enc.u32(canon_slots.len() as u32);
    for (size, align, addr_taken) in canon_slots {
        enc.u32(size);
        enc.u32(align);
        enc.bool(addr_taken);
    }

    CanonicalFunc {
        static_body: enc.buf,
        defined_callee_refs: defined_refs,
    }
}

// ---------------------------------------------------------------------------
// Phase 2: Moore/Hopcroft Fixed-Point Partition Refinement
// ---------------------------------------------------------------------------

fn refine_partitions(
    module: &Module,
    canon_by_fid: &FxHashMap<FuncId, CanonicalFunc>,
    mut multi_classes: Vec<Vec<FuncId>>,
) -> Vec<Vec<FuncId>> {
    // Assign every defined function a class ID:
    // - members of `multi_classes[k]` share class ID `k`
    // - singletons and ineligible defined functions each receive a unique singleton class ID.
    let mut class_of: FxHashMap<FuncId, u32> = FxHashMap::default();
    let assign_classes = |classes: &[Vec<FuncId>], map: &mut FxHashMap<FuncId, u32>| {
        map.clear();
        let mut next_id = 0u32;
        for group in classes {
            for &fid in group {
                map.insert(fid, next_id);
            }
            next_id += 1;
        }
        for func in &module.functions {
            map.entry(func.id).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
        }
    };

    assign_classes(&multi_classes, &mut class_of);

    loop {
        let mut changed = false;
        let mut next_multi: Vec<Vec<FuncId>> = Vec::with_capacity(multi_classes.len());

        for group in &multi_classes {
            let mut split_map: FxHashMap<Vec<u32>, Vec<FuncId>> = FxHashMap::default();
            let mut key_order: Vec<Vec<u32>> = Vec::new();

            for &fid in group {
                let refs = &canon_by_fid[&fid].defined_callee_refs;
                let sig: Vec<u32> = refs
                    .iter()
                    .map(|callee| class_of.get(callee).copied().unwrap_or(u32::MAX))
                    .collect();
                let entry = split_map.entry(sig.clone()).or_insert_with(|| {
                    key_order.push(sig);
                    Vec::new()
                });
                entry.push(fid);
            }

            if key_order.len() > 1 {
                changed = true;
            }
            for k in key_order {
                if let Some(sub) = split_map.remove(&k)
                    && sub.len() >= 2
                {
                    next_multi.push(sub);
                }
            }
        }

        multi_classes = next_multi;
        if !changed || multi_classes.is_empty() {
            break;
        }
        assign_classes(&multi_classes, &mut class_of);
    }

    multi_classes
}

// ---------------------------------------------------------------------------
// Phase 3: Address-Significance Folding Policy & FuncId Remapping
// ---------------------------------------------------------------------------

fn linkage_priority(linkage: Linkage) -> u8 {
    match linkage {
        Linkage::External => 0,
        Linkage::WeakOdr | Linkage::LinkOnceOdr => 1,
        Linkage::Internal => 2,
        Linkage::Private => 3,
        _ => 4,
    }
}

fn is_externally_visible_linkage(linkage: Linkage) -> bool {
    matches!(
        linkage,
        Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
    )
}

fn has_inline_asm(func: &Function) -> bool {
    (0..func.blocks.len()).any(|bi| {
        func.block_insts(BlockId::from_usize(bi))
            .any(|iid| func.insts[iid.index()].op == Opcode::InlineAsm)
    })
}

fn live_inst_count_at_least(func: &Function, min_insts: usize) -> bool {
    let cfg = CfgInfo::compute(func);
    let mut inst_count = 0usize;
    for &bb in cfg.rpo() {
        for _ in func.block_insts(bb) {
            inst_count += 1;
            if inst_count >= min_insts {
                return true;
            }
        }
    }
    false
}

fn can_emit_tail_call_thunk(dup: &Function, canon: &Function) -> bool {
    if dup.sig.variadic || canon.sig.variadic {
        return false;
    }
    if dup.sig != canon.sig {
        return false;
    }
    if matches!(dup.sig.calling_conv, CallingConv::Naked) {
        return false;
    }
    if dup
        .sig
        .param_attrs
        .iter()
        .any(|a| matches!(a.kind, ParamKind::ByVal { .. }))
    {
        return false;
    }
    // Skip functions already at <= 1 instruction (e.g. a single `Return` or existing `TailCall` thunk)
    // so thunk replacement always strictly reduces body size and stays idempotent.
    live_inst_count_at_least(dup, 2)
}

fn build_tail_call_thunk(dup: &Function, canon_id: FuncId) -> Function {
    let mut meta = dup.meta.clone();
    meta.personality = None;
    let mut thunk = Function::new(dup.id, dup.name.clone(), dup.sig.clone(), meta);
    for (i, &old_p) in dup.params.iter().enumerate() {
        if let Some(old_meta) = dup.value_meta(old_p)
            && i < thunk.values.len()
        {
            thunk.values[i].flags = old_meta.flags;
        }
    }
    let bb0 = thunk.create_block();
    let arg_words: Vec<u32> = thunk.params.iter().map(|v| v.raw()).collect();
    let (ops_start, ops_len) = thunk.push_operands(&arg_words);
    let call_idx = thunk.aux_calls.len() as u16;
    thunk.aux_calls.push(CallData {
        target: CallTarget::Direct(canon_id),
        fixed_arg_count: None,
        funclet: None,
    });
    thunk.append_inst(
        bb0,
        Inst {
            op: Opcode::TailCall,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: call_idx,
        },
    );
    thunk.recompute_cfg();
    thunk
}

struct PendingAlias {
    name: String,
    old_canon: FuncId,
    linkage: Linkage,
    visibility: Visibility,
}

enum FoldOutcome {
    Unchanged,
    ThunksOnly,
    Removed,
}

fn is_local_linkage(linkage: Linkage) -> bool {
    matches!(linkage, Linkage::Internal | Linkage::Private)
}

fn strip_wz_disambig_suffix(mut name: &str) -> &str {
    while let Some((prefix, tail)) = name.rsplit_once("__wz") {
        let rest = match tail.as_bytes().first() {
            Some(b'm' | b's') => &tail[1..],
            _ => break,
        };
        let Some((mod_digits, after_f)) = rest.split_once("_f") else {
            break;
        };
        if mod_digits.is_empty() || !mod_digits.bytes().all(|b| b.is_ascii_digit()) {
            break;
        }
        let valid_tail = if let Some((fn_digits, extra)) = after_f.split_once('_') {
            !fn_digits.is_empty()
                && fn_digits.bytes().all(|b| b.is_ascii_digit())
                && !extra.is_empty()
                && extra.bytes().all(|b| b.is_ascii_digit())
        } else {
            !after_f.is_empty() && after_f.bytes().all(|b| b.is_ascii_digit())
        };
        if !valid_tail {
            break;
        }
        name = prefix;
    }
    name
}

fn rust_mangled_base(name: &str) -> Option<&str> {
    let base = strip_wz_disambig_suffix(name);
    (base.starts_with("_R") || base.starts_with("_ZN")).then_some(base)
}

fn collect_actually_addr_taken_funcs(module: &Module) -> FxHashSet<FuncId> {
    let mut addr_taken: FxHashSet<FuncId> = FxHashSet::default();
    let has_global_asm = !module.global_asm.is_empty();

    for alias in &module.aliases {
        addr_taken.insert(alias.target);
    }
    for data in &module.data_objects {
        if data.name.starts_with("__wz_vtable_")
            && data.section == DataSection::Rodata
            && !data.writable
        {
            continue;
        }
        for reloc in &data.relocs {
            if let GlobalRef::Func(fid) = reloc.target {
                addr_taken.insert(fid);
            }
        }
    }
    for func in &module.functions {
        if !is_local_linkage(func.meta.linkage) || func.meta.pin_identity {
            addr_taken.insert(func.id);
        }
        if has_global_asm
            && module
                .global_asm
                .iter()
                .any(|asm| asm.contains(func.name.as_str()))
        {
            addr_taken.insert(func.id);
        }
        if let Some(pers) = func.meta.personality {
            addr_taken.insert(pers);
        }
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                match inst.op {
                    Opcode::AddrOfGlobal
                        if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
                            && inst.ops_len >= 1 =>
                    {
                        addr_taken.insert(FuncId::new(func.operand_pool[inst.ops_start as usize]));
                    }
                    Opcode::InlineAsm => {
                        if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                            for op in &asm.operands {
                                if let AsmOperandKind::Sym(GlobalRef::Func(fid)) = *op {
                                    addr_taken.insert(fid);
                                }
                            }
                        }
                    }
                    Opcode::LandingPad => {
                        if let Some(EhAux::LandingPad {
                            personality,
                            clauses,
                            ..
                        }) = func.aux_eh.get(inst.aux as usize)
                        {
                            addr_taken.insert(*personality);
                            for clause in clauses {
                                match clause {
                                    EhClause::Catch(GlobalRef::Func(fid)) => {
                                        addr_taken.insert(*fid);
                                    }
                                    EhClause::Filter(grefs) => {
                                        for gref in grefs {
                                            if let GlobalRef::Func(fid) = gref {
                                                addr_taken.insert(*fid);
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    addr_taken
}

fn apply_folding(module: &mut Module, level: OptLevel, classes: Vec<Vec<FuncId>>) -> FoldOutcome {
    let is_size_opt = optimize_for_size(level);
    let is_speed_opt = matches!(level, OptLevel::Default | OptLevel::Aggressive);
    let addr_taken = collect_actually_addr_taken_funcs(module);
    let data_names: FxHashSet<String> = module
        .data_objects
        .iter()
        .map(|d| d.name.clone())
        .collect();
    let alias_names: FxHashSet<String> =
        module.aliases.iter().map(|a| a.name.clone()).collect();

    let mut remove_map: FxHashMap<FuncId, FuncId> = FxHashMap::default();
    let mut thunk_map: FxHashMap<FuncId, FuncId> = FxHashMap::default();
    let mut touched_canons: FxHashSet<FuncId> = FxHashSet::default();
    let mut warm_canons: FxHashSet<FuncId> = FxHashSet::default();

    for mut members in classes {
        // Pick deterministic canonical representative:
        // 1. Exported linkage first (`External` < `WeakOdr`/`LinkOnceOdr` < `Internal` < `Private`)
        // 2. `address_significant` first (so unnamed duplicates fold cleanly onto it)
        // 3. Actually address-taken first (so non-address-taken locals fold cleanly onto it)
        // 4. Lowest `FuncId`.
        members.sort_unstable_by_key(|&fid| {
            let f = module.defined_func(fid).unwrap();
            (
                linkage_priority(f.meta.linkage),
                !f.meta.address_significant,
                !addr_taken.contains(&fid),
                fid.raw(),
            )
        });
        let canon_id = members[0];
        let canon_fn = module.defined_func(canon_id).unwrap();
        let mut base_canon: FxHashMap<&str, FuncId> = FxHashMap::default();
        if let Some(base) = rust_mangled_base(&canon_fn.name) {
            base_canon.insert(base, canon_id);
        }

        for &dup_id in &members[1..] {
            let dup_fn = module.defined_func(dup_id).unwrap();
            let dup_is_local = is_local_linkage(dup_fn.meta.linkage);
            let direct_target = if !dup_fn.meta.address_significant
                || (dup_is_local && !addr_taken.contains(&dup_id))
            {
                Some(canon_id)
            } else if dup_is_local && let Some(dup_base) = rust_mangled_base(&dup_fn.name) {
                if let Some(&rep) = base_canon.get(dup_base) {
                    Some(rep)
                } else {
                    base_canon.insert(dup_base, dup_id);
                    None
                }
            } else {
                None
            };

            if let Some(target_canon) = direct_target {
                // Ensure emitting an alias (if externally visible or in global_asm) won't collide with a data/alias symbol.
                let needs_alias = is_externally_visible_linkage(dup_fn.meta.linkage)
                    || module
                        .global_asm
                        .iter()
                        .any(|asm| asm.contains(dup_fn.name.as_str()));
                if needs_alias
                    && (data_names.contains(&dup_fn.name) || alias_names.contains(&dup_fn.name))
                {
                    continue;
                }
                remove_map.insert(dup_id, target_canon);
                touched_canons.insert(target_canon);
                if !dup_fn.meta.cold {
                    warm_canons.insert(target_canon);
                }
            } else if can_emit_tail_call_thunk(dup_fn, canon_fn)
                && (is_size_opt
                    || (is_speed_opt
                        && !dup_fn.meta.always_inline
                        && live_inst_count_at_least(dup_fn, 5)
                        && (!has_inline_asm(dup_fn) || live_inst_count_at_least(dup_fn, 12))))
            {
                thunk_map.insert(dup_id, canon_id);
                touched_canons.insert(canon_id);
                if !dup_fn.meta.cold {
                    warm_canons.insert(canon_id);
                }
            }
        }
    }

    if remove_map.is_empty() && thunk_map.is_empty() {
        return FoldOutcome::Unchanged;
    }

    // 1. Replace thunked `address_significant` duplicates with 1-instruction `TailCall(canon)` thunks.
    let mut sorted_thunks: Vec<(FuncId, FuncId)> = thunk_map.iter().map(|(&d, &c)| (d, c)).collect();
    sorted_thunks.sort_unstable_by_key(|&(d, _)| d);
    for (dup_id, canon_id) in sorted_thunks {
        if let Some(dup_fn) = module.defined_func(dup_id) {
            let thunk = build_tail_call_thunk(dup_fn, canon_id);
            if let Some(slot) = module.defined_func_mut(dup_id) {
                *slot = thunk;
            }
        }
    }

    // 2. Sanitize canonical representatives receiving folded duplicates.
    // Propagate warmth through any thunked intermediate representative (e.g. a cold
    // Rust-mangled representative that received a warm same-base duplicate).
    for (&dup_id, &canon_id) in &thunk_map {
        if warm_canons.contains(&dup_id) {
            warm_canons.insert(canon_id);
        }
    }
    for canon_id in touched_canons {
        if let Some(canon_fn) = module.defined_func_mut(canon_id) {
            canon_fn.value_ranges.clear();
            if warm_canons.contains(&canon_id) {
                canon_fn.meta.cold = false;
            }
        }
    }

    // 3. Collect pending zero-byte `FuncAlias` entries before removing `!address_significant` bodies.
    let mut pending_aliases: Vec<PendingAlias> = Vec::new();
    let mut sorted_removes: Vec<(FuncId, FuncId)> =
        remove_map.iter().map(|(&d, &c)| (d, c)).collect();
    sorted_removes.sort_unstable_by_key(|&(d, _)| d);

    for &(dup_id, canon_id) in &sorted_removes {
        if let Some(dup_fn) = module.defined_func(dup_id) {
            let needs_alias = is_externally_visible_linkage(dup_fn.meta.linkage)
                || module
                    .global_asm
                    .iter()
                    .any(|asm| asm.contains(dup_fn.name.as_str()));
            if needs_alias {
                pending_aliases.push(PendingAlias {
                    name: dup_fn.name.clone(),
                    old_canon: canon_id,
                    linkage: dup_fn.meta.linkage,
                    visibility: dup_fn.meta.visibility,
                });
            }
        }
    }

    // 4. Compact `module.functions` and `module.func_index`, building `old_to_new` FuncId map.
    let total_old = module.func_index.len();
    let mut old_to_new: Vec<FuncId> = vec![FuncId::INVALID; total_old];

    if remove_map.is_empty() {
        for (i, slot) in old_to_new.iter_mut().enumerate() {
            *slot = FuncId::from_usize(i);
        }
    } else {
        let old_functions = std::mem::take(&mut module.functions);
        let old_index = std::mem::take(&mut module.func_index);
        let mut func_slots: Vec<Option<Function>> = old_functions.into_iter().map(Some).collect();

        let mut new_functions: Vec<Function> = Vec::with_capacity(func_slots.len());
        let mut new_index: Vec<FuncEntry> = Vec::with_capacity(old_index.len());

        for (old_idx, entry) in old_index.into_iter().enumerate() {
            let old_fid = FuncId::from_usize(old_idx);
            match entry {
                FuncEntry::Defined(fi) => {
                    if remove_map.contains_key(&old_fid) {
                        continue;
                    }
                    let new_fid = FuncId::from_usize(new_index.len());
                    let new_fi = new_functions.len() as u32;
                    let mut func = func_slots[fi as usize]
                        .take()
                        .expect("valid FuncEntry::Defined index");
                    func.id = new_fid;
                    new_functions.push(func);
                    new_index.push(FuncEntry::Defined(new_fi));
                    old_to_new[old_idx] = new_fid;
                }
                FuncEntry::Extern(ei) => {
                    let new_fid = FuncId::from_usize(new_index.len());
                    module.extern_funcs[ei as usize].id = new_fid;
                    new_index.push(FuncEntry::Extern(ei));
                    old_to_new[old_idx] = new_fid;
                }
            }
        }

        // Map every removed `dup` to its canonical representative's new `FuncId`.
        for &(dup_id, canon_id) in &sorted_removes {
            old_to_new[dup_id.index()] = old_to_new[canon_id.index()];
        }

        module.functions = new_functions;
        module.func_index = new_index;
    }

    // 5. Remap all `FuncId` references across aliases, data relocs, and surviving functions.
    let addr_remap = |old_fid: FuncId| -> FuncId {
        if old_fid.is_invalid() || old_fid.index() >= old_to_new.len() {
            old_fid
        } else {
            old_to_new[old_fid.index()]
        }
    };
    let direct_call_remap = |old_fid: FuncId| -> FuncId {
        let resolved = remove_map.get(&old_fid).copied().unwrap_or(old_fid);
        let redirected = thunk_map.get(&resolved).copied().unwrap_or(resolved);
        addr_remap(redirected)
    };

    for alias in &mut module.aliases {
        alias.target = addr_remap(alias.target);
    }
    for pa in pending_aliases {
        module.add_alias(pa.name, addr_remap(pa.old_canon), pa.linkage, pa.visibility);
    }

    for data in &mut module.data_objects {
        for reloc in &mut data.relocs {
            if let GlobalRef::Func(fid) = reloc.target {
                reloc.target = GlobalRef::Func(addr_remap(fid));
            }
        }
    }

    for func in &mut module.functions {
        if let Some(pers) = func.meta.personality {
            func.meta.personality = Some(addr_remap(pers));
        }
        for cd in &mut func.aux_calls {
            if let CallTarget::Direct(fid) = &mut cd.target {
                *fid = direct_call_remap(*fid);
            }
        }
        for eh in &mut func.aux_eh {
            if let EhAux::LandingPad {
                personality,
                clauses,
                ..
            } = eh
            {
                *personality = addr_remap(*personality);
                for clause in clauses {
                    match clause {
                        EhClause::Catch(GlobalRef::Func(fid)) => {
                            *fid = addr_remap(*fid);
                        }
                        EhClause::Filter(grefs) => {
                            for gref in grefs {
                                if let GlobalRef::Func(fid) = gref {
                                    *fid = addr_remap(*fid);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        for asm in &mut func.aux_asm {
            for op in &mut asm.operands {
                if let AsmOperandKind::Sym(GlobalRef::Func(fid)) = op {
                    *fid = addr_remap(*fid);
                }
            }
        }
        let live_addr_insts: Vec<usize> = (0..func.blocks.len())
            .flat_map(|bi| func.block_insts(BlockId::from_usize(bi)))
            .filter_map(|iid| {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::AddrOfGlobal
                    && inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
                    && inst.ops_len >= 1
                {
                    Some(inst.ops_start as usize)
                } else {
                    None
                }
            })
            .collect();
        for op_idx in live_addr_insts {
            let old_fid = FuncId::new(func.operand_pool[op_idx]);
            func.operand_pool[op_idx] = addr_remap(old_fid).raw();
        }
    }

    if remove_map.is_empty() {
        FoldOutcome::ThunksOnly
    } else {
        FoldOutcome::Removed
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, FunctionMeta, ICmpPred, InterpConfig, InterpStatus, InterpValue, Interpreter,
        Linkage, ModuleBuilder, Opcode, Signature, TargetSpec, TypeId, verify_module,
    };
    use wz_target::OptLevel;

    use super::*;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    fn test_target() -> TargetSpec {
        TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap()
    }

    fn build_add_const_fn(
        mb: &mut ModuleBuilder,
        name: &str,
        addend: u128,
        address_significant: bool,
        linkage: Linkage,
    ) -> FuncId {
        let mut meta = FunctionMeta::new(test_target().features);
        meta.address_significant = address_significant;
        meta.linkage = linkage;
        let fid = mb.declare_function_with_meta(
            name,
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            meta,
        );
        let mut fb = mb.build_function(fid);
        let x = fb.param(0);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let c = fb.const_int(TypeId::I64, addend);
        let sum = fb.add(x, c);
        fb.ret(&[sum]);
        fb.finish();
        fid
    }

    #[test]
    fn unnamed_addr_duplicates_removed_with_zero_byte_alias() {
        let mut mb = ModuleBuilder::new(test_target());
        let f1 = build_add_const_fn(&mut mb, "vec_usize_len", 7, false, Linkage::External);
        let f2 = build_add_const_fn(&mut mb, "vec_u8ptr_len", 7, false, Linkage::External);
        let main_id = mb.declare_function("main", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(main_id);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let r1 = fb.call(f1, &[x], TypeId::I64, None, None);
            let r2 = fb.call(f2, &[r1.unwrap()], TypeId::I64, None, None);
            fb.ret(&[r2.unwrap()]);
            fb.finish();
        }
        // Also attach a DataReloc referencing `f2` to verify reloc remapping.
        let vtable = mb.add_data("vtable", 8, wz_ir::DataSection::Rodata, vec![0u8; 8]);
        mb.add_data_reloc(vtable, 0, GlobalRef::Func(f2), 0);

        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        // `vec_u8ptr_len` removed and aliased to `vec_usize_len` with zero body bytes!
        assert_eq!(module.functions.len(), 2);
        let alias = module.find_alias_by_name("vec_u8ptr_len").unwrap();
        let canon = module.find_func_by_name("vec_usize_len").unwrap();
        assert_eq!(alias.target, canon);
        assert_eq!(alias.linkage, Linkage::External);
        assert_eq!(module.data_objects[0].relocs[0].target, GlobalRef::Func(canon));

        // Execute `main(10)` -> `(10 + 7) + 7 == 24`.
        let new_main = module.find_func_by_name("main").unwrap();
        let mut interp = Interpreter::new(&module, InterpConfig::default());
        let out = interp.run(new_main, &[InterpValue::int(10, 64)]).unwrap();
        assert_eq!(out.status, InterpStatus::Returned(vec![InterpValue::int(24, 64)]));
    }

    #[test]
    fn address_significant_folds_to_tailcall_thunk_under_os_and_untouched_under_o2() {
        let mut mb = ModuleBuilder::new(test_target());
        let f1 = build_add_const_fn(&mut mb, "fn_a", 42, true, Linkage::External);
        let f2 = build_add_const_fn(&mut mb, "fn_b", 42, true, Linkage::External);
        // Caller compares `&fn_a != &fn_b` and also calls both.
        let check = mb.declare_function("check", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(check);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let pa = fb.addr_of_func(f1);
            let pb = fb.addr_of_func(f2);
            let neq = fb.icmp(ICmpPred::Ne, pa, pb);
            let neq64 = fb.cast(Opcode::ZExt, neq, TypeId::I64);
            let r2 = fb.call(f2, &[x], TypeId::I64, None, None);
            let out = fb.add(r2.unwrap(), neq64);
            fb.ret(&[out]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();

        // Under -O2: address_significant duplicates MUST remain untouched.
        {
            let mut m_o2 = module.clone();
            let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, test_target());
            cfg.verify_each = true;
            let mut pipe = OptPipeline::empty(cfg);
            pipe.add_module_pass(BisimulationIcfPass);
            pipe.run_module(&mut m_o2, None).unwrap();
            let fn_b = m_o2.defined_func(f2).unwrap();
            assert_eq!(fn_b.block_insts(BlockId::new(0)).count(), 3);
        }

        // Under -Os: fn_b becomes a 1-instruction `TailCall(fn_a)` thunk, preserving `&fn_a != &fn_b`!
        {
            let mut m_os = module.clone();
            let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
            cfg.verify_each = true;
            let mut pipe = OptPipeline::empty(cfg);
            pipe.add_module_pass(BisimulationIcfPass);
            pipe.run_module(&mut m_os, None).unwrap();
            verify_module(&m_os).unwrap();

            let fn_b = m_os.defined_func(f2).unwrap();
            let insts: Vec<_> = fn_b.block_insts(BlockId::new(0)).collect();
            assert_eq!(insts.len(), 1);
            assert_eq!(fn_b.insts[insts[0].index()].op, Opcode::TailCall);

            let mut interp = Interpreter::new(&m_os, InterpConfig::default());
            let out = interp.run(check, &[InterpValue::int(10, 64)]).unwrap();
            // 10 + 42 + 1 (since &fn_a != &fn_b) == 53!
            assert_eq!(out.status, InterpStatus::Returned(vec![InterpValue::int(53, 64)]));
        }
    }

    #[test]
    fn mutually_recursive_identical_sccs_fold_soundly() {
        let mut mb = ModuleBuilder::new(test_target());
        let mut meta = FunctionMeta::new(test_target().features);
        meta.address_significant = false;
        meta.linkage = Linkage::External;
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);

        let even_a = mb.declare_function_with_meta("even_a", sig.clone(), meta.clone());
        let odd_a = mb.declare_function_with_meta("odd_a", sig.clone(), meta.clone());
        let even_b = mb.declare_function_with_meta("even_b", sig.clone(), meta.clone());
        let odd_b = mb.declare_function_with_meta("odd_b", sig.clone(), meta);

        let build_parity = |mb: &mut ModuleBuilder, self_id: FuncId, other_id: FuncId, base_ret: u128| {
            let mut fb = mb.build_function(self_id);
            let n = fb.param(0);
            let entry = fb.create_block();
            let base = fb.create_block();
            let rec = fb.create_block();

            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let is_zero = fb.icmp(ICmpPred::Eq, n, zero);
            fb.branch(is_zero, base, rec);

            fb.switch_to_block(base);
            let r = fb.const_int(TypeId::I64, base_ret);
            fb.ret(&[r]);

            fb.switch_to_block(rec);
            let one = fb.const_int(TypeId::I64, 1);
            let nm1 = fb.sub(n, one);
            fb.tail_call(other_id, &[nm1], None);
            fb.finish();
        };

        build_parity(&mut mb, even_a, odd_a, 1);
        build_parity(&mut mb, odd_a, even_a, 0);
        build_parity(&mut mb, even_b, odd_b, 1);
        build_parity(&mut mb, odd_b, even_b, 0);

        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        // Both `even_b` -> `even_a` and `odd_b` -> `odd_a` must fold!
        assert_eq!(module.functions.len(), 2);
        assert_eq!(module.aliases.len(), 2);
        let new_even = module.find_func_by_name("even_a").unwrap();
        let new_odd = module.find_func_by_name("odd_a").unwrap();
        assert_eq!(module.find_alias_by_name("even_b").unwrap().target, new_even);
        assert_eq!(module.find_alias_by_name("odd_b").unwrap().target, new_odd);

        let mut interp = Interpreter::new(&module, InterpConfig::default());
        assert_eq!(
            interp.run(new_even, &[InterpValue::int(6, 64)]).unwrap().status,
            InterpStatus::Returned(vec![InterpValue::int(1, 64)])
        );
        assert_eq!(
            interp.run(new_even, &[InterpValue::int(7, 64)]).unwrap().status,
            InterpStatus::Returned(vec![InterpValue::int(0, 64)])
        );
    }

    #[test]
    fn non_bisimilar_callee_chains_never_fold() {
        let mut mb = ModuleBuilder::new(test_target());
        let leaf1 = build_add_const_fn(&mut mb, "leaf1", 1, false, Linkage::Internal);
        let leaf2 = build_add_const_fn(&mut mb, "leaf2", 2, false, Linkage::Internal);

        let build_wrapper = |mb: &mut ModuleBuilder, name: &str, callee: FuncId| {
            let mut meta = FunctionMeta::new(test_target().features);
            meta.address_significant = false;
            meta.linkage = Linkage::External;
            let fid = mb.declare_function_with_meta(
                name,
                Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
                meta,
            );
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.tail_call(callee, &[x], None);
            fb.finish();
            fid
        };

        let _w1 = build_wrapper(&mut mb, "wrap1", leaf1);
        let _w2 = build_wrapper(&mut mb, "wrap2", leaf2);
        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        // Phase 2 refinement must split `wrap1` and `wrap2` because `leaf1 != leaf2`.
        assert_eq!(module.functions.len(), 4);
        assert_eq!(module.aliases.len(), 0);
    }

    #[test]
    fn weak_any_naked_and_distinct_cpu_features_never_fold() {
        let mut mb = ModuleBuilder::new(test_target());
        // WeakAny pair: interposable, must NOT fold.
        let _w1 = build_add_const_fn(&mut mb, "weak1", 5, false, Linkage::WeakAny);
        let _w2 = build_add_const_fn(&mut mb, "weak2", 5, false, Linkage::WeakAny);

        // Distinct CpuFeatures pair (v1 baseline vs v3 AVX2): must NOT fold.
        let mut meta_v3 = FunctionMeta::new(CpuFeatures::X86_64(wz_target::X86_64Features::x86_64_v3()));
        meta_v3.address_significant = false;
        meta_v3.linkage = Linkage::External;
        let _f_base = build_add_const_fn(&mut mb, "feat_base", 9, false, Linkage::External);
        let f_v3 = mb.declare_function_with_meta(
            "feat_v3",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            meta_v3,
        );
        {
            let mut fb = mb.build_function(f_v3);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c = fb.const_int(TypeId::I64, 9);
            let sum = fb.add(x, c);
            fb.ret(&[sum]);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let mut cfg = OptPipelineConfig::for_level(OptLevel::MinSize, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        assert_eq!(module.functions.len(), 4);
        assert_eq!(module.aliases.len(), 0);
    }

    #[test]
    fn address_taking_wrappers_of_distinct_addr_sig_targets_do_not_fold() {
        let mut mb = ModuleBuilder::new(test_target());
        let h1 = build_add_const_fn(&mut mb, "h1", 11, true, Linkage::External);
        let h2 = build_add_const_fn(&mut mb, "h2", 11, true, Linkage::External);

        let build_get_ptr = |mb: &mut ModuleBuilder, name: &str, target: FuncId| {
            let mut meta = FunctionMeta::new(test_target().features);
            meta.address_significant = false;
            meta.linkage = Linkage::External;
            let fid = mb.declare_function_with_meta(
                name,
                Signature::new(vec![], vec![TypeId::PTR], CallingConv::Rust),
                meta,
            );
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.addr_of_func(target);
            fb.ret(&[p]);
            fb.finish();
            fid
        };
        let _g1 = build_get_ptr(&mut mb, "get_h1", h1);
        let _g2 = build_get_ptr(&mut mb, "get_h2", h2);

        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let mut cfg = OptPipelineConfig::for_level(OptLevel::Size, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        // `h2` folds to a 1-inst TailCall thunk, while `get_h1` and `get_h2` MUST NOT fold
        // because `&h1` and `&h2` have distinct observable function addresses!
        assert_eq!(module.functions.len(), 4);
        assert_eq!(module.aliases.len(), 0);
        let h2_fn = module.defined_func(h2).unwrap();
        assert_eq!(h2_fn.block_insts(BlockId::new(0)).count(), 1);
    }

    #[test]
    fn parallel_icf_phase1_is_bit_identical_to_single_thread_and_thunks_preserve_effects() {
        let target = test_target();
        let mut mb = ModuleBuilder::new(target);
        // 48 functions: 16 duplicate pairs (!address_significant) + 8 address_significant pairs.
        for g in 0..16u128 {
            let _a = build_add_const_fn(&mut mb, &format!("u_a_{g}"), g + 1, false, Linkage::Internal);
            let _b = build_add_const_fn(&mut mb, &format!("u_b_{g}"), g + 1, false, Linkage::Internal);
        }
        for g in 0..8u128 {
            let _a = build_add_const_fn(&mut mb, &format!("s_a_{g}"), g + 100, true, Linkage::External);
            let _b = build_add_const_fn(&mut mb, &format!("s_b_{g}"), g + 100, true, Linkage::External);
        }
        let base = mb.finish();
        assert_eq!(base.functions.len(), 48);

        for level in [OptLevel::Size, OptLevel::Aggressive] {
            let mut m1 = base.clone();
            let mut p1 = OptPipeline::empty(
                OptPipelineConfig::for_level(level, target).with_threads(1),
            );
            p1.add_module_pass(BisimulationIcfPass);
            p1.run_module(&mut m1, None).unwrap();
            verify_module(&m1).unwrap();

            let mut m4 = base.clone();
            let mut p4 = OptPipeline::empty(
                OptPipelineConfig::for_level(level, target).with_threads(4),
            );
            p4.add_module_pass(BisimulationIcfPass);
            p4.run_module(&mut m4, None).unwrap();
            verify_module(&m4).unwrap();

            assert_eq!(m1, m4, "ICF with threads=4 must be bit-identical to threads=1 ({level:?})");
            assert_eq!(m4.functions.len(), 32, "16 unnamed duplicates must fold away");
        }

        // Thunks-only folding (remove_map empty) must return PreservedAnalyses::EFFECTS.
        let mut mb_thunks = ModuleBuilder::new(target);
        let _t1 = build_add_const_fn(&mut mb_thunks, "t1", 77, true, Linkage::External);
        let _t2 = build_add_const_fn(&mut mb_thunks, "t2", 77, true, Linkage::External);
        let mut m_thunks = mb_thunks.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Size, target);
        let mut cache = AnalysisCache::new();
        let preserved = BisimulationIcfPass
            .run(&mut m_thunks, &cfg, &mut cache, None)
            .unwrap();
        assert_eq!(
            preserved,
            PreservedAnalyses::EFFECTS,
            "thunks-only ICF must preserve EFFECTS"
        );
    }

    #[test]
    fn internal_addr_sig_non_addr_taken_merges_at_o2_and_o3() {
        for level in [OptLevel::Default, OptLevel::Aggressive] {
            let mut mb = ModuleBuilder::new(test_target());
            let f1 = build_add_const_fn(&mut mb, "priv_a", 13, true, Linkage::Internal);
            let f2 = build_add_const_fn(&mut mb, "priv_b", 13, true, Linkage::Internal);
            let main_id = mb.declare_function(
                "main",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(main_id);
                let x = fb.param(0);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let r1 = fb.call(f1, &[x], TypeId::I64, None, None).unwrap();
                let r2 = fb.call(f2, &[r1], TypeId::I64, None, None).unwrap();
                fb.ret(&[r2]);
                fb.finish();
            }
            let mut module = mb.finish();
            verify_module(&module).unwrap();

            let mut cfg = OptPipelineConfig::for_level(level, test_target());
            cfg.verify_each = true;
            let mut pipe = OptPipeline::empty(cfg);
            pipe.add_module_pass(BisimulationIcfPass);
            pipe.run_module(&mut module, None).unwrap();
            verify_module(&module).unwrap();

            assert_eq!(
                module.functions.len(),
                2,
                "unobserved Internal addr_sig duplicates must merge at {level:?}"
            );
            assert!(module.aliases.is_empty());

            let new_main = module.find_func_by_name("main").unwrap();
            let mut interp = Interpreter::new(&module, InterpConfig::default());
            let out = interp.run(new_main, &[InterpValue::int(4, 64)]).unwrap();
            assert_eq!(
                out.status,
                InterpStatus::Returned(vec![InterpValue::int(30, 64)])
            );
        }
    }

    #[test]
    fn internal_addr_sig_addr_taken_same_rust_base_merges_at_o3() {
        let mut mb = ModuleBuilder::new(test_target());
        let f1 = build_add_const_fn(
            &mut mb,
            "_RNvCs123_4test3foo__wzm0_f1",
            21,
            true,
            Linkage::Internal,
        );
        let f2 = build_add_const_fn(
            &mut mb,
            "_RNvCs123_4test3foo__wzm2_f5",
            21,
            true,
            Linkage::Internal,
        );
        let f3 = build_add_const_fn(
            &mut mb,
            "_RNvCs123_4test3foo__wzs1_f9",
            21,
            true,
            Linkage::Internal,
        );
        // Distinct Rust base name (must NOT merge with `foo` when address-taken at -O3).
        let f_other = build_add_const_fn(
            &mut mb,
            "_RNvCs123_4test3bar__wzm3_f2",
            21,
            true,
            Linkage::Internal,
        );
        let check = mb.declare_function(
            "check",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(check);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p1 = fb.addr_of_func(f1);
            let p2 = fb.addr_of_func(f2);
            let p3 = fb.addr_of_func(f3);
            let po = fb.addr_of_func(f_other);
            let same_12 = fb.icmp(ICmpPred::Eq, p1, p2);
            let same_13 = fb.icmp(ICmpPred::Eq, p1, p3);
            let diff_other = fb.icmp(ICmpPred::Ne, p1, po);
            let b1 = fb.cast(Opcode::ZExt, same_12, TypeId::I64);
            let b2 = fb.cast(Opcode::ZExt, same_13, TypeId::I64);
            let b3 = fb.cast(Opcode::ZExt, diff_other, TypeId::I64);
            let r = fb.call(f2, &[x], TypeId::I64, None, None).unwrap();
            let s1 = fb.add(r, b1);
            let s2 = fb.add(s1, b2);
            let s3 = fb.add(s2, b3);
            fb.ret(&[s3]);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        // `f1`, `f2`, `f3` merge into 1; `f_other` and `check` remain (3 total).
        assert_eq!(module.functions.len(), 3);
        let new_check = module.find_func_by_name("check").unwrap();
        let mut interp = Interpreter::new(&module, InterpConfig::default());
        let out = interp.run(new_check, &[InterpValue::int(10, 64)]).unwrap();
        // (10 + 21) + 1 (same_12) + 1 (same_13) + 1 (diff_other) == 34.
        assert_eq!(
            out.status,
            InterpStatus::Returned(vec![InterpValue::int(34, 64)])
        );
    }

    #[test]
    fn internal_addr_sig_addr_taken_distinct_names_do_not_merge_at_o3() {
        let mut mb = ModuleBuilder::new(test_target());
        let f1 = build_add_const_fn(&mut mb, "fn_a", 42, true, Linkage::Internal);
        let f2 = build_add_const_fn(&mut mb, "fn_b", 42, true, Linkage::Internal);
        let check = mb.declare_function(
            "check",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(check);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let pa = fb.addr_of_func(f1);
            let pb = fb.addr_of_func(f2);
            let neq = fb.icmp(ICmpPred::Ne, pa, pb);
            let neq64 = fb.cast(Opcode::ZExt, neq, TypeId::I64);
            let r2 = fb.call(f2, &[x], TypeId::I64, None, None).unwrap();
            let out = fb.add(r2, neq64);
            fb.ret(&[out]);
            fb.finish();
        }
        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        assert_eq!(
            module.functions.len(),
            3,
            "distinct address-taken Internal addr_sig functions MUST NOT merge at -O3"
        );
        assert!(module.aliases.is_empty());
        assert_eq!(
            module.defined_func(f2).unwrap().block_insts(BlockId::new(0)).count(),
            3
        );
        let mut interp = Interpreter::new(&module, InterpConfig::default());
        let out = interp.run(check, &[InterpValue::int(10, 64)]).unwrap();
        // 10 + 42 + 1 (&fn_a != &fn_b) == 53.
        assert_eq!(
            out.status,
            InterpStatus::Returned(vec![InterpValue::int(53, 64)])
        );
    }

    #[test]
    fn internal_addr_sig_data_reloc_alias_and_global_asm_prevent_direct_merge_at_o3() {
        let mut mb = ModuleBuilder::new(test_target());
        let f_reloc = build_add_const_fn(&mut mb, "tbl_a", 7, true, Linkage::Internal);
        let _f_asm = build_add_const_fn(&mut mb, "asm_b", 7, true, Linkage::Internal);
        let f_alias = build_add_const_fn(&mut mb, "ali_c", 7, true, Linkage::Internal);
        let tbl = mb.add_data("fn_tbl", 8, wz_ir::DataSection::Rodata, vec![0u8; 8]);
        mb.add_data_reloc(tbl, 0, GlobalRef::Func(f_reloc), 0);

        let mut module = mb.finish();
        module.global_asm.push(".quad asm_b".to_owned());
        module.add_alias("ext_ali_c", f_alias, Linkage::External, Visibility::Default);
        verify_module(&module).unwrap();

        let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, test_target());
        cfg.verify_each = true;
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        assert_eq!(
            module.functions.len(),
            3,
            "Internal addr_sig functions referenced by DataReloc, global_asm, or FuncAlias must NOT merge at -O3"
        );
    }

    #[test]
    fn canonical_rodata_folds_private_identical_panic_locations() {
        let mut mb = ModuleBuilder::new(test_target());
        let file1 = mb.add_data(
            "__wz_str_file_1",
            1,
            wz_ir::DataSection::Rodata,
            b"src/lib.rs".to_vec(),
        );
        let file2 = mb.add_data(
            "__wz_str_file_2",
            1,
            wz_ir::DataSection::Rodata,
            b"src/lib.rs".to_vec(),
        );
        let loc1 = mb.add_data(
            "__wz_rodata_loc_1",
            8,
            wz_ir::DataSection::Rodata,
            vec![0u8; 16],
        );
        let loc2 = mb.add_data(
            "__wz_rodata_loc_2",
            8,
            wz_ir::DataSection::Rodata,
            vec![0u8; 16],
        );
        mb.add_data_reloc(loc1, 0, GlobalRef::Data(file1), 0);
        mb.add_data_reloc(loc2, 0, GlobalRef::Data(file2), 0);

        let build_ret_data = |mb: &mut ModuleBuilder, name: &str, did: DataId| {
            let mut meta = FunctionMeta::new(test_target().features);
            meta.linkage = Linkage::Internal;
            meta.address_significant = false;
            let fid = mb.declare_function_with_meta(
                name,
                Signature::new(vec![], vec![TypeId::PTR], CallingConv::Rust),
                meta,
            );
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.addr_of_data(did);
            fb.ret(&[p]);
            fb.finish();
            fid
        };
        let _f1 = build_ret_data(&mut mb, "panic_loc_a", loc1);
        let _f2 = build_ret_data(&mut mb, "panic_loc_b", loc2);

        let mut module = mb.finish();
        for did in [file1, file2, loc1, loc2] {
            module.data_objects[did.index()].linkage = Linkage::Internal;
        }
        verify_module(&module).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, test_target());
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        assert_eq!(
            module.functions.len(),
            1,
            "functions referencing distinct byte-identical Internal .rodata structs must fold"
        );
    }

    #[test]
    fn external_rodata_distinct_statics_do_not_fold() {
        let mut mb = ModuleBuilder::new(test_target());
        let ext1 = mb.add_data("EXT_A", 8, wz_ir::DataSection::Rodata, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        let ext2 = mb.add_data("EXT_B", 8, wz_ir::DataSection::Rodata, vec![1, 2, 3, 4, 5, 6, 7, 8]);

        let build_ret_data = |mb: &mut ModuleBuilder, name: &str, did: DataId| {
            let mut meta = FunctionMeta::new(test_target().features);
            meta.linkage = Linkage::Internal;
            meta.address_significant = false;
            let fid = mb.declare_function_with_meta(
                name,
                Signature::new(vec![], vec![TypeId::PTR], CallingConv::Rust),
                meta,
            );
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.addr_of_data(did);
            fb.ret(&[p]);
            fb.finish();
            fid
        };
        let _f1 = build_ret_data(&mut mb, "addr_ext_a", ext1);
        let _f2 = build_ret_data(&mut mb, "addr_ext_b", ext2);

        let mut module = mb.finish();
        module.data_objects[ext1.index()].linkage = Linkage::External;
        module.data_objects[ext2.index()].linkage = Linkage::External;
        verify_module(&module).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, test_target());
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        assert_eq!(
            module.functions.len(),
            2,
            "functions returning addresses of distinct External .rodata statics must NOT fold"
        );

        // Distinct module-private user `static S1`/`static S2` (`Linkage::Internal`, non-anonymous
        // name) MUST also preserve distinct pointer identity and NOT fold.
        let mut mb2 = ModuleBuilder::new(test_target());
        let s1 = mb2.add_data(
            "S1",
            8,
            wz_ir::DataSection::Rodata,
            vec![1, 2, 3, 4, 5, 6, 7, 8],
        );
        let s2 = mb2.add_data(
            "S2",
            8,
            wz_ir::DataSection::Rodata,
            vec![1, 2, 3, 4, 5, 6, 7, 8],
        );
        let _p1 = build_ret_data(&mut mb2, "addr_s1", s1);
        let _p2 = build_ret_data(&mut mb2, "addr_s2", s2);
        let mut module2 = mb2.finish();
        module2.data_objects[s1.index()].linkage = Linkage::Internal;
        module2.data_objects[s2.index()].linkage = Linkage::Internal;
        verify_module(&module2).unwrap();
        let mut pipe2 = OptPipeline::empty(OptPipelineConfig::for_level(
            OptLevel::Aggressive,
            test_target(),
        ));
        pipe2.add_module_pass(BisimulationIcfPass);
        pipe2.run_module(&mut module2, None).unwrap();
        verify_module(&module2).unwrap();
        assert_eq!(
            module2.functions.len(),
            2,
            "functions returning distinct Internal user statics S1/S2 must NOT fold"
        );
    }

    #[test]
    fn large_addr_sig_duplicates_fold_to_tailcall_thunk_at_o2_and_o3() {
        let build_large = |mb: &mut ModuleBuilder, name: &str, always_inline: bool| {
            let mut meta = FunctionMeta::new(test_target().features);
            meta.address_significant = true;
            meta.linkage = Linkage::External;
            meta.always_inline = always_inline;
            let fid = mb.declare_function_with_meta(
                name,
                Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
                meta,
            );
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c1 = fb.const_int(TypeId::I64, 3);
            let mut acc = x;
            for _ in 0..26 {
                acc = fb.add(acc, c1);
            }
            fb.ret(&[acc]);
            fb.finish();
            fid
        };

        for level in [OptLevel::Default, OptLevel::Aggressive] {
            let mut mb = ModuleBuilder::new(test_target());
            let f1 = build_large(&mut mb, "large_a", false);
            let f2 = build_large(&mut mb, "large_b", false);
            let check = mb.declare_function(
                "check",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(check);
                let x = fb.param(0);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let pa = fb.addr_of_func(f1);
                let pb = fb.addr_of_func(f2);
                let neq = fb.icmp(ICmpPred::Ne, pa, pb);
                let neq64 = fb.cast(Opcode::ZExt, neq, TypeId::I64);
                let r2 = fb.call(f2, &[x], TypeId::I64, None, None).unwrap();
                let out = fb.add(r2, neq64);
                fb.ret(&[out]);
                fb.finish();
            }
            let mut module = mb.finish();
            verify_module(&module).unwrap();

            let mut cfg = OptPipelineConfig::for_level(level, test_target());
            cfg.verify_each = true;
            let mut pipe = OptPipeline::empty(cfg);
            pipe.add_module_pass(BisimulationIcfPass);
            pipe.run_module(&mut module, None).unwrap();
            verify_module(&module).unwrap();

            let fn_b = module.defined_func(f2).unwrap();
            let insts: Vec<_> = fn_b.block_insts(BlockId::new(0)).collect();
            assert_eq!(insts.len(), 1, "large addr_sig dup must become TailCall thunk at {level:?}");
            assert_eq!(fn_b.insts[insts[0].index()].op, Opcode::TailCall);

            let mut interp = Interpreter::new(&module, InterpConfig::default());
            let out = interp.run(check, &[InterpValue::int(10, 64)]).unwrap();
            assert_eq!(
                out.status,
                InterpStatus::Returned(vec![InterpValue::int(10 + 26 * 3 + 1, 64)])
            );
        }
    }

    #[test]
    fn sro_and_shrod_unnamed_rodata_prefixes_fold() {
        for (p1, p2) in [
            ("__wz_sro_a", "__wz_sro_b"),
            ("__wz_shrod_a", "__wz_shrod_b"),
        ] {
            let mut mb = ModuleBuilder::new(test_target());
            let d1 = mb.add_data(p1, 8, wz_ir::DataSection::Rodata, b"constant".to_vec());
            let d2 = mb.add_data(p2, 8, wz_ir::DataSection::Rodata, b"constant".to_vec());
            let build_ret_data = |mb: &mut ModuleBuilder, name: &str, did: DataId| {
                let mut meta = FunctionMeta::new(test_target().features);
                meta.linkage = Linkage::Internal;
                meta.address_significant = false;
                let fid = mb.declare_function_with_meta(
                    name,
                    Signature::new(vec![], vec![TypeId::PTR], CallingConv::Rust),
                    meta,
                );
                let mut fb = mb.build_function(fid);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let p = fb.addr_of_data(did);
                fb.ret(&[p]);
                fb.finish();
                fid
            };
            let _f1 = build_ret_data(&mut mb, "fn_ro_a", d1);
            let _f2 = build_ret_data(&mut mb, "fn_ro_b", d2);
            let mut module = mb.finish();
            for did in [d1, d2] {
                module.data_objects[did.index()].linkage = Linkage::Internal;
            }
            verify_module(&module).unwrap();

            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, test_target());
            let mut pipe = OptPipeline::empty(cfg);
            pipe.add_module_pass(BisimulationIcfPass);
            pipe.run_module(&mut module, None).unwrap();
            verify_module(&module).unwrap();

            assert_eq!(
                module.functions.len(),
                1,
                "functions referencing identical Internal {p1}/{p2} rodata must fold"
            );
        }
    }

    #[test]
    fn wz_vtable_reloc_does_not_pin_local_addr_sig_as_addr_taken() {
        let mut mb = ModuleBuilder::new(test_target());
        let f1 = build_add_const_fn(&mut mb, "vt_a", 19, true, Linkage::Internal);
        let f2 = build_add_const_fn(&mut mb, "vt_b", 19, true, Linkage::Internal);
        let f3 = build_add_const_fn(&mut mb, "vt_c", 19, true, Linkage::Internal);
        let f4 = build_add_const_fn(&mut mb, "vt_d", 19, true, Linkage::Internal);
        let vt = mb.add_data("__wz_vtable_demo", 8, wz_ir::DataSection::Rodata, vec![0u8; 16]);
        mb.add_data_reloc(vt, 0, GlobalRef::Func(f1), 0);
        mb.add_data_reloc(vt, 8, GlobalRef::Func(f2), 0);
        let other1 = mb.add_data("user_table_1", 8, wz_ir::DataSection::Rodata, vec![0u8; 8]);
        mb.add_data_reloc(other1, 0, GlobalRef::Func(f3), 0);
        let other2 = mb.add_data("user_table_2", 8, wz_ir::DataSection::Rodata, vec![0u8; 8]);
        mb.add_data_reloc(other2, 0, GlobalRef::Func(f4), 0);

        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, test_target());
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        // `vt_a` and `vt_b` (only referenced by `__wz_vtable_*`) merge away directly;
        // `vt_c` and `vt_d` (referenced by non-vtable user tables, < 5 insts) stay distinct.
        assert_eq!(module.functions.len(), 2);
        assert!(module.find_func_by_name("vt_a").is_none());
        assert!(module.find_func_by_name("vt_b").is_none());
        assert!(module.find_func_by_name("vt_c").is_some());
        assert!(module.find_func_by_name("vt_d").is_some());
    }
}
