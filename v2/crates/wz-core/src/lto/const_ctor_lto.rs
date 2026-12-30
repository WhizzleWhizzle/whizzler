//! Cross-partition constant-constructor evaluation oracle builder for `-O3` ThinLTO.
//!
//! Extracts a compact read-only `Module` containing only the transitive defined-function call
//! cone (and referenced immutable `.rodata`) of direct callees that are invoked with compile-time
//! constant `.rodata` pointers across ThinLTO partitions (e.g., `IntoUrlSealed::into_url` ->
//! `url::parser::Parser::parse_url` -> `idna`), plus the `__wz_ctor_ptr_to_u64` probe helper.
//! Installed on worker threads via `wz_opt::push_scoped_const_ctor_oracle` so `ConstSpecializePass`
//! can fold cross-partition allocating constructors without inflating partition code size.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    CallTarget, DataId, DataReloc, DataSection, FuncEntry, FuncId, Function, GlobalRef, InstFlags,
    Linkage, Module, ModuleBuilder, Opcode, SlotId, TypeId, ValueFlags, ValueId, verify_module,
};
use wz_target::CallingConv;

use super::{collect_function_global_refs, is_local_linkage, remap_function_globals_sparse};
use crate::pre_lto::WzModuleMeta;

const MAX_ORACLE_FUNCS: usize = 8_000;
const MAX_FUNCS_PER_SEED: usize = 3_000;
const MAX_ORACLE_FUNC_INSTS: usize = 12_000;
const MAX_ORACLE_RODATA_BYTES: usize = 1_048_576;

enum SeedPtr {
    Rodata,
    Slot(SlotId),
}

fn seed_ptr(
    ir: &Module,
    def_ro_by_name: &FxHashMap<String, (usize, DataId)>,
    func: &Function,
    mut v: ValueId,
) -> Option<SeedPtr> {
    let mut loaded = false;
    for _ in 0..8 {
        let meta = func.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        let &base = func.inst_raw_operands(inst).first()?;
        match inst.op {
            Opcode::AddrOfGlobal if !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) => {
                let d = ir.data_object(DataId::new(base))?;
                return ((!d.writable && d.section == DataSection::Rodata && !d.bytes.is_empty())
                    || def_ro_by_name.contains_key(&d.name))
                    .then_some(SeedPtr::Rodata);
            }
            Opcode::AddrOfSlot => return (!loaded).then_some(SeedPtr::Slot(SlotId::new(base))),
            Opcode::Load => {
                loaded = true;
                v = ValueId::new(base);
            }
            Opcode::Bitcast | Opcode::PtrOffset => v = ValueId::new(base),
            _ => return None,
        }
    }
    None
}

fn is_raw_vec_alloc_helper(name: &str) -> bool {
    (name.contains("7raw_vec") || name.contains("RawVec"))
        && (name.contains("grow") || name.contains("reserve") || name.contains("allocate_in"))
}

fn is_skip_oracle_seed(name: &str) -> bool {
    name.contains("drop_glue")
        || name.contains("drop_in_place")
        || name.contains("unwrap_failed")
        || name.contains("9panicking")
        || name.contains("5panic9panic_fmt")
        || name.contains("core3fmt")
        || name.contains("rust_alloc")
        || name.contains("rust_dealloc")
        || name.contains("rust_realloc")
}

fn is_skip_oracle_callee(name: &str) -> bool {
    name.contains("unwrap_failed")
        || name.contains("9panicking")
        || name.contains("5panic9panic_fmt")
        || name.contains("handle_error")
        || name.contains("rust_alloc")
        || name.contains("rust_dealloc")
        || name.contains("rust_realloc")
}

/// Builds a compact read-only cross-partition evaluation oracle `Module` for `-O3` ThinLTO
/// constant-constructor folding, returning `None` if no `.rodata`-taking candidate callees exist.
pub(crate) fn build_const_ctor_oracle(
    partitions: &mut [(Module, WzModuleMeta)],
) -> Option<(Arc<Module>, std::collections::HashSet<String>)> {
    let first_target = partitions.first()?.0.target;
    if !matches!(first_target.arch, wz_target::Arch::AArch64 | wz_target::Arch::X86_64) {
        return None;
    }

    // Index every globally defined function and immutable `.rodata` data object by symbol name.
    let mut def_fn_by_name: FxHashMap<String, (usize, usize)> = FxHashMap::default();
    let mut def_fn_counts: FxHashMap<String, usize> = FxHashMap::default();
    let mut def_ro_by_name: FxHashMap<String, (usize, DataId)> = FxHashMap::default();
    for (pi, (ir, meta)) in partitions.iter().enumerate() {
        for (fi, f) in ir.functions.iter().enumerate() {
            if !f.blocks.is_empty() && !matches!(f.meta.linkage, Linkage::AvailableExternally | Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common) {
                def_fn_by_name
                    .entry(f.name.clone())
                    .and_modify(|loc| {
                        let prev_local = is_local_linkage(partitions[loc.0].0.functions[loc.1].meta.linkage);
                        if prev_local && !is_local_linkage(f.meta.linkage) {
                            *loc = (pi, fi);
                        }
                    })
                    .or_insert((pi, fi));
                *def_fn_counts.entry(f.name.clone()).or_insert(0) += 1;
            }
        }
        for (di, d) in ir.data_objects.iter().enumerate() {
            let did = DataId::from_usize(di);
            if !meta.extern_data.contains(&did)
                && !d.writable
                && d.section == DataSection::Rodata
                && !d.bytes.is_empty()
                && d.bytes.len() <= MAX_ORACLE_RODATA_BYTES
                && !matches!(d.linkage, Linkage::AvailableExternally | Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common)
            {
                def_ro_by_name.entry(d.name.clone()).or_insert((pi, did));
            }
        }
    }

    // 1. Collect seed callees invoked with >= 1 immutable `.rodata` pointer argument (plus
    //    1-2 hop callees of small wrapper functions that forward a `.rodata` pointer argument).
    let mut seeds: Vec<(usize, usize)> = Vec::new();
    let mut seed_seen: FxHashSet<(usize, usize)> = FxHashSet::default();
    let mut direct_seeds: FxHashSet<(usize, usize)> = FxHashSet::default();
    let mut wrapper_seeds: Vec<(usize, usize)> = Vec::new();

    for (pi, (ir, _)) in partitions.iter().enumerate() {
        for f in &ir.functions {
            if f.blocks.is_empty() || f.aux_calls.is_empty() || f.meta.cold {
                continue;
            }
            let classify = |r| seed_ptr(ir, &def_ro_by_name, f, ValueId::new(r));
            for bi in 0..f.blocks.len() {
                if f.blocks[bi].cold {
                    continue;
                }
                // Only writes preceding the call in this block can seed a by-value input.
                let mut ro_slots = FxHashSet::default();
                for iid in f.block_insts(wz_ir::BlockId::from_usize(bi)) {
                    let inst = f.insts[iid.index()];
                    if matches!(inst.op, Opcode::Memcpy | Opcode::Store) {
                        if let &[dst, src, ..] = f.inst_raw_operands(&inst)
                            && let Some(SeedPtr::Slot(slot)) = classify(dst)
                            && matches!(classify(src), Some(SeedPtr::Rodata))
                        {
                            ro_slots.insert(slot);
                        }
                        continue;
                    }
                    if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
                        && let Some(&slot) = f.inst_raw_operands(&inst).first()
                    {
                        ro_slots.remove(&SlotId::new(slot));
                    }
                    if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
                        continue;
                    }
                    let Some(cd) = f.aux_calls.get(inst.aux as usize) else {
                        continue;
                    };
                    let CallTarget::Direct(cid) = cd.target else {
                        continue;
                    };
                    let raw_ops = f.inst_raw_operands(&inst);
                    let args = if inst.op == Opcode::Invoke {
                        if raw_ops.len() < 2 { continue; }
                        &raw_ops[2..]
                    } else {
                        raw_ops
                    };
                    if args.is_empty() || args.len() > 6 {
                        continue;
                    }
                    if !args.iter().any(|&r| match classify(r) {
                        Some(SeedPtr::Rodata) => true,
                        Some(SeedPtr::Slot(slot)) => ro_slots.contains(&slot),
                        None => false,
                    }) {
                        continue;
                    }
                    let Some(cname) = ir.func_name(cid) else {
                        continue;
                    };
                    if is_skip_oracle_seed(cname) {
                        continue;
                    }
                    let target_loc = match ir.func_index.get(cid.index()).copied() {
                        Some(FuncEntry::Defined(fi)) => Some((pi, fi as usize)),
                        Some(FuncEntry::Extern(_)) => def_fn_by_name.get(cname).copied(),
                        None => None,
                    };
                    if let Some((tpi, tfi)) = target_loc {
                        let tf = &partitions[tpi].0.functions[tfi];
                        let p0_sret = tf.sig.sret_index() == Some(0);
                        if (p0_sret || tf.sig.returns.len() == 1)
                            && tf.sig.params.len() <= 6
                            && tf.insts.len() <= MAX_ORACLE_FUNC_INSTS
                            && seed_seen.insert((tpi, tfi))
                        {
                            direct_seeds.insert((tpi, tfi));
                            seeds.push((tpi, tfi));
                        }
                        if tf.insts.len() <= 1_400 {
                            wrapper_seeds.push((tpi, tfi));
                        }
                    }
                }
            }
        }
    }

    // Also include 1-3 hop callees of small wrapper functions (e.g. `Client::post` ->
    // `Client::request` -> `IntoUrlSealed::into_url`).
    let mut hop_seen: FxHashSet<(usize, usize)> = FxHashSet::default();
    let mut cur_wrappers = wrapper_seeds;
    for _ in 0..3 {
        let mut next_wrappers = Vec::new();
        for (wpi, wfi) in cur_wrappers {
            if !hop_seen.insert((wpi, wfi)) {
                continue;
            }
            let wf = &partitions[wpi].0.functions[wfi];
            for cd in &wf.aux_calls {
                let CallTarget::Direct(cid) = cd.target else { continue };
                let Some(cname) = partitions[wpi].0.func_name(cid) else { continue };
                if is_skip_oracle_seed(cname) { continue; }
                let loc = match partitions[wpi].0.func_index.get(cid.index()).copied() {
                    Some(FuncEntry::Defined(fi)) => Some((wpi, fi as usize)),
                    Some(FuncEntry::Extern(_)) => def_fn_by_name.get(cname).copied(),
                    None => None,
                };
                if let Some((tpi, tfi)) = loc {
                    let tf = &partitions[tpi].0.functions[tfi];
                    let p0_sret = tf.sig.sret_index() == Some(0);
                    if (p0_sret || tf.sig.returns.len() == 1)
                        && tf.sig.params.len() <= 6
                        && tf.insts.len() <= MAX_ORACLE_FUNC_INSTS
                        && seed_seen.insert((tpi, tfi))
                    {
                        seeds.push((tpi, tfi));
                    }
                    if tf.insts.len() <= 1_400 {
                        next_wrappers.push((tpi, tfi));
                    }
                }
            }
        }
        cur_wrappers = next_wrappers;
    }

    // Also seed compact defined `(sret: PTR, ptr: PTR, len: I64) -> ()` constructors
    // directly called anywhere in the program (e.g. `<&str as IntoUrlSealed>::into_url`,
    // `Url::parse`, `Uuid::parse_str`, `HeaderName::from_bytes`) even when called through
    // deeper multi-layer wrappers like `Client::post -> Client::request -> into_url`.
    let mut called_names: FxHashSet<&str> = FxHashSet::default();
    for (ir, _) in partitions.iter() {
        for f in &ir.functions {
            if f.blocks.is_empty() || f.meta.cold {
                continue;
            }
            for cd in &f.aux_calls {
                if let CallTarget::Direct(cid) = cd.target
                    && let Some(cn) = ir.func_name(cid)
                {
                    called_names.insert(cn);
                }
            }
        }
    }
    for (pi, (ir, _)) in partitions.iter().enumerate() {
        for (fi, f) in ir.functions.iter().enumerate() {
            if f.blocks.is_empty()
                || f.meta.cold
                || f.insts.len() > 600
                || !f.aux_asm.is_empty()
                || is_skip_oracle_seed(&f.name)
                || !called_names.contains(f.name.as_str())
            {
                continue;
            }
            let is_str_sret_ctor = f.sig.sret_index() == Some(0)
                && f.sig.returns.is_empty()
                && f.sig.params.as_slice() == [TypeId::PTR, TypeId::PTR, TypeId::I64];
            if is_str_sret_ctor && seed_seen.insert((pi, fi)) {
                seeds.push((pi, fi));
            }
        }
    }

    if seeds.is_empty() {
        return None;
    }

    // Prioritize direct `.rodata`-invoked compact `(sret, ...)` constructors (`<= 3` params,
    // e.g. `IntoUrlSealed::into_url`, `Url::parse`, `Regex::new`, `RegexSet::new`,
    // `FinderBuilder::build_forward_with_ranker`, `HeaderName`, `Uuid`) ahead of speculative seeds.
    seeds.sort_unstable_by_key(|&(pi, fi)| {
        let f = &partitions[pi].0.functions[fi];
        let is_direct = direct_seeds.contains(&(pi, fi));
        let is_sret = f.sig.sret_index() == Some(0);
        let is_compact_sret = is_sret && f.sig.returns.is_empty() && f.sig.params.len() <= 3;
        let direct_calls = f.aux_calls.len();
        (!is_direct, !is_compact_sret, !is_sret, direct_calls > 16, f.insts.len(), pi, fi)
    });

    // 2. Bounded per-seed BFS transitive cone expansion across all partitions.
    //    Each seed gets at most `MAX_FUNCS_PER_SEED` newly added callees so one giant builder
    //    never starves smaller constructors.
    let mut selected: Vec<(usize, usize)> = Vec::new();
    let mut selected_set: FxHashSet<(usize, usize)> = FxHashSet::default();
    for seed in seeds {
        if selected.len() >= MAX_ORACLE_FUNCS
            || (!direct_seeds.contains(&seed) && selected.len() >= 4_500)
        {
            break;
        }
        if selected_set.contains(&seed) {
            continue;
        }
        let mut local_q: VecDeque<(usize, usize)> = VecDeque::new();
        let mut local_seen: FxHashSet<(usize, usize)> = FxHashSet::default();
        local_q.push_back(seed);
        local_seen.insert(seed);
        let mut added_for_seed = 0usize;
        while let Some((pi, fi)) = local_q.pop_front() {
            if selected.len() >= MAX_ORACLE_FUNCS || added_for_seed >= MAX_FUNCS_PER_SEED {
                break;
            }
            let sf = &partitions[pi].0.functions[fi];
            if sf.blocks.is_empty() || sf.insts.len() > MAX_ORACLE_FUNC_INSTS || !sf.aux_asm.is_empty() {
                continue;
            }
            if selected_set.insert((pi, fi)) {
                selected.push((pi, fi));
                added_for_seed += 1;
            }
            let (direct_fids, addr_fids, ref_dids) = collect_function_global_refs(sf);
            let mut extra_vtable_fids: Vec<(usize, FuncId)> = Vec::new();
            let mut data_q: Vec<(usize, DataId)> = ref_dids.into_iter().map(|d| (pi, d)).collect();
            let mut data_seen: FxHashSet<(usize, DataId)> = FxHashSet::default();
            while let Some((dpi, sdid)) = data_q.pop() {
                if data_seen.len() >= 64 {
                    break;
                }
                let (opi, odid) = {
                    let (ir, meta) = &partitions[dpi];
                    let Some(sd) = ir.data_object(sdid) else { continue };
                    if !meta.extern_data.contains(&sdid) && !sd.bytes.is_empty() {
                        (dpi, sdid)
                    } else if let Some(&loc) = def_ro_by_name.get(&sd.name) {
                        loc
                    } else {
                        continue;
                    }
                };
                if !data_seen.insert((opi, odid)) {
                    continue;
                }
                let Some(sd) = partitions[opi].0.data_object(odid) else { continue };
                if !sd.writable && sd.section == DataSection::Rodata && sd.bytes.len() <= 2_048 && !sd.relocs.is_empty() {
                    for r in &sd.relocs {
                        match r.target {
                            GlobalRef::Func(tf) => extra_vtable_fids.push((opi, tf)),
                            GlobalRef::Data(td) => data_q.push((opi, td)),
                        }
                    }
                }
            }
            for (src_pi, cfid) in direct_fids
                .into_iter()
                .chain(addr_fids)
                .map(|id| (pi, id))
                .chain(extra_vtable_fids)
            {
                let Some(cname) = partitions[src_pi].0.func_name(cfid) else { continue };
                if is_skip_oracle_callee(cname) { continue; }
                let loc = match partitions[src_pi].0.func_index.get(cfid.index()).copied() {
                    Some(FuncEntry::Defined(cfi)) => Some((src_pi, cfi as usize)),
                    Some(FuncEntry::Extern(_)) => def_fn_by_name.get(cname).copied(),
                    None => None,
                };
                let is_drop = cname.contains("drop_glue") || cname.contains("drop_in_place");
                if let Some((npi, nfi)) = loc
                    && (!partitions[npi].0.functions[nfi].meta.cold
                        || is_drop
                        || is_raw_vec_alloc_helper(cname)
                        || partitions[npi].0.functions[nfi].insts.len() <= 200)
                    && local_seen.insert((npi, nfi))
                {
                    local_q.push_back((npi, nfi));
                }
            }
        }
    }

    if selected.is_empty() {
        return None;
    }

    // 3. Assemble compact self-contained oracle `Module` with `__wz_ctor_ptr_to_u64`.
    let mut mb = ModuleBuilder::new(first_target);
    let probe = mb.declare_function(
        wz_opt::PTR_TO_U64_HELPER_NAME,
        vec![TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(probe);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let p = b.param(0);
        let iv = b.cast(Opcode::PtrToInt, p, TypeId::I64);
        b.ret(&[iv]);
        b.finish();
    }
    let mut oracle = mb.finish();

    let mut loc_to_fid: FxHashMap<(usize, usize), FuncId> = FxHashMap::default();
    let mut name_to_fid: FxHashMap<String, FuncId> = FxHashMap::default();
    let mut data_to_did: FxHashMap<(usize, DataId), DataId> = FxHashMap::default();
    let mut pending_data: VecDeque<(usize, DataId)> = VecDeque::new();

    for &(pi, fi) in &selected {
        let sf = &partitions[pi].0.functions[fi];
        let nfid = oracle.define_function(sf.name.clone(), sf.sig.clone(), Some(sf.meta.clone()));
        loc_to_fid.insert((pi, fi), nfid);
        name_to_fid.entry(sf.name.clone()).or_insert(nfid);
    }

    let resolve_fn = |oracle: &mut Module, name_to_fid: &mut FxHashMap<String, FuncId>, loc_to_fid: &FxHashMap<(usize, usize), FuncId>, pi: usize, sfid: FuncId| -> Option<FuncId> {
        match partitions[pi].0.func_index.get(sfid.index()).copied()? {
            FuncEntry::Defined(fi) => {
                if let Some(&id) = loc_to_fid.get(&(pi, fi as usize)) {
                    return Some(id);
                }
                let df = &partitions[pi].0.functions[fi as usize];
                if let Some(&id) = name_to_fid.get(&df.name) {
                    return Some(id);
                }
                let id = oracle.declare_extern_func(df.name.clone(), df.sig.clone());
                name_to_fid.insert(df.name.clone(), id);
                Some(id)
            }
            FuncEntry::Extern(ei) => {
                let ef = &partitions[pi].0.extern_funcs[ei as usize];
                if let Some(&id) = name_to_fid.get(&ef.name) {
                    return Some(id);
                }
                let id = oracle.declare_extern_func(ef.name.clone(), ef.sig.clone());
                name_to_fid.insert(ef.name.clone(), id);
                Some(id)
            }
        }
    };

    let mut data_names = FxHashSet::default();
    let mut resolve_data = |oracle: &mut Module,
                            data_to_did: &mut FxHashMap<(usize, DataId), DataId>,
                            pending_data: &mut VecDeque<(usize, DataId)>,
                            pi: usize,
                            sdid: DataId| -> Option<DataId> {
        let (owner_pi, owner_did) = {
            let (ir, meta) = &partitions[pi];
            let sd = ir.data_object(sdid)?;
            if !meta.extern_data.contains(&sdid) && !sd.bytes.is_empty() {
                (pi, sdid)
            } else if let Some(&loc) = def_ro_by_name.get(&sd.name) {
                loc
            } else {
                // External or writable data: declare empty placeholder; interpreter catches read/write cleanly.
                (pi, sdid)
            }
        };
        if let Some(&id) = data_to_did.get(&(owner_pi, owner_did)) {
            return Some(id);
        }
        let sd = partitions[owner_pi].0.data_object(owner_did)?;
        let is_rand_keys = sd.section == DataSection::Tls && sd.name.contains("11RandomState3new4KEYS");
        let (bytes, sec, writable) = if !sd.writable && sd.section == DataSection::Rodata && sd.bytes.len() <= MAX_ORACLE_RODATA_BYTES {
            (sd.bytes.clone(), DataSection::Rodata, false)
        } else if is_rand_keys {
            (vec![0u8; 24], DataSection::Tls, true)
        } else {
            (vec![0u8; 8], DataSection::Data, true)
        };
        let (name, linkage) = if (is_rand_keys || (!writable && !is_local_linkage(sd.linkage)))
            && !sd.name.is_empty()
            && data_names.insert(sd.name.clone())
        {
            (sd.name.clone(), sd.linkage)
        } else {
            let mut name = format!("__wz_co_{owner_pi}_{}", owner_did.raw());
            while !data_names.insert(name.clone()) {
                name.push('_');
            }
            (name, Linkage::Private)
        };
        let ndid = oracle.add_data_object(name, sd.align.max(1), sec, bytes);
        oracle.data_objects[ndid.index()].linkage = linkage;
        oracle.data_objects[ndid.index()].writable = writable;
        data_to_did.insert((owner_pi, owner_did), ndid);
        if !writable && !sd.relocs.is_empty() {
            pending_data.push_back((owner_pi, owner_did));
        }
        Some(ndid)
    };

    for &(pi, fi) in &selected {
        let sf = &partitions[pi].0.functions[fi];
        let nfid = loc_to_fid[&(pi, fi)];
        let (direct_fids, addr_fids, ref_dids) = collect_function_global_refs(sf);
        let mut f_remap: HashMap<FuncId, FuncId> = HashMap::new();
        let mut d_remap: HashMap<DataId, DataId> = HashMap::new();
        f_remap.insert(sf.id, nfid);
        for cfid in direct_fids.into_iter().chain(addr_fids) {
            if let Some(tid) = resolve_fn(&mut oracle, &mut name_to_fid, &loc_to_fid, pi, cfid) {
                f_remap.insert(cfid, tid);
            }
        }
        for sdid in ref_dids {
            if let Some(tdid) = resolve_data(&mut oracle, &mut data_to_did, &mut pending_data, pi, sdid) {
                d_remap.insert(sdid, tdid);
            }
        }
        let mut cloned = sf.clone();
        cloned.id = nfid;
        if is_local_linkage(sf.meta.linkage) {
            cloned.meta.linkage = Linkage::Internal;
        }
        remap_function_globals_sparse(&mut cloned, &f_remap, &d_remap);
        // Strip lifetime markers on already-optimized oracle functions so stale `LifetimeEnd`
        // markers (from earlier SROA/inlining/coloring) cannot trigger spurious interpreter UAF.
        let mut lt_insts = Vec::new();
        for bi in 0..cloned.blocks.len() {
            for iid in cloned.block_insts(wz_ir::BlockId::from_usize(bi)) {
                if matches!(cloned.insts[iid.index()].op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                    lt_insts.push(iid);
                }
            }
        }
        for iid in lt_insts {
            cloned.unlink_inst(iid);
        }
        if let FuncEntry::Defined(dfi) = oracle.func_index[nfid.index()] {
            oracle.functions[dfi as usize] = cloned;
        }
    }

    // Remap transitive `.rodata` relocations.
    while let Some((opi, odid)) = pending_data.pop_front() {
        let ndid = data_to_did[&(opi, odid)];
        let src_relocs = partitions[opi].0.data_objects[odid.index()].relocs.clone();
        let mut out_relocs = Vec::with_capacity(src_relocs.len());
        for r in src_relocs {
            let target = match r.target {
                GlobalRef::Func(tf) => {
                    let Some(nf) = resolve_fn(&mut oracle, &mut name_to_fid, &loc_to_fid, opi, tf) else { continue };
                    GlobalRef::Func(nf)
                }
                GlobalRef::Data(td) => {
                    let Some(nd) = resolve_data(&mut oracle, &mut data_to_did, &mut pending_data, opi, td) else { continue };
                    GlobalRef::Data(nd)
                }
            };
            out_relocs.push(DataReloc { offset: r.offset, target, addend: r.addend, kind: r.kind });
        }
        oracle.data_objects[ndid.index()].relocs = out_relocs;
    }

    // Promote uniquely-named local address-taken / vtable methods referenced anywhere in the
    // assembled oracle (including transitive `.rodata` relocations of any size) to External
    // linkage, and pin ALL non-local oracle function targets in `promoted_syms` so B1/B1.5
    // internalization, GC, and local dedup keep them external until B1/B2 folding finishes.
    let mut oracle_addr_fids: FxHashSet<FuncId> = FxHashSet::default();
    for f in &oracle.functions {
        let (_, addr_fids, _) = collect_function_global_refs(f);
        oracle_addr_fids.extend(addr_fids);
    }
    for d in &oracle.data_objects {
        for r in &d.relocs {
            if let GlobalRef::Func(fid) = r.target {
                oracle_addr_fids.insert(fid);
            }
        }
    }
    let mut promoted_syms: std::collections::HashSet<String> = std::collections::HashSet::new();
    for fid in oracle_addr_fids {
        let Some(name) = oracle.func_name(fid).map(str::to_owned) else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        if let Some(&(pi, fi)) = def_fn_by_name.get(&name) {
            let f = &mut partitions[pi].0.functions[fi];
            if is_local_linkage(f.meta.linkage) {
                if def_fn_counts.get(&name).copied() == Some(1) {
                    f.meta.linkage = Linkage::External;
                    if let Some(FuncEntry::Defined(dfi)) = oracle.func_index.get(fid.index()).copied() {
                        oracle.functions[dfi as usize].meta.linkage = Linkage::External;
                    }
                    promoted_syms.insert(name);
                }
            } else {
                promoted_syms.insert(name);
            }
        } else {
            promoted_syms.insert(name);
        }
    }

    // Devirtualize plain `"{}"` `core::fmt::write` calls (and 3-arg `write_fmt` wrappers)
    // inside the oracle (e.g. `url::Parser::parse_host_and_port`) so the interpreter calls
    // `<Host as Display>::fmt` directly instead of stalling on extern `core::fmt::write`.
    let _ = wz_opt::devirt_plain_fmt_write_in_module(&mut oracle);

    if verify_module(&oracle).is_err() {
        return None;
    }
    Some((Arc::new(oracle), promoted_syms))
}
