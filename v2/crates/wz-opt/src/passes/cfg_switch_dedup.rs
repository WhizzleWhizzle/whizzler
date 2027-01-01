//! Identical switch-arm block deduplication for `CfgSimplifyPass`.
//!
//! Rust `enum` `drop_glue` functions (e.g. `hyper::proto::h1::encode::BufKind`,
//! `serde_json::Value`, `http::HeaderName`) emit separate identical basic blocks for
//! every variant sharing the same payload layout/destructor. Merging structurally
//! identical switch arms collapses duplicated calls/blocks, shrinks code size, and
//! brings enum `drop_glue` below inlining limits.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallData, ConstData, Function, InstFlags, InstId, Opcode, RegionId, TypeId, ValueId,
};

use super::{LazyValUses, block_has_eh_pad};
use crate::analysis::CfgInfo;
use crate::passes::util::{for_each_inst_value_use, keep_shared_facts, remove_phi_incoming};

const MAX_ARM_INSTS: usize = 48;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CanonOp {
    Local(usize),
    Ext(u32),
    ConstInt(TypeId, u128),
    ConstFloat(TypeId, u128),
    ConstZero(TypeId),
    ConstUndef(TypeId),
    ConstPoison(TypeId),
    Raw(u32),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CanonAux {
    Raw(u16),
    Call(CallData),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CanonInst {
    op: Opcode,
    flags: InstFlags,
    res_ty: Option<TypeId>,
    aux: CanonAux,
    ops: Vec<CanonOp>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CanonTerm {
    Jump {
        target: BlockId,
        join_phis: Vec<CanonOp>,
    },
    Return(Vec<CanonOp>),
    TailCall {
        flags: InstFlags,
        call: CallData,
        ops: Vec<CanonOp>,
    },
    Trap(u16, InstFlags),
    Unreachable,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ArmKey {
    region: RegionId,
    cold: bool,
    insts: Vec<CanonInst>,
    term: CanonTerm,
}

fn canonicalize_val(
    func: &Function,
    v: ValueId,
    local_idx: &FxHashMap<ValueId, usize>,
) -> CanonOp {
    if let Some(&idx) = local_idx.get(&v) {
        return CanonOp::Local(idx);
    }
    if let Some(meta) = func.value_meta(v)
        && !meta.flags.contains(wz_ir::ValueFlags::IS_PARAM)
        && let Some(def) = func.insts.get(meta.def as usize)
    {
        match def.op {
            Opcode::ConstInt => {
                if let Some(&ConstData::Int(bits)) = func.aux_consts.get(def.ops_start as usize) {
                    return CanonOp::ConstInt(meta.ty, bits);
                }
            }
            Opcode::ConstFloat => {
                if let Some(&ConstData::Float(bits)) = func.aux_consts.get(def.ops_start as usize) {
                    return CanonOp::ConstFloat(meta.ty, bits);
                }
            }
            Opcode::ConstZero => return CanonOp::ConstZero(meta.ty),
            Opcode::ConstUndef => return CanonOp::ConstUndef(meta.ty),
            Opcode::ConstPoison => return CanonOp::ConstPoison(meta.ty),
            _ => {}
        }
    }
    CanonOp::Ext(v.raw())
}

fn is_inline_const_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
    )
}

fn build_arm_key(
    func: &Function,
    cfg: &CfgInfo,
    val_uses: &super::ValUses,
    sw_bb: BlockId,
    bb: BlockId,
) -> Option<ArmKey> {
    if bb == sw_bb || block_has_eh_pad(func, bb) {
        return None;
    }
    let preds = cfg.preds(bb);
    if preds.is_empty() || preds.iter().any(|&p| p != sw_bb) {
        return None;
    }
    let last = func.blocks[bb.index()].last_inst;
    if !last.is_valid() {
        return None;
    }
    let term_inst = func.insts[last.index()];
    let join_bb = match term_inst.op {
        Opcode::Jump => {
            let ops = func.inst_raw_operands(&term_inst);
            if ops.is_empty() {
                return None;
            }
            Some(BlockId::new(ops[0]))
        }
        Opcode::Return | Opcode::TailCall | Opcode::Trap | Opcode::Unreachable => None,
        _ => return None,
    };

    let mut local_idx: FxHashMap<ValueId, usize> = FxHashMap::default();
    let mut insts_key: Vec<CanonInst> = Vec::new();
    let mut count = 0usize;

    for iid in func.block_insts(bb) {
        count += 1;
        if count > MAX_ARM_INSTS {
            return None;
        }
        if iid == last {
            break;
        }
        let inst = func.insts[iid.index()];
        if matches!(
            inst.op,
            Opcode::Phi
                | Opcode::InlineAsm
                | Opcode::InlineAsmBr
                | Opcode::Invoke
                | Opcode::ConstVec
                | Opcode::VaStart
        ) {
            return None;
        }

        // Values defined inside `bb` may only be used inside `bb` or as incoming values from
        // `bb` on a `Phi` at `join_bb`.
        if inst.result.is_valid() {
            let uses = val_uses
                .get(inst.result.index())
                .map_or(&[][..], Vec::as_slice);
            for &(ubb, uiid) in uses {
                if ubb == bb {
                    continue;
                }
                if Some(ubb) == join_bb && func.insts[uiid.index()].op == Opcode::Phi {
                    continue;
                }
                return None;
            }
        }

        // Pure scalar constants are canonicalized inline by value at each use site so arm
        // comparison is insensitive to local constant placement order.
        if is_inline_const_op(inst.op) {
            continue;
        }

        let ops = func.inst_raw_operands(&inst);
        let mut canon_ops = Vec::with_capacity(ops.len());
        let aux = match inst.op {
            Opcode::Call | Opcode::IndirectCall => {
                let cd = func.aux_calls.get(inst.aux as usize)?.clone();
                if cd.funclet.is_some() {
                    return None;
                }
                for &raw in ops {
                    canon_ops.push(canonicalize_val(func, ValueId::new(raw), &local_idx));
                }
                CanonAux::Call(cd)
            }
            Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd => {
                for &raw in ops {
                    canon_ops.push(CanonOp::Raw(raw));
                }
                CanonAux::Raw(inst.aux)
            }
            Opcode::Load => {
                if ops.is_empty() {
                    return None;
                }
                canon_ops.push(canonicalize_val(func, ValueId::new(ops[0]), &local_idx));
                for &raw in &ops[1..] {
                    canon_ops.push(CanonOp::Raw(raw));
                }
                CanonAux::Raw(inst.aux)
            }
            Opcode::Store => {
                if ops.len() < 2 {
                    return None;
                }
                canon_ops.push(canonicalize_val(func, ValueId::new(ops[0]), &local_idx));
                canon_ops.push(canonicalize_val(func, ValueId::new(ops[1]), &local_idx));
                for &raw in &ops[2..] {
                    canon_ops.push(CanonOp::Raw(raw));
                }
                CanonAux::Raw(inst.aux)
            }
            Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::VecMaskedLoad
            | Opcode::VecMaskedStore => {
                if ops.len() < 3 {
                    return None;
                }
                for &raw in &ops[..3] {
                    canon_ops.push(canonicalize_val(func, ValueId::new(raw), &local_idx));
                }
                for &raw in &ops[3..] {
                    canon_ops.push(CanonOp::Raw(raw));
                }
                CanonAux::Raw(inst.aux)
            }
            _ => {
                // Reject any op carrying non-value raw operands not listed above.
                let mut value_cnt = 0usize;
                for_each_inst_value_use(func, &inst, |_| value_cnt += 1);
                if value_cnt != ops.len() {
                    return None;
                }
                for &raw in ops {
                    canon_ops.push(canonicalize_val(func, ValueId::new(raw), &local_idx));
                }
                CanonAux::Raw(inst.aux)
            }
        };

        let res_ty = if inst.result.is_valid() {
            let idx = insts_key.len();
            local_idx.insert(inst.result, idx);
            func.value_type(inst.result)
        } else {
            None
        };
        insts_key.push(CanonInst {
            op: inst.op,
            flags: inst.flags,
            res_ty,
            aux,
            ops: canon_ops,
        });
    }

    let term = match term_inst.op {
        Opcode::Jump => {
            let target = join_bb?;
            let mut join_phis = Vec::new();
            for piid in func.block_insts(target) {
                let pinst = func.insts[piid.index()];
                if pinst.op != Opcode::Phi {
                    break;
                }
                let incoming = func
                    .phi_incomings(&pinst)
                    .into_iter()
                    .find(|&(pred, _)| pred == bb)
                    .map(|(_, v)| v)?;
                join_phis.push(canonicalize_val(func, incoming, &local_idx));
            }
            CanonTerm::Jump { target, join_phis }
        }
        Opcode::Return => {
            let ops = func
                .inst_raw_operands(&term_inst)
                .iter()
                .map(|&r| canonicalize_val(func, ValueId::new(r), &local_idx))
                .collect();
            CanonTerm::Return(ops)
        }
        Opcode::TailCall => {
            let cd = func.aux_calls.get(term_inst.aux as usize)?.clone();
            if cd.funclet.is_some() {
                return None;
            }
            let ops = func
                .inst_raw_operands(&term_inst)
                .iter()
                .map(|&r| canonicalize_val(func, ValueId::new(r), &local_idx))
                .collect();
            CanonTerm::TailCall {
                flags: term_inst.flags,
                call: cd,
                ops,
            }
        }
        Opcode::Trap => CanonTerm::Trap(term_inst.aux, term_inst.flags),
        Opcode::Unreachable => CanonTerm::Unreachable,
        _ => return None,
    };

    Some(ArmKey {
        region: func.blocks[bb.index()].region,
        cold: func.blocks[bb.index()].cold,
        insts: insts_key,
        term,
    })
}

/// Deduplicates structurally identical target blocks of `Switch` terminators.
pub(super) fn dedup_identical_switch_arms(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_val_uses: &mut LazyValUses,
) -> bool {
    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    #[allow(clippy::type_complexity)]
    let mut edits: Vec<(BlockId, InstId, FxHashMap<BlockId, BlockId>, Vec<(BlockId, BlockId)>)> =
        Vec::new();

    for bi in 0..func.blocks.len() {
        let sw_bb = BlockId::from_usize(bi);
        if !cfg.is_reachable(sw_bb) {
            continue;
        }
        let term_id = func.blocks[bi].last_inst;
        if !term_id.is_valid() {
            continue;
        }
        let term = func.insts[term_id.index()];
        if term.op != Opcode::Switch {
            continue;
        }
        let ops = func.inst_raw_operands(&term);
        if ops.len() < 2 {
            continue;
        }
        let default_bb = BlockId::new(ops[1]);
        let Some(sw) = func.aux_switches.get(term.aux as usize) else {
            continue;
        };
        let mut distinct: Vec<BlockId> = Vec::with_capacity(sw.cases.len() + 1);
        let mut seen: FxHashSet<BlockId> = FxHashSet::default();
        for &(_, tgt) in &sw.cases {
            if seen.insert(tgt) {
                distinct.push(tgt);
            }
        }
        if seen.insert(default_bb) {
            distinct.push(default_bb);
        }
        if distinct.len() < 2 {
            continue;
        }

        let val_uses = shared_val_uses.get_or_build(func);
        let mut key_to_canon: FxHashMap<ArmKey, BlockId> = FxHashMap::default();
        let mut remap: FxHashMap<BlockId, BlockId> = FxHashMap::default();
        let mut phi_removes: Vec<(BlockId, BlockId)> = Vec::new();

        for bb in distinct {
            let Some(key) = build_arm_key(func, cfg, val_uses, sw_bb, bb) else {
                continue;
            };
            let join_opt = match key.term {
                CanonTerm::Jump { target, .. } => Some(target),
                _ => None,
            };
            if let Some(&canon) = key_to_canon.get(&key) {
                remap.insert(bb, canon);
                if let Some(join_bb) = join_opt {
                    phi_removes.push((join_bb, bb));
                }
            } else {
                key_to_canon.insert(key, bb);
            }
        }

        if !remap.is_empty() {
            edits.push((sw_bb, term_id, remap, phi_removes));
        }
    }

    if edits.is_empty() {
        return false;
    }

    for (_sw_bb, term_id, remap, phi_removes) in edits {
        for (&dup, &canon) in &remap {
            let [kept, merged] = [canon, dup].map(|bb| {
                let insts = func.block_insts(bb);
                insts.filter(|iid| !is_inline_const_op(func.insts[iid.index()].op)).collect::<Vec<_>>()
            });
            keep_shared_facts(func, &kept, &merged);
        }
        let term = func.insts[term_id.index()];
        let def_idx = term.ops_start as usize + 1;
        let def_bb = BlockId::new(func.operand_pool[def_idx]);
        if let Some(&canon) = remap.get(&def_bb) {
            func.operand_pool[def_idx] = canon.raw();
        }
        if let Some(sw) = func.aux_switches.get_mut(term.aux as usize) {
            for (_, tgt) in &mut sw.cases {
                if let Some(&canon) = remap.get(tgt) {
                    *tgt = canon;
                }
            }
        }
        for (join_bb, dup_bb) in phi_removes {
            remove_phi_incoming(func, join_bb, dup_bb);
        }
    }
    true
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ParamOp {
    Local(usize),
    Slot(u16),
    Raw(u32),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ParamInst {
    op: Opcode,
    flags: InstFlags,
    res_ty: Option<TypeId>,
    aux: CanonAux,
    ops: Vec<ParamOp>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ParamTerm {
    Jump { target: BlockId, join_phis: Vec<CanonOp> },
    Return(Vec<CanonOp>),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ParamArmKey {
    region: RegionId,
    cold: bool,
    insts: Vec<ParamInst>,
    term: ParamTerm,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArmSupply {
    Ext(ValueId),
    LocalConst { val: ValueId, iid: InstId, ty: TypeId, bits: Option<u128> },
}

fn arm_supply_eq(func: &Function, a: ArmSupply, b: ArmSupply) -> bool {
    match (a, b) {
        (ArmSupply::Ext(va), ArmSupply::Ext(vb)) => va == vb,
        (ArmSupply::LocalConst { ty: ta, bits: ba, .. }, ArmSupply::LocalConst { ty: tb, bits: bb, .. }) => {
            ta == tb && ba == bb
        }
        (ArmSupply::Ext(v), ArmSupply::LocalConst { ty, bits, .. })
        | (ArmSupply::LocalConst { ty, bits, .. }, ArmSupply::Ext(v)) => {
            func.value_type(v) == Some(ty)
                && crate::passes::util::const_int_of(func, v).map(|(c, _)| c) == bits
        }
    }
}

fn arm_supply_ty(func: &Function, s: ArmSupply) -> Option<TypeId> {
    match s {
        ArmSupply::Ext(v) => func.value_type(v),
        ArmSupply::LocalConst { ty, .. } => Some(ty),
    }
}

fn arm_supply_val(s: ArmSupply) -> ValueId {
    match s {
        ArmSupply::Ext(v) => v,
        ArmSupply::LocalConst { val, .. } => val,
    }
}

struct ParamArm {
    bb: BlockId,
    key: ParamArmKey,
    slots: Vec<ArmSupply>,
    template_iids: Vec<InstId>,
    local_consts: Vec<InstId>,
    join_phi_vals: Vec<ValueId>,
}

fn build_param_arm(
    func: &Function,
    cfg: &CfgInfo,
    val_uses: &super::ValUses,
    sw_bb: BlockId,
    bb: BlockId,
) -> Option<ParamArm> {
    if bb == sw_bb || block_has_eh_pad(func, bb) {
        return None;
    }
    if cfg.preds(bb) != [sw_bb] {
        return None;
    }
    let last = func.blocks[bb.index()].last_inst;
    if !last.is_valid() {
        return None;
    }
    let term_inst = func.insts[last.index()];
    let join_bb = match term_inst.op {
        Opcode::Jump => Some(BlockId::new(*func.inst_raw_operands(&term_inst).first()?)),
        Opcode::Return => None,
        _ => return None,
    };
    let mut local_idx: FxHashMap<ValueId, usize> = FxHashMap::default();
    let mut local_const_map: FxHashMap<ValueId, (InstId, TypeId, Option<u128>)> = FxHashMap::default();
    let mut local_consts: Vec<InstId> = Vec::new();
    let mut template_iids: Vec<InstId> = Vec::new();
    let mut slots: Vec<ArmSupply> = Vec::new();
    let mut insts_key: Vec<ParamInst> = Vec::new();
    let mut has_call = false;
    let mut count = 0usize;

    for iid in func.block_insts(bb) {
        count += 1;
        if count > 16 {
            return None;
        }
        if iid == last {
            break;
        }
        let inst = func.insts[iid.index()];
        if matches!(
            inst.op,
            Opcode::Phi | Opcode::InlineAsm | Opcode::InlineAsmBr | Opcode::Invoke | Opcode::ConstVec | Opcode::VaStart
        ) {
            return None;
        }
        if inst.result.is_valid() {
            let uses = val_uses.get(inst.result.index()).map_or(&[][..], Vec::as_slice);
            for &(ubb, uiid) in uses {
                if ubb == bb {
                    continue;
                }
                if Some(ubb) == join_bb && func.insts[uiid.index()].op == Opcode::Phi {
                    continue;
                }
                return None;
            }
        }
        if matches!(inst.op, Opcode::ConstInt | Opcode::ConstZero) {
            let ty = func.value_type(inst.result)?;
            let bits = match inst.op {
                Opcode::ConstInt => match func.aux_consts.get(inst.ops_start as usize)? {
                    ConstData::Int(c) => Some(*c),
                    _ => return None,
                },
                Opcode::ConstZero => Some(0),
                _ => None,
            };
            local_const_map.insert(inst.result, (iid, ty, bits));
            local_consts.push(iid);
            continue;
        }
        if is_inline_const_op(inst.op) {
            return None;
        }
        let ops = func.inst_raw_operands(&inst);
        let mut p_ops = Vec::with_capacity(ops.len());
        let push_val = |raw: u32,
                        local_idx: &FxHashMap<ValueId, usize>,
                        local_const_map: &FxHashMap<ValueId, (InstId, TypeId, Option<u128>)>,
                        slots: &mut Vec<ArmSupply>,
                        p_ops: &mut Vec<ParamOp>| {
            let v = ValueId::new(raw);
            if let Some(&idx) = local_idx.get(&v) {
                p_ops.push(ParamOp::Local(idx));
            } else if let Some(&(ciid, ty, bits)) = local_const_map.get(&v) {
                let si = slots.len() as u16;
                slots.push(ArmSupply::LocalConst { val: v, iid: ciid, ty, bits });
                p_ops.push(ParamOp::Slot(si));
            } else {
                let si = slots.len() as u16;
                slots.push(ArmSupply::Ext(v));
                p_ops.push(ParamOp::Slot(si));
            }
        };
        let aux = match inst.op {
            Opcode::Call | Opcode::IndirectCall => {
                let cd = func.aux_calls.get(inst.aux as usize)?.clone();
                if cd.funclet.is_some() {
                    return None;
                }
                has_call = true;
                for &raw in ops {
                    push_val(raw, &local_idx, &local_const_map, &mut slots, &mut p_ops);
                }
                CanonAux::Call(cd)
            }
            Opcode::AddrOfSlot | Opcode::AddrOfGlobal | Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                for &raw in ops { p_ops.push(ParamOp::Raw(raw)); }
                CanonAux::Raw(inst.aux)
            }
            Opcode::Load if !ops.is_empty() => {
                push_val(ops[0], &local_idx, &local_const_map, &mut slots, &mut p_ops);
                for &raw in &ops[1..] { p_ops.push(ParamOp::Raw(raw)); }
                CanonAux::Raw(inst.aux)
            }
            Opcode::Store if ops.len() >= 2 => {
                push_val(ops[0], &local_idx, &local_const_map, &mut slots, &mut p_ops);
                push_val(ops[1], &local_idx, &local_const_map, &mut slots, &mut p_ops);
                for &raw in &ops[2..] { p_ops.push(ParamOp::Raw(raw)); }
                CanonAux::Raw(inst.aux)
            }
            _ => {
                let mut value_cnt = 0usize;
                for_each_inst_value_use(func, &inst, |_| value_cnt += 1);
                if value_cnt != ops.len() {
                    return None;
                }
                for &raw in ops {
                    push_val(raw, &local_idx, &local_const_map, &mut slots, &mut p_ops);
                }
                CanonAux::Raw(inst.aux)
            }
        };
        let res_ty = if inst.result.is_valid() {
            local_idx.insert(inst.result, insts_key.len());
            func.value_type(inst.result)
        } else {
            None
        };
        template_iids.push(iid);
        insts_key.push(ParamInst { op: inst.op, flags: inst.flags, res_ty, aux, ops: p_ops });
    }
    if !has_call || template_iids.is_empty() {
        return None;
    }
    let mut join_phi_vals = Vec::new();
    let term = match term_inst.op {
        Opcode::Jump => {
            let target = join_bb?;
            let mut join_phis = Vec::new();
            for piid in func.block_insts(target) {
                let pinst = func.insts[piid.index()];
                if pinst.op != Opcode::Phi { break; }
                let incoming = func.phi_incomings(&pinst).into_iter().find(|&(p, _)| p == bb).map(|(_, v)| v)?;
                if local_const_map.contains_key(&incoming) { return None; }
                join_phi_vals.push(incoming);
                join_phis.push(canonicalize_val(func, incoming, &local_idx));
            }
            ParamTerm::Jump { target, join_phis }
        }
        Opcode::Return => {
            let ops = func.inst_raw_operands(&term_inst);
            let mut r = Vec::with_capacity(ops.len());
            for &raw in ops {
                let v = ValueId::new(raw);
                if local_const_map.contains_key(&v) { return None; }
                r.push(canonicalize_val(func, v, &local_idx));
            }
            ParamTerm::Return(r)
        }
        _ => return None,
    };
    Some(ParamArm {
        bb,
        key: ParamArmKey { region: func.blocks[bb.index()].region, cold: func.blocks[bb.index()].cold, insts: insts_key, term },
        slots,
        template_iids,
        local_consts,
        join_phi_vals,
    })
}

fn append_existing_inst(func: &mut Function, bb: BlockId, iid: InstId) {
    let tail = func.blocks[bb.index()].last_inst;
    func.inst_links[iid.index()].block = bb;
    func.inst_links[iid.index()].prev = tail;
    func.inst_links[iid.index()].next = InstId::INVALID;
    if tail.is_valid() {
        func.inst_links[tail.index()].next = iid;
    } else {
        func.blocks[bb.index()].first_inst = iid;
    }
    func.blocks[bb.index()].last_inst = iid;
}

pub(crate) fn dedup_one_param_switch_arms_standalone(func: &mut Function) -> bool {
    let mut shared_cfg: Option<CfgInfo> = None;
    let mut shared_val_uses = LazyValUses::default();
    dedup_one_param_switch_arms(func, &mut shared_cfg, &mut shared_val_uses)
}

fn dedup_one_param_switch_arms(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_val_uses: &mut LazyValUses,
) -> bool {
    let mut changed = false;
    let num_blocks = func.blocks.len();
    for bi in 0..num_blocks {
        let sw_bb = BlockId::from_usize(bi);
        let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
        if !cfg.is_reachable(sw_bb) { continue; }
        let term_id = func.blocks[bi].last_inst;
        if !term_id.is_valid() || func.insts[term_id.index()].op != Opcode::Switch { continue; }
        let term = func.insts[term_id.index()];
        let ops = func.inst_raw_operands(&term);
        if ops.len() < 2 { continue; }
        let default_bb = BlockId::new(ops[1]);
        let Some(sw) = func.aux_switches.get(term.aux as usize) else { continue };
        let mut distinct: Vec<BlockId> = Vec::with_capacity(sw.cases.len() + 1);
        let mut seen: FxHashSet<BlockId> = FxHashSet::default();
        for &(_, tgt) in &sw.cases {
            if seen.insert(tgt) { distinct.push(tgt); }
        }
        if seen.insert(default_bb) { distinct.push(default_bb); }
        if distinct.len() < 3 { continue; }

        let val_uses = shared_val_uses.get_or_build(func);
        let mut groups: FxHashMap<ParamArmKey, Vec<ParamArm>> = FxHashMap::default();
        for bb in distinct {
            if let Some(arm) = build_param_arm(func, cfg, val_uses, sw_bb, bb) {
                groups.entry(arm.key.clone()).or_default().push(arm);
            }
        }
        let mut ordered: Vec<Vec<ParamArm>> = groups.into_values().filter(|g| g.len() >= 3).collect();
        if ordered.is_empty() { continue; }
        ordered.sort_by_key(|g| g[0].bb.index());

        let mut sw_changed = false;
        for group in ordered {
            let n_slots = group[0].slots.len();
            let mut diff_slots: Vec<usize> = Vec::new();
            let mut ok = true;
            for si in 0..n_slots {
                let s0 = group[0].slots[si];
                if group[1..].iter().any(|a| !arm_supply_eq(func, s0, a.slots[si])) {
                    let Some(t0) = arm_supply_ty(func, s0) else { ok = false; break };
                    if !(t0.is_int() || t0.is_ptr()) || t0 == TypeId::I128 { ok = false; break; }
                    if !group[1..].iter().all(|a| arm_supply_ty(func, a.slots[si]) == Some(t0)) { ok = false; break; }
                    if let Some(&first_si) = diff_slots.first()
                        && !group.iter().all(|a| arm_supply_eq(func, a.slots[first_si], a.slots[si]))
                    {
                        ok = false;
                        break;
                    }
                    diff_slots.push(si);
                }
            }
            if !ok || diff_slots.is_empty() { continue; }
            let diff_si = diff_slots[0];
            let phi_ty = arm_supply_ty(func, group[0].slots[diff_si]).unwrap();

            let merged_bb = func.create_block();
            func.blocks[merged_bb.index()].region = group[0].key.region;
            func.blocks[merged_bb.index()].cold = group[0].key.cold;

            let mut kept_consts: FxHashSet<InstId> = FxHashSet::default();
            let mut phi_words: Vec<u32> = Vec::with_capacity(group.len() * 2);
            for arm in &group {
                let sup = arm.slots[diff_si];
                if let ArmSupply::LocalConst { iid, .. } = sup {
                    kept_consts.insert(iid);
                }
                phi_words.push(arm.bb.raw());
                phi_words.push(arm_supply_val(sup).raw());
            }
            let (ps, pl) = func.push_operands(&phi_words);
            let phi_iid = InstId::from_usize(func.insts.len());
            let phi_v = func.alloc_value(phi_iid.raw(), phi_ty, wz_ir::ValueFlags::NONE);
            func.append_inst(merged_bb, wz_ir::Inst {
                op: Opcode::Phi, flags: InstFlags::NONE, result: phi_v, ops_start: ps, ops_len: pl, aux: 0,
            });

            // Clone invariant local constants from group[0] into merged_bb.
            let mut inv_const_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
            for (si, &sup) in group[0].slots.iter().enumerate() {
                if diff_slots.contains(&si) { continue; }
                if let ArmSupply::LocalConst { val, iid, ty, .. } = sup
                    && !inv_const_map.contains_key(&val)
                {
                    let src = func.insts[iid.index()];
                    let new_iid = InstId::from_usize(func.insts.len());
                    let new_v = func.alloc_value(new_iid.raw(), ty, func.values[val.index()].flags);
                    let cloned = if src.op == Opcode::ConstInt {
                        let cidx = func.aux_consts.len() as u32;
                        func.aux_consts.push(func.aux_consts[src.ops_start as usize]);
                        wz_ir::Inst { op: Opcode::ConstInt, flags: src.flags, result: new_v, ops_start: cidx, ops_len: 0, aux: src.aux }
                    } else {
                        wz_ir::Inst { op: Opcode::ConstZero, flags: src.flags, result: new_v, ops_start: 0, ops_len: 0, aux: 0 }
                    };
                    func.append_inst(merged_bb, cloned);
                    inv_const_map.insert(val, new_v);
                }
            }

            for arm in &group[1..] {
                keep_shared_facts(func, &group[0].template_iids, &arm.template_iids);
            }
            // Move group[0]'s template insts and terminator into merged_bb.
            for (ti, &iid) in group[0].template_iids.iter().enumerate() {
                func.unlink_inst(iid);
                append_existing_inst(func, merged_bb, iid);
                let mut raw = func.inst_raw_operands(&func.insts[iid.index()]).to_vec();
                let mut edited = false;
                for (oi, po) in group[0].key.insts[ti].ops.iter().enumerate() {
                    if let ParamOp::Slot(si) = *po {
                        let si = si as usize;
                        if diff_slots.contains(&si) {
                            raw[oi] = phi_v.raw();
                            edited = true;
                        } else if let Some(&nv) = inv_const_map.get(&arm_supply_val(group[0].slots[si])) {
                            raw[oi] = nv.raw();
                            edited = true;
                        }
                    }
                }
                if edited {
                    let (os, ol) = func.push_operands(&raw);
                    func.insts[iid.index()].ops_start = os;
                    func.insts[iid.index()].ops_len = ol;
                }
            }
            let arm0_term = func.blocks[group[0].bb.index()].last_inst;
            func.unlink_inst(arm0_term);
            append_existing_inst(func, merged_bb, arm0_term);

            // Turn each arm into [kept local const] + Jump(merged_bb).
            let mut arm_set: FxHashSet<BlockId> = FxHashSet::default();
            for (ai, arm) in group.iter().enumerate() {
                arm_set.insert(arm.bb);
                if ai > 0 {
                    for &iid in &arm.template_iids { func.unlink_inst(iid); }
                    let t = func.blocks[arm.bb.index()].last_inst;
                    if t.is_valid() { func.unlink_inst(t); }
                }
                for &ciid in &arm.local_consts {
                    if !kept_consts.contains(&ciid) { func.unlink_inst(ciid); }
                }
                let (js, jl) = func.push_operands(&[merged_bb.raw()]);
                func.append_inst(arm.bb, wz_ir::Inst {
                    op: Opcode::Jump, flags: InstFlags::NONE, result: ValueId::INVALID, ops_start: js, ops_len: jl, aux: 0,
                });
            }

            // Rewrite join_bb Phis if Jump(target).
            if let ParamTerm::Jump { target, .. } = &group[0].key.term {
                let target_phis: Vec<InstId> = func
                    .block_insts(*target)
                    .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
                    .collect();
                for (pi, phi_id) in target_phis.into_iter().enumerate() {
                    let inst = func.insts[phi_id.index()];
                    let mut nw = Vec::new();
                    func.for_each_phi_incoming(&inst, |p, v| {
                        if !arm_set.contains(&p) {
                            nw.push(p.raw());
                            nw.push(v.raw());
                        }
                    });
                    nw.push(merged_bb.raw());
                    nw.push(group[0].join_phi_vals[pi].raw());
                    let (os, ol) = func.push_operands(&nw);
                    func.insts[phi_id.index()].ops_start = os;
                    func.insts[phi_id.index()].ops_len = ol;
                }
            }
            sw_changed = true;
            changed = true;
        }
        if sw_changed {
            *shared_cfg = None;
            shared_val_uses.invalidate();
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        BlockId, CallingConv, InterpConfig, InterpValue, ModuleBuilder, Opcode, Signature, TypeId,
        verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use crate::fuzz::diff_check_module;
    use crate::passes::CfgSimplifyPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn merges_identical_switch_arms_in_enum_drop_glue_and_preserves_parity() {
        // Models `drop_glue<hyper::proto::h1::encode::BufKind>`:
        // switch on tag: 0/1/2 run identical indirect drop sequence on ptr+8, 3 returns,
        // default runs indirect drop sequence on ptr+24.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let drop_cb = mb.declare_function(
            "drop_cb",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(drop_cb);
            let (out, delta) = (b.param(0), b.param(1));
            let bb = b.create_block();
            b.switch_to_block(bb);
            let cur = b.load(out, TypeId::I64, 8);
            let next = b.add(cur, delta);
            b.store(out, next, 8);
            b.ret(&[]);
            b.finish();
        }

        let cb_sig = Signature {
            params: vec![TypeId::PTR, TypeId::I64],
            returns: vec![],
            calling_conv: CallingConv::Rust,
            variadic: false,
            param_attrs: vec![],
            ret_attrs: vec![],
        };

        let fid = mb.declare_function(
            "drop_buf_kind",
            vec![TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let (obj, out) = (b.param(0), b.param(1));
            let [b0, b_def, b_arm0, b_arm1, b_arm2, b_ret] =
                std::array::from_fn(|_| b.create_block());

            b.switch_to_block(b0);
            let c8 = b.const_int(TypeId::I64, 8);
            let tag = b.load(obj, TypeId::I64, 8);
            b.switch(
                tag,
                b_def,
                vec![(0, b_arm0), (1, b_arm1), (2, b_arm2), (3, b_ret)],
            );

            // Default arm: loads callback & payload at obj+24 / obj+32.
            b.switch_to_block(b_def);
            let c24 = b.const_int(TypeId::I64, 24);
            let c32 = b.const_int(TypeId::I64, 32);
            let p24 = b.ptr_offset(obj, c24);
            let p32 = b.ptr_offset(obj, c32);
            let fp = b.load(p24, TypeId::PTR, 8);
            let val = b.load(p32, TypeId::I64, 8);
            b.indirect_call(fp, cb_sig.clone(), &[out, val], None, None);
            b.jump(b_ret);

            // Arms 0, 1, 2: identical bodies loading callback & payload at obj+8 / obj+16
            // with permuted constant order to test canonicalization.
            for (idx, arm) in [b_arm0, b_arm1, b_arm2].into_iter().enumerate() {
                b.switch_to_block(arm);
                let p_base = b.ptr_offset(obj, c8);
                let c8_loc = if idx == 0 {
                    b.const_int(TypeId::I64, 8)
                } else {
                    c8
                };
                let fp = b.load(p_base, TypeId::PTR, 8);
                let p_val = b.ptr_offset(p_base, c8_loc);
                let val = b.load(p_val, TypeId::I64, 8);
                b.indirect_call(fp, cb_sig.clone(), &[out, val], None, None);
                b.jump(b_ret);
            }

            b.switch_to_block(b_ret);
            b.ret(&[]);
            b.finish();
        }

        let drv = mb.declare_function(
            "drv_switch_dedup",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(drv);
            let tag = b.param(0);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let obj_s = b.create_slot(40, 8);
            let out_s = b.create_slot(8, 8);
            let obj = b.addr_of_slot(obj_s);
            let out = b.addr_of_slot(out_s);
            let c0 = b.const_int(TypeId::I64, 0);
            let c8 = b.const_int(TypeId::I64, 8);
            let c16 = b.const_int(TypeId::I64, 16);
            let c24 = b.const_int(TypeId::I64, 24);
            let c32 = b.const_int(TypeId::I64, 32);
            let c11 = b.const_int(TypeId::I64, 11);
            let c99 = b.const_int(TypeId::I64, 99);
            let cb_ptr = b.addr_of_func(drop_cb);
            b.store(out, c0, 8);
            b.store(obj, tag, 8);
            let o8 = b.ptr_offset(obj, c8);
            let o16 = b.ptr_offset(obj, c16);
            let o24 = b.ptr_offset(obj, c24);
            let o32 = b.ptr_offset(obj, c32);
            b.store(o8, cb_ptr, 8);
            b.store(o16, c11, 8);
            b.store(o24, cb_ptr, 8);
            b.store(o32, c99, 8);
            b.call(fid, &[obj, out], TypeId::VOID, None, None);
            let r = b.load(out, TypeId::I64, 8);
            b.ret(&[r]);
            b.finish();
        }

        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.run_module(&mut after, None).unwrap();
        verify_module(&after).unwrap();

        let f = after.defined_func(fid).unwrap();
        let icalls: usize = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::IndirectCall)
            .count();
        assert_eq!(
            icalls,
            2,
            "three identical switch arms must deduplicate into one (leaving 2 indirect calls); IR:\n{}",
            wz_ir::print_module(&after)
        );

        for tag in [0i64, 1, 2, 3, 4] {
            diff_check_module(
                &before,
                &after,
                drv,
                &[InterpValue::i64(tag)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
