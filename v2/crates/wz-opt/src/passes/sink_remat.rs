//! Post-GVN rematerialization of cross-call `ICmp` and immediate `Add`/`Sub`
//! expressions when live GPRs across calls approach the target's callee-saved
//! GPR cap (AArch64: 10 `x19..x28`; Win64: 7; SysV64: 5).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, DataId, DataSection, Function, ICmpPred, Inst, InstId, Module, Opcode, TypeId, ValueFlags, ValueId};

use crate::analysis::{CfgInfo, DomTree, LoopForest};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, replace_use_in_inst, sign_extend_bits, unlink_inst_clean,
};

use super::{is_non_eh_block, replace_phi_incoming_val};

#[inline]
pub(super) fn is_tls_global(module: Option<&Module>, func: &Function, inst: &Inst) -> bool {
    inst.op == Opcode::AddrOfGlobal
        && !inst.flags.contains(wz_ir::InstFlags::GLOBAL_IS_FUNC)
        && module.is_some_and(|m| {
            func.inst_raw_operands(inst)
                .first()
                .and_then(|&raw| m.data_object(DataId::new(raw)))
                .is_some_and(|d| d.section == DataSection::Tls)
        })
}

const MAX_BLOCKS: usize = 512;
const MAX_INSTS: usize = 4096;
const MAX_CALLS: usize = 128;
const PRESSURE_MIN: usize = 9; // AArch64 has 10 callee-saved GPRs (x19..x28).
const ADD_SUB_PRESSURE_MIN: usize = 8;
const X64_SYSV_PRESSURE_MIN: usize = 5; // SysV64 has 5 allocatable callee-saved GPRs (rbx, r12..r15).
const X64_SYSV_ADD_SUB_PRESSURE_MIN: usize = 4;
const X64_WIN_PRESSURE_MIN: usize = 6; // Win64 has 7 allocatable callee-saved GPRs (rbx, rsi, rdi, r12..r15).
const X64_WIN_ADD_SUB_PRESSURE_MIN: usize = 5;

fn pressure_thresholds(target: wz_target::TargetSpec) -> Option<(usize, usize)> {
    match target.arch {
        wz_target::Arch::AArch64 => Some((PRESSURE_MIN, ADD_SUB_PRESSURE_MIN)),
        wz_target::Arch::X86_64 if target.os == wz_target::Os::Windows => {
            Some((X64_WIN_PRESSURE_MIN, X64_WIN_ADD_SUB_PRESSURE_MIN))
        }
        wz_target::Arch::X86_64 => Some((X64_SYSV_PRESSURE_MIN, X64_SYSV_ADD_SUB_PRESSURE_MIN)),
        _ => None,
    }
}
const MAX_CLONES_PER_DEF: usize = 6;
const MAX_BFS_VISITS: usize = 64;
const MAX_LIVENESS_ITERS: usize = 32;

#[inline]
fn is_call_op(op: Opcode) -> bool {
    matches!(op, Opcode::Call | Opcode::IndirectCall | Opcode::Invoke)
}

#[inline]
fn is_gpr_type(ty: TypeId) -> bool {
    matches!(
        ty,
        TypeId::I1
            | TypeId::I8
            | TypeId::I16
            | TypeId::I32
            | TypeId::I64
            | TypeId::I128
            | TypeId::PTR
    )
}

#[inline]
fn is_remat_zero_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::ConstFloat
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::ConstVec
            | Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
    )
}

fn is_const_val(func: &Function, v: ValueId) -> bool {
    let Some(m) = func.value_meta(v) else {
        return false;
    };
    !m.flags.contains(ValueFlags::IS_PARAM)
        && func.insts.get(m.def as usize).is_some_and(|i| {
            matches!(
                i.op,
                Opcode::ConstInt
                    | Opcode::ConstZero
                    | Opcode::ConstFloat
                    | Opcode::ConstUndef
                    | Opcode::ConstPoison
                    | Opcode::ConstVec
            )
        })
}

fn is_imm12(func: &Function, v: ValueId, allow_neg: bool) -> bool {
    const_int_of(func, v).is_some_and(|(r, b)| {
        matches!(b, 32 | 64)
            && (r < 4096 || (allow_neg && (-4095..0).contains(&sign_extend_bits(r, b))))
    })
}

#[inline]
fn bit_get(words: &[u64], bit: u32) -> bool {
    (words[(bit >> 6) as usize] & (1u64 << (bit & 63))) != 0
}
#[inline]
fn bit_set(words: &mut [u64], bit: u32) {
    words[(bit >> 6) as usize] |= 1u64 << (bit & 63);
}
#[inline]
fn bit_clear(words: &mut [u64], bit: u32) {
    words[(bit >> 6) as usize] &= !(1u64 << (bit & 63));
}

struct CallLiveness {
    val_to_bit: Vec<u32>,
    call_masks: Vec<u64>,
    block_has_call: Vec<bool>,
    max_pressure: usize,
}

impl CallLiveness {
    #[inline]
    fn call_mask(&self, v: ValueId) -> u64 {
        self.val_to_bit
            .get(v.index())
            .copied()
            .filter(|&b| b != u32::MAX)
            .map_or(0, |b| self.call_masks[b as usize])
    }
}

struct BfsScratch {
    stamp: Vec<u32>,
    cur: u32,
    queue: Vec<BlockId>,
}

impl BfsScratch {
    fn new(nb: usize) -> Self {
        Self {
            stamp: vec![0; nb],
            cur: 0,
            queue: Vec::with_capacity(16),
        }
    }
    fn next_stamp(&mut self) -> u32 {
        self.cur = self.cur.wrapping_add(1);
        if self.cur == 0 {
            self.stamp.fill(0);
            self.cur = 1;
        }
        self.cur
    }
}

#[derive(Copy, Clone, Eq, PartialEq)]
struct UseSite {
    eval_bb: BlockId,
    use_iid: InstId,
    is_phi: bool,
}

// Number the calls in RPO and use one bit per call. A shared base is
// cheap to keep when offset values already need it at the same call.
// Count phi inputs on the incoming edge, before killing phi results.
fn compute_call_liveness(
    func: &Function,
    cfg: &CfgInfo,
    pressure_min: usize,
) -> Option<CallLiveness> {
    let nb = func.blocks.len();
    let mut block_has_call = vec![false; nb];
    let mut num_calls = 0usize;
    for &bb in cfg.rpo() {
        for iid in func.block_insts(bb) {
            if is_call_op(func.insts[iid.index()].op) {
                block_has_call[bb.index()] = true;
                num_calls += 1;
                if num_calls > MAX_CALLS {
                    return None;
                }
            }
        }
    }
    if num_calls == 0 {
        return None;
    }
    let mut val_to_bit = vec![u32::MAX; func.values.len()];
    let mut num_bits = 0usize;
    for (vi, meta) in func.values.iter().enumerate() {
        if !is_gpr_type(meta.ty) {
            continue;
        }
        let track = meta.flags.contains(ValueFlags::IS_PARAM)
            || (func
                .inst_links
                .get(meta.def as usize)
                .is_some_and(|l| l.block.is_valid() && cfg.is_reachable(l.block))
                && !is_remat_zero_op(func.insts[meta.def as usize].op));
        if track {
            val_to_bit[vi] = num_bits as u32;
            num_bits += 1;
        }
    }
    // Even if every integer were live together this would not spill.
    if num_bits < pressure_min {
        return None;
    }
    let words = num_bits.div_ceil(64);
    let mut use_set = vec![0u64; nb * words];
    let mut def_set = vec![0u64; nb * words];
    let mut phi_defs = vec![0u64; nb * words];
    let mut phi_edge_uses = vec![0u64; nb * words];
    for &p in &func.params {
        let b = val_to_bit[p.index()];
        if b != u32::MAX {
            bit_set(&mut def_set[..words], b);
        }
    }
    for &bb in cfg.rpo() {
        let off = bb.index() * words;
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                if inst.result.is_valid() {
                    let rb = val_to_bit[inst.result.index()];
                    if rb != u32::MAX {
                        bit_set(&mut phi_defs[off..off + words], rb);
                        bit_set(&mut def_set[off..off + words], rb);
                    }
                }
                func.for_each_phi_incoming(inst, |pred, v| {
                    if cfg.is_reachable(pred) && v.is_valid() {
                        let vb = val_to_bit[v.index()];
                        if vb != u32::MAX {
                            let poff = pred.index() * words;
                            bit_set(&mut phi_edge_uses[poff..poff + words], vb);
                        }
                    }
                });
            } else {
                for_each_inst_value_use(func, inst, |v| {
                    if v.is_valid() {
                        let vb = val_to_bit[v.index()];
                        if vb != u32::MAX && !bit_get(&def_set[off..off + words], vb) {
                            bit_set(&mut use_set[off..off + words], vb);
                        }
                    }
                });
                if inst.result.is_valid() {
                    let rb = val_to_bit[inst.result.index()];
                    if rb != u32::MAX {
                        bit_set(&mut def_set[off..off + words], rb);
                    }
                }
            }
        }
    }
    let mut live_in = vec![0u64; nb * words];
    let mut live_out = vec![0u64; nb * words];
    let mut converged = false;
    for _ in 0..MAX_LIVENESS_ITERS {
        let mut dirty = false;
        for &bb in cfg.rpo().iter().rev() {
            let off = bb.index() * words;
            for w in 0..words {
                let mut out_w = phi_edge_uses[off + w];
                for &s in cfg.succs(bb) {
                    let soff = s.index() * words;
                    out_w |= live_in[soff + w] & !phi_defs[soff + w];
                }
                let in_w = use_set[off + w] | (out_w & !def_set[off + w]);
                if out_w != live_out[off + w] || in_w != live_in[off + w] {
                    live_out[off + w] = out_w;
                    live_in[off + w] = in_w;
                    dirty = true;
                }
            }
        }
        if !dirty {
            converged = true;
            break;
        }
    }
    if !converged {
        return None;
    }
    let mut call_masks = vec![0u64; num_bits];
    let mut live = vec![0u64; words];
    let mut max_pressure = 0usize;
    let mut call_idx = 0u32;
    for &bb in cfg.rpo() {
        if !block_has_call[bb.index()] {
            continue;
        }
        let off = bb.index() * words;
        live.copy_from_slice(&live_out[off..off + words]);
        let mut cur = func.blocks[bb.index()].last_inst;
        while cur.is_valid() {
            let inst = &func.insts[cur.index()];
            if inst.op == Opcode::Phi {
                break;
            }
            if inst.result.is_valid() {
                let rb = val_to_bit[inst.result.index()];
                if rb != u32::MAX {
                    bit_clear(&mut live, rb);
                }
            }
            if is_call_op(inst.op) {
                let cbit = 1u64 << call_idx;
                call_idx += 1;
                let mut pressure = 0usize;
                for (w, &word) in live.iter().enumerate() {
                    let mut bits = word;
                    pressure += bits.count_ones() as usize;
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        call_masks[w * 64 + tz] |= cbit;
                        bits &= bits - 1;
                    }
                }
                max_pressure = max_pressure.max(pressure);
            }
            for_each_inst_value_use(func, inst, |v| {
                if v.is_valid() {
                    let vb = val_to_bit[v.index()];
                    if vb != u32::MAX {
                        bit_set(&mut live, vb);
                    }
                }
            });
            cur = func.inst_links[cur.index()].prev;
        }
    }
    Some(CallLiveness {
        val_to_bit,
        call_masks,
        block_has_call,
        max_pressure,
    })
}

fn is_same_or_enclosing_loop(loops: &LoopForest, def_bb: BlockId, target_bb: BlockId) -> bool {
    let Some(t_lid) = loops.loop_of(target_bb) else {
        return true;
    };
    let mut cur = loops.loop_of(def_bb);
    while let Some(lid) = cur {
        if lid == t_lid {
            return true;
        }
        cur = loops.get(lid).parent;
    }
    false
}

fn can_place_at(
    func: &Function,
    dom: &DomTree,
    loops: &LoopForest,
    def_bb: BlockId,
    target_bb: BlockId,
) -> bool {
    dom.dominates(def_bb, target_bb)
        && !func.blocks[target_bb.index()].cold
        && !func.blocks[target_bb.index()].region.is_valid()
        && is_non_eh_block(func, target_bb)
        && is_same_or_enclosing_loop(loops, def_bb, target_bb)
}

fn site_before_inst(func: &Function, site: UseSite) -> Option<InstId> {
    if site.is_phi {
        let term = func.blocks[site.eval_bb.index()].last_inst;
        (term.is_valid() && matches!(func.insts[term.index()].op, Opcode::Jump | Opcode::Branch))
            .then_some(term)
    } else {
        let op = func.insts[site.use_iid.index()].op;
        (!(op == Opcode::Phi || op.is_eh_pad() || op == Opcode::CatchSwitch))
            .then_some(site.use_iid)
    }
}

#[allow(clippy::too_many_arguments)]
fn no_call_between(
    func: &Function,
    cfg: &CfgInfo,
    block_has_call: &[bool],
    bfs: &mut BfsScratch,
    src_bb: BlockId,
    src_from: InstId,
    dst_bb: BlockId,
    dst_before: InstId,
) -> bool {
    if src_bb == dst_bb {
        let mut cur = src_from;
        while cur.is_valid() {
            if cur == dst_before {
                return true;
            }
            if is_call_op(func.insts[cur.index()].op) {
                return false;
            }
            cur = func.inst_links[cur.index()].next;
        }
        return false;
    }
    if block_has_call[src_bb.index()] {
        let mut cur = src_from;
        while cur.is_valid() {
            if is_call_op(func.insts[cur.index()].op) {
                return false;
            }
            cur = func.inst_links[cur.index()].next;
        }
    }
    if block_has_call[dst_bb.index()] {
        let mut cur = func.blocks[dst_bb.index()].first_inst;
        let mut found = false;
        while cur.is_valid() {
            if cur == dst_before {
                found = true;
                break;
            }
            if is_call_op(func.insts[cur.index()].op) {
                return false;
            }
            cur = func.inst_links[cur.index()].next;
        }
        if !found {
            return false;
        }
    }
    let tag = bfs.next_stamp();
    bfs.queue.clear();
    let mut visits = 0usize;
    let push_preds = |bb: BlockId, q: &mut Vec<BlockId>, stamp: &mut [u32]| -> bool {
        for &p in cfg.preds(bb) {
            if !cfg.is_reachable(p) || p == src_bb {
                continue;
            }
            if p == dst_bb {
                if block_has_call[dst_bb.index()] {
                    return false;
                }
                continue;
            }
            if stamp[p.index()] != tag {
                stamp[p.index()] = tag;
                q.push(p);
            }
        }
        true
    };
    if !push_preds(dst_bb, &mut bfs.queue, &mut bfs.stamp) {
        return false;
    }
    while let Some(m) = bfs.queue.pop() {
        visits += 1;
        if visits > MAX_BFS_VISITS || block_has_call[m.index()] {
            return false;
        }
        if !push_preds(m, &mut bfs.queue, &mut bfs.stamp) {
            return false;
        }
    }
    true
}

fn collect_uses(
    func: &Function,
    cfg: &CfgInfo,
    tracked: &FxHashSet<ValueId>,
) -> (FxHashMap<ValueId, Vec<UseSite>>, FxHashSet<ValueId>) {
    let mut uses: FxHashMap<ValueId, Vec<UseSite>> = FxHashMap::default();
    let mut unrewritable: FxHashSet<ValueId> = FxHashSet::default();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let reachable = cfg.is_reachable(bb);
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                func.for_each_phi_incoming(inst, |pred, v| {
                    if !tracked.contains(&v) {
                        return;
                    }
                    if !reachable || !cfg.is_reachable(pred) {
                        unrewritable.insert(v);
                        return;
                    }
                    let site = UseSite {
                        eval_bb: pred,
                        use_iid: iid,
                        is_phi: true,
                    };
                    let list = uses.entry(v).or_default();
                    if list.last() != Some(&site) {
                        list.push(site);
                    }
                });
            } else {
                for_each_inst_value_use(func, inst, |v| {
                    if !tracked.contains(&v) {
                        return;
                    }
                    if !reachable {
                        unrewritable.insert(v);
                        return;
                    }
                    let site = UseSite {
                        eval_bb: bb,
                        use_iid: iid,
                        is_phi: false,
                    };
                    let list = uses.entry(v).or_default();
                    if list.last() != Some(&site) {
                        list.push(site);
                    }
                });
            }
        }
    }
    (uses, unrewritable)
}

fn clone_binop_before(func: &mut Function, src_inst: Inst, before: InstId) -> (InstId, ValueId) {
    let ty = func.values[src_inst.result.index()].ty;
    let ops = func.inst_raw_operands(&src_inst);
    let pair = [ops[0], ops[1]];
    let next_iid = func.insts.len() as u32;
    let new_val = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&pair);
    let new_iid = func.insert_inst_before(
        before,
        Inst {
            op: src_inst.op,
            flags: src_inst.flags,
            result: new_val,
            ops_start,
            ops_len,
            aux: src_inst.aux,
        },
    );
    (new_iid, new_val)
}

fn inst_pos_in_block(func: &Function, bb: BlockId, target: InstId) -> u32 {
    func.block_insts(bb)
        .position(|iid| iid == target)
        .map_or(u32::MAX, |p| p as u32)
}

pub(super) fn remat_across_calls(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
    opt_cfg: &crate::pipeline::OptPipelineConfig,
) -> bool {
    let Some((pressure_min, add_sub_min)) = pressure_thresholds(opt_cfg.target.target) else {
        return false;
    };
    if func.meta.cold
        || func.blocks.len() > MAX_BLOCKS
        || func.insts.len() > MAX_INSTS
        || func.values.len() < pressure_min
        || !func.insts.iter().any(|i| is_call_op(i.op))
    {
        return false;
    }
    let Some(mut liveness) = compute_call_liveness(func, cfg, pressure_min) else {
        return false;
    };
    if liveness.max_pressure < pressure_min {
        return false;
    }
    let mut bfs = BfsScratch::new(func.blocks.len());
    let mut changed = remat_icmps(func, cfg, dom, loops, &liveness, &mut bfs);
    if changed {
        let Some(updated) = compute_call_liveness(func, cfg, pressure_min) else {
            return true;
        };
        liveness = updated;
    }
    if liveness.max_pressure >= add_sub_min
        && remat_add_subs(func, cfg, dom, loops, &liveness, &mut bfs)
    {
        changed = true;
    }
    changed
}

enum IcmpKind {
    Imm(ValueId),
    RegReg(ValueId, ValueId),
}

struct IcmpCand {
    def_bb: BlockId,
    def_iid: InstId,
    val: ValueId,
    kind: IcmpKind,
}

fn all_remote_feed_i1_logic(func: &Function, def_bb: BlockId, sites: &[UseSite]) -> bool {
    let mut any_remote = false;
    for &s in sites {
        if s.eval_bb == def_bb {
            continue;
        }
        any_remote = true;
        let inst = &func.insts[s.use_iid.index()];
        if !matches!(inst.op, Opcode::Or | Opcode::And)
            || func.value_type(inst.result) != Some(TypeId::I1)
        {
            return false;
        }
    }
    any_remote
}

fn remat_icmps(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
    liveness: &CallLiveness,
    bfs: &mut BfsScratch,
) -> bool {
    let mut cands = Vec::new();
    let mut tracked = FxHashSet::default();
    for &bb in cfg.rpo() {
        if func.blocks[bb.index()].cold
            || func.blocks[bb.index()].region.is_valid()
            || !is_non_eh_block(func, bb)
        {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::ICmp
                || inst.flags != wz_ir::InstFlags::NONE
                || !inst.result.is_valid()
                || liveness.call_mask(inst.result) == 0
            {
                continue;
            }
            let &[a, b] = func.inst_raw_operands(&inst) else {
                continue;
            };
            let (a, b) = (ValueId::new(a), ValueId::new(b));
            if !matches!(func.value_type(a), Some(TypeId::I32 | TypeId::I64)) {
                continue;
            }
            let Some(pred) = ICmpPred::from_u16(inst.aux) else {
                continue;
            };
            let neg = !matches!(
                pred,
                ICmpPred::Ult | ICmpPred::Ule | ICmpPred::Ugt | ICmpPred::Uge
            );
            let kind = if !is_const_val(func, a) && is_imm12(func, b, neg) {
                IcmpKind::Imm(a)
            } else if !is_const_val(func, b) && is_imm12(func, a, neg) {
                IcmpKind::Imm(b)
            } else if !is_const_val(func, a) && !is_const_val(func, b) {
                IcmpKind::RegReg(a, b)
            } else {
                continue;
            };
            tracked.insert(inst.result);
            cands.push(IcmpCand {
                def_bb: bb,
                def_iid: iid,
                val: inst.result,
                kind,
            });
        }
    }
    if cands.is_empty() {
        return false;
    }
    let (uses, unrewritable) = collect_uses(func, cfg, &tracked);
    let mut by_base: FxHashMap<ValueId, Vec<usize>> = FxHashMap::default();
    let mut accepted = vec![false; cands.len()];
    for (i, c) in cands.iter().enumerate() {
        match c.kind {
            IcmpKind::Imm(base) => by_base.entry(base).or_default().push(i),
            IcmpKind::RegReg(a, b) => {
                let m = liveness.call_mask(c.val);
                if (m & !liveness.call_mask(a)) == 0 && (m & !liveness.call_mask(b)) == 0 {
                    accepted[i] = true;
                }
            }
        }
    }
    for (&base, idxs) in &by_base {
        let mut once = liveness.call_mask(base);
        let mut shared = 0u64;
        for &i in idxs {
            let m = liveness.call_mask(cands[i].val);
            shared |= once & m;
            once |= m;
        }
        for &i in idxs {
            let c = &cands[i];
            if (liveness.call_mask(c.val) & shared) != 0
                || uses
                    .get(&c.val)
                    .is_some_and(|s| all_remote_feed_i1_logic(func, c.def_bb, s))
            {
                accepted[i] = true;
            }
        }
    }
    let mut changed = false;
    for (i, c) in cands.iter().enumerate() {
        if !accepted[i] {
            continue;
        }
        let Some(sites) = uses.get(&c.val) else {
            continue;
        };
        if sites.is_empty() || sites.len() > 32 || sites.iter().any(|s| s.is_phi) {
            continue;
        }
        let mut local_count = 0usize;
        let mut remote = Vec::new();
        let mut ok = true;
        for &s in sites {
            if s.eval_bb == c.def_bb
                && no_call_between(
                    func,
                    cfg,
                    &liveness.block_has_call,
                    bfs,
                    c.def_bb,
                    c.def_iid,
                    c.def_bb,
                    s.use_iid,
                )
            {
                local_count += 1;
            } else {
                let Some(before) = site_before_inst(func, s) else {
                    ok = false;
                    break;
                };
                if !can_place_at(func, dom, loops, c.def_bb, s.eval_bb) {
                    ok = false;
                    break;
                }
                remote.push((s, before));
            }
        }
        if !ok || remote.is_empty() || remote.len() > MAX_CLONES_PER_DEF {
            continue;
        }
        let src_inst = func.insts[c.def_iid.index()];
        for (s, before) in remote {
            let (_, clone_v) = clone_binop_before(func, src_inst, before);
            replace_use_in_inst(func, s.use_iid, c.val, clone_v);
        }
        if local_count == 0 && !unrewritable.contains(&c.val) {
            unlink_inst_clean(func, c.def_iid);
        }
        changed = true;
    }
    changed
}

#[derive(Copy, Clone)]
struct AddSubCand {
    def_bb: BlockId,
    def_iid: InstId,
    val: ValueId,
    base: ValueId,
}

struct AddSubPlan {
    local_count: usize,
    clones: Vec<(BlockId, InstId)>,
    assignments: Vec<(UseSite, usize)>,
}

#[allow(clippy::too_many_arguments)]
fn plan_add_sub(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
    block_has_call: &[bool],
    rpo_rank: &[u32],
    bfs: &mut BfsScratch,
    c: AddSubCand,
    sites: &[UseSite],
) -> Option<AddSubPlan> {
    if sites.len() > 32 {
        return None;
    }
    let mut local_count = 0usize;
    let mut cross = Vec::new();
    for &s in sites {
        let before = site_before_inst(func, s)?;
        if dom.dominates(c.def_bb, s.eval_bb)
            && no_call_between(
                func,
                cfg,
                block_has_call,
                bfs,
                c.def_bb,
                c.def_iid,
                s.eval_bb,
                before,
            )
        {
            local_count += 1;
        } else {
            if !can_place_at(func, dom, loops, c.def_bb, s.eval_bb) {
                return None;
            }
            let pos = if s.is_phi {
                u32::MAX
            } else {
                inst_pos_in_block(func, s.eval_bb, before)
            };
            cross.push((s, before, pos));
        }
    }
    if cross.is_empty() {
        return None;
    }
    cross.sort_by_key(|&(s, _, pos)| (rpo_rank[s.eval_bb.index()], pos, s.is_phi, s.use_iid.raw()));
    let mut clones: Vec<(BlockId, InstId)> = Vec::new();
    let mut assignments = Vec::with_capacity(cross.len());
    for &(s, before, _) in &cross {
        let reused = clones.iter().position(|&(c_bb, c_before)| {
            dom.dominates(c_bb, s.eval_bb)
                && no_call_between(
                    func,
                    cfg,
                    block_has_call,
                    bfs,
                    c_bb,
                    c_before,
                    s.eval_bb,
                    before,
                )
        });
        let ci = match reused {
            Some(ci) => ci,
            None => {
                if clones.len() >= MAX_CLONES_PER_DEF {
                    return None;
                }
                clones.push((s.eval_bb, before));
                clones.len() - 1
            }
        };
        assignments.push((s, ci));
    }
    Some(AddSubPlan {
        local_count,
        clones,
        assignments,
    })
}

fn remat_add_subs(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
    liveness: &CallLiveness,
    bfs: &mut BfsScratch,
) -> bool {
    let mut cands = Vec::new();
    let mut tracked = FxHashSet::default();
    for &bb in cfg.rpo().iter().rev() {
        if func.blocks[bb.index()].cold
            || func.blocks[bb.index()].region.is_valid()
            || !is_non_eh_block(func, bb)
        {
            continue;
        }
        let mut cur = func.blocks[bb.index()].last_inst;
        while cur.is_valid() {
            let inst = func.insts[cur.index()];
            let prev = func.inst_links[cur.index()].prev;
            if matches!(inst.op, Opcode::Add | Opcode::Sub | Opcode::PtrOffset)
                && inst.flags == wz_ir::InstFlags::NONE
                && inst.result.is_valid()
                && ((inst.op == Opcode::PtrOffset && func.value_type(inst.result) == Some(TypeId::PTR))
                    || (inst.op != Opcode::PtrOffset
                        && matches!(func.value_type(inst.result), Some(TypeId::I32 | TypeId::I64))))
                && liveness.call_mask(inst.result) != 0
                && let &[a, b] = func.inst_raw_operands(&inst)
            {
                let (a, b) = (ValueId::new(a), ValueId::new(b));
                let base = if !is_const_val(func, a) && is_imm12(func, b, true) {
                    Some(a)
                } else if inst.op == Opcode::Add
                    && !is_const_val(func, b)
                    && is_imm12(func, a, true)
                {
                    Some(b)
                } else {
                    None
                };
                if let Some(base) = base {
                    tracked.insert(inst.result);
                    cands.push(AddSubCand {
                        def_bb: bb,
                        def_iid: cur,
                        val: inst.result,
                        base,
                    });
                }
            }
            cur = prev;
        }
    }
    if cands.is_empty() {
        return false;
    }
    let mut rpo_rank = vec![u32::MAX; func.blocks.len()];
    for (rank, &bb) in cfg.rpo().iter().enumerate() {
        rpo_rank[bb.index()] = rank as u32;
    }
    let (mut uses, unrewritable) = collect_uses(func, cfg, &tracked);
    let mut by_base: FxHashMap<ValueId, Vec<usize>> = FxHashMap::default();
    for (i, &c) in cands.iter().enumerate() {
        if uses.get(&c.val).is_some_and(|s| {
            plan_add_sub(
                func,
                cfg,
                dom,
                loops,
                &liveness.block_has_call,
                &rpo_rank,
                bfs,
                c,
                s,
            )
            .is_some()
        }) {
            by_base.entry(c.base).or_default().push(i);
        }
    }
    let mut accepted = vec![false; cands.len()];
    for (&base, idxs) in &by_base {
        let mut once = liveness.call_mask(base);
        let mut shared = 0u64;
        for &i in idxs {
            let m = liveness.call_mask(cands[i].val);
            shared |= once & m;
            once |= m;
        }
        for &i in idxs {
            if (liveness.call_mask(cands[i].val) & shared) != 0 {
                accepted[i] = true;
            }
        }
    }
    let mut changed = false;
    for (i, &c) in cands.iter().enumerate() {
        if !accepted[i] {
            continue;
        }
        let Some(plan) = uses.get(&c.val).and_then(|s| {
            plan_add_sub(
                func,
                cfg,
                dom,
                loops,
                &liveness.block_has_call,
                &rpo_rank,
                bfs,
                c,
                s,
            )
        }) else {
            continue;
        };
        let src_inst = func.insts[c.def_iid.index()];
        let mut clones = Vec::with_capacity(plan.clones.len());
        for &(c_bb, before) in &plan.clones {
            let (cid, cv) = clone_binop_before(func, src_inst, before);
            clones.push((c_bb, cid, cv));
        }
        for (site, ci) in plan.assignments {
            let cv = clones[ci].2;
            if site.is_phi {
                replace_phi_incoming_val(func, site.use_iid, site.eval_bb, c.val, cv);
            } else {
                replace_use_in_inst(func, site.use_iid, c.val, cv);
            }
        }
        if let Some(base_sites) = uses.get_mut(&c.base) {
            for &(c_bb, cid, _) in &clones {
                base_sites.push(UseSite {
                    eval_bb: c_bb,
                    use_iid: cid,
                    is_phi: false,
                });
            }
        }
        if plan.local_count == 0 && !unrewritable.contains(&c.val) {
            unlink_inst_clean(func, c.def_iid);
            if let Some(base_sites) = uses.get_mut(&c.base) {
                base_sites.retain(|s| s.is_phi || s.use_iid != c.def_iid);
            }
        }
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::super::SinkColdDefsPass;
    use super::*;
    use crate::fuzz::{diff_check_pass, diff_check_pipeline};
    use crate::passes::util::value_use_counts;
    use crate::pipeline::{FunctionAnalysisCache, OptPipeline, OptPipelineConfig};
    use wz_ir::{
        CallingConv, FuncId, InstFlags, InterpConfig, InterpValue, Module, ModuleBuilder, RegionId,
        RegionKind, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    fn build_dispatch(
        target: TargetSpec,
        cold_a3: bool,
        region_a3: bool,
    ) -> (Module, FuncId, [BlockId; 4]) {
        let (mut m, i) = (ModuleBuilder::new(target), TypeId::I64);
        let step = m.declare_function("step", vec![i; 5], vec![i], CallingConv::C);
        let mut sb = m.build_function(step);
        let sbb = sb.create_block();
        sb.switch_to_block(sbb);
        let sum = (1..5).fold(sb.param(0), |a, k| sb.add(a, sb.param(k)));
        sb.ret(&[sum]);
        sb.finish();
        let id = m.declare_function("dispatch", vec![i; 5], vec![i], CallingConv::C);
        let mut b = m.build_function(id);
        let [bb0, in1, a2, in2, a3, in3, a4, in4, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(bb0);
        let [c, r, k0, k1, k2] = std::array::from_fn(|k| b.param(k));
        let [z, one, two, lim] = [0, 1, 2, 5].map(|n| b.const_int(i, n));
        let next_k = b.add(k0, one);
        let (cp1, rp2) = (b.add(c, one), b.add(r, two));
        let (b_cp1, b_rp2) = (
            b.icmp(ICmpPred::Uge, cp1, lim),
            b.icmp(ICmpPred::Uge, rp2, lim),
        );
        let oob1 = b.binop(Opcode::Or, InstFlags::NONE, b_cp1, b_rp2);
        b.branch(oob1, a2, in1);
        b.switch_to_block(in1);
        let t1 = b.add(cp1, rp2);
        let r1 = b
            .call(step, &[cp1, rp2, next_k, k1, k2], i, None, None)
            .unwrap();
        let s1 = b.add(t1, r1);
        b.jump(a2);
        b.switch_to_block(a2);
        let (_, acc1) = b.phi(i, &[(bb0, z), (in1, s1)]);
        let (cp2, rp1) = (b.add(c, two), b.add(r, one));
        let (b_cp2, b_rp1) = (
            b.icmp(ICmpPred::Uge, cp2, lim),
            b.icmp(ICmpPred::Uge, rp1, lim),
        );
        let oob2 = b.binop(Opcode::Or, InstFlags::NONE, b_cp2, b_rp1);
        b.branch(oob2, a3, in2);
        b.switch_to_block(in2);
        let t2 = b.add(cp2, rp1);
        let r2 = b
            .call(step, &[cp2, rp1, next_k, k1, k2], i, None, None)
            .unwrap();
        let s2 = b.add(acc1, r2);
        let s2b = b.add(s2, t2);
        b.jump(a3);
        b.switch_to_block(a3);
        let (_, acc2) = b.phi(i, &[(a2, acc1), (in2, s2b)]);
        let oob3 = b.binop(Opcode::Or, InstFlags::NONE, b_cp1, b_rp1);
        b.branch(oob3, a4, in3);
        b.switch_to_block(in3);
        let t3 = b.add(cp1, rp1);
        let r3 = b
            .call(step, &[cp1, rp1, next_k, k1, k2], i, None, None)
            .unwrap();
        let s3 = b.add(acc2, r3);
        let s3b = b.add(s3, t3);
        b.jump(a4);
        b.switch_to_block(a4);
        let (_, acc3) = b.phi(i, &[(a3, acc2), (in3, s3b)]);
        let oob4 = b.binop(Opcode::Or, InstFlags::NONE, b_cp2, b_rp2);
        b.branch(oob4, exit, in4);
        b.switch_to_block(in4);
        let t4 = b.add(cp2, rp2);
        let r4 = b
            .call(step, &[cp2, rp2, next_k, k1, k2], i, None, None)
            .unwrap();
        let s4 = b.add(acc3, r4);
        let s4b = b.add(s4, t4);
        b.jump(exit);
        b.switch_to_block(exit);
        let (_, acc4) = b.phi(i, &[(a4, acc3), (in4, s4b)]);
        b.ret(&[acc4]);
        if cold_a3 {
            b.set_block_cold(a3, true);
        }
        if region_a3 {
            let reg = b.create_region(RegionId::INVALID, RegionKind::Cold);
            b.set_block_region(a3, reg);
        }
        b.finish();
        let mut module = m.finish();
        module.defined_func_mut(step).unwrap().meta.no_inline = true;
        verify_module(&module).unwrap();
        (module, id, [bb0, a2, a3, a4])
    }

    fn fused_i1_or_count(f: &Function) -> (usize, usize) {
        let uses = value_use_counts(f);
        let (mut total, mut fused) = (0, 0);
        for (bi, _) in f.blocks.iter().enumerate() {
            let bb = BlockId::from_usize(bi);
            for iid in f.block_insts(bb) {
                let inst = f.insts[iid.index()];
                if inst.op == Opcode::Or && f.value_type(inst.result) == Some(TypeId::I1) {
                    total += 1;
                    let ops = f.inst_raw_operands(&inst);
                    let ok = ops.iter().all(|&w| {
                        let v = ValueId::new(w);
                        uses[v.index()] == 1
                            && f.inst_links[f.values[v.index()].def as usize].block == bb
                            && f.insts[f.values[v.index()].def as usize].op == Opcode::ICmp
                    });
                    fused += usize::from(ok);
                }
            }
        }
        (total, fused)
    }

    #[test]
    fn remats_cross_call_icmps_and_shared_offsets_and_survives_o3() {
        let a64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let (before, id, _) = build_dispatch(a64, false, false);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, a64);
        let args = [2, 1, 7, 11, 13].map(InterpValue::i64);
        let after = diff_check_pass(
            &before,
            &SinkColdDefsPass,
            id,
            &args,
            cfg.clone(),
            InterpConfig::default(),
        )
        .unwrap();
        let f_before = before.defined_func(id).unwrap();
        let f_after = after.defined_func(id).unwrap();
        let mut ac = FunctionAnalysisCache::default();
        let p_before = compute_call_liveness(f_before, ac.cfg(f_before), PRESSURE_MIN)
            .unwrap()
            .max_pressure;
        let mut ac2 = FunctionAnalysisCache::default();
        let p_after = compute_call_liveness(f_after, ac2.cfg(f_after), PRESSURE_MIN)
            .unwrap()
            .max_pressure;
        // The second call still needs both bases, next_k, k1, k2, acc1
        // and t2. None is a shared immediate offset or a comparison.
        assert!(
            p_before == 13 && p_after == 7,
            "pressure {p_before} -> {p_after}"
        );
        assert_eq!(fused_i1_or_count(f_after), (4, 4));
        // Unshared `k0 + 1` must remain uncloned.
        let k0 = f_after.params[2];
        let k0_adds = f_after
            .insts
            .iter()
            .enumerate()
            .filter(|&(idx, i)| {
                f_after.inst_links[idx].block.is_valid()
                    && i.op == Opcode::Add
                    && f_after.inst_raw_operands(i).contains(&k0.raw())
            })
            .count();
        assert_eq!(k0_adds, 1);
        // Full -O3 pipeline survival (after final GVN).
        let pipe = OptPipeline::for_level(OptLevel::Aggressive, a64);
        let o3 = diff_check_pipeline(&before, &pipe, id, &args, InterpConfig::default()).unwrap();
        assert_eq!(fused_i1_or_count(o3.defined_func(id).unwrap()), (4, 4));
        // x86-64 (Linux SysV64 and Windows Win64) also rematerialize cross-call comparisons.
        for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
            let x64 = TargetSpec::parse(triple).unwrap();
            let (bx, ix, _) = build_dispatch(x64, false, false);
            let ax = diff_check_pass(
                &bx,
                &SinkColdDefsPass,
                ix,
                &args,
                OptPipelineConfig::for_level(OptLevel::Aggressive, x64),
                InterpConfig::default(),
            )
            .unwrap();
            assert_eq!(fused_i1_or_count(ax.defined_func(ix).unwrap()), (4, 4));
        }
        // Guards: non-native arch (wasm32), cold target, region target.
        let wasm = TargetSpec::parse("wasm32-unknown-unknown").unwrap();
        let (bw, iw, _) = build_dispatch(wasm, false, false);
        let aw = diff_check_pass(
            &bw,
            &SinkColdDefsPass,
            iw,
            &args,
            OptPipelineConfig::for_level(OptLevel::Aggressive, wasm),
            InterpConfig::default(),
        )
        .unwrap();
        assert_eq!(fused_i1_or_count(aw.defined_func(iw).unwrap()), (4, 0));
        for (cold, region) in [(true, false), (false, true)] {
            let (bg, ig, _) = build_dispatch(a64, cold, region);
            let ag = diff_check_pass(
                &bg,
                &SinkColdDefsPass,
                ig,
                &args,
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            assert!(fused_i1_or_count(ag.defined_func(ig).unwrap()).1 < 4);
        }
    }
}
