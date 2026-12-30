//! Pack two adjacent differences and their squares. The final two-lane
//! addition has precisely the original operand order. Sink both reads
//! past the original guards only along a path with no memory clobber.
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{batch_unlink_insts_clean, const_int_of, value_use_counts};

#[path = "distance/nearest.rs"]
pub(super) mod nearest;
#[path = "distance/scan.rs"]
pub(super) mod scan;
#[path = "distance/scan_strided.rs"]
pub(super) mod scan_strided;
#[path = "distance/update.rs"]
mod update;

const V: TypeId = TypeId::V128_F64;

fn binary(f: &Function, i: Inst, op: Opcode) -> Option<(ValueId, ValueId)> {
    let &[x, y] = f.inst_raw_operands(&i) else {
        return None;
    };
    (i.op == op && i.flags == InstFlags::NONE).then_some((ValueId::new(x), ValueId::new(y)))
}

fn addresses(f: &Function, lo: ValueId, hi: ValueId) -> Option<ValueId> {
    let field = |v| {
        let i = def(f, v)?;
        if i.op != Opcode::Load || i.flags != InstFlags::NONE {
            return None;
        }
        let &[raw, 8] = f.inst_raw_operands(&i) else {
            return None;
        };
        let ptr = ValueId::new(raw);
        let (base, idx, 3) = fields::parts(f, def(f, ptr)?)? else {
            return None;
        };
        Some((ptr, base, idx))
    };
    let (first, base, x) = field(lo)?;
    let (_, other, y) = field(hi)?;
    let (a, b) = binary(f, def(f, y)?, Opcode::Add)?;
    if base != other || a != x || const_int_of(f, b)?.0 != 1 {
        return None;
    }
    // An even low index leaves room for the next field in the same
    // 16-byte pair, including at the signed offset boundary.
    let (_, amount) = binary(f, def(f, x)?, Opcode::Shl)?;
    if !(1..64).contains(&const_int_of(f, amount)?.0) {
        return None;
    }
    Some(first)
}

fn clean_path(f: &Function, cfg: &CfgInfo, site: InstId, loads: &[ValueId]) -> bool {
    let mut id = site;
    let mut found = 0u8;
    for _ in 0..48 {
        let l = f.inst_links[id.index()];
        if l.prev.is_valid() {
            id = l.prev
        } else {
            let &[pred] = cfg.preds(l.block) else {
                return false;
            };
            id = f.blocks[pred.index()].last_inst;
            if !id.is_valid() {
                return false;
            }
        }
        let i = f.insts[id.index()];
        if i.flags != InstFlags::NONE {
            return false;
        }
        match i.op {
            Opcode::Load if loads.contains(&i.result) => {
                for (lane, &v) in loads.iter().enumerate() {
                    if v == i.result {
                        found |= 1 << lane;
                    }
                }
                if found == (1 << loads.len()) - 1 {
                    return true;
                }
            }
            Opcode::Load
            | Opcode::Jump
            | Opcode::Branch
            | Opcode::ICmp
            | Opcode::Add
            | Opcode::Shl
            | Opcode::PtrOffset
            | Opcode::FSub
            | Opcode::FMul
            | Opcode::ConstInt
            | Opcode::ConstZero => {}
            _ => return false,
        }
    }
    false
}

struct Pair {
    site: InstId,
    bases: [ValueId; 2],
    first_load: InstId,
    dead: [ValueId; 8],
}
fn recognize(f: &Function, cfg: &CfgInfo, site: InstId) -> Option<Pair> {
    let i = f.insts[site.index()];
    if i.op != Opcode::FAdd || f.value_type(i.result) != Some(TypeId::F64) {
        return None;
    }
    let (x, y) = binary(f, i, Opcode::FAdd)?;
    let term = |v| {
        let (s, t) = binary(f, def(f, v)?, Opcode::FMul)?;
        if s != t {
            return None;
        }
        let (a, b) = binary(f, def(f, s)?, Opcode::FSub)?;
        Some((s, a, b))
    };
    let (s, a, b) = term(x)?;
    let (t, c, d) = term(y)?;
    let bases = [addresses(f, a, c)?, addresses(f, b, d)?];
    // The reference pair may have been hoisted out of the scan by
    // LICM. Widen two consecutive reads at the original site so the
    // reference remains invariant, even if a later store aliases it.
    let first = InstId::new(f.value_meta(a)?.def);
    let second = InstId::new(f.value_meta(c)?.def);
    let first_load =
        if f.inst_links[first.index()].next == second && clean_path(f, cfg, site, &[b, d]) {
            first
        } else if clean_path(f, cfg, site, &[a, b, c, d]) {
            site
        } else {
            return None;
        };
    Some(Pair {
        site,
        bases,
        first_load,
        dead: [x, y, s, t, a, b, c, d],
    })
}

pub(super) fn pack(
    f: &mut Function,
    cfg: &CfgInfo,
    blocks: &[BlockId],
    counts: &mut Option<Vec<u32>>,
) -> bool {
    let mut plans = Vec::new();
    for &bb in blocks {
        for id in f.block_insts(bb) {
            if let Some(p) = recognize(f, cfg, id) {
                let uses = counts.get_or_insert_with(|| value_use_counts(f));
                if p.dead
                    .iter()
                    .zip([1, 1, 2, 2, 1, 1, 1, 1])
                    .all(|(v, n)| uses.get(v.index()) == Some(&n))
                {
                    plans.push((p, None));
                } else if let Some(u) = update::analyze(f, cfg, &p, uses) {
                    plans.push((p, Some(u)));
                }
            }
        }
    }
    if plans.is_empty() {
        return false;
    }
    let mut remove = Vec::new();
    for (p, update) in plans {
        let a = before(f, p.first_load, Opcode::Load, V, &[p.bases[0].raw(), 8], 0);
        let b = before(f, p.site, Opcode::Load, V, &[p.bases[1].raw(), 8], 0);
        let delta = before(f, p.site, Opcode::FSub, V, &[a.raw(), b.raw()], 0);
        let sq = before(f, p.site, Opcode::FMul, V, &[delta.raw(), delta.raw()], 0);
        let (ops_start, ops_len) = f.push_operands(&[sq.raw()]);
        let i = &mut f.insts[p.site.index()];
        i.op = Opcode::VecReduceAdd;
        i.ops_start = ops_start;
        i.ops_len = ops_len;
        i.aux = 0;
        if let Some(u) = update {
            u.emit(f, [a, b], delta, &mut remove);
        }
        remove.extend(p.dead.map(|v| InstId::new(f.values[v.index()].def)));
    }
    batch_unlink_insts_clean(f, &remove);
    true
}

// An interleaved record scan with a zero-based index used only for
// 3*i and the unit step can count in fields instead of records.
pub(super) fn stride_three(
    f: &mut Function,
    lp: &LoopInfo,
    uses: &mut Option<Vec<u32>>,
) -> Option<()> {
    use crate::passes::util::{insert_const_int_before, replace_use_in_inst};
    use Opcode::*;
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    let br = f.insts[f.blocks[latch.index()].last_inst.index()];
    let &[cond, yes, no] = f.inst_raw_operands(&br) else {
        return None;
    };
    if br.op != Branch || yes != lp.header.raw() || lp.blocks.contains(&BlockId::new(no)) {
        return None;
    }
    let test = ValueId::new(cond);
    let cmp = def(f, test)?;
    let (next, bound) = binary(f, cmp, ICmp)?;
    let (n @ 64..=268_435_456, 64) = const_int_of(f, bound)? else {
        return None;
    };
    let (iv, one) = binary_args(f, next, Add)?;
    let phi = def(f, iv)?;
    if cmp.aux != ICmpPred::Slt as u16
        || phi.op != Phi
        || phi.ops_len != 4
        || f.inst_links[f.value_meta(iv)?.def as usize].block != lp.header
        || incoming(f, phi, latch)? != next
        || const_int_of(f, incoming(f, phi, lp.preheader?)?)? != (0, 64)
        || const_int_of(f, one)? != (1, 64)
    {
        return None;
    }
    let (scaled, shift) = f.block_insts(lp.header).find_map(|id| {
        let i = f.insts[id.index()];
        if !matches!(i.op, Mul | Add) {
            return None;
        }
        let (a, b) = binary(f, i, i.op)?;
        let x = if a == iv {
            b
        } else if b == iv {
            a
        } else {
            return None;
        };
        if i.op == Mul {
            return (const_int_of(f, x)? == (3, 64)).then_some((i.result, None));
        }
        let (v, k) = binary_args(f, x, Shl)?;
        (v == iv && const_int_of(f, k)? == (1, 64)).then_some((i.result, Some(x)))
    })?;
    let uses = uses.get_or_insert_with(|| value_use_counts(f));
    if uses[iv.index()] != 2 + u32::from(shift.is_some())
        || shift.is_some_and(|v| uses[v.index()] != 1)
        || uses[next.index()] != 2
        || uses[scaled.index()] < 2
    {
        return None;
    }
    let inc = InstId::new(f.value_meta(next)?.def);
    let check = InstId::new(f.value_meta(test)?.def);
    let three = insert_const_int_before(f, inc, TypeId::I64, 3);
    let end = insert_const_int_before(f, check, TypeId::I64, 3 * n);
    replace_use_in_inst(f, inc, one, three);
    replace_use_in_inst(f, check, bound, end);
    let mut map = FxHashMap::default();
    map.insert(scaled, iv);
    batch_replace_uses(f, &map);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::diff_check_module;
    use wz_ir::{
        CallingConv, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, verify_module,
    };

    #[test]
    fn adjacent_pairs_keep_guards_and_decline_an_intervening_write() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let i = TypeId::I64;
        let real = TypeId::F64;
        for (gap, write, enabled) in [(1, false, true), (2, false, false), (1, true, false)] {
            let mut m = ModuleBuilder::new(target);
            let id = m.declare_function("squares", vec![i, i, i], vec![i], CallingConv::C);
            let mut b = m.build_function(id);
            let [pre, hi, early] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(pre);
            let slot = b.create_slot(64, 8);
            let ptr = b.addr_of_slot(slot);
            for (idx, x) in [0.25, -1e50, -0.0, 1.5, 1e-30, 9.0, 42.125, -17.25]
                .into_iter()
                .enumerate()
            {
                let off = b.const_int(i, (idx * 8) as u128);
                let p = b.ptr_offset(ptr, off);
                let v = b.const_f64(x);
                b.store(p, v, 8);
            }
            let one = b.const_int(i, 1);
            let stride = b.const_int(i, 3);
            let skip = b.const_int(i, gap);
            let lo = [0, 1].map(|arg| b.binop(Opcode::Shl, InstFlags::NONE, b.param(arg), one));
            let addr = lo.map(|x| {
                let off = b.binop(Opcode::Shl, InstFlags::NONE, x, stride);
                b.ptr_offset(ptr, off)
            });
            let a = b.load(addr[0], real, 8);
            let c = b.load(addr[1], real, 8);
            let x = b.binop(Opcode::FSub, InstFlags::NONE, a, c);
            let xx = b.binop(Opcode::FMul, InstFlags::NONE, x, x);
            if write {
                b.store(addr[0], xx, 8);
            }
            let ok = b.icmp(ICmpPred::Eq, b.param(2), one);
            b.branch(ok, hi, early);
            b.switch_to_block(early);
            b.ret(&[one]);
            b.switch_to_block(hi);
            let [a, c] = lo.map(|v| {
                let idx = b.add(v, skip);
                let off = b.binop(Opcode::Shl, InstFlags::NONE, idx, stride);
                let p = b.ptr_offset(ptr, off);
                b.load(p, real, 8)
            });
            let y = b.binop(Opcode::FSub, InstFlags::NONE, a, c);
            let yy = b.binop(Opcode::FMul, InstFlags::NONE, y, y);
            let sum = b.binop(Opcode::FAdd, InstFlags::NONE, xx, yy);
            let bits = b.cast(Opcode::Bitcast, sum, i);
            b.ret(&[bits]);
            b.finish();
            let before = m.finish();
            let mut after = before.clone();
            let f = after.defined_func_mut(id).unwrap();
            let cfg = CfgInfo::compute(f);
            assert_eq!(pack(f, &cfg, &[pre, hi], &mut None), enabled);
            verify_module(&after).unwrap();
            for a in 0..3 {
                for c in 0..3 {
                    for flag in [0, 1] {
                        let args = [a, c, flag].map(InterpValue::i64);
                        diff_check_module(&before, &after, id, &args, InterpConfig::default())
                            .unwrap();
                    }
                }
            }
        }
    }
}
