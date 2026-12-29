//! Flatten a small integer decision tree guarding one additive update.
//! Keep comparisons in path order, so a failed test masks every condition
//! behind it. Bound both exploration and emitted code independently.
use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::{insert_const_int_before, unlink_inst_clean};

type Test = (ValueId, ValueId, u8);
#[derive(Default, Clone)]
struct Path {
    phis: Vec<(ValueId, ValueId)>,
    tests: Vec<Test>,
}

impl Path {
    fn resolve(&self, v: ValueId) -> ValueId {
        self.phis
            .iter()
            .find(|&&(p, _)| p == v)
            .map_or(v, |&(_, x)| x)
    }

    // Three bits denote the possible ordered outcomes (<, =, >).
    // Repeated tests can specialize earlier ones or rule out the path.
    fn constrain(&mut self, (a, b, mask): Test) -> bool {
        if let Some((_, _, old)) = self
            .tests
            .iter_mut()
            .find(|entry| entry.0 == a && entry.1 == b)
        {
            *old &= mask;
            *old != 0
        } else {
            self.tests.push((a, b, mask));
            true
        }
    }
}

struct Region {
    head: BlockId,
    latch: BlockId,
    join: InstId,
    body: FxHashSet<BlockId>,
    acc: ValueId,
    delta: ValueId,
    paths: Vec<Vec<Test>>,
    budget: usize,
}

impl Region {
    fn external(&self, f: &Function, x: ValueId) -> Option<ValueId> {
        let m = f.value_meta(x)?;
        (m.flags.contains(ValueFlags::IS_PARAM)
            || !self.body.contains(&f.inst_links[m.def as usize].block))
        .then_some(x)
    }

    fn test(&self, f: &Function, p: &Path, c: ValueId) -> Option<Test> {
        let op = def(f, c)?;
        if op.op != Opcode::ICmp || op.flags != InstFlags::NONE {
            return None;
        }
        let &[a, b] = f.inst_raw_operands(&op) else {
            return None;
        };
        let a = self.external(f, p.resolve(ValueId::new(a)))?;
        let b = self.external(f, p.resolve(ValueId::new(b)))?;
        use ICmpPred::*;
        let m = match ICmpPred::from_u16(op.aux)? {
            Slt => 1,
            Eq => 2,
            Sle => 3,
            Sgt => 4,
            Ne => 5,
            Sge => 6,
            _ => return None,
        };
        if a.raw() <= b.raw() {
            Some((a, b, m))
        } else {
            Some((b, a, ((m & 1) << 2) | (m & 2) | ((m & 4) >> 2)))
        }
    }

    fn finish(&mut self, f: &Function, from: BlockId, mut path: Path) -> Option<()> {
        let mut v = path.resolve(incoming(f, f.insts[self.join.index()], from)?);
        if v == self.acc {
            return Some(());
        }
        let mut op = def(f, v)?;
        if op.op == Opcode::Select && op.flags == InstFlags::NONE {
            let &[c, x, y] = f.inst_raw_operands(&op) else {
                return None;
            };
            let (a, b, m) = self.test(f, &path, ValueId::new(c))?;
            if path.resolve(ValueId::new(y)) != self.acc {
                return None;
            }
            if !path.constrain((a, b, m)) {
                return Some(());
            }
            v = path.resolve(ValueId::new(x));
            op = def(f, v)?;
        }
        let &[a, b] = f.inst_raw_operands(&op) else {
            return None;
        };
        if op.op != Opcode::Add || op.flags != InstFlags::NONE || ValueId::new(a) != self.acc {
            return None;
        }
        let delta = self.external(f, path.resolve(ValueId::new(b)))?;
        if self.delta.is_valid() && self.delta != delta {
            return None;
        }
        self.delta = delta;
        if path.tests.is_empty() || self.paths.len() >= 3 {
            return None;
        }
        self.paths.push(path.tests);
        Some(())
    }

    fn explore_cond(
        &mut self,
        f: &Function,
        bb: BlockId,
        c: ValueId,
        targets: (BlockId, BlockId),
        mut path: Path,
        depth: u8,
    ) -> Option<()> {
        let (y, n) = targets;
        let resolved = path.resolve(c);
        let op = def(f, resolved)?;
        if op.flags != InstFlags::NONE {
            return None;
        }
        match op.op {
            Opcode::ICmp => {
                let (a, b, m) = self.test(f, &path, resolved)?;
                let mut yes = path.clone();
                if yes.constrain((a, b, m)) {
                    self.explore(f, y, bb, yes)?
                }
                if path.constrain((a, b, 7 ^ m)) {
                    self.explore(f, n, bb, path)?
                }
                Some(())
            }
            Opcode::And if depth > 0 => {
                let &[lhs, rhs] = f.inst_raw_operands(&op) else {
                    return None;
                };
                let (lhs, rhs) = (ValueId::new(lhs), ValueId::new(rhs));
                let (first, second) = if self.test(f, &path, lhs).is_some() {
                    (lhs, rhs)
                } else {
                    (rhs, lhs)
                };
                let (a, b, m) = self.test(f, &path, first)?;
                let mut yes = path.clone();
                if yes.constrain((a, b, m)) {
                    self.explore_cond(f, bb, second, targets, yes, depth - 1)?
                }
                if path.constrain((a, b, 7 ^ m)) {
                    self.explore(f, n, bb, path)?
                }
                Some(())
            }
            Opcode::Or if depth > 0 => {
                let &[lhs, rhs] = f.inst_raw_operands(&op) else {
                    return None;
                };
                let (lhs, rhs) = (ValueId::new(lhs), ValueId::new(rhs));
                let (first, second) = if self.test(f, &path, lhs).is_some() {
                    (lhs, rhs)
                } else {
                    (rhs, lhs)
                };
                let (a, b, m) = self.test(f, &path, first)?;
                let mut yes = path.clone();
                if yes.constrain((a, b, m)) {
                    self.explore(f, y, bb, yes)?
                }
                if path.constrain((a, b, 7 ^ m)) {
                    self.explore_cond(f, bb, second, targets, path, depth - 1)?
                }
                Some(())
            }
            _ => None,
        }
    }

    fn explore(&mut self, f: &Function, bb: BlockId, from: BlockId, mut path: Path) -> Option<()> {
        self.budget = self.budget.checked_sub(1)?;
        if bb == self.latch {
            return self.finish(f, from, path);
        }
        if bb != self.head {
            for id in f.block_insts(bb) {
                let op = f.insts[id.index()];
                if op.op != Opcode::Phi {
                    break;
                }
                let v = path.resolve(incoming(f, op, from)?);
                self.external(f, v)?;
                path.phis.push((op.result, v));
            }
        } else if from.is_valid() {
            return None;
        }
        let term = f.insts[f.blocks[bb.index()].last_inst.index()];
        match (term.op, f.inst_raw_operands(&term)) {
            (Opcode::Jump, &[dst]) => self.explore(f, BlockId::new(dst), bb, path),
            (Opcode::Branch, &[c, y, n]) => self.explore_cond(
                f,
                bb,
                ValueId::new(c),
                (BlockId::new(y), BlockId::new(n)),
                path,
                4,
            ),
            _ => None,
        }
    }
}

fn analyze(f: &Function, g: &CfgInfo, lp: &LoopInfo) -> Option<Region> {
    use Opcode::*;
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    let head = lp.header;
    if head == latch || f.insts[f.blocks[head.index()].last_inst.index()].op != Branch {
        return None;
    }
    let join = f.blocks[latch.index()].first_inst;
    let merge = f.insts[join.index()];
    if merge.op != Phi
        || !matches!(f.value_type(merge.result)?, TypeId::I32 | TypeId::I64)
        || f.block_insts(latch)
            .nth(1)
            .is_some_and(|id| f.insts[id.index()].op == Phi)
    {
        return None;
    }
    let acc = f
        .block_insts(head)
        .map(|id| f.insts[id.index()])
        .take_while(|i| i.op == Phi)
        .find(|&i| incoming(f, i, latch) == Some(merge.result))?
        .result;
    let body: FxHashSet<_> = lp
        .blocks
        .iter()
        .copied()
        .filter(|&b| b != head && b != latch)
        .collect();
    let mut count = 0;
    for &bb in &lp.blocks {
        let b = &f.blocks[bb.index()];
        if b.cold || b.region.is_valid() || bb.index() == 0 {
            return None;
        }
        if bb != head && g.preds(bb).iter().any(|&p| p != head && !body.contains(&p)) {
            return None;
        }
        if bb != latch
            && g.succs(bb)
                .iter()
                .any(|&s| s != latch && !body.contains(&s))
        {
            return None;
        }
        if body.contains(&bb) {
            for id in f.block_insts(bb) {
                count += 1;
                let i = f.insts[id.index()];
                if count > 64
                    || i.flags != InstFlags::NONE
                    || !matches!(i.op, Phi | Add | ICmp | And | Or | Select | Jump | Branch)
                {
                    return None;
                }
            }
        }
    }
    let mut r = Region {
        head,
        latch,
        join,
        body,
        acc,
        delta: ValueId::INVALID,
        paths: vec![],
        budget: 64,
    };
    r.explore(f, head, BlockId::INVALID, Path::default())?;
    if r.paths.is_empty() || r.paths.iter().map(Vec::len).sum::<usize>() > 12 {
        return None;
    }
    // Only the latch phi is allowed to refer to removed definitions.
    for &bb in g.rpo() {
        if r.body.contains(&bb) {
            continue;
        }
        for id in f.block_insts(bb) {
            if id == join {
                continue;
            }
            let mut live = false;
            for_each_inst_value_use(f, &f.insts[id.index()], |v| {
                live |= r.external(f, v).is_none()
            });
            if live {
                return None;
            }
        }
    }
    Some(r)
}

pub(super) fn transform(f: &mut Function, g: &CfgInfo, lp: &LoopInfo) -> bool {
    let Some(r) = analyze(f, g, lp) else {
        return false;
    };
    let pos = f.blocks[r.head.index()].last_inst;
    let bit = TypeId::I1;
    let zero = insert_const_int_before(f, pos, bit, 0);
    let mut active = None;
    for tests in r.paths {
        let mut all = None;
        for (x, y, m) in tests.into_iter().rev() {
            use ICmpPred::*;
            let pred = match m {
                1 => Slt,
                2 => Eq,
                3 => Sle,
                4 => Sgt,
                5 => Ne,
                6 => Sge,
                _ => unreachable!(),
            };
            let cmp = before(f, pos, Opcode::ICmp, bit, &[x.raw(), y.raw()], pred as u16);
            all = Some(match all {
                None => cmp,
                Some(rest) => before(
                    f,
                    pos,
                    Opcode::Select,
                    bit,
                    &[cmp.raw(), ValueId::raw(rest), zero.raw()],
                    0,
                ),
            });
        }
        let pass = all.unwrap();
        active = Some(match active {
            None => pass,
            Some(other) => before(
                f,
                pos,
                Opcode::Or,
                bit,
                &[pass.raw(), ValueId::raw(other)],
                0,
            ),
        });
    }
    let ty = f.value_type(r.acc).unwrap();
    let added = before(f, pos, Opcode::Add, ty, &[r.acc.raw(), r.delta.raw()], 0);
    let next = before(
        f,
        pos,
        Opcode::Select,
        ty,
        &[active.unwrap().raw(), added.raw(), r.acc.raw()],
        0,
    );
    let ops = f.push_operands(&[r.head.raw(), next.raw()]);
    let phi = &mut f.insts[r.join.index()];
    (phi.ops_start, phi.ops_len) = ops;
    let ops = f.push_operands(&[r.latch.raw()]);
    let term = &mut f.insts[pos.index()];
    term.op = Opcode::Jump;
    (term.ops_start, term.ops_len) = ops;
    for bb in r.body.iter().copied() {
        for id in f.block_insts(bb).collect::<Vec<_>>() {
            unlink_inst_clean(f, id)
        }
        let mut b = wz_ir::FunctionBuilder::new(f);
        b.switch_to_block(bb);
        b.unreachable();
    }
    f.branch_weights
        .retain(|&(b, _, _)| b != r.head && !r.body.contains(&b));
    true
}

#[cfg(test)]
#[path = "predicate_tests.rs"]
mod tests;
