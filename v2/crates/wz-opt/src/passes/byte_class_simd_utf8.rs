//! ASCII prefix of a top- or bottom-tested UTF-8 scanner. Prove one complete outer
//! iteration for each candidate byte. The decoder, inner retries and all
//! unproved paths stay in the original loop.

use super::*;

pub(super) const MAX_BLOCKS: usize = 48;
const MAX_STEPS: usize = 80;

type HeaderPhi = (InstId, ValueId, ValueId);

// Cheap filter before running the interpreter. The actual comparison and
// branch direction are evaluated again, so this isn't a proof of acceptance.
fn ascii_gate(f: &Function, body: BlockId) -> Option<ValueId> {
    let term = f.insts.get(f.blocks[body.index()].last_inst.index())?;
    if term.op != Opcode::Branch {
        return None;
    }
    let cmp = def_inst(f, ValueId::new(*f.inst_raw_operands(term).first()?))?;
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let [x, y] = *f.inst_raw_operands(&cmp) else {
        return None;
    };
    let (x, y) = (ValueId::new(x), ValueId::new(y));
    let (mut byte, (c, w), swapped) = if let Some(k) = const_int_of(f, y) {
        (x, k, false)
    } else {
        (y, const_int_of(f, x)?, true)
    };
    let pred = ICmpPred::from_u16(cmp.aux)?;
    let mut load = def_inst(f, byte)?;
    let signed_byte = w == 8 || load.op == Opcode::SExt;
    use wz_ir::ICmpPred::*;
    match (swapped, pred, mask_bits(c, w)) {
        (false, Ult | Uge, 128) | (true, Ugt | Ule, 128)
        | (false, Ule | Ugt, 127) | (true, Uge | Ult, 127) => {}
        (false, Slt | Sge, 0) | (true, Sgt | Sle, 0) if signed_byte => {}
        (false, Sle | Sgt, k) | (true, Sge | Slt, k)
            if signed_byte && k == mask_bits(u128::MAX, w) => {}
        _ => return None,
    }
    if matches!(load.op, Opcode::ZExt | Opcode::SExt) {
        byte = ValueId::new(*f.inst_raw_operands(&load).first()?);
        load = def_inst(f, byte)?;
    }
    (load.op == Opcode::Load
        && f.value_type(byte) == Some(TypeId::I8)
        && !load.flags.contains(InstFlags::VOLATILE)
        && f.inst_links[f.value_meta(byte)?.def as usize].block == body)
        .then_some(byte)
}

struct Scan<'a> {
    f: &'a Function,
    module: Option<&'a Module>,
    blocks: FxHashSet<BlockId>,
    hdr: BlockId,
    bound_bb: BlockId,
    body: BlockId,
    latch: BlockId,
    cursor: ValueId,
    lookahead: Option<ValueId>,
    byte: ValueId,
    phis: Vec<HeaderPhi>,
}

// Missing values are unknown. Only a concrete scalar can select a successor.
// Keep header-relative expressions separate from the scalar evaluator's memo.
#[derive(Default)]
struct Trace {
    ints: FxHashMap<ValueId, (u128, u8)>,
    ivs: FxHashMap<ValueId, (ValueId, AuxIvKind)>,
    updates: Vec<AuxIvKind>,
}

impl Trace {
    fn int(&self, f: &Function, v: ValueId) -> Option<(u128, u8)> {
        self.ints.get(&v).copied().or_else(|| {
            let (x, w) = const_int_of(f, v)?;
            Some((mask_bits(x, w), w))
        })
    }

    fn forward(&mut self, f: &Function, dst: ValueId, src: ValueId) {
        if let Some(&iv) = self.ivs.get(&src) {
            self.ivs.insert(dst, iv);
        } else if let Some(v) = self.int(f, src) {
            self.ints.insert(dst, v);
        }
    }

    fn step_iv(&mut self, f: &Function, inst: &Inst) -> bool {
        let dst = inst.result;
        for &raw in f.inst_raw_operands(inst).iter().take(2) {
            let src = ValueId::new(raw);
            let Some(&(origin, AuxIvKind::Invariant)) = self.ivs.get(&src) else {
                continue;
            };
            let kind = match f.value_type(src) {
                Some(TypeId::PTR) if match_step_ptr_1(f, dst, src) => AuxIvKind::PtrAddOne,
                // char::len_utf8 may arrive via a Phi or Select. Require a
                // concrete unit increment on this specific byte's trace.
                Some(TypeId::I32 | TypeId::I64) if inst.op == Opcode::Add
                    && f.inst_raw_operands(inst).iter().any(|&op| {
                        self.int(f, ValueId::new(op)).is_some_and(|(n, _)| n == 1)
                    }) =>
                {
                    AuxIvKind::AddOne
                }
                Some(TypeId::I32 | TypeId::I64) if match_step_int(f, dst, src, 1) => {
                    AuxIvKind::AddOne
                }
                Some(TypeId::I32 | TypeId::I64) if match_step_int(f, dst, src, -1) => {
                    AuxIvKind::SubOne
                }
                _ => continue,
            };
            self.ivs.insert(dst, (origin, kind));
            return true;
        }
        false
    }

    fn value(&mut self, s: &Scan<'_>, inst: &Inst, pred: BlockId, b: u8) -> Option<()> {
        let f = s.f;
        let dst = inst.result;
        if !dst.is_valid() || f.value_type(dst)?.is_vec() {
            return None;
        }
        if matches!(inst.op, Opcode::ConstInt | Opcode::ConstZero) {
            return Some(());
        }
        let ops = f.inst_raw_operands(inst);
        match inst.op {
            Opcode::Phi => {
                // No block can be visited twice. On first entry even an
                // inner-loop Phi must take its actual predecessor's value.
                let pair = ops.as_chunks::<2>().0.iter().find(|p| p[0] == pred.raw())?;
                self.forward(f, dst, ValueId::new(pair[1]));
            }
            Opcode::Select => {
                let [cond, yes, no] = *ops else { return None };
                let (c, _) = self.int(f, ValueId::new(cond))?;
                self.forward(f, dst, ValueId::new(if c & 1 != 0 { yes } else { no }));
            }
            Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) => {
                let ptr = ValueId::new(*ops.first()?);
                let val = if dst == s.byte {
                    if self.ivs.get(&ptr) != Some(&(s.cursor, AuxIvKind::Invariant)) {
                        return None;
                    }
                    (u128::from(b), 8)
                } else {
                    // Validate even unused loads, including the concrete index.
                    let w = f.value_type(dst)?.int_bits()?;
                    rodata::eval_rodata_int(f, s.module, ptr, w, |idx| self.int(f, idx))?
                };
                self.ints.insert(dst, val);
            }
            Opcode::PtrOffset => {
                // A table address may be unknown. Its load must still pass
                // eval_rodata_int, which checks the immutable object and range.
                self.step_iv(f, inst);
            }
            Opcode::And | Opcode::Or if f.value_type(dst) == Some(TypeId::I1) => {
                // A byte can rule out a stop regardless of the parser flags,
                // or leave a sticky flag unchanged (e.g. flag | false).
                let [a, b] = *ops else { return None };
                for (x, y) in [(a, b), (b, a)] {
                    if let Some((bit, 1)) = self.int(f, ValueId::new(x)) {
                        let keep_x = bit == u128::from(inst.op == Opcode::Or);
                        self.forward(f, dst, ValueId::new(if keep_x { x } else { y }));
                        break;
                    }
                }
            }
            Opcode::Add | Opcode::Sub if self.step_iv(f, inst) => {}
            Opcode::ZExt | Opcode::SExt | Opcode::Trunc | Opcode::Not | Opcode::Neg
            | Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::And | Opcode::Or
            | Opcode::Xor | Opcode::ICmp | Opcode::Shl | Opcode::LShr | Opcode::AShr => {
                // Only fold operands already proved on this trace or literal
                // constants. Never recurse into an unvisited arm of a merge.
                if ops.iter().all(|&v| self.int(f, ValueId::new(v)).is_some()) {
                    eval_scalar(f, s.module, dst, s.byte, b, &mut self.ints, 0)?;
                } else if matches!(inst.op, Opcode::Shl | Opcode::LShr | Opcode::AShr) {
                    return None;
                }
            }
            _ => return None,
        }
        Some(())
    }

    fn run(&mut self, s: &Scan<'_>, b: u8) -> Option<usize> {
        self.ints.clear();
        self.ivs.clear();
        self.updates.clear();
        for &(_, v, _) in &s.phis {
            let iv = if Some(v) == s.lookahead {
                (s.cursor, AuxIvKind::PtrAddOne)
            } else {
                (v, AuxIvKind::Invariant)
            };
            self.ivs.insert(v, iv);
        }

        let f = s.f;
        let mut seen = [false; MAX_SCAN_BLOCKS];
        let mut steps = 0;
        let (mut pred, mut bb) = (BlockId::INVALID, s.hdr);
        loop {
            if !s.blocks.contains(&bb) || seen[bb.index()] {
                return None;
            }
            seen[bb.index()] = true;
            let mut next = None;
            for iid in f.block_insts(bb) {
                steps += 1;
                if steps > MAX_STEPS {
                    return None;
                }
                let inst = &f.insts[iid.index()];
                let target = match inst.op {
                    Opcode::Phi if bb == s.hdr => continue,
                    // Only skip the matched range check. In a rotated loop the
                    // header branch is the ASCII gate and must be evaluated.
                    Opcode::Branch if bb == s.bound_bb => s.body,
                    Opcode::Jump => BlockId::new(*f.inst_raw_operands(inst).first()?),
                    Opcode::Branch => {
                        let [cond, yes, no] = *f.inst_raw_operands(inst) else { return None };
                        let (c, _) = self.int(f, ValueId::new(cond))?;
                        BlockId::new(if c & 1 != 0 { yes } else { no })
                    }
                    Opcode::Switch => {
                        let [key, default, ..] = *f.inst_raw_operands(inst) else { return None };
                        let (k, w) = self.int(f, ValueId::new(key))?;
                        let cases = &f.aux_switches.get(inst.aux as usize)?.cases;
                        if cases.len() > 256 {
                            return None;
                        }
                        cases.iter().find(|&&(v, _)| mask_bits(v, w) == k)
                            .map_or(BlockId::new(default), |&(_, dest)| dest)
                    }
                    _ => {
                        self.value(s, inst, pred, b)?;
                        continue;
                    }
                };
                next = Some(target);
                break;
            }
            pred = bb;
            bb = next?;
            if bb == s.hdr {
                break;
            }
        }

        if pred != s.latch || !self.ints.contains_key(&s.byte) {
            return None;
        }
        for &(_, phi, incoming) in &s.phis {
            // The incoming pointer is next + 1 on every latch edge. Once
            // the cursor step is proved below, this also advances by one.
            if Some(phi) == s.lookahead {
                self.updates.push(AuxIvKind::PtrAddOne);
                continue;
            }
            let &(origin, mut kind) = self.ivs.get(&incoming)?;
            if origin != phi {
                return None;
            }
            if phi == s.cursor {
                if kind != AuxIvKind::PtrAddOne {
                    return None;
                }
            } else {
                if kind == AuxIvKind::Invariant && incoming != phi {
                    kind = AuxIvKind::CondInvariant;
                }
                self.updates.push(kind);
            }
        }
        Some(steps)
    }
}

pub(super) fn match_loop(
    f: &Function,
    module: Option<&Module>,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
) -> Option<ByteClassLoop> {
    let hdr = lp.header;
    let [latch] = *lp.latches.as_slice() else { return None };
    if !(2..=MAX_BLOCKS).contains(&lp.blocks.len())
        || hdr.index() == 0
        || hdr == latch
        || f.blocks.len() > MAX_SCAN_BLOCKS
    {
        return None;
    }
    let guard = f.insts.get(f.blocks[hdr.index()].last_inst.index())?;
    if guard.op != Opcode::Branch {
        return None;
    }
    let blocks: FxHashSet<_> = lp.blocks.iter().copied().collect();
    let preds = cfg.preds(hdr);
    if preds.len() < 2 || !preds.contains(&latch) {
        return None;
    }
    let outside_preds: Vec<_> = preds.iter().copied().filter(|&p| p != latch).collect();
    for &p in &outside_preds {
        let term = f.insts.get(f.blocks[p.index()].last_inst.index())?;
        if blocks.contains(&p)
            || !matches!(term.op, Opcode::Jump | Opcode::Branch | Opcode::Switch)
        {
            return None;
        }
    }

    let header_byte = ascii_gate(f, hdr);
    let is_top_tested = header_byte.is_none();
    let bound_bb = if is_top_tested { hdr } else { latch };
    let mut phis = Vec::new();
    let mut cursor = None;
    for iid in f.block_insts(hdr) {
        let inst = &f.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        if phis.len() >= MAX_STEPS || f.value_type(inst.result)?.is_vec() {
            return None;
        }
        let incs = f.phi_incomings(inst);
        if incs.len() != preds.len()
            || outside_preds.iter().any(|p| !incs.iter().any(|i| i.0 == *p))
        {
            return None;
        }
        let &(_, incoming) = incs.iter().find(|i| i.0 == latch)?;
        let phi = inst.result;
        let tested = if is_top_tested { phi } else { incoming };
        if f.value_type(phi) == Some(TypeId::PTR)
            && let Some((end, body, _)) = match_bound_branch(
                f, dom, hdr, bound_bb, tested, TypeId::PTR, &blocks,
                (!is_top_tested).then_some(hdr),
            )
        {
            cursor = Some((iid, phi, incoming, end, body));
        }
        phis.push((iid, phi, incoming));
    }
    let (ptr_phi_iid, ptr_phi, ptr_next, end_ptr, body) = cursor?;
    let byte = header_byte.or_else(|| ascii_gate(f, body))?;

    // Prove q == p + 1 separately on each entry and on the backedge.
    // Matching only the initializer would be unsound after a scalar peel.
    let lookahead = phis.iter().find_map(|&(iid, phi, incoming)| {
        if iid == ptr_phi_iid || !match_step_ptr_1(f, incoming, ptr_next) {
            return None;
        }
        let bases: FxHashMap<_, _> =
            f.phi_incomings(&f.insts[ptr_phi_iid.index()]).into_iter().collect();
        f.phi_incomings(&f.insts[iid.index()]).into_iter()
            .all(|(pred, v)| bases.get(&pred).is_some_and(|&p| match_step_ptr_1(f, v, p)))
            .then_some(phi)
    });
    let scan = Scan {
        f, module, blocks, hdr, bound_bb, body, latch, cursor: ptr_phi, lookahead, byte, phis,
    };

    // Group by the entire update, so an exceptional first byte can't select
    // a rare signature. A u128 is both the set of bytes and a stable tie-break.
    let mut groups: FxHashMap<Vec<AuxIvKind>, u128> = FxHashMap::default();
    let mut trace = Trace::default();
    let mut scalar_insts = 0;
    for b in 0u8..128 {
        if let Some(steps) = trace.run(&scan, b) {
            scalar_insts = scalar_insts.max(steps);
            let bit = 1u128 << b;
            if let Some(set) = groups.get_mut(&trace.updates) {
                *set |= bit;
            } else {
                groups.insert(trace.updates.clone(), bit);
            }
        }
    }
    let (updates, set) = groups.into_iter().max_by_key(|&(_, set)| (set.count_ones(), set))?;
    if !(32..128).contains(&set.count_ones()) {
        return None;
    }
    let accept = std::array::from_fn(|i| i < 128 && (set >> i) & 1 != 0);
    let plan = build_ascii_plan(&accept)?;
    let aux_ivs = scan.phis.into_iter()
        .filter(|&(_, phi, _)| phi != ptr_phi)
        .zip(updates)
        .map(|((iid, phi, incoming), kind)| (iid, phi, incoming, kind))
        .collect();

    Some(ByteClassLoop {
        hdr,
        latch,
        is_top_tested,
        // A hit might mean a retry, a callback or a multibyte character.
        // Without short_eof the rotated paths leave at least one byte
        // for the scalar header even on an exact vector multiple.
        short_hit: None,
        short_eof: None,
        byte_val: byte,
        outside_preds,
        cursor: CursorIv::Ptr { ptr_phi_iid, ptr_phi, ptr_next, end_ptr },
        aux_ivs,
        plan,
        scalar_insts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::SwarToSimdPass;
    use crate::pipeline::OptPipeline;
    use wz_ir::{
        CallingConv, FuncId, FunctionBuilder, InterpConfig, InterpStatus, InterpValue, Interpreter,
        ModuleBuilder, verify_module,
    };
    use wz_target::TargetSpec;

    fn continuation(b: &mut FunctionBuilder<'_>, acc: ValueId, p: ValueId) -> ValueId {
        let byte = b.load(p, TypeId::I8, 1);
        let x = b.cast(Opcode::ZExt, byte, TypeId::I32);
        let mask = b.const_int(TypeId::I32, 63);
        let low = b.binop(Opcode::And, InstFlags::NONE, x, mask);
        let six = b.const_int(TypeId::I32, 6);
        let high = b.binop(Opcode::Shl, InstFlags::NONE, acc, six);
        b.binop(Opcode::Or, InstFlags::NONE, high, low)
    }

    fn bit_test(
        b: &mut FunctionBuilder<'_>, x: ValueId, mask: ValueId, bits: u128, limit: u128,
    ) -> ValueId {
        let word = b.const_int(TypeId::I32, bits);
        let last = b.const_int(TypeId::I32, limit);
        let in_range = b.icmp(ICmpPred::Ule, x, last);
        let shift = b.binop(Opcode::And, InstFlags::NONE, x, mask);
        let shifted = b.binop(Opcode::LShr, InstFlags::NONE, word, shift);
        let hit = b.cast(Opcode::Trunc, shifted, TypeId::I1);
        b.binop(Opcode::And, InstFlags::NONE, in_range, hit)
    }

    fn scanner(write_ascii: bool) -> (Module, FuncId) {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function(
            "authority",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(fid);
        let (base, len, special, out) = (b.param(0), b.param(1), b.param(2), b.param(3));
        let [entry, hdr, inner, ascii, two, three, four, merge, skip, stop, at, record,
            slash, check, latch, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let end = b.ptr_offset(base, len);
        let zero = b.const_int(TypeId::I64, 0);
        let one = b.const_int(TypeId::I64, 1);
        let high = b.const_int(TypeId::I8, 128);
        let m5 = b.const_int(TypeId::I32, 31);
        let hash = b.const_int(TypeId::I32, 35);
        let user = b.const_int(TypeId::I32, 64);
        let backslash = b.const_int(TypeId::I32, 92);
        b.jump(hdr);

        b.switch_to_block(hdr);
        let (pp, p) = b.phi(TypeId::PTR, &[(entry, base)]);
        let (cp, count) = b.phi(TypeId::I64, &[(entry, zero)]);
        let (up, username) = b.phi(TypeId::I64, &[(entry, zero)]);
        let eof = b.icmp(ICmpPred::Eq, p, end);
        b.branch(eof, exit, inner);

        b.switch_to_block(inner);
        let (ip, cur) = b.phi(TypeId::PTR, &[(hdr, p)]);
        let byte = b.load(cur, TypeId::I8, 1);
        let p1 = b.ptr_offset(cur, one);
        let simple = b.icmp(ICmpPred::Ult, byte, high);
        b.branch(simple, ascii, two);

        b.switch_to_block(ascii);
        if write_ascii {
            b.store(out, byte, 1);
        }
        let scalar = b.cast(Opcode::ZExt, byte, TypeId::I32);
        b.jump(merge);

        // Valid UTF-8 input, as for str::Chars. Remove the extra prefix
        // bit from the running value before each additional continuation.
        b.switch_to_block(two);
        let lead = b.cast(Opcode::ZExt, byte, TypeId::I32);
        let first = b.binop(Opcode::And, InstFlags::NONE, lead, m5);
        let ch2 = continuation(&mut b, first, p1);
        let p2 = b.ptr_offset(p1, one);
        let e0 = b.const_int(TypeId::I8, 0xe0);
        let done2 = b.icmp(ICmpPred::Ult, byte, e0);
        b.branch(done2, merge, three);

        b.switch_to_block(three);
        let m10 = b.const_int(TypeId::I32, 0x3ff);
        let partial = b.binop(Opcode::And, InstFlags::NONE, ch2, m10);
        let ch3 = continuation(&mut b, partial, p2);
        let p3 = b.ptr_offset(p2, one);
        let f0 = b.const_int(TypeId::I8, 0xf0);
        let done3 = b.icmp(ICmpPred::Ult, byte, f0);
        b.branch(done3, merge, four);

        b.switch_to_block(four);
        let m15 = b.const_int(TypeId::I32, 0x7fff);
        let partial = b.binop(Opcode::And, InstFlags::NONE, ch3, m15);
        let ch4 = continuation(&mut b, partial, p3);
        let p4 = b.ptr_offset(p3, one);
        b.jump(merge);

        b.switch_to_block(merge);
        let (_, next) = b.phi(TypeId::PTR, &[(ascii, p1), (two, p2), (three, p3), (four, p4)]);
        let (_, ch) = b.phi(TypeId::I32, &[(ascii, scalar), (two, ch2), (three, ch3), (four, ch4)]);
        let whitespace = bit_test(&mut b, ch, m5, 0x2600, 13);
        b.branch(whitespace, skip, stop);

        b.switch_to_block(skip);
        b.add_phi_incoming(ip, skip, next);
        let more = b.icmp(ICmpPred::Ne, next, end);
        b.branch(more, inner, exit);

        b.switch_to_block(stop);
        let offset = b.binop(Opcode::Sub, InstFlags::NONE, ch, hash);
        let delim = bit_test(&mut b, offset, m5, 0x1000_1001, 28);
        b.branch(delim, exit, at);

        b.switch_to_block(at);
        let is_at = b.icmp(ICmpPred::Eq, ch, user);
        b.branch(is_at, record, slash);

        b.switch_to_block(record);
        b.store(out, byte, 1);
        let position = b.add(count, one);
        b.jump(latch);

        b.switch_to_block(slash);
        let is_slash = b.icmp(ICmpPred::Eq, ch, backslash);
        b.branch(is_slash, check, latch);

        b.switch_to_block(check);
        let break_here = b.icmp(ICmpPred::Ne, special, zero);
        b.branch(break_here, exit, latch);

        b.switch_to_block(latch);
        let (_, saved) =
            b.phi(TypeId::I64, &[(record, position), (slash, username), (check, username)]);
        let inc = b.add(count, one);
        b.add_phi_incoming(pp, latch, next);
        b.add_phi_incoming(cp, latch, inc);
        b.add_phi_incoming(up, latch, saved);
        b.jump(hdr);

        b.switch_to_block(exit);
        let shift = b.const_int(TypeId::I64, 32);
        let tag = b.binop(Opcode::Shl, InstFlags::NONE, username, shift);
        let packed = b.binop(Opcode::Or, InstFlags::NONE, tag, count);
        b.ret(&[packed]);
        b.finish();
        (mb.finish(), fid)
    }

    fn optimize(m: &mut Module) {
        verify_module(m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, m.target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SwarToSimdPass);
        pipe.run_module(m, None).unwrap();
        verify_module(m).unwrap();
    }

    #[test]
    fn authority_matches_scalar() {
        let (orig, fid) = scanner(false);
        let mut opt = orig.clone();
        optimize(&mut opt);
        let f = opt.defined_func(fid).unwrap();
        assert!(f.insts.iter().any(|i| i.op == Opcode::VecSwizzle));
        assert!(f.insts.iter().any(|i| i.op == Opcode::VecMovemask));

        let check = |input: &[u8], special: i64| {
            let run = |m: &Module| {
                let mut vm = Interpreter::new(m, InterpConfig::default());
                let buf = if input.is_empty() { &[0][..] } else { input };
                let p = vm.memory_mut().alloc_external(buf, 1, false);
                let dst = vm.memory_mut().alloc_external(&[0], 1, true);
                let args = [
                    InterpValue::Ptr(p),
                    InterpValue::i64(input.len() as i64),
                    InterpValue::i64(special),
                    InterpValue::Ptr(dst),
                ];
                let result = vm.run(fid, &args).unwrap();
                assert!(matches!(result.status, InterpStatus::Returned(_)));
                (result.status, result.memory_digest)
            };
            assert_eq!(run(&opt), run(&orig), "input={input:?} special={special}");
        };
        for input in [
            "", "abc", "1234567", "123456789012", "héllo.example/path", "🚀.example",
            "host\t\n\r", "user@host/path", "foo\\bar?query", "a\t\nb@c\rdef#xyz",
            "0123456789abcdef0123456789abcdef01234567",
        ] {
            for special in [0, 1] {
                check(input.as_bytes(), special);
            }
        }
        for len in [4, 7, 8, 12, 15, 16, 17, 31, 32, 33, 40] {
            for pos in [0, len / 2, len - 1] {
                for &hit in b"\t\n\r#/?@\\" {
                    let mut bytes = vec![b'a'; len];
                    bytes[pos] = hit;
                    check(&bytes, 1);
                    if hit == b'\\' {
                        check(&bytes, 0);
                    }
                }
            }
        }
        for pos in [3, 7, 15, 16, 31] {
            for ch in ["é", "☃", "🚀"] {
                check(format!("{}{ch}a@b/c", "x".repeat(pos)).as_bytes(), 1);
            }
        }
    }

    fn check_count(orig: &Module, opt: &Module, fid: FuncId, input: &[u8], expected: usize) {
        for m in [orig, opt] {
            let mut vm = Interpreter::new(m, InterpConfig::default());
            let bytes = if input.is_empty() { &[0][..] } else { input };
            let p = vm.memory_mut().alloc_external(bytes, 1, false);
            let args = [InterpValue::Ptr(p), InterpValue::i64(input.len() as i64)];
            let InterpStatus::Returned(values) = vm.run(fid, &args).unwrap().status else {
                panic!("scan failed on {input:?}");
            };
            assert_eq!(values[0].as_u64(), Some(expected as u64), "{input:?}");
        }
    }

    // One- and two-byte characters. The optional pair is the offset on
    // entry and on the backedge for a separately carried lookahead.
    fn rotated(offsets: Option<(u128, u128)>) -> (Module, FuncId) {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function(
            "rotated", vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust,
        );
        let mut b = mb.build_function(fid);
        let (base, len) = (b.param(0), b.param(1));
        let [entry, hdr, ascii, two, merge, latch, exit] =
            std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let end = b.ptr_offset(base, len);
        let zero = b.const_int(TypeId::I64, 0);
        let one = b.const_int(TypeId::I64, 1);
        let pair = b.const_int(TypeId::I64, 2);
        let off = b.const_int(TypeId::I1, 0);
        let high = b.const_int(TypeId::I8, 128);
        let init = offsets.map(|(first, _)| {
            let n = b.const_int(TypeId::I64, first);
            b.ptr_offset(base, n)
        });
        let empty = b.icmp(ICmpPred::Eq, len, zero);
        b.branch(empty, exit, hdr);

        b.switch_to_block(hdr);
        let (pp, p) = b.phi(TypeId::PTR, &[(entry, base)]);
        let (cp, count) = b.phi(TypeId::I64, &[(entry, zero)]);
        let (fp, flag) = b.phi(TypeId::I1, &[(entry, off)]);
        let carried = init.map(|v| b.phi(TypeId::PTR, &[(entry, v)]));
        let p1 = carried.map_or_else(|| b.ptr_offset(p, one), |(_, v)| v);
        let byte = b.load(p, TypeId::I8, 1);
        let simple = b.icmp(ICmpPred::Ult, byte, high);
        b.branch(simple, ascii, two);

        b.switch_to_block(ascii);
        let scalar = b.cast(Opcode::ZExt, byte, TypeId::I32);
        b.jump(merge);

        b.switch_to_block(two);
        let lead = b.cast(Opcode::ZExt, byte, TypeId::I32);
        let mask = b.const_int(TypeId::I32, 31);
        let prefix = b.binop(Opcode::And, InstFlags::NONE, lead, mask);
        let decoded = continuation(&mut b, prefix, p1);
        let p2 = b.ptr_offset(p1, one);
        b.jump(merge);

        b.switch_to_block(merge);
        let (_, next) = b.phi(TypeId::PTR, &[(ascii, p1), (two, p2)]);
        let (_, ch) = b.phi(TypeId::I32, &[(ascii, scalar), (two, decoded)]);
        let colon = b.const_int(TypeId::I32, 58);
        let is_colon = b.icmp(ICmpPred::Eq, ch, colon);
        let outside = b.icmp(ICmpPred::Eq, flag, off);
        let stop = b.binop(Opcode::And, InstFlags::NONE, is_colon, outside);
        b.branch(stop, exit, latch);

        b.switch_to_block(latch);
        let bracket = b.const_int(TypeId::I32, 91);
        let open = b.icmp(ICmpPred::Eq, ch, bracket);
        let sticky = b.binop(Opcode::Or, InstFlags::NONE, flag, open);
        let limit = b.const_int(TypeId::I32, 128);
        let short = b.icmp(ICmpPred::Ult, ch, limit);
        let width = b.select(short, one, pair);
        let inc = b.add(count, width);
        b.add_phi_incoming(pp, latch, next);
        b.add_phi_incoming(cp, latch, inc);
        b.add_phi_incoming(fp, latch, sticky);
        if let (Some((id, _)), Some((_, step))) = (carried, offsets) {
            let n = b.const_int(TypeId::I64, step);
            let ahead = b.ptr_offset(next, n);
            b.add_phi_incoming(id, latch, ahead);
        }
        let more = b.icmp(ICmpPred::Ne, next, end);
        b.branch(more, hdr, exit);

        b.switch_to_block(exit);
        let (_, n) = b.phi(TypeId::I64, &[(entry, zero), (merge, count), (latch, inc)]);
        b.ret(&[n]);
        b.finish();
        (mb.finish(), fid)
    }

    #[test]
    fn rotated_scan_keeps_the_last_byte_and_restarts_with_all_ivs() {
        for offsets in [None, Some((1, 1))] {
            let (orig, fid) = rotated(offsets);
            let mut opt = orig.clone();
            optimize(&mut opt);
            let f = opt.defined_func(fid).unwrap();
            assert!(f.insts.iter().any(|i| i.op == Opcode::VecMovemask));
            for len in 0..=49 {
                let mut input = vec![b'a'; len];
                check_count(&orig, &opt, fid, &input, len);
                if len != 0 {
                    input[len - 1] = b':';
                    check_count(&orig, &opt, fid, &input, len - 1);
                }
            }
            for pos in [0, 3, 4, 7, 8, 15, 16, 17, 31, 32] {
                for suffix in [":tail", "é:tail", "[é:tail"] {
                    let s = format!("{}{suffix}", "a".repeat(pos));
                    let stop = if suffix.starts_with('[') { s.len() } else { s.find(':').unwrap() };
                    check_count(&orig, &opt, fid, s.as_bytes(), stop);
                }
            }
        }
    }

    #[test]
    fn carried_lookahead_requires_both_offsets() {
        for offsets in [(2, 1), (1, 2)] {
            let (orig, fid) = rotated(Some(offsets));
            let mut opt = orig.clone();
            optimize(&mut opt);
            let f = opt.defined_func(fid).unwrap();
            assert!(!f.insts.iter().any(|i| i.op == Opcode::VecMovemask));
            check_count(&orig, &opt, fid, b"aaaa::::", 3);
        }
    }

    const DELIMS: [u8; 8] = [0, 9, 34, 63, 64, 92, 125, 127];

    // Exercise both the IR presented to SwarToSimd before ByteMembership
    // and the direct masked Select/LShr form in a large parser function.
    fn bitset_scan(nested: bool) -> (Module, FuncId) {
        use wz_ir::{DataReloc, DataSection, GlobalRef, Linkage};

        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let fid = mb.declare_function(
            "tokens", vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust,
        );
        let desc = nested.then(|| {
            let m = mb.module_mut();
            let data = m.add_data_object("bytes", 1, DataSection::Rodata, DELIMS.to_vec());
            m.data_objects[data.index()].linkage = Linkage::Internal;
            let mut bytes = vec![0; 8];
            bytes.extend_from_slice(&(DELIMS.len() as u64).to_le_bytes());
            let id = m.add_data_object("slice", 8, DataSection::Rodata, bytes);
            let d = &mut m.data_objects[id.index()];
            d.linkage = Linkage::Internal;
            d.relocs.push(DataReloc::abs_ptr(0, GlobalRef::Data(data), 0));
            id
        });
        let mut b = mb.build_function(fid);
        let (base, len) = (b.param(0), b.param(1));
        let [entry, hdr, latch, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let zero = b.const_int(TypeId::I64, 0);
        let one = b.const_int(TypeId::I64, 1);
        let end = b.ptr_offset(base, len);
        let empty = b.icmp(ICmpPred::Eq, len, zero);
        let empty_bb = b.create_block();
        b.branch(empty, empty_bb, hdr);
        b.switch_to_block(empty_bb);
        let mut result = zero;
        if !nested {
            // Cross both former function limits without inflating the loop.
            for _ in 0..256 {
                let bb = b.create_block();
                b.jump(bb);
                b.switch_to_block(bb);
                for _ in 0..10 {
                    result = b.add(result, zero);
                }
            }
        }
        b.ret(&[result]);

        b.switch_to_block(hdr);
        let (pp, ptr) = b.phi(TypeId::PTR, &[(entry, base)]);
        let (cp, count) = b.phi(TypeId::I64, &[(entry, zero)]);
        let byte = b.load(ptr, TypeId::I8, 1);
        let hit_pred = if let Some(desc) = desc {
            let head = b.create_block();
            let step = b.create_block();
            let key = b.cast(Opcode::ZExt, byte, TypeId::I32);
            let eight = b.const_int(TypeId::I64, 8);
            let slot = b.addr_of_data(desc);
            let start = b.load(slot, TypeId::PTR, 8);
            let field = b.ptr_offset(slot, eight);
            let size = b.load(field, TypeId::I64, 8);
            let limit = b.ptr_offset(start, size);
            let none = b.icmp(ICmpPred::Eq, size, zero);
            b.branch(none, latch, head);

            b.switch_to_block(head);
            let (iv, p) = b.phi(TypeId::PTR, &[(hdr, start)]);
            let item = b.load(p, TypeId::I8, 1);
            let wide = b.cast(Opcode::ZExt, item, TypeId::I32);
            let found = b.icmp(ICmpPred::Eq, wide, key);
            b.branch(found, exit, step);

            b.switch_to_block(step);
            let next = b.ptr_offset(p, one);
            b.add_phi_incoming(iv, step, next);
            let done = b.icmp(ICmpPred::Eq, next, limit);
            b.branch(done, latch, head);
            head
        } else {
            let bits = DELIMS.iter().fold(0u128, |acc, &x| acc | (1u128 << x));
            let lo = b.const_int(TypeId::I64, bits & u128::from(u64::MAX));
            let hi = b.const_int(TypeId::I64, bits >> 64);
            let mask = b.const_int(TypeId::I64, 63);
            let split = b.const_int(TypeId::I64, 64);
            let limit = b.const_int(TypeId::I64, 128);
            let x = b.cast(Opcode::ZExt, byte, TypeId::I64);
            let low = b.icmp(ICmpPred::Ult, x, split);
            let word = b.select(low, lo, hi);
            let shift = b.binop(Opcode::And, InstFlags::NONE, x, mask);
            let shifted = b.binop(Opcode::LShr, InstFlags::NONE, word, shift);
            let bit = b.binop(Opcode::And, InstFlags::NONE, shifted, one);
            let set = b.icmp(ICmpPred::Eq, bit, one);
            let ascii = b.icmp(ICmpPred::Ult, x, limit);
            let found = b.binop(Opcode::And, InstFlags::NONE, ascii, set);
            b.branch(found, exit, latch);
            hdr
        };

        b.switch_to_block(latch);
        let inc = b.add(count, one);
        let next = b.ptr_offset(ptr, one);
        b.add_phi_incoming(pp, latch, next);
        b.add_phi_incoming(cp, latch, inc);
        let more = b.icmp(ICmpPred::Ne, next, end);
        b.branch(more, hdr, exit);

        b.switch_to_block(exit);
        let (_, n) = b.phi(TypeId::I64, &[(hit_pred, count), (latch, inc)]);
        b.ret(&[n]);
        b.finish();
        (mb.finish(), fid)
    }

    #[test]
    fn two_word_bitset_scan_matches_all_bytes() {
        for nested in [false, true] {
            let (orig, fid) = bitset_scan(nested);
            let mut opt = orig.clone();
            optimize(&mut opt);
            let f = opt.defined_func(fid).unwrap();
            assert!(f.insts.iter().any(|i| i.op == Opcode::VecSwizzle));
            assert!(f.insts.iter().any(|i| i.op == Opcode::VecMovemask));
            for byte in 0u8..=255 {
                let mut input = [b'a'; 33];
                input[15] = byte;
                let expected = if DELIMS.contains(&byte) { 15 } else { input.len() };
                check_count(&orig, &opt, fid, &input, expected);
            }
            for len in [0, 1, 4, 5, 8, 9, 15, 16, 17, 31, 32] {
                let mut input = vec![b'a'; len];
                check_count(&orig, &opt, fid, &input, len);
                if len > 0 {
                    input[len - 1] = 127;
                    check_count(&orig, &opt, fid, &input, len - 1);
                }
            }
        }
    }

    #[test]
    fn store_on_ascii_path_blocks_vectorization() {
        let (mut m, fid) = scanner(true);
        optimize(&mut m);
        let f = m.defined_func(fid).unwrap();
        assert!(!f.insts.iter().any(|i| matches!(i.op, Opcode::VecMovemask | Opcode::VecSwizzle)));
    }
}
