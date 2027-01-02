//! Dominator-scoped CSE of plain `Add`/`Sub`/`Mul` with dominating
//! `AddOverflow`/`SubOverflow`/`MulOverflow` instructions.
//!
//! Lane 0 of `*Overflow(a, b)` always computes the exact wrapping arithmetic
//! result `a op b` (regardless of `InstFlags::SIGNED`), so any dominated plain
//! `Add`/`Sub`/`Mul` on the same operands can reuse `ExtractResult(ovf_pair, 0)`
//! instead of emitting a duplicate arithmetic instruction (`adds` + `add`).

use rustc_hash::FxHashMap;
use wz_ir::{BlockId, Function, Inst, InstFlags, InstId, InstLink, Opcode, TypeId, ValueFlags, ValueId};

use crate::analysis::DomTree;
use crate::passes::util::{const_int_of, insert_const_int_before, replace_all_uses_with, unlink_inst_clean};

#[inline]
fn resolve_val(replacements: &[Option<ValueId>], mut v: ValueId) -> ValueId {
    while let Some(next) = replacements.get(v.index()).copied().flatten() {
        if next == v {
            break;
        }
        v = next;
    }
    v
}

#[inline]
fn canonical_pair(op: Opcode, mut l: ValueId, mut r: ValueId) -> (ValueId, ValueId) {
    if matches!(
        op,
        Opcode::Add | Opcode::Mul | Opcode::AddOverflow | Opcode::MulOverflow
    ) && l.raw() > r.raw()
    {
        std::mem::swap(&mut l, &mut r);
    }
    (l, r)
}

#[derive(Default)]
pub(super) struct OvfGvnState {
    table: FxHashMap<(Opcode, TypeId, ValueId, ValueId), ValueId>,
    undo: Vec<(Opcode, TypeId, ValueId, ValueId)>,
    marks: Vec<usize>,
    pub(super) extracts: Vec<(InstId, ValueId)>,
}

impl OvfGvnState {
    pub(super) fn clear(&mut self) {
        self.table.clear();
        self.undo.clear();
        self.marks.clear();
        self.extracts.clear();
    }

    pub(super) fn reset_and_trim(&mut self) {
        self.clear();
        if self.table.capacity() > 4096 {
            self.table = FxHashMap::default();
        }
        if self.undo.capacity() > 8192 {
            self.undo.shrink_to(1024);
        }
        if self.extracts.capacity() > 8192 {
            self.extracts.shrink_to(1024);
        }
    }

    #[inline]
    pub(super) fn enter_scope(&mut self) {
        self.marks.push(self.undo.len());
    }

    #[inline]
    pub(super) fn leave_scope(&mut self) {
        if let Some(mark) = self.marks.pop() {
            while self.undo.len() > mark {
                if let Some(key) = self.undo.pop() {
                    self.table.remove(&key);
                }
            }
        }
    }

    /// Records a canonical `*Overflow(a, b)` instruction in the current dominator scope.
    pub(super) fn record_overflow(
        &mut self,
        func: &Function,
        inst: &Inst,
        replacements: &[Option<ValueId>],
    ) {
        let plain_op = match inst.op {
            Opcode::AddOverflow => Opcode::Add,
            Opcode::SubOverflow => Opcode::Sub,
            Opcode::MulOverflow => Opcode::Mul,
            _ => return,
        };
        if !inst.result.is_valid() {
            return;
        }
        let Some((elem_ty, _)) = func
            .value_type(inst.result)
            .and_then(|ty| ty.pair_elements())
        else {
            return;
        };
        let ops = func.inst_raw_operands(inst);
        if ops.len() < 2 {
            return;
        }
        let l = resolve_val(replacements, ValueId::new(ops[0]));
        let r = resolve_val(replacements, ValueId::new(ops[1]));
        let (l, r) = canonical_pair(plain_op, l, r);
        let key = (plain_op, elem_ty, l, r);
        if let std::collections::hash_map::Entry::Vacant(e) = self.table.entry(key) {
            e.insert(inst.result);
            self.undo.push(key);
        }
    }

    /// Looks up a dominating `*Overflow(a, b)` whose lane 0 equals this plain `Add`/`Sub`/`Mul`.
    pub(super) fn lookup_plain(
        &self,
        func: &Function,
        inst: &Inst,
        replacements: &[Option<ValueId>],
    ) -> Option<(TypeId, ValueId)> {
        if !matches!(inst.op, Opcode::Add | Opcode::Sub | Opcode::Mul) || !inst.result.is_valid() {
            return None;
        }
        if self.table.is_empty() {
            return None;
        }
        let ty = func.value_type(inst.result)?;
        let ops = func.inst_raw_operands(inst);
        if ops.len() < 2 {
            return None;
        }
        let l = resolve_val(replacements, ValueId::new(ops[0]));
        let r = resolve_val(replacements, ValueId::new(ops[1]));
        let (l, r) = canonical_pair(inst.op, l, r);
        self.table
            .get(&(inst.op, ty, l, r))
            .copied()
            .map(|ovf_pair| (ty, ovf_pair))
    }

    #[inline]
    pub(super) fn has_rewrites(&self) -> bool {
        !self.extracts.is_empty()
    }

    /// Rewrites matched plain `Add`/`Sub`/`Mul` instructions in place to `ExtractResult(ovf_pair, 0)`.
    pub(super) fn apply_rewrites(
        &mut self,
        func: &mut Function,
        replacements: &[Option<ValueId>],
    ) {
        for (plain_iid, raw_ovf_pair) in self.extracts.drain(..) {
            if !func.inst_links[plain_iid.index()].block.is_valid() {
                continue;
            }
            let ovf_pair = resolve_val(replacements, raw_ovf_pair);
            let (ops_start, ops_len) = func.push_operands(&[ovf_pair.raw()]);
            let slot = &mut func.insts[plain_iid.index()];
            slot.op = Opcode::ExtractResult;
            slot.flags = InstFlags::NONE;
            slot.aux = 0;
            slot.ops_start = ops_start;
            slot.ops_len = ops_len;
        }
    }
}

/// Materializes `rem(x, C) -> x - q * C` rewrites collected during GVN.
pub(super) fn materialize_rem_rewrites(
    func: &mut Function,
    rems_to_rewrite: &mut Vec<(InstId, TypeId, ValueId, ValueId, u128)>,
    replacements: &mut Vec<Option<ValueId>>,
    dead_insts: &mut Vec<InstId>,
) {
    for (rem_iid, ty, raw_x, raw_q, c) in rems_to_rewrite.drain(..) {
        let x = resolve_val(replacements, raw_x);
        let q = resolve_val(replacements, raw_q);
        // Soundness: clear `InstFlags::EXACT` on `q` so `x - q * C` cannot inherit
        // poison when `x % C != 0`.
        if let Some(def_idx) = func
            .value_meta(q)
            .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
            .map(|m| m.def as usize)
            && def_idx < func.insts.len()
        {
            let f = &mut func.insts[def_idx].flags;
            *f = InstFlags(f.raw() & !InstFlags::EXACT.raw());
        }
        let rem_res = func.insts[rem_iid.index()].result;
        let c_val = insert_const_int_before(func, rem_iid, ty, c);
        let prod_id = func.insts.len() as u32;
        let prod_v = func.alloc_value(prod_id, ty, ValueFlags::NONE);
        let (m_start, m_len) = func.push_operands(&[q.raw(), c_val.raw()]);
        func.insert_inst_before(
            rem_iid,
            Inst {
                op: Opcode::Mul,
                flags: InstFlags::NONE,
                result: prod_v,
                ops_start: m_start,
                ops_len: m_len,
                aux: 0,
            },
        );
        let sub_id = func.insts.len() as u32;
        let sub_v = func.alloc_value(sub_id, ty, ValueFlags::NONE);
        let (s_start, s_len) = func.push_operands(&[x.raw(), prod_v.raw()]);
        func.insert_inst_before(
            rem_iid,
            Inst {
                op: Opcode::Sub,
                flags: InstFlags::NONE,
                result: sub_v,
                ops_start: s_start,
                ops_len: s_len,
                aux: 0,
            },
        );
        if replacements.len() < func.values.len() {
            replacements.resize(func.values.len(), None);
        }
        replacements[rem_res.index()] = Some(sub_v);
        dead_insts.push(rem_iid);
    }
}

/// Shares non-constant unsigned `(UDiv(x, d), URem(x, d))` pairs across the dominator tree.
///
/// - When `UDiv(x, d)` dominates `URem(x, d)` (same `I32`/`I64` type), replaces `URem(x, d)`
///   with `x - q * d` (3 cycles vs a 20–50 cycle hardware `div`).
/// - When `URem(x, d)` dominates a non-cold `UDiv(x, d)` (e.g. `idna::punycode::encode_into`
///   computing `q % (base - t)`, pushing the char, then computing `q / (base - t)`), hoists
///   `UDiv(x, d)` directly before `URem(x, d)` (trap-equivalent: both trap iff `d == 0`), clears
///   `EXACT`, and replaces `URem(x, d)` with `x - q * d`.
pub(super) fn share_var_udiv_urem(func: &mut Function, dom: &DomTree) -> bool {
    type DivKey = (TypeId, ValueId, ValueId);
    type DivLoc = (BlockId, InstId, usize);
    let mut divs: FxHashMap<DivKey, Vec<DivLoc>> = FxHashMap::default();
    let mut rems: Vec<(DivKey, DivLoc)> = Vec::new();

    let entry_bb = BlockId::from_usize(0);
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if !dom.dominates(entry_bb, bb) {
            continue;
        }
        for (pos, iid) in func.block_insts(bb).enumerate() {
            let inst = func.insts[iid.index()];
            if !matches!(inst.op, Opcode::UDiv | Opcode::URem) || !inst.result.is_valid() {
                continue;
            }
            let Some(ty) = func.value_type(inst.result) else {
                continue;
            };
            if !matches!(ty, TypeId::I32 | TypeId::I64) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let (x, d) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            // Constant divisors are already handled by GVN's constant div-rem sharing & magic mul.
            if const_int_of(func, d).is_some() {
                continue;
            }
            if inst.op == Opcode::UDiv {
                divs.entry((ty, x, d)).or_default().push((bb, iid, pos));
            } else {
                rems.push(((ty, x, d), (bb, iid, pos)));
            }
        }
    }
    if divs.is_empty() || rems.is_empty() {
        return false;
    }

    let mut changed = false;
    for ((ty, x, d), (rem_bb, rem_iid, rem_pos)) in rems {
        let Some(div_list) = divs.get(&(ty, x, d)) else {
            continue;
        };
        // Prefer an already-dominating `UDiv(x, d)`.
        let mut chosen_dom: Option<InstId> = None;
        for &(dbb, diid, dpos) in div_list {
            if func.inst_links[diid.index()].block.is_invalid() {
                continue;
            }
            let dominates = if dbb == rem_bb {
                dpos < rem_pos
            } else {
                dom.dominates(dbb, rem_bb)
            };
            if dominates {
                chosen_dom = Some(diid);
                break;
            }
        }

        let div_iid = if let Some(d_id) = chosen_dom {
            d_id
        } else {
            // Otherwise hoist a dominated non-cold `UDiv(x, d)` right before `rem_iid`.
            let mut hoist_cand: Option<InstId> = None;
            for &(dbb, diid, dpos) in div_list {
                if func.inst_links[diid.index()].block.is_invalid()
                    || func.blocks[dbb.index()].cold
                {
                    continue;
                }
                let rem_doms_div = if dbb == rem_bb {
                    rem_pos < dpos
                } else {
                    dom.dominates(rem_bb, dbb)
                };
                if rem_doms_div {
                    hoist_cand = Some(diid);
                    break;
                }
            }
            let Some(d_id) = hoist_cand else {
                continue;
            };
            let f_bits = func.insts[d_id.index()].flags.0 & !InstFlags::EXACT.0;
            func.insts[d_id.index()].flags = InstFlags(f_bits);
            func.unlink_inst(d_id);
            let dst_bb = func.inst_links[rem_iid.index()].block;
            let prev = func.inst_links[rem_iid.index()].prev;
            func.inst_links[d_id.index()] = InstLink {
                prev,
                next: rem_iid,
                block: dst_bb,
            };
            func.inst_links[rem_iid.index()].prev = d_id;
            if prev.is_valid() {
                func.inst_links[prev.index()].next = d_id;
            } else {
                func.blocks[dst_bb.index()].first_inst = d_id;
            }
            d_id
        };

        let q_val = func.insts[div_iid.index()].result;
        let rem_res = func.insts[rem_iid.index()].result;
        let mul_v = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
        let (mos, mol) = func.push_operands(&[q_val.raw(), d.raw()]);
        let mul_iid = func.insert_inst_before(
            rem_iid,
            Inst {
                op: Opcode::Mul,
                flags: InstFlags::NONE,
                aux: 0,
                ops_start: mos,
                ops_len: mol,
                result: mul_v,
            },
        );
        func.values[mul_v.index()].def = mul_iid.raw();

        let sub_v = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
        let (sos, sol) = func.push_operands(&[x.raw(), mul_v.raw()]);
        let sub_iid = func.insert_inst_before(
            rem_iid,
            Inst {
                op: Opcode::Sub,
                flags: InstFlags::NONE,
                aux: 0,
                ops_start: sos,
                ops_len: sol,
                result: sub_v,
            },
        );
        func.values[sub_v.index()].def = sub_iid.raw();

        replace_all_uses_with(func, rem_res, sub_v);
        unlink_inst_clean(func, rem_iid);
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, InstFlags, ModuleBuilder, Opcode, Signature, TypeId, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::GvnPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn gvn_hoists_and_shares_cross_block_var_udiv_with_dominating_urem() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let sink = mb.declare_extern(
            "sink_u32",
            Signature::new(vec![TypeId::I32], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "punycode_step",
            vec![TypeId::I32, TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let q = fb.param(0);
            let d = fb.param(1);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            fb.switch_to_block(bb0);
            let rem = fb.binop(Opcode::URem, InstFlags::NONE, q, d);
            let _ = fb.call(sink, &[rem], TypeId::VOID, None, None);
            fb.jump(bb1);
            fb.switch_to_block(bb1);
            let next_q = fb.binop(Opcode::UDiv, InstFlags::EXACT, q, d);
            fb.ret(&[next_q]);
            fb.finish();
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(GvnPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let mut udiv_cnt = 0usize;
        let mut urem_cnt = 0usize;
        for bi in 0..f.blocks.len() {
            for iid in f.block_insts(wz_ir::BlockId::from_usize(bi)) {
                let inst = f.insts[iid.index()];
                if inst.op == Opcode::UDiv {
                    udiv_cnt += 1;
                    assert!(!inst.flags.contains(InstFlags::EXACT), "hoisted UDiv must clear EXACT");
                }
                if inst.op == Opcode::URem {
                    urem_cnt += 1;
                }
            }
        }
        assert_eq!(udiv_cnt, 1, "must keep a single UDiv");
        assert_eq!(urem_cnt, 0, "dominating URem must fold to x - q * d");
    }

    #[test]
    fn gvn_reuses_dominating_overflow_lane0_for_plain_add_sub_mul() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "ovf_cse",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let a = fb.param(0);
            let b = fb.param(1);
            let bb0 = fb.create_block();
            let bb_ok = fb.create_block();
            let bb_ovf = fb.create_block();
            fb.switch_to_block(bb0);
            let ov = fb.int_overflow(Opcode::AddOverflow, false, a, b);
            let flag = fb.extract_result(ov, 1);
            fb.branch(flag, bb_ovf, bb_ok);

            fb.switch_to_block(bb_ok);
            // Commuted plain Add(b, a) in dominated block must reuse lane 0 of `ov`.
            let dup = fb.add(b, a);
            fb.ret(&[dup]);

            fb.switch_to_block(bb_ovf);
            let z = fb.const_int(TypeId::I64, 0);
            fb.ret(&[z]);
            fb.finish();
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(GvnPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let has_plain_add = (0..f.blocks.len()).any(|bi| {
            f.block_insts(wz_ir::BlockId::from_usize(bi))
                .any(|iid| f.insts[iid.index()].op == Opcode::Add)
        });
        assert!(!has_plain_add, "dominated plain Add must be rewritten to ExtractResult(ov, 0)");
    }
}
