//! Late AArch64 `-O3` large-offset `PtrOffset` base-splitting.
//!
//! Large Rust state structs (`CompressorOxide` 68 KiB, `DecompressorOxide` 40 KiB, `BufReader`,
//! `lz4_flex` tables) emit repeated `PtrOffset(base, C)` with `C >= 4096`. Because `C` exceeds
//! AArch64's 12-bit unsigned load/store offset range, ISel would otherwise re-materialize
//! `add x17, base, #(C >> 12), lsl #12` before every field load/store.
//!
//! When the same `(base, page = C & !0xfff)` with `4096 <= C < 16 MiB` appears `>= 3` times
//! in non-cold blocks, inserts ONE `page_base = PtrOffset(base, page)` at the nearest common
//! dominator block (materialized once as `add xD, base, #(page >> 12), lsl #12`) and rewrites
//! each use to `PtrOffset(page_base, C & 0xfff)` so every field access folds into `[xD, #imm]`.

use rustc_hash::FxHashMap;
use wz_ir::{BlockId, Function, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags, ValueId};

use crate::analysis::{CfgInfo, DomTree};
use crate::passes::util::{
    block_starts_with_catchswitch, const_int_of, first_non_phi_inst, insert_const_int_before,
};

const MIN_LARGE_OFFSET: u128 = 4096;
const MAX_LARGE_OFFSET: u128 = 0x0100_0000; // 16 MiB: single shifted-12-bit ARM64 `add`
const MIN_GROUP_USES: usize = 3;
const MAX_SPLIT_GROUPS: usize = 4;

#[inline]
fn dom_nca(dom: &DomTree, mut a: BlockId, b: BlockId) -> Option<BlockId> {
    while !dom.dominates(a, b) {
        a = dom.idom(a)?;
    }
    Some(a)
}

fn find_inst_block(func: &Function, target: InstId) -> Option<BlockId> {
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if func.block_insts(bb).any(|id| id == target) {
            return Some(bb);
        }
    }
    None
}

fn first_insertable_inst(func: &Function, bb: BlockId) -> Option<InstId> {
    if block_starts_with_catchswitch(func, bb) {
        return None;
    }
    let first = first_non_phi_inst(func, bb)?;
    let mut found = false;
    for id in func.block_insts(bb) {
        if id == first {
            found = true;
        }
        if found && !func.insts[id.index()].op.is_eh_pad() {
            return Some(id);
        }
    }
    None
}

pub(crate) fn split_large_ptr_offsets(func: &mut Function) -> bool {
    if func.meta.cold || func.blocks.is_empty() {
        return false;
    }

    #[allow(clippy::type_complexity)]
    let mut groups: FxHashMap<(ValueId, u64), Vec<(BlockId, InstId, u64)>> = FxHashMap::default();
    for bi in 0..func.blocks.len() {
        if func.blocks[bi].cold {
            continue;
        }
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::PtrOffset {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                continue;
            }
            let base = ValueId::new(ops[0]);
            let off_v = ValueId::new(ops[1]);
            let Some((off, 64)) = const_int_of(func, off_v) else {
                continue;
            };
            if !(MIN_LARGE_OFFSET..MAX_LARGE_OFFSET).contains(&off) {
                continue;
            }
            let rem = (off & 0xfff) as u64;
            if rem == 0 {
                continue;
            }
            let page = (off & !0xfff) as u64;
            groups.entry((base, page)).or_default().push((bb, iid, rem));
        }
    }

    #[allow(clippy::type_complexity)]
    let mut candidates: Vec<(ValueId, u64, Vec<(BlockId, InstId, u64)>)> = groups
        .into_iter()
        .filter(|(_, entries)| entries.len() >= MIN_GROUP_USES)
        .map(|((base, page), entries)| (base, page, entries))
        .collect();
    if candidates.is_empty() {
        return false;
    }
    candidates.sort_by(|a, b| {
        b.2.len()
            .cmp(&a.2.len())
            .then_with(|| a.0.raw().cmp(&b.0.raw()))
            .then_with(|| a.1.cmp(&b.1))
    });
    candidates.truncate(MAX_SPLIT_GROUPS);

    let cfg = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg);
    let entry_bb = BlockId::new(0);
    let mut changed = false;

    for (base, page, entries) in candidates {
        let reachable: Vec<(BlockId, InstId, u64)> = entries
            .into_iter()
            .filter(|&(bb, _, _)| dom.dominates(entry_bb, bb))
            .collect();
        if reachable.len() < MIN_GROUP_USES {
            continue;
        }
        let mut dom_bb = reachable[0].0;
        let mut nca_ok = true;
        for &(bb, _, _) in &reachable[1..] {
            if let Some(next_dom) = dom_nca(&dom, dom_bb, bb) {
                dom_bb = next_dom;
            } else {
                nca_ok = false;
                break;
            }
        }
        if !nca_ok {
            continue;
        }

        let Some(meta) = func.value_meta(base) else {
            continue;
        };
        let insert_before = if meta.flags.contains(ValueFlags::IS_PARAM) {
            let Some(ib) = first_insertable_inst(func, dom_bb) else {
                continue;
            };
            ib
        } else {
            let def_iid = InstId::new(meta.def);
            let Some(def_bb) = find_inst_block(func, def_iid) else {
                continue;
            };
            if !dom.dominates(def_bb, dom_bb) {
                continue;
            }
            if def_bb == dom_bb && func.insts[def_iid.index()].op != Opcode::Phi {
                let mut it = func.block_insts(dom_bb);
                let mut after_def = None;
                while let Some(id) = it.next() {
                    if id == def_iid {
                        after_def = it.next();
                        break;
                    }
                }
                let Some(ib) = after_def else {
                    continue;
                };
                if func.insts[ib.index()].op.is_eh_pad() {
                    continue;
                }
                ib
            } else {
                let Some(ib) = first_insertable_inst(func, dom_bb) else {
                    continue;
                };
                ib
            }
        };

        let page_c = insert_const_int_before(func, insert_before, TypeId::I64, u128::from(page));
        let est = func.insts.len() as u32;
        let page_base = func.alloc_value(est, TypeId::PTR, ValueFlags::NONE);
        let (p_os, p_ol) = func.push_operands(&[base.raw(), page_c.raw()]);
        let page_iid = func.insert_inst_before(
            insert_before,
            Inst {
                op: Opcode::PtrOffset,
                flags: InstFlags::NONE,
                result: page_base,
                ops_start: p_os,
                ops_len: p_ol,
                aux: 0,
            },
        );
        func.values[page_base.index()].def = page_iid.raw();

        for (_, iid, rem) in reachable {
            let rem_c = insert_const_int_before(func, iid, TypeId::I64, u128::from(rem));
            let (os, ol) = func.push_operands(&[page_base.raw(), rem_c.raw()]);
            func.insts[iid.index()].ops_start = os;
            func.insts[iid.index()].ops_len = ol;
        }
        changed = true;
    }

    changed
}

#[cfg(test)]
mod tests {
    use super::split_large_ptr_offsets;
    use crate::passes::util::const_int_of;
    use wz_ir::{CallingConv, ModuleBuilder, Opcode, TypeId, ValueId, verify_module};
    use wz_target::TargetSpec;

    #[test]
    fn splits_large_struct_page_offsets_into_shared_base() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "compressor_oxide_like",
            vec![TypeId::PTR, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let (base, cond) = (b.param(0), b.param(1));
            let [b0, b1, b2] = std::array::from_fn(|_| b.create_block());

            b.switch_to_block(b0);
            let o1 = b.const_int(TypeId::I64, 0x10068);
            let p1 = b.ptr_offset(base, o1);
            let v1 = b.load(p1, TypeId::I64, 8);
            b.branch(cond, b1, b2);

            b.switch_to_block(b1);
            let o2 = b.const_int(TypeId::I64, 0x10080);
            let p2 = b.ptr_offset(base, o2);
            let v2 = b.load(p2, TypeId::I64, 8);
            let s1 = b.add(v1, v2);
            b.ret(&[s1]);

            b.switch_to_block(b2);
            let o3 = b.const_int(TypeId::I64, 0x10094);
            let p3 = b.ptr_offset(base, o3);
            let v3 = b.load(p3, TypeId::I64, 8);
            let s2 = b.add(v1, v3);
            b.ret(&[s2]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();

        let changed = split_large_ptr_offsets(m.defined_func_mut(fid).unwrap());
        assert!(changed, "3 uses on page 0x10000 must split into shared page base");
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let mut page_offs = Vec::new();
        let mut small_offs = Vec::new();
        for bi in 0..f.blocks.len() {
            for iid in f.block_insts(wz_ir::BlockId::from_usize(bi)) {
                let inst = f.insts[iid.index()];
                if inst.op == Opcode::PtrOffset {
                    let ops = f.inst_raw_operands(&inst);
                    let (off, _) = const_int_of(f, ValueId::new(ops[1])).unwrap();
                    if off == 0x10000 {
                        page_offs.push(off);
                    } else {
                        small_offs.push(off);
                    }
                }
            }
        }
        assert_eq!(page_offs, vec![0x10000]);
        assert_eq!(small_offs, vec![0x68, 0x80, 0x94]);
    }

    #[test]
    fn skips_small_and_infrequent_offsets() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "two_uses_only",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let base = b.param(0);
            let b0 = b.create_block();
            b.switch_to_block(b0);
            let o1 = b.const_int(TypeId::I64, 0x10068);
            let o2 = b.const_int(TypeId::I64, 0x10080);
            let p1 = b.ptr_offset(base, o1);
            let p2 = b.ptr_offset(base, o2);
            let v1 = b.load(p1, TypeId::I64, 8);
            let v2 = b.load(p2, TypeId::I64, 8);
            let s = b.add(v1, v2);
            b.ret(&[s]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        assert!(!split_large_ptr_offsets(m.defined_func_mut(fid).unwrap()));
    }
}
