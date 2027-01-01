//! Inline core's forward and reverse slice byte search on little-endian AArch64.

use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, FunctionBuilder, ICmpPred, InstFlags, InstId, Module,
    Opcode, TypeId, ValueId,
};
use wz_target::CallingConv;

use crate::passes::cfg_simplify::prune_dead_blocks_and_eh_pads;
use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, for_each_inst_value_use, remove_phi_incoming,
    rename_phi_pred, split_block_before,
};

const PARAMS: [TypeId; 3] = [TypeId::I8, TypeId::PTR, TypeId::I64];
const RETURNS: [TypeId; 2] = [TypeId::I64; 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SearchDir {
    Forward,
    Reverse,
}

fn search_dir(name: &str) -> Option<SearchDir> {
    match name {
        "core::slice::memchr::memchr_aligned" | "core::slice::memchr::memchr" => {
            return Some(SearchDir::Forward);
        }
        "core::slice::memchr::memrchr_aligned" | "core::slice::memchr::memrchr" => {
            return Some(SearchDir::Reverse);
        }
        _ => {}
    }

    // Allow one extra Mach-O underscore. Match the entire path, including
    // the crate root, so wrappers cannot qualify.
    let name = if name.starts_with("__") {
        &name[1..]
    } else {
        name
    };
    if let Some(root) = name.strip_prefix("_RNvNtNtC") {
        let path = if let Some(rest) = root.strip_prefix('s') {
            let (disambiguator, path) = rest.split_once('_')?;
            if !disambiguator.bytes().all(|b| b.is_ascii_alphanumeric()) {
                return None;
            }
            path
        } else {
            root
        };
        return match path {
            "4core5slice6memchr14memchr_aligned" | "4core5slice6memchr6memchr" => {
                Some(SearchDir::Forward)
            }
            "4core5slice6memchr15memrchr_aligned" | "4core5slice6memchr7memrchr" => {
                Some(SearchDir::Reverse)
            }
            _ => None,
        };
    }
    let (dir, rest) = if let Some(h) = name
        .strip_prefix("_ZN4core5slice6memchr14memchr_aligned17h")
        .or_else(|| name.strip_prefix("_ZN4core5slice6memchr6memchr17h"))
    {
        (SearchDir::Forward, h)
    } else {
        let h = name
            .strip_prefix("_ZN4core5slice6memchr15memrchr_aligned17h")
            .or_else(|| name.strip_prefix("_ZN4core5slice6memchr7memrchr17h"))?;
        (SearchDir::Reverse, h)
    };
    let hash = rest.strip_suffix('E')?;
    (hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit())).then_some(dir)
}

fn callee_dir(module: &Module, id: FuncId) -> Option<SearchDir> {
    let sig = module.func_signature(id)?;
    if sig.variadic
        || sig.calling_conv != CallingConv::Rust
        || sig.params != PARAMS
        || sig.returns != RETURNS
    {
        return None;
    }
    search_dir(module.func_name(id)?)
}

pub(super) fn matches_callee(module: &Module, id: FuncId) -> bool {
    callee_dir(module, id).is_some()
}

struct Site {
    bb: BlockId,
    iid: InstId,
    dir: SearchDir,
    args: [ValueId; 3],
    invoke: Option<(BlockId, BlockId)>,
    extracts: Option<Vec<InstId>>,
}

fn collect_sites(f: &Function, module: &Module) -> Vec<Site> {
    let mut sites = Vec::new();
    let mut by_result = FxHashMap::default();
    for (bi, block) in f.blocks.iter().enumerate() {
        if block.cold {
            continue;
        }
        let bb = BlockId::from_usize(bi);
        for iid in f.block_insts(bb) {
            let inst = f.insts[iid.index()];
            if !matches!(inst.op, Opcode::Call | Opcode::Invoke) || inst.result.is_invalid() {
                continue;
            }
            let Some(cd) = f.aux_calls.get(inst.aux as usize) else {
                continue;
            };
            let CallTarget::Direct(id) = cd.target else {
                continue;
            };
            let Some(dir) = callee_dir(module, id) else {
                continue;
            };
            if f.value_type(inst.result) != TypeId::pair(TypeId::I64, TypeId::I64) {
                continue;
            }
            let (invoke, args) = match (inst.op, f.inst_raw_operands(&inst)) {
                (Opcode::Call, args) => (None, args),
                (Opcode::Invoke, [normal, unwind, args @ ..]) if normal != unwind => {
                    (Some((BlockId::new(*normal), BlockId::new(*unwind))), args)
                }
                _ => continue,
            };
            let &[needle, ptr, len] = args else {
                continue;
            };
            let args = [needle, ptr, len].map(ValueId::new);
            if args.map(|v| f.value_type(v)) != PARAMS.map(Some) {
                continue;
            }
            by_result.insert(inst.result, sites.len());
            sites.push(Site {
                bb,
                iid,
                dir,
                args,
                invoke,
                extracts: Some(Vec::new()),
            });
        }
    }
    if sites.is_empty() {
        return sites;
    }

    // Validate every live use once, including phis and auxiliary operands.
    for bi in 0..f.blocks.len() {
        for iid in f.block_insts(BlockId::from_usize(bi)) {
            let inst = &f.insts[iid.index()];
            for_each_inst_value_use(f, inst, |v| {
                let Some(&index) = by_result.get(&v) else {
                    return;
                };
                let site = &mut sites[index];
                if inst.op != Opcode::ExtractResult
                    || inst.aux > 1
                    || f.inst_raw_operands(inst) != [v.raw()]
                    || f.value_type(inst.result) != Some(TypeId::I64)
                {
                    site.extracts = None;
                } else if let Some(ids) = &mut site.extracts {
                    ids.push(iid);
                }
            });
        }
    }
    sites
}

pub(super) fn run(f: &mut Function, module: &Module) -> bool {
    let sites = collect_sites(f, module);
    let mut replacements = FxHashMap::default();
    let mut dead = Vec::new();
    let mut moved = FxHashMap::default();
    let mut removed_invoke = false;

    // Split from the end so earlier sites stay in their original block.
    // Defer substitutions until even dependent scans have been emitted.
    for site in sites.into_iter().rev() {
        let Some(extracts) = site.extracts else {
            continue;
        };
        let bb = site.bb;
        let merge = f.create_block();
        f.blocks[merge.index()].region = f.blocks[bb.index()].region;
        let dest = if let Some((normal, unwind)) = site.invoke {
            rename_phi_pred(f, normal, bb, merge);
            remove_phi_incoming(f, unwind, bb);
            removed_invoke = true;
            moved.insert(bb, (merge, Some(unwind)));
            normal
        } else {
            let next = f.inst_links[site.iid.index()].next;
            let cont = split_block_before(f, bb, next);
            // The shared splitter handles ordinary terminators. Include
            // successors encoded in EH and asm-goto terminators as well.
            let term = f.insts[f.blocks[cont.index()].last_inst.index()];
            if matches!(
                term.op,
                Opcode::CatchRet | Opcode::CleanupRet | Opcode::InlineAsmBr
            ) {
                for succ in f.terminator_succs(&term) {
                    rename_phi_pred(f, succ, bb, cont);
                }
            }
            moved.entry(bb).or_insert((cont, None));
            cont
        };
        f.unlink_inst(site.iid);
        dead.push(site.iid);
        let results = match site.dir {
            SearchDir::Forward => emit_scan(f, bb, site.args, merge, dest),
            SearchDir::Reverse => emit_rscan(f, bb, site.args, merge, dest),
        };
        for iid in extracts {
            let inst = f.insts[iid.index()];
            replacements.insert(inst.result, results[inst.aux as usize]);
            dead.push(iid);
        }
    }
    if dead.is_empty() {
        return false;
    }

    // The original terminator belongs to the last split in program order.
    for (bb, _, _) in &mut f.branch_weights {
        if let Some(&(new, _)) = moved.get(bb) {
            *bb = new;
        }
    }
    f.pgo_edge_counts.retain_mut(|(src, dst, _)| {
        if let Some(&(new, unwind)) = moved.get(src) {
            *src = new;
            return Some(*dst) != unwind;
        }
        true
    });
    batch_replace_uses(f, &replacements);
    batch_unlink_insts_clean(f, &dead);
    // A landing pad without any remaining unwind edges is invalid IR.
    if !removed_invoke || prune_dead_blocks_and_eh_pads(f).is_none() {
        f.recompute_cfg();
    }
    f.compact_aux_tables();
    true
}

fn scan_mask(
    b: &mut FunctionBuilder<'_>,
    base: ValueId,
    offset: ValueId,
    splat: ValueId,
) -> ValueId {
    let addr = b.ptr_offset(base, offset);
    let bytes = b.load(addr, TypeId::V128_I8, 1);
    let equal = b.icmp(ICmpPred::Eq, bytes, splat);
    b.vec_movemask(equal, TypeId::I16)
}

fn emit_scan(
    f: &mut Function,
    entry: BlockId,
    [needle, base, len]: [ValueId; 3],
    merge: BlockId,
    dest: BlockId,
) -> [ValueId; 2] {
    let region = f.blocks[entry.index()].region;
    let mut b = FunctionBuilder::new(f);
    let mut block = || {
        let bb = b.create_block();
        b.set_block_region(bb, region);
        bb
    };
    let setup = block();
    let scan = block();
    let advance = block();
    let tail = block();
    let last = block();
    let scan_hit = block();
    let tail_hit = block();
    let short = block();
    let swar8 = block();
    let swar8_hit0 = block();
    let swar8_second = block();
    let swar8_hit1 = block();
    let short_lt8 = block();
    let scalar = block();
    let step = block();
    let miss = block();

    b.switch_to_block(entry);
    let zero = b.const_int(TypeId::I64, 0);
    let one = b.const_int(TypeId::I64, 1);
    let eight = b.const_int(TypeId::I64, 8);
    let width = b.const_int(TypeId::I64, 16);
    let full = b.icmp(ICmpPred::Uge, len, width);
    b.branch(full, setup, short);

    b.switch_to_block(setup);
    let splat = b.vec_splat(needle, TypeId::V128_I8);
    let end_full = b.sub(len, width);
    let empty = b.const_int(TypeId::I16, 0);
    b.jump(scan);

    b.switch_to_block(scan);
    let (off_phi, off) = b.phi(TypeId::I64, &[(setup, zero)]);
    let mask = scan_mask(&mut b, base, off, splat);
    let found = b.icmp(ICmpPred::Ne, mask, empty);
    b.branch(found, scan_hit, advance);

    b.switch_to_block(advance);
    let next = b.add(off, width);
    b.add_phi_incoming(off_phi, advance, next);
    let more = b.icmp(ICmpPred::Ule, next, end_full);
    b.branch(more, scan, tail);

    b.switch_to_block(tail);
    let done = b.icmp(ICmpPred::Eq, next, len);
    b.branch(done, miss, last);

    // Only a partial suffix remains. Overlap bytes already known to miss
    // so the last load ends exactly at len and the first set bit is new.
    b.switch_to_block(last);
    let tail_mask = scan_mask(&mut b, base, end_full, splat);
    let found = b.icmp(ICmpPred::Ne, tail_mask, empty);
    b.branch(found, tail_hit, miss);

    // Keep each `VecMovemask` free of Phi merges so AArch64 lowers it to
    // 4-bit-per-lane `shrn.8b + fmov x` + `rbit; clz; lsr #2`.
    b.switch_to_block(scan_hit);
    let scan_lane = b.unop(Opcode::Ctz, InstFlags::NONE, mask);
    let scan_lane = b.cast(Opcode::ZExt, scan_lane, TypeId::I64);
    let scan_index = b.add(off, scan_lane);
    b.jump(merge);

    b.switch_to_block(tail_hit);
    let tail_lane = b.unop(Opcode::Ctz, InstFlags::NONE, tail_mask);
    let tail_lane = b.cast(Opcode::ZExt, tail_lane, TypeId::I64);
    let tail_index = b.add(end_full, tail_lane);
    b.jump(merge);

    b.switch_to_block(short);
    let has8 = b.icmp(ICmpPred::Uge, len, eight);
    b.branch(has8, swar8, short_lt8);

    // 8..=15 byte fast path: two overlapping 64-bit SWAR zero-byte checks.
    b.switch_to_block(swar8);
    let lo_mask = b.const_int(TypeId::I64, 0x0101_0101_0101_0101);
    let hi_mask = b.const_int(TypeId::I64, 0x8080_8080_8080_8080);
    let three = b.const_int(TypeId::I64, 3);
    let n64 = b.cast(Opcode::ZExt, needle, TypeId::I64);
    let splat64 = b.binop(Opcode::Mul, InstFlags::NONE, n64, lo_mask);
    let w0 = b.load(base, TypeId::I64, 1);
    let x0 = b.binop(Opcode::Xor, InstFlags::NONE, w0, splat64);
    let m0_a = b.sub(x0, lo_mask);
    let m0_b = b.unop(Opcode::Not, InstFlags::NONE, x0);
    let m0_c = b.binop(Opcode::And, InstFlags::NONE, m0_a, m0_b);
    let m0 = b.binop(Opcode::And, InstFlags::NONE, m0_c, hi_mask);
    let hit0 = b.icmp(ICmpPred::Ne, m0, zero);
    b.branch(hit0, swar8_hit0, swar8_second);

    b.switch_to_block(swar8_hit0);
    let tz0 = b.unop(Opcode::Ctz, InstFlags::NONE, m0);
    let swar0_index = b.binop(Opcode::LShr, InstFlags::NONE, tz0, three);
    b.jump(merge);

    b.switch_to_block(swar8_second);
    let off8 = b.sub(len, eight);
    let addr1 = b.ptr_offset(base, off8);
    let w1 = b.load(addr1, TypeId::I64, 1);
    let x1 = b.binop(Opcode::Xor, InstFlags::NONE, w1, splat64);
    let m1_a = b.sub(x1, lo_mask);
    let m1_b = b.unop(Opcode::Not, InstFlags::NONE, x1);
    let m1_c = b.binop(Opcode::And, InstFlags::NONE, m1_a, m1_b);
    let m1 = b.binop(Opcode::And, InstFlags::NONE, m1_c, hi_mask);
    let hit1 = b.icmp(ICmpPred::Ne, m1, zero);
    b.branch(hit1, swar8_hit1, miss);

    b.switch_to_block(swar8_hit1);
    let tz1 = b.unop(Opcode::Ctz, InstFlags::NONE, m1);
    let lane1 = b.binop(Opcode::LShr, InstFlags::NONE, tz1, three);
    let swar1_index = b.add(off8, lane1);
    b.jump(merge);

    b.switch_to_block(short_lt8);
    let is_empty = b.icmp(ICmpPred::Eq, len, zero);
    b.branch(is_empty, miss, scalar);

    b.switch_to_block(scalar);
    let (i_phi, i) = b.phi(TypeId::I64, &[(short_lt8, zero)]);
    let addr = b.ptr_offset(base, i);
    let byte = b.load(addr, TypeId::I8, 1);
    let equal = b.icmp(ICmpPred::Eq, byte, needle);
    b.branch(equal, merge, step);

    b.switch_to_block(step);
    let next_i = b.add(i, one);
    b.add_phi_incoming(i_phi, step, next_i);
    let more = b.icmp(ICmpPred::Ult, next_i, len);
    b.branch(more, scalar, miss);

    b.switch_to_block(miss);
    b.jump(merge);

    b.switch_to_block(merge);
    let (_, tag) = b.phi(
        TypeId::I64,
        &[
            (scan_hit, one),
            (tail_hit, one),
            (swar8_hit0, one),
            (swar8_hit1, one),
            (scalar, one),
            (miss, zero),
        ],
    );
    let (_, idx) = b.phi(
        TypeId::I64,
        &[
            (scan_hit, scan_index),
            (tail_hit, tail_index),
            (swar8_hit0, swar0_index),
            (swar8_hit1, swar1_index),
            (scalar, i),
            (miss, zero),
        ],
    );
    b.jump(dest);
    [tag, idx]
}

fn emit_rscan(
    f: &mut Function,
    entry: BlockId,
    [needle, base, len]: [ValueId; 3],
    merge: BlockId,
    dest: BlockId,
) -> [ValueId; 2] {
    let region = f.blocks[entry.index()].region;
    let mut b = FunctionBuilder::new(f);
    let mut block = || {
        let bb = b.create_block();
        b.set_block_region(bb, region);
        bb
    };
    let setup = block();
    let scan = block();
    let advance = block();
    let tail = block();
    let last = block();
    let scan_hit = block();
    let tail_hit = block();
    let short = block();
    let swar8 = block();
    let swar8_hit1 = block();
    let swar8_second = block();
    let swar8_hit0 = block();
    let short_lt8 = block();
    let scalar = block();
    let step = block();
    let miss = block();

    b.switch_to_block(entry);
    let zero = b.const_int(TypeId::I64, 0);
    let one = b.const_int(TypeId::I64, 1);
    let seven = b.const_int(TypeId::I64, 7);
    let eight = b.const_int(TypeId::I64, 8);
    let fifteen = b.const_int(TypeId::I64, 15);
    let width = b.const_int(TypeId::I64, 16);
    let full = b.icmp(ICmpPred::Uge, len, width);
    b.branch(full, setup, short);

    b.switch_to_block(setup);
    let splat = b.vec_splat(needle, TypeId::V128_I8);
    let start_off = b.sub(len, width);
    let empty = b.const_int(TypeId::I16, 0);
    b.jump(scan);

    b.switch_to_block(scan);
    let (off_phi, off) = b.phi(TypeId::I64, &[(setup, start_off)]);
    let addr = b.ptr_offset(base, off);
    let bytes = b.load(addr, TypeId::V128_I8, 1);
    let equal = b.icmp(ICmpPred::Eq, bytes, splat);
    // Keep scan-loop `VecMovemask` used solely by `ICmp(Ne, _, 0)` so AArch64 lowers it to
    // 2-inst `shrn.8b + fmov x`.
    let mask = b.vec_movemask(equal, TypeId::I16);
    let found = b.icmp(ICmpPred::Ne, mask, empty);
    b.branch(found, scan_hit, advance);

    b.switch_to_block(advance);
    let next = b.sub(off, width);
    b.add_phi_incoming(off_phi, advance, next);
    let more = b.icmp(ICmpPred::Uge, off, width);
    b.branch(more, scan, tail);

    b.switch_to_block(tail);
    let done = b.icmp(ICmpPred::Eq, off, zero);
    b.branch(done, miss, last);

    // Only a partial prefix remains (`1 <= off < 16`). Overlap bytes already known
    // to miss so the last load starts at 0 and the highest set lane is the true match.
    b.switch_to_block(last);
    let head_bytes = b.load(base, TypeId::V128_I8, 1);
    let head_eq = b.icmp(ICmpPred::Eq, head_bytes, splat);
    let head_mask = b.vec_movemask(head_eq, TypeId::I16);
    let head_found = b.icmp(ICmpPred::Ne, head_mask, empty);
    b.branch(head_found, tail_hit, miss);

    // Extract highest matching lane directly from the shared `VecMovemask` via `Clz`
    // (`clz64(shrn) >> 2 == 15 - highest_lane`, zero vector reverse or NEON round-trip).
    b.switch_to_block(scan_hit);
    let rlane = b.unop(Opcode::Clz, InstFlags::NONE, mask);
    let rlane = b.cast(Opcode::ZExt, rlane, TypeId::I64);
    let lane = b.sub(fifteen, rlane);
    let scan_index = b.add(off, lane);
    b.jump(merge);

    b.switch_to_block(tail_hit);
    let hrlane = b.unop(Opcode::Clz, InstFlags::NONE, head_mask);
    let hrlane = b.cast(Opcode::ZExt, hrlane, TypeId::I64);
    let tail_index = b.sub(fifteen, hrlane);
    b.jump(merge);

    b.switch_to_block(short);
    let has8 = b.icmp(ICmpPred::Uge, len, eight);
    b.branch(has8, swar8, short_lt8);

    // 8..=15 byte reverse fast path: byte-swap each overlapping 8-byte word so the
    // highest matching byte becomes the lowest byte (100% borrow-free under SWAR + Ctz).
    b.switch_to_block(swar8);
    let lo_mask = b.const_int(TypeId::I64, 0x0101_0101_0101_0101);
    let hi_mask = b.const_int(TypeId::I64, 0x8080_8080_8080_8080);
    let three = b.const_int(TypeId::I64, 3);
    let n64 = b.cast(Opcode::ZExt, needle, TypeId::I64);
    let splat64 = b.binop(Opcode::Mul, InstFlags::NONE, n64, lo_mask);
    let off8 = b.sub(len, eight);
    let addr1 = b.ptr_offset(base, off8);
    let w1_raw = b.load(addr1, TypeId::I64, 1);
    let w1 = b.unop(Opcode::Bswap, InstFlags::NONE, w1_raw);
    let x1 = b.binop(Opcode::Xor, InstFlags::NONE, w1, splat64);
    let m1_a = b.sub(x1, lo_mask);
    let m1_b = b.unop(Opcode::Not, InstFlags::NONE, x1);
    let m1_c = b.binop(Opcode::And, InstFlags::NONE, m1_a, m1_b);
    let m1 = b.binop(Opcode::And, InstFlags::NONE, m1_c, hi_mask);
    let hit1 = b.icmp(ICmpPred::Ne, m1, zero);
    b.branch(hit1, swar8_hit1, swar8_second);

    b.switch_to_block(swar8_hit1);
    let tz1 = b.unop(Opcode::Ctz, InstFlags::NONE, m1);
    let rev_lane1 = b.binop(Opcode::LShr, InstFlags::NONE, tz1, three);
    let last_idx = b.sub(len, one);
    let swar1_index = b.sub(last_idx, rev_lane1);
    b.jump(merge);

    b.switch_to_block(swar8_second);
    let w0_raw = b.load(base, TypeId::I64, 1);
    let w0 = b.unop(Opcode::Bswap, InstFlags::NONE, w0_raw);
    let x0 = b.binop(Opcode::Xor, InstFlags::NONE, w0, splat64);
    let m0_a = b.sub(x0, lo_mask);
    let m0_b = b.unop(Opcode::Not, InstFlags::NONE, x0);
    let m0_c = b.binop(Opcode::And, InstFlags::NONE, m0_a, m0_b);
    let m0 = b.binop(Opcode::And, InstFlags::NONE, m0_c, hi_mask);
    let hit0 = b.icmp(ICmpPred::Ne, m0, zero);
    b.branch(hit0, swar8_hit0, miss);

    b.switch_to_block(swar8_hit0);
    let tz0 = b.unop(Opcode::Ctz, InstFlags::NONE, m0);
    let rev_lane0 = b.binop(Opcode::LShr, InstFlags::NONE, tz0, three);
    let swar0_index = b.sub(seven, rev_lane0);
    b.jump(merge);

    b.switch_to_block(short_lt8);
    let is_empty = b.icmp(ICmpPred::Eq, len, zero);
    let init_i = b.sub(len, one);
    b.branch(is_empty, miss, scalar);

    b.switch_to_block(scalar);
    let (i_phi, i) = b.phi(TypeId::I64, &[(short_lt8, init_i)]);
    let saddr = b.ptr_offset(base, i);
    let byte = b.load(saddr, TypeId::I8, 1);
    let seq = b.icmp(ICmpPred::Eq, byte, needle);
    b.branch(seq, merge, step);

    b.switch_to_block(step);
    let next_i = b.sub(i, one);
    b.add_phi_incoming(i_phi, step, next_i);
    let at_zero = b.icmp(ICmpPred::Eq, i, zero);
    b.branch(at_zero, miss, scalar);

    b.switch_to_block(miss);
    b.jump(merge);

    b.switch_to_block(merge);
    let (_, tag) = b.phi(
        TypeId::I64,
        &[
            (scan_hit, one),
            (tail_hit, one),
            (swar8_hit1, one),
            (swar8_hit0, one),
            (scalar, one),
            (miss, zero),
        ],
    );
    let (_, idx) = b.phi(
        TypeId::I64,
        &[
            (scan_hit, scan_index),
            (tail_hit, tail_index),
            (swar8_hit1, swar1_index),
            (swar8_hit0, swar0_index),
            (scalar, i),
            (miss, zero),
        ],
    );
    b.jump(dest);
    [tag, idx]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::memcmp_inline::MemcmpInlinePass;
    use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};
    use wz_ir::{
        InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder, Signature, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    const NAME: &str = "_RNvNtNtCsfPyaJjaLHKj_4core5slice6memchr14memchr_aligned";
    const RNAME: &str = "_RNvNtNtCsfPyaJjaLHKj_4core5slice6memchr15memrchr_aligned";

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Form {
        Call,
        Invoke,
        SharedPad,
        OpaqueUse,
        Chained,
    }

    fn fixture_named(form: Form, callee_name: &str) -> (Module, FuncId) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let sig = Signature::new(PARAMS.to_vec(), RETURNS.to_vec(), CallingConv::Rust);
        let callee = mb.declare_extern(callee_name, sig.clone());
        let personality = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![], CallingConv::C),
        );
        let other = mb.declare_extern(
            "may_unwind",
            Signature::new(vec![], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function_sig("search", sig);
        let mut b = mb.build_function(fid);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let args = [b.param(0), b.param(1), b.param(2)];
        let pair = TypeId::pair(TypeId::I64, TypeId::I64).unwrap();
        let result = if matches!(form, Form::Invoke | Form::SharedPad) {
            b.func_mut().meta.personality = Some(personality);
            let normal = b.create_block();
            let unwind = b.create_block();
            let mut incoming = Vec::new();
            if form == Form::SharedPad {
                let search = b.create_block();
                incoming.push((entry, b.const_int(TypeId::I64, 42)));
                let _ = b.invoke(other, &[], TypeId::VOID, search, unwind, None, None);
                b.switch_to_block(search);
            }
            let from = b.current_block();
            incoming.push((from, args[2]));
            let r = b
                .invoke(callee, &args, pair, normal, unwind, None, None)
                .1
                .unwrap();
            b.switch_to_block(unwind);
            b.phi(TypeId::I64, &incoming);
            let eh_pair = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
            let (_, pad) = b.landingpad(eh_pair, personality, true, vec![]);
            let exn = b.extract_result(pad, 0);
            b.resume(exn);
            b.switch_to_block(normal);
            b.phi(TypeId::I64, &[(from, args[2])]);
            r
        } else {
            let r = b.call(callee, &args, pair, None, None).unwrap();
            match form {
                Form::OpaqueUse => {
                    let cond = b.const_int(TypeId::I1, 1);
                    b.select(cond, r, r)
                }
                Form::Chained => {
                    let tag = b.extract_result(r, 0);
                    let idx = b.extract_result(r, 1);
                    let prefix = b.add(idx, tag);
                    b.call(callee, &[args[0], args[1], prefix], pair, None, None)
                        .unwrap()
                }
                _ => r,
            }
        };
        let tag = b.extract_result(result, 0);
        let idx = b.extract_result(result, 1);
        if form == Form::Chained {
            let found = b.create_block();
            let missing = b.create_block();
            let zero = b.const_int(TypeId::I64, 0);
            let cond = b.icmp(ICmpPred::Ne, tag, zero);
            b.set_branch_weight(entry, 7, 3);
            b.branch(cond, found, missing);
            b.switch_to_block(found);
            let (_, value) = b.phi(TypeId::I64, &[(entry, idx)]);
            b.ret(&[tag, value]);
            b.switch_to_block(missing);
        }
        b.ret(&[tag, idx]);
        b.finish();
        let m = mb.finish();
        verify_module(&m).unwrap();
        (m, fid)
    }

    fn fixture(form: Form) -> (Module, FuncId) {
        fixture_named(form, NAME)
    }

    fn optimize(m: &mut Module, level: OptLevel) -> PreservedAnalyses {
        let cfg = OptPipelineConfig::for_level(level, m.target);
        let mut f = m.functions[0].clone();
        let preserved = MemcmpInlinePass
            .run(&mut f, Some(m), &cfg, &mut FunctionAnalysisCache::new())
            .unwrap();
        m.functions[0] = f;
        verify_module(m).unwrap();
        preserved
    }

    fn check_dir(m: &Module, fid: FuncId, bytes: &[u8], needle: u8, reverse: bool) {
        let mut interp = Interpreter::new(m, InterpConfig::default());
        // Start one byte into the allocation and leave no readable suffix.
        let mut storage = vec![needle];
        storage.extend_from_slice(bytes);
        let mut ptr = interp.memory_mut().alloc_external(&storage, 1, false);
        ptr.offset = 1;
        let args = [
            InterpValue::int(u128::from(needle), 8),
            InterpValue::Ptr(ptr),
            InterpValue::i64(bytes.len() as i64),
        ];
        let index = if reverse {
            bytes.iter().rposition(|&x| x == needle)
        } else {
            bytes.iter().position(|&x| x == needle)
        };
        assert_eq!(
            interp.run(fid, &args).unwrap().status,
            InterpStatus::Returned(vec![
                InterpValue::i64(i64::from(index.is_some())),
                InterpValue::i64(index.unwrap_or(0) as i64),
            ]),
            "reverse={reverse}, needle={needle}, bytes={bytes:?}"
        );
    }

    fn check(m: &Module, fid: FuncId, bytes: &[u8], needle: u8) {
        check_dir(m, fid, bytes, needle, false);
    }

    #[test]
    fn last_match_and_exact_bounds() {
        for form in [Form::Call, Form::Invoke] {
            let (mut m, fid) = fixture_named(form, RNAME);
            assert_eq!(optimize(&mut m, OptLevel::Aggressive), PreservedAnalyses::NONE);
            let f = &m.functions[0];
            assert!(f.aux_calls.is_empty());
            assert!(f.insts.iter().any(|i| i.op == Opcode::VecMovemask));
            assert!(f.aux_eh.is_empty());
            for len in [0, 1, 2, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
                for needle in [0, 0x2f, 0xff] {
                    let fill = if needle == 0x2f { 0x2e } else { 0x55 };
                    let mut bytes = vec![fill; len];
                    check_dir(&m, fid, &bytes, needle, true);
                    for pos in 0..len {
                        bytes[pos] = needle;
                        check_dir(&m, fid, &bytes, needle, true);
                        if pos > 0 {
                            bytes[0] = needle;
                            check_dir(&m, fid, &bytes, needle, true);
                            bytes[0] = fill;
                        }
                        bytes[pos] = fill;
                    }
                }
            }
        }
    }

    #[test]
    fn first_match_and_exact_bounds() {
        for form in [Form::Call, Form::Invoke, Form::Chained] {
            let (mut m, fid) = fixture(form);
            assert_eq!(optimize(&mut m, OptLevel::Aggressive), PreservedAnalyses::NONE);
            let f = &m.functions[0];
            assert!(f.aux_calls.is_empty());
            assert!(f.insts.iter().any(|i| i.op == Opcode::VecMovemask));
            assert!(f.aux_eh.is_empty());
            for len in [0, 1, 2, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
                for needle in [0, 0x2f, 0xff] {
                    let fill = if needle == 0x2f { 0x2e } else { 0x55 };
                    let mut bytes = vec![fill; len];
                    check(&m, fid, &bytes, needle);
                    for pos in 0..len {
                        bytes[pos] = needle;
                        check(&m, fid, &bytes, needle);
                        if pos + 1 < len {
                            bytes[len - 1] = needle;
                            check(&m, fid, &bytes, needle);
                            bytes[len - 1] = fill;
                        }
                        bytes[pos] = fill;
                    }
                }
            }
        }
    }

    #[test]
    fn shared_pad_keeps_the_other_unwind_edge() {
        let (mut m, _) = fixture(Form::SharedPad);
        assert_eq!(optimize(&mut m, OptLevel::Aggressive), PreservedAnalyses::NONE);
        let f = &m.functions[0];
        assert_eq!(f.aux_calls.len(), 1);
        let entry = BlockId::new(0);
        let term = &f.insts[f.blocks[0].last_inst.index()];
        assert_eq!(term.op, Opcode::Invoke);
        let pad = BlockId::new(f.inst_raw_operands(term)[1]);
        assert_eq!(f.block_preds(pad), &[entry]);
        let phi = &f.insts[f.blocks[pad.index()].first_inst.index()];
        assert_eq!(phi.op, Opcode::Phi);
        assert_eq!(f.phi_incomings(phi).len(), 1);
        assert_eq!(f.phi_incomings(phi)[0].0, entry);
    }

    #[test]
    fn exact_symbol_and_abi() {
        for name in [
            NAME,
            "__RNvNtNtCsfPyaJjaLHKj_4core5slice6memchr14memchr_aligned",
            "_ZN4core5slice6memchr14memchr_aligned17h0123456789abcdefE",
            "core::slice::memchr::memchr_aligned",
            "_RNvNtNtCs123_4core5slice6memchr6memchr",
        ] {
            assert_eq!(search_dir(name), Some(SearchDir::Forward));
        }
        for name in [
            RNAME,
            "__RNvNtNtCsfPyaJjaLHKj_4core5slice6memchr15memrchr_aligned",
            "_ZN4core5slice6memchr15memrchr_aligned17h0123456789abcdefE",
            "core::slice::memchr::memrchr_aligned",
            "core::slice::memchr::memrchr",
            "_RNvNtNtCs123_4core5slice6memchr7memrchr",
        ] {
            assert_eq!(search_dir(name), Some(SearchDir::Reverse));
        }
        for name in [
            "memchr",
            "memrchr",
            "_RNvNtNtCs123_4core5slice6memchr14memchr_aligned.extra",
            "_RNvNtNtCs123_5other4core5slice6memchr14memchr_aligned",
        ] {
            assert_eq!(search_dir(name), None);
        }
        let (mut m, _) = fixture(Form::Call);
        let CallTarget::Direct(id) = m.functions[0].aux_calls[0].target else {
            unreachable!()
        };
        assert!(matches_callee(&m, id));
        m.extern_funcs[0].sig.params[0] = TypeId::I32;
        assert!(!matches_callee(&m, id));
        m.extern_funcs[0].sig.params[0] = TypeId::I8;
        m.extern_funcs[0].sig.returns[0] = TypeId::I32;
        assert!(!matches_callee(&m, id));
    }

    #[test]
    fn skips_unsupported_sites() {
        let (mut opaque, _) = fixture(Form::OpaqueUse);
        assert_eq!(optimize(&mut opaque, OptLevel::Aggressive), PreservedAnalyses::ALL);
        let (mut m, _) = fixture(Form::Call);
        assert_eq!(optimize(&mut m, OptLevel::Default), PreservedAnalyses::ALL);
        m.functions[0].blocks[0].cold = true;
        assert_eq!(optimize(&mut m, OptLevel::Aggressive), PreservedAnalyses::ALL);
        m.functions[0].blocks[0].cold = false;
        m.target = TargetSpec::parse("wasm32-unknown-unknown").unwrap();
        m.functions[0].meta.target_features = m.target.features;
        assert_eq!(optimize(&mut m, OptLevel::Aggressive), PreservedAnalyses::ALL);
        m.target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        m.functions[0].meta.target_features = m.target.features;
        assert_eq!(optimize(&mut m, OptLevel::Aggressive), PreservedAnalyses::NONE);
    }
}
