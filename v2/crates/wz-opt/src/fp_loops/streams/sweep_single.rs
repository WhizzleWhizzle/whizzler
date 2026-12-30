//! Single-array 2D rectangular ping-pong buffer alternation (`sweep_single`).
//!
//! Recognizes nested time-stepping loops of the form:
//! ```text
//! for step in lo..hi {              // even trip count >= 8
//!     for y in y0..y1 {
//!         for x in x0..x1 {
//!             b[y*P + x] = stencil(a[y*P + x + d_k]);
//!         }
//!     }
//!     for y in y0..y1 {             // 2D rectangular interior copy back
//!         for x in x0..x1 {
//!             a[y*P + x] = b[y*P + x];
//!         }
//!     }
//! }
//! ```
//! When scratch array `b` is never read outside the outer loop (only initialized before and
//! deallocated afterwards), copies `a[0..size] -> b[0..size]` ONCE before the outer loop to
//! establish identical borders and alternates `(in, out) = (a, b) <-> (b, a)` across all
//! `hi - lo` steps using 4-wide `V256_F64` (x86-64) or 2-wide `V128_F64` (ARM64) with ONE
//! outer non-overlap guard — eliminating 100% of the per-step copy-back sweeps and per-row
//! alias guards while remaining 100% bit-exact.

use super::*;
use crate::analysis::{ColdTierMap, LoopForest};
use crate::passes::util::value_use_counts;
use wz_ir::FunctionBuilder;

struct Rect2D {
    header: BlockId,
    latch: BlockId,
    origin: ValueId,
    y_lo: u128,
    y_hi: u128,
    x_lo: u128,
    x_hi: u128,
    pitch: u128,
}

struct SingleSweepPlan {
    grid: StreamPlan,
    rows: Rect2D,
    outer_pre: BlockId,
    outer_header: BlockId,
    outer_latch: BlockId,
    outer_exit: BlockId,
    step_ty: TypeId,
    steps: u128,
    size: u128,
    buf_a: ValueId,
    buf_b: ValueId,
    /// `(orig_ptr, byte_offset_from_buf_start_at_first_cell)` for all reads + dst of `grid`.
    dst_byte_off: u128,
    read_streams: Vec<(ValueId, u128)>,
}

fn parts(f: &Function, ptr: ValueId) -> Option<(ValueId, ValueId)> {
    let (base, idx, 3) = fields::parts(f, def(f, ptr)?)? else {
        return None;
    };
    Some((base, idx))
}

fn jump_to(f: &Function, bb: BlockId, to: BlockId) -> bool {
    let j = f.insts[f.blocks[bb.index()].last_inst.index()];
    j.op == Opcode::Jump && f.inst_raw_operands(&j) == [to.raw()]
}

fn analyze_rect(f: &Function, g: &CfgInfo, lp: &LoopInfo, p: &StreamPlan) -> Option<Rect2D> {
    let header = lp.preheader?;
    let &[_, _, exit] = f.inst_raw_operands(&f.insts[f.blocks[p.latch.index()].last_inst.index()])
    else {
        return None;
    };
    let latch = BlockId::new(exit);
    if p.second.is_some()
        || g.preds(header).len() != 2
        || g.preds(latch) != [p.latch]
        || [header, latch]
            .iter()
            .any(|b| f.blocks[b.index()].region.is_valid())
    {
        return None;
    }
    let code = |bb| {
        f.block_insts(bb)
            .take(5)
            .map(|id| f.insts[id.index()])
            .collect::<Vec<_>>()
    };
    let [phi, advance, shift, jump] = code(header)[..] else {
        return None;
    };
    let [test, br] = code(latch)[..] else {
        return None;
    };
    if phi.op != Opcode::Phi
        || f.value_type(phi.result) != Some(I)
        || shift.op != Opcode::Shl
        || jump.op != Opcode::Jump
        || f.inst_raw_operands(&jump) != [p.header.raw()]
        || br.op != Opcode::Branch
        || test.op != Opcode::ICmp
        || test.aux != ICmpPred::Slt as u16
        || [phi, advance, shift, jump, test, br]
            .iter()
            .any(|i| i.flags != InstFlags::NONE)
    {
        return None;
    }
    let &[cond, back, done] = f.inst_raw_operands(&br) else {
        return None;
    };
    if cond != test.result.raw()
        || back != header.raw()
        || done == back
        || done == exit
        || lp.blocks.contains(&BlockId::new(done))
    {
        return None;
    }
    let row = phi.result;
    let next = incoming(f, phi, latch)?;
    let entry = *g.preds(header).iter().find(|&&b| b != latch)?;
    let first = incoming(f, phi, entry)?;
    let (x, one) = binary(f, next, Opcode::Add)?;
    let (y, k) = binary(f, shift.result, Opcode::Shl)?;
    let (n, limit) = binary(f, test.result, Opcode::ICmp)?;
    if advance.result != next
        || x != row
        || y != row
        || n != next
        || const_int_of(f, one)? != (1, 64)
    {
        return None;
    }
    let k = const_int_of(f, k)?.0;
    let y_lo = const_int_of(f, first)?.0;
    let y_hi = const_int_of(f, limit)?.0;
    let x_lo = const_int_of(f, p.first)?.0;
    let x_hi = const_int_of(f, p.end)?.0;
    let width = x_hi.checked_sub(x_lo)?;
    if k > 19 || y_hi > 1_048_576 || y_hi < y_lo + 4 || width < 8 || !width.is_multiple_of(2) {
        return None;
    }
    let pitch = 1u128 << k;
    if x_hi > pitch || y_hi * pitch > 1_048_576 {
        return None;
    }
    let center = |idx| {
        binary(f, idx, Opcode::Add).is_some_and(|(a, b)| {
            (a == p.iv && b == shift.result) || (a == shift.result && b == p.iv)
        })
    };
    let index = |v| {
        center(v)
            || [Opcode::Add, Opcode::Sub].iter().any(|&op| {
                binary(f, v, op).is_some_and(|(a, b)| center(a) && const_int_of(f, b).is_some())
            })
    };
    if p.checks
        .iter()
        .any(|&(v, b)| !index(v) || [row, next, shift.result].contains(&b))
        || p.unchecked.iter().any(|&v| !index(v))
    {
        return None;
    }
    Some(Rect2D {
        header,
        latch,
        origin: shift.result,
        y_lo,
        y_hi,
        x_lo,
        x_hi,
        pitch,
    })
}

/// Proves that `buf_b` is a locally allocated buffer (`___rust_alloc` / `___rust_alloc_zeroed`)
/// that is NEVER read outside `outer_blocks` and never escapes (only `ICmp`, `___rust_dealloc`,
/// or `Load`/`Store` strictly inside `outer_blocks`).
fn scratch_buf_dead_outside(
    f: &Function,
    module: Option<&Module>,
    outer_blocks: &FxHashSet<BlockId>,
    buf_b: ValueId,
) -> bool {
    let Some(bdef) = def(f, buf_b) else {
        return false;
    };
    if bdef.op != Opcode::Call {
        return false;
    }
    let Some(cd) = f.aux_calls.get(bdef.aux as usize) else {
        return false;
    };
    let wz_ir::CallTarget::Direct(callee) = cd.target else {
        return false;
    };
    let Some(name) = module.and_then(|m| m.func_name(callee)) else {
        return false;
    };
    if !(name.ends_with("___rust_alloc")
        || name.ends_with("___rust_alloc_zeroed")
        || name.ends_with("__rust_alloc")
        || name.ends_with("__rust_alloc_zeroed"))
    {
        return false;
    }
    let mut tracked: FxHashSet<ValueId> = FxHashSet::default();
    tracked.insert(buf_b);
    let mut changed = true;
    while changed {
        changed = false;
        for bi in 0..f.blocks.len() {
            let bb = BlockId::from_usize(bi);
            let in_outer = outer_blocks.contains(&bb);
            for iid in f.block_insts(bb) {
                let ins = f.insts[iid.index()];
                let ops = f.inst_raw_operands(&ins);
                let mut uses = false;
                for_each_inst_value_use(f, &ins, |v| uses |= tracked.contains(&v));
                if !uses {
                    continue;
                }
                match ins.op {
                    Opcode::PtrOffset if ops.len() >= 2 && tracked.contains(&ValueId::new(ops[0])) => {
                        if ins.result.is_valid() && tracked.insert(ins.result) {
                            changed = true;
                        }
                    }
                    Opcode::Bitcast => {
                        if ins.result.is_valid() && tracked.insert(ins.result) {
                            changed = true;
                        }
                    }
                    Opcode::ICmp => {}
                    Opcode::Load if in_outer => {}
                    Opcode::Store if ops.len() >= 2 && !tracked.contains(&ValueId::new(ops[1])) => {}
                    Opcode::Memset if !ops.is_empty() && tracked.contains(&ValueId::new(ops[0])) => {}
                    Opcode::Call if !in_outer => {
                        let ok = f
                            .aux_calls
                            .get(ins.aux as usize)
                            .and_then(|c| match c.target {
                                wz_ir::CallTarget::Direct(cid) => module.and_then(|m| m.func_name(cid)),
                                _ => None,
                            })
                            .is_some_and(|n| {
                                n.ends_with("___rust_dealloc") || n.ends_with("__rust_dealloc")
                            });
                        if !ok {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
        }
    }
    true
}

fn analyze_single(
    f: &Function,
    module: Option<&Module>,
    g: &CfgInfo,
    loops: &LoopForest,
    lp: &LoopInfo,
) -> Option<SingleSweepPlan> {
    let mid = &loops.loops[lp.parent?.index()];
    let outer = &loops.loops[mid.parent?.index()];
    if mid.children.len() != 1
        || outer.children.len() != 2
        || outer.blocks.len() > 24
        || outer
            .blocks
            .iter()
            .any(|&bb| f.blocks[bb.index()].region.is_valid())
    {
        return None;
    }
    let grid = analyze(f, g, lp)?;
    let rows = analyze_rect(f, g, lp, &grid)?;

    // Second child of `outer` must be a 2D rectangular copy loop matching `rows` exactly.
    let copy_mid_id = *outer.children.iter().find(|&&id| id != mid.id)?;
    let copy_mid = &loops.loops[copy_mid_id.index()];
    if copy_mid.children.len() != 1 {
        return None;
    }
    let copy_inner = &loops.loops[copy_mid.children[0].index()];
    let copy_grid = analyze(f, g, copy_inner)?;
    let copy_rows = analyze_rect(f, g, copy_inner, &copy_grid)?;

    let outer_header = outer.header;
    let &[outer_latch] = outer.latches.as_slice() else {
        return None;
    };
    let outer_pre = outer.preheader?;
    let link = copy_mid.preheader?;
    if mid.header != rows.header
        || copy_mid.header != copy_rows.header
        || !jump_to(f, outer_header, rows.header)
        || g.preds(link) != [rows.latch]
        || f.block_insts(link).count() != 1
        || !jump_to(f, link, copy_rows.header)
        || g.preds(outer_latch) != [copy_rows.latch]
        || g.preds(outer_header).len() != 2
        || copy_rows.y_lo != rows.y_lo
        || copy_rows.y_hi != rows.y_hi
        || copy_rows.x_lo != rows.x_lo
        || copy_rows.x_hi != rows.x_hi
        || copy_rows.pitch != rows.pitch
        || copy_grid.ops.len() != 1
        || copy_grid.ops[0].op != Opcode::Load
        || copy_grid.reads.len() != 1
        || !copy_grid.reads[0].1
    {
        return None;
    }

    // Verify outer time loop has even constant trip count >= 8 and no other loop-carried state.
    let code = |bb| {
        f.block_insts(bb)
            .take(4)
            .map(|id| f.insts[id.index()])
            .collect::<Vec<_>>()
    };
    let [phi, inc, _] = code(outer_header)[..] else {
        return None;
    };
    let [cmp, br] = code(outer_latch)[..] else {
        return None;
    };
    let iv = phi.result;
    let step_ty = f.value_type(iv)?;
    let next = inc.result;
    let &[cond, back, exit_raw] = f.inst_raw_operands(&br) else {
        return None;
    };
    let outer_exit = BlockId::new(exit_raw);
    if phi.op != Opcode::Phi
        || !matches!(step_ty, TypeId::I32 | I)
        || incoming(f, phi, outer_latch)? != next
        || br.op != Opcode::Branch
        || cmp.aux != ICmpPred::Slt as u16
        || cond != cmp.result.raw()
        || back != outer_header.raw()
        || outer.blocks.contains(&outer_exit)
    {
        return None;
    }
    let (x, one) = binary(f, next, Opcode::Add)?;
    let (y, end) = binary(f, cmp.result, Opcode::ICmp)?;
    let start = incoming(f, phi, outer_pre)?;
    let lo = const_int_of(f, start)?.0;
    let hi = const_int_of(f, end)?.0;
    let steps = hi.checked_sub(lo)?;
    if x != iv
        || y != next
        || const_int_of(f, one)?.0 != 1
        || steps < 8
        || !steps.is_multiple_of(2)
        || hi > 1_048_576
    {
        return None;
    }
    let uses = value_use_counts(f);
    if uses[iv.index()] != 1 || uses[next.index()] != 2 {
        return None;
    }

    // Match arrays: stencil writes `buf_b[center]` from `buf_a[center + off]`, copy writes
    // `buf_a[center] = buf_b[center]`.
    let center_of = |idx, iv_v: ValueId, orig_v: ValueId| {
        binary(f, idx, Opcode::Add)
            .is_some_and(|(a, b)| (a == iv_v && b == orig_v) || (a == orig_v && b == iv_v))
    };
    let (buf_b, dst_idx) = parts(f, grid.dst)?;
    if !center_of(dst_idx, grid.iv, rows.origin) {
        return None;
    }
    let (copy_dst_buf, copy_dst_idx) = parts(f, copy_grid.dst)?;
    let (copy_src_buf, copy_src_idx) = parts(f, copy_grid.reads[0].0)?;
    if !center_of(copy_dst_idx, copy_grid.iv, copy_rows.origin)
        || !center_of(copy_src_idx, copy_grid.iv, copy_rows.origin)
        || copy_src_buf != buf_b
        || copy_dst_buf == buf_b
    {
        return None;
    }
    let buf_a = copy_dst_buf;

    // Verify all varying reads in `grid` are affine offsets of `buf_a[center + off]` within `[0..size)`.
    let size = (rows.y_hi + 1) * rows.pitch;
    let first_cell = rows.y_lo * rows.pitch + rows.x_lo;
    let span = (rows.y_hi - rows.y_lo - 1) * rows.pitch + (rows.x_hi - rows.x_lo);
    if first_cell + span > size {
        return None;
    }
    let mut read_streams = Vec::new();
    for &(ptr, varying) in &grid.reads {
        if !varying {
            return None;
        }
        let (arr, idx) = parts(f, ptr)?;
        if arr != buf_a {
            return None;
        }
        let offset: i128 = if center_of(idx, grid.iv, rows.origin) {
            0
        } else {
            [Opcode::Add, Opcode::Sub].into_iter().find_map(|op| {
                let (c, k) = binary(f, idx, op)?;
                let k = const_int_of(f, k)?.0 as i64 as i128;
                center_of(c, grid.iv, rows.origin).then_some(if op == Opcode::Add { k } else { -k })
            })?
        };
        let base_elem = u128::try_from(first_cell as i128 + offset).ok()?;
        if base_elem + span > size {
            return None;
        }
        read_streams.push((ptr, base_elem * 8));
    }
    if grid.checks.iter().any(|&(idx, _)| {
        !read_streams
            .iter()
            .any(|&(ptr, _)| parts(f, ptr).is_some_and(|(_, i)| i == idx))
            && idx != dst_idx
    }) {
        return None;
    }

    // Prove `buf_b` is a locally allocated buffer never read after `outer` exits, and verify
    // `buf_a` is also a distinct allocation (so `buf_a` and `buf_b` have full size `size*8`).
    let outer_set: FxHashSet<BlockId> = outer.blocks.iter().copied().collect();
    if !scratch_buf_dead_outside(f, module, &outer_set, buf_b) {
        return None;
    }
    // Check `buf_a` is also proven readable for `size * 8` bytes (no out-of-bounds initial copy).
    let needed_bytes = u64::try_from(size * 8).ok()?;
    if crate::pipeline::fp_loops::scan::proven_readable_bytes(f, module, g, buf_a) < needed_bytes
        || crate::pipeline::fp_loops::scan::proven_readable_bytes(f, module, g, buf_b) < needed_bytes
    {
        return None;
    }

    Some(SingleSweepPlan {
        grid,
        rows,
        outer_pre,
        outer_header,
        outer_latch,
        outer_exit,
        step_ty,
        steps,
        size,
        buf_a,
        buf_b,
        dst_byte_off: first_cell * 8,
        read_streams,
    })
}

fn emit_single_sweep(f: &mut Function, p: SingleSweepPlan, arch: wz_target::Arch) {
    let wide = arch == wz_target::Arch::X86_64;
    let vec_ty = if wide { TypeId::V256_F64 } else { V };
    let vlanes = if wide { 4u128 } else { 2u128 };
    let vbytes = vlanes * 8;
    let width = p.rows.x_hi - p.rows.x_lo;
    let vec_elems = (width / vlanes) * vlanes;
    let tail_elems = width - vec_elems;

    let [guard_bb, copy_bb, step_bb, row_bb, vec_bb, tail_bb, row_latch_bb, step_latch_bb] =
        std::array::from_fn(|_| f.create_block());

    replace_terminator_target(f, p.outer_pre, p.outer_header, guard_bb);
    // Keep original `outer_header` as the fallback if runtime non-overlap guard ever fails.
    rename_phi_pred(f, p.outer_header, p.outer_pre, guard_bb);

    let (
        c_zero,
        c_vbytes,
        c_vec_bytes,
        c_pitch_bytes,
        c_stop_bytes,
        c_steps,
        c_one_step,
        in_buf,
        out_buf,
        step_phi,
        row_off_phi,
        col_phi,
        vec_guard_inst,
    ) = {
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(guard_bb);
        let c_zero = b.const_int(I, 0);
        let c_vbytes = b.const_int(I, vbytes);
        let c_vec_bytes = b.const_int(I, vec_elems * 8);
        let c_pitch_bytes = b.const_int(I, p.rows.pitch * 8);
        let c_stop_bytes = b.const_int(I, p.rows.pitch * (p.rows.y_hi - p.rows.y_lo) * 8);
        let c_size_bytes = b.const_int(I, p.size * 8);
        let c_steps = b.const_int(p.step_ty, p.steps);
        let c_one_step = b.const_int(p.step_ty, 1);
        let c_zero_step = b.const_int(p.step_ty, 0);
        let c_size_elems = b.const_int(I, p.size);
        let c_mask = b.const_int(I, (1u128 << 56) - 1);
        let c_span_m1 = b.const_int(I, p.size * 8 - 1);
        let c_both_m1 = b.const_int(I, p.size * 16 - 1);

        // One-time non-overlap & bounds check before the entire time-stepping loop.
        let ia = b.cast(Opcode::PtrToInt, p.buf_a, I);
        let ib = b.cast(Opcode::PtrToInt, p.buf_b, I);
        let diff = b.binop(Opcode::Sub, InstFlags::NONE, ia, ib);
        let shifted = b.binop(Opcode::Add, InstFlags::NONE, diff, c_span_m1);
        let dist = b.binop(Opcode::And, InstFlags::NONE, shifted, c_mask);
        let mut ok = b.icmp(ICmpPred::Uge, dist, c_both_m1);
        for &(_, bound) in &p.grid.checks {
            let valid = b.icmp(ICmpPred::Uge, bound, c_size_elems);
            ok = b.binop(Opcode::And, InstFlags::NONE, ok, valid);
        }
        b.branch(ok, copy_bb, p.outer_header);
        b.set_branch_weight(guard_bb, 64, 1);

        // One-time border/grid sync: copy `buf_a[0..size*8] -> buf_b[0..size*8]` in 32-byte chunks.
        b.switch_to_block(copy_bb);
        let (cp_phi, cp_off) = b.phi(I, &[(guard_bb, c_zero)]);
        let src_p = b.ptr_offset(p.buf_a, cp_off);
        let dst_p = b.ptr_offset(p.buf_b, cp_off);
        let v_cp = b.load(src_p, vec_ty, 8);
        b.store(dst_p, v_cp, 8);
        let cp_next = b.binop(Opcode::Add, InstFlags::NONE, cp_off, c_vbytes);
        b.add_phi_incoming(cp_phi, copy_bb, cp_next);
        let cp_more = b.icmp(ICmpPred::Ult, cp_next, c_size_bytes);
        b.branch(cp_more, copy_bb, step_bb);
        b.set_branch_weight(copy_bb, 64, 1);

        // Ping-pong step loop: `(in_buf, out_buf)` swaps every step; after even `steps`,
        // final output resides directly in `buf_a`.
        b.switch_to_block(step_bb);
        let (step_phi, _step_val) = b.phi(p.step_ty, &[(copy_bb, c_zero_step)]);
        let (in_phi, in_buf) = b.phi(TypeId::PTR, &[(copy_bb, p.buf_a)]);
        let (out_phi, out_buf) = b.phi(TypeId::PTR, &[(copy_bb, p.buf_b)]);
        b.add_phi_incoming(in_phi, step_latch_bb, out_buf);
        b.add_phi_incoming(out_phi, step_latch_bb, in_buf);
        b.jump(row_bb);

        b.switch_to_block(row_bb);
        let (row_off_phi, row_off) = b.phi(I, &[(step_bb, c_zero)]);
        let row_vec_end = b.binop(Opcode::Add, InstFlags::NONE, row_off, c_vec_bytes);
        b.jump(vec_bb);

        b.switch_to_block(vec_bb);
        let (col_phi, col) = b.phi(I, &[(row_bb, row_off)]);
        let col_next = b.binop(Opcode::Add, InstFlags::NONE, col, c_vbytes);
        b.add_phi_incoming(col_phi, vec_bb, col_next);
        let vec_more = b.icmp(ICmpPred::Ult, col_next, row_vec_end);
        let vec_guard_inst = b.branch(vec_more, vec_bb, tail_bb);
        b.set_branch_weight(vec_bb, 16, 1);

        (
            c_zero,
            c_vbytes,
            c_vec_bytes,
            c_pitch_bytes,
            c_stop_bytes,
            c_steps,
            c_one_step,
            in_buf,
            out_buf,
            step_phi,
            row_off_phi,
            col,
            vec_guard_inst,
        )
    };
    let _ = (c_zero, c_vbytes, c_vec_bytes);

    // Emit step-invariant base pointers in `step_bb` before its `Jump(row_bb)`.
    let step_jmp = f.blocks[step_bb.index()].last_inst;
    let guard_term = f.blocks[guard_bb.index()].last_inst;
    let mut remap: FxHashMap<u32, ValueId> = FxHashMap::default();
    let dst_delta = insert_const_int_before(f, guard_term, I, p.dst_byte_off);
    let dst_stream = before(
        f,
        step_jmp,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[out_buf.raw(), dst_delta.raw()],
        0,
    );
    remap.insert(p.grid.dst.raw(), dst_stream);
    for &(orig_ptr, byte_off) in &p.read_streams {
        let delta = insert_const_int_before(f, guard_term, I, byte_off);
        let ptr = before(
            f,
            step_jmp,
            Opcode::PtrOffset,
            TypeId::PTR,
            &[in_buf.raw(), delta.raw()],
            0,
        );
        remap.insert(orig_ptr.raw(), ptr);
    }

    // Emit vectorized stencil body right before `vec_guard_inst` (which is at the end of `vec_bb`,
    // wait: `col_next` is right before `vec_more` before `vec_guard_inst`, so placing `body` right
    // before `vec_guard_inst` reads `col_phi` cleanly!).
    body(f, &p.grid, guard_term, vec_guard_inst, col_phi, 1, &remap, vec_ty);

    // Emit exact scalar tail (`0..vlanes-1` remaining elements at end of each row) in `tail_bb`,
    // then advance row and step.
    let row_off_val = f.insts[row_off_phi.index()].result;
    let tail_jmp = {
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(tail_bb);
        b.jump(row_latch_bb)
    };
    for t in 0..tail_elems {
        let t_off = insert_const_int_before(f, guard_term, I, (vec_elems + t) * 8);
        let elem_off = before(
            f,
            tail_jmp,
            Opcode::Add,
            I,
            &[row_off_val.raw(), t_off.raw()],
            0,
        );
        body(f, &p.grid, guard_term, tail_jmp, elem_off, 1, &remap, TypeId::F64);
    }

    let step_val = f.insts[step_phi.index()].result;
    {
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(row_latch_bb);
        let next_row = b.binop(Opcode::Add, InstFlags::NONE, row_off_val, c_pitch_bytes);
        b.add_phi_incoming(row_off_phi, row_latch_bb, next_row);
        let more_rows = b.icmp(ICmpPred::Ult, next_row, c_stop_bytes);
        b.branch(more_rows, row_bb, step_latch_bb);
        b.set_branch_weight(row_latch_bb, 64, 1);

        b.switch_to_block(step_latch_bb);
        let next_step = b.binop(Opcode::Add, InstFlags::NONE, step_val, c_one_step);
        b.add_phi_incoming(step_phi, step_latch_bb, next_step);
        let more_steps = b.icmp(ICmpPred::Ult, next_step, c_steps);
        b.branch(more_steps, step_bb, p.outer_exit);
        b.set_branch_weight(step_latch_bb, 64, 1);
    }
    let _ = p.outer_latch;
}

pub(super) fn run(
    f: &mut Function,
    module: Option<&Module>,
    g: &CfgInfo,
    loops: &LoopForest,
    tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> bool {
    for lp in &loops.loops {
        if lp.depth >= 3
            && lp.children.is_empty()
            && tiers.tier(lp.header) == crate::Tier::Hot
            && !f.blocks[lp.header.index()].cold
            && allow_loop_expansion(cfg.level, crate::Tier::Hot, 256, 960)
            && let Some(plan) = analyze_single(f, module, g, loops, lp)
        {
            emit_single_sweep(f, plan, cfg.target.target.arch);
            return true;
        }
    }
    false
}
