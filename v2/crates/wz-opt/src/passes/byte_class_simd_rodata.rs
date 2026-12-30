use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, Function, Inst, InstFlags, Module, Opcode, TypeId, ValueId};

use super::{def_inst, eval_scalar};
use crate::passes::util::{read_immutable_rodata_le_at, resolve_immutable_rodata_slice};

/// Returns `true` when `from_latch` (a `hdr` Phi's latch incoming) is a loop-local `Phi` or
/// `Select` that can preserve `phi` unchanged along at least one fast-path edge (e.g.,
/// `PathAndQuery::from_shared`'s `has_dot` flag, updated only on `'.'` while left unchanged
/// on all other URI path/query characters).
pub(super) fn is_cond_invariant_latch_val(
    func: &Function,
    phi: ValueId,
    from_latch: ValueId,
    loop_blocks: &FxHashSet<BlockId>,
) -> bool {
    let mut work = vec![from_latch];
    let mut seen: FxHashSet<ValueId> = FxHashSet::default();
    while let Some(v) = work.pop() {
        if v == phi {
            return true;
        }
        if !seen.insert(v) || seen.len() > 8 {
            continue;
        }
        let Some(meta) = func.value_meta(v) else {
            continue;
        };
        if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
            continue;
        }
        let def_bb = func.inst_links[meta.def as usize].block;
        if !loop_blocks.contains(&def_bb) {
            continue;
        }
        let inst = func.insts[meta.def as usize];
        match inst.op {
            Opcode::Phi => {
                for (_, inc) in func.phi_incomings(&inst) {
                    work.push(inc);
                }
            }
            Opcode::Select => {
                let ops = func.inst_raw_operands(&inst);
                if ops.len() >= 3 {
                    work.push(ValueId::new(ops[1]));
                    work.push(ValueId::new(ops[2]));
                }
            }
            _ => {}
        }
    }
    false
}

/// Checks whether a `CondInvariant` header Phi `phi` receives itself unmodified through
/// `from_latch` along the concrete trace `visited` ending at `prev -> latch` for byte `b`.
#[allow(clippy::too_many_arguments)]
pub(super) fn cond_inv_preserved(
    func: &Function,
    module: Option<&Module>,
    phi: ValueId,
    from_latch: ValueId,
    latch: BlockId,
    prev: BlockId,
    visited: &[BlockId],
    byte_val: ValueId,
    b: u8,
    memo: &mut FxHashMap<ValueId, (u128, u8)>,
) -> bool {
    let mut cur = from_latch;
    let mut cur_bb = latch;
    let mut cur_prev = prev;
    for _ in 0..8 {
        if cur == phi {
            return true;
        }
        let Some(inst) = def_inst(func, cur) else {
            return false;
        };
        let Some(meta) = func.value_meta(cur) else {
            return false;
        };
        let def_bb = func.inst_links[meta.def as usize].block;
        match inst.op {
            Opcode::Phi => {
                let pred_bb = if def_bb == cur_bb {
                    cur_prev
                } else if let Some(pos) = visited.iter().rposition(|&x| x == def_bb)
                    && pos > 0
                {
                    visited[pos - 1]
                } else {
                    return false;
                };
                let Some((_, inc)) = func
                    .phi_incomings(&inst)
                    .into_iter()
                    .find(|&(p, _)| p == pred_bb)
                else {
                    return false;
                };
                cur = inc;
                cur_bb = pred_bb;
                cur_prev = visited
                    .iter()
                    .rposition(|&x| x == pred_bb)
                    .and_then(|pos| pos.checked_sub(1).map(|p| visited[p]))
                    .unwrap_or(BlockId::INVALID);
            }
            Opcode::Select => {
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 3 {
                    return false;
                }
                let Some((cv, _)) = eval_scalar(func, module, ValueId::new(ops[0]), byte_val, b, memo, 0) else {
                    return false;
                };
                cur = ValueId::new(if (cv & 1) != 0 { ops[1] } else { ops[2] });
            }
            _ => return false,
        }
    }
    cur == phi
}

fn indexed_ptr(func: &Function, ptr: ValueId) -> Option<(ValueId, ValueId)> {
    let inst = def_inst(func, ptr)?;
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let [base, idx, ..] = *func.inst_raw_operands(&inst) else {
        return None;
    };
    Some((ValueId::new(base), ValueId::new(idx)))
}

fn byte_len(bits: u8) -> Option<usize> {
    matches!(bits, 8 | 16 | 32 | 64).then_some(usize::from(bits / 8))
}

pub(super) fn is_rodata_const_int_load(
    func: &Function,
    module: Option<&Module>,
    inst: &Inst,
) -> bool {
    if inst.op != Opcode::Load || inst.flags.contains(InstFlags::VOLATILE) {
        return false;
    }
    let Some(len) = func
        .value_type(inst.result)
        .and_then(TypeId::int_bits)
        .and_then(byte_len)
    else {
        return false;
    };
    let (Some(m), Some(&ptr)) = (module, func.inst_raw_operands(inst).first()) else {
        return false;
    };
    let Some((base, _)) = indexed_ptr(func, ValueId::new(ptr)) else {
        return false;
    };
    // Check the base here. The predicate evaluator checks each reachable index.
    resolve_immutable_rodata_slice(func, m, base, 0, len).is_some()
}

pub(super) fn eval_rodata_int(
    func: &Function,
    module: Option<&Module>,
    ptr: ValueId,
    out_w: u8,
    eval_idx: impl FnOnce(ValueId) -> Option<(u128, u8)>,
) -> Option<(u128, u8)> {
    let m = module?;
    let len = byte_len(out_w)?;
    let (base, idx) = indexed_ptr(func, ptr)?;
    let offset = usize::try_from(eval_idx(idx)?.0).ok()?;
    let value = read_immutable_rodata_le_at(func, m, base, offset, len)?;
    Some((value, out_w))
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, DataReloc, DataSection, FuncId, GlobalRef, ICmpPred, InstFlags, InterpConfig,
        InterpStatus, InterpValue, Interpreter, Module, ModuleBuilder, Opcode, OptLevel, TargetSpec,
        TypeId, verify_module,
    };

    use crate::passes::SwarToSimdPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    fn ascii_set_scan() -> (Module, FuncId) {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        // Controls, space, '%', '?', '\\', '`' and DEL.
        let mask: [u32; 4] = [u32::MAX, 0x8000_0021, 1 << 28, 0x8000_0001];
        let bytes = mask.into_iter().flat_map(u32::to_le_bytes).collect();
        let set = mb.add_data("ascii_set", 4, DataSection::Rodata, bytes);
        let fid = mb.declare_function(
            "scan",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(fid);
        let (src, len) = (b.param(0), b.param(1));
        let [entry, hdr, body, ascii, latch, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let table = b.addr_of_data(set);
        let zero = b.const_int(TypeId::I64, 0);
        let one = b.const_int(TypeId::I64, 1);
        b.jump(hdr);

        b.switch_to_block(hdr);
        let (phi, idx) = b.phi(TypeId::I64, &[(entry, zero)]);
        let more = b.icmp(ICmpPred::Ult, idx, len);
        b.branch(more, body, exit);

        b.switch_to_block(body);
        let ptr = b.ptr_offset(src, idx);
        let byte = b.load(ptr, TypeId::I8, 1);
        let limit = b.const_int(TypeId::I8, 128);
        let is_ascii = b.icmp(ICmpPred::Ult, byte, limit);
        b.branch(is_ascii, ascii, exit);

        b.switch_to_block(ascii);
        let wide = b.cast(Opcode::ZExt, byte, TypeId::I64);
        let five = b.const_int(TypeId::I64, 5);
        let two = b.const_int(TypeId::I64, 2);
        let chunk = b.binop(Opcode::LShr, InstFlags::NONE, wide, five);
        let offset = b.binop(Opcode::Shl, InstFlags::NONE, chunk, two);
        let addr = b.ptr_offset(table, offset);
        let word = b.load(addr, TypeId::I32, 4);
        let ch = b.cast(Opcode::ZExt, byte, TypeId::I32);
        let low = b.const_int(TypeId::I32, 31);
        let shift = b.binop(Opcode::And, InstFlags::NONE, ch, low);
        let bit0 = b.const_int(TypeId::I32, 1);
        let bit = b.binop(Opcode::Shl, InstFlags::NONE, bit0, shift);
        let masked = b.binop(Opcode::And, InstFlags::NONE, word, bit);
        let clear = b.const_int(TypeId::I32, 0);
        let hit = b.icmp(ICmpPred::Ne, masked, clear);
        b.branch(hit, exit, latch);

        b.switch_to_block(latch);
        let next = b.add(idx, one);
        b.add_phi_incoming(phi, latch, next);
        b.jump(hdr);
        b.switch_to_block(exit);
        b.ret(&[idx]);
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
    fn ascii_set_vectorizes_and_matches_scalar() {
        let (orig, fid) = ascii_set_scan();
        let mut opt = orig.clone();
        optimize(&mut opt);
        let f = opt.defined_func(fid).unwrap();
        assert!(f.insts.iter().any(|i| i.op == Opcode::VecSwizzle));

        let check = |input: &[u8]| {
            let run = |m: &Module| {
                let mut vm = Interpreter::new(m, InterpConfig::default());
                let buf = if input.is_empty() { &[0][..] } else { input };
                let p = vm.memory_mut().alloc_external(buf, 1, false);
                let args = [InterpValue::Ptr(p), InterpValue::i64(input.len() as i64)];
                vm.run(fid, &args).unwrap().status
            };
            let scalar = run(&orig);
            assert!(matches!(scalar, InterpStatus::Returned(_)));
            assert_eq!(run(&opt), scalar, "input={input:?}");
        };
        for byte in 0..=255 {
            let mut buf = [b'a'; 33];
            buf[15] = byte;
            check(&buf);
        }
        for len in [0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33] {
            let mut buf = vec![b'a'; len];
            check(&buf);
            if len != 0 {
                buf[len - 1] = b'%';
                check(&buf);
                buf[len - 1] = 0x80;
                check(&buf);
            }
        }
    }

    #[test]
    fn rejects_writable_relocated_or_truncated_masks() {
        let (mut truncated, fid) = ascii_set_scan();
        let mut writable = truncated.clone();
        writable.data_objects[0].section = DataSection::Data;
        writable.data_objects[0].writable = true;
        let mut relocated = truncated.clone();
        relocated.data_objects[0]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Func(fid), 0));
        truncated.data_objects[0].bytes.truncate(15);
        for mut m in [writable, relocated, truncated] {
            optimize(&mut m);
            let f = m.defined_func(fid).unwrap();
            assert!(!f.insts.iter().any(|i| i.op == Opcode::VecMovemask));
        }
    }

    #[test]
    fn path_and_query_rodata_lut_with_cond_invariant_flag_vectorizes_and_matches_scalar() {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        // Mirror `http::uri::path::PathAndQuery::from_shared`:
        // 0 = normal path byte (continue), 1 = '?' (query exit), 2 = '#' (frag exit),
        // 3 = '.' (set has_dot = 1 and continue), 4 = invalid byte (error exit).
        let mut lut = vec![4u8; 256];
        for b in b'a'..=b'z' { lut[usize::from(b)] = 0; }
        for b in b'A'..=b'Z' { lut[usize::from(b)] = 0; }
        for b in b'0'..=b'9' { lut[usize::from(b)] = 0; }
        for &b in b"/-_~" { lut[usize::from(b)] = 0; }
        lut[usize::from(b'?')] = 1;
        lut[usize::from(b'#')] = 2;
        lut[usize::from(b'.')] = 3;
        let tbl = mb.add_data("uri_path_lut", 1, DataSection::Rodata, lut);
        let fid = mb.declare_function(
            "scan_path_flags",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let (src, len) = (b.param(0), b.param(1));
            let [entry, hdr, chk_q, chk_f, chk_dot, set_dot, latch, exit_q, exit_f, exit_err, exit_eof] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let table = b.addr_of_data(tbl);
            let zero = b.const_int(TypeId::I64, 0);
            let one = b.const_int(TypeId::I64, 1);
            let c0 = b.const_int(TypeId::I8, 0);
            let c1 = b.const_int(TypeId::I8, 1);
            let c2 = b.const_int(TypeId::I8, 2);
            let c3 = b.const_int(TypeId::I8, 3);
            let empty = b.icmp(ICmpPred::Eq, len, zero);
            b.branch(empty, exit_eof, hdr);

            b.switch_to_block(hdr);
            let (idx_phi, idx) = b.phi(TypeId::I64, &[(entry, zero)]);
            let (dot_phi, has_dot) = b.phi(TypeId::I64, &[(entry, zero)]);
            let sp = b.ptr_offset(src, idx);
            let ch = b.load(sp, TypeId::I8, 1);
            let ch64 = b.cast(Opcode::ZExt, ch, TypeId::I64);
            let lp = b.ptr_offset(table, ch64);
            let cls = b.load(lp, TypeId::I8, 1);
            let is_ok = b.icmp(ICmpPred::Eq, cls, c0);
            b.branch(is_ok, latch, chk_q);

            b.switch_to_block(chk_q);
            let is_q = b.icmp(ICmpPred::Eq, cls, c1);
            b.branch(is_q, exit_q, chk_f);

            b.switch_to_block(chk_f);
            let is_f = b.icmp(ICmpPred::Eq, cls, c2);
            b.branch(is_f, exit_f, chk_dot);

            b.switch_to_block(chk_dot);
            let is_d = b.icmp(ICmpPred::Eq, cls, c3);
            b.branch(is_d, set_dot, exit_err);

            b.switch_to_block(set_dot);
            b.jump(latch);

            b.switch_to_block(latch);
            let (_, dot_next) = b.phi(TypeId::I64, &[(hdr, has_dot), (set_dot, one)]);
            let next_idx = b.add(idx, one);
            b.add_phi_incoming(idx_phi, latch, next_idx);
            b.add_phi_incoming(dot_phi, latch, dot_next);
            let more = b.icmp(ICmpPred::Ult, next_idx, len);
            b.branch(more, hdr, exit_eof);

            let pack = |b: &mut wz_ir::FunctionBuilder<'_>, kind: u128, pos: wz_ir::ValueId, dot: wz_ir::ValueId| {
                let k = b.const_int(TypeId::I64, kind << 32);
                let s16 = b.const_int(TypeId::I64, 16);
                let d = b.binop(Opcode::Shl, InstFlags::NONE, dot, s16);
                let t = b.binop(Opcode::Or, InstFlags::NONE, k, d);
                b.binop(Opcode::Or, InstFlags::NONE, t, pos)
            };
            b.switch_to_block(exit_q);
            let rq = pack(&mut b, 1, idx, has_dot);
            b.ret(&[rq]);
            b.switch_to_block(exit_f);
            let rf = pack(&mut b, 2, idx, has_dot);
            b.ret(&[rf]);
            b.switch_to_block(exit_err);
            let re = pack(&mut b, 4, idx, has_dot);
            b.ret(&[re]);
            b.switch_to_block(exit_eof);
            let (_, end_pos) = b.phi(TypeId::I64, &[(entry, zero), (latch, next_idx)]);
            let (_, end_dot) = b.phi(TypeId::I64, &[(entry, zero), (latch, dot_next)]);
            let r0 = pack(&mut b, 0, end_pos, end_dot);
            b.ret(&[r0]);
            b.finish();
        }
        let orig = mb.finish();
        let mut opt = orig.clone();
        optimize(&mut opt);
        let f = opt.defined_func(fid).unwrap();
        assert!(f.insts.iter().any(|i| i.op == Opcode::VecSwizzle));

        let cases: &[&[u8]] = &[
            b"",
            b"/",
            b"/a/b/c",
            b"/api/v1/users/profile/settings/list",
            b"/api/v1/users/profile/settings.json",
            b"/api/v1.2/users/profile/settings?id=42",
            b"/api/v1/users/profile/settings?id=42",
            b"/api/v1/users/profile/settings#frag",
            b"/api/v1/users/profile/bad space",
            b"/api/v1/users/profile/\x80nonascii",
            b"...................",
            b"/0123456789abcdef.0123456789abcdef?q",
        ];
        for s in cases {
            let run = |m: &Module| {
                let mut vm = Interpreter::new(m, InterpConfig::default());
                let buf = if s.is_empty() { &[0][..] } else { *s };
                let p = vm.memory_mut().alloc_external(buf, 1, false);
                vm.run(fid, &[InterpValue::Ptr(p), InterpValue::i64(s.len() as i64)])
                    .unwrap()
                    .status
            };
            assert_eq!(run(&opt), run(&orig), "mismatch for {:?}", String::from_utf8_lossy(s));
        }
    }
}
