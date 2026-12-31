//! 16-lane AArch64 NEON ASCII + inline BMP UTF-8 narrowing fast path (`u16 -> u8`) for
//! `alloc::string::String::from_utf16`.
//!
//! Recognizes direct `Call`/`Invoke` sites targeting Rust's `alloc::string::String::from_utf16`
//! (`(&[u16]) -> Result<String, FromUtf16Error>`, SRet 24-byte `{cap, ptr, len}`) when
//! `___rust_alloc` and `___rust_dealloc` (and optionally `___rust_realloc`) are present in the
//! module.
//!
//! For slices with `16 <= len <= (1 << 28)`, allocates `len` bytes once (`align = 1`) and runs
//! a 16-lane NEON loop:
//!   `v0, v1 = Load(V128_I16, src + 0/16)` -> `or8 = Bitcast(Or(v0, v1), V128_I8)` ->
//!   `cmhs.16b(or8, [0x80, 0x01, ...])` -> `VecMovemask` (`shrn.8b #4; fmov; cbnz`) ->
//!   if all-ASCII, `VecShuffle(v0, v1, UZP1_16B)` (`uzp1.16b`) -> `Store(V128_I8)`.
//!
//! When `___rust_realloc` is available and a non-ASCII BMP scalar (`0x80..=0xD7FF` or
//! `0xE000..=0xFFFF`, such as `'é'` or `'☕'`) appears, drains leading ASCII scalars, grows the
//! buffer on demand via `___rust_realloc`, emits exact 2-byte or 3-byte UTF-8 inline, and
//! resumes the 16-lane NEON loop whenever the next unit is ASCII and `>= 16` units remain.
//! Surrogates (`0xD800..=0xDFFF`), null allocations, capacity overflow, or missing `realloc`
//! free the temporary buffer with its exact current capacity and fall back cleanly to the
//! original `String::from_utf16` call, preserving 100% bit-exactness on arbitrary UTF-16.

use wz_ir::{
    BlockId, CallData, CallTarget, ConstData, FuncId, Function, ICmpPred, Inst, InstFlags, InstId,
    Module, Opcode, ShuffleMask, Signature, TypeId, ValueFlags, ValueId,
};
use wz_target::{Arch, CallingConv, OptLevel};

use crate::analysis::{AllocatorKind, classify_callee_allocator};
use crate::passes::util::split_block_before;
use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig, PreservedAnalyses};

const MIN_NEON_UTF16_LEN: u128 = 16;
const MAX_NEON_UTF16_LEN: u128 = 1 << 28;
const MAX_GROW_CAP: u128 = 1 << 29;
const UZP1_16B: [u8; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];
const ASCII_U16_BYTE_THRESH: [u8; 16] = [
    0x80, 0x01, 0x80, 0x01, 0x80, 0x01, 0x80, 0x01, 0x80, 0x01, 0x80, 0x01, 0x80, 0x01, 0x80, 0x01,
];

fn strip_wzm_suffix(name: &str) -> &str {
    let Some((prefix, rest)) = name.rsplit_once("__wzm") else {
        return name;
    };
    let Some((m_digits, tail)) = rest.split_once('_') else {
        return name;
    };
    if m_digits.is_empty() || !m_digits.bytes().all(|b| b.is_ascii_digit()) {
        return name;
    }
    let Some(after_tag) = tail.strip_prefix('f') else {
        return name;
    };
    let ok = match after_tag.split_once('_') {
        Some((a, b)) => {
            !a.is_empty()
                && !b.is_empty()
                && a.bytes().all(|c| c.is_ascii_digit())
                && b.bytes().all(|c| c.is_ascii_digit())
        }
        None => !after_tag.is_empty() && after_tag.bytes().all(|c| c.is_ascii_digit()),
    };
    if ok { prefix } else { name }
}

fn disamb(s: &str) -> Option<&str> {
    let (hash, rest) = s.split_once('_')?;
    (hash.len() <= 11 && hash.bytes().all(|b| b.is_ascii_alphanumeric())).then_some(rest)
}

fn rust_name(name: &str) -> Option<&str> {
    let clean = strip_wzm_suffix(name);
    clean.strip_prefix("_R").or_else(|| clean.strip_prefix("__R"))
}

fn is_string_from_utf16_sig(name: &str, sig: &Signature) -> bool {
    if sig.calling_conv != CallingConv::Rust
        || sig.variadic
        || sig.params.as_slice() != [TypeId::PTR, TypeId::PTR, TypeId::I64]
        || !sig.returns.is_empty()
        || !matches!(sig.sret_index(), None | Some(0))
    {
        return false;
    }
    let Some(rest) = rust_name(name).and_then(|s| s.strip_prefix("NvMNtCs")).and_then(disamb)
    else {
        return false;
    };
    rest == "5alloc6stringNtB2_6String10from_utf16"
}

fn find_rust_allocators(module: &Module) -> Option<(FuncId, FuncId, Option<FuncId>)> {
    let mut alloc_id: Option<FuncId> = None;
    let mut dealloc_id: Option<FuncId> = None;
    let mut realloc_id: Option<FuncId> = None;

    let mut check = |fid: FuncId, sig: &Signature| {
        if sig.variadic {
            return;
        }
        match classify_callee_allocator(module, fid) {
            Some(AllocatorKind::Alloc)
                if alloc_id.is_none()
                    && sig.params.as_slice() == [TypeId::I64, TypeId::I64]
                    && sig.returns.as_slice() == [TypeId::PTR] =>
            {
                alloc_id = Some(fid);
            }
            Some(AllocatorKind::Dealloc)
                if dealloc_id.is_none()
                    && sig.params.as_slice() == [TypeId::PTR, TypeId::I64, TypeId::I64]
                    && sig.returns.is_empty() =>
            {
                dealloc_id = Some(fid);
            }
            Some(AllocatorKind::Realloc)
                if realloc_id.is_none()
                    && sig.params.as_slice() == [TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64]
                    && sig.returns.as_slice() == [TypeId::PTR] =>
            {
                realloc_id = Some(fid);
            }
            _ => {}
        }
    };

    for ef in &module.extern_funcs {
        check(ef.id, &ef.sig);
    }
    for f in &module.functions {
        check(f.id, &f.sig);
    }
    Some((alloc_id?, dealloc_id?, realloc_id))
}

fn append_val(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    ty: TypeId,
    words: &[u32],
    aux: u16,
    flags: ValueFlags,
) -> (InstId, ValueId) {
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, flags);
    let (ops_start, ops_len) = func.push_operands(words);
    let iid = func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: vid,
            ops_start,
            ops_len,
            aux,
        },
    );
    func.values[vid.index()].def = iid.raw();
    (iid, vid)
}

fn append_void(func: &mut Function, bb: BlockId, op: Opcode, words: &[u32], aux: u16) -> InstId {
    let (ops_start, ops_len) = func.push_operands(words);
    func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux,
        },
    )
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, val: u128) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(val));
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn append_const_zero(func: &mut Function, bb: BlockId, ty: TypeId) -> ValueId {
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstZero,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn append_const_vec_bytes16(func: &mut Function, bb: BlockId, src: [u8; 16]) -> ValueId {
    let mut bytes = [0u8; 64];
    bytes[..16].copy_from_slice(&src);
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Vec { bytes, len: 16 });
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, TypeId::V128_I8, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstVec,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn add_phi_inc(func: &mut Function, phi_iid: InstId, pred: BlockId, val: ValueId) {
    let mut incs = func.phi_incomings(&func.insts[phi_iid.index()]);
    incs.push((pred, val));
    let mut words = Vec::with_capacity(incs.len() * 2);
    for (p, v) in incs {
        words.push(p.raw());
        words.push(v.raw());
    }
    let (ops_start, ops_len) = func.push_operands(&words);
    func.insts[phi_iid.index()].ops_start = ops_start;
    func.insts[phi_iid.index()].ops_len = ops_len;
}

/// Emits a cold `___rust_realloc(cur_buf, cur_cap, 1, new_cap)` growth sequence in `grow_bb`
/// (with `new_cap = cur_cap * 2`, bounded by `cur_cap <= MAX_GROW_CAP`). On failure (overflow
/// or null return), branches to `dealloc_bb` with `(cur_buf, cur_cap)`. On success, jumps to
/// `resume_bb` and appends `(new_buf, new_cap)` to caller-managed resume Phis.
#[allow(clippy::too_many_arguments)]
fn emit_cold_grow(
    func: &mut Function,
    grow_bb: BlockId,
    check_bb: BlockId,
    realloc_fid: FuncId,
    cur_buf: ValueId,
    cur_cap: ValueId,
    c1_64: ValueId,
    c_max_grow: ValueId,
    null_ptr: ValueId,
    dealloc_bb: BlockId,
    dealloc_p_buf: InstId,
    dealloc_p_cap: InstId,
    resume_bb: BlockId,
) -> (ValueId, ValueId) {
    let cap_ok = append_val(
        func,
        grow_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[cur_cap.raw(), c_max_grow.raw()],
        ICmpPred::Ule as u16,
        ValueFlags::NONE,
    )
    .1;
    append_void(
        func,
        grow_bb,
        Opcode::Branch,
        &[cap_ok.raw(), check_bb.raw(), dealloc_bb.raw()],
        0,
    );
    add_phi_inc(func, dealloc_p_buf, grow_bb, cur_buf);
    add_phi_inc(func, dealloc_p_cap, grow_bb, cur_cap);

    let new_cap = append_val(
        func,
        check_bb,
        Opcode::Shl,
        TypeId::I64,
        &[cur_cap.raw(), c1_64.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let realloc_aux = func.aux_calls.len() as u16;
    func.aux_calls.push(CallData {
        target: CallTarget::Direct(realloc_fid),
        fixed_arg_count: None,
        funclet: None,
    });
    let new_buf = append_val(
        func,
        check_bb,
        Opcode::Call,
        TypeId::PTR,
        &[cur_buf.raw(), cur_cap.raw(), c1_64.raw(), new_cap.raw()],
        realloc_aux,
        ValueFlags::NO_ALIAS,
    )
    .1;
    let is_null = append_val(
        func,
        check_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[new_buf.raw(), null_ptr.raw()],
        ICmpPred::Eq as u16,
        ValueFlags::NONE,
    )
    .1;
    append_void(
        func,
        check_bb,
        Opcode::Branch,
        &[is_null.raw(), dealloc_bb.raw(), resume_bb.raw()],
        0,
    );
    add_phi_inc(func, dealloc_p_buf, check_bb, cur_buf);
    add_phi_inc(func, dealloc_p_cap, check_bb, cur_cap);
    (new_buf, new_cap)
}

fn rewrite_from_utf16_site(
    func: &mut Function,
    orig_bb: BlockId,
    call_iid: InstId,
    alloc_fid: FuncId,
    dealloc_fid: FuncId,
    realloc_fid: Option<FuncId>,
) -> bool {
    let call_inst = func.insts[call_iid.index()];
    let is_invoke = call_inst.op == Opcode::Invoke;
    let ops = func.inst_raw_operands(&call_inst);
    let (sret, src_ptr, len, invoke_normal_bb) = if is_invoke {
        if ops.len() != 5 {
            return false;
        }
        (
            ValueId::new(ops[2]),
            ValueId::new(ops[3]),
            ValueId::new(ops[4]),
            Some(BlockId::new(ops[0])),
        )
    } else {
        if ops.len() != 3 {
            return false;
        }
        (ValueId::new(ops[0]), ValueId::new(ops[1]), ValueId::new(ops[2]), None)
    };
    if func.value_type(sret) != Some(TypeId::PTR)
        || func.value_type(src_ptr) != Some(TypeId::PTR)
        || func.value_type(len) != Some(TypeId::I64)
    {
        return false;
    }

    let fallback_bb = split_block_before(func, orig_bb, call_iid);
    let cont_bb = if let Some(nbb) = invoke_normal_bb {
        for piid in func.block_insts(nbb) {
            let pinst = func.insts[piid.index()];
            if pinst.op != Opcode::Phi {
                break;
            }
            for (pred, val) in func.phi_incomings(&pinst) {
                if pred == fallback_bb
                    && let Some(meta) = func.value_meta(val)
                    && !meta.flags.contains(ValueFlags::IS_PARAM)
                    && func.inst_links[meta.def as usize].block == fallback_bb
                {
                    append_void(func, orig_bb, Opcode::Jump, &[fallback_bb.raw()], 0);
                    func.recompute_cfg();
                    return false;
                }
            }
        }
        nbb
    } else {
        let next_after = func.inst_links[call_iid.index()].next;
        if next_after.is_valid() {
            let cbb = split_block_before(func, fallback_bb, next_after);
            append_void(func, fallback_bb, Opcode::Jump, &[cbb.raw()], 0);
            cbb
        } else {
            append_void(func, orig_bb, Opcode::Jump, &[fallback_bb.raw()], 0);
            func.recompute_cfg();
            return false;
        }
    };

    let reg = func.blocks[orig_bb.index()].region;
    let new_bb = |func: &mut Function, cold: bool| -> BlockId {
        let bb = func.create_block();
        func.blocks[bb.index()].region = reg;
        func.blocks[bb.index()].cold = cold;
        bb
    };

    let alloc_bb = new_bb(func, false);
    let setup_bb = new_bb(func, false);
    let simd_loop_bb = new_bb(func, false);
    let simd_load_bb = new_bb(func, false);
    let simd_store_bb = new_bb(func, false);
    let tail_check_bb = new_bb(func, false);
    let scalar_bb = new_bb(func, false);
    let scalar_ascii_cap_bb = new_bb(func, false);
    let scalar_ascii_store_bb = new_bb(func, false);
    let non_ascii_bb = new_bb(func, false);
    let bmp_cap_bb = new_bb(func, false);
    let bmp_2b_bb = new_bb(func, false);
    let bmp_3b_bb = new_bb(func, false);
    let bmp_done_bb = new_bb(func, false);
    let bmp_resume_chk_bb = new_bb(func, false);
    let dealloc_bb = new_bb(func, true);
    let ok_bb = new_bb(func, false);

    // 1. `orig_bb`: `16 <= len <= MAX` -> `alloc_bb` else `fallback_bb`.
    let c_min = append_const_int(func, orig_bb, TypeId::I64, MIN_NEON_UTF16_LEN);
    let c_max = append_const_int(func, orig_bb, TypeId::I64, MAX_NEON_UTF16_LEN);
    let ge_min = append_val(
        func,
        orig_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[len.raw(), c_min.raw()],
        ICmpPred::Uge as u16,
        ValueFlags::NONE,
    )
    .1;
    let le_max = append_val(
        func,
        orig_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[len.raw(), c_max.raw()],
        ICmpPred::Ule as u16,
        ValueFlags::NONE,
    )
    .1;
    let len_ok = append_val(
        func,
        orig_bb,
        Opcode::And,
        TypeId::I1,
        &[ge_min.raw(), le_max.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    append_void(
        func,
        orig_bb,
        Opcode::Branch,
        &[len_ok.raw(), alloc_bb.raw(), fallback_bb.raw()],
        0,
    );

    // 2. `alloc_bb`: `init_buf = ___rust_alloc(len, 1); if null -> fallback_bb else -> setup_bb`.
    let c1_64 = append_const_int(func, alloc_bb, TypeId::I64, 1);
    let alloc_aux = func.aux_calls.len() as u16;
    func.aux_calls.push(CallData {
        target: CallTarget::Direct(alloc_fid),
        fixed_arg_count: None,
        funclet: None,
    });
    let init_buf = append_val(
        func,
        alloc_bb,
        Opcode::Call,
        TypeId::PTR,
        &[len.raw(), c1_64.raw()],
        alloc_aux,
        ValueFlags::NO_ALIAS,
    )
    .1;
    let null_ptr = append_const_zero(func, alloc_bb, TypeId::PTR);
    let is_null = append_val(
        func,
        alloc_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[init_buf.raw(), null_ptr.raw()],
        ICmpPred::Eq as u16,
        ValueFlags::NONE,
    )
    .1;
    append_void(
        func,
        alloc_bb,
        Opcode::Branch,
        &[is_null.raw(), fallback_bb.raw(), setup_bb.raw()],
        0,
    );

    // 3. `setup_bb`: shared loop constants.
    let c0_64 = append_const_int(func, setup_bb, TypeId::I64, 0);
    let c2_64 = append_const_int(func, setup_bb, TypeId::I64, 2);
    let c3_64 = append_const_int(func, setup_bb, TypeId::I64, 3);
    let c16_64 = append_const_int(func, setup_bb, TypeId::I64, 16);
    let c32_64 = append_const_int(func, setup_bb, TypeId::I64, 32);
    let c_max_grow = append_const_int(func, setup_bb, TypeId::I64, MAX_GROW_CAP);
    let c0_16 = append_const_int(func, setup_bb, TypeId::I16, 0);
    let c6_16 = append_const_int(func, setup_bb, TypeId::I16, 6);
    let c12_16 = append_const_int(func, setup_bb, TypeId::I16, 12);
    let c80_16 = append_const_int(func, setup_bb, TypeId::I16, 0x80);
    let c800_16 = append_const_int(func, setup_bb, TypeId::I16, 0x800);
    let cd800_16 = append_const_int(func, setup_bb, TypeId::I16, 0xD800);
    let cf800_16 = append_const_int(func, setup_bb, TypeId::I16, 0xF800);
    let c3f_8 = append_const_int(func, setup_bb, TypeId::I8, 0x3F);
    let c80_8 = append_const_int(func, setup_bb, TypeId::I8, 0x80);
    let cc0_8 = append_const_int(func, setup_bb, TypeId::I8, 0xC0);
    let ce0_8 = append_const_int(func, setup_bb, TypeId::I8, 0xE0);
    let v_thresh_8 = append_const_vec_bytes16(func, setup_bb, ASCII_U16_BYTE_THRESH);
    append_void(func, setup_bb, Opcode::Jump, &[simd_loop_bb.raw()], 0);

    // Pre-create `dealloc_bb` and `ok_bb` Phis so every path can register its `(buf, cap, len)`.
    let (dealloc_p_buf, d_buf) = append_val(
        func,
        dealloc_bb,
        Opcode::Phi,
        TypeId::PTR,
        &[],
        0,
        ValueFlags::NONE,
    );
    let (dealloc_p_cap, d_cap) = append_val(
        func,
        dealloc_bb,
        Opcode::Phi,
        TypeId::I64,
        &[],
        0,
        ValueFlags::NONE,
    );

    let (ok_p_buf, ok_buf) = append_val(func, ok_bb, Opcode::Phi, TypeId::PTR, &[], 0, ValueFlags::NONE);
    let (ok_p_cap, ok_cap) = append_val(func, ok_bb, Opcode::Phi, TypeId::I64, &[], 0, ValueFlags::NONE);
    let (ok_p_len, ok_len) = append_val(func, ok_bb, Opcode::Phi, TypeId::I64, &[], 0, ValueFlags::NONE);

    // 4. `simd_loop_bb`: hot 16-lane NEON ASCII loop.
    let (s_p_src, s_src) = append_val(
        func,
        simd_loop_bb,
        Opcode::Phi,
        TypeId::PTR,
        &[setup_bb.raw(), src_ptr.raw()],
        0,
        ValueFlags::NONE,
    );
    let (s_p_rem, s_rem) = append_val(
        func,
        simd_loop_bb,
        Opcode::Phi,
        TypeId::I64,
        &[setup_bb.raw(), len.raw()],
        0,
        ValueFlags::NONE,
    );
    let (s_p_buf, s_buf) = append_val(
        func,
        simd_loop_bb,
        Opcode::Phi,
        TypeId::PTR,
        &[setup_bb.raw(), init_buf.raw()],
        0,
        ValueFlags::NONE,
    );
    let (s_p_cap, s_cap) = append_val(
        func,
        simd_loop_bb,
        Opcode::Phi,
        TypeId::I64,
        &[setup_bb.raw(), len.raw()],
        0,
        ValueFlags::NONE,
    );
    let (s_p_len, s_len) = append_val(
        func,
        simd_loop_bb,
        Opcode::Phi,
        TypeId::I64,
        &[setup_bb.raw(), c0_64.raw()],
        0,
        ValueFlags::NONE,
    );

    if let Some(rfid) = realloc_fid {
        let grow_simd_bb = new_bb(func, true);
        let grow_simd_chk_bb = new_bb(func, true);
        let need16 = append_val(
            func,
            simd_loop_bb,
            Opcode::Add,
            TypeId::I64,
            &[s_len.raw(), c16_64.raw()],
            0,
            ValueFlags::NONE,
        )
        .1;
        let need_grow = append_val(
            func,
            simd_loop_bb,
            Opcode::ICmp,
            TypeId::I1,
            &[need16.raw(), s_cap.raw()],
            ICmpPred::Ugt as u16,
            ValueFlags::NONE,
        )
        .1;
        append_void(
            func,
            simd_loop_bb,
            Opcode::Branch,
            &[need_grow.raw(), grow_simd_bb.raw(), simd_load_bb.raw()],
            0,
        );
        let (nb, nc) = emit_cold_grow(
            func,
            grow_simd_bb,
            grow_simd_chk_bb,
            rfid,
            s_buf,
            s_cap,
            c1_64,
            c_max_grow,
            null_ptr,
            dealloc_bb,
            dealloc_p_buf,
            dealloc_p_cap,
            simd_loop_bb,
        );
        add_phi_inc(func, s_p_src, grow_simd_chk_bb, s_src);
        add_phi_inc(func, s_p_rem, grow_simd_chk_bb, s_rem);
        add_phi_inc(func, s_p_buf, grow_simd_chk_bb, nb);
        add_phi_inc(func, s_p_cap, grow_simd_chk_bb, nc);
        add_phi_inc(func, s_p_len, grow_simd_chk_bb, s_len);
    } else {
        append_void(func, simd_loop_bb, Opcode::Jump, &[simd_load_bb.raw()], 0);
    }

    // 5. `simd_load_bb`: 16-lane load + `cmhs.16b` (`shrn.8b` 3-inst movemask!).
    let v0_16 = append_val(
        func,
        simd_load_bb,
        Opcode::Load,
        TypeId::V128_I16,
        &[s_src.raw(), 2],
        0,
        ValueFlags::NONE,
    )
    .1;
    let src_p16 = append_val(
        func,
        simd_load_bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[s_src.raw(), c16_64.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let v1_16 = append_val(
        func,
        simd_load_bb,
        Opcode::Load,
        TypeId::V128_I16,
        &[src_p16.raw(), 2],
        0,
        ValueFlags::NONE,
    )
    .1;
    let orv = append_val(
        func,
        simd_load_bb,
        Opcode::Or,
        TypeId::V128_I16,
        &[v0_16.raw(), v1_16.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let or8 = append_val(
        func,
        simd_load_bb,
        Opcode::Bitcast,
        TypeId::V128_I8,
        &[orv.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let bad8 = append_val(
        func,
        simd_load_bb,
        Opcode::ICmp,
        TypeId::V128_I8,
        &[or8.raw(), v_thresh_8.raw()],
        ICmpPred::Uge as u16,
        ValueFlags::NONE,
    )
    .1;
    let mm = append_val(
        func,
        simd_load_bb,
        Opcode::VecMovemask,
        TypeId::I16,
        &[bad8.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let has_non_ascii = append_val(
        func,
        simd_load_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[mm.raw(), c0_16.raw()],
        ICmpPred::Ne as u16,
        ValueFlags::NONE,
    )
    .1;
    let non_ascii_target = if realloc_fid.is_some() {
        scalar_bb
    } else {
        add_phi_inc(func, dealloc_p_buf, simd_load_bb, s_buf);
        add_phi_inc(func, dealloc_p_cap, simd_load_bb, s_cap);
        dealloc_bb
    };
    append_void(
        func,
        simd_load_bb,
        Opcode::Branch,
        &[has_non_ascii.raw(), non_ascii_target.raw(), simd_store_bb.raw()],
        0,
    );

    // 6. `simd_store_bb`: pack 16 ASCII bytes via `uzp1.16b`, store 16B, advance.
    let v0_8 = append_val(
        func,
        simd_store_bb,
        Opcode::Bitcast,
        TypeId::V128_I8,
        &[v0_16.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let v1_8 = append_val(
        func,
        simd_store_bb,
        Opcode::Bitcast,
        TypeId::V128_I8,
        &[v1_16.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let shuf_idx = func.aux_shuffles.len() as u16;
    func.aux_shuffles
        .push(ShuffleMask::from_slice(&UZP1_16B).expect("16-byte mask"));
    let narrow = append_val(
        func,
        simd_store_bb,
        Opcode::VecShuffle,
        TypeId::V128_I8,
        &[v0_8.raw(), v1_8.raw()],
        shuf_idx,
        ValueFlags::NONE,
    )
    .1;
    let dst_p = append_val(
        func,
        simd_store_bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[s_buf.raw(), s_len.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    append_void(func, simd_store_bb, Opcode::Store, &[dst_p.raw(), narrow.raw(), 1], 0);
    let next_src = append_val(
        func,
        simd_store_bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[s_src.raw(), c32_64.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let next_rem = append_val(
        func,
        simd_store_bb,
        Opcode::Sub,
        TypeId::I64,
        &[s_rem.raw(), c16_64.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let next_len = append_val(
        func,
        simd_store_bb,
        Opcode::Add,
        TypeId::I64,
        &[s_len.raw(), c16_64.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    add_phi_inc(func, s_p_src, simd_store_bb, next_src);
    add_phi_inc(func, s_p_rem, simd_store_bb, next_rem);
    add_phi_inc(func, s_p_buf, simd_store_bb, s_buf);
    add_phi_inc(func, s_p_cap, simd_store_bb, s_cap);
    add_phi_inc(func, s_p_len, simd_store_bb, next_len);
    let more_vec = append_val(
        func,
        simd_store_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[next_rem.raw(), c16_64.raw()],
        ICmpPred::Uge as u16,
        ValueFlags::NONE,
    )
    .1;
    append_void(
        func,
        simd_store_bb,
        Opcode::Branch,
        &[more_vec.raw(), simd_loop_bb.raw(), tail_check_bb.raw()],
        0,
    );

    // 7. `tail_check_bb`: `next_rem == 0 -> ok_bb`, else `scalar_bb`.
    let has_tail = append_val(
        func,
        tail_check_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[next_rem.raw(), c0_64.raw()],
        ICmpPred::Ne as u16,
        ValueFlags::NONE,
    )
    .1;
    append_void(
        func,
        tail_check_bb,
        Opcode::Branch,
        &[has_tail.raw(), scalar_bb.raw(), ok_bb.raw()],
        0,
    );
    add_phi_inc(func, ok_p_buf, tail_check_bb, s_buf);
    add_phi_inc(func, ok_p_cap, tail_check_bb, s_cap);
    add_phi_inc(func, ok_p_len, tail_check_bb, next_len);

    // 8. `scalar_bb`: unified ASCII tail & BMP UTF-8 decoder.
    let (sc_p_src, sc_src) = append_val(
        func,
        scalar_bb,
        Opcode::Phi,
        TypeId::PTR,
        &[tail_check_bb.raw(), next_src.raw()],
        0,
        ValueFlags::NONE,
    );
    let (sc_p_rem, sc_rem) = append_val(
        func,
        scalar_bb,
        Opcode::Phi,
        TypeId::I64,
        &[tail_check_bb.raw(), next_rem.raw()],
        0,
        ValueFlags::NONE,
    );
    let (sc_p_buf, sc_buf) = append_val(
        func,
        scalar_bb,
        Opcode::Phi,
        TypeId::PTR,
        &[tail_check_bb.raw(), s_buf.raw()],
        0,
        ValueFlags::NONE,
    );
    let (sc_p_cap, sc_cap) = append_val(
        func,
        scalar_bb,
        Opcode::Phi,
        TypeId::I64,
        &[tail_check_bb.raw(), s_cap.raw()],
        0,
        ValueFlags::NONE,
    );
    let (sc_p_len, sc_len) = append_val(
        func,
        scalar_bb,
        Opcode::Phi,
        TypeId::I64,
        &[tail_check_bb.raw(), next_len.raw()],
        0,
        ValueFlags::NONE,
    );
    if realloc_fid.is_some() {
        add_phi_inc(func, sc_p_src, simd_load_bb, s_src);
        add_phi_inc(func, sc_p_rem, simd_load_bb, s_rem);
        add_phi_inc(func, sc_p_buf, simd_load_bb, s_buf);
        add_phi_inc(func, sc_p_cap, simd_load_bb, s_cap);
        add_phi_inc(func, sc_p_len, simd_load_bb, s_len);
    }

    let ch = append_val(
        func,
        scalar_bb,
        Opcode::Load,
        TypeId::I16,
        &[sc_src.raw(), 2],
        0,
        ValueFlags::NONE,
    )
    .1;
    let ch_non_ascii = append_val(
        func,
        scalar_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[ch.raw(), c80_16.raw()],
        ICmpPred::Uge as u16,
        ValueFlags::NONE,
    )
    .1;
    let scalar_non_ascii_target = if realloc_fid.is_some() {
        non_ascii_bb
    } else {
        add_phi_inc(func, dealloc_p_buf, scalar_bb, sc_buf);
        add_phi_inc(func, dealloc_p_cap, scalar_bb, sc_cap);
        dealloc_bb
    };
    append_void(
        func,
        scalar_bb,
        Opcode::Branch,
        &[
            ch_non_ascii.raw(),
            scalar_non_ascii_target.raw(),
            scalar_ascii_cap_bb.raw(),
        ],
        0,
    );

    // 8a. `scalar_ascii_cap_bb` -> `scalar_ascii_store_bb`: write 1 ASCII byte.
    if let Some(rfid) = realloc_fid {
        let grow_sc_bb = new_bb(func, true);
        let grow_sc_chk_bb = new_bb(func, true);
        let sc_need1 = append_val(
            func,
            scalar_ascii_cap_bb,
            Opcode::Add,
            TypeId::I64,
            &[sc_len.raw(), c1_64.raw()],
            0,
            ValueFlags::NONE,
        )
        .1;
        let sc_need_grow = append_val(
            func,
            scalar_ascii_cap_bb,
            Opcode::ICmp,
            TypeId::I1,
            &[sc_need1.raw(), sc_cap.raw()],
            ICmpPred::Ugt as u16,
            ValueFlags::NONE,
        )
        .1;
        append_void(
            func,
            scalar_ascii_cap_bb,
            Opcode::Branch,
            &[sc_need_grow.raw(), grow_sc_bb.raw(), scalar_ascii_store_bb.raw()],
            0,
        );
        let (nb, nc) = emit_cold_grow(
            func,
            grow_sc_bb,
            grow_sc_chk_bb,
            rfid,
            sc_buf,
            sc_cap,
            c1_64,
            c_max_grow,
            null_ptr,
            dealloc_bb,
            dealloc_p_buf,
            dealloc_p_cap,
            scalar_bb,
        );
        add_phi_inc(func, sc_p_src, grow_sc_chk_bb, sc_src);
        add_phi_inc(func, sc_p_rem, grow_sc_chk_bb, sc_rem);
        add_phi_inc(func, sc_p_buf, grow_sc_chk_bb, nb);
        add_phi_inc(func, sc_p_cap, grow_sc_chk_bb, nc);
        add_phi_inc(func, sc_p_len, grow_sc_chk_bb, sc_len);
    } else {
        append_void(
            func,
            scalar_ascii_cap_bb,
            Opcode::Jump,
            &[scalar_ascii_store_bb.raw()],
            0,
        );
    }

    let b8 = append_val(
        func,
        scalar_ascii_store_bb,
        Opcode::Trunc,
        TypeId::I8,
        &[ch.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let sc_dst_p = append_val(
        func,
        scalar_ascii_store_bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[sc_buf.raw(), sc_len.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    append_void(func, scalar_ascii_store_bb, Opcode::Store, &[sc_dst_p.raw(), b8.raw(), 1], 0);
    let sc_src_next = append_val(
        func,
        scalar_ascii_store_bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[sc_src.raw(), c2_64.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let sc_rem_next = append_val(
        func,
        scalar_ascii_store_bb,
        Opcode::Sub,
        TypeId::I64,
        &[sc_rem.raw(), c1_64.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let sc_len_next = append_val(
        func,
        scalar_ascii_store_bb,
        Opcode::Add,
        TypeId::I64,
        &[sc_len.raw(), c1_64.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    add_phi_inc(func, sc_p_src, scalar_ascii_store_bb, sc_src_next);
    add_phi_inc(func, sc_p_rem, scalar_ascii_store_bb, sc_rem_next);
    add_phi_inc(func, sc_p_buf, scalar_ascii_store_bb, sc_buf);
    add_phi_inc(func, sc_p_cap, scalar_ascii_store_bb, sc_cap);
    add_phi_inc(func, sc_p_len, scalar_ascii_store_bb, sc_len_next);
    let more_sc = append_val(
        func,
        scalar_ascii_store_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[sc_rem_next.raw(), c0_64.raw()],
        ICmpPred::Ne as u16,
        ValueFlags::NONE,
    )
    .1;
    append_void(
        func,
        scalar_ascii_store_bb,
        Opcode::Branch,
        &[more_sc.raw(), scalar_bb.raw(), ok_bb.raw()],
        0,
    );
    add_phi_inc(func, ok_p_buf, scalar_ascii_store_bb, sc_buf);
    add_phi_inc(func, ok_p_cap, scalar_ascii_store_bb, sc_cap);
    add_phi_inc(func, ok_p_len, scalar_ascii_store_bb, sc_len_next);

    // 8b. `non_ascii_bb` -> inline 2-byte/3-byte BMP UTF-8 (surrogates fall back cleanly).
    if let Some(rfid) = realloc_fid {
        let grow_bmp_bb = new_bb(func, true);
        let grow_bmp_chk_bb = new_bb(func, true);
        let bmp_dispatch_bb = new_bb(func, false);

        // Surrogate test: `(ch & 0xF800) == 0xD800`.
        let masked = append_val(
            func,
            non_ascii_bb,
            Opcode::And,
            TypeId::I16,
            &[ch.raw(), cf800_16.raw()],
            0,
            ValueFlags::NONE,
        )
        .1;
        let is_surr = append_val(
            func,
            non_ascii_bb,
            Opcode::ICmp,
            TypeId::I1,
            &[masked.raw(), cd800_16.raw()],
            ICmpPred::Eq as u16,
            ValueFlags::NONE,
        )
        .1;
        append_void(
            func,
            non_ascii_bb,
            Opcode::Branch,
            &[is_surr.raw(), dealloc_bb.raw(), bmp_cap_bb.raw()],
            0,
        );
        add_phi_inc(func, dealloc_p_buf, non_ascii_bb, sc_buf);
        add_phi_inc(func, dealloc_p_cap, non_ascii_bb, sc_cap);

        // Ensure room for up to 3 UTF-8 bytes (`sc_len + 3 <= sc_cap`).
        let need3 = append_val(
            func,
            bmp_cap_bb,
            Opcode::Add,
            TypeId::I64,
            &[sc_len.raw(), c3_64.raw()],
            0,
            ValueFlags::NONE,
        )
        .1;
        let need_grow3 = append_val(
            func,
            bmp_cap_bb,
            Opcode::ICmp,
            TypeId::I1,
            &[need3.raw(), sc_cap.raw()],
            ICmpPred::Ugt as u16,
            ValueFlags::NONE,
        )
        .1;
        append_void(
            func,
            bmp_cap_bb,
            Opcode::Branch,
            &[need_grow3.raw(), grow_bmp_bb.raw(), bmp_dispatch_bb.raw()],
            0,
        );
        let (nb, nc) = emit_cold_grow(
            func,
            grow_bmp_bb,
            grow_bmp_chk_bb,
            rfid,
            sc_buf,
            sc_cap,
            c1_64,
            c_max_grow,
            null_ptr,
            dealloc_bb,
            dealloc_p_buf,
            dealloc_p_cap,
            scalar_bb,
        );
        add_phi_inc(func, sc_p_src, grow_bmp_chk_bb, sc_src);
        add_phi_inc(func, sc_p_rem, grow_bmp_chk_bb, sc_rem);
        add_phi_inc(func, sc_p_buf, grow_bmp_chk_bb, nb);
        add_phi_inc(func, sc_p_cap, grow_bmp_chk_bb, nc);
        add_phi_inc(func, sc_p_len, grow_bmp_chk_bb, sc_len);

        // Dispatch 2-byte (`ch < 0x800`) vs 3-byte (`ch >= 0x800`).
        let is_2b = append_val(
            func,
            bmp_dispatch_bb,
            Opcode::ICmp,
            TypeId::I1,
            &[ch.raw(), c800_16.raw()],
            ICmpPred::Ult as u16,
            ValueFlags::NONE,
        )
        .1;
        append_void(
            func,
            bmp_dispatch_bb,
            Opcode::Branch,
            &[is_2b.raw(), bmp_2b_bb.raw(), bmp_3b_bb.raw()],
            0,
        );

        // 2-byte UTF-8: `[0xC0 | (ch >> 6), 0x80 | (ch & 0x3F)]`.
        let ch_shr6 = append_val(
            func,
            bmp_2b_bb,
            Opcode::LShr,
            TypeId::I16,
            &[ch.raw(), c6_16.raw()],
            0,
            ValueFlags::NONE,
        )
        .1;
        let ch_shr6_8 = append_val(func, bmp_2b_bb, Opcode::Trunc, TypeId::I8, &[ch_shr6.raw()], 0, ValueFlags::NONE).1;
        let b2_0 = append_val(func, bmp_2b_bb, Opcode::Or, TypeId::I8, &[ch_shr6_8.raw(), cc0_8.raw()], 0, ValueFlags::NONE).1;
        let ch_lo_2 = append_val(func, bmp_2b_bb, Opcode::Trunc, TypeId::I8, &[ch.raw()], 0, ValueFlags::NONE).1;
        let ch_lo_m2 = append_val(func, bmp_2b_bb, Opcode::And, TypeId::I8, &[ch_lo_2.raw(), c3f_8.raw()], 0, ValueFlags::NONE).1;
        let b2_1 = append_val(func, bmp_2b_bb, Opcode::Or, TypeId::I8, &[ch_lo_m2.raw(), c80_8.raw()], 0, ValueFlags::NONE).1;
        let p2_0 = append_val(func, bmp_2b_bb, Opcode::PtrOffset, TypeId::PTR, &[sc_buf.raw(), sc_len.raw()], 0, ValueFlags::NONE).1;
        let p2_1 = append_val(func, bmp_2b_bb, Opcode::PtrOffset, TypeId::PTR, &[p2_0.raw(), c1_64.raw()], 0, ValueFlags::NONE).1;
        append_void(func, bmp_2b_bb, Opcode::Store, &[p2_0.raw(), b2_0.raw(), 1], 0);
        append_void(func, bmp_2b_bb, Opcode::Store, &[p2_1.raw(), b2_1.raw(), 1], 0);
        let len_after_2 = append_val(func, bmp_2b_bb, Opcode::Add, TypeId::I64, &[sc_len.raw(), c2_64.raw()], 0, ValueFlags::NONE).1;
        append_void(func, bmp_2b_bb, Opcode::Jump, &[bmp_done_bb.raw()], 0);

        // 3-byte UTF-8: `[0xE0 | (ch >> 12), 0x80 | ((ch >> 6) & 0x3F), 0x80 | (ch & 0x3F)]`.
        let ch_shr12 = append_val(func, bmp_3b_bb, Opcode::LShr, TypeId::I16, &[ch.raw(), c12_16.raw()], 0, ValueFlags::NONE).1;
        let ch_shr12_8 = append_val(func, bmp_3b_bb, Opcode::Trunc, TypeId::I8, &[ch_shr12.raw()], 0, ValueFlags::NONE).1;
        let b3_0 = append_val(func, bmp_3b_bb, Opcode::Or, TypeId::I8, &[ch_shr12_8.raw(), ce0_8.raw()], 0, ValueFlags::NONE).1;
        let ch_shr6_3 = append_val(func, bmp_3b_bb, Opcode::LShr, TypeId::I16, &[ch.raw(), c6_16.raw()], 0, ValueFlags::NONE).1;
        let ch_mid_8 = append_val(func, bmp_3b_bb, Opcode::Trunc, TypeId::I8, &[ch_shr6_3.raw()], 0, ValueFlags::NONE).1;
        let ch_mid_m = append_val(func, bmp_3b_bb, Opcode::And, TypeId::I8, &[ch_mid_8.raw(), c3f_8.raw()], 0, ValueFlags::NONE).1;
        let b3_1 = append_val(func, bmp_3b_bb, Opcode::Or, TypeId::I8, &[ch_mid_m.raw(), c80_8.raw()], 0, ValueFlags::NONE).1;
        let ch_lo_3 = append_val(func, bmp_3b_bb, Opcode::Trunc, TypeId::I8, &[ch.raw()], 0, ValueFlags::NONE).1;
        let ch_lo_m3 = append_val(func, bmp_3b_bb, Opcode::And, TypeId::I8, &[ch_lo_3.raw(), c3f_8.raw()], 0, ValueFlags::NONE).1;
        let b3_2 = append_val(func, bmp_3b_bb, Opcode::Or, TypeId::I8, &[ch_lo_m3.raw(), c80_8.raw()], 0, ValueFlags::NONE).1;
        let p3_0 = append_val(func, bmp_3b_bb, Opcode::PtrOffset, TypeId::PTR, &[sc_buf.raw(), sc_len.raw()], 0, ValueFlags::NONE).1;
        let p3_1 = append_val(func, bmp_3b_bb, Opcode::PtrOffset, TypeId::PTR, &[p3_0.raw(), c1_64.raw()], 0, ValueFlags::NONE).1;
        let p3_2 = append_val(func, bmp_3b_bb, Opcode::PtrOffset, TypeId::PTR, &[p3_0.raw(), c2_64.raw()], 0, ValueFlags::NONE).1;
        append_void(func, bmp_3b_bb, Opcode::Store, &[p3_0.raw(), b3_0.raw(), 1], 0);
        append_void(func, bmp_3b_bb, Opcode::Store, &[p3_1.raw(), b3_1.raw(), 1], 0);
        append_void(func, bmp_3b_bb, Opcode::Store, &[p3_2.raw(), b3_2.raw(), 1], 0);
        let len_after_3 = append_val(func, bmp_3b_bb, Opcode::Add, TypeId::I64, &[sc_len.raw(), c3_64.raw()], 0, ValueFlags::NONE).1;
        append_void(func, bmp_3b_bb, Opcode::Jump, &[bmp_done_bb.raw()], 0);

        // `bmp_done_bb`: advance `src += 2`, `rem -= 1`; if `rem == 0 -> ok_bb`, else check NEON resume.
        let bmp_new_len = append_val(
            func,
            bmp_done_bb,
            Opcode::Phi,
            TypeId::I64,
            &[bmp_2b_bb.raw(), len_after_2.raw(), bmp_3b_bb.raw(), len_after_3.raw()],
            0,
            ValueFlags::NONE,
        )
        .1;
        let bmp_src_next = append_val(func, bmp_done_bb, Opcode::PtrOffset, TypeId::PTR, &[sc_src.raw(), c2_64.raw()], 0, ValueFlags::NONE).1;
        let bmp_rem_next = append_val(func, bmp_done_bb, Opcode::Sub, TypeId::I64, &[sc_rem.raw(), c1_64.raw()], 0, ValueFlags::NONE).1;
        let bmp_more = append_val(
            func,
            bmp_done_bb,
            Opcode::ICmp,
            TypeId::I1,
            &[bmp_rem_next.raw(), c0_64.raw()],
            ICmpPred::Ne as u16,
            ValueFlags::NONE,
        )
        .1;
        append_void(
            func,
            bmp_done_bb,
            Opcode::Branch,
            &[bmp_more.raw(), bmp_resume_chk_bb.raw(), ok_bb.raw()],
            0,
        );
        add_phi_inc(func, ok_p_buf, bmp_done_bb, sc_buf);
        add_phi_inc(func, ok_p_cap, bmp_done_bb, sc_cap);
        add_phi_inc(func, ok_p_len, bmp_done_bb, bmp_new_len);

        // `bmp_resume_chk_bb`: resume 16-lane NEON iff `rem >= 16` AND next `u16 < 0x80`.
        let next_ch = append_val(func, bmp_resume_chk_bb, Opcode::Load, TypeId::I16, &[bmp_src_next.raw(), 2], 0, ValueFlags::NONE).1;
        let next_is_ascii = append_val(
            func,
            bmp_resume_chk_bb,
            Opcode::ICmp,
            TypeId::I1,
            &[next_ch.raw(), c80_16.raw()],
            ICmpPred::Ult as u16,
            ValueFlags::NONE,
        )
        .1;
        let rem_ge_16 = append_val(
            func,
            bmp_resume_chk_bb,
            Opcode::ICmp,
            TypeId::I1,
            &[bmp_rem_next.raw(), c16_64.raw()],
            ICmpPred::Uge as u16,
            ValueFlags::NONE,
        )
        .1;
        let resume_simd = append_val(
            func,
            bmp_resume_chk_bb,
            Opcode::And,
            TypeId::I1,
            &[next_is_ascii.raw(), rem_ge_16.raw()],
            0,
            ValueFlags::NONE,
        )
        .1;
        append_void(
            func,
            bmp_resume_chk_bb,
            Opcode::Branch,
            &[resume_simd.raw(), simd_loop_bb.raw(), scalar_bb.raw()],
            0,
        );
        add_phi_inc(func, s_p_src, bmp_resume_chk_bb, bmp_src_next);
        add_phi_inc(func, s_p_rem, bmp_resume_chk_bb, bmp_rem_next);
        add_phi_inc(func, s_p_buf, bmp_resume_chk_bb, sc_buf);
        add_phi_inc(func, s_p_cap, bmp_resume_chk_bb, sc_cap);
        add_phi_inc(func, s_p_len, bmp_resume_chk_bb, bmp_new_len);
        add_phi_inc(func, sc_p_src, bmp_resume_chk_bb, bmp_src_next);
        add_phi_inc(func, sc_p_rem, bmp_resume_chk_bb, bmp_rem_next);
        add_phi_inc(func, sc_p_buf, bmp_resume_chk_bb, sc_buf);
        add_phi_inc(func, sc_p_cap, bmp_resume_chk_bb, sc_cap);
        add_phi_inc(func, sc_p_len, bmp_resume_chk_bb, bmp_new_len);
    } else {
        // Unused blocks when `realloc_fid` is absent.
        for bb in [non_ascii_bb, bmp_cap_bb, bmp_2b_bb, bmp_3b_bb, bmp_done_bb, bmp_resume_chk_bb] {
            append_void(func, bb, Opcode::Unreachable, &[], 0);
        }
    }

    // 9. `dealloc_bb`: release temporary `d_buf` with its exact capacity `d_cap`, then fallback.
    let dealloc_aux = func.aux_calls.len() as u16;
    func.aux_calls.push(CallData {
        target: CallTarget::Direct(dealloc_fid),
        fixed_arg_count: None,
        funclet: None,
    });
    append_void(
        func,
        dealloc_bb,
        Opcode::Call,
        &[d_buf.raw(), d_cap.raw(), c1_64.raw()],
        dealloc_aux,
    );
    append_void(func, dealloc_bb, Opcode::Jump, &[fallback_bb.raw()], 0);

    // 10. `ok_bb`: write `Ok(String { cap: ok_cap, ptr: ok_buf, len: ok_len })` into `sret`.
    let c8_ok = append_const_int(func, ok_bb, TypeId::I64, 8);
    let c16_ok = append_const_int(func, ok_bb, TypeId::I64, 16);
    append_void(func, ok_bb, Opcode::Store, &[sret.raw(), ok_cap.raw(), 8], 0);
    let sret_ptr = append_val(
        func,
        ok_bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[sret.raw(), c8_ok.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    append_void(func, ok_bb, Opcode::Store, &[sret_ptr.raw(), ok_buf.raw(), 8], 0);
    let sret_len = append_val(
        func,
        ok_bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[sret.raw(), c16_ok.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    append_void(func, ok_bb, Opcode::Store, &[sret_len.raw(), ok_len.raw(), 8], 0);
    append_void(func, ok_bb, Opcode::Jump, &[cont_bb.raw()], 0);

    let mut phi_updates: Vec<(InstId, ValueId)> = Vec::new();
    for piid in func.block_insts(cont_bb) {
        let pinst = func.insts[piid.index()];
        if pinst.op != Opcode::Phi {
            break;
        }
        if let Some((_, val)) = func
            .phi_incomings(&pinst)
            .into_iter()
            .find(|&(p, _)| p == fallback_bb)
        {
            phi_updates.push((piid, val));
        }
    }
    for (piid, val) in phi_updates {
        add_phi_inc(func, piid, ok_bb, val);
    }

    func.recompute_cfg();
    true
}

pub(super) fn run_ascii_narrow_simd(
    func: &mut Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if cfg.level != OptLevel::Aggressive
        || crate::optimize_for_size(cfg.level)
        || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
        || func.aux_calls.is_empty()
    {
        return false;
    }
    let Some(module) = module else {
        return false;
    };

    let mut target_fids = Vec::new();
    for cd in &func.aux_calls {
        if cd.funclet.is_none()
            && cd.fixed_arg_count.is_none()
            && let CallTarget::Direct(fid) = cd.target
            && !target_fids.contains(&fid)
            && let (Some(name), Some(sig)) = (module.func_name(fid), module.func_signature(fid))
            && is_string_from_utf16_sig(name, sig)
        {
            target_fids.push(fid);
        }
    }
    if target_fids.is_empty() {
        return false;
    }
    let Some((alloc_fid, dealloc_fid, realloc_fid)) = find_rust_allocators(module) else {
        return false;
    };

    let mut sites: Vec<(BlockId, InstId)> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if func.blocks[bi].cold {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if matches!(inst.op, Opcode::Call | Opcode::Invoke)
                && let Some(cd) = func.aux_calls.get(inst.aux as usize)
                && cd.funclet.is_none()
                && cd.fixed_arg_count.is_none()
                && let CallTarget::Direct(fid) = cd.target
                && target_fids.contains(&fid)
            {
                let already_rewritten = func.aux_shuffles.iter().any(|s| s.as_slice() == UZP1_16B);
                if !already_rewritten {
                    sites.push((bb, iid));
                }
            }
        }
    }
    if sites.is_empty() || sites.len() > 4 {
        return false;
    }

    let mut changed = false;
    for (bb, iid) in sites {
        if rewrite_from_utf16_site(func, bb, iid, alloc_fid, dealloc_fid, realloc_fid) {
            changed = true;
            break;
        }
    }
    if changed {
        analyses.invalidate(PreservedAnalyses::NONE);
    }
    changed
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InterpConfig, InterpStatus, InterpValue, Interpreter,
        ModuleBuilder, Opcode, ParamAttrs, Signature, TypeId, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::SwarToSimdPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    fn hash_utf8(s: &str) -> u64 {
        let mut h = s.len() as u64;
        for &b in s.as_bytes() {
            h = h.wrapping_mul(31).wrapping_add(b as u64);
        }
        h
    }

    #[test]
    fn accelerates_string_from_utf16_ascii_and_bmp_and_falls_back_on_surrogates() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let _alloc_fid = mb.declare_extern(
            "__RNvCs3G7pDRQHpOl_7___rustc12___rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let _realloc_fid = mb.declare_extern(
            "__RNvCs3G7pDRQHpOl_7___rustc14___rust_realloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64],
                vec![TypeId::PTR],
                CallingConv::C,
            ),
        );
        let _dealloc_fid = mb.declare_extern(
            "__RNvCs3G7pDRQHpOl_7___rustc14___rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::C,
            ),
        );
        let ref_cap_fid = mb.declare_extern(
            "ref_from_utf16_cap",
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );
        let ref_ptr_fid = mb.declare_extern(
            "ref_from_utf16_ptr",
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let ref_len_fid = mb.declare_extern(
            "ref_from_utf16_len",
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );

        let mut from_utf16_sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        from_utf16_sig.param_attrs =
            vec![ParamAttrs::SRET, ParamAttrs::PLAIN, ParamAttrs::PLAIN];
        let from_utf16_fid = mb.declare_function_sig(
            "__RNvMNtCs2W0zrHI5lMA_5alloc6stringNtB2_6String10from_utf16",
            from_utf16_sig,
        );
        {
            let mut b = mb.build_function(from_utf16_fid);
            let (sret, src, len) = (b.param(0), b.param(1), b.param(2));
            let b0 = b.create_block();
            b.switch_to_block(b0);
            let cap = b.call(ref_cap_fid, &[src, len], TypeId::I64, None, None).unwrap();
            let ptr = b.call(ref_ptr_fid, &[src, len], TypeId::PTR, None, None).unwrap();
            let out_len = b.call(ref_len_fid, &[src, len], TypeId::I64, None, None).unwrap();
            let c8 = b.const_int(TypeId::I64, 8);
            let c16 = b.const_int(TypeId::I64, 16);
            let p8 = b.ptr_offset(sret, c8);
            let p16 = b.ptr_offset(sret, c16);
            b.store(sret, cap, 8);
            b.store(p8, ptr, 8);
            b.store(p16, out_len, 8);
            b.ret(&[]);
            b.finish();
        }

        let caller_fid = mb.declare_function(
            "caller",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(caller_fid);
            let (src, len) = (b.param(0), b.param(1));
            let [b0, b_err, b_loop, b_body, b_done] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(b0);
            let sret_slot = b.create_slot(24, 8);
            let sret = b.addr_of_slot(sret_slot);
            let _ = b.call(from_utf16_fid, &[sret, src, len], TypeId::VOID, None, None);
            let cap = b.load(sret, TypeId::I64, 8);
            let cm1 = b.const_int(TypeId::I64, u64::MAX as u128);
            let c8 = b.const_int(TypeId::I64, 8);
            let c16 = b.const_int(TypeId::I64, 16);
            let p8 = b.ptr_offset(sret, c8);
            let out_ptr = b.load(p8, TypeId::PTR, 8);
            let p16 = b.ptr_offset(sret, c16);
            let out_len = b.load(p16, TypeId::I64, 8);
            let is_err = b.icmp(ICmpPred::Eq, cap, cm1);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c31 = b.const_int(TypeId::I64, 31);
            b.branch(is_err, b_err, b_loop);

            b.switch_to_block(b_err);
            let dead = b.const_int(TypeId::I64, 0xDEAD_BEEF);
            b.ret(&[dead]);

            b.switch_to_block(b_loop);
            let (pi, i) = b.phi(TypeId::I64, &[(b0, c0)]);
            let (ph, h) = b.phi(TypeId::I64, &[(b0, out_len)]);
            let done = b.icmp(ICmpPred::Eq, i, out_len);
            b.branch(done, b_done, b_body);

            b.switch_to_block(b_body);
            let bp = b.ptr_offset(out_ptr, i);
            let byte = b.load(bp, TypeId::I8, 1);
            let z = b.cast(Opcode::ZExt, byte, TypeId::I64);
            let hm = b.mul(h, c31);
            let hnext = b.add(hm, z);
            let inext = b.add(i, c1);
            b.add_phi_incoming(pi, b_body, inext);
            b.add_phi_incoming(ph, b_body, hnext);
            b.jump(b_loop);

            b.switch_to_block(b_done);
            b.ret(&[h]);
            b.finish();
        }

        let orig = mb.finish();
        verify_module(&orig).unwrap();

        let mut opt = orig.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SwarToSimdPass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).expect("ascii_narrow_simd IR must verify");

        let f = opt.defined_func(caller_fid).unwrap();
        assert!(
            f.insts.iter().any(|i| i.op == Opcode::VecShuffle),
            "String::from_utf16 caller must emit NEON uzp1.16b VecShuffle"
        );
        // Verify `VecMovemask` reads a direct `V128_I8` `ICmp` (`cmhs.16b`) so ARM64 hits `shrn.8b`.
        let mv_inst = f.insts.iter().find(|i| i.op == Opcode::VecMovemask).unwrap();
        let mv_src = wz_ir::ValueId::new(f.inst_raw_operands(mv_inst)[0]);
        assert_eq!(f.value_type(mv_src), Some(TypeId::V128_I8));
        assert_eq!(f.insts[f.value_meta(mv_src).unwrap().def as usize].op, Opcode::ICmp);

        let inputs: Vec<Vec<u16>> = vec![
            vec![],
            "short".encode_utf16().collect(),
            "0123456789abcdef".encode_utf16().collect(),
            "0123456789abcdefghijklmnopqrstuvwxyz0123456789!".encode_utf16().collect(),
            "service=auth ☕ status=ok 0123456789abcdef ☕ café résumé 0123456789abcdef!"
                .encode_utf16()
                .collect(),
            "0123456789abcde☕".encode_utf16().collect(),
            "☕☕☕☕☕☕☕☕☕☕☕☕☕☕☕☕☕☕☕☕".encode_utf16().collect(),
            "éééééééééééééééé0123456789abcdefé".encode_utf16().collect(),
            "0123456789abcdef😀0123456789abcdef".encode_utf16().collect(),
            {
                // Unpaired surrogate error after BMP growth.
                let mut v: Vec<u16> = "0123456789abcdef☕0123456789abcdef".encode_utf16().collect();
                v[20] = 0xD83D;
                v
            },
        ];

        static FALLBACK_HITS: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);

        fn decode_u16_arg(mem: &wz_ir::ShadowMemory, args: &[InterpValue]) -> Result<String, ()> {
            let src = match args[0] {
                InterpValue::Ptr(p) => p,
                _ => panic!("expected src ptr"),
            };
            let len = match args[1] {
                InterpValue::Int { bits, .. } => bits as usize,
                _ => 0,
            };
            let raw_src = mem.read_alloc_bytes(src.alloc.unwrap()).unwrap();
            let mut u16s = Vec::with_capacity(len);
            for i in 0..len {
                let off = src.offset as usize + i * 2;
                u16s.push(u16::from_le_bytes([raw_src[off], raw_src[off + 1]]));
            }
            String::from_utf16(&u16s).map_err(|_| ())
        }

        let run_one = |m: &wz_ir::Module, inp: &[u16]| -> (u64, usize) {
            FALLBACK_HITS.store(0, std::sync::atomic::Ordering::SeqCst);
            let mut raw = Vec::with_capacity(inp.len().max(1) * 2);
            if inp.is_empty() {
                raw.extend_from_slice(&[0, 0]);
            } else {
                for &u in inp {
                    raw.extend_from_slice(&u.to_le_bytes());
                }
            }
            let mut vm = Interpreter::new(m, InterpConfig::default());
            vm.register_extern(
                "__RNvCs3G7pDRQHpOl_7___rustc12___rust_alloc",
                |mem, args| {
                    let size = match args[0] {
                        InterpValue::Int { bits, .. } => bits as usize,
                        _ => 0,
                    };
                    let align = match args[1] {
                        InterpValue::Int { bits, .. } => (bits as u32).max(1),
                        _ => 1,
                    };
                    let ptr = mem.alloc_external(&vec![0u8; size.max(1)], align, true);
                    Ok(wz_ir::ExternAction::Return(vec![InterpValue::Ptr(ptr)]))
                },
            );
            vm.register_extern(
                "__RNvCs3G7pDRQHpOl_7___rustc14___rust_realloc",
                |mem, args| {
                    let old_p = match args[0] {
                        InterpValue::Ptr(p) => p,
                        _ => panic!("expected ptr"),
                    };
                    let old_sz = match args[1] {
                        InterpValue::Int { bits, .. } => bits as usize,
                        _ => 0,
                    };
                    let align = match args[2] {
                        InterpValue::Int { bits, .. } => (bits as u32).max(1),
                        _ => 1,
                    };
                    let new_sz = match args[3] {
                        InterpValue::Int { bits, .. } => bits as usize,
                        _ => 0,
                    };
                    let old_bytes = mem.read_alloc_bytes(old_p.alloc.unwrap()).unwrap().to_vec();
                    let mut buf = vec![0u8; new_sz.max(1)];
                    let copy_n = old_sz.min(new_sz).min(old_bytes.len());
                    buf[..copy_n].copy_from_slice(&old_bytes[..copy_n]);
                    let ptr = mem.alloc_external(&buf, align, true);
                    Ok(wz_ir::ExternAction::Return(vec![InterpValue::Ptr(ptr)]))
                },
            );
            vm.register_extern(
                "__RNvCs3G7pDRQHpOl_7___rustc14___rust_dealloc",
                |_mem, _args| Ok(wz_ir::ExternAction::Return(vec![])),
            );
            vm.register_extern("ref_from_utf16_cap", |mem, args| {
                FALLBACK_HITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let cap = match decode_u16_arg(mem, args) {
                    Ok(s) => s.len() as u64,
                    Err(()) => u64::MAX,
                };
                Ok(wz_ir::ExternAction::Return(vec![InterpValue::i64(cap as i64)]))
            });
            vm.register_extern("ref_from_utf16_ptr", |mem, args| {
                let ptr = match decode_u16_arg(mem, args) {
                    Ok(s) => {
                        let b = s.as_bytes();
                        mem.alloc_external(if b.is_empty() { &[0] } else { b }, 1, true)
                    }
                    Err(()) => wz_ir::Pointer::NULL,
                };
                Ok(wz_ir::ExternAction::Return(vec![InterpValue::Ptr(ptr)]))
            });
            vm.register_extern("ref_from_utf16_len", |mem, args| {
                let len = match decode_u16_arg(mem, args) {
                    Ok(s) => s.len() as u64,
                    Err(()) => 0,
                };
                Ok(wz_ir::ExternAction::Return(vec![InterpValue::i64(len as i64)]))
            });

            let ptr = vm.memory_mut().alloc_external(&raw, 2, false);
            let out = vm
                .run(caller_fid, &[InterpValue::Ptr(ptr), InterpValue::i64(inp.len() as i64)])
                .unwrap();
            let val = match out.status {
                InterpStatus::Returned(vals) => match vals[0] {
                    InterpValue::Int { bits, .. } => bits as u64,
                    _ => panic!("expected int"),
                },
                other => panic!("unexpected status: {other:?}"),
            };
            (val, FALLBACK_HITS.load(std::sync::atomic::Ordering::SeqCst))
        };

        for (idx, inp) in inputs.iter().enumerate() {
            let (opt_val, opt_fb) = run_one(&opt, inp);
            let (orig_val, _) = run_one(&orig, inp);
            assert_eq!(opt_val, orig_val, "from_utf16 NEON mismatch on case {idx}");
            if let Ok(s) = String::from_utf16(inp) {
                assert_eq!(opt_val, hash_utf8(&s), "hash mismatch on case {idx}");
            } else {
                assert_eq!(opt_val, 0xDEAD_BEEF, "expected Err sentinel on case {idx}");
            }
            // Cases 2..=7 are >= 16 units and pure ASCII/BMP: MUST NOT fall back!
            if (2..=7).contains(&idx) {
                assert_eq!(opt_fb, 0, "BMP/ASCII case {idx} should not hit fallback");
            }
            // Cases 8..=9 contain surrogates: MUST fall back cleanly.
            if idx >= 8 {
                assert_eq!(opt_fb, 1, "surrogate case {idx} must hit fallback");
            }
        }
    }
}
