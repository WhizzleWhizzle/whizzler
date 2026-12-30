//! Inline overflow-free decimal parser fast path for `core::num::from_str_radix(_, radix)` and
//! `<u64|u32|usize|i64|i32|isize as core::str::traits::FromStr>::from_str`.
//!
//! For `1 <= len <= 19` (`u64`/`usize`), `1 <= len <= 18` (`i64`/`isize`), or `1 <= len <= 9`
//! (`u32`/`i32`), `10^len - 1 < T::MAX`, so accumulation needs zero overflow checks inside the
//! loop. Uses 8-digit SWAR chunks for `len >= 8` plus a tight digit loop (`b - b'0' <= 9`).
//! Non-10 radices, empty inputs, lengths above the safe digit bound, leading `'+'`/`'-'`, or
//! any non-digit byte fall cleanly through to the original call.
//!
//! Soundness / ABI proof:
//! - Defined callees in `Module`: exact `Ok(val)` return layout (`Pair`, `PackedI64`, or `Sret`)
//!   is proved directly on `"0"`, `"5"`, `"9"`, and `"10"` (proving base 10!) via
//!   `eval_pure_callee` (zero guessing).
//! - Extern `libcore` callees (64-bit LE Rust): `Result<T, ParseIntError>` has two non-ZST
//!   variants -> `TagEncoding::Direct` (tag `0` = `Ok` at offset 0): `[I1|I8|I64, I64]` for
//!   `u64`/`usize` and packed `I64` (`(val << 32) | 0`) or `[I1|I8, I32]` for `u32`.

use rustc_hash::FxHashMap;
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, FunctionBuilder, ICmpPred, InstFlags, InstId, Module,
    Opcode, TypeId, ValueId,
};
use wz_target::CallingConv;

use crate::analysis::{ColdTierMap, Tier};
use crate::passes::util::{
    batch_replace_uses, batch_unlink_insts_clean, const_int_of, for_each_inst_value_use,
};
use crate::pipeline::FunctionAnalysisCache;

use super::{
    EvalOutcome, EvalVal, FastPathOkVals, FastPathResultKind, begin_fast_path_splice,
    eval_pure_callee, finish_fast_path_splice, is_legacy_hash_end, remap_moved_pgo,
    strip_opt_v0_disamb, strip_wzm_suffix,
};

const MAX_PARSE_DEC_SITES: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecIntKind {
    U32,
    U64,
    Usize,
    I32,
    I64,
    Isize,
}

impl DecIntKind {
    const fn max_digits(self) -> u64 {
        match self {
            Self::U32 | Self::I32 => 9,
            Self::U64 | Self::Usize => 19,
            Self::I64 | Self::Isize => 18,
        }
    }
    const fn val_ty(self) -> TypeId {
        match self {
            Self::U32 | Self::I32 => TypeId::I32,
            Self::U64 | Self::Usize | Self::I64 | Self::Isize => TypeId::I64,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecOkAbi {
    Pair {
        tys: [TypeId; 2],
        tag_lane: u8,
        tag_val: u128,
        val_ty: TypeId,
    },
    PackedI64 {
        shift: u8,
        tag_bits: u64,
    },
    Sret {
        tag_off: u64,
        tag_ty: TypeId,
        tag_align: u32,
        tag_val: u128,
        val_off: u64,
        val_ty: TypeId,
        val_align: u32,
    },
}

struct ParseDecSite {
    bb: BlockId,
    iid: InstId,
    sret: Option<ValueId>,
    ptr: ValueId,
    len: ValueId,
    radix: Option<ValueId>,
    invoke_normal: Option<BlockId>,
    kind: DecIntKind,
    abi: DecOkAbi,
    extracts: Option<Vec<InstId>>,
}

fn v0_int(b: u8) -> Option<DecIntKind> {
    match b {
        b'y' => Some(DecIntKind::U64),
        b'j' => Some(DecIntKind::Usize),
        b'm' => Some(DecIntKind::U32),
        b'x' => Some(DecIntKind::I64),
        b'i' => Some(DecIntKind::Isize),
        b'l' => Some(DecIntKind::I32),
        _ => None,
    }
}

fn is_opt_inst_crate(s: &str) -> bool {
    if s.is_empty() {
        return true;
    }
    let Some(ident) = s.strip_prefix('C').and_then(strip_opt_v0_disamb) else {
        return false;
    };
    let n = ident.bytes().take_while(u8::is_ascii_digit).count();
    n > 0 && ident[..n].parse::<usize>().ok() == Some(ident.len() - n)
}

fn strip_v0_core_ref(s: &str) -> Option<&str> {
    if let Some(rest) = s.strip_prefix('B') {
        let (idx, tail) = rest.split_once('_')?;
        return (idx.len() <= 8 && idx.bytes().all(|b| b.is_ascii_alphanumeric())).then_some(tail);
    }
    strip_opt_v0_disamb(s.strip_prefix('C')?)?.strip_prefix("4core")
}

fn classify_dec_name(name: &str) -> Option<(DecIntKind, bool)> {
    let clean = strip_wzm_suffix(name);
    match clean {
        "core::num::<impl u64>::from_str_radix"
        | "core::num::<impl u64>::from_ascii_radix"
        | "core::num::from_str_radix::<u64>" => return Some((DecIntKind::U64, true)),
        "core::num::<impl usize>::from_str_radix"
        | "core::num::<impl usize>::from_ascii_radix"
        | "core::num::from_str_radix::<usize>" => return Some((DecIntKind::Usize, true)),
        "core::num::<impl u32>::from_str_radix"
        | "core::num::<impl u32>::from_ascii_radix"
        | "core::num::from_str_radix::<u32>" => return Some((DecIntKind::U32, true)),
        "core::num::<impl i64>::from_str_radix"
        | "core::num::<impl i64>::from_ascii_radix"
        | "core::num::from_str_radix::<i64>" => return Some((DecIntKind::I64, true)),
        "core::num::<impl isize>::from_str_radix"
        | "core::num::<impl isize>::from_ascii_radix"
        | "core::num::from_str_radix::<isize>" => return Some((DecIntKind::Isize, true)),
        "core::num::<impl i32>::from_str_radix"
        | "core::num::<impl i32>::from_ascii_radix"
        | "core::num::from_str_radix::<i32>" => return Some((DecIntKind::I32, true)),
        "<u64 as core::str::traits::FromStr>::from_str" => return Some((DecIntKind::U64, false)),
        "<usize as core::str::traits::FromStr>::from_str" => {
            return Some((DecIntKind::Usize, false));
        }
        "<u32 as core::str::traits::FromStr>::from_str" => return Some((DecIntKind::U32, false)),
        "<i64 as core::str::traits::FromStr>::from_str" => return Some((DecIntKind::I64, false)),
        "<isize as core::str::traits::FromStr>::from_str" => {
            return Some((DecIntKind::Isize, false));
        }
        "<i32 as core::str::traits::FromStr>::from_str" => return Some((DecIntKind::I32, false)),
        _ => {}
    }
    let sym = if clean.starts_with("__") {
        &clean[1..]
    } else {
        clean
    };
    if let Some(rest) = sym.strip_prefix("_RNvM") {
        let after = strip_opt_v0_disamb(strip_opt_v0_disamb(rest)?.strip_prefix("NtC")?)?
            .strip_prefix("4core3num")?;
        let kind = v0_int(*after.as_bytes().first()?)?;
        return matches!(
            &after[1..],
            "14from_str_radix" | "16from_ascii_radix" | "27from_ascii_bytes_radix_impl"
        )
        .then_some((kind, true));
    }
    if let Some(rest) = sym.strip_prefix("_RINvNtC") {
        let after = strip_opt_v0_disamb(rest)?.strip_prefix("4core3num")?;
        let tail = after
            .strip_prefix("14from_str_radix")
            .or_else(|| after.strip_prefix("16from_ascii_radix"))?;
        let kind = v0_int(*tail.as_bytes().first()?)?;
        return is_opt_inst_crate(tail[1..].strip_prefix('E')?).then_some((kind, true));
    }
    if let Some(rest) = sym.strip_prefix("_RNvX") {
        let after = strip_opt_v0_disamb(strip_opt_v0_disamb(rest)?.strip_prefix("NtC")?)?
            .strip_prefix("4core3num")?;
        let kind = v0_int(*after.as_bytes().first()?)?;
        let tr = strip_v0_core_ref(after[1..].strip_prefix("NtNt")?)?;
        return (tr == "3str6traits7FromStr8from_str").then_some((kind, false));
    }
    for (prefix, kind, takes_radix) in [
        ("_ZN4core3num21_$LT$impl$u20$u64$GT$14from_str_radix17h", DecIntKind::U64, true),
        ("_ZN4core3num21_$LT$impl$u20$u32$GT$14from_str_radix17h", DecIntKind::U32, true),
        ("_ZN4core3num23_$LT$impl$u20$usize$GT$14from_str_radix17h", DecIntKind::Usize, true),
        ("_ZN4core3num21_$LT$impl$u20$u64$GT$16from_ascii_radix17h", DecIntKind::U64, true),
        ("_ZN4core3num21_$LT$impl$u20$u32$GT$16from_ascii_radix17h", DecIntKind::U32, true),
        ("_ZN4core3num23_$LT$impl$u20$usize$GT$16from_ascii_radix17h", DecIntKind::Usize, true),
        ("_ZN50_$LT$u64$u20$as$u20$core..str..traits..FromStr$GT$8from_str17h", DecIntKind::U64, false),
        ("_ZN50_$LT$u32$u20$as$u20$core..str..traits..FromStr$GT$8from_str17h", DecIntKind::U32, false),
        ("_ZN52_$LT$usize$u20$as$u20$core..str..traits..FromStr$GT$8from_str17h", DecIntKind::Usize, false),
        ("_ZN4core3num21_$LT$impl$u20$i64$GT$14from_str_radix17h", DecIntKind::I64, true),
        ("_ZN4core3num21_$LT$impl$u20$i32$GT$14from_str_radix17h", DecIntKind::I32, true),
        ("_ZN4core3num23_$LT$impl$u20$isize$GT$14from_str_radix17h", DecIntKind::Isize, true),
        ("_ZN4core3num21_$LT$impl$u20$i64$GT$16from_ascii_radix17h", DecIntKind::I64, true),
        ("_ZN4core3num21_$LT$impl$u20$i32$GT$16from_ascii_radix17h", DecIntKind::I32, true),
        ("_ZN4core3num23_$LT$impl$u20$isize$GT$16from_ascii_radix17h", DecIntKind::Isize, true),
        ("_ZN50_$LT$i64$u20$as$u20$core..str..traits..FromStr$GT$8from_str17h", DecIntKind::I64, false),
        ("_ZN50_$LT$i32$u20$as$u20$core..str..traits..FromStr$GT$8from_str17h", DecIntKind::I32, false),
        ("_ZN52_$LT$isize$u20$as$u20$core..str..traits..FromStr$GT$8from_str17h", DecIntKind::Isize, false),
    ] {
        if let Some(tail) = sym.strip_prefix(prefix) {
            return is_legacy_hash_end(tail).then_some((kind, takes_radix));
        }
    }
    None
}

fn params_match(params: &[TypeId], sret: bool, takes_radix: bool) -> bool {
    match (sret, takes_radix) {
        (false, true) => params == [TypeId::PTR, TypeId::I64, TypeId::I32],
        (false, false) => params == [TypeId::PTR, TypeId::I64],
        (true, true) => params == [TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I32],
        (true, false) => params == [TypeId::PTR, TypeId::PTR, TypeId::I64],
    }
}

fn extern_dec_abi(kind: DecIntKind, returns: &[TypeId]) -> Option<DecOkAbi> {
    match (kind, returns) {
        (DecIntKind::U64 | DecIntKind::Usize | DecIntKind::I64 | DecIntKind::Isize, [t0, TypeId::I64])
            if matches!(*t0, TypeId::I1 | TypeId::I8 | TypeId::I64) =>
        {
            Some(DecOkAbi::Pair {
                tys: [*t0, TypeId::I64],
                tag_lane: 0,
                tag_val: 0,
                val_ty: TypeId::I64,
            })
        }
        (DecIntKind::U32 | DecIntKind::I32, [TypeId::I64]) => Some(DecOkAbi::PackedI64 {
            shift: 32,
            tag_bits: 0,
        }),
        (DecIntKind::U32 | DecIntKind::I32, [t0, TypeId::I32])
            if matches!(*t0, TypeId::I1 | TypeId::I8) =>
        {
            Some(DecOkAbi::Pair {
                tys: [*t0, TypeId::I32],
                tag_lane: 0,
                tag_val: 0,
                val_ty: TypeId::I32,
            })
        }
        _ => None,
    }
}

pub(super) fn matches_callee(module: &Module, id: FuncId) -> bool {
    let Some((kind, takes_radix)) = module.func_name(id).and_then(classify_dec_name) else {
        return false;
    };
    let Some(sig) = module.func_signature(id) else {
        return false;
    };
    if sig.variadic || sig.calling_conv != CallingConv::Rust {
        return false;
    }
    if module.defined_func(id).is_some() {
        return (params_match(&sig.params, false, takes_radix)
            && sig.sret_index().is_none()
            && (1..=2).contains(&sig.returns.len()))
            || (params_match(&sig.params, true, takes_radix)
                && sig.returns.is_empty()
                && matches!(sig.sret_index(), Some(0) | None));
    }
    params_match(&sig.params, false, takes_radix)
        && sig.sret_index().is_none()
        && extern_dec_abi(kind, &sig.returns).is_some()
}

fn prove_dec_ok_abi(callee: &Function, kind: DecIntKind, takes_radix: bool) -> Option<DecOkAbi> {
    let (sig, val_ty) = (&callee.sig, kind.val_ty());
    let run_buf = |sret: bool, buf: &[u8]| {
        let mut ps = Vec::with_capacity(4);
        if sret {
            ps.push(EvalVal::SretPtr(0));
        }
        ps.push(EvalVal::BufPtr(0));
        ps.push(EvalVal::Int(buf.len() as u128, 64));
        if takes_radix {
            ps.push(EvalVal::Int(10, 32));
        }
        eval_pure_callee(callee, &ps, buf)
    };
    if params_match(&sig.params, false, takes_radix) && sig.sret_index().is_none() {
        let (o0, o5, o9, o10) = (
            run_buf(false, b"0")?,
            run_buf(false, b"5")?,
            run_buf(false, b"9")?,
            run_buf(false, b"10")?,
        );
        if !o0.sret_stores.is_empty()
            || !o5.sret_stores.is_empty()
            || !o9.sret_stores.is_empty()
            || !o10.sret_stores.is_empty()
        {
            return None;
        }
        return match sig.returns.as_slice() {
            [t0, t1]
                if t0.is_int()
                    && t1.is_int()
                    && o0.returns.len() == 2
                    && o5.returns.len() == 2
                    && o9.returns.len() == 2
                    && o10.returns.len() == 2 =>
            {
                let pair_ints = |o: &EvalOutcome| match (o.returns[0], o.returns[1]) {
                    (EvalVal::Int(a, _), EvalVal::Int(b, _)) => Some((a, b)),
                    _ => None,
                };
                let ((a0, b0), (a5, b5), (a9, b9), (a10, b10)) = (
                    pair_ints(&o0)?,
                    pair_ints(&o5)?,
                    pair_ints(&o9)?,
                    pair_ints(&o10)?,
                );
                if a0 == a5 && a5 == a9 && a9 == a10 && (b0, b5, b9, b10) == (0, 5, 9, 10) && *t1 == val_ty {
                    Some(DecOkAbi::Pair {
                        tys: [*t0, *t1],
                        tag_lane: 0,
                        tag_val: a0,
                        val_ty,
                    })
                } else if b0 == b5 && b5 == b9 && b9 == b10 && (a0, a5, a9, a10) == (0, 5, 9, 10) && *t0 == val_ty {
                    Some(DecOkAbi::Pair {
                        tys: [*t0, *t1],
                        tag_lane: 1,
                        tag_val: b0,
                        val_ty,
                    })
                } else {
                    None
                }
            }
            [TypeId::I64]
                if matches!(kind, DecIntKind::U32 | DecIntKind::I32)
                    && o0.returns.len() == 1
                    && o5.returns.len() == 1
                    && o9.returns.len() == 1
                    && o10.returns.len() == 1 =>
            {
                let (
                    EvalVal::Int(r0, _),
                    EvalVal::Int(r5, _),
                    EvalVal::Int(r9, _),
                    EvalVal::Int(r10, _),
                ) = (o0.returns[0], o5.returns[0], o9.returns[0], o10.returns[0])
                else {
                    return None;
                };
                let (r0, r5, r9, r10) = (r0 as u64, r5 as u64, r9 as u64, r10 as u64);
                if (r0 >> 32) == 0
                    && r5 == (r0 | (5u64 << 32))
                    && r9 == (r0 | (9u64 << 32))
                    && r10 == (r0 | (10u64 << 32))
                {
                    Some(DecOkAbi::PackedI64 {
                        shift: 32,
                        tag_bits: r0,
                    })
                } else if (r0 & 0xffff_ffff) == 0
                    && r5 == (r0 | 5)
                    && r9 == (r0 | 9)
                    && r10 == (r0 | 10)
                {
                    Some(DecOkAbi::PackedI64 {
                        shift: 0,
                        tag_bits: r0,
                    })
                } else {
                    None
                }
            }
            _ => None,
        };
    }
    if params_match(&sig.params, true, takes_radix)
        && sig.returns.is_empty()
        && matches!(sig.sret_index(), Some(0) | None)
    {
        let (o0, o5, o9, o10) = (
            run_buf(true, b"0")?,
            run_buf(true, b"5")?,
            run_buf(true, b"9")?,
            run_buf(true, b"10")?,
        );
        if o0.sret_stores.len() != 2
            || o5.sret_stores.len() != 2
            || o9.sret_stores.len() != 2
            || o10.sret_stores.len() != 2
        {
            return None;
        }
        let meta = |s: &(u64, TypeId, u32, EvalVal)| (s.0, s.1, s.2);
        let ival = |s: &(u64, TypeId, u32, EvalVal)| match s.3 {
            EvalVal::Int(v, _) => Some(v),
            _ => None,
        };
        if meta(&o0.sret_stores[0]) != meta(&o5.sret_stores[0])
            || meta(&o0.sret_stores[0]) != meta(&o9.sret_stores[0])
            || meta(&o0.sret_stores[0]) != meta(&o10.sret_stores[0])
            || meta(&o0.sret_stores[1]) != meta(&o5.sret_stores[1])
            || meta(&o0.sret_stores[1]) != meta(&o9.sret_stores[1])
            || meta(&o0.sret_stores[1]) != meta(&o10.sret_stores[1])
        {
            return None;
        }
        let ((off0, ty0, al0), (off1, ty1, al1)) =
            (meta(&o0.sret_stores[0]), meta(&o0.sret_stores[1]));
        let (sz0, sz1) = (u64::from(ty0.byte_size(8)?), u64::from(ty1.byte_size(8)?));
        if !ty0.is_int()
            || !ty1.is_int()
            || (off0 < off1.checked_add(sz1)? && off1 < off0.checked_add(sz0)?)
        {
            return None;
        }
        let (v0_0, v0_5, v0_9, v0_10) = (
            ival(&o0.sret_stores[0])?,
            ival(&o5.sret_stores[0])?,
            ival(&o9.sret_stores[0])?,
            ival(&o10.sret_stores[0])?,
        );
        let (v1_0, v1_5, v1_9, v1_10) = (
            ival(&o0.sret_stores[1])?,
            ival(&o5.sret_stores[1])?,
            ival(&o9.sret_stores[1])?,
            ival(&o10.sret_stores[1])?,
        );
        if v0_0 == v0_5
            && v0_5 == v0_9
            && v0_9 == v0_10
            && (v1_0, v1_5, v1_9, v1_10) == (0, 5, 9, 10)
            && ty1 == val_ty
        {
            return Some(DecOkAbi::Sret {
                tag_off: off0,
                tag_ty: ty0,
                tag_align: al0,
                tag_val: v0_0,
                val_off: off1,
                val_ty: ty1,
                val_align: al1,
            });
        }
        if v1_0 == v1_5
            && v1_5 == v1_9
            && v1_9 == v1_10
            && (v0_0, v0_5, v0_9, v0_10) == (0, 5, 9, 10)
            && ty0 == val_ty
        {
            return Some(DecOkAbi::Sret {
                tag_off: off1,
                tag_ty: ty1,
                tag_align: al1,
                tag_val: v1_0,
                val_off: off0,
                val_ty: ty0,
                val_align: al0,
            });
        }
    }
    None
}

fn resolve_dec_ok_abi(module: &Module, id: FuncId) -> Option<(DecIntKind, bool, DecOkAbi)> {
    let (kind, takes_radix) = module.func_name(id).and_then(classify_dec_name)?;
    let sig = module.func_signature(id)?;
    if sig.variadic || sig.calling_conv != CallingConv::Rust {
        return None;
    }
    let abi = if let Some(callee) = module.defined_func(id) {
        prove_dec_ok_abi(callee, kind, takes_radix)?
    } else if params_match(&sig.params, false, takes_radix) && sig.sret_index().is_none() {
        extern_dec_abi(kind, &sig.returns)?
    } else {
        return None;
    };
    Some((kind, takes_radix, abi))
}

fn collect_sites(func: &Function, module: &Module, cold_tiers: &ColdTierMap) -> Vec<ParseDecSite> {
    let mut cache: FxHashMap<FuncId, Option<(DecIntKind, bool, DecOkAbi)>> = FxHashMap::default();
    let mut sites: Vec<ParseDecSite> = Vec::new();
    let mut by_pair: FxHashMap<ValueId, usize> = FxHashMap::default();
    'blocks: for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if func.blocks[bi].cold || cold_tiers.tier(bb) == Tier::Cold {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
                continue;
            }
            let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                continue;
            };
            let CallTarget::Direct(callee_id) = cd.target else {
                continue;
            };
            if cd.funclet.is_some() {
                continue;
            }
            let Some((kind, takes_radix, abi)) = *cache
                .entry(callee_id)
                .or_insert_with(|| resolve_dec_ok_abi(module, callee_id))
            else {
                continue;
            };
            let (invoke_normal, args) = match (inst.op, func.inst_raw_operands(&inst)) {
                (Opcode::Call, args) if func.inst_links[iid.index()].next.is_valid() => (None, args),
                (Opcode::Invoke, [n, u, args @ ..]) if n != u => (Some(BlockId::new(*n)), args),
                _ => continue,
            };
            let (sret, rest) = if matches!(abi, DecOkAbi::Sret { .. }) {
                let Some((&s, r)) = args.split_first() else {
                    continue;
                };
                if inst.result.is_valid() || func.value_type(ValueId::new(s)) != Some(TypeId::PTR) {
                    continue;
                }
                (Some(ValueId::new(s)), r)
            } else {
                (None, args)
            };
            let (ptr, len, radix) = match (takes_radix, rest) {
                (true, &[p, l, r]) => {
                    let rv = ValueId::new(r);
                    if func.value_type(rv) != Some(TypeId::I32) {
                        continue;
                    }
                    let dyn_radix = match const_int_of(func, rv) {
                        Some((10, _)) => None,
                        Some(_) => continue,
                        None => Some(rv),
                    };
                    (ValueId::new(p), ValueId::new(l), dyn_radix)
                }
                (false, &[p, l]) => (ValueId::new(p), ValueId::new(l), None),
                _ => continue,
            };
            if func.value_type(ptr) != Some(TypeId::PTR) || func.value_type(len) != Some(TypeId::I64)
            {
                continue;
            }
            match abi {
                DecOkAbi::Pair { tys, .. }
                    if func.value_type(inst.result) == TypeId::pair(tys[0], tys[1]) => {}
                DecOkAbi::PackedI64 { .. } if func.value_type(inst.result) == Some(TypeId::I64) => {}
                DecOkAbi::Sret { .. } => {}
                _ => continue,
            }
            let is_pair = matches!(abi, DecOkAbi::Pair { .. });
            if is_pair {
                by_pair.insert(inst.result, sites.len());
            }
            sites.push(ParseDecSite {
                bb,
                iid,
                sret,
                ptr,
                len,
                radix,
                invoke_normal,
                kind,
                abi,
                extracts: is_pair.then(Vec::new),
            });
            if sites.len() >= MAX_PARSE_DEC_SITES {
                break 'blocks;
            }
        }
    }
    if !by_pair.is_empty() {
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = &func.insts[iid.index()];
                for_each_inst_value_use(func, inst, |v| {
                    let Some(&idx) = by_pair.get(&v) else {
                        return;
                    };
                    let site = &mut sites[idx];
                    let DecOkAbi::Pair { tys, .. } = site.abi else {
                        return;
                    };
                    if inst.op != Opcode::ExtractResult
                        || inst.aux > 1
                        || func.inst_raw_operands(inst) != [v.raw()]
                        || func.value_type(inst.result) != Some(tys[usize::from(inst.aux)])
                    {
                        site.extracts = None;
                    } else if let Some(ids) = &mut site.extracts {
                        ids.push(iid);
                    }
                });
            }
        }
    }
    sites
}

fn emit_dec_fast_path(
    func: &mut Function,
    site: &ParseDecSite,
    ok_bb: BlockId,
    fallback_bb: BlockId,
) -> ValueId {
    let (entry, ptr, len, max_digits) = (site.bb, site.ptr, site.len, site.kind.max_digits());
    let (region, is_cold) = (func.blocks[entry.index()].region, func.blocks[entry.index()].cold);
    let mut b = FunctionBuilder::new(func);
    let mk = |b: &mut FunctionBuilder<'_>| {
        let bb = b.create_block();
        b.set_block_region(bb, region);
        b.set_block_cold(bb, is_cold);
        bb
    };
    let [bb_chk8, bb_swar, bb_sw_step, bb_sw_done, bb_sc_init, bb_sc_lp, bb_sc_step] =
        std::array::from_fn(|_| mk(&mut b));
    b.switch_to_block(entry);
    if let Some(radix) = site.radix {
        let bb_len = mk(&mut b);
        let c10_r = b.const_int(TypeId::I32, 10);
        let is_dec = b.icmp(ICmpPred::Eq, radix, c10_r);
        b.branch(is_dec, bb_len, fallback_bb);
        b.switch_to_block(bb_len);
    }
    let (c1, c_lim) = (
        b.const_int(TypeId::I64, 1),
        b.const_int(TypeId::I64, u128::from(max_digits - 1)),
    );
    let len_m1 = b.sub(len, c1);
    let in_rng = b.icmp(ICmpPred::Ule, len_m1, c_lim);
    b.branch(in_rng, bb_chk8, fallback_bb);

    b.switch_to_block(bb_chk8);
    let (c0, c8) = (b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 8));
    let has8 = b.icmp(ICmpPred::Uge, len, c8);
    b.branch(has8, bb_swar, bb_sc_init);

    b.switch_to_block(bb_swar);
    let (sw_ip, sw_idx) = b.phi(TypeId::I64, &[(bb_chk8, c0)]);
    let (sw_ap, sw_acc) = b.phi(TypeId::I64, &[(bb_chk8, c0)]);
    let sw_p = b.ptr_offset(ptr, sw_idx);
    let w = b.load(sw_p, TypeId::I64, 1);
    let c30 = b.const_int(TypeId::I64, 0x3030_3030_3030_3030);
    let c06 = b.const_int(TypeId::I64, 0x0606_0606_0606_0606);
    let cf0 = b.const_int(TypeId::I64, 0xF0F0_F0F0_F0F0_F0F0);
    let t1 = b.binop(Opcode::Xor, InstFlags::NONE, w, c30);
    let wp6 = b.add(w, c06);
    let t2 = b.binop(Opcode::Xor, InstFlags::NONE, wp6, c30);
    let t12 = b.binop(Opcode::Or, InstFlags::NONE, t1, t2);
    let bad = b.binop(Opcode::And, InstFlags::NONE, t12, cf0);
    let sw_ok = b.icmp(ICmpPred::Eq, bad, c0);
    b.branch(sw_ok, bb_sw_step, fallback_bb);

    b.switch_to_block(bb_sw_step);
    let c0f = b.const_int(TypeId::I64, 0x0F0F_0F0F_0F0F_0F0F);
    let d0 = b.binop(Opcode::And, InstFlags::NONE, w, c0f);
    let (m1, c10) = (
        b.const_int(TypeId::I64, 0x00FF_00FF_00FF_00FF),
        b.const_int(TypeId::I64, 10),
    );
    let lo1 = b.binop(Opcode::And, InstFlags::NONE, d0, m1);
    let lo1_m = b.mul(lo1, c10);
    let hi1_s = b.binop(Opcode::LShr, InstFlags::NONE, d0, c8);
    let hi1 = b.binop(Opcode::And, InstFlags::NONE, hi1_s, m1);
    let d1 = b.add(lo1_m, hi1);
    let (m2, c16, c100) = (
        b.const_int(TypeId::I64, 0x0000_FFFF_0000_FFFF),
        b.const_int(TypeId::I64, 16),
        b.const_int(TypeId::I64, 100),
    );
    let lo2 = b.binop(Opcode::And, InstFlags::NONE, d1, m2);
    let lo2_m = b.mul(lo2, c100);
    let hi2_s = b.binop(Opcode::LShr, InstFlags::NONE, d1, c16);
    let hi2 = b.binop(Opcode::And, InstFlags::NONE, hi2_s, m2);
    let d2 = b.add(lo2_m, hi2);
    let (m3, c32, c10k, c1e8) = (
        b.const_int(TypeId::I64, 0x0000_0000_FFFF_FFFF),
        b.const_int(TypeId::I64, 32),
        b.const_int(TypeId::I64, 10_000),
        b.const_int(TypeId::I64, 100_000_000),
    );
    let lo3 = b.binop(Opcode::And, InstFlags::NONE, d2, m3);
    let lo3_m = b.mul(lo3, c10k);
    let hi3 = b.binop(Opcode::LShr, InstFlags::NONE, d2, c32);
    let val8 = b.add(lo3_m, hi3);
    let acc_sc = b.mul(sw_acc, c1e8);
    let sw_next_acc = b.add(acc_sc, val8);
    let sw_next_idx = b.add(sw_idx, c8);
    b.add_phi_incoming(sw_ip, bb_sw_step, sw_next_idx);
    b.add_phi_incoming(sw_ap, bb_sw_step, sw_next_acc);
    let rem = b.sub(len, sw_next_idx);
    let more8 = b.icmp(ICmpPred::Uge, rem, c8);
    b.branch(more8, bb_swar, bb_sw_done);

    b.switch_to_block(bb_sw_done);
    let done8 = b.icmp(ICmpPred::Eq, sw_next_idx, len);
    b.branch(done8, ok_bb, bb_sc_init);

    b.switch_to_block(bb_sc_init);
    let (_, init_idx) = b.phi(TypeId::I64, &[(bb_chk8, c0), (bb_sw_done, sw_next_idx)]);
    let (_, init_acc) = b.phi(TypeId::I64, &[(bb_chk8, c0), (bb_sw_done, sw_next_acc)]);
    let (c30_8, c9_8, c10_s) = (
        b.const_int(TypeId::I8, 0x30),
        b.const_int(TypeId::I8, 9),
        b.const_int(TypeId::I64, 10),
    );
    b.jump(bb_sc_lp);

    b.switch_to_block(bb_sc_lp);
    let (sc_ip, sc_idx) = b.phi(TypeId::I64, &[(bb_sc_init, init_idx)]);
    let (sc_ap, sc_acc) = b.phi(TypeId::I64, &[(bb_sc_init, init_acc)]);
    let sc_p = b.ptr_offset(ptr, sc_idx);
    let ch = b.load(sc_p, TypeId::I8, 1);
    let d8 = b.sub(ch, c30_8);
    let is_dig = b.icmp(ICmpPred::Ule, d8, c9_8);
    b.branch(is_dig, bb_sc_step, fallback_bb);

    b.switch_to_block(bb_sc_step);
    let d64 = b.cast(Opcode::ZExt, d8, TypeId::I64);
    let sc_mul = b.mul(sc_acc, c10_s);
    let sc_next_acc = b.add(sc_mul, d64);
    let sc_next_idx = b.add(sc_idx, c1);
    b.add_phi_incoming(sc_ip, bb_sc_step, sc_next_idx);
    b.add_phi_incoming(sc_ap, bb_sc_step, sc_next_acc);
    let sc_done = b.icmp(ICmpPred::Eq, sc_next_idx, len);
    b.branch(sc_done, ok_bb, bb_sc_lp);

    b.switch_to_block(ok_bb);
    let (_, final_acc) = b.phi(
        TypeId::I64,
        &[(bb_sw_done, sw_next_acc), (bb_sc_step, sc_next_acc)],
    );
    final_acc
}

pub(super) fn run(
    func: &mut Function,
    module: &Module,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    let cold_tiers = analyses.cold_tiers(func, Some(module));
    let sites = collect_sites(func, module, cold_tiers);
    if sites.is_empty() {
        return false;
    }

    let mut changed = false;
    let mut moved: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead: Vec<InstId> = Vec::new();

    for site in sites.into_iter().rev() {
        if matches!(site.abi, DecOkAbi::Pair { .. }) && site.extracts.is_none() {
            continue;
        }
        let kind = match site.abi {
            DecOkAbi::Pair { tys, .. } => FastPathResultKind::Pair(tys),
            DecOkAbi::PackedI64 { .. } => FastPathResultKind::Scalar(TypeId::I64),
            DecOkAbi::Sret { .. } => FastPathResultKind::Void,
        };
        let sp = begin_fast_path_splice(
            func,
            site.bb,
            site.iid,
            site.invoke_normal,
            kind,
            &mut moved,
        );
        let final_acc = emit_dec_fast_path(
            func,
            &site,
            sp.ok_bb,
            sp.fallback_bb,
        );
        let ok_vals = {
            let mut b = FunctionBuilder::new(func);
            b.switch_to_block(sp.ok_bb);
            let out = match site.abi {
                DecOkAbi::Pair {
                    tys,
                    tag_lane,
                    tag_val,
                    val_ty,
                } => {
                    let val = if val_ty == TypeId::I32 {
                        b.cast(Opcode::Trunc, final_acc, TypeId::I32)
                    } else {
                        final_acc
                    };
                    let tag = b.const_int(tys[usize::from(tag_lane)], tag_val);
                    FastPathOkVals::Pair(if tag_lane == 0 {
                        [tag, val]
                    } else {
                        [val, tag]
                    })
                }
                DecOkAbi::PackedI64 { shift, tag_bits } => {
                    let shifted = if shift == 0 {
                        final_acc
                    } else {
                        let sh = b.const_int(TypeId::I64, u128::from(shift));
                        b.binop(Opcode::Shl, InstFlags::NONE, final_acc, sh)
                    };
                    let packed = if tag_bits == 0 {
                        shifted
                    } else {
                        let tb = b.const_int(TypeId::I64, u128::from(tag_bits));
                        b.binop(Opcode::Or, InstFlags::NONE, shifted, tb)
                    };
                    FastPathOkVals::Scalar(packed)
                }
                DecOkAbi::Sret {
                    tag_off,
                    tag_ty,
                    tag_align,
                    tag_val,
                    val_off,
                    val_ty,
                    val_align,
                } => {
                    let sret_ptr = site.sret.unwrap();
                    let tag_ptr = if tag_off == 0 {
                        sret_ptr
                    } else {
                        let off = b.const_int(TypeId::I64, u128::from(tag_off));
                        b.ptr_offset(sret_ptr, off)
                    };
                    let tag = b.const_int(tag_ty, tag_val);
                    b.store(tag_ptr, tag, tag_align);
                    let val_ptr = if val_off == 0 {
                        sret_ptr
                    } else {
                        let off = b.const_int(TypeId::I64, u128::from(val_off));
                        b.ptr_offset(sret_ptr, off)
                    };
                    let val = if val_ty == TypeId::I32 {
                        b.cast(Opcode::Trunc, final_acc, TypeId::I32)
                    } else {
                        final_acc
                    };
                    b.store(val_ptr, val, val_align);
                    FastPathOkVals::Void
                }
            };
            b.jump(sp.merge_bb);
            out
        };
        finish_fast_path_splice(
            func,
            &sp,
            ok_vals,
            site.extracts,
            &mut replacements,
            &mut dead,
        );
        changed = true;
    }

    if changed {
        batch_replace_uses(func, &replacements);
        batch_unlink_insts_clean(func, &dead);
        remap_moved_pgo(func, &moved);
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::super::MemcmpInlinePass;
    use super::{DecIntKind, classify_dec_name};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{
        ExternAction, ICmpPred, InterpConfig, InterpError, InterpStatus, InterpValue, Interpreter,
        ModuleBuilder, Opcode, ShadowMemory, Signature, TypeId, verify_module,
    };
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    fn host_u64_from_str(
        mem: &mut ShadowMemory,
        args: &[InterpValue],
    ) -> Result<ExternAction, InterpError> {
        let InterpValue::Ptr(p) = args[0] else {
            panic!("ptr");
        };
        let len = args[1].as_u64().unwrap() as usize;
        let bytes = if len == 0 {
            &[][..]
        } else {
            let all = mem.read_alloc_bytes(p.alloc.unwrap()).unwrap();
            &all[p.offset as usize..p.offset as usize + len]
        };
        let res = std::str::from_utf8(bytes)
            .ok()
            .and_then(|s| s.parse::<u64>().ok());
        let (tag, val) = match res {
            Some(v) => (0u64, v),
            None => (1u64, 0u64),
        };
        Ok(ExternAction::Return(vec![
            InterpValue::int(u128::from(tag), 8),
            InterpValue::i64(val as i64),
        ]))
    }

    fn host_u32_from_str_radix(
        mem: &mut ShadowMemory,
        args: &[InterpValue],
    ) -> Result<ExternAction, InterpError> {
        let InterpValue::Ptr(p) = args[0] else {
            panic!("ptr");
        };
        let len = args[1].as_u64().unwrap() as usize;
        let radix = args[2].as_u64().unwrap() as u32;
        let bytes = if len == 0 {
            &[][..]
        } else {
            let all = mem.read_alloc_bytes(p.alloc.unwrap()).unwrap();
            &all[p.offset as usize..p.offset as usize + len]
        };
        let res = std::str::from_utf8(bytes)
            .ok()
            .and_then(|s| u32::from_str_radix(s, radix).ok());
        let packed = match res {
            Some(v) => u64::from(v) << 32,
            None => 0x101u64,
        };
        Ok(ExternAction::Return(vec![InterpValue::i64(packed as i64)]))
    }

    #[test]
    fn parse_dec_u64_pair_and_u32_packed_match_libcore_across_edges() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let u64_fn = mb.declare_extern(
            "<u64 as core::str::traits::FromStr>::from_str",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I8, TypeId::I64],
                CallingConv::Rust,
            ),
        );
        let u32_fn = mb.declare_extern(
            "core::num::<impl u32>::from_str_radix",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I32],
                vec![TypeId::I64],
                CallingConv::Rust,
            ),
        );
        let f64 = mb.declare_function(
            "parse_u64_wrap",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f64);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let (p, n) = (b.param(0), b.param(1));
            let r = b
                .call(
                    u64_fn,
                    &[p, n],
                    TypeId::pair(TypeId::I8, TypeId::I64).unwrap(),
                    None,
                    None,
                )
                .unwrap();
            let tag = b.extract_result(r, 0);
            let val = b.extract_result(r, 1);
            let t64 = b.cast(Opcode::ZExt, tag, TypeId::I64);
            let z = b.const_int(TypeId::I64, 0);
            let ok = b.icmp(ICmpPred::Eq, t64, z);
            let sent = b.const_int(TypeId::I64, u128::from(u64::MAX));
            let out = b.select(ok, val, sent);
            b.ret(&[out]);
            b.finish();
        }
        let f32 = mb.declare_function(
            "parse_u32_wrap",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f32);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let (p, n) = (b.param(0), b.param(1));
            let r10 = b.const_int(TypeId::I32, 10);
            let packed = b
                .call(u32_fn, &[p, n, r10], TypeId::I64, None, None)
                .unwrap();
            b.ret(&[packed]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(MemcmpInlinePass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();
        assert!(opt.defined_func(f64).unwrap().blocks.len() > 6);
        assert!(opt.defined_func(f32).unwrap().blocks.len() > 6);

        let inputs: &[&[u8]] = &[
            b"",
            b"0",
            b"9",
            b"42",
            b"1234567",
            b"12345678",
            b"123456789",
            b"999999999",
            b"4294967295",
            b"4294967296",
            b"1234567890123456",
            b"1234567890123456789",
            b"18446744073709551615",
            b"18446744073709551616",
            b"+123",
            b"-123",
            b"123a5678",
            b"12345678x",
            b"0000000000000000000",
            b"/",
            b":",
        ];
        for &inp in inputs {
            let pad = if inp.is_empty() { vec![0u8] } else { inp.to_vec() };
            for fid in [f64, f32] {
                let mut vr = Interpreter::new(&orig, InterpConfig::default());
                let mut vo = Interpreter::new(&opt, InterpConfig::default());
                vr.register_extern("<u64 as core::str::traits::FromStr>::from_str", host_u64_from_str);
                vo.register_extern("<u64 as core::str::traits::FromStr>::from_str", host_u64_from_str);
                vr.register_extern("core::num::<impl u32>::from_str_radix", host_u32_from_str_radix);
                vo.register_extern("core::num::<impl u32>::from_str_radix", host_u32_from_str_radix);
                let pr = vr.memory_mut().alloc_external(&pad, 1, false);
                let po = vo.memory_mut().alloc_external(&pad, 1, false);
                let ar = [InterpValue::Ptr(pr), InterpValue::i64(inp.len() as i64)];
                let ao = [InterpValue::Ptr(po), InterpValue::i64(inp.len() as i64)];
                let InterpStatus::Returned(rr) = vr.run(fid, &ar).unwrap().status else {
                    panic!("ref");
                };
                let InterpStatus::Returned(ro) = vo.run(fid, &ao).unwrap().status else {
                    panic!("opt");
                };
                assert_eq!(rr[0].as_u64(), ro[0].as_u64(), "fid={fid:?} inp={inp:?}");
            }
        }
    }

    fn host_i64_from_str_radix(
        mem: &mut ShadowMemory,
        args: &[InterpValue],
    ) -> Result<ExternAction, InterpError> {
        let InterpValue::Ptr(p) = args[0] else {
            panic!("ptr");
        };
        let len = args[1].as_u64().unwrap() as usize;
        let radix = args[2].as_u64().unwrap() as u32;
        let bytes = if len == 0 {
            &[][..]
        } else {
            let all = mem.read_alloc_bytes(p.alloc.unwrap()).unwrap();
            &all[p.offset as usize..p.offset as usize + len]
        };
        let res = std::str::from_utf8(bytes)
            .ok()
            .and_then(|s| i64::from_str_radix(s, radix).ok());
        let (tag, val) = match res {
            Some(v) => (0u64, v),
            None => (1u64, 0i64),
        };
        Ok(ExternAction::Return(vec![
            InterpValue::int(u128::from(tag), 8),
            InterpValue::i64(val),
        ]))
    }

    fn host_i64_from_str_radix_unexpected(
        _mem: &mut ShadowMemory,
        args: &[InterpValue],
    ) -> Result<ExternAction, InterpError> {
        panic!("expected inline radix-10 SWAR fast path without extern call: {args:?}");
    }

    fn host_i32_from_str_radix(
        mem: &mut ShadowMemory,
        args: &[InterpValue],
    ) -> Result<ExternAction, InterpError> {
        let InterpValue::Ptr(p) = args[0] else {
            panic!("ptr");
        };
        let len = args[1].as_u64().unwrap() as usize;
        let radix = args[2].as_u64().unwrap() as u32;
        let bytes = if len == 0 {
            &[][..]
        } else {
            let all = mem.read_alloc_bytes(p.alloc.unwrap()).unwrap();
            &all[p.offset as usize..p.offset as usize + len]
        };
        let res = std::str::from_utf8(bytes)
            .ok()
            .and_then(|s| i32::from_str_radix(s, radix).ok());
        let packed = match res {
            Some(v) => u64::from(v as u32) << 32,
            None => 0x101u64,
        };
        Ok(ExternAction::Return(vec![InterpValue::i64(packed as i64)]))
    }

    #[test]
    fn parse_dec_i64_dynamic_radix_and_signed_symbols_match_libcore() {
        assert_eq!(classify_dec_name("core::num::<impl i64>::from_str_radix"), Some((DecIntKind::I64, true)));
        assert_eq!(classify_dec_name("core::num::<impl i32>::from_str_radix"), Some((DecIntKind::I32, true)));
        assert_eq!(classify_dec_name("core::num::<impl isize>::from_str_radix"), Some((DecIntKind::Isize, true)));
        assert_eq!(classify_dec_name("_RNvMNtCs1234_4core3numl14from_str_radix"), Some((DecIntKind::I32, true)));
        assert_eq!(classify_dec_name("_RNvMNtCs1234_4core3numx14from_str_radix"), Some((DecIntKind::I64, true)));
        assert_eq!(classify_dec_name("_RNvMNtCs1234_4core3numi14from_str_radix"), Some((DecIntKind::Isize, true)));
        assert_eq!(classify_dec_name("_RINvNtCs1234_4core3num14from_str_radixxE"), Some((DecIntKind::I64, true)));
        assert_eq!(
            classify_dec_name("_RNvXNtCs1234_4core3numxNtNtB4_3str6traits7FromStr8from_str"),
            Some((DecIntKind::I64, false))
        );
        assert_eq!(
            classify_dec_name("_ZN4core3num21_$LT$impl$u20$i64$GT$14from_str_radix17h0123456789abcdefE"),
            Some((DecIntKind::I64, true))
        );
        assert_eq!(
            classify_dec_name("_ZN52_$LT$isize$u20$as$u20$core..str..traits..FromStr$GT$8from_str17h0123456789abcdefE"),
            Some((DecIntKind::Isize, false))
        );

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let i64_fn = mb.declare_extern(
            "core::num::<impl i64>::from_str_radix",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I32],
                vec![TypeId::I8, TypeId::I64],
                CallingConv::Rust,
            ),
        );
        let i32_fn = mb.declare_extern(
            "_RNvMNtCs1234_4core3numl14from_str_radix",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I32],
                vec![TypeId::I64],
                CallingConv::Rust,
            ),
        );
        let f_dyn = mb.declare_function(
            "parse_i64_dyn",
            vec![TypeId::PTR, TypeId::I64, TypeId::I32],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_dyn);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let (p, n, r) = (b.param(0), b.param(1), b.param(2));
            let res = b
                .call(
                    i64_fn,
                    &[p, n, r],
                    TypeId::pair(TypeId::I8, TypeId::I64).unwrap(),
                    None,
                    None,
                )
                .unwrap();
            let tag = b.extract_result(res, 0);
            let val = b.extract_result(res, 1);
            let t64 = b.cast(Opcode::ZExt, tag, TypeId::I64);
            let z = b.const_int(TypeId::I64, 0);
            let ok = b.icmp(ICmpPred::Eq, t64, z);
            let sent = b.const_int(TypeId::I64, u128::from(i64::MIN as u64));
            let out = b.select(ok, val, sent);
            b.ret(&[out]);
            b.finish();
        }
        let f_hex = mb.declare_function(
            "parse_i64_hex_const",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_hex);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let (p, n) = (b.param(0), b.param(1));
            let r16 = b.const_int(TypeId::I32, 16);
            let res = b
                .call(
                    i64_fn,
                    &[p, n, r16],
                    TypeId::pair(TypeId::I8, TypeId::I64).unwrap(),
                    None,
                    None,
                )
                .unwrap();
            let val = b.extract_result(res, 1);
            b.ret(&[val]);
            b.finish();
        }
        let f_i32 = mb.declare_function(
            "parse_i32_dyn",
            vec![TypeId::PTR, TypeId::I64, TypeId::I32],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_i32);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let (p, n, r) = (b.param(0), b.param(1), b.param(2));
            let packed = b.call(i32_fn, &[p, n, r], TypeId::I64, None, None).unwrap();
            b.ret(&[packed]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(MemcmpInlinePass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();
        assert!(opt.defined_func(f_dyn).unwrap().blocks.len() > 7);
        assert_eq!(opt.defined_func(f_hex).unwrap().blocks.len(), 1);
        assert!(opt.defined_func(f_i32).unwrap().blocks.len() > 7);

        let cases: &[(i32, &[u8], bool)] = &[
            (10, b"0", true),
            (10, b"42", true),
            (10, b"12345678", true),
            (10, b"123456789012345678", true),
            (10, b"999999999999999999", true),
            (10, b"-42", false),
            (10, b"-12345678", false),
            (10, b"+42", false),
            (10, b"", false),
            (10, b"1234567890123456789", false),
            (10, b"9223372036854775807", false),
            (10, b"9223372036854775808", false),
            (10, b"12a4", false),
            (16, b"42", false),
            (16, b"12345678", false),
            (16, b"deadbeef", false),
            (16, b"-1a", false),
            (2, b"101010", false),
        ];
        for &(radix, inp, fast) in cases {
            let pad = if inp.is_empty() { vec![0u8] } else { inp.to_vec() };
            let mut vr = Interpreter::new(&orig, InterpConfig::default());
            let mut vo = Interpreter::new(&opt, InterpConfig::default());
            vr.register_extern("core::num::<impl i64>::from_str_radix", host_i64_from_str_radix);
            vo.register_extern(
                "core::num::<impl i64>::from_str_radix",
                if fast {
                    host_i64_from_str_radix_unexpected as wz_ir::ExternHandler
                } else {
                    host_i64_from_str_radix as wz_ir::ExternHandler
                },
            );
            let pr = vr.memory_mut().alloc_external(&pad, 1, false);
            let po = vo.memory_mut().alloc_external(&pad, 1, false);
            let ar = [InterpValue::Ptr(pr), InterpValue::i64(inp.len() as i64), InterpValue::i32(radix)];
            let ao = [InterpValue::Ptr(po), InterpValue::i64(inp.len() as i64), InterpValue::i32(radix)];
            let InterpStatus::Returned(rr) = vr.run(f_dyn, &ar).unwrap().status else { panic!("ref") };
            let InterpStatus::Returned(ro) = vo.run(f_dyn, &ao).unwrap().status else { panic!("opt") };
            assert_eq!(rr[0].as_u64(), ro[0].as_u64(), "radix={radix} inp={inp:?}");
        }
        let i32_cases: &[(i32, &[u8])] =
            &[(10, b"999999999"), (10, b"-7"), (10, b"1000000000"), (16, b"1f")];
        for &(radix, inp) in i32_cases {
            let mut vr = Interpreter::new(&orig, InterpConfig::default());
            let mut vo = Interpreter::new(&opt, InterpConfig::default());
            vr.register_extern("_RNvMNtCs1234_4core3numl14from_str_radix", host_i32_from_str_radix);
            vo.register_extern("_RNvMNtCs1234_4core3numl14from_str_radix", host_i32_from_str_radix);
            let pr = vr.memory_mut().alloc_external(inp, 1, false);
            let po = vo.memory_mut().alloc_external(inp, 1, false);
            let ar = [InterpValue::Ptr(pr), InterpValue::i64(inp.len() as i64), InterpValue::i32(radix)];
            let ao = [InterpValue::Ptr(po), InterpValue::i64(inp.len() as i64), InterpValue::i32(radix)];
            let InterpStatus::Returned(rr) = vr.run(f_i32, &ar).unwrap().status else { panic!("ref") };
            let InterpStatus::Returned(ro) = vo.run(f_i32, &ao).unwrap().status else { panic!("opt") };
            assert_eq!(rr[0].as_u64(), ro[0].as_u64(), "i32 radix={radix} inp={inp:?}");
        }
    }
}
