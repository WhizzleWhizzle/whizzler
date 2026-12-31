//! Exact `QF_BV` SMT-LIB2 symbolic translator for acyclic `wz-ir` functions.
//!
//! Models `wz-ir`'s reference interpreter (`v2/crates/wz-ir/src/interp.rs`), including:
//! - Deferred `poison` (`NSW`/`NUW`/`EXACT`, oversized shifts, selective `Select` propagation)
//! - Immediate UB (`SDiv`/`UDiv`/`SRem`/`URem` by zero / `INT_MIN / -1` / poison operand,
//!   `AddCarry`/`SubBorrow` poison operand, `Branch`/`Switch` poison condition, `Unreachable`,
//!   out-of-bounds or misaligned `.rodata` `Load`)
//! - Deterministic `Trap(TrapCode)` preservation
//! - Immutable `.rodata` `AddrOfGlobal` + `PtrOffset` + `Load` lookup tables (`SwitchLutPass`)

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fmt::Write as _;

use wz_ir::{
    BlockId, ConstData, DataId, Function, ICmpPred, InstFlags, Module, Opcode, TypeId, ValueId,
};

fn bv_const(val: u128, w: u8) -> String {
    let mask = if w == 128 {
        u128::MAX
    } else {
        (1u128 << w) - 1
    };
    let v = val & mask;
    if w == 1 {
        format!("#b{}", v & 1)
    } else {
        format!("(_ bv{v} {w})")
    }
}

fn bv_int_min(w: u8) -> String {
    let min_v = if w == 128 {
        1u128 << 127
    } else {
        1u128 << (w - 1)
    };
    bv_const(min_v, w)
}

fn bv_all_ones(w: u8) -> String {
    let mask = if w == 128 {
        u128::MAX
    } else {
        (1u128 << w) - 1
    };
    bv_const(mask, w)
}

pub(crate) fn scalar_int_width(ty: TypeId) -> Option<u8> {
    let w = ty.int_bits()?;
    matches!(w, 1 | 8 | 16 | 32 | 64 | 128).then_some(w)
}

fn bv_clz(x: &str, w: u8) -> String {
    let mut expr = bv_const(u128::from(w), w);
    for i in 0..w {
        let lz = u128::from(w - 1 - i);
        expr = format!(
            "(ite (= ((_ extract {i} {i}) {x}) #b1) {} {expr})",
            bv_const(lz, w)
        );
    }
    expr
}

fn bv_ctz(x: &str, w: u8) -> String {
    let mut expr = bv_const(u128::from(w), w);
    for i in (0..w).rev() {
        expr = format!(
            "(ite (= ((_ extract {i} {i}) {x}) #b1) {} {expr})",
            bv_const(u128::from(i), w)
        );
    }
    expr
}

fn bv_popcnt(x: &str, w: u8) -> String {
    if w == 1 {
        return x.to_owned();
    }
    let mut terms = Vec::with_capacity(usize::from(w));
    for i in 0..w {
        terms.push(format!(
            "((_ zero_extend {}) ((_ extract {i} {i}) {x}))",
            w - 1
        ));
    }
    let mut acc = terms[0].clone();
    for t in &terms[1..] {
        acc = format!("(bvadd {acc} {t})");
    }
    acc
}

fn bv_bswap(x: &str, w: u8) -> String {
    let bytes = w / 8;
    if bytes <= 1 {
        return x.to_owned();
    }
    let mut out = String::from("(concat");
    for i in 0..bytes {
        let lo = i * 8;
        let hi = lo + 7;
        write!(out, " ((_ extract {hi} {lo}) {x})").unwrap();
    }
    out.push(')');
    out
}

fn bv_bitrev(x: &str, w: u8) -> String {
    if w == 1 {
        return x.to_owned();
    }
    let mut out = String::from("(concat");
    for i in 0..w {
        write!(out, " ((_ extract {i} {i}) {x})").unwrap();
    }
    out.push(')');
    out
}

#[derive(Clone)]
enum SymVal {
    Int {
        val: String,
        pois: String,
        width: u8,
    },
    Pair {
        f0_val: String,
        f0_pois: String,
        f0_w: u8,
        f1_val: String,
        f1_pois: String,
        f1_w: u8,
    },
    RodataPtr {
        data_id: DataId,
        offset: String,
        pois: String,
    },
}

struct EncodedFunc {
    ret_width: u8,
    ub: String,
    trapped: String,
    trap_code: String,
    ret_val: String,
    ret_pois: String,
}

fn topo_order_acyclic(func: &Function) -> Result<Vec<BlockId>, String> {
    let entry = BlockId::new(0);
    if func.blocks.is_empty() {
        return Err("empty function".to_owned());
    }
    let mut succs: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    let mut reachable = BTreeSet::new();
    let mut q = VecDeque::new();
    reachable.insert(entry);
    q.push_back(entry);
    while let Some(bb) = q.pop_front() {
        let term_id = func.blocks[bb.index()].last_inst;
        if !term_id.is_valid() {
            return Err(format!("block {bb} has no terminator"));
        }
        let term = func.insts[term_id.index()];
        let ops = func.inst_raw_operands(&term);
        let mut s = Vec::new();
        match term.op {
            Opcode::Jump => s.push(BlockId::new(ops[0])),
            Opcode::Branch => {
                s.push(BlockId::new(ops[1]));
                s.push(BlockId::new(ops[2]));
            }
            Opcode::Switch => {
                s.push(BlockId::new(ops[1]));
                for &(_, target) in &func.aux_switches[term.aux as usize].cases {
                    s.push(target);
                }
            }
            Opcode::Return | Opcode::Unreachable | Opcode::Trap => {}
            other => return Err(format!("unsupported terminator {other}")),
        }
        for &t in &s {
            if reachable.insert(t) {
                q.push_back(t);
            }
        }
        succs.insert(bb, s);
    }

    let mut indeg: BTreeMap<BlockId, usize> = reachable.iter().map(|&b| (b, 0)).collect();
    for (&b, s) in &succs {
        let uniq: BTreeSet<BlockId> = s.iter().copied().collect();
        for t in uniq {
            if t == b {
                return Err("self-loop".to_owned());
            }
            *indeg.get_mut(&t).unwrap() += 1;
        }
    }
    let mut ready: VecDeque<BlockId> = indeg
        .iter()
        .filter_map(|(&b, &d)| (d == 0).then_some(b))
        .collect();
    let mut order = Vec::with_capacity(reachable.len());
    while let Some(bb) = ready.pop_front() {
        order.push(bb);
        let uniq: BTreeSet<BlockId> = succs[&bb].iter().copied().collect();
        for t in uniq {
            let d = indeg.get_mut(&t).unwrap();
            *d -= 1;
            if *d == 0 {
                ready.push_back(t);
            }
        }
    }
    if order.len() != reachable.len() {
        return Err("CFG contains cycle/loop".to_owned());
    }
    Ok(order)
}

fn emit_define(smt: &mut String, name: &str, sort: &str, body: &str) {
    writeln!(smt, "(define-fun {name} () {sort} {body})").unwrap();
}

fn smt_or(terms: &[String]) -> String {
    match terms.len() {
        0 => "false".to_owned(),
        1 => terms[0].clone(),
        _ => format!("(or {})", terms.join(" ")),
    }
}

fn get_int(sym: &HashMap<ValueId, SymVal>, vid: ValueId) -> Result<(String, String, u8), String> {
    match sym.get(&vid) {
        Some(SymVal::Int { val, pois, width }) => Ok((val.clone(), pois.clone(), *width)),
        Some(_) => Err(format!("expected scalar int for {vid}")),
        None => Err(format!("unresolved value {vid}")),
    }
}

fn get_rodata_ptr(
    sym: &HashMap<ValueId, SymVal>,
    vid: ValueId,
) -> Result<(DataId, String, String), String> {
    match sym.get(&vid) {
        Some(SymVal::RodataPtr {
            data_id,
            offset,
            pois,
        }) => Ok((*data_id, offset.clone(), pois.clone())),
        Some(_) => Err(format!("unsupported non-rodata pointer {vid}")),
        None => Err(format!("unresolved pointer {vid}")),
    }
}

fn unsigned_add_ovf(a: &str, b: &str, w: u8) -> String {
    format!(
        "(not (= ((_ extract {w} {w}) (bvadd ((_ zero_extend 1) {a}) ((_ zero_extend 1) {b}))) #b0))"
    )
}

fn signed_add_ovf(a: &str, b: &str, w: u8) -> String {
    let hi = w - 1;
    format!(
        "(not (= ((_ extract {w} {w}) (bvadd ((_ sign_extend 1) {a}) ((_ sign_extend 1) {b}))) ((_ extract {hi} {hi}) (bvadd {a} {b}))))"
    )
}

fn signed_sub_ovf(a: &str, b: &str, w: u8) -> String {
    let hi = w - 1;
    format!(
        "(not (= ((_ extract {w} {w}) (bvsub ((_ sign_extend 1) {a}) ((_ sign_extend 1) {b}))) ((_ extract {hi} {hi}) (bvsub {a} {b}))))"
    )
}

fn unsigned_mul_ovf(a: &str, b: &str, w: u8) -> String {
    let top = 2 * usize::from(w) - 1;
    format!(
        "(not (= ((_ extract {top} {w}) (bvmul ((_ zero_extend {w}) {a}) ((_ zero_extend {w}) {b}))) {}))",
        bv_const(0, w)
    )
}

fn signed_mul_ovf(a: &str, b: &str, w: u8) -> String {
    format!(
        "(not (= (bvmul ((_ sign_extend {w}) {a}) ((_ sign_extend {w}) {b})) ((_ sign_extend {w}) (bvmul {a} {b}))))"
    )
}

fn encode_int_binop(
    op: Opcode,
    flags: InstFlags,
    a: &str,
    ap: &str,
    b: &str,
    bp: &str,
    w: u8,
) -> (String, String, Option<String>) {
    let mut pois = vec![ap.to_owned(), bp.to_owned()];
    let mut ub = None;
    let val = match op {
        Opcode::Add => {
            if flags.contains(InstFlags::NSW) {
                pois.push(signed_add_ovf(a, b, w));
            }
            if flags.contains(InstFlags::NUW) {
                pois.push(unsigned_add_ovf(a, b, w));
            }
            format!("(bvadd {a} {b})")
        }
        Opcode::Sub => {
            if flags.contains(InstFlags::NSW) {
                pois.push(signed_sub_ovf(a, b, w));
            }
            if flags.contains(InstFlags::NUW) {
                pois.push(format!("(bvult {a} {b})"));
            }
            format!("(bvsub {a} {b})")
        }
        Opcode::Mul => {
            if flags.contains(InstFlags::NSW) {
                pois.push(signed_mul_ovf(a, b, w));
            }
            if flags.contains(InstFlags::NUW) {
                pois.push(unsigned_mul_ovf(a, b, w));
            }
            format!("(bvmul {a} {b})")
        }
        Opcode::SDiv => {
            let zero = bv_const(0, w);
            let min_v = bv_int_min(w);
            let neg1 = bv_all_ones(w);
            ub = Some(format!(
                "(or {ap} {bp} (= {b} {zero}) (and (= {a} {min_v}) (= {b} {neg1})))"
            ));
            pois.clear();
            if flags.contains(InstFlags::EXACT) {
                pois.push(format!("(not (= (bvsrem {a} {b}) {zero}))"));
            }
            format!("(bvsdiv {a} {b})")
        }
        Opcode::UDiv => {
            let zero = bv_const(0, w);
            ub = Some(format!("(or {ap} {bp} (= {b} {zero}))"));
            pois.clear();
            if flags.contains(InstFlags::EXACT) {
                pois.push(format!("(not (= (bvurem {a} {b}) {zero}))"));
            }
            format!("(bvudiv {a} {b})")
        }
        Opcode::SRem => {
            let zero = bv_const(0, w);
            let min_v = bv_int_min(w);
            let neg1 = bv_all_ones(w);
            ub = Some(format!(
                "(or {ap} {bp} (= {b} {zero}) (and (= {a} {min_v}) (= {b} {neg1})))"
            ));
            pois.clear();
            format!("(bvsrem {a} {b})")
        }
        Opcode::URem => {
            let zero = bv_const(0, w);
            ub = Some(format!("(or {ap} {bp} (= {b} {zero}))"));
            pois.clear();
            format!("(bvurem {a} {b})")
        }
        Opcode::And => format!("(bvand {a} {b})"),
        Opcode::Or => format!("(bvor {a} {b})"),
        Opcode::Xor => format!("(bvxor {a} {b})"),
        Opcode::Shl => {
            let oob = if w == 1 {
                format!("(= {b} #b1)")
            } else {
                format!("(bvuge {b} {})", bv_const(u128::from(w), w))
            };
            pois.push(oob.clone());
            let shifted = format!("(bvshl {a} {b})");
            if flags.contains(InstFlags::NUW) {
                pois.push(format!(
                    "(and (not {oob}) (not (= (bvlshr {shifted} {b}) {a})))"
                ));
            }
            if flags.contains(InstFlags::NSW) {
                pois.push(format!(
                    "(and (not {oob}) (not (= (bvashr {shifted} {b}) {a})))"
                ));
            }
            shifted
        }
        Opcode::LShr => {
            let oob = if w == 1 {
                format!("(= {b} #b1)")
            } else {
                format!("(bvuge {b} {})", bv_const(u128::from(w), w))
            };
            pois.push(oob.clone());
            let shifted = format!("(bvlshr {a} {b})");
            if flags.contains(InstFlags::EXACT) {
                pois.push(format!(
                    "(and (not {oob}) (not (= (bvshl {shifted} {b}) {a})))"
                ));
            }
            shifted
        }
        Opcode::AShr => {
            let oob = if w == 1 {
                format!("(= {b} #b1)")
            } else {
                format!("(bvuge {b} {})", bv_const(u128::from(w), w))
            };
            pois.push(oob.clone());
            let shifted = format!("(bvashr {a} {b})");
            if flags.contains(InstFlags::EXACT) {
                pois.push(format!(
                    "(and (not {oob}) (not (= (bvshl {shifted} {b}) {a})))"
                ));
            }
            shifted
        }
        Opcode::Rotl => {
            if w == 1 {
                a.to_owned()
            } else {
                let w_bv = bv_const(u128::from(w), w);
                let amt = format!("(bvurem {b} {w_bv})");
                format!("(bvor (bvshl {a} {amt}) (bvlshr {a} (bvsub {w_bv} {amt})))")
            }
        }
        Opcode::Rotr => {
            if w == 1 {
                a.to_owned()
            } else {
                let w_bv = bv_const(u128::from(w), w);
                let amt = format!("(bvurem {b} {w_bv})");
                format!("(bvor (bvlshr {a} {amt}) (bvshl {a} (bvsub {w_bv} {amt})))")
            }
        }
        _ => unreachable!(),
    };
    (val, smt_or(&pois), ub)
}

fn encode_function(
    smt: &mut String,
    prefix: &str,
    module: &Module,
    func: &Function,
    param_names: &[String],
) -> Result<EncodedFunc, String> {
    if func.sig.returns.len() != 1 {
        return Err(format!(
            "expected 1 return value, got {}",
            func.sig.returns.len()
        ));
    }
    let ret_width = scalar_int_width(func.sig.returns[0])
        .ok_or_else(|| format!("unsupported return type {:?}", func.sig.returns[0]))?;
    if func.sig.params.len() != param_names.len() {
        return Err("parameter count mismatch".to_owned());
    }

    let order = topo_order_acyclic(func)?;
    let mut sym: HashMap<ValueId, SymVal> = HashMap::new();
    for (idx, (&pid, &ty)) in func.params.iter().zip(func.sig.params.iter()).enumerate() {
        let w = scalar_int_width(ty).ok_or_else(|| format!("unsupported param type {ty:?}"))?;
        sym.insert(
            pid,
            SymVal::Int {
                val: param_names[idx].clone(),
                pois: "false".to_owned(),
                width: w,
            },
        );
    }

    let mut incoming_edges: HashMap<BlockId, Vec<(BlockId, String)>> = HashMap::new();
    let mut ub_terms: Vec<String> = Vec::new();
    let mut ret_sites: Vec<(String, String, String)> = Vec::new();
    let mut trap_sites: Vec<(String, u16)> = Vec::new();
    let mut seq = 0usize;

    let mut next_name = |tag: &str| {
        seq += 1;
        format!("{prefix}_{tag}_{seq}")
    };

    for &bb in &order {
        let r_name = format!("{prefix}_reach_b{}", bb.index());
        if bb == BlockId::new(0) {
            emit_define(smt, &r_name, "Bool", "true");
        } else {
            let edges: Vec<String> = incoming_edges
                .get(&bb)
                .map(|v| v.iter().map(|(_, e)| e.clone()).collect())
                .unwrap_or_default();
            emit_define(smt, &r_name, "Bool", &smt_or(&edges));
        }

        for inst_id in func.block_insts(bb) {
            let inst = func.insts[inst_id.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Phi => {
                    let res_ty = func.value_type(inst.result).ok_or("missing phi type")?;
                    let w = scalar_int_width(res_ty)
                        .ok_or_else(|| format!("unsupported phi type {res_ty:?}"))?;
                    let edges = incoming_edges.get(&bb).cloned().unwrap_or_default();
                    let mut pairs: Vec<(String, String, String)> = Vec::new();
                    for &[pred_raw, val_raw] in ops.as_chunks::<2>().0 {
                        let pred_bb = BlockId::new(pred_raw);
                        let val_id = ValueId::new(val_raw);
                        let matched: Vec<String> = edges
                            .iter()
                            .filter(|(p, _)| *p == pred_bb)
                            .map(|(_, c)| c.clone())
                            .collect();
                        if matched.is_empty() {
                            continue;
                        }
                        let edge_cond = smt_or(&matched);
                        let (val, pois, width) = get_int(&sym, val_id)?;
                        if width != w {
                            return Err("phi width mismatch".to_owned());
                        }
                        pairs.push((edge_cond, val, pois));
                    }
                    if pairs.is_empty() {
                        return Err("phi has no reachable incoming edges".to_owned());
                    }
                    let mut val_expr = pairs[0].1.clone();
                    let mut pois_expr = pairs[0].2.clone();
                    for (cond, v, p) in pairs.iter().skip(1) {
                        val_expr = format!("(ite {cond} {v} {val_expr})");
                        pois_expr = format!("(ite {cond} {p} {pois_expr})");
                    }
                    let vn = next_name("phi_v");
                    let pn = next_name("phi_p");
                    emit_define(smt, &vn, &format!("(_ BitVec {w})"), &val_expr);
                    emit_define(smt, &pn, "Bool", &pois_expr);
                    sym.insert(
                        inst.result,
                        SymVal::Int {
                            val: vn,
                            pois: pn,
                            width: w,
                        },
                    );
                }
                Opcode::ConstInt => {
                    let res_ty = func.value_type(inst.result).ok_or("missing const type")?;
                    let w = scalar_int_width(res_ty)
                        .ok_or_else(|| format!("unsupported const type {res_ty:?}"))?;
                    let ConstData::Int(v) = func.aux_consts[inst.ops_start as usize] else {
                        return Err("bad ConstInt".to_owned());
                    };
                    sym.insert(
                        inst.result,
                        SymVal::Int {
                            val: bv_const(v, w),
                            pois: "false".to_owned(),
                            width: w,
                        },
                    );
                }
                Opcode::ConstZero => {
                    let res_ty = func.value_type(inst.result).ok_or("missing zero type")?;
                    let w = scalar_int_width(res_ty)
                        .ok_or_else(|| format!("unsupported zero type {res_ty:?}"))?;
                    sym.insert(
                        inst.result,
                        SymVal::Int {
                            val: bv_const(0, w),
                            pois: "false".to_owned(),
                            width: w,
                        },
                    );
                }
                Opcode::ConstPoison => {
                    let res_ty = func.value_type(inst.result).ok_or("missing poison type")?;
                    let w = scalar_int_width(res_ty)
                        .ok_or_else(|| format!("unsupported poison type {res_ty:?}"))?;
                    sym.insert(
                        inst.result,
                        SymVal::Int {
                            val: bv_const(0, w),
                            pois: "true".to_owned(),
                            width: w,
                        },
                    );
                }
                Opcode::ExtractResult => {
                    let src = sym
                        .get(&ValueId::new(ops[0]))
                        .ok_or("missing ExtractResult operand")?;
                    let SymVal::Pair {
                        f0_val,
                        f0_pois,
                        f0_w,
                        f1_val,
                        f1_pois,
                        f1_w,
                    } = src
                    else {
                        return Err("ExtractResult on non-pair".to_owned());
                    };
                    let extracted = match inst.aux {
                        0 => SymVal::Int {
                            val: f0_val.clone(),
                            pois: f0_pois.clone(),
                            width: *f0_w,
                        },
                        1 => SymVal::Int {
                            val: f1_val.clone(),
                            pois: f1_pois.clone(),
                            width: *f1_w,
                        },
                        other => return Err(format!("ExtractResult lane {other} out of range")),
                    };
                    sym.insert(inst.result, extracted);
                }
                Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::SDiv
                | Opcode::UDiv
                | Opcode::SRem
                | Opcode::URem
                | Opcode::And
                | Opcode::Or
                | Opcode::Xor
                | Opcode::Shl
                | Opcode::LShr
                | Opcode::AShr
                | Opcode::Rotl
                | Opcode::Rotr => {
                    let (a_val, a_pois, w) = get_int(&sym, ValueId::new(ops[0]))?;
                    let (b_val, b_pois, wb) = get_int(&sym, ValueId::new(ops[1]))?;
                    if w != wb {
                        return Err("binop width mismatch".to_owned());
                    }
                    let (val_expr, pois_expr, inst_ub) =
                        encode_int_binop(inst.op, inst.flags, &a_val, &a_pois, &b_val, &b_pois, w);
                    if let Some(u) = inst_ub {
                        ub_terms.push(format!("(and {r_name} {u})"));
                    }
                    let vn = next_name("v");
                    let pn = next_name("p");
                    emit_define(smt, &vn, &format!("(_ BitVec {w})"), &val_expr);
                    emit_define(smt, &pn, "Bool", &pois_expr);
                    sym.insert(
                        inst.result,
                        SymVal::Int {
                            val: vn,
                            pois: pn,
                            width: w,
                        },
                    );
                }
                Opcode::Neg
                | Opcode::Not
                | Opcode::Clz
                | Opcode::Ctz
                | Opcode::Popcnt
                | Opcode::Bswap
                | Opcode::BitRev => {
                    let (a_val, a_pois, w) = get_int(&sym, ValueId::new(ops[0]))?;
                    let (val_expr, extra_pois) = match inst.op {
                        Opcode::Neg => {
                            let nsw = inst
                                .flags
                                .contains(InstFlags::NSW)
                                .then(|| format!("(= {a_val} {})", bv_int_min(w)));
                            (format!("(bvneg {a_val})"), nsw)
                        }
                        Opcode::Not => (format!("(bvnot {a_val})"), None),
                        Opcode::Clz => (bv_clz(&a_val, w), None),
                        Opcode::Ctz => (bv_ctz(&a_val, w), None),
                        Opcode::Popcnt => (bv_popcnt(&a_val, w), None),
                        Opcode::Bswap => (bv_bswap(&a_val, w), None),
                        Opcode::BitRev => (bv_bitrev(&a_val, w), None),
                        _ => unreachable!(),
                    };
                    let pois_expr = match extra_pois {
                        Some(ep) => format!("(or {a_pois} {ep})"),
                        None => a_pois,
                    };
                    let vn = next_name("u");
                    let pn = next_name("up");
                    emit_define(smt, &vn, &format!("(_ BitVec {w})"), &val_expr);
                    emit_define(smt, &pn, "Bool", &pois_expr);
                    sym.insert(
                        inst.result,
                        SymVal::Int {
                            val: vn,
                            pois: pn,
                            width: w,
                        },
                    );
                }
                Opcode::AddOverflow | Opcode::SubOverflow | Opcode::MulOverflow => {
                    let (a_val, a_pois, w) = get_int(&sym, ValueId::new(ops[0]))?;
                    let (b_val, b_pois, wb) = get_int(&sym, ValueId::new(ops[1]))?;
                    if w != wb {
                        return Err("overflow op width mismatch".to_owned());
                    }
                    let signed = inst.flags.contains(InstFlags::SIGNED);
                    let (res_expr, ovf_expr) = match inst.op {
                        Opcode::AddOverflow => (
                            format!("(bvadd {a_val} {b_val})"),
                            if signed {
                                signed_add_ovf(&a_val, &b_val, w)
                            } else {
                                unsigned_add_ovf(&a_val, &b_val, w)
                            },
                        ),
                        Opcode::SubOverflow => (
                            format!("(bvsub {a_val} {b_val})"),
                            if signed {
                                signed_sub_ovf(&a_val, &b_val, w)
                            } else {
                                format!("(bvult {a_val} {b_val})")
                            },
                        ),
                        Opcode::MulOverflow => (
                            format!("(bvmul {a_val} {b_val})"),
                            if signed {
                                signed_mul_ovf(&a_val, &b_val, w)
                            } else {
                                unsigned_mul_ovf(&a_val, &b_val, w)
                            },
                        ),
                        _ => unreachable!(),
                    };
                    let v0 = next_name("ov_v");
                    let v1 = next_name("ov_f");
                    let vp = next_name("ov_p");
                    emit_define(smt, &v0, &format!("(_ BitVec {w})"), &res_expr);
                    emit_define(smt, &v1, "(_ BitVec 1)", &format!("(ite {ovf_expr} #b1 #b0)"));
                    emit_define(smt, &vp, "Bool", &format!("(or {a_pois} {b_pois})"));
                    sym.insert(
                        inst.result,
                        SymVal::Pair {
                            f0_val: v0,
                            f0_pois: vp.clone(),
                            f0_w: w,
                            f1_val: v1,
                            f1_pois: vp,
                            f1_w: 1,
                        },
                    );
                }
                Opcode::AddCarry | Opcode::SubBorrow => {
                    let (a_val, a_pois, w) = get_int(&sym, ValueId::new(ops[0]))?;
                    let (b_val, b_pois, wb) = get_int(&sym, ValueId::new(ops[1]))?;
                    let (c_val, c_pois, wc) = get_int(&sym, ValueId::new(ops[2]))?;
                    if w != wb || wc != 1 {
                        return Err("carry/borrow width mismatch".to_owned());
                    }
                    // Reference interpreter calls require_int/require_bool directly -> immediate UB on poison.
                    ub_terms.push(format!("(and {r_name} (or {a_pois} {b_pois} {c_pois}))"));
                    let ext_a = format!("((_ zero_extend 1) {a_val})");
                    let ext_b = format!("((_ zero_extend 1) {b_val})");
                    let ext_c = format!("((_ zero_extend {w}) {c_val})");
                    let wide = next_name("cb_w");
                    let wide_expr = if inst.op == Opcode::AddCarry {
                        format!("(bvadd (bvadd {ext_a} {ext_b}) {ext_c})")
                    } else {
                        format!("(bvsub (bvsub {ext_a} {ext_b}) {ext_c})")
                    };
                    emit_define(
                        smt,
                        &wide,
                        &format!("(_ BitVec {})", usize::from(w) + 1),
                        &wide_expr,
                    );
                    let v0 = next_name("cb_v");
                    let v1 = next_name("cb_f");
                    emit_define(
                        smt,
                        &v0,
                        &format!("(_ BitVec {w})"),
                        &format!("((_ extract {} 0) {wide})", w - 1),
                    );
                    emit_define(smt, &v1, "(_ BitVec 1)", &format!("((_ extract {w} {w}) {wide})"));
                    sym.insert(
                        inst.result,
                        SymVal::Pair {
                            f0_val: v0,
                            f0_pois: "false".to_owned(),
                            f0_w: w,
                            f1_val: v1,
                            f1_pois: "false".to_owned(),
                            f1_w: 1,
                        },
                    );
                }
                Opcode::ICmp => {
                    let pred = ICmpPred::from_u16(inst.aux).ok_or("bad ICmpPred")?;
                    let (a_val, a_pois, w) = get_int(&sym, ValueId::new(ops[0]))?;
                    let (b_val, b_pois, wb) = get_int(&sym, ValueId::new(ops[1]))?;
                    if w != wb {
                        return Err("icmp width mismatch".to_owned());
                    }
                    let cmp_op = match pred {
                        ICmpPred::Eq => "=",
                        ICmpPred::Ne => "distinct",
                        ICmpPred::Slt => "bvslt",
                        ICmpPred::Sle => "bvsle",
                        ICmpPred::Sgt => "bvsgt",
                        ICmpPred::Sge => "bvsge",
                        ICmpPred::Ult => "bvult",
                        ICmpPred::Ule => "bvule",
                        ICmpPred::Ugt => "bvugt",
                        ICmpPred::Uge => "bvuge",
                    };
                    let vn = next_name("cmp");
                    let pn = next_name("cmpp");
                    emit_define(
                        smt,
                        &vn,
                        "(_ BitVec 1)",
                        &format!("(ite ({cmp_op} {a_val} {b_val}) #b1 #b0)"),
                    );
                    emit_define(smt, &pn, "Bool", &format!("(or {a_pois} {b_pois})"));
                    sym.insert(
                        inst.result,
                        SymVal::Int {
                            val: vn,
                            pois: pn,
                            width: 1,
                        },
                    );
                }
                Opcode::Select => {
                    let (c_val, c_pois, cw) = get_int(&sym, ValueId::new(ops[0]))?;
                    if cw != 1 {
                        return Err("select cond not i1".to_owned());
                    }
                    match (sym.get(&ValueId::new(ops[1])), sym.get(&ValueId::new(ops[2]))) {
                        (
                            Some(SymVal::Int {
                                val: t_val,
                                pois: t_pois,
                                width: wt,
                            }),
                            Some(SymVal::Int {
                                val: f_val,
                                pois: f_pois,
                                width: wf,
                            }),
                        ) => {
                            if wt != wf {
                                return Err("select type mismatch".to_owned());
                            }
                            let (t_val, t_pois, f_val, f_pois, wt) =
                                (t_val.clone(), t_pois.clone(), f_val.clone(), f_pois.clone(), *wt);
                            let vn = next_name("sel");
                            let pn = next_name("selp");
                            emit_define(
                                smt,
                                &vn,
                                &format!("(_ BitVec {wt})"),
                                &format!("(ite (= {c_val} #b1) {t_val} {f_val})"),
                            );
                            emit_define(
                                smt,
                                &pn,
                                "Bool",
                                &format!("(or {c_pois} (ite (= {c_val} #b1) {t_pois} {f_pois}))"),
                            );
                            sym.insert(
                                inst.result,
                                SymVal::Int {
                                    val: vn,
                                    pois: pn,
                                    width: wt,
                                },
                            );
                        }
                        (
                            Some(SymVal::RodataPtr {
                                data_id: d1,
                                offset: o1,
                                pois: p1,
                            }),
                            Some(SymVal::RodataPtr {
                                data_id: d2,
                                offset: o2,
                                pois: p2,
                            }),
                        ) if d1 == d2 => {
                            let (d, o1, p1, o2, p2) =
                                (*d1, o1.clone(), p1.clone(), o2.clone(), p2.clone());
                            let on = next_name("sel_off");
                            let pn = next_name("sel_pp");
                            emit_define(
                                smt,
                                &on,
                                "(_ BitVec 64)",
                                &format!("(ite (= {c_val} #b1) {o1} {o2})"),
                            );
                            emit_define(
                                smt,
                                &pn,
                                "Bool",
                                &format!("(or {c_pois} (ite (= {c_val} #b1) {p1} {p2}))"),
                            );
                            sym.insert(
                                inst.result,
                                SymVal::RodataPtr {
                                    data_id: d,
                                    offset: on,
                                    pois: pn,
                                },
                            );
                        }
                        _ => return Err("unsupported select operand types".to_owned()),
                    }
                }
                Opcode::Trunc | Opcode::ZExt | Opcode::SExt | Opcode::Bitcast => {
                    let (a_val, a_pois, sw) = get_int(&sym, ValueId::new(ops[0]))?;
                    let res_ty = func.value_type(inst.result).ok_or("missing cast type")?;
                    let dw = scalar_int_width(res_ty)
                        .ok_or_else(|| format!("unsupported cast target {res_ty:?}"))?;
                    let expr = match inst.op {
                        Opcode::Trunc => {
                            if dw > sw {
                                return Err("trunc widens".to_owned());
                            }
                            format!("((_ extract {} 0) {a_val})", dw - 1)
                        }
                        Opcode::ZExt => {
                            if dw < sw {
                                return Err("zext narrows".to_owned());
                            }
                            if dw == sw {
                                a_val
                            } else {
                                format!("((_ zero_extend {}) {a_val})", dw - sw)
                            }
                        }
                        Opcode::SExt => {
                            if dw < sw {
                                return Err("sext narrows".to_owned());
                            }
                            if dw == sw {
                                a_val
                            } else {
                                format!("((_ sign_extend {}) {a_val})", dw - sw)
                            }
                        }
                        Opcode::Bitcast => {
                            if dw != sw {
                                return Err("bitcast width mismatch".to_owned());
                            }
                            a_val
                        }
                        _ => unreachable!(),
                    };
                    let vn = next_name("cast");
                    emit_define(smt, &vn, &format!("(_ BitVec {dw})"), &expr);
                    sym.insert(
                        inst.result,
                        SymVal::Int {
                            val: vn,
                            pois: a_pois,
                            width: dw,
                        },
                    );
                }
                Opcode::AddrOfGlobal => {
                    if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                        return Err("unsupported function pointer global".to_owned());
                    }
                    let did = DataId::new(ops[0]);
                    let obj = module
                        .data_objects
                        .get(did.index())
                        .ok_or("unknown DataId")?;
                    if obj.writable || !obj.relocs.is_empty() {
                        return Err("unsupported mutable or relocated global".to_owned());
                    }
                    sym.insert(
                        inst.result,
                        SymVal::RodataPtr {
                            data_id: did,
                            offset: bv_const(0, 64),
                            pois: "false".to_owned(),
                        },
                    );
                }
                Opcode::PtrOffset => {
                    let (did, base_off, base_pois) = get_rodata_ptr(&sym, ValueId::new(ops[0]))?;
                    let (off_val, off_pois, off_w) = get_int(&sym, ValueId::new(ops[1]))?;
                    ub_terms.push(format!("(and {r_name} (or {base_pois} {off_pois}))"));
                    let delta64 = if off_w == 64 {
                        off_val
                    } else if off_w < 64 {
                        format!("((_ sign_extend {}) {off_val})", 64 - off_w)
                    } else {
                        format!("((_ extract 63 0) {off_val})")
                    };
                    let on = next_name("poff");
                    emit_define(smt, &on, "(_ BitVec 64)", &format!("(bvadd {base_off} {delta64})"));
                    sym.insert(
                        inst.result,
                        SymVal::RodataPtr {
                            data_id: did,
                            offset: on,
                            pois: "false".to_owned(),
                        },
                    );
                }
                Opcode::Load => {
                    let (did, offset, ptr_pois) = get_rodata_ptr(&sym, ValueId::new(ops[0]))?;
                    let align = ops[1];
                    let res_ty = func.value_type(inst.result).ok_or("missing load type")?;
                    let w = scalar_int_width(res_ty)
                        .ok_or_else(|| format!("unsupported load type {res_ty:?}"))?;
                    let size = usize::from((w / 8).max(1));
                    let obj = &module.data_objects[did.index()];
                    let len = obj.bytes.len();
                    if len > 4096 {
                        return Err("unsupported large rodata table (>4096 bytes)".to_owned());
                    }
                    let align_check = if align <= 1 {
                        "true".to_owned()
                    } else if obj.align < align {
                        return Err("unsupported under-aligned rodata object".to_owned());
                    } else if align.is_power_of_two() {
                        format!(
                            "(= (bvand {offset} {}) {})",
                            bv_const(u128::from(align - 1), 64),
                            bv_const(0, 64)
                        )
                    } else {
                        format!(
                            "(= (bvurem {offset} {}) {})",
                            bv_const(u128::from(align), 64),
                            bv_const(0, 64)
                        )
                    };
                    let in_bounds = if len < size {
                        "false".to_owned()
                    } else {
                        format!(
                            "(and (bvsge {offset} {}) (bvule {offset} {}))",
                            bv_const(0, 64),
                            bv_const((len - size) as u128, 64)
                        )
                    };
                    ub_terms.push(format!(
                        "(and {r_name} (or {ptr_pois} (not {in_bounds}) (not {align_check})))"
                    ));
                    let step = if align > 1 { align as usize } else { 1 };
                    let mut val_expr = bv_const(0, w);
                    if len >= size {
                        let mut pos = 0usize;
                        while pos + size <= len {
                            let mut arr = [0u8; 16];
                            arr[..size].copy_from_slice(&obj.bytes[pos..pos + size]);
                            let elem = bv_const(u128::from_le_bytes(arr), w);
                            val_expr = format!(
                                "(ite (= {offset} {}) {elem} {val_expr})",
                                bv_const(pos as u128, 64)
                            );
                            pos += step;
                        }
                    }
                    let vn = next_name("ld");
                    emit_define(smt, &vn, &format!("(_ BitVec {w})"), &val_expr);
                    sym.insert(
                        inst.result,
                        SymVal::Int {
                            val: vn,
                            pois: "false".to_owned(),
                            width: w,
                        },
                    );
                }
                Opcode::Jump => {
                    let target = BlockId::new(ops[0]);
                    incoming_edges
                        .entry(target)
                        .or_default()
                        .push((bb, r_name.clone()));
                }
                Opcode::Branch => {
                    let (c_val, c_pois, cw) = get_int(&sym, ValueId::new(ops[0]))?;
                    if cw != 1 {
                        return Err("branch cond not i1".to_owned());
                    }
                    ub_terms.push(format!("(and {r_name} {c_pois})"));
                    let then_bb = BlockId::new(ops[1]);
                    let else_bb = BlockId::new(ops[2]);
                    let et = next_name("et");
                    let ef = next_name("ef");
                    emit_define(smt, &et, "Bool", &format!("(and {r_name} (= {c_val} #b1))"));
                    emit_define(smt, &ef, "Bool", &format!("(and {r_name} (= {c_val} #b0))"));
                    incoming_edges.entry(then_bb).or_default().push((bb, et));
                    incoming_edges.entry(else_bb).or_default().push((bb, ef));
                }
                Opcode::Switch => {
                    let (s_val, s_pois, sw) = get_int(&sym, ValueId::new(ops[0]))?;
                    ub_terms.push(format!("(and {r_name} {s_pois})"));
                    let def_bb = BlockId::new(ops[1]);
                    let sw_data = &func.aux_switches[inst.aux as usize];
                    let mut by_target: BTreeMap<BlockId, Vec<String>> = BTreeMap::new();
                    let mut all_matches = Vec::new();
                    for &(k, target) in &sw_data.cases {
                        let eq = format!("(= {s_val} {})", bv_const(k, sw));
                        all_matches.push(eq.clone());
                        by_target.entry(target).or_default().push(eq);
                    }
                    let def_cond = if all_matches.is_empty() {
                        "true".to_owned()
                    } else {
                        format!("(not {})", smt_or(&all_matches))
                    };
                    by_target.entry(def_bb).or_default().push(def_cond);
                    for (target, conds) in by_target {
                        let en = next_name("sw");
                        emit_define(
                            smt,
                            &en,
                            "Bool",
                            &format!("(and {r_name} {})", smt_or(&conds)),
                        );
                        incoming_edges.entry(target).or_default().push((bb, en));
                    }
                }
                Opcode::Return => {
                    if ops.len() != 1 {
                        return Err("expected 1 return operand".to_owned());
                    }
                    let (v, p, w) = get_int(&sym, ValueId::new(ops[0]))?;
                    if w != ret_width {
                        return Err("return width mismatch".to_owned());
                    }
                    ret_sites.push((r_name.clone(), v, p));
                }
                Opcode::Unreachable => {
                    ub_terms.push(r_name.clone());
                }
                Opcode::Trap => {
                    trap_sites.push((r_name.clone(), inst.aux));
                }
                other => return Err(format!("unsupported opcode {other}")),
            }
        }
    }

    let ub_name = format!("{prefix}_ub");
    emit_define(smt, &ub_name, "Bool", &smt_or(&ub_terms));

    let trapped_name = format!("{prefix}_trapped");
    let trap_conds: Vec<String> = trap_sites.iter().map(|(r, _)| r.clone()).collect();
    emit_define(smt, &trapped_name, "Bool", &smt_or(&trap_conds));

    let trap_code_name = format!("{prefix}_trap_code");
    let mut tc_expr = bv_const(0, 16);
    for (r, code) in &trap_sites {
        tc_expr = format!("(ite {r} {} {tc_expr})", bv_const(u128::from(*code), 16));
    }
    emit_define(smt, &trap_code_name, "(_ BitVec 16)", &tc_expr);

    let ret_val_name = format!("{prefix}_ret_val");
    let ret_pois_name = format!("{prefix}_ret_pois");
    let mut rv_expr = bv_const(0, ret_width);
    let mut rp_expr = "false".to_owned();
    for (r, v, p) in &ret_sites {
        rv_expr = format!("(ite {r} {v} {rv_expr})");
        rp_expr = format!("(ite {r} {p} {rp_expr})");
    }
    emit_define(
        smt,
        &ret_val_name,
        &format!("(_ BitVec {ret_width})"),
        &rv_expr,
    );
    emit_define(smt, &ret_pois_name, "Bool", &rp_expr);

    Ok(EncodedFunc {
        ret_width,
        ub: ub_name,
        trapped: trapped_name,
        trap_code: trap_code_name,
        ret_val: ret_val_name,
        ret_pois: ret_pois_name,
    })
}

pub(crate) fn build_refinement_smt(
    before_mod: &Module,
    before: &Function,
    after_mod: &Module,
    after: &Function,
    timeout_ms: u64,
) -> Result<(String, Vec<(String, u8)>), String> {
    if before.sig.params != after.sig.params || before.sig.returns != after.sig.returns {
        return Err("signature mismatch between before and after".to_owned());
    }
    let mut smt = String::with_capacity(4096);
    writeln!(smt, "(set-logic QF_BV)").unwrap();
    writeln!(smt, "(set-option :timeout {timeout_ms})").unwrap();
    let mut param_names = Vec::with_capacity(before.sig.params.len());
    let mut param_widths = Vec::with_capacity(before.sig.params.len());
    for (idx, &ty) in before.sig.params.iter().enumerate() {
        let w = scalar_int_width(ty).ok_or_else(|| format!("unsupported param type {ty:?}"))?;
        let name = format!("p{idx}");
        writeln!(smt, "(declare-const {name} (_ BitVec {w}))").unwrap();
        param_names.push(name.clone());
        param_widths.push((name, w));
    }

    let enc_b = encode_function(&mut smt, "src", before_mod, before, &param_names)?;
    let enc_a = encode_function(&mut smt, "tgt", after_mod, after, &param_names)?;
    assert_eq!(enc_b.ret_width, enc_a.ret_width);

    // Alive2 refinement negation:
    // Source is defined (not UB, and either traps deterministically or returns non-poison),
    // yet target triggers UB, mismatches trap behavior, returns poison, or returns a different value.
    writeln!(
        smt,
        "(assert (and (not {ub_b}) (or {tr_b} (not {rp_b})) (or {ub_a} (distinct {tr_b} {tr_a}) (and {tr_b} (distinct {tc_b} {tc_a})) (and (not {tr_b}) (or {rp_a} (distinct {rv_b} {rv_a}))))))",
        ub_b = enc_b.ub,
        ub_a = enc_a.ub,
        tr_b = enc_b.trapped,
        tr_a = enc_a.trapped,
        tc_b = enc_b.trap_code,
        tc_a = enc_a.trap_code,
        rp_b = enc_b.ret_pois,
        rp_a = enc_a.ret_pois,
        rv_b = enc_b.ret_val,
        rv_a = enc_a.ret_val,
    )
    .unwrap();
    writeln!(smt, "(check-sat)").unwrap();
    if !param_names.is_empty() {
        writeln!(smt, "(get-value ({}))", param_names.join(" ")).unwrap();
    }
    Ok((smt, param_widths))
}
