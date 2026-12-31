//! Targeted adversarial rewrite patterns and seeded acyclic IR generator for Z3 validation.

use wz_ir::{
    FuncId, FunctionBuilder, ICmpPred, InstFlags, Module, ModuleBuilder, Opcode, TrapCode, TypeId,
    ValueId, verify_module,
};
use wz_target::{CallingConv, TargetSpec};

pub(crate) struct SplitMix64(u64);

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ 0x517C_C1B7_2722_0A95)
    }

    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub(crate) fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

fn emit_random_ops(
    fb: &mut FunctionBuilder<'_>,
    rng: &mut SplitMix64,
    pool: &mut Vec<ValueId>,
    ty: TypeId,
    w: u8,
    count: usize,
) {
    let const_divisors: [u128; 8] = [2, 3, 4, 5, 7, 8, 10, 16];
    let signed_divisors: [i64; 6] = [-2, -3, -4, -7, -8, 6];
    for _ in 0..count {
        let a = pool[rng.pick(pool.len())];
        let b = pool[rng.pick(pool.len())];
        let flags = match rng.pick(8) {
            0 => InstFlags::NSW,
            1 => InstFlags::NUW,
            2 => InstFlags::NSW.union(InstFlags::NUW),
            _ => InstFlags::NONE,
        };
        let v = match rng.pick(20) {
            0 => fb.binop(Opcode::Add, flags, a, b),
            1 => fb.binop(Opcode::Sub, flags, a, b),
            2 => fb.binop(Opcode::Mul, flags, a, b),
            3 => fb.binop(Opcode::And, InstFlags::NONE, a, b),
            4 => fb.binop(Opcode::Or, InstFlags::NONE, a, b),
            5 => fb.binop(Opcode::Xor, InstFlags::NONE, a, b),
            6 => {
                let mask = fb.const_int(ty, u128::from(w - 1));
                let amt = fb.binop(Opcode::And, InstFlags::NONE, b, mask);
                let sf = if rng.pick(4) == 0 {
                    flags
                } else {
                    InstFlags::NONE
                };
                fb.binop(Opcode::Shl, sf, a, amt)
            }
            7 => {
                let mask = fb.const_int(ty, u128::from(w - 1));
                let amt = fb.binop(Opcode::And, InstFlags::NONE, b, mask);
                let ef = if rng.pick(5) == 0 {
                    InstFlags::EXACT
                } else {
                    InstFlags::NONE
                };
                fb.binop(Opcode::LShr, ef, a, amt)
            }
            8 => {
                let mask = fb.const_int(ty, u128::from(w - 1));
                let amt = fb.binop(Opcode::And, InstFlags::NONE, b, mask);
                let ef = if rng.pick(5) == 0 {
                    InstFlags::EXACT
                } else {
                    InstFlags::NONE
                };
                fb.binop(Opcode::AShr, ef, a, amt)
            }
            9 => {
                let one = fb.const_int(ty, 1);
                let safe_d = fb.binop(Opcode::Or, InstFlags::NONE, b, one);
                match rng.pick(4) {
                    0 => fb.binop(Opcode::UDiv, InstFlags::NONE, a, safe_d),
                    1 => fb.binop(Opcode::URem, InstFlags::NONE, a, safe_d),
                    2 => {
                        let two = fb.const_int(ty, 2);
                        let safe_s = fb.binop(Opcode::Or, InstFlags::NONE, b, two);
                        fb.binop(Opcode::SDiv, InstFlags::NONE, a, safe_s)
                    }
                    _ => {
                        let two = fb.const_int(ty, 2);
                        let safe_s = fb.binop(Opcode::Or, InstFlags::NONE, b, two);
                        fb.binop(Opcode::SRem, InstFlags::NONE, a, safe_s)
                    }
                }
            }
            10 => {
                // Constant divisor / remainder (exercises strength reduction & magic multipliers).
                let ef = if rng.pick(6) == 0 {
                    InstFlags::EXACT
                } else {
                    InstFlags::NONE
                };
                match rng.pick(4) {
                    0 => {
                        let d = fb.const_int(ty, const_divisors[rng.pick(const_divisors.len())]);
                        fb.binop(Opcode::UDiv, ef, a, d)
                    }
                    1 => {
                        let d = fb.const_int(ty, const_divisors[rng.pick(const_divisors.len())]);
                        fb.binop(Opcode::URem, InstFlags::NONE, a, d)
                    }
                    2 => {
                        let sd = signed_divisors[rng.pick(signed_divisors.len())];
                        let d = fb.const_int(ty, sd as u64 as u128);
                        fb.binop(Opcode::SDiv, ef, a, d)
                    }
                    _ => {
                        let sd = signed_divisors[rng.pick(signed_divisors.len())];
                        let d = fb.const_int(ty, sd as u64 as u128);
                        fb.binop(Opcode::SRem, InstFlags::NONE, a, d)
                    }
                }
            }
            11 => {
                let nf = if rng.pick(4) == 0 {
                    InstFlags::NSW
                } else {
                    InstFlags::NONE
                };
                fb.unop(Opcode::Neg, nf, a)
            }
            12 => fb.unop(Opcode::Not, InstFlags::NONE, a),
            13 => {
                let pred = ICmpPred::ALL[rng.pick(ICmpPred::ALL.len())];
                let c = fb.icmp(pred, a, b);
                let d = pool[rng.pick(pool.len())];
                fb.select(c, a, d)
            }
            14 => {
                let pred = ICmpPred::ALL[rng.pick(ICmpPred::ALL.len())];
                let c = fb.icmp(pred, a, b);
                if rng.pick(2) == 0 {
                    fb.cast(Opcode::ZExt, c, ty)
                } else {
                    fb.cast(Opcode::SExt, c, ty)
                }
            }
            15 => match rng.pick(6) {
                0 => fb.binop(Opcode::Rotl, InstFlags::NONE, a, b),
                1 => fb.binop(Opcode::Rotr, InstFlags::NONE, a, b),
                2 => fb.unop(Opcode::Popcnt, InstFlags::NONE, a),
                3 => fb.unop(Opcode::Clz, InstFlags::NONE, a),
                4 => fb.unop(Opcode::Ctz, InstFlags::NONE, a),
                _ => {
                    if w >= 16 && rng.pick(2) == 0 {
                        fb.unop(Opcode::Bswap, InstFlags::NONE, a)
                    } else {
                        fb.unop(Opcode::BitRev, InstFlags::NONE, a)
                    }
                }
            },
            16 => {
                let op = match rng.pick(3) {
                    0 => Opcode::AddOverflow,
                    1 => Opcode::SubOverflow,
                    _ => Opcode::MulOverflow,
                };
                let signed = rng.pick(2) == 0;
                let pair = fb.int_overflow(op, signed, a, b);
                let res = fb.extract_result(pair, 0);
                let ovf = fb.extract_result(pair, 1);
                fb.select(ovf, b, res)
            }
            17 => {
                let pred = ICmpPred::ALL[rng.pick(ICmpPred::ALL.len())];
                let cin = fb.icmp(pred, a, b);
                let pair = if rng.pick(2) == 0 {
                    fb.add_carry(a, b, cin)
                } else {
                    fb.sub_borrow(a, b, cin)
                };
                let res = fb.extract_result(pair, 0);
                let cout = fb.extract_result(pair, 1);
                let ext = fb.cast(Opcode::ZExt, cout, ty);
                fb.binop(Opcode::Xor, InstFlags::NONE, res, ext)
            }
            _ => {
                if w > 8 {
                    let narrow = fb.cast(Opcode::Trunc, a, TypeId::I8);
                    if rng.pick(2) == 0 {
                        fb.cast(Opcode::ZExt, narrow, ty)
                    } else {
                        fb.cast(Opcode::SExt, narrow, ty)
                    }
                } else {
                    let wide = fb.cast(Opcode::ZExt, a, TypeId::I32);
                    let wide2 = fb.binop(Opcode::Add, InstFlags::NONE, wide, wide);
                    fb.cast(Opcode::Trunc, wide2, ty)
                }
            }
        };
        pool.push(v);
    }
}

pub(crate) fn gen_acyclic_scalar_module(seed: u64, target: TargetSpec) -> (Module, FuncId) {
    let mut rng = SplitMix64::new(seed);
    let widths = [TypeId::I8, TypeId::I16, TypeId::I32, TypeId::I64];
    let ty = widths[rng.pick(widths.len())];
    let w = ty.int_bits().unwrap();
    let n_params = 2 + rng.pick(3);
    let params = vec![ty; n_params];

    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function("f", params, vec![ty], CallingConv::C);
    let mut fb = mb.build_function(fid);
    let entry = fb.create_block();
    fb.switch_to_block(entry);

    let mut pool: Vec<ValueId> = (0..n_params).map(|i| fb.param(i)).collect();
    let edge_consts: [u128; 7] = [
        0,
        1,
        2,
        3,
        1u128 << (w - 1),
        (1u128 << (w - 1)) - 1,
        if w == 64 {
            u64::MAX as u128
        } else {
            (1u128 << w) - 1
        },
    ];
    for _ in 0..3 {
        let c = edge_consts[rng.pick(edge_consts.len())];
        let v = fb.const_int(ty, c);
        pool.push(v);
    }

    let entry_count = 5 + rng.pick(6);
    emit_random_ops(&mut fb, &mut rng, &mut pool, ty, w, entry_count);

    match rng.pick(3) {
        0 => {
            // Straight-line block.
            let ret_v = *pool.last().unwrap();
            fb.ret(&[ret_v]);
        }
        1 => {
            // Diamond CFG (with occasional guarded Trap or nested branch).
            let then_bb = fb.create_block();
            let else_bb = fb.create_block();
            let merge_bb = fb.create_block();
            let a = pool[rng.pick(pool.len())];
            let b = pool[rng.pick(pool.len())];
            let pred = ICmpPred::ALL[rng.pick(ICmpPred::ALL.len())];
            let cond = fb.icmp(pred, a, b);
            fb.branch(cond, then_bb, else_bb);

            fb.switch_to_block(then_bb);
            let mut then_pool = pool.clone();
            let then_count = 3 + rng.pick(4);
            emit_random_ops(&mut fb, &mut rng, &mut then_pool, ty, w, then_count);
            let tv = *then_pool.last().unwrap();
            fb.jump(merge_bb);

            fb.switch_to_block(else_bb);
            let mut else_pool = pool.clone();
            let else_count = 3 + rng.pick(4);
            emit_random_ops(&mut fb, &mut rng, &mut else_pool, ty, w, else_count);
            let ev = *else_pool.last().unwrap();
            fb.jump(merge_bb);

            fb.switch_to_block(merge_bb);
            let (_, merged) = fb.phi(ty, &[(then_bb, tv), (else_bb, ev)]);
            let mut tail_pool = pool;
            tail_pool.push(merged);
            let tail_count = 2 + rng.pick(3);
            emit_random_ops(&mut fb, &mut rng, &mut tail_pool, ty, w, tail_count);
            let ret_v = *tail_pool.last().unwrap();
            fb.ret(&[ret_v]);
        }
        _ => {
            // Multi-case Switch CFG (4..=6 cases) exercising SwitchBitTest & SwitchLut.
            let n_cases = 4 + rng.pick(3);
            let base = (rng.pick(4) as u128) * 2;
            let def_bb = fb.create_block();
            let merge_bb = fb.create_block();
            let mut case_bbs = Vec::with_capacity(n_cases);
            let mut cases = Vec::with_capacity(n_cases);
            for i in 0..n_cases {
                let bb = fb.create_block();
                case_bbs.push(bb);
                cases.push((base + i as u128, bb));
            }
            let scrut = pool[rng.pick(pool.len())];
            fb.switch(scrut, def_bb, cases);

            let mut incomings = Vec::with_capacity(n_cases + 1);
            for (i, bb) in case_bbs.into_iter().enumerate() {
                fb.switch_to_block(bb);
                let val = if rng.pick(3) == 0 {
                    let mut p = pool.clone();
                    emit_random_ops(&mut fb, &mut rng, &mut p, ty, w, 2);
                    *p.last().unwrap()
                } else {
                    fb.const_int(ty, (i as u128 * 17 + 5) & ((1u128 << w.min(31)) - 1))
                };
                fb.jump(merge_bb);
                incomings.push((bb, val));
            }
            fb.switch_to_block(def_bb);
            let def_v = fb.const_int(ty, 42);
            fb.jump(merge_bb);
            incomings.push((def_bb, def_v));

            fb.switch_to_block(merge_bb);
            let (_, merged) = fb.phi(ty, &incomings);
            let mut tail_pool = pool;
            tail_pool.push(merged);
            emit_random_ops(&mut fb, &mut rng, &mut tail_pool, ty, w, 2);
            let ret_v = *tail_pool.last().unwrap();
            fb.ret(&[ret_v]);
        }
    }

    fb.finish();
    let module = mb.finish();
    verify_module(&module).expect("generated acyclic module must verify");
    (module, fid)
}

pub(crate) fn build_targeted_cases(tgt: TargetSpec) -> Vec<(&'static str, Module, FuncId)> {
    let mut cases = Vec::new();

    // 1. Reassoc + InstCombine: ((x + 7) + y) - 7 == x + y
    {
        let mut mb = ModuleBuilder::new(tgt);
        let f = mb.declare_function(
            "f",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let (x, y) = (fb.param(0), fb.param(1));
        let c7 = fb.const_int(TypeId::I64, 7);
        let t1 = fb.binop(Opcode::Add, InstFlags::NONE, x, c7);
        let t2 = fb.binop(Opcode::Add, InstFlags::NONE, t1, y);
        let t3 = fb.binop(Opcode::Sub, InstFlags::NONE, t2, c7);
        fb.ret(&[t3]);
        fb.finish();
        cases.push(("reassoc_cancel_i64", mb.finish(), f));
    }

    // 2. Signed div/rem by power of 2 and negative constants (-2, -8, 8, -3)
    {
        let mut mb = ModuleBuilder::new(tgt);
        let f = mb.declare_function("f", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let c8 = fb.const_int(TypeId::I64, 8);
        let cn2 = fb.const_int(TypeId::I64, (-2i64) as u64 as u128);
        let cn3 = fb.const_int(TypeId::I64, (-3i64) as u64 as u128);
        let q1 = fb.binop(Opcode::SDiv, InstFlags::NONE, x, c8);
        let r1 = fb.binop(Opcode::SRem, InstFlags::NONE, x, c8);
        let q2 = fb.binop(Opcode::SDiv, InstFlags::NONE, x, cn2);
        let r2 = fb.binop(Opcode::SRem, InstFlags::NONE, x, cn3);
        let s1 = fb.binop(Opcode::Xor, InstFlags::NONE, q1, r1);
        let s2 = fb.binop(Opcode::Xor, InstFlags::NONE, q2, r2);
        let res = fb.binop(Opcode::Add, InstFlags::NONE, s1, s2);
        fb.ret(&[res]);
        fb.finish();
        cases.push(("sdiv_srem_signed_consts_i64", mb.finish(), f));
    }

    // 3. Unsigned div/rem by power of 2 and non-power-of-2 (magic multipliers)
    {
        let mut mb = ModuleBuilder::new(tgt);
        let f = mb.declare_function("f", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let c16 = fb.const_int(TypeId::I64, 16);
        let c10 = fb.const_int(TypeId::I64, 10);
        let c7 = fb.const_int(TypeId::I64, 7);
        let q1 = fb.binop(Opcode::UDiv, InstFlags::NONE, x, c16);
        let r1 = fb.binop(Opcode::URem, InstFlags::NONE, x, c16);
        let q2 = fb.binop(Opcode::UDiv, InstFlags::NONE, x, c10);
        let r2 = fb.binop(Opcode::URem, InstFlags::NONE, x, c7);
        let s1 = fb.binop(Opcode::Add, InstFlags::NONE, q1, r1);
        let s2 = fb.binop(Opcode::Xor, InstFlags::NONE, q2, r2);
        let res = fb.binop(Opcode::Xor, InstFlags::NONE, s1, s2);
        fb.ret(&[res]);
        fb.finish();
        cases.push(("udiv_urem_mixed_i64", mb.finish(), f));
    }

    // 4. NSW wrap boundary: (x +nsw 1) >s x (valid because INT_MAX produces poison)
    {
        let mut mb = ModuleBuilder::new(tgt);
        let f = mb.declare_function("f", vec![TypeId::I32], vec![TypeId::I1], CallingConv::C);
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let c1 = fb.const_int(TypeId::I32, 1);
        let inc = fb.binop(Opcode::Add, InstFlags::NSW, x, c1);
        let cmp = fb.icmp(ICmpPred::Sgt, inc, x);
        fb.ret(&[cmp]);
        fb.finish();
        cases.push(("nsw_add1_sgt_i32", mb.finish(), f));
    }

    // 5. Wrapping (NO nsw!) boundary: (x + 1) >s x MUST stay false at i32::MAX
    {
        let mut mb = ModuleBuilder::new(tgt);
        let f = mb.declare_function("f", vec![TypeId::I32], vec![TypeId::I1], CallingConv::C);
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let c1 = fb.const_int(TypeId::I32, 1);
        let inc = fb.binop(Opcode::Add, InstFlags::NONE, x, c1);
        let cmp = fb.icmp(ICmpPred::Sgt, inc, x);
        fb.ret(&[cmp]);
        fb.finish();
        cases.push(("wrap_add1_sgt_i32", mb.finish(), f));
    }

    // 6. Multi-stage NSW/NUW/EXACT chain: (x <<nsw 2) >>a 2, (x <<nuw 3) >>u 3, (x *nuw 4) /u 4
    {
        let mut mb = ModuleBuilder::new(tgt);
        let f = mb.declare_function("f", vec![TypeId::I32], vec![TypeId::I32], CallingConv::C);
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let c2 = fb.const_int(TypeId::I32, 2);
        let c3 = fb.const_int(TypeId::I32, 3);
        let c4 = fb.const_int(TypeId::I32, 4);
        let s1 = fb.binop(Opcode::Shl, InstFlags::NSW, x, c2);
        let r1 = fb.binop(Opcode::AShr, InstFlags::EXACT, s1, c2);
        let s2 = fb.binop(Opcode::Shl, InstFlags::NUW, x, c3);
        let r2 = fb.binop(Opcode::LShr, InstFlags::EXACT, s2, c3);
        let m = fb.binop(Opcode::Mul, InstFlags::NUW, x, c4);
        let d = fb.binop(Opcode::UDiv, InstFlags::EXACT, m, c4);
        let t = fb.binop(Opcode::Add, InstFlags::NONE, r1, r2);
        let res = fb.binop(Opcode::Xor, InstFlags::NONE, t, d);
        fb.ret(&[res]);
        fb.finish();
        cases.push(("nsw_nuw_exact_roundtrips_i32", mb.finish(), f));
    }

    // 7. Predicate implication in diamond CFG (x <u 10 => x <u 20)
    {
        let mut mb = ModuleBuilder::new(tgt);
        let f = mb.declare_function("f", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        let b_lt = fb.create_block();
        let b_ge = fb.create_block();
        let b_end = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let c10 = fb.const_int(TypeId::I64, 10);
        let c20 = fb.const_int(TypeId::I64, 20);
        let lt10 = fb.icmp(ICmpPred::Ult, x, c10);
        fb.branch(lt10, b_lt, b_ge);

        fb.switch_to_block(b_lt);
        let lt20 = fb.icmp(ICmpPred::Ult, x, c20);
        let one = fb.const_int(TypeId::I64, 1);
        let ninety = fb.const_int(TypeId::I64, 99);
        let v_lt = fb.select(lt20, one, ninety);
        fb.jump(b_end);

        fb.switch_to_block(b_ge);
        let v_ge = fb.binop(Opcode::Sub, InstFlags::NONE, x, c10);
        fb.jump(b_end);

        fb.switch_to_block(b_end);
        let (_, res) = fb.phi(TypeId::I64, &[(b_lt, v_lt), (b_ge, v_ge)]);
        fb.ret(&[res]);
        fb.finish();
        cases.push(("diamond_pred_implication_i64", mb.finish(), f));
    }

    // 8. Shift-combine & De Morgan & Select-min/max
    {
        let mut mb = ModuleBuilder::new(tgt);
        let f = mb.declare_function(
            "f",
            vec![TypeId::I32, TypeId::I32],
            vec![TypeId::I32],
            CallingConv::C,
        );
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let (x, y) = (fb.param(0), fb.param(1));
        let c3 = fb.const_int(TypeId::I32, 3);
        let c5 = fb.const_int(TypeId::I32, 5);
        let s1 = fb.binop(Opcode::Shl, InstFlags::NONE, x, c3);
        let s2 = fb.binop(Opcode::Shl, InstFlags::NONE, s1, c5);
        let nx = fb.unop(Opcode::Not, InstFlags::NONE, s2);
        let ny = fb.unop(Opcode::Not, InstFlags::NONE, y);
        let and_n = fb.binop(Opcode::And, InstFlags::NONE, nx, ny);
        let dm = fb.unop(Opcode::Not, InstFlags::NONE, and_n);
        let cmp = fb.icmp(ICmpPred::Slt, dm, y);
        let mn = fb.select(cmp, dm, y);
        fb.ret(&[mn]);
        fb.finish();
        cases.push(("shift_demorgan_select_i32", mb.finish(), f));
    }

    // 9. Narrowing/widening casts + trunc(sext/zext) on i128
    {
        let mut mb = ModuleBuilder::new(tgt);
        let f = mb.declare_function(
            "f",
            vec![TypeId::I128, TypeId::I128],
            vec![TypeId::I128],
            CallingConv::C,
        );
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let (x, y) = (fb.param(0), fb.param(1));
        let t16 = fb.cast(Opcode::Trunc, x, TypeId::I16);
        let s128 = fb.cast(Opcode::SExt, t16, TypeId::I128);
        let z128 = fb.cast(Opcode::ZExt, t16, TypeId::I128);
        let d = fb.binop(Opcode::Sub, InstFlags::NONE, s128, z128);
        let res = fb.binop(Opcode::Xor, InstFlags::NONE, d, y);
        fb.ret(&[res]);
        fb.finish();
        cases.push(("casts_sext_zext_i128", mb.finish(), f));
    }

    // 10. Dense 6-case Switch returning constants (triggers SwitchLutPass `.rodata` LUT!)
    {
        let mut mb = ModuleBuilder::new(tgt);
        let f = mb.declare_function("f", vec![TypeId::I32], vec![TypeId::I32], CallingConv::C);
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        let bdef = fb.create_block();
        let bend = fb.create_block();
        let vals = [11u128, 29, 43, 71, 103, 211];
        let mut bbs = Vec::new();
        let mut sw_cases = Vec::new();
        for i in 0..vals.len() {
            let b = fb.create_block();
            bbs.push(b);
            sw_cases.push((10 + i as u128, b));
        }
        fb.switch_to_block(entry);
        let x = fb.param(0);
        fb.switch(x, bdef, sw_cases);
        let mut incs = Vec::new();
        for (&bb, &val) in bbs.iter().zip(vals.iter()) {
            fb.switch_to_block(bb);
            let c = fb.const_int(TypeId::I32, val);
            fb.jump(bend);
            incs.push((bb, c));
        }
        fb.switch_to_block(bdef);
        let cdef = fb.const_int(TypeId::I32, 999);
        fb.jump(bend);
        incs.push((bdef, cdef));
        fb.switch_to_block(bend);
        let (_, res) = fb.phi(TypeId::I32, &incs);
        fb.ret(&[res]);
        fb.finish();
        cases.push(("switch_rodata_lut_6_i32", mb.finish(), f));
    }

    // 11. Dense 6-case boolean Switch (triggers SwitchLutPass 64-bit bitset LUT!)
    {
        let mut mb = ModuleBuilder::new(tgt);
        let f = mb.declare_function("f", vec![TypeId::I32], vec![TypeId::I1], CallingConv::C);
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        let b_true = fb.create_block();
        let b_false = fb.create_block();
        let bend = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        fb.switch(
            x,
            b_false,
            vec![
                (1, b_true),
                (3, b_true),
                (5, b_true),
                (8, b_true),
                (13, b_true),
                (21, b_true),
            ],
        );
        fb.switch_to_block(b_true);
        let t = fb.const_int(TypeId::I1, 1);
        fb.jump(bend);
        fb.switch_to_block(b_false);
        let fls = fb.const_int(TypeId::I1, 0);
        fb.jump(bend);
        fb.switch_to_block(bend);
        let (_, res) = fb.phi(TypeId::I1, &[(b_true, t), (b_false, fls)]);
        fb.ret(&[res]);
        fb.finish();
        cases.push(("switch_bitset_lut_i1", mb.finish(), f));
    }

    // 12. Sparse shared-target Switch (triggers SwitchBitTestPass)
    {
        let mut mb = ModuleBuilder::new(tgt);
        let f = mb.declare_function(
            "f",
            vec![TypeId::I32, TypeId::I32],
            vec![TypeId::I32],
            CallingConv::C,
        );
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        let b_hit = fb.create_block();
        let b_miss = fb.create_block();
        let bend = fb.create_block();
        fb.switch_to_block(entry);
        let (x, y) = (fb.param(0), fb.param(1));
        fb.switch(
            x,
            b_miss,
            vec![
                (10, b_hit),
                (12, b_hit),
                (19, b_hit),
                (27, b_hit),
                (40, b_hit),
            ],
        );
        fb.switch_to_block(b_hit);
        let c1 = fb.const_int(TypeId::I32, 1);
        let vh = fb.binop(Opcode::Add, InstFlags::NONE, y, c1);
        fb.jump(bend);
        fb.switch_to_block(b_miss);
        let c2 = fb.const_int(TypeId::I32, 2);
        let vm = fb.binop(Opcode::Sub, InstFlags::NONE, y, c2);
        fb.jump(bend);
        fb.switch_to_block(bend);
        let (_, res) = fb.phi(TypeId::I32, &[(b_hit, vh), (b_miss, vm)]);
        fb.ret(&[res]);
        fb.finish();
        cases.push(("switch_bit_test_shared_i32", mb.finish(), f));
    }

    // 13. Checked overflow + AddCarry / SubBorrow + ExtractResult
    {
        let mut mb = ModuleBuilder::new(tgt);
        let f = mb.declare_function(
            "f",
            vec![TypeId::I32, TypeId::I32],
            vec![TypeId::I32],
            CallingConv::C,
        );
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let (x, y) = (fb.param(0), fb.param(1));
        let pair = fb.int_overflow(Opcode::AddOverflow, true, x, y);
        let sum = fb.extract_result(pair, 0);
        let ovf = fb.extract_result(pair, 1);
        let ac = fb.add_carry(x, y, ovf);
        let ac_v = fb.extract_result(ac, 0);
        let ac_c = fb.extract_result(ac, 1);
        let sb = fb.sub_borrow(ac_v, sum, ac_c);
        let sb_v = fb.extract_result(sb, 0);
        let sat = fb.const_int(TypeId::I32, i32::MAX as u32 as u128);
        let res = fb.select(ovf, sat, sb_v);
        fb.ret(&[res]);
        fb.finish();
        cases.push(("overflow_carry_borrow_i32", mb.finish(), f));
    }

    // 14. Bit-manipulation round-trips: Bswap(Bswap(x)), BitRev(BitRev(x)), Clz/Ctz/Popcnt
    {
        let mut mb = ModuleBuilder::new(tgt);
        let f = mb.declare_function("f", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let bs1 = fb.unop(Opcode::Bswap, InstFlags::NONE, x);
        let bs2 = fb.unop(Opcode::Bswap, InstFlags::NONE, bs1);
        let br1 = fb.unop(Opcode::BitRev, InstFlags::NONE, x);
        let br2 = fb.unop(Opcode::BitRev, InstFlags::NONE, br1);
        let lz = fb.unop(Opcode::Clz, InstFlags::NONE, x);
        let tz = fb.unop(Opcode::Ctz, InstFlags::NONE, x);
        let pc = fb.unop(Opcode::Popcnt, InstFlags::NONE, x);
        let t1 = fb.binop(Opcode::Xor, InstFlags::NONE, bs2, br2);
        let t2 = fb.binop(Opcode::Add, InstFlags::NONE, lz, tz);
        let t3 = fb.binop(Opcode::Add, InstFlags::NONE, t2, pc);
        let res = fb.binop(Opcode::Xor, InstFlags::NONE, t1, t3);
        fb.ret(&[res]);
        fb.finish();
        cases.push(("bitmanip_bswap_bitrev_clz_ctz_i64", mb.finish(), f));
    }

    // 15. Guarded deterministic Trap vs live return (must NOT drop Trap or hoist div-by-zero!)
    {
        let mut mb = ModuleBuilder::new(tgt);
        let f = mb.declare_function(
            "f",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        let b_trap = fb.create_block();
        let b_ok = fb.create_block();
        fb.switch_to_block(entry);
        let (x, d) = (fb.param(0), fb.param(1));
        let zero = fb.const_int(TypeId::I64, 0);
        let is_z = fb.icmp(ICmpPred::Eq, d, zero);
        fb.branch(is_z, b_trap, b_ok);
        fb.switch_to_block(b_trap);
        fb.trap(TrapCode::DivisionByZero);
        fb.switch_to_block(b_ok);
        let q = fb.binop(Opcode::UDiv, InstFlags::NONE, x, d);
        fb.ret(&[q]);
        fb.finish();
        cases.push(("guarded_trap_udiv_i64", mb.finish(), f));
    }

    cases
}
