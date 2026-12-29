use super::*;
use crate::fuzz::{diff_check_module, diff_check_pass};
use wz_ir::{CallingConv, FuncId, InterpConfig, InterpValue, ModuleBuilder, verify_module};
use wz_target::TargetSpec;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Case {
    Scan,
    ExitPhi,
    Cold,
    DynamicScale,
    Store,
    JoinedUse,
    TooLong,
}

fn example(target: TargetSpec, case: Case) -> (Module, FuncId, [BlockId; 2]) {
    chain(target, &[], case)
}

fn chain(target: TargetSpec, prefix: &[Case], case: Case) -> (Module, FuncId, [BlockId; 2]) {
    let mut m = ModuleBuilder::new(target);
    let (w, t) = (TypeId::I64, TypeId::I32);
    let id = m.declare_function("scan", vec![t, t, w], vec![t], CallingConv::C);
    let mut b = m.build_function(id);
    let mut pre = b.create_block();
    for &kind in prefix {
        let next = b.create_block();
        append_scan(&mut b, pre, kind, Some(next));
        pre = next;
    }
    let exits = append_scan(&mut b, pre, case, None);
    b.finish();
    (m.finish(), id, exits)
}

fn append_scan(
    b: &mut wz_ir::FunctionBuilder<'_>,
    pre: BlockId,
    case: Case,
    continuation: Option<BlockId>,
) -> [BlockId; 2] {
    let (w, t) = (TypeId::I64, TypeId::I32);
    let [
        h,
        check,
        other,
        latch,
        first,
        second,
        a,
        d,
        resume,
        join,
        end,
    ] = std::array::from_fn(|_| b.create_block());
    b.switch_to_block(pre);
    let (x, y) = (b.param(0), b.param(1));
    let step = b.const_int(w, 1);
    let bound = b.const_int(w, if case == Case::TooLong { 6 } else { 4 });
    let scale = if case == Case::DynamicScale {
        b.param(2)
    } else {
        b.const_int(w, 6)
    };
    let limit = b.const_int(w, 31);
    let one = b.const_int(t, 1);
    let zero = b.const_int(t, 0);
    let dest = (case == Case::Store).then(|| {
        let slot = b.create_slot(4, 4);
        b.addr_of_slot(slot)
    });
    if case == Case::Cold {
        // A warm bypass keeps subsequent headers hot.
        b.set_block_cold(h, true);
        let take = b.icmp(ICmpPred::Eq, x, zero);
        b.branch(take, h, continuation.unwrap());
    } else {
        b.jump(h);
    }

    b.switch_to_block(h);
    let (p, iv) = b.phi(w, &[(pre, step)]);
    let next = b.binop(Opcode::Add, InstFlags::NUW, iv, step);
    let product = b.mul(iv, scale);
    let wide = b.binop(Opcode::And, InstFlags::NONE, product, limit);
    let count = b.cast(Opcode::Trunc, wide, t);
    let bit = b.binop(Opcode::Shl, InstFlags::NONE, one, count);
    let low = b.sub(bit, one);
    let high = b.unop(Opcode::Not, InstFlags::NONE, low);
    let hx = b.binop(Opcode::And, InstFlags::NONE, x, high);
    let hy = b.binop(Opcode::And, InstFlags::NONE, high, y);
    let split = b.icmp(ICmpPred::Ne, hx, hy);
    b.branch(split, check, latch);

    b.switch_to_block(check);
    let lx = b.binop(Opcode::And, InstFlags::NONE, low, x);
    let aligned = b.icmp(ICmpPred::Eq, lx, zero);
    b.branch(aligned, other, first);
    b.switch_to_block(other);
    let ly = b.binop(Opcode::And, InstFlags::NONE, low, y);
    let partial = b.icmp(ICmpPred::Ne, low, ly);
    b.branch(partial, second, latch);
    b.switch_to_block(latch);
    if let Some(ptr) = dest {
        b.store(ptr, low, 4);
    }
    b.add_phi_incoming(p, latch, next);
    let more = b.icmp(ICmpPred::Ult, next, bound);
    b.branch(more, h, end);

    b.switch_to_block(first);
    let left = b.binop(Opcode::Or, InstFlags::NONE, low, x);
    b.jump(join);
    b.switch_to_block(second);
    let flag = b.icmp(ICmpPred::Eq, x, zero);
    b.branch(flag, a, d);
    for path in [a, d] {
        b.switch_to_block(path);
        b.jump(resume);
    }
    b.switch_to_block(resume);
    let right = b.sub(hy, one);
    b.jump(join);
    b.switch_to_block(join);
    let (_, result) = b.phi(t, &[(first, left), (resume, right)]);
    // Neither side exit dominates this use of a header definition.
    let result = if case == Case::JoinedUse {
        b.add(result, low)
    } else {
        result
    };
    b.ret(&[result]);
    b.switch_to_block(end);
    if let Some(dest) = continuation {
        b.jump(dest);
    } else if case == Case::ExitPhi {
        let (_, value) = b.phi(t, &[(latch, low)]);
        b.ret(&[value]);
    } else {
        b.ret(&[low]);
    }
    [first, second]
}

fn args_for(x: i32, y: i32) -> [InterpValue; 3] {
    [
        InterpValue::i32(x),
        InterpValue::i32(y),
        InterpValue::i64(6),
    ]
}

#[test]
fn both_unroll_paths_preserve_each_taken_iteration() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let (before, id, exits) = example(target, Case::Scan);
    verify_module(&before).unwrap();
    let early = diff_check_pass(
        &before,
        &SmallConstLoopUnrollPass,
        id,
        &args_for(0, 0),
        OptPipelineConfig::for_level(OptLevel::Aggressive, target),
        InterpConfig::default(),
    )
    .unwrap();
    let mut late = before.clone();
    assert!(late_unroll(
        late.defined_func_mut(id).unwrap(),
        None,
        &mut FunctionAnalysisCache::new(),
    ));
    for after in [&early, &late] {
        verify_module(after).unwrap();
        let f = after.defined_func(id).unwrap();
        let cfg = CfgInfo::compute(f);
        assert!(!cfg_has_rpo_back_edge(&cfg));
        for exit in exits {
            assert_eq!(cfg.preds(exit).len(), 4); // original plus three clones
        }
        assert!(
            cfg.rpo()
                .iter()
                .flat_map(|&bb| f.block_insts(bb))
                .all(|i| f.insts[i.index()].op != Opcode::Shl)
        );
        let check = |x, y| {
            diff_check_module(&before, after, id, &args_for(x, y), InterpConfig::default())
                .unwrap();
        };
        check(0, 0);
        check(0, (1 << 24) - 1);
        for k in 0..3 {
            // Prior groups are all zero in x and all ones in y.
            let bit = 1 << (6 * k);
            let y = ((1 << 24) - 1) ^ bit;
            check(bit, y);
            check(0, y);
            check(1 << 28, y);
        }
    }
}

#[test]
fn scan_budget_counts_rejections_and_survives_cfg_rebuilds() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for (kind, n, expected) in [
        (Case::JoinedUse, MAX_ATTEMPTS - 1, true),
        (Case::JoinedUse, MAX_ATTEMPTS, false),
        (Case::Cold, MAX_ATTEMPTS, true),
        (Case::Scan, MAX_ATTEMPTS, false),
    ] {
        let (before, id, exits) = chain(target, &vec![kind; n], Case::ExitPhi);
        verify_module(&before).unwrap();
        let early = diff_check_pass(
            &before,
            &SmallConstLoopUnrollPass,
            id,
            &args_for(0, 0),
            OptPipelineConfig::for_level(OptLevel::Aggressive, target),
            InterpConfig::default(),
        )
        .unwrap();
        let mut late = before.clone();
        assert_eq!(
            late_unroll(
                late.defined_func_mut(id).unwrap(),
                None,
                &mut FunctionAnalysisCache::new(),
            ),
            expected || kind == Case::Scan
        );
        for after in [&early, &late] {
            verify_module(after).unwrap();
            let cfg = CfgInfo::compute(after.defined_func(id).unwrap());
            // Late unroll stops at its first success. Normal unroll should
            // exhaust the same budget across successive CFG rebuilds.
            assert_eq!(cfg.preds(exits[0]).len(), if expected { 4 } else { 1 });
            diff_check_module(&before, after, id, &args_for(0, 0), InterpConfig::default())
                .unwrap();
        }
    }
}

#[test]
fn rejects_unprofitable_or_unsupported_scans() {
    let arm = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let x86 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    for (target, case) in [
        (arm, Case::DynamicScale),
        (arm, Case::Store),
        (arm, Case::JoinedUse),
        (arm, Case::TooLong),
        (x86, Case::Scan),
    ] {
        let (mut before, id, _) = example(target, case);
        verify_module(&before).unwrap();
        let after = diff_check_pass(
            &before,
            &SmallConstLoopUnrollPass,
            id,
            &args_for(1, 128),
            OptPipelineConfig::for_level(OptLevel::Aggressive, target),
            InterpConfig::default(),
        )
        .unwrap();
        assert!(cfg_has_rpo_back_edge(&CfgInfo::compute(
            after.defined_func(id).unwrap()
        )));
        assert!(!late_unroll(
            before.defined_func_mut(id).unwrap(),
            None,
            &mut FunctionAnalysisCache::new(),
        ));
    }
}
