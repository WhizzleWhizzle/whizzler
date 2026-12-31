use wz_ir::{
    AsmData, AsmOptions, BlockId, CallingConv, FunctionBuilder, ICmpPred, ModuleBuilder, Signature,
    TypeId,
};
use wz_target::{OptLevel, TargetSpec};

use super::Detours;
use crate::cfg::{MachCfg, build_with_opt};

fn position(cfg: &MachCfg, block: BlockId) -> u32 {
    cfg.ir_to_m[block.index()].unwrap()
}

fn module_builder() -> ModuleBuilder {
    ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap())
}

struct Release {
    extra_work_in_check: usize,
    last_is_cold: bool,
    decrement_is_cold: bool,
    weights: Option<(u32, u32)>,
}

const PLAIN_RELEASE: Release = Release {
    extra_work_in_check: 0,
    last_is_cold: true,
    decrement_is_cold: false,
    weights: None,
};

struct ReleaseLayout {
    decrement: u32,
    check: u32,
    done: u32,
    avoids_check: bool,
}

fn lay_out_release(shape: &Release) -> ReleaseLayout {
    let mut mb = module_builder();
    let params = vec![TypeId::PTR, TypeId::I64];
    let fid = mb.declare_function("release", params, vec![TypeId::I64], CallingConv::C);
    let mut fb = mb.build_function(fid);
    let [entry, decrement, check, last, done] = std::array::from_fn(|_| fb.create_block());
    let (count, extra) = (fb.param(0), fb.param(1));
    fb.switch_to_block(entry);
    let one = fb.const_int(TypeId::I64, 1);
    let zero = fb.const_int(TypeId::I64, 0);
    let current = fb.load(count, TypeId::I64, 8);
    let shared = fb.icmp(ICmpPred::Sgt, current, one);
    fb.branch(shared, decrement, check);
    if let Some((then, other)) = shape.weights {
        fb.set_branch_weight(entry, then, other);
    }
    fb.switch_to_block(decrement);
    fb.set_block_cold(decrement, shape.decrement_is_cold);
    let less = fb.sub(current, one);
    fb.store(count, less, 8);
    fb.jump(done);
    fb.switch_to_block(check);
    for _ in 0..shape.extra_work_in_check {
        fb.store(count, extra, 8);
    }
    let fixed = fb.icmp(ICmpPred::Slt, current, zero);
    fb.branch(fixed, done, last);
    fb.switch_to_block(last);
    fb.set_block_cold(last, shape.last_is_cold);
    fb.store(count, extra, 8);
    fb.jump(done);
    fb.switch_to_block(done);
    fb.ret(&[extra]);
    fb.finish();
    let module = mb.finish();
    let f = module.defined_func(fid).unwrap();
    let cfg = build_with_opt(f, OptLevel::Aggressive).unwrap();
    let detours = Detours::find(f, &cfg.blocks, |_| shape.weights.is_some());
    let check = position(&cfg, check);
    ReleaseLayout {
        decrement: position(&cfg, decrement),
        check,
        done: position(&cfg, done),
        avoids_check: detours.avoids(0, check as usize),
    }
}

#[test]
fn a_plain_decrement_comes_before_the_check_for_the_last_reference() {
    let layout = lay_out_release(&PLAIN_RELEASE);
    assert!(layout.avoids_check);
    assert_eq!((layout.decrement, layout.done), (1, 2));
    assert!(layout.check > layout.done);
}

#[test]
fn explicit_weights_decide_over_the_shape_of_a_release() {
    let layout = lay_out_release(&Release {
        weights: Some((1, 3)),
        ..PLAIN_RELEASE
    });
    assert!(!layout.avoids_check);
    assert_eq!(layout.check, 1);
}

#[test]
fn only_a_short_test_with_a_cold_way_out_is_avoided() {
    let avoids_check = |shape: Release| lay_out_release(&shape).avoids_check;
    assert!(avoids_check(Release {
        extra_work_in_check: 2,
        ..PLAIN_RELEASE
    }));
    assert!(!avoids_check(Release {
        extra_work_in_check: 3,
        ..PLAIN_RELEASE
    }));
    assert!(!avoids_check(Release {
        last_is_cold: false,
        ..PLAIN_RELEASE
    }));
    assert!(!avoids_check(Release {
        decrement_is_cold: true,
        ..PLAIN_RELEASE
    }));
}

fn dispatch(fb: &mut FunctionBuilder<'_>) {
    let (state, word) = (fb.param(0), fb.param(1));
    let next = fb.load(state, TypeId::PTR, 8);
    let signature = Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::C);
    fb.indirect_tail_call(next, signature, &[state, word], None);
}

#[test]
fn a_handler_past_the_path_search_limit_keeps_its_slow_exits_out_of_line() {
    const TESTS: usize = 300;
    let mut mb = module_builder();
    let params = vec![TypeId::PTR, TypeId::I64];
    let slow = mb.declare_function("slow", params.clone(), vec![], CallingConv::C);
    let fid = mb.declare_function("handler", params, vec![], CallingConv::C);
    let mut fb = mb.build_function(fid);
    let on_the_way: Vec<BlockId> = (0..=TESTS).map(|_| fb.create_block()).collect();
    let (state, word) = (fb.param(0), fb.param(1));
    for (i, step) in on_the_way.windows(2).enumerate() {
        let leave = fb.create_block();
        fb.switch_to_block(leave);
        fb.tail_call(slow, &[state, word], None);
        fb.switch_to_block(step[0]);
        let limit = fb.const_int(TypeId::I64, i as u128);
        let fits = fb.icmp(ICmpPred::Ult, word, limit);
        fb.branch(fits, step[1], leave);
    }
    fb.switch_to_block(on_the_way[TESTS]);
    dispatch(&mut fb);
    fb.finish();
    let module = mb.finish();
    let cfg = build_with_opt(module.defined_func(fid).unwrap(), OptLevel::Aggressive).unwrap();
    for (i, &block) in on_the_way.iter().enumerate() {
        assert_eq!(position(&cfg, block), i as u32);
    }
}

#[test]
fn an_exit_behind_inline_assembly_is_not_a_plain_exit() {
    for has_assembly in [false, true] {
        let mut mb = module_builder();
        let params = vec![TypeId::PTR, TypeId::I64];
        let fid = mb.declare_function("handler", params, vec![], CallingConv::C);
        let mut fb = mb.build_function(fid);
        let [entry, work, before_exit, exit] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let (word, limit) = (fb.param(1), fb.const_int(TypeId::I64, 40));
        let below = fb.icmp(ICmpPred::Ult, word, limit);
        fb.branch(below, work, before_exit);
        fb.switch_to_block(work);
        dispatch(&mut fb);
        fb.switch_to_block(before_exit);
        if has_assembly {
            let assembly = AsmData {
                template: "nop".to_owned(),
                operands: Vec::new(),
                clobbers: Vec::new(),
                options: AsmOptions::default(),
            };
            fb.inline_asm_br(assembly, TypeId::VOID, Some(exit), &[]);
        } else {
            fb.jump(exit);
        }
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
        let module = mb.finish();
        let f = module.defined_func(fid).unwrap();
        let cfg = build_with_opt(f, OptLevel::Aggressive).unwrap();
        let detours = Detours::find(f, &cfg.blocks, |_| false);
        let arm = position(&cfg, before_exit) as usize;
        assert_eq!(detours.avoids(0, arm), !has_assembly);
    }
}
