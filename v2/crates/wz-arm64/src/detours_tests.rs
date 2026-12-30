use wz_ir::{BlockId, CallingConv, ICmpPred, ModuleBuilder, Signature, TypeId};
use wz_target::{OptLevel, TargetSpec};

use crate::cfg::{MachCfg, build_with_opt};

fn position(cfg: &MachCfg, block: BlockId) -> u32 {
    cfg.ir_to_m[block.index()].unwrap()
}

#[test]
fn a_plain_decrement_comes_before_the_check_for_the_last_reference() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "release",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    let [decrement, check, last, done] = {
        let mut fb = mb.build_function(fid);
        let [entry, decrement, check, last, done] = std::array::from_fn(|_| fb.create_block());
        let (count, extra) = (fb.param(0), fb.param(1));
        fb.switch_to_block(entry);
        let one = fb.const_int(TypeId::I64, 1);
        let zero = fb.const_int(TypeId::I64, 0);
        let current = fb.load(count, TypeId::I64, 8);
        let shared = fb.icmp(ICmpPred::Sgt, current, one);
        fb.branch(shared, decrement, check);
        fb.switch_to_block(decrement);
        let less = fb.sub(current, one);
        fb.store(count, less, 8);
        fb.jump(done);
        fb.switch_to_block(check);
        let fixed = fb.icmp(ICmpPred::Slt, current, zero);
        fb.branch(fixed, done, last);
        fb.switch_to_block(last);
        fb.store(count, extra, 8);
        fb.jump(done);
        fb.switch_to_block(done);
        fb.ret(&[extra]);
        fb.finish();
        [decrement, check, last, done]
    };
    let mut module = mb.finish();
    let f = module.defined_func_mut(fid).unwrap();
    f.blocks[last.index()].cold = true;
    let cfg = build_with_opt(f, OptLevel::Aggressive).unwrap();
    assert_eq!(position(&cfg, decrement), 1);
    assert_eq!(position(&cfg, done), 2);
    assert!(position(&cfg, check) > position(&cfg, done));
}

#[test]
fn the_next_handler_comes_before_the_way_out_to_the_slow_path() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    for dispatches in [true, false] {
        let mut mb = ModuleBuilder::new(target.clone());
        let params = vec![TypeId::PTR, TypeId::I64];
        let slow = mb.declare_function("slow", params.clone(), vec![], CallingConv::C);
        let fid = mb.declare_function("handler", params.clone(), vec![], CallingConv::C);
        let (work, leave) = {
            let mut fb = mb.build_function(fid);
            let [entry, work, leave] = std::array::from_fn(|_| fb.create_block());
            let (state, word) = (fb.param(0), fb.param(1));
            fb.switch_to_block(entry);
            let limit = fb.const_int(TypeId::I64, 40);
            let simple = fb.icmp(ICmpPred::Ult, word, limit);
            fb.branch(simple, work, leave);
            fb.switch_to_block(leave);
            fb.tail_call(slow, &[state, word], None);
            fb.switch_to_block(work);
            let next = fb.add(word, limit);
            if dispatches {
                let handler = fb.load(state, TypeId::PTR, 8);
                let signature = Signature::new(params, vec![], CallingConv::C);
                fb.indirect_tail_call(handler, signature, &[state, next], None);
            } else {
                fb.tail_call(slow, &[state, next], None);
            }
            fb.finish();
            (work, leave)
        };
        let module = mb.finish();
        let f = module.defined_func(fid).unwrap();
        let cfg = build_with_opt(f, OptLevel::Aggressive).unwrap();
        assert_eq!(position(&cfg, work) < position(&cfg, leave), dispatches);
    }
}
