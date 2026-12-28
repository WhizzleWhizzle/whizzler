//! Regression for #15. WZIR checks slot operands even on unlinked instructions.

use wz_ir::{
    CallingConv, FunctionBuilder, InstId, ModuleBuilder, Opcode, SlotId, TargetSpec, TypeId,
    decode_module, encode_module, verify_module,
};
use wz_opt::passes::StackColoringPass;
use wz_opt::{OptLevel, OptPipeline, OptPipelineConfig};

fn check_round_trip(add_dead: impl FnOnce(&mut FunctionBuilder<'_>, SlotId) -> Vec<InstId>) {
    let target = TargetSpec::host();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "compact",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let mut fb = mb.build_function(fid);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    let a = fb.create_slot(8, 8);
    let b = fb.create_slot(8, 8);
    // This slot overlaps all others. Its live references must move from 2 to 1.
    let outer = fb.create_slot(8, 8);
    let last = fb.create_slot(8, 8);
    let ptr = fb.addr_of_slot(outer);
    let input = fb.param(0);
    fb.lifetime_start(outer);
    fb.store(ptr, input, 8);
    for slot in [a, b, last] {
        let p = fb.addr_of_slot(slot);
        fb.lifetime_start(slot);
        fb.store(p, input, 8);
        fb.lifetime_end(slot);
    }
    let dead = add_dead(&mut fb, last);
    let result = fb.load(ptr, TypeId::I64, 8);
    fb.lifetime_end(outer);
    fb.ret(&[result]);
    fb.finish();

    let mut module = mb.finish();
    verify_module(&module).unwrap();
    let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
    pipe.add_function_pass(StackColoringPass);
    pipe.run_module(&mut module, None).unwrap();
    let decoded = decode_module(&encode_module(&module)).unwrap();
    verify_module(&decoded).unwrap();
    let f = decoded.defined_func(fid).unwrap();
    assert_eq!(f.slots.len(), 2);
    let slots = |op| {
        f.block_insts(entry)
            .map(|id| &f.insts[id.index()])
            .filter(|inst| inst.op == op)
            .map(|inst| f.inst_raw_operands(inst)[0])
            .collect::<Vec<_>>()
    };
    assert_eq!(slots(Opcode::AddrOfSlot), [1, 0, 0, 0]);
    assert_eq!(slots(Opcode::LifetimeStart), [1, 0, 0, 0]);
    assert_eq!(slots(Opcode::LifetimeEnd), [0, 0, 0, 1]);
    for id in dead {
        assert!(f.inst_links[id.index()].block.is_invalid());
        assert!(f.inst_raw_operands(&f.insts[id.index()]).is_empty());
    }
}

#[test]
fn already_unlinked_slot_instructions_round_trip() {
    check_round_trip(|fb, slot| {
        let addr = fb.addr_of_slot(slot);
        let def = InstId::new(fb.func().values[addr.index()].def);
        let dead = vec![def, fb.lifetime_start(slot), fb.lifetime_end(slot)];
        for &id in &dead {
            fb.func_mut().unlink_inst(id);
        }
        dead
    });
}

#[test]
fn redundant_end_removed_during_coloring_round_trips() {
    check_round_trip(|fb, slot| vec![fb.lifetime_end(slot)]);
}
