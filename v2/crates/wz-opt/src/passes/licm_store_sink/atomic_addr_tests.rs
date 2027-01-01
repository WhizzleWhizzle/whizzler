use super::super::licm::LicmPass;
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};
use wz_ir::{
    AtomicOrder, DataSection, ICmpPred, ModuleBuilder, Opcode, Signature, TypeId, verify_module,
};
use wz_target::{CallingConv, OptLevel, TargetSpec};

#[test]
fn licm_hoists_atomic_load_address_only_without_escape() {
    for escapes in [false, true] {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let data = mb.add_data("counter", 8, DataSection::Data, vec![0; 8]);
        let poll = mb.declare_extern(
            "poll",
            Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::C),
        );
        let fid = mb.declare_function(
            "wait",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (entry, header, addr);
        {
            let mut fb = mb.build_function(fid);
            entry = fb.create_block();
            header = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(entry);
            fb.jump(header);
            fb.switch_to_block(header);
            addr = fb.addr_of_data(data);
            let val = fb.atomic_load(addr, TypeId::I64, 8, AtomicOrder::Acquire);
            let arg = if escapes { addr } else { fb.param(0) };
            let next = fb.call(poll, &[arg], TypeId::I64, None, None).unwrap();
            let again = fb.icmp(ICmpPred::Eq, val, next);
            fb.branch(again, header, exit);
            fb.switch_to_block(exit);
            fb.ret(&[val]);
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut f = m.defined_func(fid).unwrap().clone();
        LicmPass
            .run(&mut f, Some(&m), &cfg, &mut FunctionAnalysisCache::new())
            .unwrap();
        *m.defined_func_mut(fid).unwrap() = f;
        verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let expected = if escapes { header } else { entry };
        assert!(
            f.block_insts(expected)
                .any(|id| f.insts[id.index()].result == addr)
        );
        let mut effects = f
            .block_insts(header)
            .map(|id| &f.insts[id.index()])
            .filter(|i| matches!(i.op, Opcode::AtomicLoad | Opcode::Call));
        let load = effects.next().unwrap();
        assert_eq!(load.op, Opcode::AtomicLoad);
        assert_eq!(load.aux, AtomicOrder::Acquire as u16);
        assert_eq!(f.inst_raw_operands(load)[0], addr.raw());
        assert_eq!(effects.next().unwrap().op, Opcode::Call);
        assert!(effects.next().is_none());
    }
}
