use wz_ir::{Module, ModuleBuilder, Signature, TypeId, verify_module};
use wz_regalloc::{Operand, PRegSet};
use wz_target::{CallingConv, TargetSpec};

use crate::isel::{ModuleInfo, lower_function};
use crate::regs::px;
use crate::vcode::MKind;
use crate::{ModuleCtx, SymRef};

fn with_ctx<R>(module: &Module, f: impl FnOnce(&ModuleCtx<'_>) -> R) -> R {
    verify_module(module).unwrap();
    let func_syms: Vec<SymRef> = (0..module.func_index.len() as u32).map(SymRef).collect();
    f(&ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: func_syms.len() as u32,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    })
}

/// What an `invoke` of a function in `cc` clobbers, in a function with a landing pad.
fn invoke_clobbers(triple: &str, cc: CallingConv) -> PRegSet {
    let mut mb = ModuleBuilder::new(TargetSpec::parse(triple).unwrap());
    let callee = mb.declare_extern("may_throw", Signature::new(vec![TypeId::I64], vec![], cc));
    let personality = Signature::new(vec![], vec![TypeId::I32], CallingConv::C);
    let personality = mb.declare_extern("personality", personality);
    let caller = mb.declare_function("caller", vec![TypeId::I64], vec![], CallingConv::C);
    {
        let mut fb = mb.build_function(caller);
        let [entry, normal, unwind] = [(); 3].map(|()| fb.create_block());
        fb.switch_to_block(entry);
        let x = fb.param(0);
        fb.invoke(callee, &[x], TypeId::VOID, normal, unwind, None, None);
        fb.switch_to_block(normal);
        fb.ret(&[]);
        fb.switch_to_block(unwind);
        let ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let (_, pad) = fb.landingpad(ty, personality, true, vec![]);
        fb.resume(pad);
        fb.finish();
    }
    let module = mb.finish();
    let lowered = with_ctx(&module, |ctx| {
        lower_function(&ModuleInfo::new(&module, ctx), &module.functions[0]).unwrap()
    });
    let vcode = &lowered.vcode;
    let invoke = vcode.insts.iter().position(|i| matches!(i.kind, MKind::Invoke { .. })).unwrap();
    let ops = vcode.inst_ops(invoke);
    ops.iter().find_map(|op| if let Operand::CallClobberSet(set) = op { Some(*set) } else { None }).unwrap()
}

#[test]
fn linux_landing_pads_keep_only_what_the_unwinder_restores() {
    for triple in ["aarch64-unknown-linux-gnu", "aarch64-apple-darwin"] {
        let temporaries_survive = triple.ends_with("darwin");
        for cc in [CallingConv::PreserveMost, CallingConv::PreserveAll] {
            let clobbers = invoke_clobbers(triple, cc);
            for n in 9..=15 {
                assert_eq!(clobbers.contains(px(n)), !temporaries_survive, "{triple} {cc} x{n}");
            }
            assert!((19..=28).all(|n| !clobbers.contains(px(n))), "{triple} {cc}");
        }
    }
}
