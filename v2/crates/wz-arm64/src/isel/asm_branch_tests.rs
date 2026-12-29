use super::{ArgSlot, parse_template};
use crate::enc::SymRef;
use crate::{ModuleCtx, compile_module};
use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, FunctionBuilder, FunctionMeta, GlobalRef, Module,
    Signature, TypeId, verify_module,
};
use wz_target::{CallingConv, TargetSpec};

#[test]
fn naked_c_forwarder_preserves_link_register_and_relocates_function_symbol() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut meta = FunctionMeta::new(target.features);
    meta.calling_conv = CallingConv::Naked;
    let mut module = Module::new(target);
    // Like the MIR frontend, supply both the C ABI and the naked attribute.
    let fid = module.define_function(
        "forward",
        Signature::new(vec![TypeId::PTR], vec![], CallingConv::AppleAapcs64),
        Some(meta),
    );
    let handler = module.declare_extern_func(
        "handler",
        Signature::new(
            vec![TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::AppleAapcs64,
        ),
    );
    let f = module.defined_func_mut(fid).unwrap();
    let entry = f.create_block();
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(entry);
    b.inline_asm(
        AsmData {
            template: "mov x1, x30\nb ${0}".into(),
            operands: vec![AsmOperandKind::Sym(GlobalRef::Func(handler))],
            clobbers: vec![],
            options: AsmOptions {
                noreturn: true,
                ..Default::default()
            },
        },
        TypeId::VOID,
    );
    b.unreachable();
    verify_module(&module).unwrap();
    let ctx = ModuleCtx {
        func_syms: &[SymRef(0), SymRef(7)],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 8,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 4,
        outline_size_opt: true,
    };
    let compiled = compile_module(&module, &ctx).unwrap();
    let body = &compiled.functions[0];
    // No prologue, call, epilogue or trap. The callee returns directly to our caller.
    assert_eq!(body.bytes, [0xe1, 0x03, 0x1e, 0xaa, 0, 0, 0, 0x14]);
    assert_eq!(body.relocs.len(), 1);
    let r = &body.relocs[0];
    assert_eq!(r.kind, wz_obj::RelocKind::Arm64Branch26);
    assert_eq!((r.offset, r.symbol.0, r.addend), (4, 7, 0));
}

#[test]
fn symbolic_branch_requires_an_unmodified_function_operand() {
    let slots = [
        ArgSlot::Function(SymRef(7)),
        ArgSlot::Data(SymRef(8)),
        ArgSlot::Const(0),
    ];
    for template in ["b ${0:x}", "b ${1}", "b ${2}", "b ${3}"] {
        assert!(parse_template(template, &slots).is_err(), "{template}");
    }
}

#[test]
fn a_dot_branches_to_its_own_instruction() {
    for line in ["b.ne ", "cbz w0, ", "b "] {
        let own = parse_template(&format!("nop; {line}.; nop"), &[]).unwrap();
        let labelled = parse_template(&format!("nop; 1: {line}1b; nop"), &[]).unwrap();
        assert_eq!(format!("{own:?}"), format!("{labelled:?}"), "{line}");
    }
}
