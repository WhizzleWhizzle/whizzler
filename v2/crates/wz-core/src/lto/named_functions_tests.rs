use std::collections::HashSet;

use wz_ir::{CallingConv, DataReloc, ModuleBuilder, TypeId, verify_module};
use wz_target::TargetSpec;

use super::*;
use crate::lto::{gc_dead_module_items, merge_lto_modules, select_reachable_modules_with_dedup};
use crate::pre_lto::WzModuleMeta;

const NAME: &str = "hook";

fn input(ir: Module, meta: WzModuleMeta) -> LtoInputModule {
    LtoInputModule { is_local: false, crate_name: "fixture".into(), ir, meta }
}

fn builder() -> ModuleBuilder {
    ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap())
}

/// A module whose `main` returns the address of the static `hook`, and that keeps it in `holder`.
fn module_with_static(linkage: Linkage) -> LtoInputModule {
    let mut mb = builder();
    let named = mb.add_data(NAME, 1, DataSection::Data, Vec::new());
    let holder = mb.add_data("holder", 8, DataSection::Data, vec![0; 8]);
    let main = mb.declare_function("main", vec![], vec![TypeId::PTR, TypeId::PTR], CallingConv::C);
    let mut fb = mb.build_function(main);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    let direct = fb.addr_of_data(named);
    let holder_address = fb.addr_of_data(holder);
    let held = fb.load(holder_address, TypeId::PTR, 8);
    fb.ret(&[direct, held]);
    fb.finish();
    let mut ir = mb.finish();
    ir.data_objects[named.index()].linkage = linkage;
    ir.data_objects[holder.index()].linkage = Linkage::Internal;
    ir.data_objects[holder.index()].relocs = vec![DataReloc::abs_ptr(0, GlobalRef::Data(named), 0)];
    let mut meta = WzModuleMeta::default();
    meta.extern_data.insert(named);
    input(ir, meta)
}

fn module_with_function() -> LtoInputModule {
    let mut mb = builder();
    let hook = mb.declare_function(NAME, vec![TypeId::I32], vec![TypeId::I32], CallingConv::C);
    let mut fb = mb.build_function(hook);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    let given = fb.param(0);
    fb.ret(&[given]);
    fb.finish();
    input(mb.finish(), WzModuleMeta::default())
}

fn merged(inputs: Vec<LtoInputModule>) -> (Module, WzModuleMeta) {
    let roots: HashSet<String> = ["main".to_owned()].into();
    let reachable = select_reachable_modules_with_dedup(inputs, &roots, false);
    let (mut ir, mut meta) = merge_lto_modules(reachable, Some(&roots)).unwrap();
    gc_dead_module_items(&mut ir, &mut meta, Some(&roots));
    verify_module(&ir).unwrap();
    (ir, meta)
}

#[test]
fn a_static_that_names_a_function_of_another_module_keeps_it() {
    for linkage in [Linkage::External, Linkage::WeakAny] {
        for function_first in [false, true] {
            let mut inputs = vec![module_with_static(linkage), module_with_function()];
            if function_first {
                inputs.reverse();
            }
            let (ir, meta) = merged(inputs);
            let hook = ir.functions.iter().find(|f| f.name == NAME).expect("the function stays").id;
            assert!(meta.extern_data.is_empty() && ir.extern_funcs.is_empty());
            let holder = ir.data_objects.iter().find(|d| d.name == "holder").unwrap();
            assert_eq!(holder.relocs[0].target, GlobalRef::Func(hook));
            let main = ir.functions.iter().find(|f| f.name == "main").unwrap();
            let addresses = main.insts.iter().filter(|inst| {
                inst.op == Opcode::AddrOfGlobal
                    && inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
                    && main.inst_raw_operands(inst) == [hook.raw()]
            });
            assert_eq!(addresses.count(), 1);
        }
    }
}

#[test]
fn a_foreign_static_stays_as_weak_as_it_was_declared() {
    for linkage in [Linkage::External, Linkage::WeakAny] {
        let (ir, _) = merged(vec![module_with_static(linkage)]);
        let named = ir.data_objects.iter().find(|object| object.name == NAME).unwrap();
        assert_eq!(named.linkage, linkage);
    }
}
