//! Foreign statics that name a function of another module.
//!
//! Reachability, internalization and merging match functions with functions and data with data. A
//! static such as `#[linkage = "extern_weak"] static hook: Option<fn()>` crosses that line, so
//! what refers to it refers to the function instead.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, BlockId, DataId, DataSection, FuncEntry, FuncId, Function, GlobalRef, InstFlags, InstId, Linkage,
    Module, Opcode, Signature,
};

use super::{LtoInputModule, is_local_linkage};

/// Makes references to foreign statics refer to the function that one of `inputs` defines.
pub(super) fn refer_to_functions(inputs: &mut [LtoInputModule]) {
    let foreign: FxHashSet<String> =
        inputs.iter().flat_map(|im| foreign_statics(im).map(|(_, name)| name.to_owned())).collect();
    if foreign.is_empty() {
        return;
    }
    let mut functions: FxHashMap<String, Signature> = FxHashMap::default();
    for im in inputs.iter() {
        let is_shared = |linkage| !is_local_linkage(linkage) && linkage != Linkage::AvailableExternally;
        let defined = im.ir.functions.iter().filter(|f| is_shared(f.meta.linkage)).map(|f| (&f.name, &f.sig));
        let aliases = im.ir.aliases.iter().filter(|alias| is_shared(alias.linkage));
        let aliases = aliases.filter_map(|alias| Some((&alias.name, &im.ir.defined_func(alias.target)?.sig)));
        for (name, sig) in defined.chain(aliases).filter(|(name, _)| foreign.contains(*name)) {
            functions.entry(name.clone()).or_insert_with(|| sig.clone());
        }
    }
    if functions.is_empty() {
        return;
    }
    for im in inputs {
        let mut named: Vec<(DataId, String)> = foreign_statics(im)
            .filter(|(_, name)| functions.contains_key(*name))
            .map(|(id, name)| (id, name.to_owned()))
            .collect();
        named.sort_unstable();
        let targets: FxHashMap<DataId, FuncId> =
            named.into_iter().map(|(id, name)| (id, function_named(&mut im.ir, &name, &functions[&name]))).collect();
        if !targets.is_empty() {
            retarget(&mut im.ir, &targets);
        }
    }
}

fn foreign_statics(im: &LtoInputModule) -> impl Iterator<Item = (DataId, &str)> {
    let aliases: FxHashSet<DataId> = im.meta.data_aliases.iter().map(|alias| alias.0).collect();
    im.meta.extern_data.iter().filter_map(move |&id| {
        let data = im.ir.data_objects.get(id.index())?;
        (data.section != DataSection::Tls && !aliases.contains(&id)).then_some((id, data.name.as_str()))
    })
}

fn function_named(ir: &mut Module, name: &str, sig: &Signature) -> FuncId {
    let known = ir.func_index.iter().position(|entry| match *entry {
        FuncEntry::Defined(at) => ir.functions[at as usize].name == name,
        FuncEntry::Extern(at) => ir.extern_funcs[at as usize].name == name,
    });
    known.map_or_else(|| ir.declare_extern_func(name, sig.clone()), FuncId::from_usize)
}

fn retarget(ir: &mut Module, targets: &FxHashMap<DataId, FuncId>) {
    let retargeted = |target: &mut GlobalRef| {
        if let GlobalRef::Data(id) = target
            && let Some(&function) = targets.get(id)
        {
            *target = GlobalRef::Func(function);
        }
    };
    for data in &mut ir.data_objects {
        data.relocs.iter_mut().for_each(|reloc| retargeted(&mut reloc.target));
    }
    for func in &mut ir.functions {
        for operand in func.aux_asm.iter_mut().flat_map(|asm| &mut asm.operands) {
            if let AsmOperandKind::Sym(symbol) = operand {
                retargeted(symbol);
            }
        }
        for (id, function) in addresses(func, targets) {
            let (ops_start, ops_len) = func.push_operands(&[function.raw()]);
            let inst = &mut func.insts[id.index()];
            (inst.ops_start, inst.ops_len) = (ops_start, ops_len);
            inst.flags = inst.flags.union(InstFlags::GLOBAL_IS_FUNC);
        }
    }
}

fn addresses(func: &Function, targets: &FxHashMap<DataId, FuncId>) -> Vec<(InstId, FuncId)> {
    let insts = (0..func.blocks.len()).flat_map(|block| func.block_insts(BlockId::from_usize(block)));
    insts
        .filter_map(|id| {
            let inst = &func.insts[id.index()];
            let is_static = inst.op == Opcode::AddrOfGlobal && !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC);
            let data = DataId::new(*func.inst_raw_operands(inst).first().filter(|_| is_static)?);
            Some((id, *targets.get(&data)?))
        })
        .collect()
}

#[cfg(test)]
#[path = "named_functions_tests.rs"]
mod tests;
