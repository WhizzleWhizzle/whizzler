use super::*;

#[inline]
pub(super) fn pass_needs_module_effects(name: &str) -> bool {
    matches!(
        name,
        "gvn"
            | "licm"
            | "dse-adce"
            | "heap-opt" | "format-opt"
            | "stack-coloring"
            | "load-join"
            | "buffer-append-batch"
    )
}

#[inline]
pub(super) fn pass_needs_cold_or_noreturn(name: &str) -> bool {
    matches!(
        name,
        "byte-reductions"
            | "prefix-scan"
            | "scan-unroll"
            | "loop-rotate"
            | "materialize-cold-blocks"
    )
}

#[inline]
pub(super) fn pass_needs_func_sigs(name: &str) -> bool {
    matches!(name, "tail_rec" | "sroa-mem2reg")
}

#[inline]
pub(super) fn pass_needs_readonly_funcs(name: &str) -> bool {
    name == "licm"
}

#[inline]
pub(super) fn pass_needs_heap_opt_summary(name: &str) -> bool {
    matches!(name, "heap-opt" | "cold-slot-promote" | "format-opt")
}

pub(super) fn compute_defined_func_sigs(module: &Module) -> FxHashMap<FuncId, Signature> {
    let mut out = FxHashMap::with_capacity_and_hasher(module.functions.len(), Default::default());
    for f in &module.functions {
        out.insert(f.id, f.sig.clone());
    }
    out
}
