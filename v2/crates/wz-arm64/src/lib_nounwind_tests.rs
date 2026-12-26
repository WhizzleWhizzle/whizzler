//! Cross-partition `extern_nounwind` LSDA coalescing tests split out of `lib.rs`.

use super::*;
use wz_ir::{FunctionBuilder, FunctionMeta, Signature, TypeId};
use wz_target::{CallingConv, TargetSpec};

#[test]
fn extern_nounwind_suppresses_lsda_gap_for_cross_partition_call() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut m = Module::new(target);
    let void_sig = Signature::new(vec![], vec![], CallingConv::C);
    let pers = m.declare_extern_func("rust_eh_personality", void_sig.clone());
    let may_unwind = m.declare_extern_func("external_may_unwind", void_sig.clone());
    let ext_leaf = m.declare_extern_func("ext_leaf", void_sig.clone());

    let local_wrap = m.define_function(
        "local_wrap_ext_leaf",
        void_sig.clone(),
        Some(FunctionMeta::new(target.features)),
    );
    {
        let f = m.defined_func_mut(local_wrap).unwrap();
        let mut fb = FunctionBuilder::new(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        fb.call(ext_leaf, &[], TypeId::VOID, None, None);
        fb.ret(&[]);
    }

    let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
    let mut meta = FunctionMeta::new(target.features);
    meta.personality = Some(pers);
    let caller_fid = m.define_function("caller_with_ext_leaf", void_sig, Some(meta));
    {
        let f = m.defined_func_mut(caller_fid).unwrap();
        let mut fb = FunctionBuilder::new(f);
        let entry = fb.create_block();
        let mid = fb.create_block();
        let done = fb.create_block();
        let lp = fb.create_block();

        fb.switch_to_block(entry);
        fb.invoke(may_unwind, &[], TypeId::VOID, mid, lp, None, None);

        fb.switch_to_block(mid);
        fb.call(ext_leaf, &[], TypeId::VOID, None, None);
        fb.call(local_wrap, &[], TypeId::VOID, None, None);
        fb.invoke(may_unwind, &[], TypeId::VOID, done, lp, None, None);

        fb.switch_to_block(done);
        fb.ret(&[]);

        fb.switch_to_block(lp);
        let _ = fb.landingpad(lp_ty, pers, true, Vec::new());
        fb.ret(&[]);
    }

    let func_syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
    let ctx = ModuleCtx {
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
    };

    let invoking_sites = |compiled: &CompiledModule| -> usize {
        let cf = compiled
            .functions
            .iter()
            .find(|c| c.func == caller_fid)
            .unwrap();
        match &cf.unwind {
            UnwindRecord::MachoCompact {
                lsda: Some(lsda), ..
            } => lsda
                .call_sites
                .iter()
                .filter(|cs| cs.landing_pad != 0)
                .count(),
            other => panic!("expected MachoCompact LSDA, got {other:?}"),
        }
    };

    // Without extern_nounwind: `ext_leaf` (and local wrapper calling it) splits the LSDA.
    let without = compile_module_with_opt_mono_cache_threads_and_nounwind(
        &m,
        &ctx,
        OptLevel::Default,
        None,
        1,
        None,
    )
    .expect("compile without extern_nounwind");
    assert_eq!(invoking_sites(&without), 2);

    // With extern_nounwind = {"ext_leaf"}: both `ext_leaf` and `local_wrap_ext_leaf` are
    // treated as nounwind, coalescing the two invokes into 1 LSDA call-site entry.
    let mut ext_nw = rustc_hash::FxHashSet::default();
    ext_nw.insert("ext_leaf".to_string());
    let with = compile_module_with_opt_mono_cache_threads_and_nounwind(
        &m,
        &ctx,
        OptLevel::Default,
        None,
        1,
        Some(&ext_nw),
    )
    .expect("compile with extern_nounwind");
    assert_eq!(invoking_sites(&with), 1);
}
