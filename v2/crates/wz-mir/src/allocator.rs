//! Allocator shim synthesis (`ExtraBackendMethods::codegen_allocator`) into
//! verified `wz-ir` functions.

use rustc_ast::expand::allocator::{
    AllocatorMethod, AllocatorTy, NO_ALLOC_SHIM_IS_UNSTABLE, default_fn_name, global_fn_name,
};
use rustc_middle::ty::TyCtxt;
use rustc_symbol_mangling::mangle_internal_symbol;

use wz_ir::builder::FunctionBuilder;
use wz_ir::{CallingConv, FunctionMeta, Linkage, Module, Signature, TrapCode, TypeId, Visibility};

use crate::cx::WzModule;
use crate::rustc_compat::target_spec_from_sess;

fn allocator_input_types(ty: AllocatorTy, usize_ty: TypeId, out: &mut Vec<TypeId>) {
    match ty {
        AllocatorTy::Layout => {
            out.push(usize_ty);
            out.push(usize_ty);
        }
        AllocatorTy::Ptr | AllocatorTy::ResultPtr => out.push(TypeId::PTR),
        AllocatorTy::Usize => out.push(usize_ty),
        AllocatorTy::Unit | AllocatorTy::Never => {}
    }
}

fn allocator_output_types(ty: AllocatorTy, usize_ty: TypeId) -> Vec<TypeId> {
    match ty {
        AllocatorTy::Layout => vec![usize_ty, usize_ty],
        AllocatorTy::Ptr | AllocatorTy::ResultPtr => vec![TypeId::PTR],
        AllocatorTy::Usize => vec![usize_ty],
        AllocatorTy::Unit | AllocatorTy::Never => Vec::new(),
    }
}

/// Generate the allocator shim module forwarding `__rust_*` symbols to `__rdl_*`
/// and defining the `__rust_no_alloc_shim_is_unstable_v2` marker symbol.
pub fn codegen_allocator_module(
    tcx: TyCtxt<'_>,
    module_name: &str,
    methods: &[AllocatorMethod],
) -> WzModule {
    let target = target_spec_from_sess(tcx.sess);
    let usize_ty = if tcx.sess.target.pointer_width == 32 {
        TypeId::I32
    } else {
        TypeId::I64
    };

    let mut module = Module::new(target);

    for method in methods {
        let from_name = mangle_internal_symbol(tcx, &global_fn_name(method.name));
        let to_name = mangle_internal_symbol(tcx, &default_fn_name(method.name));

        let mut params = Vec::new();
        for inp in method.inputs {
            allocator_input_types(inp.ty, usize_ty, &mut params);
        }
        let returns = allocator_output_types(method.output, usize_ty);

        let sig = Signature::new(params, returns.clone(), CallingConv::C);

        let target_fid = module.declare_extern_func(to_name, sig.clone());
        let mut meta = FunctionMeta::new(target.features);
        meta.linkage = Linkage::External;
        meta.visibility = Visibility::Default;
        let shim_fid = module.define_function(from_name, sig.clone(), Some(meta));

        let func = module
            .defined_func_mut(shim_fid)
            .expect("just defined allocator shim");
        let mut fb = FunctionBuilder::new(func);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let arg_vals: Vec<_> = (0..sig.params.len()).map(|i| fb.param(i)).collect();

        if matches!(method.output, AllocatorTy::Never) {
            let _ = fb.call(target_fid, &arg_vals, TypeId::VOID, None, None);
            fb.trap(TrapCode::Abort);
        } else if returns.is_empty() {
            let _ = fb.call(target_fid, &arg_vals, TypeId::VOID, None, None);
            fb.ret(&[]);
        } else if returns.len() == 1 {
            let r = fb
                .call(target_fid, &arg_vals, returns[0], None, None)
                .expect("non-void allocator call returns value");
            fb.ret(&[r]);
        } else {
            let pair_ty = TypeId::pair(returns[0], returns[1]).expect("valid 2-return pair");
            let pair = fb
                .call(target_fid, &arg_vals, pair_ty, None, None)
                .expect("pair allocator call returns value");
            let r0 = fb.extract_result(pair, 0);
            let r1 = fb.extract_result(pair, 1);
            fb.ret(&[r0, r1]);
        }
        fb.finish();
    }

    // Emit the `__rust_no_alloc_shim_is_unstable_v2` marker function required by liballoc.
    let unstable_marker_name = mangle_internal_symbol(tcx, NO_ALLOC_SHIM_IS_UNSTABLE);
    let marker_sig = Signature::new(Vec::new(), Vec::new(), CallingConv::C);
    let mut marker_meta = FunctionMeta::new(target.features);
    marker_meta.linkage = Linkage::External;
    marker_meta.visibility = Visibility::Default;
    let marker_fid = module.define_function(unstable_marker_name, marker_sig, Some(marker_meta));
    {
        let func = module
            .defined_func_mut(marker_fid)
            .expect("just defined marker fn");
        let mut fb = FunctionBuilder::new(func);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        fb.ret(&[]);
        fb.finish();
    }

    WzModule::from_ir(module_name.to_string(), module)
}
