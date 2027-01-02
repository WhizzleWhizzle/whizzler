use wz_ir::{
    CallingConv, ICmpPred, InstFlags, Linkage, ModuleBuilder, Opcode, TypeId, ValueFlags,
    verify_module,
};
use wz_target::{OptLevel, TargetSpec};

use crate::analysis::{CallGraph, compute_module_effects};
use crate::passes::{DseAdcePass, GvnPass, InlinePass, LicmPass};
use crate::pipeline::{OptPipeline, OptPipelineConfig};

#[test]
fn inline_guarded_loop_into_small_sret_adapter() {
    let probe = r#"target = "aarch64-apple-darwin"
extern func @personality() -> i32 [cc=c]
extern func @step(ptr) [cc=rust]
func @probe(%dst: ptr sret, %p: ptr) [opt=aggressive cc=rust inline_hint=true linkage=internal] {
bb0:
  %zero: i64 = const.i64 0
  %v: i64 = load %p, align 8
  %empty: i1 = icmp.eq %v, %zero
  br %empty, bb1, bb2
bb1:
  store %dst, %zero, align 8
  ret
bb2:
  call @step(%p)
  PADDING
  %n: i64 = load %p, align 8
  %again: i1 = icmp.eq %n, %v
  br %again, bb2, bb3
bb3:
  store %dst, %n, align 8
  ret
}
"#;
    let wrapper = r#"func @adapterN(%out: ptr sret, %p: ptr, %other: ptr) [opt=aggressive cc=rust personality=@personality] {
  slot %s0: size 24, align 8
bb0:
  %tmp: ptr = slot_addr %s0
  invoke @probe(%tmp, %p) to bb1 unwind bb2
bb1:
  %tag: i64 = load %tmp, align 8
  store %out, %tag, align 8
  ret
bb2 [cold]:
  %lp: (ptr, i32) = landingpad personality=@personality cleanup=true []
  %exn: ptr = extract_result %lp, 0
  resume %exn
}
"#;
    // Exceed the default shared-helper budget even with an inline hint.
    for (sites, dst, read, expected) in [
        (3, "%tmp", "%tmp", "step"),
        (3, "%tmp", "%other", "probe"),
        (3, "%other", "%other", "probe"),
        (4, "%tmp", "%tmp", "probe"),
    ] {
        let mut text = probe.replace("PADDING", &"store %dst, %v, align 8\n  ".repeat(132));
        for n in 0..sites {
            text.push_str(&wrapper.replace("adapterN", &format!("adapter{n}"))
                .replace("probe(%tmp,", &format!("probe({dst},"))
                .replace("load %tmp", &format!("load {read}")));
        }
        let mut m = wz_ir::parse_module(&text).unwrap();
        verify_module(&m).unwrap();
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_module_pass(InlinePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let f = m.functions.iter().find(|f| f.name == "adapter0").unwrap();
        let invokes: Vec<_> = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter_map(|iid| {
                let inst = f.insts[iid.index()];
                if inst.op != Opcode::Invoke {
                    return None;
                }
                match f.aux_calls[inst.aux as usize].target {
                    wz_ir::CallTarget::Direct(id) => m.func_name(id),
                    _ => None,
                }
            })
            .collect();
        assert_eq!(invokes, [expected], "sites={sites}, read={read}");
    }
}

#[test]
fn constant_inputs_require_the_guarded_local_field() {
    let text = r#"target = "aarch64-apple-darwin"
func @update(%state: ptr, %n: i64) [cc=rust inline_hint=true linkage=internal] {
bb0:
  %zero: i64 = const.i64 0
  %off: i64 = const.i64 8
  %field: ptr = ptr_offset %state, %off
  %old: i64 = load %field, align 8
  %empty: i1 = icmp.eq %old, %zero
  br %empty, bb1, bb2
bb1:
  store %state, %n, align 8
  ret
bb2:
  ret
}
func @caller(%n: i64) {
  slot %s0: size 16, align 8
bb0:
  %state: ptr = slot_addr %s0
  %off: i64 = const.i64 8
  %field: ptr = ptr_offset %state, %off
  store %field, %off, align 8
  call @update(%state, %n)
  call @update(%state, %n)
  store %state, %off, align 8
  call @update(%state, %n)
  store %field, %n, align 8
  call @update(%state, %n)
  call @update(%state, %off)
  ret
}
"#;
    let m = wz_ir::parse_module(text).unwrap_or_else(|err| panic!("{err:?}"));
    let caller = m.functions.iter().find(|f| f.name == "caller").unwrap();
    let callee = m.functions.iter().find(|f| f.name == "update").unwrap();
    let counts = |enabled| {
        caller.block_insts(wz_ir::BlockId::new(0))
            .filter(|id| caller.insts[id.index()].op == Opcode::Call)
            .map(|id| super::constant_inputs(caller, id, callee, enabled))
            .collect::<Vec<_>>()
    };
    assert_eq!(counts(true), [1, 0, 0, 0, 1]);
    assert_eq!(counts(false), [0, 0, 0, 0, 1]);
}

/// Inlining `helper(src: noalias ptr, dst: noalias ptr)` called with pointers loaded from
/// opaque memory (`BaseObj::Value`) must preserve disjointness so GVN forwards `*src` across
/// `*dst = ...` and DSE removes redundant dead stores to `*dst` across loads from `*src`.
/// The copy writes what was zeroed before, although it also reads through the other pointer,
/// which the zeroing stays away from.
#[test]
fn a_copy_between_two_scopes_overwrites_both_kinds_of_facts() {
    let text = r#"target = "aarch64-apple-darwin"
func @fill(%dst: ptr [noalias nonnull], %src: ptr [noalias readonly nonnull]) [cc=rust linkage=internal] {
bb0:
  %zero: i64 = const.i64 0
  %eight: i64 = const.i64 8
  store %dst, %zero, align 8
  memcpy %dst, %src, %eight, align 8
  ret
}
func @caller(%places: ptr [nonnull]) -> i64 {
bb0:
  %eight: i64 = const.i64 8
  %dst: ptr = load %places, align 8
  %second: ptr = ptr_offset %places, %eight
  %src: ptr = load %second, align 8
  call @fill(%dst, %src)
  %copied: i64 = load %dst, align 8
  ret %copied
}
"#;
    let mut m = wz_ir::parse_module(text).unwrap_or_else(|err| panic!("{err:?}"));
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut pipe =
        OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
    pipe.add_module_pass(InlinePass);
    pipe.add_function_pass(GvnPass);
    pipe.run_module(&mut m, None).unwrap();
    let caller = m.functions.iter().find(|f| f.name == "caller").unwrap();
    let loads = (0..caller.blocks.len())
        .flat_map(|block| caller.block_insts(wz_ir::BlockId::from_usize(block)))
        .filter(|id| caller.insts[id.index()].op == Opcode::Load)
        .count();

    assert!(caller.has_alias_scopes(), "the call was not inlined");
    assert_eq!(loads, 3, "the copied value was taken for the zero before it");
}

/// The second access may go to the parameter or to a place that has nothing to do with it, so
/// a store to that place still counts.
#[test]
fn an_access_through_one_of_two_pointers_belongs_to_no_scope() {
    let text = r#"target = "aarch64-apple-darwin"
func @pick(%own: ptr [noalias nonnull], %places: ptr [nonnull], %which: i1) -> i64 [cc=rust linkage=internal] {
bb0:
  %other: ptr = load %places, align 8
  %chosen: ptr = select %which, %own, %other
  %one: i64 = const.i64 1
  %two: i64 = const.i64 2
  store %chosen, %one, align 8
  store %other, %two, align 8
  %seen: i64 = load %chosen, align 8
  ret %seen
}
func @caller(%places: ptr [nonnull], %which: i1) -> i64 {
bb0:
  %eight: i64 = const.i64 8
  %second: ptr = ptr_offset %places, %eight
  %own: ptr = load %second, align 8
  %seen: i64 = call @pick(%own, %places, %which)
  ret %seen
}
"#;
    let mut m = wz_ir::parse_module(text).unwrap_or_else(|err| panic!("{err:?}"));
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut pipe =
        OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
    pipe.add_module_pass(InlinePass);
    pipe.add_function_pass(GvnPass);
    pipe.run_module(&mut m, None).unwrap();
    let caller = m.functions.iter().find(|f| f.name == "caller").unwrap();
    let loads = (0..caller.blocks.len())
        .flat_map(|block| caller.block_insts(wz_ir::BlockId::from_usize(block)))
        .filter(|id| caller.insts[id.index()].op == Opcode::Load)
        .count();

    assert_eq!(loads, 3, "the store to the other place was ignored");
}

#[test]
fn scoped_noalias_survives_inlining_for_gvn_and_dse() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let helper = mb.declare_function(
        "copy_and_sum",
        vec![TypeId::PTR, TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(helper);
        let (src, dst) = (b.param(0), b.param(1));
        b.add_value_flags(src, ValueFlags::NO_ALIAS.union(ValueFlags::READ_ONLY));
        b.add_value_flags(dst, ValueFlags::NO_ALIAS);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let a = b.load(src, TypeId::I64, 8);
        b.store(dst, a, 8); // dead overwritten store!
        let b_load = b.load(src, TypeId::I64, 8); // redundant load across store to `dst`!
        let sum = b.add(a, b_load);
        b.store(dst, sum, 8);
        b.ret(&[sum]);
        b.finish();
    }

    // Caller loads `p_src` and `p_dst` from an opaque struct pointer `ctx`, so post-inline
    // both are `BaseObj::Value(Load)` — ordinary AA returns `MayAlias`!
    let caller = mb.declare_function(
        "caller_struct_ptrs",
        vec![TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(caller);
        let ctx = b.param(0);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let c8 = b.const_int(TypeId::I64, 8);
        let p_src = b.load(ctx, TypeId::PTR, 8);
        let ctx8 = b.ptr_offset(ctx, c8);
        let p_dst = b.load(ctx8, TypeId::PTR, 8);
        let res = b.call(helper, &[p_src, p_dst], TypeId::I64, None, None).unwrap();
        b.ret(&[res]);
        b.finish();
    }

    let mut m = mb.finish();
    m.defined_func_mut(helper).unwrap().meta.linkage = Linkage::Internal;
    verify_module(&m).unwrap();

    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(InlinePass);
    pipe.add_function_pass(GvnPass);
    pipe.add_function_pass(DseAdcePass);
    pipe.run_module(&mut m, None).unwrap();
    verify_module(&m).unwrap();

    let cf = m.defined_func(caller).unwrap();
    let i64_loads: usize = (0..cf.blocks.len())
        .flat_map(|bi| cf.block_insts(wz_ir::BlockId::from_usize(bi)))
        .filter(|&i| {
            cf.insts[i.index()].op == Opcode::Load
                && cf.value_type(cf.insts[i.index()].result) == Some(TypeId::I64)
        })
        .count();
    let i64_stores: usize = (0..cf.blocks.len())
        .flat_map(|bi| cf.block_insts(wz_ir::BlockId::from_usize(bi)))
        .filter(|&i| cf.insts[i.index()].op == Opcode::Store)
        .count();
    assert_eq!(i64_loads, 1, "GVN must forward *src across noalias store to *dst");
    assert_eq!(i64_stores, 1, "DSE must eliminate overwritten store to *dst across *src load");
}

#[test]
fn readonly_noalias_param_loads_survive_calls_in_licm_and_gvn() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let opaque_cb = mb.declare_extern(
        "opaque_cb",
        wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
    );

    let build_case = |mb: &mut ModuleBuilder, name: &str, flags: ValueFlags| {
        let fid = mb.declare_function(
            name,
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut b = mb.build_function(fid);
        let (p, n) = (b.param(0), b.param(1));
        b.add_value_flags(p, flags);
        let [entry, hdr, body, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let z = b.const_int(TypeId::I64, 0);
        let one = b.const_int(TypeId::I64, 1);
        let init_v = b.load(p, TypeId::I64, 8);
        b.jump(hdr);

        b.switch_to_block(hdr);
        let (ip, iv) = b.phi(TypeId::I64, &[(entry, z)]);
        let (ap, acc) = b.phi(TypeId::I64, &[(entry, init_v)]);
        let more = b.icmp(ICmpPred::Ult, iv, n);
        b.branch(more, body, exit);

        b.switch_to_block(body);
        // Passes `p` itself to an opaque external call! Only `NO_ALIAS | READ_ONLY` proves
        // `*p` cannot be mutated by `opaque_cb(p)`.
        b.call(opaque_cb, &[p], TypeId::VOID, None, None);
        let cur = b.load(p, TypeId::I64, 8);
        let next_acc = b.add(acc, cur);
        let next_i = b.add(iv, one);
        b.add_phi_incoming(ip, body, next_i);
        b.add_phi_incoming(ap, body, next_acc);
        b.jump(hdr);

        b.switch_to_block(exit);
        b.ret(&[acc]);
        b.finish();
        fid
    };

    let f_imm = build_case(
        &mut mb,
        "imm_ro_na",
        ValueFlags::NO_ALIAS.union(ValueFlags::READ_ONLY),
    );
    let f_ro_only = build_case(&mut mb, "ro_only", ValueFlags::READ_ONLY);
    let f_na_only = build_case(&mut mb, "na_only", ValueFlags::NO_ALIAS);

    let mut m = mb.finish();
    verify_module(&m).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_function_pass(LicmPass);
    pipe.add_function_pass(GvnPass);
    pipe.run_module(&mut m, None).unwrap();
    verify_module(&m).unwrap();

    let count_body_loads = |fid| {
        let f = m.defined_func(fid).unwrap();
        f.block_insts(wz_ir::BlockId::new(2))
            .filter(|&i| f.insts[i.index()].op == Opcode::Load)
            .count()
    };
    assert_eq!(
        count_body_loads(f_imm),
        0,
        "NO_ALIAS | READ_ONLY param load must hoist/forward across opaque call taking p"
    );
    assert_eq!(
        count_body_loads(f_ro_only),
        1,
        "READ_ONLY without NO_ALIAS must NOT hoist across opaque call"
    );
    assert_eq!(
        count_body_loads(f_na_only),
        1,
        "NO_ALIAS without READ_ONLY must NOT hoist across opaque call taking p"
    );
}

/// Case A (loop INSIDE inlined callee): LICM hoists invariant `*src` load out of the loop.
/// Case B (inlined callee INSIDE a loop): LICM must NOT hoist `*src` across iterations!
#[test]
fn scoped_noalias_licm_case_a_hoists_and_case_b_stays_sound() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);

    // Case A callee: loops internally while reading `*src` and writing `dst[i]`.
    let callee_loop = mb.declare_function(
        "callee_with_loop",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(callee_loop);
        let (src, dst, n) = (b.param(0), b.param(1), b.param(2));
        b.add_value_flags(src, ValueFlags::NO_ALIAS.union(ValueFlags::READ_ONLY));
        b.add_value_flags(dst, ValueFlags::NO_ALIAS);
        b.set_param_deref(0, 8, 8);
        let [b_pre, b_hdr, b_body, b_exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(b_pre);
        let c0 = b.const_int(TypeId::I64, 0);
        let c1 = b.const_int(TypeId::I64, 1);
        let c8 = b.const_int(TypeId::I64, 8);
        b.jump(b_hdr);
        b.switch_to_block(b_hdr);
        let (iphi, iv) = b.phi(TypeId::I64, &[(b_pre, c0)]);
        let cmp = b.icmp(ICmpPred::Ult, iv, n);
        b.branch(cmp, b_body, b_exit);
        b.switch_to_block(b_body);
        let v = b.load(src, TypeId::I64, 8);
        let off = b.mul(iv, c8);
        let dp = b.ptr_offset(dst, off);
        b.store(dp, v, 8);
        let next = b.add(iv, c1);
        b.add_phi_incoming(iphi, b_body, next);
        b.jump(b_hdr);
        b.switch_to_block(b_exit);
        b.ret(&[]);
        b.finish();
    }

    let caller_a = mb.declare_function(
        "caller_case_a",
        vec![TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(caller_a);
        let (ctx, n) = (b.param(0), b.param(1));
        let bb = b.create_block();
        b.switch_to_block(bb);
        let c8 = b.const_int(TypeId::I64, 8);
        let p_src = b.load(ctx, TypeId::PTR, 8);
        let ctx8 = b.ptr_offset(ctx, c8);
        let p_dst = b.load(ctx8, TypeId::PTR, 8);
        // Guarantee `p_src` is dereferenceable before loop.
        let _ = b.load(p_src, TypeId::I64, 8);
        b.call(callee_loop, &[p_src, p_dst, n], TypeId::VOID, None, None);
        b.ret(&[]);
        b.finish();
    }

    // Case B callee: single step `dst[0] = *src + 1`, called inside caller's loop where
    // `dst` of iter `i` could alias `src` of iter `i+1`.
    let step_fn = mb.declare_function(
        "step_noalias",
        vec![TypeId::PTR, TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(step_fn);
        let (src, dst) = (b.param(0), b.param(1));
        b.add_value_flags(src, ValueFlags::NO_ALIAS.union(ValueFlags::READ_ONLY));
        b.add_value_flags(dst, ValueFlags::NO_ALIAS);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let c1 = b.const_int(TypeId::I64, 1);
        let v = b.load(src, TypeId::I64, 8);
        let nv = b.add(v, c1);
        b.store(dst, nv, 8);
        b.ret(&[nv]);
        b.finish();
    }

    let caller_b = mb.declare_function(
        "caller_case_b",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(caller_b);
        let (base, out_ptr, n) = (b.param(0), b.param(1), b.param(2));
        let [b_pre, b_hdr, b_body, b_exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(b_pre);
        let c0 = b.const_int(TypeId::I64, 0);
        let c1 = b.const_int(TypeId::I64, 1);
        let _ = b.load(base, TypeId::I64, 8);
        b.jump(b_hdr);
        b.switch_to_block(b_hdr);
        let (iphi, iv) = b.phi(TypeId::I64, &[(b_pre, c0)]);
        let (aphi, acc) = b.phi(TypeId::I64, &[(b_pre, c0)]);
        let cmp = b.icmp(ICmpPred::Ult, iv, n);
        b.branch(cmp, b_body, b_exit);
        b.switch_to_block(b_body);
        // Each iteration selects `src`/`dst` from `base`/`out_ptr` (may swap across iters!).
        let even = b.binop(Opcode::And, InstFlags::NONE, iv, c1);
        let is0 = b.icmp(ICmpPred::Eq, even, c0);
        let d = b.select(is0, out_ptr, base);
        let s = b.select(is0, base, out_ptr);
        let r = b.call(step_fn, &[s, d], TypeId::I64, None, None).unwrap();
        let nacc = b.add(acc, r);
        let next = b.add(iv, c1);
        b.add_phi_incoming(iphi, b_body, next);
        b.add_phi_incoming(aphi, b_body, nacc);
        b.jump(b_hdr);
        b.switch_to_block(b_exit);
        b.ret(&[acc]);
        b.finish();
    }

    let mut m = mb.finish();
    m.defined_func_mut(callee_loop).unwrap().meta.linkage = Linkage::Internal;
    m.defined_func_mut(step_fn).unwrap().meta.linkage = Linkage::Internal;
    verify_module(&m).unwrap();

    // Also check `cannot_panic` distinguishes loop-only functions (`cannot_panic = true`,
    // `willreturn = false`) from trapping functions (`cannot_panic = false`).
    let cg = CallGraph::compute(&m);
    let eff = compute_module_effects(&m, &cg);
    assert!(eff[&callee_loop].cannot_panic);
    assert!(!eff[&callee_loop].willreturn);
    assert!(eff[&step_fn].cannot_panic);

    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(InlinePass);
    pipe.add_function_pass(LicmPass);
    pipe.run_module(&mut m, None).unwrap();
    verify_module(&m).unwrap();

    // Case A: loop body in `caller_case_a` must have ZERO `i64` loads (hoisted to preheader!).
    let fa = m.defined_func(caller_a).unwrap();
    let cfg_a = crate::analysis::CfgInfo::compute(fa);
    let dom_a = crate::analysis::DomTree::compute(fa, &cfg_a);
    let lf_a = crate::analysis::LoopForest::compute(fa, &cfg_a, &dom_a);
    assert_eq!(lf_a.loops.len(), 1);
    let loop_i64_loads: usize = lf_a.loops[0]
        .blocks
        .iter()
        .flat_map(|&bb| fa.block_insts(bb))
        .filter(|&i| {
            fa.insts[i.index()].op == Opcode::Load
                && fa.value_type(fa.insts[i.index()].result) == Some(TypeId::I64)
        })
        .count();
    assert_eq!(
        loop_i64_loads, 0,
        "Case A: LICM must hoist `*src` out of loop enclosed by inlined NO_ALIAS scope"
    );
}

#[test]
fn inlines_17inst_guarded_rawvec_drop_and_36inst_hint_pure_leaf_at_default_tier() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let dealloc = mb.declare_extern(
        "__rust_dealloc",
        wz_ir::Signature {
            params: vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            returns: vec![],
            calling_conv: CallingConv::C,
            variadic: false,
            param_attrs: vec![],
            ret_attrs: vec![],
        },
    );

    // 17-instruction `RawVec<ClassUnicodeRange>::drop` model (early ret if cap == 0,
    // shl by 3, second zero check, tail_call __rust_dealloc).
    let rawvec_drop = mb.declare_function(
        "_RNvXs4_alloc7raw_vec6RawVecDrop4drop",
        vec![TypeId::PTR],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(rawvec_drop);
        let p = b.param(0);
        let [b0, b1, b2, b3, b4] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(b0);
        let c0 = b.const_int(TypeId::I64, 0);
        let c4 = b.const_int(TypeId::I64, 4);
        let c8 = b.const_int(TypeId::I64, 8);
        let cap = b.load(p, TypeId::I64, 8);
        let is0 = b.icmp(ICmpPred::Eq, cap, c0);
        b.branch(is0, b1, b2);
        b.switch_to_block(b1);
        b.ret(&[]);
        b.switch_to_block(b2);
        let c3 = b.const_int(TypeId::I64, 3);
        let bytes = b.binop(Opcode::Shl, InstFlags::NONE, cap, c3);
        let ptr_f = b.ptr_offset(p, c8);
        let buf = b.load(ptr_f, TypeId::PTR, 8);
        let bz = b.icmp(ICmpPred::Eq, bytes, c0);
        b.branch(bz, b3, b4);
        b.switch_to_block(b3);
        b.jump(b1);
        b.switch_to_block(b4);
        b.tail_call(dealloc, &[buf, bytes, c4], None);
        b.finish();
    }

    // 36-instruction call-free `inline_hint` leaf (models `u8to64_le` after 4L.1).
    let hint_leaf = mb.declare_function(
        "u8to64_le_leaf",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(hint_leaf);
        let (mut x, n) = (b.param(0), b.param(1));
        let [b0, b1, b2, b3] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(b0);
        let c1 = b.const_int(TypeId::I64, 1);
        let c3 = b.const_int(TypeId::I64, 3);
        let cmp = b.icmp(ICmpPred::Ult, c3, n);
        b.branch(cmp, b1, b2);
        b.switch_to_block(b1);
        for _ in 0..14 {
            x = b.add(x, c1);
        }
        b.jump(b3);
        b.switch_to_block(b2);
        let mut y = b.param(0);
        for _ in 0..12 {
            y = b.binop(Opcode::Xor, InstFlags::NONE, y, n);
        }
        b.jump(b3);
        b.switch_to_block(b3);
        let (_, res) = b.phi(TypeId::I64, &[(b1, x), (b2, y)]);
        b.ret(&[res]);
        b.finish();
    }

    // Four callers of `hint_leaf` (triggering `caller_site_count >= 3`) + medium caller
    // (`> 40` live insts) calling `rawvec_drop`.
    let mut callers = Vec::new();
    for ci in 0..4usize {
        let cid = mb.declare_function(
            format!("caller_{ci}"),
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(cid);
            let (p, mut acc) = (b.param(0), b.param(1));
            let bb = b.create_block();
            b.switch_to_block(bb);
            let c1 = b.const_int(TypeId::I64, 1);
            let c2 = b.const_int(TypeId::I64, 2);
            for _ in 0..45 {
                acc = b.add(acc, c1);
            }
            let r = b
                .call(hint_leaf, &[acc, c2], TypeId::I64, None, None)
                .unwrap();
            b.call(rawvec_drop, &[p], TypeId::VOID, None, None);
            b.ret(&[r]);
            b.finish();
        }
        callers.push(cid);
    }

    let mut m = mb.finish();
    m.defined_func_mut(rawvec_drop).unwrap().meta.linkage = Linkage::Internal;
    let lf = m.defined_func_mut(hint_leaf).unwrap();
    lf.meta.linkage = Linkage::Internal;
    lf.meta.inline_hint = true;
    verify_module(&m).unwrap();

    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(InlinePass);
    pipe.run_module(&mut m, None).unwrap();
    verify_module(&m).unwrap();

    let c0 = m.defined_func(callers[0]).unwrap();
    let remaining_calls: Vec<String> = (0..c0.blocks.len())
        .flat_map(|bi| c0.block_insts(wz_ir::BlockId::from_usize(bi)))
        .filter_map(|iid| {
            let inst = &c0.insts[iid.index()];
            matches!(inst.op, Opcode::Call | Opcode::TailCall)
                .then(|| c0.aux_calls.get(inst.aux as usize))
                .flatten()
                .and_then(|cd| match cd.target {
                    wz_ir::CallTarget::Direct(f) => m.func_name(f).map(str::to_owned),
                    _ => None,
                })
        })
        .collect();
    assert!(
        !remaining_calls.iter().any(|n| n.contains("u8to64_le_leaf")),
        "36-inst inline_hint leaf must inline into multi-caller Default site; calls={remaining_calls:?}"
    );
    assert!(
        !remaining_calls.iter().any(|n| n.contains("RawVecDrop4drop")),
        "17-inst guarded RawVec::drop must inline into >40-inst caller; calls={remaining_calls:?}"
    );
}

#[test]
fn inlines_single_caller_cold_inline_hint_leaf_like_httparse_match_tail() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let match_tail = mb.declare_function(
        "httparse_match_tail",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(match_tail);
        let (p, n) = (b.param(0), b.param(1));
        let [b0, b1, b2, b3] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(b0);
        let c0 = b.const_int(TypeId::I64, 0);
        let c1 = b.const_int(TypeId::I64, 1);
        let z8 = b.const_int(TypeId::I8, 0);
        b.jump(b1);
        b.switch_to_block(b1);
        let (ip, iv) = b.phi(TypeId::I64, &[(b0, c0)]);
        let done = b.icmp(ICmpPred::Eq, iv, n);
        b.branch(done, b3, b2);
        b.switch_to_block(b2);
        let ptr = b.ptr_offset(p, iv);
        let byte = b.load(ptr, TypeId::I8, 1);
        let ok = b.icmp(ICmpPred::Ne, byte, z8);
        let next = b.add(iv, c1);
        b.add_phi_incoming(ip, b2, next);
        b.branch(ok, b1, b3);
        b.switch_to_block(b3);
        let (_, out) = b.phi(TypeId::I64, &[(b1, n), (b2, iv)]);
        b.ret(&[out]);
        b.finish();
    }

    let caller = mb.declare_function(
        "parse_headers_caller",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(caller);
        let (p, n) = (b.param(0), b.param(1));
        let [b0, b_fast, b_cold] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(b0);
        let c8 = b.const_int(TypeId::I64, 8);
        let big = b.icmp(ICmpPred::Uge, n, c8);
        b.branch(big, b_fast, b_cold);
        b.switch_to_block(b_fast);
        b.ret(&[n]);
        b.switch_to_block(b_cold);
        let r = b
            .call(match_tail, &[p, n], TypeId::I64, None, None)
            .unwrap();
        b.ret(&[r]);
        b.finish();
    }

    let mut m = mb.finish();
    let mt = m.defined_func_mut(match_tail).unwrap();
    mt.meta.linkage = Linkage::Internal;
    mt.meta.cold = true;
    mt.meta.inline_hint = true;
    m.defined_func_mut(caller).unwrap().blocks[2].cold = true;
    verify_module(&m).unwrap();

    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(InlinePass);
    pipe.run_module(&mut m, None).unwrap();
    verify_module(&m).unwrap();

    let cf = m.defined_func(caller).unwrap();
    let has_call = (0..cf.blocks.len())
        .flat_map(|bi| cf.block_insts(wz_ir::BlockId::from_usize(bi)))
        .any(|iid| cf.insts[iid.index()].op == Opcode::Call);
    assert!(
        !has_call,
        "single-caller cold #[inline] call-free leaf (match_tail) must inline"
    );
}

#[test]
fn inlines_hot_cold_call_leaf_like_put_bits_and_pure_66_inst_hint_leaf() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let cold_trap = mb.declare_extern(
        "cold_flush_trap",
        wz_ir::Signature::new(vec![], vec![], CallingConv::Rust),
    );
    // `put_bits`-shaped leaf: ~40 hot insts + 1 tiny loop + 1 cold call, called 6x in a loop.
    let put_bits = mb.declare_function(
        "put_bits_like",
        vec![TypeId::PTR, TypeId::I32, TypeId::I32],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(put_bits);
        let (p, bits, len) = (b.param(0), b.param(1), b.param(2));
        let [b0, b1, b_loop, b_exit, b_cold] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(b0);
        let c0 = b.const_int(TypeId::I32, 0);
        let c8 = b.const_int(TypeId::I32, 8);
        let c31 = b.const_int(TypeId::I32, 31);
        let ok = b.icmp(ICmpPred::Ule, len, c31);
        b.branch(ok, b1, b_cold);
        b.switch_to_block(b1);
        let cur = b.load(p, TypeId::I32, 4);
        let merged = b.binop(Opcode::Or, InstFlags::NONE, cur, bits);
        b.jump(b_loop);
        b.switch_to_block(b_loop);
        let (vp, vv) = b.phi(TypeId::I32, &[(b1, merged)]);
        let (np, nv) = b.phi(TypeId::I32, &[(b1, len)]);
        let nxt_v = b.binop(Opcode::LShr, InstFlags::NONE, vv, c8);
        let nxt_n = b.binop(Opcode::Sub, InstFlags::NONE, nv, c8);
        let cont = b.icmp(ICmpPred::Uge, nxt_n, c8);
        b.add_phi_incoming(vp, b_loop, nxt_v);
        b.add_phi_incoming(np, b_loop, nxt_n);
        b.branch(cont, b_loop, b_exit);
        b.switch_to_block(b_exit);
        b.store(p, nxt_v, 4);
        b.ret(&[]);
        b.switch_to_block(b_cold);
        let _ = b.call(cold_trap, &[], TypeId::VOID, None, None);
        let _ = c0;
        b.ret(&[]);
        b.finish();
    }

    // 60-inst pure `#[inline]` leaf (like `encode_utf8_raw_unchecked`), called 4x at Default.
    let encode_utf8 = mb.declare_function(
        "encode_utf8_like",
        vec![TypeId::I32, TypeId::PTR],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(encode_utf8);
        let (ch, dst) = (b.param(0), b.param(1));
        let [b0, b_ascii, b_multi] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(b0);
        let c128 = b.const_int(TypeId::I32, 128);
        let c1 = b.const_int(TypeId::I32, 1);
        let is_ascii = b.icmp(ICmpPred::Ult, ch, c128);
        b.branch(is_ascii, b_ascii, b_multi);
        b.switch_to_block(b_ascii);
        let byte = b.cast(Opcode::Trunc, ch, TypeId::I8);
        b.store(dst, byte, 1);
        b.ret(&[]);
        b.switch_to_block(b_multi);
        let mut acc = ch;
        for _ in 0..50 {
            acc = b.binop(Opcode::Xor, InstFlags::NONE, acc, c1);
        }
        let b2 = b.cast(Opcode::Trunc, acc, TypeId::I8);
        b.store(dst, b2, 1);
        b.ret(&[]);
        b.finish();
    }

    let caller = mb.declare_function(
        "hot_caller",
        vec![TypeId::PTR, TypeId::I32, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(caller);
        let (p, x, n) = (b.param(0), b.param(1), b.param(2));
        let [b0, b_hdr, b_body, b_exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(b0);
        let c0 = b.const_int(TypeId::I64, 0);
        let c1 = b.const_int(TypeId::I64, 1);
        let c3 = b.const_int(TypeId::I32, 3);
        let c5 = b.const_int(TypeId::I32, 5);
        // 4 Default sites to `encode_utf8_like`
        for _ in 0..4 {
            let _ = b.call(encode_utf8, &[x, p], TypeId::VOID, None, None);
        }
        b.jump(b_hdr);
        b.switch_to_block(b_hdr);
        let (ip, iv) = b.phi(TypeId::I64, &[(b0, c0)]);
        let cmp = b.icmp(ICmpPred::Ult, iv, n);
        b.branch(cmp, b_body, b_exit);
        b.switch_to_block(b_body);
        // 6 Hot loop sites to `put_bits_like`
        for _ in 0..6 {
            let _ = b.call(put_bits, &[p, c3, c5], TypeId::VOID, None, None);
        }
        let next = b.add(iv, c1);
        b.add_phi_incoming(ip, b_body, next);
        b.jump(b_hdr);
        b.switch_to_block(b_exit);
        b.ret(&[]);
        b.finish();
    }

    let mut m = mb.finish();
    m.defined_func_mut(put_bits).unwrap().meta.linkage = Linkage::Internal;
    m.defined_func_mut(put_bits).unwrap().blocks[4].cold = true;
    let eu = m.defined_func_mut(encode_utf8).unwrap();
    eu.meta.linkage = Linkage::Internal;
    eu.meta.inline_hint = true;
    verify_module(&m).unwrap();

    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(InlinePass);
    pipe.run_module(&mut m, None).unwrap();
    verify_module(&m).unwrap();

    let cf = m.defined_func(caller).unwrap();
    let remaining: Vec<String> = (0..cf.blocks.len())
        .flat_map(|bi| cf.block_insts(wz_ir::BlockId::from_usize(bi)))
        .filter_map(|iid| {
            let inst = cf.insts[iid.index()];
            if inst.op != Opcode::Call {
                return None;
            }
            let cd = cf.aux_calls.get(inst.aux as usize)?;
            match cd.target {
                wz_ir::CallTarget::Direct(fid) => m
                    .defined_func(fid)
                    .map(|f| f.name.clone()),
                _ => None,
            }
        })
        .collect();
    assert!(
        !remaining.iter().any(|n| n.contains("put_bits_like")),
        "put_bits-shaped hot cold-call leaf must inline; remaining={remaining:?}"
    );
    assert!(
        !remaining.iter().any(|n| n.contains("encode_utf8_like")),
        "60-inst pure #[inline] leaf must inline across 4 Default sites; remaining={remaining:?}"
    );
}

#[test]
fn inlines_tiny_local_slot_two_call_helper_and_large_caller_hint_leaf() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let wake_ext = mb.declare_extern(
        "wake_by_val",
        wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
    );

    // Models `Wakers::wake(&mut local_wakers)`: 2 non-cold calls, ~24 insts, local slot arg.
    let wake_helper = mb.declare_function(
        "wakers_wake_like",
        vec![TypeId::PTR],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(wake_helper);
        let p = b.param(0);
        let [b0, b1, b2, b3, b4] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(b0);
        let c0 = b.const_zero(TypeId::PTR);
        let c8 = b.const_int(TypeId::I64, 8);
        let w1 = b.load(p, TypeId::PTR, 8);
        let has1 = b.icmp(ICmpPred::Ne, w1, c0);
        b.branch(has1, b1, b2);
        b.switch_to_block(b1);
        let _ = b.call(wake_ext, &[w1], TypeId::VOID, None, None);
        b.jump(b2);
        b.switch_to_block(b2);
        let p2 = b.ptr_offset(p, c8);
        let w2 = b.load(p2, TypeId::PTR, 8);
        let has2 = b.icmp(ICmpPred::Ne, w2, c0);
        b.branch(has2, b3, b4);
        b.switch_to_block(b3);
        let _ = b.call(wake_ext, &[w2], TypeId::VOID, None, None);
        b.jump(b4);
        b.switch_to_block(b4);
        b.ret(&[]);
        b.finish();
    }

    // Models `next_code_point` (~44 insts, `#[inline]`, call-free) called from a 550-inst
    // `Tier::Default` caller (`StrftimeItems::parse_next_item`).
    let utf8_leaf = mb.declare_function(
        "next_code_point_like",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(utf8_leaf);
        let mut x = b.param(0);
        let [b0, b_ascii, b_multi] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(b0);
        let c128 = b.const_int(TypeId::I64, 128);
        let c1 = b.const_int(TypeId::I64, 1);
        let is_ascii = b.icmp(ICmpPred::Ult, x, c128);
        b.branch(is_ascii, b_ascii, b_multi);
        b.switch_to_block(b_ascii);
        b.ret(&[x]);
        b.switch_to_block(b_multi);
        for _ in 0..38 {
            x = b.binop(Opcode::Xor, InstFlags::NONE, x, c1);
        }
        b.ret(&[x]);
        b.finish();
    }

    let mut callers = Vec::new();
    for ci in 0..3usize {
        let cid = mb.declare_function(
            format!("tokio_chrono_caller_{ci}"),
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(cid);
            let (src, mut acc) = (b.param(0), b.param(1));
            let bb = b.create_block();
            b.switch_to_block(bb);
            let slot = b.create_slot(16, 8);
            let sp = b.addr_of_slot(slot);
            let v0 = b.load(src, TypeId::PTR, 8);
            b.store(sp, v0, 8);
            let c1 = b.const_int(TypeId::I64, 1);
            for _ in 0..520 {
                acc = b.add(acc, c1);
            }
            let _ = b.call(wake_helper, &[sp], TypeId::VOID, None, None);
            let r = b.call(utf8_leaf, &[acc], TypeId::I64, None, None).unwrap();
            b.ret(&[r]);
            b.finish();
        }
        callers.push(cid);
    }

    let mut m = mb.finish();
    m.defined_func_mut(wake_helper).unwrap().meta.linkage = Linkage::Internal;
    let ul = m.defined_func_mut(utf8_leaf).unwrap();
    ul.meta.linkage = Linkage::Internal;
    ul.meta.inline_hint = true;
    verify_module(&m).unwrap();

    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_module_pass(InlinePass);
    pipe.run_module(&mut m, None).unwrap();
    verify_module(&m).unwrap();

    let cf = m.defined_func(callers[0]).unwrap();
    let remaining: Vec<String> = (0..cf.blocks.len())
        .flat_map(|bi| cf.block_insts(wz_ir::BlockId::from_usize(bi)))
        .filter_map(|iid| {
            let inst = cf.insts[iid.index()];
            (inst.op == Opcode::Call)
                .then(|| cf.aux_calls.get(inst.aux as usize))
                .flatten()
                .and_then(|cd| match cd.target {
                    wz_ir::CallTarget::Direct(fid) => m.func_name(fid).map(str::to_owned),
                    _ => None,
                })
        })
        .collect();
    assert!(
        !remaining.iter().any(|n| n.contains("wakers_wake_like")),
        "tiny 2-call local-slot helper must inline across 3 Default callers; remaining={remaining:?}"
    );
    assert!(
        !remaining.iter().any(|n| n.contains("next_code_point_like")),
        "44-inst #[inline] pure leaf must inline into 520-inst Default caller; remaining={remaining:?}"
    );
}

#[test]
fn accepts_local_sret_consumer_const_sret_alloc_ctor_and_tiny_leaf_fn() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let mut sret_sig = wz_ir::Signature::new(
        vec![TypeId::PTR, TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    sret_sig.param_attrs = vec![wz_ir::ParamAttrs::SRET; 1];
    sret_sig.param_attrs.resize(5, wz_ir::ParamAttrs::PLAIN);
    let fid = mb.declare_function_sig("try_alloc_like", sret_sig);
    {
        let mut b = mb.build_function(fid);
        let dst = b.param(0);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let z = b.const_int(TypeId::I64, 0);
        b.store(dst, z, 8);
        b.ret(&[]);
        b.finish();
    }
    let mut m = mb.finish();
    let f = m.defined_func_mut(fid).unwrap();
    f.meta.linkage = Linkage::Internal;
    assert!(super::is_tiny_call_free_leaf_fn(f));
    // Multi-const small sret alloc ctor (e.g. `RawVecInner::try_allocate_in`).
    assert!(super::is_hot_leaf_or_alloc_ctor(
        f, true, crate::Tier::Default, false, false, false, false, false, true, false,
        false, false, false, true, true, 3, 2, 68, 110, 1100,
    ));
    assert!(!super::is_hot_leaf_or_alloc_ctor(
        f, true, crate::Tier::Default, false, false, false, false, false, true, false,
        false, false, false, true, true, 2, 2, 68, 110, 1100,
    ));
    // Hot crate-local small-loop sret consumer (e.g. `Captures::extract<4>`).
    assert!(super::is_hot_leaf_or_alloc_ctor(
        f, true, crate::Tier::Hot, false, false, false, false, false, true, false,
        false, false, true, true, true, 0, 2, 120, 240, 1400,
    ));
    assert!(!super::is_hot_leaf_or_alloc_ctor(
        f, true, crate::Tier::Hot, false, false, false, false, false, true, false,
        false, false, true, true, true, 0, 3, 120, 240, 1400,
    ));
    f.meta.linkage = Linkage::External;
    assert!(!super::is_hot_leaf_or_alloc_ctor(
        f, true, crate::Tier::Hot, false, false, false, false, false, true, false,
        false, false, true, true, true, 0, 2, 120, 240, 1400,
    ));
    // Call-free loop-free multi-block value-returning local-slot cursor helper
    // (e.g. `httparse::parse_version`).
    let mut parse_mb = ModuleBuilder::new(target);
    let pid = parse_mb.declare_function(
        "parse_version_like",
        vec![TypeId::PTR],
        vec![TypeId::I16],
        CallingConv::Rust,
    );
    {
        let mut b = parse_mb.build_function(pid);
        let p = b.param(0);
        let [b0, b1, b2] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(b0);
        let v = b.load(p, TypeId::I16, 2);
        let z = b.const_int(TypeId::I16, 0);
        let c = b.icmp(ICmpPred::Eq, v, z);
        b.branch(c, b1, b2);
        b.switch_to_block(b1);
        b.ret(&[z]);
        b.switch_to_block(b2);
        b.ret(&[v]);
        b.finish();
    }
    let pm = parse_mb.finish();
    let pf = pm.defined_func(pid).unwrap();
    assert!(super::is_hot_leaf_or_alloc_ctor(
        pf, true, crate::Tier::Default, false, false, false, false, false, false, false,
        false, false, false, false, true, 0, 0, 125, 160, 700,
    ));
    assert!(!super::is_hot_leaf_or_alloc_ctor(
        pf, true, crate::Tier::Default, false, false, false, false, false, true, false,
        false, false, false, false, true, 0, 1, 125, 160, 700,
    ));
}

#[test]
fn inlines_single_caller_loop_closure_loop_pure_leaf_and_fast_ret_slot_helper() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    assert!(super::single_caller_default_ok(180, 320, 2000, false, false, false));
    assert!(!super::single_caller_default_ok(181, 320, 2000, false, false, false));
    assert!(!super::single_caller_default_ok(180, 320, 2401, false, false, false));
    assert!(super::is_small_wrapper_hint_callee(
        true, crate::Tier::Hot, false, false, false, false, false, true, false, true, false,
        1, 180, 320, 2000,
    ));
    assert!(!super::is_small_wrapper_hint_callee(
        true, crate::Tier::Hot, false, false, false, false, false, true, false, true, false,
        2, 180, 320, 2000,
    ));
    assert!(!super::is_small_wrapper_hint_callee(
        true, crate::Tier::Hot, false, false, false, false, true, true, false, false, false,
        1, 69, 282, 2000,
    ));

    let mut mb = ModuleBuilder::new(target);
    let ext_slow = mb.declare_extern(
        "ext_slow_wb1",
        wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
    );
    let add_loop_caller = |mb: &mut ModuleBuilder, name: &str, pad: usize, callee: wz_ir::FuncId| {
        let cid = mb.declare_function(name, vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let mut b = mb.build_function(cid);
        let mut acc = b.param(0);
        let [b0, hdr, body, exit] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(b0);
        let (c0, c1) = (b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 1));
        for _ in 0..pad { acc = b.add(acc, c1); }
        b.jump(hdr);
        b.switch_to_block(hdr);
        let ((ip, iv), (ap, av)) = (b.phi(TypeId::I64, &[(b0, c0)]), b.phi(TypeId::I64, &[(b0, acc)]));
        let more = b.icmp(ICmpPred::Ult, iv, acc);
        b.branch(more, body, exit);
        b.switch_to_block(body);
        let nv = b.call(callee, &[av], TypeId::I64, None, None).unwrap();
        let ni = b.add(iv, c1);
        b.add_phi_incoming(ip, body, ni);
        b.add_phi_incoming(ap, body, nv);
        b.jump(hdr);
        b.switch_to_block(exit);
        b.ret(&[av]);
        b.finish();
        cid
    };

    // 1A: single-caller internal closure (~143 non-cold insts) called in a 1500-inst builder loop.
    let s0_closure = mb.declare_function("finish_build_s0_0_like", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut b = mb.build_function(s0_closure);
        let mut acc = b.param(0);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let c1 = b.const_int(TypeId::I64, 1);
        for _ in 0..140 { acc = b.add(acc, c1); }
        let r = b.call(ext_slow, &[acc], TypeId::I64, None, None).unwrap();
        b.ret(&[r]);
        b.finish();
    }
    let builder_caller = add_loop_caller(&mut mb, "finish_build_both_starts_like", 1500, s0_closure);

    // 1B: call-free loop-free leaf (43 non-cold, 106 total) -> inlines in loop, stays out at Default.
    let raw_str_leaf = mb.declare_function("source_get_raw_str_like", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
    {
        let mut b = mb.build_function(raw_str_leaf);
        let mut x = b.param(0);
        let [b0, b_ok, b_cold] = std::array::from_fn(|_| b.create_block());
        b.set_block_cold(b_cold, true);
        b.switch_to_block(b0);
        let (c0, c1) = (b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 1));
        let bad = b.icmp(ICmpPred::Eq, x, c0);
        b.branch(bad, b_cold, b_ok);
        b.switch_to_block(b_ok);
        for _ in 0..40 { x = b.add(x, c1); }
        b.ret(&[x]);
        b.switch_to_block(b_cold);
        let mut cx = b.param(0);
        for _ in 0..60 { cx = b.add(cx, c1); }
        let _ = cx;
        b.unreachable();
        b.finish();
    }
    let mut def_raw_callers = Vec::new();
    for ci in 0..2usize {
        let cid = mb.declare_function(format!("toml_def_caller_{ci}"), vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let mut b = mb.build_function(cid);
        let mut acc = b.param(0);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let c1 = b.const_int(TypeId::I64, 1);
        for _ in 0..400 { acc = b.add(acc, c1); }
        let r = b.call(raw_str_leaf, &[acc], TypeId::I64, None, None).unwrap();
        b.ret(&[r]);
        b.finish();
        def_raw_callers.push(cid);
    }
    let loop_raw_caller = add_loop_caller(&mut mb, "toml_loop_caller", 400, raw_str_leaf);

    // 1C: `#[inline]` local-slot 1-call helpers in 2000-inst callers (fast-ret inlines, non-fast-ret stays out).
    let build_slot_helper = |mb: &mut ModuleBuilder, name: &str, fast_ret: bool| {
        let fid = mb.declare_function(name, vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let mut b = mb.build_function(fid);
        let (p, mut x) = (b.param(0), b.param(1));
        let b0 = b.create_block();
        b.switch_to_block(b0);
        let (c0, c1, v) = (b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 1), b.load(p, TypeId::I64, 8));
        if fast_ret {
            let [bf, bs] = std::array::from_fn(|_| b.create_block());
            let empty = b.icmp(ICmpPred::Eq, v, c0);
            b.branch(empty, bf, bs);
            b.switch_to_block(bf);
            b.ret(&[c0]);
            b.switch_to_block(bs);
        }
        for _ in 0..75 { x = b.add(x, c1); }
        let r = b.call(ext_slow, &[x], TypeId::I64, None, None).unwrap();
        b.ret(&[r]);
        b.finish();
        fid
    };
    let fast_ret_slot = build_slot_helper(&mut mb, "header_get2_fast_ret", true);
    let no_fast_ret_slot = build_slot_helper(&mut mb, "header_get2_no_fast_ret", false);
    let mut big_slot_callers = Vec::new();
    for ci in 0..2usize {
        let cid = mb.declare_function(format!("http_big_caller_{ci}"), vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let mut b = mb.build_function(cid);
        let mut acc = b.param(0);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let sp = { let s = b.create_slot(8, 8); b.addr_of_slot(s) };
        b.store(sp, acc, 8);
        let c1 = b.const_int(TypeId::I64, 1);
        for _ in 0..2000 { acc = b.add(acc, c1); }
        let a = b.call(fast_ret_slot, &[sp, acc], TypeId::I64, None, None).unwrap();
        let r = b.call(no_fast_ret_slot, &[sp, a], TypeId::I64, None, None).unwrap();
        b.ret(&[r]);
        b.finish();
        big_slot_callers.push(cid);
    }

    let mut m = mb.finish();
    m.defined_func_mut(s0_closure).unwrap().meta.linkage = Linkage::Internal;
    m.defined_func_mut(raw_str_leaf).unwrap().meta.linkage = Linkage::Internal;
    for fid in [fast_ret_slot, no_fast_ret_slot] {
        let f = m.defined_func_mut(fid).unwrap();
        (f.meta.linkage, f.meta.inline_hint) = (Linkage::Internal, true);
    }
    verify_module(&m).unwrap();
    let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
    pipe.add_module_pass(InlinePass);
    pipe.run_module(&mut m, None).unwrap();
    verify_module(&m).unwrap();

    let calls_in = |cid: wz_ir::FuncId, needle: &str| -> bool {
        let cf = m.defined_func(cid).unwrap();
        (0..cf.blocks.len()).flat_map(|bi| cf.block_insts(wz_ir::BlockId::from_usize(bi))).any(|iid| {
            let inst = cf.insts[iid.index()];
            inst.op == Opcode::Call
                && cf.aux_calls.get(inst.aux as usize).is_some_and(|cd| matches!(
                    cd.target,
                    wz_ir::CallTarget::Direct(f) if m.func_name(f).is_some_and(|n| n.contains(needle))
                ))
        })
    };
    assert!(!calls_in(builder_caller, "finish_build_s0_0_like"), "1A closure must inline");
    assert!(!calls_in(loop_raw_caller, "source_get_raw_str_like"), "1B loop leaf must inline");
    assert!(calls_in(def_raw_callers[0], "source_get_raw_str_like"), "1B default >36 stays out");
    assert!(!calls_in(big_slot_callers[0], "header_get2_fast_ret"), "1C fast-ret must inline");
    assert!(calls_in(big_slot_callers[0], "header_get2_no_fast_ret"), "1C no-fast-ret stays out");
}

#[test]
fn wave5_async_imported_helper_switch_drop_and_large_caller_unwrap_inline() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let ext_panic = mb.declare_extern(
        "core::panicking::panic_fmt",
        wz_ir::Signature::new(vec![TypeId::I64], vec![], CallingConv::Rust),
    );
    let ext_drop = mb.declare_extern(
        "drop_payload",
        wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
    );

    // 1. 4-way Switch drop_glue with a trivial 1-inst Return empty arm.
    let sw_drop = mb.declare_function(
        "core::ptr::drop_glue<BufKind>",
        vec![TypeId::PTR],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(sw_drop);
        let p = b.param(0);
        let [entry, empty, a, d] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let tag = b.load(p, TypeId::I64, 8);
        b.switch(tag, empty, vec![(1, a), (2, d)]);
        b.switch_to_block(a);
        b.call(ext_drop, &[p], TypeId::VOID, None, None);
        b.ret(&[]);
        b.switch_to_block(d);
        b.call(ext_drop, &[p], TypeId::VOID, None, None);
        b.ret(&[]);
        b.switch_to_block(empty);
        b.ret(&[]);
        b.finish();
    }

    // 2. Compact AvailableExternally helper (50 non-cold insts + cold panic blocks).
    let imported = mb.declare_function(
        "imported_inject_push",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(imported);
        let mut x = b.param(0);
        let b0 = b.create_block();
        b.switch_to_block(b0);
        let c1 = b.const_int(TypeId::I64, 1);
        for i in 0..4u128 {
            let pbb = b.create_block();
            let nxt = b.create_block();
            let k = b.const_int(TypeId::I64, i + 1000);
            let bad = b.icmp(ICmpPred::Eq, x, k);
            b.branch(bad, pbb, nxt);
            b.switch_to_block(pbb);
            b.set_block_cold(pbb, true);
            b.call(ext_panic, &[x], TypeId::VOID, None, None);
            b.unreachable();
            b.switch_to_block(nxt);
        }
        for _ in 0..42 {
            x = b.add(x, c1);
        }
        b.ret(&[x]);
        b.finish();
    }

    // 3. Tiny cold-panic unwrap called from a >1800-inst caller.
    let unwrap_fn = mb.declare_function(
        "panic_if_poisoned_like",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(unwrap_fn);
        let x = b.param(0);
        let [entry, ok_bb, bad_bb] = std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let z = b.const_int(TypeId::I64, 0);
        let is_bad = b.icmp(ICmpPred::Eq, x, z);
        b.branch(is_bad, bad_bb, ok_bb);
        b.switch_to_block(ok_bb);
        b.ret(&[x]);
        b.switch_to_block(bad_bb);
        b.set_block_cold(bad_bb, true);
        b.call(ext_panic, &[x], TypeId::VOID, None, None);
        b.unreachable();
        b.finish();
    }

    let caller = mb.declare_function(
        "async_big_caller",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(caller);
        let mut acc = b.param(0);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let sp = { let s = b.create_slot(8, 8); b.addr_of_slot(s) };
        b.store(sp, acc, 8);
        let c1 = b.const_int(TypeId::I64, 1);
        for _ in 0..1850 {
            acc = b.add(acc, c1);
        }
        acc = b.call(imported, &[acc], TypeId::I64, None, None).unwrap();
        acc = b.call(unwrap_fn, &[acc], TypeId::I64, None, None).unwrap();
        b.call(sw_drop, &[sp], TypeId::VOID, None, None);
        b.ret(&[acc]);
        b.finish();
    }

    let mut m = mb.finish();
    m.defined_func_mut(sw_drop).unwrap().meta.linkage = Linkage::Internal;
    m.defined_func_mut(imported).unwrap().meta.linkage = Linkage::AvailableExternally;
    m.defined_func_mut(unwrap_fn).unwrap().meta.linkage = Linkage::Internal;
    verify_module(&m).unwrap();
    let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
    pipe.add_module_pass(InlinePass);
    pipe.run_module(&mut m, None).unwrap();
    verify_module(&m).unwrap();

    let cf = m.defined_func(caller).unwrap();
    let remaining: Vec<&str> = (0..cf.blocks.len())
        .flat_map(|bi| cf.block_insts(wz_ir::BlockId::from_usize(bi)))
        .filter_map(|iid| {
            let inst = cf.insts[iid.index()];
            if inst.op != Opcode::Call { return None; }
            match cf.aux_calls[inst.aux as usize].target {
                wz_ir::CallTarget::Direct(f) => m.func_name(f),
                _ => None,
            }
        })
        .collect();
    assert!(!remaining.contains(&"imported_inject_push"), "AvailableExternally helper must inline: {remaining:?}");
    assert!(!remaining.contains(&"panic_if_poisoned_like"), "unwrap helper must inline into >1800-inst caller: {remaining:?}");
    assert!(!remaining.contains(&"core::ptr::drop_glue<BufKind>"), "switch-entry drop_glue must inline: {remaining:?}");
}

/// A tiny direct-called internal non-`sret` wrapper (like `MaybeDone<receive>::poll`) must not
/// prematurely swallow a cold-heavy `sret` future (`framed_io::receive`) at `Tier::Default`;
/// leaving the wrapper tiny lets the outer `Tier::Hot` join loop inline both the wrapper and
/// the `sret` future via the hot `sret` exemption.
#[test]
fn tiny_internal_wrapper_defers_cold_heavy_sret_callee_to_hot_caller() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let ext_io = mb.declare_extern(
        "poll_duplex_read",
        wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
    );
    let ext_panic = mb.declare_extern(
        "core::panicking::panic_fmt",
        wz_ir::Signature::new(vec![TypeId::I64], vec![], CallingConv::C),
    );

    let mut sret_sig = wz_ir::Signature::new(
        vec![TypeId::PTR, TypeId::I64],
        vec![],
        CallingConv::Rust,
    );
    sret_sig.param_attrs = vec![wz_ir::ParamAttrs::SRET, wz_ir::ParamAttrs::PLAIN];
    let sret_poll = mb.declare_function_sig("framed_receive_sret_poll", sret_sig);
    {
        let mut b = mb.build_function(sret_poll);
        let (out_ptr, mut v) = (b.param(0), b.param(1));
        let [entry, p1, c1, p2, c2, p3, c3, done] = std::array::from_fn(|_| b.create_block());

        b.switch_to_block(entry);
        let c0 = b.const_int(TypeId::I64, 0);
        let one = b.const_int(TypeId::I64, 1);
        for _ in 0..75 {
            v = b.add(v, one);
        }
        v = b.call(ext_io, &[v], TypeId::I64, None, None).unwrap();
        let cond1 = b.icmp(ICmpPred::Eq, v, c0);
        b.branch(cond1, p1, c1);

        b.switch_to_block(c1);
        let cond2 = b.icmp(ICmpPred::Eq, v, one);
        b.branch(cond2, p2, c2);

        b.switch_to_block(c2);
        let two = b.const_int(TypeId::I64, 2);
        let cond3 = b.icmp(ICmpPred::Eq, v, two);
        b.branch(cond3, p3, c3);

        b.switch_to_block(c3);
        b.jump(done);

        for pb in [p1, p2, p3] {
            b.switch_to_block(pb);
            b.set_block_cold(pb, true);
            let mut pad = v;
            for _ in 0..85 {
                pad = b.add(pad, one);
            }
            b.call(ext_panic, &[pad], TypeId::VOID, None, None);
            b.unreachable();
        }

        b.switch_to_block(done);
        b.store(out_ptr, v, 8);
        b.ret(&[]);
        b.finish();
    }

    let wrapper = mb.declare_function(
        "maybe_done_receive_poll",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(wrapper);
        let x = b.param(0);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let slot = b.create_slot(24, 8);
        let out_ptr = b.addr_of_slot(slot);
        b.call(sret_poll, &[out_ptr, x], TypeId::VOID, None, None);
        let res = b.load(out_ptr, TypeId::I64, 8);
        b.ret(&[res]);
        b.finish();
    }

    let caller = mb.declare_function(
        "join_poll_loop",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut b = mb.build_function(caller);
        let n = b.param(0);
        let [entry, hdr, body, exit] = std::array::from_fn(|_| b.create_block());

        b.switch_to_block(entry);
        let z = b.const_int(TypeId::I64, 0);
        let one = b.const_int(TypeId::I64, 1);
        b.jump(hdr);

        b.switch_to_block(hdr);
        let (i_phi_inst, i_phi) = b.phi(TypeId::I64, &[(entry, z)]);
        let (acc_phi_inst, acc_phi) = b.phi(TypeId::I64, &[(entry, z)]);
        let cmp = b.icmp(ICmpPred::Slt, i_phi, n);
        b.branch(cmp, body, exit);

        b.switch_to_block(body);
        let next_acc = b.call(wrapper, &[acc_phi], TypeId::I64, None, None).unwrap();
        let next_i = b.add(i_phi, one);
        b.add_phi_incoming(i_phi_inst, body, next_i);
        b.add_phi_incoming(acc_phi_inst, body, next_acc);
        b.jump(hdr);

        b.switch_to_block(exit);
        b.ret(&[acc_phi]);
        b.finish();
    }

    let mut m = mb.finish();
    m.defined_func_mut(sret_poll).unwrap().meta.linkage = Linkage::Internal;
    m.defined_func_mut(wrapper).unwrap().meta.linkage = Linkage::Internal;
    verify_module(&m).unwrap();

    let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
    pipe.add_module_pass(InlinePass);
    pipe.run_module(&mut m, None).unwrap();
    verify_module(&m).unwrap();

    let cf = m.defined_func(caller).unwrap();
    let remaining: Vec<&str> = (0..cf.blocks.len())
        .flat_map(|bi| cf.block_insts(wz_ir::BlockId::from_usize(bi)))
        .filter_map(|iid| {
            let inst = cf.insts[iid.index()];
            if inst.op != Opcode::Call {
                return None;
            }
            match cf.aux_calls[inst.aux as usize].target {
                wz_ir::CallTarget::Direct(f) => m.func_name(f),
                _ => None,
            }
        })
        .collect();
    assert!(
        !remaining.contains(&"maybe_done_receive_poll")
            && !remaining.contains(&"framed_receive_sret_poll"),
        "hot join loop must inline both MaybeDone wrapper and its sret future: {remaining:?}"
    );
}

#[test]
fn inlines_zero_slot_hint_iterator_into_large_default_caller_with_local_slot() {
    // Mirrors `url::Parser::parse_path_start` (>420 non-cold insts at Tier::Default) calling
    // zero-slot single-loop `#[inline]` `url::parser::Input::next(&mut local_slot)`.
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let next_fn = mb.declare_function("input_next", vec![TypeId::PTR], vec![TypeId::I32], CallingConv::Win64);
    let caller = mb.declare_function("parse_path_start", vec![TypeId::PTR, TypeId::PTR], vec![TypeId::I32], CallingConv::Win64);
    {
        let mut b = mb.build_function(next_fn);
        let entry = b.create_block();
        let ret_none = b.create_block();
        let lp = b.create_block();
        let ret_some = b.create_block();
        b.switch_to_block(entry);
        let p = b.param(0);
        let c8 = b.const_int(TypeId::I64, 8);
        let end_p = b.ptr_offset(p, c8);
        let end = b.load(end_p, TypeId::PTR, 8);
        let cur0 = b.load(p, TypeId::PTR, 8);
        let empty = b.icmp(ICmpPred::Eq, cur0, end);
        b.branch(empty, ret_none, lp);
        b.switch_to_block(ret_none);
        let none_v = b.const_int(TypeId::I32, 0xFFFF_FFFF);
        b.ret(&[none_v]);
        b.switch_to_block(lp);
        let (cur_id, cur) = b.phi(TypeId::PTR, &[(entry, cur0)]);
        let ch = b.load(cur, TypeId::I8, 1);
        let c1 = b.const_int(TypeId::I64, 1);
        let nxt = b.ptr_offset(cur, c1);
        let mut acc = b.cast(Opcode::ZExt, ch, TypeId::I32);
        // Pad to ~45 insts (above the 32-inst small-default limit, well below 145).
        let k1 = b.const_int(TypeId::I32, 1);
        for _ in 0..38 {
            acc = b.binop(Opcode::Xor, InstFlags::NONE, acc, k1);
        }
        let ctab = b.const_int(TypeId::I32, 9);
        let is_tab = b.icmp(ICmpPred::Eq, acc, ctab);
        b.add_phi_incoming(cur_id, lp, nxt);
        b.branch(is_tab, lp, ret_some);
        b.switch_to_block(ret_some);
        b.store(p, nxt, 8);
        b.ret(&[acc]);
        b.finish();
    }
    {
        let mut b = mb.build_function(caller);
        let slot = b.create_slot(16, 8);
        let bb = b.create_block();
        b.switch_to_block(bb);
        let sp = b.addr_of_slot(slot);
        let c8 = b.const_int(TypeId::I64, 8);
        let sp8 = b.ptr_offset(sp, c8);
        b.store(sp, b.param(0), 8);
        b.store(sp8, b.param(1), 8);
        let mut v = b.call(next_fn, &[sp], TypeId::I32, None, None).unwrap();
        let one = b.const_int(TypeId::I32, 1);
        // Make caller > 500 non-cold insts (above `MAX_CALLER_TOTAL_INSTS_DEFAULT = 420`).
        for _ in 0..500 {
            v = b.add(v, one);
        }
        b.ret(&[v]);
        b.finish();
    }
    let mut m = mb.finish();
    m.defined_func_mut(next_fn).unwrap().meta.inline_hint = true;
    m.defined_func_mut(next_fn).unwrap().meta.linkage = Linkage::Internal;
    verify_module(&m).unwrap();

    let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
    pipe.add_module_pass(InlinePass);
    pipe.run_module(&mut m, None).unwrap();
    verify_module(&m).unwrap();

    let cf = m.defined_func(caller).unwrap();
    let has_call = (0..cf.blocks.len()).any(|bi| {
        cf.block_insts(wz_ir::BlockId::from_usize(bi))
            .any(|iid| cf.insts[iid.index()].op == Opcode::Call)
    });
    assert!(!has_call, "zero-slot #[inline] iterator must inline into >420-inst Tier::Default caller");
}
