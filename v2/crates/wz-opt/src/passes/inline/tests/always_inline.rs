use super::*;

#[test]
fn a_large_caller_still_inlines_every_always_inline_callee() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let effect = mb.declare_extern(
        "effect",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
    );
    let mut meta = FunctionMeta::new(target.features);
    meta.always_inline = true;
    let helper = mb.declare_function_with_meta(
        "helper",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        meta,
    );
    {
        let mut fb = mb.build_function(helper);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let mut value = fb.param(0);
        let one = fb.const_int(TypeId::I64, 1);
        for _ in 0..40 {
            value = fb.add(value, one);
        }
        let value = fb.call(effect, &[value], TypeId::I64, None, None).unwrap();
        fb.ret(&[value]);
        fb.finish();
    }
    let dispatch = mb.declare_function(
        "dispatch",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(dispatch);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let mut value = fb.param(0);
        for _ in 0..200 {
            value = fb.call(helper, &[value], TypeId::I64, None, None).unwrap();
        }
        fb.ret(&[value]);
        fb.finish();
    }

    let mut module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    InlinePass.run(&mut module, &cfg, &mut AnalysisCache::new(), None).unwrap();

    let caller = module.defined_func(dispatch).unwrap();
    let left = caller
        .aux_calls
        .iter()
        .enumerate()
        .filter(|(_, call)| matches!(call.target, CallTarget::Direct(id) if id == helper))
        .filter(|(aux, _)| {
            caller.blocks.iter().enumerate().any(|(block, _)| {
                caller.block_insts(BlockId::from_usize(block)).any(|id| {
                    let inst = &caller.insts[id.index()];
                    inst.op == Opcode::Call && inst.aux as usize == *aux
                })
            })
        })
        .count();
    assert_eq!(left, 0, "every always-inline call must be inlined");
}

#[test]
fn inline_wave12a_non_cold_gating_always_inline_cold_and_rec_loop_guard() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut mb = ModuleBuilder::new(target);

    let dealloc = mb.declare_extern(
        "__rust_dealloc",
        Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::C,
        ),
    );

    // 1. Non-tiny `always_inline` callee (35 insts) must NOT inline at `Tier::Cold`.
    let mut ai_big_meta = FunctionMeta::new(target.features);
    ai_big_meta.always_inline = true;
    let ai_big = mb.declare_function_with_meta(
        "parse_escape_always_inline_35",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        ai_big_meta,
    );
    {
        let mut fb = mb.build_function(ai_big);
        let mut acc = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let one = fb.const_int(TypeId::I64, 1);
        for _ in 0..35 {
            acc = fb.add(acc, one);
        }
        fb.ret(&[acc]);
        fb.finish();
    }

    // 2. Looping single-caller internal callee with call + 80 body insts (BTreeMap-like)
    //    must NOT get recursive single-caller bonus.
    let visit_entry = mb.declare_extern(
        "btree_visit_entry",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
    );
    let mut btree_meta = FunctionMeta::new(target.features);
    btree_meta.linkage = Linkage::Internal;
    let btree_loop = mb.declare_function_with_meta(
        "btreemap_like_loop_internal",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        btree_meta,
    );
    {
        let mut fb = mb.build_function(btree_loop);
        let n = fb.param(0);
        let ph = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(ph);
        let z = fb.const_zero(TypeId::I64);
        let one = fb.const_int(TypeId::I64, 1);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (ip, i) = fb.phi(TypeId::I64, &[(ph, z)]);
        let (ap, acc) = fb.phi(TypeId::I64, &[(ph, z)]);
        let more = fb.icmp(wz_ir::ICmpPred::Ult, i, n);
        fb.branch(more, body, exit);
        fb.switch_to_block(body);
        let mut v = fb.call(visit_entry, &[acc], TypeId::I64, None, None).unwrap();
        for _ in 0..80 {
            v = fb.add(v, one);
        }
        let ni = fb.add(i, one);
        fb.add_phi_incoming(ip, body, ni);
        fb.add_phi_incoming(ap, body, v);
        fb.jump(hdr);
        fb.switch_to_block(exit);
        fb.ret(&[acc]);
        fb.finish();
    }

    let rec_caller = mb.declare_function(
        "value_ser_rec_with_cold_and_btree",
        vec![TypeId::I64, TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(rec_caller);
        let n = fb.param(0);
        let flag = fb.param(1);
        let entry = fb.create_block();
        let cold_bb = fb.create_block();
        let base_bb = fb.create_block();
        let rec_bb = fb.create_block();
        fb.set_block_cold(cold_bb, true);
        fb.switch_to_block(entry);
        let z = fb.const_zero(TypeId::I64);
        let one = fb.const_int(TypeId::I64, 1);
        fb.branch(flag, cold_bb, base_bb);
        fb.switch_to_block(cold_bb);
        let cr = fb.call(ai_big, &[n], TypeId::I64, None, None).unwrap();
        fb.ret(&[cr]);
        fb.switch_to_block(base_bb);
        let is_z = fb.icmp(wz_ir::ICmpPred::Eq, n, z);
        fb.branch(is_z, rec_bb, cold_bb);
        fb.switch_to_block(rec_bb);
        let b = fb.call(btree_loop, &[n], TypeId::I64, None, None).unwrap();
        let nm1 = fb.sub(b, one);
        let rr = fb.call(rec_caller, &[nm1, flag], TypeId::I64, None, None).unwrap();
        fb.ret(&[rr]);
        fb.finish();
    }

    // 3. Single-caller `Tier::Default` verification helper (420 non-cold insts in 700-non-cold caller).
    let mut ver_meta = FunctionMeta::new(target.features);
    ver_meta.linkage = Linkage::Internal;
    let verify_helper = mb.declare_function_with_meta(
        "nfa_verify_single_caller_420",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        ver_meta,
    );
    {
        let mut fb = mb.build_function(verify_helper);
        let mut acc = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let one = fb.const_int(TypeId::I64, 1);
        for _ in 0..420 {
            acc = fb.add(acc, one);
        }
        fb.ret(&[acc]);
        fb.finish();
    }

    // Also test a `hot_drop_followup` caller with NO local `Alloc`/`AllocZeroed`.
    let drop_callee = mb.declare_function(
        "core::ptr::drop_in_place<NoAllocVec>",
        vec![TypeId::PTR],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(drop_callee);
        let p = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let sz = fb.const_int(TypeId::I64, 8);
        let al = fb.const_int(TypeId::I64, 8);
        let mut acc = sz;
        for _ in 0..20 {
            acc = fb.add(acc, al);
        }
        fb.call(dealloc, &[p, acc, al], TypeId::VOID, None, None);
        fb.ret(&[]);
        fb.finish();
    }

    let slim_caller = mb.declare_function(
        "slim_neon_like_caller_700",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(slim_caller);
        let mut acc = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let one = fb.const_int(TypeId::I64, 1);
        for _ in 0..700 {
            acc = fb.add(acc, one);
        }
        let r = fb
            .call(verify_helper, &[acc], TypeId::I64, None, None)
            .unwrap();
        fb.ret(&[r]);
        fb.finish();
    }

    // Caller with 1000 cold insts (ignored in `caller_non_cold_insts`) + small helper.
    let mut small_meta = FunctionMeta::new(target.features);
    small_meta.inline_hint = true;
    let small_helper = mb.declare_function_with_meta(
        "small_default_helper_20",
        Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        small_meta,
    );
    {
        let mut fb = mb.build_function(small_helper);
        let mut acc = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let one = fb.const_int(TypeId::I64, 1);
        for _ in 0..20 {
            acc = fb.add(acc, one);
        }
        fb.ret(&[acc]);
        fb.finish();
    }

    let cold_heavy_caller = mb.declare_function(
        "twitter_user_deser_cold_heavy",
        vec![TypeId::I64, TypeId::I1],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(cold_heavy_caller);
        let x = fb.param(0);
        let flag = fb.param(1);
        let b0 = fb.create_block();
        let cold_err = fb.create_block();
        let ok_bb = fb.create_block();
        fb.set_block_cold(cold_err, true);
        fb.switch_to_block(b0);
        let one = fb.const_int(TypeId::I64, 1);
        fb.branch(flag, cold_err, ok_bb);
        fb.switch_to_block(cold_err);
        let mut ce = x;
        for _ in 0..1000 {
            ce = fb.add(ce, one);
        }
        fb.ret(&[ce]);
        fb.switch_to_block(ok_bb);
        let r = fb
            .call(small_helper, &[x], TypeId::I64, None, None)
            .unwrap();
        fb.ret(&[r]);
        fb.finish();
    }

    // 4. `hot_drop_followup` must NOT fire when caller lacks any local `Alloc`/`AllocZeroed`.
    //    Pack `no_alloc_hot_caller` to 1583 insts (<= 1600) via a wrapper calling a 24-inst
    //    `drop_callee` (1583 + 24 > 1600), verifying `drop_callee` stays outlined.
    let mut big_wrap_meta = FunctionMeta::new(target.features);
    big_wrap_meta.always_inline = true;
    let big_no_alloc_wrap = mb.declare_function_with_meta(
        "no_alloc_wrapper_1580",
        Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        big_wrap_meta,
    );
    {
        let mut fb = mb.build_function(big_no_alloc_wrap);
        let p = fb.param(0);
        let mut acc = fb.param(1);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let one = fb.const_int(TypeId::I64, 1);
        for _ in 0..1580 {
            acc = fb.add(acc, one);
        }
        fb.call(drop_callee, &[p], TypeId::VOID, None, None);
        fb.ret(&[acc]);
        fb.finish();
    }
    let no_alloc_hot_caller = mb.declare_function(
        "reverse_suffix_no_alloc_hot",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(no_alloc_hot_caller);
        let p = fb.param(0);
        let n = fb.param(1);
        let ph = fb.create_block();
        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(ph);
        let z = fb.const_zero(TypeId::I64);
        let one = fb.const_int(TypeId::I64, 1);
        fb.jump(hdr);
        fb.switch_to_block(hdr);
        let (ip, i) = fb.phi(TypeId::I64, &[(ph, z)]);
        let (ap, acc) = fb.phi(TypeId::I64, &[(ph, z)]);
        let more = fb.icmp(wz_ir::ICmpPred::Ult, i, n);
        fb.branch(more, body, exit);
        fb.switch_to_block(body);
        let v = fb
            .call(big_no_alloc_wrap, &[p, acc], TypeId::I64, None, None)
            .unwrap();
        let ni = fb.add(i, one);
        fb.add_phi_incoming(ip, body, ni);
        fb.add_phi_incoming(ap, body, v);
        fb.jump(hdr);
        fb.switch_to_block(exit);
        fb.ret(&[acc]);
        fb.finish();
    }

    let mut module = mb.finish();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut cache = AnalysisCache::new();
    InlinePass.run(&mut module, &cfg, &mut cache, None).unwrap();
    verify_module(&module).unwrap();

    let count_calls = |caller_fid: FuncId, target_fid: FuncId| -> usize {
        let cf = module.defined_func(caller_fid).unwrap();
        (0..cf.blocks.len())
            .flat_map(|bi| cf.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| {
                let inst = cf.insts[iid.index()];
                inst.op == Opcode::Call
                    && matches!(
                        cf.aux_calls[inst.aux as usize].target,
                        CallTarget::Direct(cid) if cid == target_fid
                    )
            })
            .count()
    };
    assert_eq!(
        count_calls(rec_caller, ai_big),
        1,
        "non-tiny (>30 inst) always_inline callee must be blocked at Tier::Cold"
    );
    assert_eq!(
        count_calls(rec_caller, btree_loop),
        1,
        "looping single-caller internal callee must stay outlined in recursive caller"
    );
    assert_eq!(
        count_calls(slim_caller, verify_helper),
        0,
        "single-caller Tier::Default verification helper (<=450 non-cold in <=900 caller) must inline"
    );
    assert_eq!(
        count_calls(cold_heavy_caller, small_helper),
        0,
        "cold error blocks must not count toward caller_non_cold_insts cap"
    );
    assert_eq!(
        count_calls(no_alloc_hot_caller, drop_callee),
        1,
        "hot_drop_followup must NOT fire when caller has no local Alloc/AllocZeroed"
    );
}
