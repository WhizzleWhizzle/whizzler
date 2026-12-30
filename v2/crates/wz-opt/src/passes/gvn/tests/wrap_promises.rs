use super::*;

#[test]
fn gvn_sret_narrow_const_memset_lifetime_and_readonly_asm_forwarding() {
    use wz_ir::{AsmData, AsmOptions, ParamAttrs, Signature};

    let target = wz_target::TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

    // 1. Positive: sret zero store -> I64 + narrow I8/I32 loads across unrelated Lifetime
    //    markers and a readonly (non-pure_asm) InlineAsm all forward to 0.
    {
        let mut mb = ModuleBuilder::new(target);
        let sig = Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust)
            .with_param_attrs(vec![ParamAttrs::SRET]);
        let fid = mb.declare_function_with_meta(
            "sret_zero_fwd",
            sig,
            wz_ir::FunctionMeta::new(target.features),
        );
        let caller = mb.declare_function(
            "sret_zero_caller",
            vec![],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let out = fb.param(0);
            let other_slot = fb.create_slot(8, 8);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let z64 = fb.const_zero(TypeId::I64);
            let off4 = fb.const_int(TypeId::I64, 4);
            fb.store(out, z64, 8);
            fb.lifetime_start(other_slot);
            fb.lifetime_end(other_slot);
            let ro_asm = AsmData {
                template: "nop".to_string(),
                operands: vec![],
                clobbers: vec!["cc".to_string()],
                options: AsmOptions {
                    readonly: true,
                    ..AsmOptions::default()
                },
            };
            let _ = fb.inline_asm(ro_asm, TypeId::VOID);
            let l64 = fb.load(out, TypeId::I64, 8);
            let l8 = fb.load(out, TypeId::I8, 1);
            let p4 = fb.ptr_offset(out, off4);
            let l32 = fb.load(p4, TypeId::I32, 4);
            let l8_64 = fb.cast(Opcode::ZExt, l8, TypeId::I64);
            let l32_64 = fb.cast(Opcode::ZExt, l32, TypeId::I64);
            let s1 = fb.add(l64, l8_64);
            let s2 = fb.add(s1, l32_64);
            fb.ret(&[s2]);
            fb.finish();
        }
        {
            let mut fb = mb.build_function(caller);
            let s = fb.create_slot(8, 8);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let p = fb.addr_of_slot(s);
            let r = fb.call(fid, &[p], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let mut m = mb.finish();
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
        pipe.add_function_pass(GvnPass);
        pipe.run_module(&mut m, None).unwrap();
        wz_ir::verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let loads = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(loads, 0, "all sret zero/narrow loads must forward across unrelated lifetime + readonly asm");
        // `wz_ir::Interpreter` returns `Err(UnsupportedInlineAsm)` on `InlineAsm`,
        // so soundness is checked via `verify_module` + IR assertions above (non-asm
        // forwarding subtests below run differential checks under `Interpreter`).
        let _ = caller;
    }

    // 2. Positive: little-endian narrow load from ConstInt store & Memset(0xff, 8) & 2-pred merge.
    {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "le_const_and_memset_fwd",
            vec![TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let bb_merge;
        {
            let mut fb = mb.build_function(fid);
            let flag = fb.param(0);
            let slot_a = fb.create_slot(8, 8);
            let slot_b = fb.create_slot(8, 8);
            let slot_c = fb.create_slot(8, 8);
            let bb0 = fb.create_block();
            let bb_t = fb.create_block();
            let bb_f = fb.create_block();
            bb_merge = fb.create_block();

            fb.switch_to_block(bb0);
            let pa = fb.addr_of_slot(slot_a);
            let pb = fb.addr_of_slot(slot_b);
            let pc = fb.addr_of_slot(slot_c);
            let off1 = fb.const_int(TypeId::I64, 1);
            let c_magic = fb.const_int(TypeId::I64, 0x0102_0304_0506_0708);
            fb.store(pa, c_magic, 8);
            let pa1 = fb.ptr_offset(pa, off1);
            let b1 = fb.load(pa1, TypeId::I8, 1);
            let b1_64 = fb.cast(Opcode::ZExt, b1, TypeId::I64);
            let cff = fb.const_int(TypeId::I8, 0xff);
            let c8 = fb.const_int(TypeId::I64, 8);
            fb.memset(pb, cff, c8, 8, false);
            let m8 = fb.load(pb, TypeId::I8, 1);
            let m8_64 = fb.cast(Opcode::ZExt, m8, TypeId::I64);
            let sum0 = fb.add(b1_64, m8_64);
            fb.branch(flag, bb_t, bb_f);

            fb.switch_to_block(bb_t);
            let z_t = fb.const_zero(TypeId::I64);
            fb.store(pc, z_t, 8);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_f);
            let zb = fb.const_zero(TypeId::I8);
            fb.memset(pc, zb, c8, 8, false);
            fb.jump(bb_merge);

            fb.switch_to_block(bb_merge);
            let mc = fb.load(pc, TypeId::I64, 8);
            let out = fb.add(sum0, mc);
            fb.ret(&[out]);
            fb.finish();
        }
        let mut m = mb.finish();
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
        pipe.add_function_pass(GvnPass);
        pipe.run_module(&mut m, None).unwrap();
        wz_ir::verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let total_loads: usize = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(total_loads, 0, "LE sub-slice, memset(0xff), and merged zero loads must all forward");
        for flag in [true, false] {
            let res = wz_ir::Interpreter::new(&m, wz_ir::InterpConfig::default())
                .run(fid, &[wz_ir::InterpValue::bool_val(flag)])
                .unwrap();
            assert_eq!(
                res.status,
                wz_ir::InterpStatus::Returned(vec![wz_ir::InterpValue::i64(0x07 + 0xff)]),
                "unexpected value for flag={flag}"
            );
        }
    }

    // 3. Negative: aliasing partial Store, matching LifetimeEnd, and writable InlineAsm
    //    must each block forwarding.
    {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "neg_forwarding_blockers",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let out = fb.param(0);
            let slot = fb.create_slot(8, 8);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let z64 = fb.const_zero(TypeId::I64);
            let off2 = fb.const_int(TypeId::I64, 2);
            let c5 = fb.const_int(TypeId::I8, 5);
            fb.store(out, z64, 8);
            let o2 = fb.ptr_offset(out, off2);
            fb.store(o2, c5, 1);
            let l_alias = fb.load(out, TypeId::I64, 8);

            let sp = fb.addr_of_slot(slot);
            fb.store(sp, z64, 8);
            fb.lifetime_end(slot);
            let l_life = fb.load(sp, TypeId::I64, 8);

            fb.store(out, z64, 8);
            let rw_asm = AsmData {
                template: "nop".to_string(),
                operands: vec![],
                clobbers: vec![],
                options: AsmOptions::default(),
            };
            let _ = fb.inline_asm(rw_asm, TypeId::VOID);
            let l_asm = fb.load(out, TypeId::I64, 8);

            let s1 = fb.add(l_alias, l_life);
            let s2 = fb.add(s1, l_asm);
            fb.ret(&[s2]);
            fb.finish();
        }
        let mut m = mb.finish();
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
        pipe.add_function_pass(GvnPass);
        pipe.run_module(&mut m, None).unwrap();
        wz_ir::verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let loads = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(loads, 3, "partial aliasing store, matching LifetimeEnd, and rw InlineAsm must block forwarding");
    }

    // 4. Negative: negative relative offset (d_load.const_off < d_store.const_off) must NOT
    //    underflow/wrap and forward from a store at a higher offset.
    {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "neg_negative_rel_offset",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let out = fb.param(0);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let off8 = fb.const_int(TypeId::I64, 8);
            let p8 = fb.ptr_offset(out, off8);
            let c_magic = fb.const_int(TypeId::I64, 0x1122_3344_5566_7788);
            fb.store(p8, c_magic, 8);
            let b0 = fb.load(out, TypeId::I8, 1);
            let res = fb.cast(Opcode::ZExt, b0, TypeId::I64);
            fb.ret(&[res]);
            fb.finish();
        }
        let mut m = mb.finish();
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(GvnPass);
        pipe.run_module(&mut m, None).unwrap();
        wz_ir::verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let loads = f
            .block_insts(BlockId::new(0))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Load)
            .count();
        assert_eq!(loads, 1, "load before stored offset must NOT wrap-forward");
    }
}

#[test]
fn gvn_merges_operations_that_differ_in_wrap_promises_and_keeps_the_shared_ones() {
    for (op, first, second, merged) in [
        ("shl", ".nuw", ".wrap", ".wrap"),
        ("shl", ".wrap", ".nuw", ".wrap"),
        ("mul", ".nsw.nuw", ".nuw", ".nuw"),
        ("add", ".nsw", ".nuw", ".wrap"),
        ("sub", ".nsw", ".nsw", ".nsw"),
        ("lshr", ".exact", "", ""),
        ("lshr", ".exact", ".exact", ".exact"),
    ] {
        let text = text_after_gvn(
            &format!(
                "func @twins(%x: i64) -> [i64, i64] {{
bb0:
  %c: i64 = const.i64 3
  %a: i64 = {op}{first} %x, %c
  %b: i64 = {op}{second} %x, %c
  ret %a, %b
}}"
            ),
            &[InterpValue::int(8, 64)],
        );
        assert_eq!(text.matches(&format!(" = {op}")).count(), 1, "{text}");
        assert!(text.contains(&format!(" = {op}{merged} ")), "{first} {second}\n{text}");
    }
}

#[test]
fn gvn_forwards_a_load_across_relaxed_atomics_that_cannot_write_it() {
    for (between, loads) in [
        ("%t: i64 = atomic_load.relaxed %q, align 8", 1),
        ("atomic_store.relaxed %q, %x, align 8", 1),
        ("atomic_store.relaxed %p, %x, align 8", 2),
        ("atomic_store.relaxed %u, %x, align 8", 2),
        ("%t: i64 = atomic_load.acquire %q, align 8", 2),
        ("%t: i64 = atomic_load.seq_cst %q, align 8", 2),
        ("atomic_store.release %q, %x, align 8", 2),
        ("fence.acquire", 2),
    ] {
        let source = format!(
            "func @around(%u: ptr, %v: ptr, %x: i64) -> [i64, i64] {{
bb0:
  %o: i64 = const.i64 64
  %p: ptr = ptr_offset %v, %o
  %n: i64 = const.i64 72
  %q: ptr = ptr_offset %v, %n
  %a: i64 = load %p, align 8
  {between}
  %b: i64 = load %p, align 8
  ret %a, %b
}}"
        );
        let module =
            wz_ir::parse_module(&format!("target = \"aarch64-apple-darwin\"\n{source}")).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, module.target);
        let id = FuncId::new(0);
        let mut func = module.defined_func(id).unwrap().clone();
        GvnPass.run(&mut func, None, &cfg, &mut FunctionAnalysisCache::new()).unwrap();
        let kept = (0..func.blocks.len())
            .flat_map(|b| func.block_insts(BlockId::from_usize(b)))
            .filter(|i| func.insts[i.index()].op == Opcode::Load)
            .count();
        assert_eq!(kept, loads, "{between}");
    }
}
