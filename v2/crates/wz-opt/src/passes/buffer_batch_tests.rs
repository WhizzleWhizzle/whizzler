use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
use wz_target::TargetSpec;

use super::*;
use crate::fuzz::{diff_check_pass, diff_check_pipeline};
use crate::pipeline::OptPipeline;

fn test_target() -> TargetSpec {
    TargetSpec::parse("aarch64-apple-darwin").unwrap()
}

#[test]
fn hoists_chained_push_checks_and_batches_4_byte_writes_with_exact_parity() {
    let target = test_target();
    let mut mb = ModuleBuilder::new(target);

    // Cold grow stub: doubles capacity in `cap_slot` (simulated by bumping cap by 4).
    let grow = mb.declare_function(
        "vec_grow",
        vec![TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(grow);
        fb.func_mut().meta.no_inline = true;
        let cap_p = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let old = fb.load(cap_p, TypeId::I64, 8);
        let c4 = fb.const_int(TypeId::I64, 4);
        let new_c = fb.add(old, c4);
        fb.store(cap_p, new_c, 8);
        fb.ret(&[new_c]);
        fb.finish();
    }

    // `push_4_bytes(buf, len_ptr, cap_ptr)` pushes b'A', b'B', b'C', b'D' via 4 guarded pushes.
    let push4 = mb.declare_function(
        "push_4_bytes",
        vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(push4);
        let buf = fb.param(0);
        let len_p = fb.param(1);
        let cap_p = fb.param(2);
        fb.add_value_flags(buf, ValueFlags::NO_ALIAS);
        fb.add_value_flags(len_p, ValueFlags::NO_ALIAS);

        let bytes = *b"ABCD";
        let b_entry = fb.create_block();
        let mut checks = Vec::new();
        let mut fasts = Vec::new();
        let mut slows = Vec::new();
        for _ in 0..4 {
            checks.push(fb.create_block());
            fasts.push(fb.create_block());
            slows.push(fb.create_block());
        }
        let done = fb.create_block();

        fb.switch_to_block(b_entry);
        let len0 = fb.load(len_p, TypeId::I64, 8);
        let cap0 = fb.load(cap_p, TypeId::I64, 8);
        let one = fb.const_int(TypeId::I64, 1);
        let bconsts: Vec<ValueId> = bytes
            .iter()
            .map(|&b| fb.const_int(TypeId::I8, u128::from(b)))
            .collect();
        fb.jump(checks[0]);

        let mut cur_len = len0;
        for i in 0..4 {
            fb.switch_to_block(checks[i]);
            let need = fb.icmp(ICmpPred::Eq, cur_len, cap0);
            fb.branch(need, slows[i], fasts[i]);

            fb.switch_to_block(slows[i]);
            let _ = fb.call(grow, &[cap_p], TypeId::I64, None, None);
            let p_slow = fb.ptr_offset(buf, cur_len);
            fb.store(p_slow, bconsts[i], 1);
            let l_slow = fb.add(cur_len, one);
            fb.store(len_p, l_slow, 8);
            fb.ret(&[l_slow]);

            fb.switch_to_block(fasts[i]);
            let p_fast = fb.ptr_offset(buf, cur_len);
            fb.store(p_fast, bconsts[i], 1);
            let l_next = fb.add(cur_len, one);
            fb.store(len_p, l_next, 8);
            let next_target = if i + 1 < 4 { checks[i + 1] } else { done };
            fb.jump(next_target);
            cur_len = l_next;
        }

        fb.switch_to_block(done);
        let (phi_id, final_len) = fb.phi(TypeId::I64, &[(fasts[3], cur_len)]);
        let _ = phi_id;
        fb.ret(&[final_len]);
        fb.finish();
    }

    // Driver testing BOTH fast-path (`cap = 16`, `cap - len >= 4`) and fallback (`cap = 2`,
    // `cap - len < 4`, so push 2 triggers grow!).
    let driver = mb.declare_function(
        "drv",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(driver);
        let init_cap = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let buf_s = fb.create_slot(16, 8);
        let len_s = fb.create_slot(8, 8);
        let cap_s = fb.create_slot(8, 8);
        let bp = fb.addr_of_slot(buf_s);
        let lp = fb.addr_of_slot(len_s);
        let cp = fb.addr_of_slot(cap_s);
        let z = fb.const_int(TypeId::I64, 0);
        fb.store(bp, z, 8);
        fb.store(lp, z, 8);
        fb.store(cp, init_cap, 8);
        let rlen = fb.call(push4, &[bp, lp, cp], TypeId::I64, None, None).unwrap();
        let word = fb.load(bp, TypeId::I32, 4);
        let word64 = fb.cast(Opcode::ZExt, word, TypeId::I64);
        let sh = fb.const_int(TypeId::I64, 32);
        let shifted_len = fb.binop(Opcode::Shl, InstFlags::NONE, rlen, sh);
        let out = fb.binop(Opcode::Or, InstFlags::NONE, word64, shifted_len);
        fb.ret(&[out]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

    for cap in [0i64, 1, 2, 3, 4, 16] {
        let after = diff_check_pass(
            &module,
            &BufferAppendBatchPass,
            driver,
            &[InterpValue::i64(cap)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .unwrap();
        let pf = after.defined_func(push4).unwrap();
        let has_i32_store = (0..pf.blocks.len()).any(|bi| {
            pf.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = &pf.insts[iid.index()];
                inst.op == Opcode::Store
                    && pf
                        .inst_raw_operands(inst)
                        .get(1)
                        .and_then(|&v| pf.value_type(ValueId::new(v)))
                        == Some(TypeId::I32)
            })
        });
        assert!(
            has_i32_store,
            "expected 4 batched constant byte pushes to coalesce into a single I32 Store"
        );
    }
}

#[test]
fn rejects_i32_len_near_sign_bit_boundary() {
    let target = test_target();
    let mut mb = ModuleBuilder::new(target);

    let grow = mb.declare_function(
        "grow_i32",
        vec![TypeId::PTR],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(grow);
        fb.func_mut().meta.no_inline = true;
        let cap_p = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let c = fb.load(cap_p, TypeId::I32, 4);
        let four = fb.const_int(TypeId::I32, 4);
        let nc = fb.add(c, four);
        fb.store(cap_p, nc, 4);
        fb.ret(&[nc]);
        fb.finish();
    }

    let push2 = mb.declare_function(
        "push2_i32",
        vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(push2);
        let buf = fb.param(0);
        let len_p = fb.param(1);
        let cap_p = fb.param(2);
        fb.add_value_flags(buf, ValueFlags::NO_ALIAS);
        fb.add_value_flags(len_p, ValueFlags::NO_ALIAS);

        let b_entry = fb.create_block();
        let c0 = fb.create_block();
        let f0 = fb.create_block();
        let s0 = fb.create_block();
        let c1 = fb.create_block();
        let f1 = fb.create_block();
        let s1 = fb.create_block();
        let done = fb.create_block();

        fb.switch_to_block(b_entry);
        let len0 = fb.load(len_p, TypeId::I32, 4);
        let cap0 = fb.load(cap_p, TypeId::I32, 4);
        let one = fb.const_int(TypeId::I32, 1);
        let b0 = fb.const_int(TypeId::I8, u128::from(b'A'));
        let b1 = fb.const_int(TypeId::I8, u128::from(b'B'));
        fb.jump(c0);

        fb.switch_to_block(c0);
        let need0 = fb.icmp(ICmpPred::Eq, len0, cap0);
        fb.branch(need0, s0, f0);

        fb.switch_to_block(s0);
        let _ = fb.call(grow, &[cap_p], TypeId::I32, None, None);
        let p_s0 = fb.ptr_offset(buf, len0);
        fb.store(p_s0, b0, 1);
        let l_s0 = fb.add(len0, one);
        fb.store(len_p, l_s0, 4);
        fb.ret(&[l_s0]);

        fb.switch_to_block(f0);
        let p_f0 = fb.ptr_offset(buf, len0);
        fb.store(p_f0, b0, 1);
        let len1 = fb.add(len0, one);
        fb.store(len_p, len1, 4);
        fb.jump(c1);

        fb.switch_to_block(c1);
        let need1 = fb.icmp(ICmpPred::Eq, len1, cap0);
        fb.branch(need1, s1, f1);

        fb.switch_to_block(s1);
        let _ = fb.call(grow, &[cap_p], TypeId::I32, None, None);
        let p_s1 = fb.ptr_offset(buf, len1);
        fb.store(p_s1, b1, 1);
        let l_s1 = fb.add(len1, one);
        fb.store(len_p, l_s1, 4);
        fb.ret(&[l_s1]);

        fb.switch_to_block(f1);
        let p_f1 = fb.ptr_offset(buf, len1);
        fb.store(p_f1, b1, 1);
        let len2 = fb.add(len1, one);
        fb.store(len_p, len2, 4);
        fb.jump(done);

        fb.switch_to_block(done);
        let (_phi, flen) = fb.phi(TypeId::I32, &[(f1, len2)]);
        fb.ret(&[flen]);
        fb.finish();
    }

    let mut module = mb.finish();
    verify_module(&module).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
    let mut cache = FunctionAnalysisCache::new();
    let pf = module.defined_func_mut(push2).unwrap();
    let pres = BufferAppendBatchPass
        .run(pf, None, &cfg, &mut cache)
        .unwrap();
    assert_eq!(
        pres,
        PreservedAnalyses::ALL,
        "BufferAppendBatchPass must reject I32 length chains (e.g. len0 = 0x7FFF_FFFF)"
    );
    verify_module(&module).unwrap();
}

#[test]
fn hoists_invoke_trampoline_raw_vec_hex_push_pair_with_cross_stage_rodata() {
    // Matches `codec::hex`'s exact CFG: 2 `Vec::push` stages guarded by `Invoke RawVec::grow_one`
    // through single-pred empty jump trampolines, with stage-1's `.rodata` nibble lookup defined
    // inside stage-0's fast block and a trailing loop backedge branch after stage-1's len commit.
    let target = test_target();
    let mut mb = ModuleBuilder::new(target);
    let hex_tbl = mb.add_data("HEX_DIGITS", 1, DataSection::Rodata, b"0123456789abcdef".to_vec());

    let grow_one = mb.declare_function(
        "alloc::raw_vec::RawVec::grow_one",
        vec![TypeId::PTR],
        vec![],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(grow_one);
        fb.func_mut().meta.no_inline = true;
        let vec_p = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let old = fb.load(vec_p, TypeId::I64, 8);
        let c4 = fb.const_int(TypeId::I64, 4);
        let nc = fb.add(old, c4);
        fb.store(vec_p, nc, 8);
        fb.ret(&[]);
        fb.finish();
    }

    let personality = mb.declare_extern(
        "rust_eh_personality",
        wz_ir::Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let hex_loop = mb.declare_function(
        "hex_encode_pair",
        vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(hex_loop);
        fb.func_mut().meta.personality = Some(personality);
        let vec_hdr = fb.param(0); // { cap: i64, ptr: ptr, len: i64 }
        let src = fb.param(1);
        let n = fb.param(2);

        let b_entry = fb.create_block();
        let b_hdr = fb.create_block();
        let b_fast0_tramp = fb.create_block();
        let b_slow0 = fb.create_block();
        let b_slow0_tramp = fb.create_block();
        let b_fast0 = fb.create_block();
        let b_fast1_tramp = fb.create_block();
        let b_slow1 = fb.create_block();
        let b_slow1_tramp = fb.create_block();
        let b_fast1 = fb.create_block();
        let b_done = fb.create_block();
        let b_unwind = fb.create_block();

        fb.switch_to_block(b_entry);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c2 = fb.const_int(TypeId::I64, 2);
        let c8 = fb.const_int(TypeId::I64, 8);
        let c16 = fb.const_int(TypeId::I64, 16);
        let c4_i8 = fb.const_int(TypeId::I8, 4);
        let c15_i8 = fb.const_int(TypeId::I8, 15);
        let tbl_ptr = fb.addr_of_data(hex_tbl);
        let ptr_field = fb.ptr_offset(vec_hdr, c8);
        let len_field = fb.ptr_offset(vec_hdr, c16);
        fb.jump(b_hdr);

        fb.switch_to_block(b_hdr);
        let (idx_phi_id, idx) = fb.phi(TypeId::I64, &[(b_entry, c0)]);
        let src_p = fb.ptr_offset(src, idx);
        let byte = fb.load(src_p, TypeId::I8, 1);
        let hi_nib = fb.binop(Opcode::LShr, InstFlags::NONE, byte, c4_i8);
        let hi_idx = fb.cast(Opcode::ZExt, hi_nib, TypeId::I64);
        let hi_p = fb.ptr_offset(tbl_ptr, hi_idx);
        let hi_ch = fb.load(hi_p, TypeId::I8, 1);
        let len0 = fb.load(len_field, TypeId::I64, 8);
        let cap0 = fb.load(vec_hdr, TypeId::I64, 8);
        let need0 = fb.icmp(ICmpPred::Eq, len0, cap0);
        fb.branch(need0, b_slow0, b_fast0_tramp);

        fb.switch_to_block(b_fast0_tramp);
        fb.jump(b_fast0);

        fb.switch_to_block(b_slow0);
        let _ = fb.invoke(grow_one, &[vec_hdr], TypeId::VOID, b_slow0_tramp, b_unwind, None, None);

        fb.switch_to_block(b_slow0_tramp);
        fb.jump(b_fast0);

        fb.switch_to_block(b_fast0);
        let buf0 = fb.load(ptr_field, TypeId::PTR, 8);
        let dst0 = fb.ptr_offset(buf0, len0);
        fb.store(dst0, hi_ch, 1);
        let len1 = fb.add(len0, c1);
        fb.store(len_field, len1, 8);
        // Compute stage-1 byte (`lo_ch`) inside stage-0's fast block just like `codec::hex`.
        let lo_nib = fb.binop(Opcode::And, InstFlags::NONE, byte, c15_i8);
        let lo_idx = fb.cast(Opcode::ZExt, lo_nib, TypeId::I64);
        let lo_p = fb.ptr_offset(tbl_ptr, lo_idx);
        let lo_ch = fb.load(lo_p, TypeId::I8, 1);
        let cap1 = fb.load(vec_hdr, TypeId::I64, 8);
        let need1 = fb.icmp(ICmpPred::Eq, len1, cap1);
        fb.branch(need1, b_slow1, b_fast1_tramp);

        fb.switch_to_block(b_fast1_tramp);
        fb.jump(b_fast1);

        fb.switch_to_block(b_slow1);
        let _ = fb.invoke(grow_one, &[vec_hdr], TypeId::VOID, b_slow1_tramp, b_unwind, None, None);

        fb.switch_to_block(b_slow1_tramp);
        fb.jump(b_fast1);

        fb.switch_to_block(b_fast1);
        let buf1 = fb.load(ptr_field, TypeId::PTR, 8);
        let len0_p1 = fb.add(len0, c1);
        let dst1 = fb.ptr_offset(buf1, len0_p1);
        fb.store(dst1, lo_ch, 1);
        let len2 = fb.add(len0, c2);
        fb.store(len_field, len2, 8);
        let idx_next = fb.add(idx, c1);
        fb.add_phi_incoming(idx_phi_id, b_fast1, idx_next);
        let done_cmp = fb.icmp(ICmpPred::Eq, idx_next, n);
        fb.branch(done_cmp, b_done, b_hdr);

        fb.switch_to_block(b_done);
        let fin_len = fb.load(len_field, TypeId::I64, 8);
        fb.ret(&[fin_len]);

        fb.switch_to_block(b_unwind);
        let (_, lp) = fb.landingpad(TypeId::PTR, personality, true, vec![]);
        fb.resume(lp);
        fb.finish();
    }

    let drv = mb.declare_function(
        "drv_hex",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(drv);
        let init_cap = fb.param(0);
        let b0 = fb.create_block();
        fb.switch_to_block(b0);
        let hdr_s = fb.create_slot(24, 8);
        let buf_s = fb.create_slot(16, 8);
        let src_s = fb.create_slot(8, 8);
        let hp = fb.addr_of_slot(hdr_s);
        let bp = fb.addr_of_slot(buf_s);
        let sp = fb.addr_of_slot(src_s);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c4 = fb.const_int(TypeId::I64, 4);
        let c8 = fb.const_int(TypeId::I64, 8);
        let c16 = fb.const_int(TypeId::I64, 16);
        let input = fb.const_int(TypeId::I64, 0x0000_0000_de_ad_be_ef);
        fb.store(sp, input, 8);
        fb.store(bp, c0, 8);
        fb.store(hp, init_cap, 8);
        let hp8 = fb.ptr_offset(hp, c8);
        fb.store(hp8, bp, 8);
        let hp16 = fb.ptr_offset(hp, c16);
        fb.store(hp16, c0, 8);
        let len_out = fb
            .call(hex_loop, &[hp, sp, c4], TypeId::I64, None, None)
            .unwrap();
        let bytes64 = fb.load(bp, TypeId::I64, 8);
        let res = fb.binop(Opcode::Xor, InstFlags::NONE, bytes64, len_out);
        fb.ret(&[res]);
        fb.finish();
    }

    let module = mb.finish();
    verify_module(&module).unwrap();
    let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

    let mut pipe = OptPipeline::empty(cfg);
    pipe.add_function_pass(BufferAppendBatchPass);
    for cap in [0i64, 1, 2, 3, 8] {
        let after = diff_check_pipeline(
            &module,
            &pipe,
            drv,
            &[InterpValue::i64(cap)],
            InterpConfig::default(),
        )
        .unwrap();
        let hf = after.defined_func(hex_loop).unwrap();
        // Hoisting creates `batch_fast_bb` with a single `Add(len0, 2)` with `NUW` flag.
        let has_batched_add = (0..hf.blocks.len()).any(|bi| {
            hf.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = &hf.insts[iid.index()];
                inst.op == Opcode::Add
                    && inst.flags.contains(InstFlags::NUW)
                    && hf
                        .inst_raw_operands(inst)
                        .get(1)
                        .and_then(|&w| const_int_of(hf, ValueId::new(w)))
                        .is_some_and(|(c, _)| c == 2)
            })
        });
        assert!(
            has_batched_add,
            "expected BufferAppendBatchPass to hoist 2-stage Invoke+trampoline hex push loop"
        );
    }
}
