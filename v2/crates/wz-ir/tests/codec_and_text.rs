//! `WZIR` v1 binary codec determinism, bit-flip / truncation / anti-OOM fuzz hardening,
//! and lossless binary + textual round-trip across ALL opcode families and metadata.

use wz_ir::*;

fn build_kitchen_sink_module(target: TargetSpec) -> Module {
    let mut mb = ModuleBuilder::new(target);

    // Global asm
    mb.add_global_asm(".globl __wz_marker\n__wz_marker:");

    // Data objects (rodata + writable data + bss + reloc)
    let ro = mb.add_data(
        "ro_msg",
        4,
        DataSection::Rodata,
        b"Hello, Whizzler v2!\0".to_vec(),
    );
    let rw = mb.add_data("rw_buf", 8, DataSection::Data, vec![0u8; 16]);
    let _bss = mb.add_data("zero_bss", 16, DataSection::Bss, vec![0u8; 32]);

    // Extern declarations
    let pers_id = mb.declare_extern(
        "rust_eh_personality",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let variadic_sig = Signature {
        variadic: true,
        ..Signature::new(vec![TypeId::PTR], vec![TypeId::I32], CallingConv::C)
    };
    let printf_id = mb.declare_extern("printf", variadic_sig);
    let throw_id = mb.declare_extern(
        "__wz_throw",
        Signature::new(vec![TypeId::PTR, TypeId::I32], vec![], CallingConv::C),
    );
    mb.add_data_reloc(rw, 0, GlobalRef::Data(ro), 4);
    mb.add_data_reloc(rw, 8, GlobalRef::Func(pers_id), -8);

    // 1. Scalar + Float + SIMD + Atomics + InlineAsm + Regions + Metadata function
    let mut custom_meta = FunctionMeta::new(match target.arch {
        Arch::AArch64 => CpuFeatures::AArch64(Arm64Features {
            neon: true,
            dotprod: true,
            lse: true,
            fp16: true,
            crc: true,
            sha2: false,
            rcpc: true,
        }),
        Arch::X86_64 => CpuFeatures::X86_64(X86_64Features::x86_64_v4()),
    });
    custom_meta.opt_level = OptLevel::Aggressive;
    custom_meta.calling_conv = CallingConv::PreserveMost;
    custom_meta.cold = true;
    custom_meta.inline_hint = true;
    custom_meta.no_inline = false;
    custom_meta.always_inline = false;
    custom_meta.personality = Some(pers_id);
    custom_meta.linkage = Linkage::Internal;
    custom_meta.visibility = Visibility::Hidden;
    custom_meta.address_significant = false;

    let pair_sig = Signature::new(
        vec![TypeId::I64, TypeId::F64, TypeId::PTR],
        vec![TypeId::I64, TypeId::I32],
        CallingConv::PreserveMost,
    );
    let kitchen_id = mb.declare_function_with_meta("kitchen::sink$v0", pair_sig, custom_meta);
    {
        let mut fb = mb.build_function(kitchen_id);
        let bb0 = fb.create_block();
        let bb_loop = fb.create_block();
        let bb_exit = fb.create_block();

        let r_loop = fb.create_region(
            RegionId::INVALID,
            RegionKind::Loop {
                header: bb_loop,
                latches: vec![bb_loop],
                depth: 1,
            },
        );
        let r_cold = fb.create_region(r_loop, RegionKind::Cold);
        fb.set_block_region(bb_loop, r_loop);
        fb.set_block_region(bb_exit, r_cold);
        fb.set_block_cold(bb_exit, true);

        let s0 = fb.create_named_slot("local_buf", 64, 64, true);
        let s1 = fb.create_slot(64, 64);

        let p0 = fb.param(0);
        let p1 = fb.param(1);
        let p2 = fb.param(2);
        fb.add_value_flags(p2, ValueFlags::NON_NULL.union(ValueFlags::NO_ALIAS));

        fb.switch_to_block(bb0);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c1 = fb.const_int(TypeId::I64, 1);
        let c128 = fb.const_int(TypeId::I128, u128::MAX - 5);
        let _cz = fb.const_zero(TypeId::V256_F32);
        let _cu = fb.const_undef(TypeId::I32);
        let _cp = fb.const_poison(TypeId::I16);

        // Exact NaN payload & negative zero & F16 & F128 constants
        let f_neg0 = fb.const_float_bits(TypeId::F64, (-0.0f64).to_bits() as u128);
        let f_nan = fb.const_float_bits(TypeId::F64, 0x7FF8_1234_5678_9ABCu64 as u128);
        let f_h = fb.const_float_bits(TypeId::F16, 0x3C00);
        let f_q = fb.const_float_bits(TypeId::F128, 0x3FFF_0000_0000_0000_0000_0000_0000_0000u128);
        let _f_ext = fb.cast(Opcode::FPExt, f_h, TypeId::F32);
        let _f_tr = fb.cast(Opcode::FPTrunc, f_q, TypeId::F64);

        // Int arithmetic flags + overflow + carry/borrow
        let _a_nsw = fb.binop(Opcode::Add, InstFlags::NSW, p0, c1);
        let _s_nuw = fb.binop(Opcode::Sub, InstFlags::NUW, p0, c1);
        let _m_both = fb.binop(Opcode::Mul, InstFlags::NSW.union(InstFlags::NUW), p0, c1);
        let _neg_nsw = fb.unop(Opcode::Neg, InstFlags::NSW, p0);
        let _sdiv_ex = fb.binop(Opcode::SDiv, InstFlags::EXACT, p0, c1);
        let _udiv_ex = fb.binop(Opcode::UDiv, InstFlags::EXACT, p0, c1);
        let _srem = fb.srem(p0, c1);
        let _urem = fb.urem(p0, c1);
        let ov_s = fb.int_overflow(Opcode::AddOverflow, true, p0, c1);
        let ov_u = fb.int_overflow(Opcode::SubOverflow, false, p0, c1);
        let _ov_m = fb.int_overflow(Opcode::MulOverflow, true, p0, c1);
        let flag0 = fb.extract_result(ov_s, 1);
        let carry_p = fb.add_carry(c128, c128, flag0);
        let flag_u = fb.extract_result(ov_u, 1);
        let borrow_p = fb.sub_borrow(c128, c128, flag_u);
        let _ = fb.extract_result(carry_p, 0);
        let _ = fb.extract_result(borrow_p, 0);

        // Bitwise + bit manipulation + all 10 ICmp preds + Select + casts
        let _and = fb.binop(Opcode::And, InstFlags::NONE, p0, c1);
        let _or = fb.binop(Opcode::Or, InstFlags::NONE, p0, c1);
        let _xor = fb.binop(Opcode::Xor, InstFlags::NONE, p0, c1);
        let _not = fb.unop(Opcode::Not, InstFlags::NONE, p0);
        let _shl = fb.binop(Opcode::Shl, InstFlags::NUW, p0, c1);
        let _lshr = fb.binop(Opcode::LShr, InstFlags::EXACT, p0, c1);
        let _ashr = fb.binop(Opcode::AShr, InstFlags::EXACT, p0, c1);
        let _rotl = fb.binop(Opcode::Rotl, InstFlags::NONE, p0, c1);
        let _rotr = fb.binop(Opcode::Rotr, InstFlags::NONE, p0, c1);
        let _clz = fb.unop(Opcode::Clz, InstFlags::NONE, p0);
        let _ctz = fb.unop(Opcode::Ctz, InstFlags::NONE, p0);
        let _pc = fb.unop(Opcode::Popcnt, InstFlags::NONE, p0);
        let _bsw = fb.unop(Opcode::Bswap, InstFlags::NONE, p0);
        let _brv = fb.unop(Opcode::BitRev, InstFlags::NONE, p0);
        for pred in ICmpPred::ALL {
            let _ = fb.icmp(pred, p0, c1);
        }
        let _sel = fb.select(flag0, p0, c1);
        let tr32 = fb.cast(Opcode::Trunc, p0, TypeId::I32);
        let _ze = fb.cast(Opcode::ZExt, tr32, TypeId::I64);
        let _se = fb.cast(Opcode::SExt, tr32, TypeId::I64);
        let pi = fb.cast(Opcode::PtrToInt, p2, TypeId::I64);
        let _ip = fb.cast(Opcode::IntToPtr, pi, TypeId::PTR);
        let _bc = fb.cast(Opcode::Bitcast, p1, TypeId::I64);

        // Float ops + fast-math + Fma + all 14 FCmp preds + conversions
        let fm_flags = InstFlags::FM_NNAN.union(InstFlags::FM_CONTRACT);
        let _fa = fb.binop(Opcode::FAdd, fm_flags, p1, f_neg0);
        let _fs = fb.binop(Opcode::FSub, InstFlags::NONE, p1, f_nan);
        let _fm = fb.binop(Opcode::FMul, InstFlags::NONE, p1, f_neg0);
        let _fd = fb.binop(Opcode::FDiv, InstFlags::NONE, p1, f_neg0);
        let _fr = fb.binop(Opcode::FRem, InstFlags::NONE, p1, f_neg0);
        let _fneg = fb.unop(Opcode::FNeg, InstFlags::NONE, p1);
        let _fabs = fb.unop(Opcode::FAbs, InstFlags::NONE, p1);
        let _fsqrt = fb.unop(Opcode::FSqrt, InstFlags::NONE, p1);
        let _fmin = fb.binop(Opcode::FMin, InstFlags::NONE, p1, f_neg0);
        let _fmax = fb.binop(Opcode::FMax, InstFlags::NONE, p1, f_neg0);
        let _fceil = fb.unop(Opcode::FCeil, InstFlags::NONE, p1);
        let _ffloor = fb.unop(Opcode::FFloor, InstFlags::NONE, p1);
        let _ftrunc = fb.unop(Opcode::FTrunc, InstFlags::NONE, p1);
        let _fround = fb.unop(Opcode::FRound, InstFlags::NONE, p1);
        let _fcs = fb.binop(Opcode::FCopySign, InstFlags::NONE, p1, f_neg0);
        let _fma = fb.fma(p1, f_neg0, f_nan);
        for pred in FCmpPred::ALL {
            let _ = fb.fcmp(pred, p1, f_nan);
        }
        let _si = fb.cast(Opcode::SIToFP, p0, TypeId::F64);
        let _ui = fb.cast(Opcode::UIToFP, p0, TypeId::F64);
        let _f2s = fb.cast(Opcode::FPToSI, p1, TypeId::I64);
        let _f2u = fb.cast(Opcode::FPToUI, p1, TypeId::I64);
        let _f2ss = fb.cast(Opcode::FPToSISat, p1, TypeId::I64);
        let _f2us = fb.cast(Opcode::FPToUISat, p1, TypeId::I64);

        // Memory, lifetimes, bulk ops, all 12 AtomicRmwOp, CmpXchg, Fence
        fb.lifetime_start(s0);
        fb.lifetime_start(s1);
        let sp0 = fb.addr_of_slot(s0);
        let sp1 = fb.addr_of_slot(s1);
        let ro_p = fb.addr_of_data(ro);
        let fn_p = fb.addr_of_func(pers_id);
        let off_p = fb.ptr_offset(sp0, c1);
        fb.store_with_flags(
            sp0,
            p0,
            8,
            InstFlags::VOLATILE.union(InstFlags::NONTEMPORAL),
        );
        let _ld = fb.load_with_flags(sp0, TypeId::I64, 8, InstFlags::VOLATILE);
        let len8 = fb.const_int(TypeId::I64, 8);
        let b42 = fb.const_int(TypeId::I8, 42);
        fb.memcpy(sp1, sp0, len8, 8, true);
        fb.memmove(sp1, sp1, len8, 8, false);
        fb.memset(off_p, b42, len8, 1, true);
        let _al = fb.atomic_load(sp0, TypeId::I64, 8, AtomicOrder::Acquire);
        fb.atomic_store(sp0, p0, 8, AtomicOrder::Release);
        for rmw in AtomicRmwOp::ALL {
            if rmw == AtomicRmwOp::FAdd {
                let _ = fb.atomic_rmw(rmw, sp0, p1, 8, AtomicOrder::AcqRel);
            } else {
                let _ = fb.atomic_rmw(rmw, sp0, p0, 8, AtomicOrder::SeqCst);
            }
        }
        let _cx_strong = fb.atomic_cmpxchg(
            sp0,
            p0,
            c1,
            8,
            AtomicOrder::SeqCst,
            AtomicOrder::Acquire,
            false,
        );
        let _cx_weak = fb.atomic_cmpxchg(
            sp0,
            p0,
            c1,
            8,
            AtomicOrder::AcqRel,
            AtomicOrder::Relaxed,
            true,
        );
        fb.fence(AtomicOrder::SeqCst, false);
        fb.fence(AtomicOrder::AcqRel, true);

        // Wide SIMD V128 / V256 / V512
        let v512_a = fb.const_vec(TypeId::V512_I8, &[7u8; 64]);
        let v512_b = fb.const_vec(TypeId::V512_I8, &[3u8; 64]);
        let v512_dot = fb.vec_sdot(None, v512_a, v512_b);
        let v512_dot2 = fb.vec_udot(Some(v512_dot), v512_a, v512_b);
        let _mm64 = fb.vec_movemask(v512_a, TypeId::I64);
        let v256_s = fb.vec_splat(tr32, TypeId::V256_I32);
        let v256_ins = fb.vec_insert_lane(v256_s, 3, tr32);
        let _v256_ext = fb.vec_extract_lane(v256_ins, 3);
        let v256_shuf = fb.vec_shuffle(v256_s, v256_ins, &[0, 9, 2, 11, 4, 13, 6, 15]);
        let v256_swiz = fb.vec_swizzle(v256_shuf, v256_s);
        let _ = fb.vec_reduce(Opcode::VecReduceAdd, v256_swiz);
        let _ = fb.vec_reduce(Opcode::VecReduceMin, v256_swiz);
        let _ = fb.vec_reduce(Opcode::VecReduceMax, v256_swiz);
        let _ = fb.vec_reduce(Opcode::VecReduceUMin, v256_swiz);
        let _ = fb.vec_reduce(Opcode::VecReduceUMax, v256_swiz);
        let _ = fb.vec_reduce(Opcode::VecReduceAnd, v256_swiz);
        let _ = fb.vec_reduce(Opcode::VecReduceOr, v256_swiz);
        let _ = fb.vec_reduce(Opcode::VecReduceXor, v256_swiz);
        let _ = fb.vec_popcnt(v256_swiz);
        let _ = fb.binop(Opcode::VecAddSatS, InstFlags::NONE, v256_s, v256_swiz);
        let _ = fb.binop(Opcode::VecAddSatU, InstFlags::NONE, v256_s, v256_swiz);
        let _ = fb.binop(Opcode::VecSubSatS, InstFlags::NONE, v256_s, v256_swiz);
        let _ = fb.binop(Opcode::VecSubSatU, InstFlags::NONE, v256_s, v256_swiz);
        let vmask = fb.icmp(ICmpPred::Sge, v256_s, v256_swiz);
        let _vsel_bit = fb.vec_select(vmask, v256_s, v256_swiz, false);
        let _vsel_msb = fb.vec_select(vmask, v256_s, v256_swiz, true);
        let v512_m = fb.icmp(ICmpPred::Ne, v512_dot2, v512_dot);
        fb.vec_masked_store(sp0, v512_m, v512_dot2, 64);
        let _v512_ml = fb.vec_masked_load(sp0, v512_m, v512_dot, 64);
        fb.lifetime_end(s0);
        fb.lifetime_end(s1);

        // Variadic direct call & indirect call
        let _pf_res = fb.call(printf_id, &[ro_p, p0], TypeId::I32, Some(1), None);
        let _ind = fb.indirect_call(
            fn_p,
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
            &[],
            None,
            None,
        );

        // InlineAsm with every operand kind + options + clobbers
        let asm_data = AsmData {
            template: "nop // {0} {1} {2}".to_owned(),
            operands: vec![
                AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: p0,
                },
                AsmOperandKind::Out {
                    constraint: "reg".to_owned(),
                    ty: TypeId::I64,
                },
                AsmOperandKind::InOut {
                    constraint: "reg".to_owned(),
                    in_value: c1,
                    out_ty: TypeId::I64,
                },
                AsmOperandKind::LateOut {
                    constraint: "reg".to_owned(),
                    ty: TypeId::I32,
                },
                AsmOperandKind::InLateOut {
                    constraint: "reg".to_owned(),
                    in_value: c0,
                    out_ty: TypeId::I64,
                },
                AsmOperandKind::Sym(GlobalRef::Data(ro)),
                AsmOperandKind::Const(-42),
            ],
            clobbers: vec!["cc".to_owned(), "memory".to_owned()],
            options: AsmOptions {
                pure_asm: false,
                nomem: false,
                readonly: true,
                preserves_flags: true,
                noreturn: false,
                nostack: true,
                att_syntax: false,
                may_unwind: false,
            },
        };
        let _asm_out = fb.inline_asm(asm_data, TypeId::I64);
        fb.jump(bb_loop);

        // Loop block
        fb.switch_to_block(bb_loop);
        let (phi_i_inst, phi_i) = fb.phi(TypeId::I64, &[(bb0, c0)]);
        let next_i = fb.add(phi_i, c1);
        fb.add_phi_incoming(phi_i_inst, bb_loop, next_i);
        let done = fb.icmp(ICmpPred::Sge, next_i, p0);
        fb.branch(done, bb_exit, bb_loop);

        fb.switch_to_block(bb_exit);
        fb.ret(&[next_i, tr32]);
        fb.finish();
    }

    // 2. Itanium EH function (`Invoke`, `LandingPad` with Catch/CatchAll/Filter, `Resume`)
    let itanium_id = mb.declare_function(
        "itanium_eh_demo",
        vec![TypeId::PTR],
        vec![TypeId::I32],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(itanium_id);
        let bb0 = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_lpad = fb.create_block();
        let bb_resume = fb.create_block();
        let bb_catch = fb.create_block();

        fb.switch_to_block(bb0);
        let ep = fb.param(0);
        let sel_arg = fb.const_int(TypeId::I32, 7);
        fb.invoke(
            throw_id,
            &[ep, sel_arg],
            TypeId::VOID,
            bb_ok,
            bb_lpad,
            None,
            None,
        );

        fb.switch_to_block(bb_ok);
        let z = fb.const_int(TypeId::I32, 0);
        fb.ret(&[z]);

        fb.switch_to_block(bb_lpad);
        let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let (lp_inst, lp_val) = fb.landingpad(
            lp_ty,
            pers_id,
            true,
            vec![
                EhClause::Catch(GlobalRef::Data(ro)),
                EhClause::Filter(vec![GlobalRef::Data(rw)]),
                EhClause::CatchAll,
            ],
        );
        let eh_reg = fb.create_region(
            RegionId::INVALID,
            RegionKind::EhScope {
                pad_inst: lp_inst,
                is_funclet: false,
            },
        );
        fb.set_block_region(bb_lpad, eh_reg);
        let sel = fb.extract_result(lp_val, 1);
        let c0_i32 = fb.const_int(TypeId::I32, 0);
        let is_zero = fb.icmp(ICmpPred::Eq, sel, c0_i32);
        fb.branch(is_zero, bb_resume, bb_catch);

        fb.switch_to_block(bb_resume);
        fb.resume(lp_val);

        fb.switch_to_block(bb_catch);
        fb.ret(&[sel]);
        fb.finish();
    }

    // 3. Windows MSVC SEH funclet function (`CatchSwitch`, `CatchPad`, `CleanupPad`, `CatchRet`, `CleanupRet`)
    let seh_id = mb.declare_function(
        "seh_funclet_demo",
        vec![TypeId::PTR],
        vec![TypeId::I32],
        CallingConv::Win64,
    );
    {
        let mut fb = mb.build_function(seh_id);
        let bb_entry = fb.create_block();
        let bb_ok = fb.create_block();
        let bb_cleanup = fb.create_block();
        let bb_cswitch = fb.create_block();
        let bb_catch = fb.create_block();
        let bb_after_catch = fb.create_block();
        let bb_nested_clean = fb.create_block();
        let bb_catch_done = fb.create_block();

        fb.switch_to_block(bb_entry);
        let ep = fb.param(0);
        let sel1 = fb.const_int(TypeId::I32, 1);
        fb.invoke(
            throw_id,
            &[ep, sel1],
            TypeId::VOID,
            bb_ok,
            bb_cleanup,
            None,
            None,
        );

        fb.switch_to_block(bb_ok);
        let c0 = fb.const_int(TypeId::I32, 0);
        fb.ret(&[c0]);

        // Cleanup funclet that unwinds to CatchSwitch
        fb.switch_to_block(bb_cleanup);
        let (clean_inst, clean_tok) = fb.cleanup_pad(None, &[]);
        let r_clean = fb.create_region(
            RegionId::INVALID,
            RegionKind::EhScope {
                pad_inst: clean_inst,
                is_funclet: true,
            },
        );
        fb.set_block_region(bb_cleanup, r_clean);
        fb.cleanup_ret(clean_tok, Some(bb_cswitch));

        // CatchSwitch -> CatchPad
        fb.switch_to_block(bb_cswitch);
        let (_, sw_tok) = fb.catch_switch(None, vec![bb_catch], None);

        // CatchPad with nested Invoke -> nested CleanupPad
        fb.switch_to_block(bb_catch);
        let (_, catch_tok) = fb.catch_pad(sw_tok, &[sel1]);
        fb.invoke(
            pers_id,
            &[],
            TypeId::I32,
            bb_catch_done,
            bb_nested_clean,
            None,
            Some(catch_tok),
        );

        fb.switch_to_block(bb_nested_clean);
        let (_, nested_tok) = fb.cleanup_pad(Some(catch_tok), &[]);
        fb.cleanup_ret(nested_tok, None);

        fb.switch_to_block(bb_catch_done);
        fb.catch_ret(catch_tok, bb_after_catch);

        fb.switch_to_block(bb_after_catch);
        let c99 = fb.const_int(TypeId::I32, 99);
        fb.ret(&[c99]);
        fb.finish();
    }

    // 4. TailCall & Trap & Switch & all OptLevels / CallingConvs
    let tail_id = mb.declare_function(
        "tail_caller",
        vec![TypeId::PTR],
        vec![TypeId::I32],
        CallingConv::Tail,
    );
    {
        let mut fb = mb.build_function(tail_id);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        let p = fb.param(0);
        fb.tail_call(itanium_id, &[p], None);
        fb.finish();
    }

    mb.finish()
}

#[test]
fn kitchen_sink_roundtrip_binary_and_textual_arm64_and_x86_64() {
    for triple in [
        "aarch64-apple-darwin",
        "x86_64-pc-windows-msvc",
        "x86_64-unknown-linux-gnu",
    ] {
        let mut target = TargetSpec::parse(triple).unwrap();
        if target.arch == Arch::X86_64 {
            target = target
                .with_features(CpuFeatures::X86_64(X86_64Features::x86_64_v3()))
                .unwrap();
        }
        let m = build_kitchen_sink_module(target);
        verify_module(&m)
            .unwrap_or_else(|e| panic!("kitchen sink failed verify for {triple}: {e:?}"));

        // 1. WZIR v1 binary codec round-trip & determinism
        let bin1 = encode_module(&m);
        let bin2 = encode_module(&m);
        assert_eq!(
            bin1, bin2,
            "WZIR v1 encoding must be bit-for-bit deterministic"
        );
        assert_eq!(&bin1[0..8], &WZIR_HEADER_PREFIX);
        let decoded = decode_module(&bin1).expect("WZIR v1 decode");
        assert_eq!(decoded, m);
        verify_module(&decoded).expect("decoded module must verify");

        // 2. Canonical textual print/parse lossless round-trip
        let text = print_module(&m);
        let parsed = parse_module(&text).unwrap_or_else(|e| {
            panic!("textual parse failed for {triple}: {e}\n---TEXT---\n{text}")
        });
        assert_eq!(parsed, m);
        verify_module(&parsed).expect("parsed module must verify");

        // 3. Double textual round-trip idempotence
        assert_eq!(print_module(&parsed), text);
    }
}

#[test]
fn all_opt_levels_and_calling_convs_roundtrip() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let opt_levels = [
        OptLevel::None,
        OptLevel::Less,
        OptLevel::Default,
        OptLevel::Aggressive,
        OptLevel::Size,
        OptLevel::MinSize,
    ];
    let ccs = [
        CallingConv::C,
        CallingConv::Rust,
        CallingConv::SysV64,
        CallingConv::Win64,
        CallingConv::Aapcs64,
        CallingConv::AppleAapcs64,
        CallingConv::Fast,
        CallingConv::Tail,
        CallingConv::Cold,
        CallingConv::PreserveMost,
        CallingConv::PreserveAll,
        CallingConv::Naked,
    ];

    let mut mb = ModuleBuilder::new(target);
    for (i, &cc) in ccs.iter().enumerate() {
        let mut meta = FunctionMeta::new(target.features);
        meta.opt_level = opt_levels[i % opt_levels.len()];
        meta.calling_conv = cc;
        let sig = Signature::new(vec![], vec![], cc);
        let fid = mb.declare_function_with_meta(format!("fn_cc_{i}"), sig, meta);
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        fb.ret(&[]);
        fb.finish();
    }
    let m = mb.finish();
    verify_module(&m).unwrap();
    assert_eq!(decode_module(&encode_module(&m)).unwrap(), m);
    assert_eq!(parse_module(&print_module(&m)).unwrap(), m);
}

#[test]
fn wzir_codec_bitflip_truncation_and_anti_oom_fuzz_hardening() {
    let m = build_kitchen_sink_module(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let valid = encode_module(&m);

    // 1. Every truncation length 0..valid.len() must return Err without panicking
    for len in 0..valid.len() {
        assert!(
            decode_module(&valid[..len]).is_err(),
            "truncated buffer of len {len} should fail"
        );
    }

    // 2. Flipping a bit at every single byte position must be rejected cleanly
    for pos in 0..valid.len() {
        let mut corrupted = valid.clone();
        corrupted[pos] ^= 0x01;
        let err = decode_module(&corrupted).unwrap_err();
        if pos < 4 {
            assert_eq!(err, CodecError::InvalidMagic);
        } else if pos < 8 {
            assert!(matches!(err, CodecError::UnsupportedVersion { .. }));
        } else {
            assert_eq!(err, CodecError::ChecksumMismatch);
        }
    }

    // 3. Anti-OOM bomb with VALID recomputed BLAKE3 checksum: forged huge string count!
    let mut oom_bomb = valid.clone();
    let payload_len = oom_bomb.len() - 32;
    // Locate StringTable section offset from section directory (entry 0: offset at bytes 28..36)
    let str_sec_off = u64::from_le_bytes(oom_bomb[28..36].try_into().unwrap()) as usize;
    // Overwrite string table count with huge ULEB128 (0xFF 0xFF 0xFF 0xFF 0x07 -> ~2 billion)
    if str_sec_off + 5 <= payload_len {
        oom_bomb[str_sec_off] = 0xFF;
        oom_bomb[str_sec_off + 1] = 0xFF;
        oom_bomb[str_sec_off + 2] = 0xFF;
        oom_bomb[str_sec_off + 3] = 0xFF;
        oom_bomb[str_sec_off + 4] = 0x07;
        let new_hash = blake3::hash(&oom_bomb[..payload_len]);
        oom_bomb[payload_len..].copy_from_slice(new_hash.as_bytes());
        let err = decode_module(&oom_bomb).unwrap_err();
        assert!(matches!(
            err,
            CodecError::CountExceedsLimit { .. } | CodecError::UnexpectedEof
        ));
    }

    // 4. Forged overlapping section ranges with valid BLAKE3
    let mut overlap = valid.clone();
    // Copy section 0 offset/len over section 1
    let sec0_off: [u8; 8] = overlap[28..36].try_into().unwrap();
    let sec0_len: [u8; 8] = overlap[36..44].try_into().unwrap();
    overlap[48..56].copy_from_slice(&sec0_off);
    overlap[56..64].copy_from_slice(&sec0_len);
    let h = blake3::hash(&overlap[..payload_len]);
    overlap[payload_len..].copy_from_slice(h.as_bytes());
    assert!(matches!(
        decode_module(&overlap),
        Err(CodecError::InvalidSectionDirectory(_))
    ));

    // 5. Random garbage byte streams must never panic
    let mut state = 0xDEAD_BEEF_CAFE_BABEu64;
    for case in 0..200 {
        let len = (case * 7) % 128;
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (state >> 32) as u8;
        }
        let _ = decode_module(&buf);
    }
}

#[test]
fn hand_written_textual_ir_parsing_and_diagnostics() {
    // Matches the human-readable syntax from 03-wz-ir.md §7.1 (with named locals & comments)
    let src = r#"
// Sum loop example
target = "aarch64-apple-darwin"

data @msg align 1 rodata = [72, 101, 108, 108, 111]
extern func @puts(ptr) -> i32 [cc=c]

func @sum_loop(%n: i64) -> i64 [opt=default cc=rust cold=false inline_hint=false no_inline=false] {
  slot %s0: size 8, align 8
  region r0: loop(header=bb1, latches=[bb1], depth=1)

bb0:
  %zero: i64 = const.i64 0
  %one: i64 = const.i64 1
  %half: f64 = const_float.f64 0.5
  jmp bb1

bb1 [region=r0]:
  %acc: i64 = phi [bb0: %zero], [bb1: %acc_next]
  %i: i64 = phi [bb0: %n], [bb1: %i_next]
  %acc_next: i64 = add.wrap %acc, %i
  %i_next: i64 = sub.wrap %i, %one
  %gt: i1 = icmp.sgt %i_next, %zero
  br %gt, bb1, bb2

bb2:
  ret %acc_next
}
"#;

    let m = parse_module(src).expect("hand-written textual IR should parse");
    verify_module(&m).expect("parsed hand-written IR should verify");

    let fid = m.find_func_by_name("sum_loop").unwrap();
    let mut interp = Interpreter::new(&m, InterpConfig::default());
    let out = interp.run(fid, &[InterpValue::i64(10)]).unwrap();
    assert_eq!(
        out.status,
        InterpStatus::Returned(vec![InterpValue::i64(55)])
    );

    // Negative parse error diagnostics have accurate line/col
    let bad =
        "target = \"aarch64-apple-darwin\"\nfunc @f() {\nbb0:\n  %x: bogus_ty = const.i64 1\n}\n";
    let err = parse_module(bad).unwrap_err();
    assert_eq!(err.line, 4);
    assert!(err.col > 1);

    // Out-of-order block emission still round-trips losslessly via canonical %vN preservation
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let fid = mb.declare_function(
        "ooo_blocks",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        let bb1 = fb.create_block();
        let bb2 = fb.create_block();
        // Emit bb0, then bb2 BEFORE bb1!
        fb.switch_to_block(bb0);
        let p = fb.param(0);
        fb.jump(bb1);
        fb.switch_to_block(bb2);
        let c10 = fb.const_int(TypeId::I64, 10);
        let sum2 = fb.add(p, c10);
        fb.ret(&[sum2]);
        fb.switch_to_block(bb1);
        let _unused = fb.const_int(TypeId::I64, 99);
        fb.jump(bb2);
        fb.finish();
    }
    let ooo = mb.finish();
    verify_module(&ooo).unwrap();
    assert_eq!(decode_module(&encode_module(&ooo)).unwrap(), ooo);
    assert_eq!(parse_module(&print_module(&ooo)).unwrap(), ooo);
}

#[test]
fn seam_hooks_fm_reassoc_aliases_branch_weights_and_value_ranges_roundtrip() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let _data = mb.add_data("ro_tag", 4, DataSection::Rodata, vec![1, 2, 3, 4]);
    let _ext = mb.declare_extern(
        "ext_fn",
        Signature::new(vec![], vec![], CallingConv::C),
    );

    let fid = mb.declare_function(
        "opt_seam_fn",
        vec![TypeId::F64, TypeId::F64, TypeId::I8, TypeId::I128],
        vec![TypeId::F64],
        CallingConv::Rust,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        let bb_hot = fb.create_block();
        let bb_cold = fb.create_block();

        fb.switch_to_block(bb0);
        let a = fb.param(0);
        let b = fb.param(1);
        let tag = fb.param(2);
        let wide = fb.param(3);
        let sum = fb.binop(
            Opcode::FAdd,
            InstFlags::FM_REASSOC.union(InstFlags::FM_NNAN),
            a,
            b,
        );
        let prod = fb.binop(Opcode::FMul, InstFlags::FM_REASSOC, sum, a);
        let zero8 = fb.const_int(TypeId::I8, 0);
        let is_zero = fb.icmp(ICmpPred::Eq, tag, zero8);
        fb.branch(is_zero, bb_hot, bb_cold);
        fb.set_branch_weight(bb0, 999, 1);
        fb.set_value_range(tag, ValueRange::new(0, 7));
        fb.set_value_range(wide, ValueRange::new(1, u128::MAX));
        fb.set_value_range(is_zero, ValueRange::new(0, 1));

        fb.switch_to_block(bb_hot);
        fb.ret(&[prod]);

        fb.switch_to_block(bb_cold);
        fb.ret(&[sum]);
        fb.finish();
    }

    mb.add_alias("icf_alias_pub", fid, Linkage::External, Visibility::Default);
    mb.add_alias("icf_alias_int", fid, Linkage::Internal, Visibility::Hidden);
    let m = mb.finish();

    verify_module(&m).expect("seam-hook module must verify");

    // Textual print/parse lossless round-trip & idempotence.
    let text = print_module(&m);
    assert!(text.contains("[nnan reassoc]"), "{text}");
    assert!(text.contains("[reassoc]"), "{text}");
    assert!(text.contains("branch_weight bb0: 999, 1"), "{text}");
    assert!(text.contains("value_range %v2: [0, 7]"), "{text}");
    assert!(
        text.contains(&format!("value_range %v3: [1, {}]", u128::MAX)),
        "{text}"
    );
    assert!(
        text.contains("alias @icf_alias_pub = @opt_seam_fn [linkage=external vis=default]"),
        "{text}"
    );
    assert!(
        text.contains("alias @icf_alias_int = @opt_seam_fn [linkage=internal vis=hidden]"),
        "{text}"
    );

    let parsed = parse_module(&text).expect("seam-hook IR must parse");
    assert_eq!(parsed, m);
    assert_eq!(print_module(&parsed), text);
    verify_module(&parsed).expect("parsed seam-hook module must verify");

    // WZIR v2 binary codec deterministic round-trip.
    let bin1 = encode_module(&m);
    let bin2 = encode_module(&m);
    assert_eq!(bin1, bin2);
    assert_eq!(&bin1[0..8], &WZIR_HEADER_PREFIX);
    let sec_count = u32::from_le_bytes(bin1[12..16].try_into().unwrap());
    assert_eq!(sec_count, 7, "non-empty aliases emits optional section 7");
    let decoded = decode_module(&bin1).expect("seam-hook WZIR decode");
    assert_eq!(decoded, m);
    verify_module(&decoded).expect("decoded seam-hook module must verify");

    // Empty metadata stays omitted from text and keeps the 6-section v2 wire layout.
    let mut plain_mb = ModuleBuilder::new(target);
    let pf = plain_mb.declare_function("plain", vec![], vec![], CallingConv::Rust);
    {
        let mut fb = plain_mb.build_function(pf);
        let bb0 = fb.create_block();
        fb.switch_to_block(bb0);
        fb.ret(&[]);
        fb.finish();
    }
    let plain = plain_mb.finish();
    let plain_text = print_module(&plain);
    assert!(!plain_text.contains("alias "));
    assert!(!plain_text.contains("branch_weight "));
    assert!(!plain_text.contains("value_range "));
    let plain_bin = encode_module(&plain);
    assert_eq!(u32::from_le_bytes(plain_bin[12..16].try_into().unwrap()), 6);
    assert_eq!(decode_module(&plain_bin).unwrap(), plain);
}

#[test]
fn seam_hooks_verifier_and_codec_reject_invalid_cases() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let make_base = || {
        let mut mb = ModuleBuilder::new(target);
        let _d = mb.add_data("glob_sym", 4, DataSection::Rodata, vec![0; 4]);
        let _ext = mb.declare_extern("ext_sym", Signature::new(vec![], vec![], CallingConv::C));
        let fid = mb.declare_function(
            "fn_sym",
            vec![TypeId::I1, TypeId::I8, TypeId::F32],
            vec![TypeId::F32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            let bb2 = fb.create_block();
            fb.switch_to_block(bb0);
            let c = fb.param(0);
            let f = fb.param(2);
            let sum = fb.binop(Opcode::FAdd, InstFlags::FM_REASSOC, f, f);
            fb.branch(c, bb1, bb2);
            fb.switch_to_block(bb1);
            fb.ret(&[sum]);
            fb.switch_to_block(bb2);
            fb.ret(&[f]);
            fb.finish();
        }
        (mb.finish(), fid)
    };

    // 1. Unknown fast-math flag bit rejected by both verifier and binary codec.
    {
        let (mut m, _) = make_base();
        m.functions[0].insts[0].flags = InstFlags(1 << 6);
        let errs = verify_module(&m).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::TypeMismatch));
        let bin = encode_module(&m);
        assert!(matches!(
            decode_module(&bin),
            Err(CodecError::InvalidTag {
                what: "FastMathFlags",
                ..
            })
        ));
    }

    // 2. Alias validation: empty name, collision with func/extern/data/alias, OOB target.
    for (bad_name, bad_target, expected_kind) in [
        ("", FuncId::new(1), VerifyErrorKind::ModuleTable),
        ("fn_sym", FuncId::new(1), VerifyErrorKind::ModuleTable),
        ("ext_sym", FuncId::new(1), VerifyErrorKind::ModuleTable),
        ("glob_sym", FuncId::new(1), VerifyErrorKind::ModuleTable),
        ("oob_alias", FuncId::new(99), VerifyErrorKind::OutOfBounds),
    ] {
        let (mut m, _) = make_base();
        m.add_alias(bad_name, bad_target, Linkage::External, Visibility::Default);
        let errs = verify_module(&m).unwrap_err();
        assert!(
            errs.iter().any(|e| e.kind == expected_kind),
            "alias ({bad_name:?}, {bad_target}) expected {expected_kind:?}, got {errs:?}"
        );
        if expected_kind == VerifyErrorKind::OutOfBounds {
            let bin = encode_module(&m);
            assert!(matches!(decode_module(&bin), Err(CodecError::InvalidRecord(_))));
        }
    }
    {
        let (mut m, fid) = make_base();
        m.add_alias("dup_a", fid, Linkage::External, Visibility::Default);
        m.add_alias("dup_a", fid, Linkage::Internal, Visibility::Hidden);
        let errs = verify_module(&m).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::ModuleTable));
    }

    // 3. Branch weights validation: OOB block, duplicate block, non-branch block, zero-zero weights.
    {
        let (mut m, _) = make_base();
        m.functions[0].branch_weights.push((BlockId::new(99), 10, 1));
        let errs = verify_module(&m).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::OutOfBounds));
        assert!(matches!(
            decode_module(&encode_module(&m)),
            Err(CodecError::InvalidRecord(_))
        ));
    }
    {
        let (mut m, _) = make_base();
        m.functions[0].branch_weights.push((BlockId::new(0), 10, 1));
        m.functions[0].branch_weights.push((BlockId::new(0), 5, 5));
        let errs = verify_module(&m).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::Structure));
    }
    {
        let (mut m, _) = make_base();
        m.functions[0].branch_weights.push((BlockId::new(1), 10, 1)); // bb1 ends in Return
        let errs = verify_module(&m).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::TerminatorRule));
    }
    {
        let (mut m, _) = make_base();
        m.functions[0].branch_weights.push((BlockId::new(0), 0, 0));
        let errs = verify_module(&m).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::Structure));
    }

    // 4. Value ranges validation: OOB value, duplicate value, non-int value, lo > hi, > width max.
    {
        let (mut m, _) = make_base();
        m.functions[0]
            .value_ranges
            .push((ValueId::new(99), ValueRange::new(0, 1)));
        let errs = verify_module(&m).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::OutOfBounds));
        assert!(matches!(
            decode_module(&encode_module(&m)),
            Err(CodecError::InvalidRecord(_))
        ));
    }
    for (vid, range, expected_kind) in [
        (ValueId::new(2), ValueRange::new(0, 1), VerifyErrorKind::TypeMismatch), // F32
        (ValueId::new(1), ValueRange::new(10, 5), VerifyErrorKind::TypeMismatch), // lo > hi
        (ValueId::new(1), ValueRange::new(0, 256), VerifyErrorKind::TypeMismatch), // exceeds I8
    ] {
        let (mut m, _) = make_base();
        m.functions[0].value_ranges.push((vid, range));
        let errs = verify_module(&m).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == expected_kind), "{errs:?}");
    }
    {
        let (mut m, _) = make_base();
        m.functions[0].value_ranges.push((ValueId::new(1), ValueRange::new(0, 10)));
        m.functions[0].value_ranges.push((ValueId::new(1), ValueRange::new(1, 9)));
        let errs = verify_module(&m).unwrap_err();
        assert!(errs.iter().any(|e| e.kind == VerifyErrorKind::Structure));
    }

    // 5. ValueRange on an unlinked/unclaimed instruction value must be rejected.
    {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("x86_64-pc-windows-msvc").unwrap());
        let fid = mb.declare_function("unlinked_vr", vec![], vec![TypeId::I32], CallingConv::Win64);
        let dead_v;
        let dead_inst;
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            dead_v = fb.const_int(TypeId::I32, 7);
            dead_inst = fb.func().value_meta(dead_v).unwrap().def;
            let live_v = fb.const_int(TypeId::I32, 42);
            fb.ret(&[live_v]);
            fb.finish();
        }
        let mut m = mb.finish();
        m.functions[0].unlink_inst(wz_ir::InstId::new(dead_inst));
        m.functions[0].set_value_range(dead_v, ValueRange::new(0, 10));
        let errs = verify_module(&m).unwrap_err();
        assert!(
            errs.iter().any(|e| e.kind == VerifyErrorKind::Structure),
            "expected Structure error for unlinked value_range, got {errs:?}"
        );
    }

    // 6. Alias targeting an ExternFunc declaration (not a defined function) must be rejected.
    {
        let (mut m, _fid) = make_base();
        // FuncId(0) is `ext_sym` declared via `declare_extern` in `make_base`.
        m.add_alias("bad_ext_alias", FuncId::new(0), Linkage::External, Visibility::Default);
        let errs = verify_module(&m).unwrap_err();
        assert!(
            errs.iter().any(|e| e.kind == VerifyErrorKind::ModuleTable),
            "expected ModuleTable error for alias targeting extern func, got {errs:?}"
        );
    }
}

#[test]
fn data_reloc_imgrel32_verify_text_and_codec_roundtrip() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let helper = mb.declare_extern(
        "exception_cleanup",
        Signature::new(vec![], vec![], CallingConv::C),
    );
    let td = mb.add_data("TYPE_DESCRIPTOR", 8, DataSection::Data, vec![0u8; 16]);
    let tbl = mb.add_data("throw_info", 4, DataSection::Rodata, vec![0u8; 20]);
    // 4-byte ImgRel32 relocations including one right at the end (offset 16..20, which would
    // fail an 8-byte AbsPtr bounds check!).
    mb.add_data_reloc_with_kind(tbl, 4, GlobalRef::Func(helper), 0, DataRelocKind::ImgRel32);
    mb.add_data_reloc_with_kind(tbl, 8, GlobalRef::Data(tbl), 12, DataRelocKind::ImgRel32);
    mb.add_data_reloc_with_kind(tbl, 16, GlobalRef::Data(td), 0, DataRelocKind::ImgRel32);
    let m = mb.finish();

    verify_module(&m).expect("4-byte ImgRel32 relocations at offset 16 in 20-byte object must verify");

    // Textual print/parse roundtrip preserves @imgrel32 and AbsPtr default.
    let printed = print_module(&m);
    assert!(printed.contains("@imgrel32"), "printed IR:\n{printed}");
    let reparsed = parse_module(&printed).expect("parse printed IR with @imgrel32");
    assert_eq!(reparsed, m);

    // WZIR binary codec roundtrip preserves DataRelocKind::ImgRel32 verbatim.
    let encoded = encode_module(&m);
    let decoded = decode_module(&encoded).expect("decode WZIR with ImgRel32");
    assert_eq!(decoded, m);

    // Out-of-bounds ImgRel32 (offset 17 + 4 > 20) must be rejected by verifier.
    let mut bad = m.clone();
    bad.data_objects[tbl.index()].relocs[2].offset = 17;
    let errs = verify_module(&bad).expect_err("offset 17 + 4 > 20 must fail verification");
    assert!(
        errs.iter().any(|e| e.kind == VerifyErrorKind::OutOfBounds),
        "expected OutOfBounds, got {errs:?}"
    );

    // AbsPtr at offset 16 in a 20-byte object (16 + 8 > 20) must still be rejected.
    let mut bad_abs = m.clone();
    bad_abs.data_objects[tbl.index()].relocs[2].kind = DataRelocKind::AbsPtr;
    let errs_abs = verify_module(&bad_abs).expect_err("offset 16 + 8 > 20 must fail for AbsPtr");
    assert!(
        errs_abs.iter().any(|e| e.kind == VerifyErrorKind::OutOfBounds),
        "expected OutOfBounds, got {errs_abs:?}"
    );
}
