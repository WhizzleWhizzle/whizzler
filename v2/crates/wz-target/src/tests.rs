use super::*;

const CANONICAL_TRIPLES: [&str; 8] = [
    "aarch64-apple-darwin",
    "aarch64-unknown-linux-gnu",
    "aarch64-unknown-linux-musl",
    "aarch64-pc-windows-msvc",
    "x86_64-unknown-linux-gnu",
    "x86_64-unknown-linux-musl",
    "x86_64-apple-darwin",
    "x86_64-pc-windows-msvc",
];

#[test]
fn canonical_triple_round_trips() {
    for triple in CANONICAL_TRIPLES {
        let parsed = TargetSpec::parse(triple)
            .unwrap_or_else(|err| panic!("failed to parse {triple}: {err}"));
        assert_eq!(parsed.to_string(), triple);
        let via_from_str: TargetSpec = triple.parse().expect("FromStr should match parse");
        assert_eq!(via_from_str, parsed);
    }
}

#[test]
fn host_target_round_trips() {
    let host = TargetSpec::host();
    let triple = host.to_string();
    let reparsed = TargetSpec::parse(&triple).expect("host triple should parse");
    assert_eq!(reparsed, host);
    assert_eq!(host.pointer_bytes(), 8);
    assert_eq!(host.stack_alignment(), 16);
}

#[test]
fn rejects_invalid_triples() {
    let invalid = [
        "",
        "aarch64",
        "aarch64-apple",
        "aarch64-apple-darwin-gnu",
        "aarch64-unknown-darwin",
        "aarch64-unknown-linux",
        "aarch64-unknown-linux-msvc",
        "aarch64-pc-linux-gnu",
        "x86_64-pc-windows",
        "x86_64-pc-windows-musl",
        "x86_64-unknown-windows-msvc",
        "riscv64-unknown-linux-gnu",
        "x86_64-unknown-freebsd-gnu",
        "x86_64--linux-gnu",
        "x86_64-unknown-linux-gnu-extra",
    ];
    for bad in invalid {
        assert!(
            TargetSpec::parse(bad).is_err(),
            "expected invalid triple {bad:?} to fail"
        );
    }
}

#[test]
fn abi_object_format_and_unwind_derivation() {
    let mac_arm = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    assert_eq!(mac_arm.arch, Arch::AArch64);
    assert_eq!(mac_arm.os, Os::MacOs);
    assert_eq!(mac_arm.abi, Abi::Default);
    assert_eq!(mac_arm.object_format(), ObjectFormat::MachO);
    assert_eq!(mac_arm.default_c_call_conv(), CallingConv::AppleAapcs64);
    assert_eq!(CallingConv::C.resolve_for(&mac_arm), CallingConv::AppleAapcs64);
    assert_eq!(mac_arm.pointer_bytes(), 8);
    assert_eq!(mac_arm.stack_alignment(), 16);
    assert_eq!(mac_arm.red_zone_bytes(), 128);
    assert!(!mac_arm.uses_seh());
    assert!(mac_arm.uses_compact_unwind());
    assert!(mac_arm.uses_eh_frame());
    assert_eq!(mac_arm.symbol_prefix(), "_");

    let mac_x64 = TargetSpec::parse("x86_64-apple-darwin").unwrap();
    assert_eq!(mac_x64.object_format(), ObjectFormat::MachO);
    assert_eq!(mac_x64.default_c_call_conv(), CallingConv::SysV64);
    assert_eq!(mac_x64.symbol_prefix(), "_");
    assert!(mac_x64.uses_compact_unwind());
    assert!(mac_x64.uses_eh_frame());
    assert!(!mac_x64.uses_seh());

    let linux_x64 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    assert_eq!(linux_x64.object_format(), ObjectFormat::Elf);
    assert_eq!(linux_x64.default_c_call_conv(), CallingConv::SysV64);
    assert_eq!(linux_x64.red_zone_bytes(), 128);
    assert!(!linux_x64.uses_seh());
    assert!(!linux_x64.uses_compact_unwind());
    assert!(linux_x64.uses_eh_frame());
    assert_eq!(linux_x64.symbol_prefix(), "");

    let linux_arm_musl = TargetSpec::parse("aarch64-unknown-linux-musl").unwrap();
    assert_eq!(linux_arm_musl.abi, Abi::Musl);
    assert_eq!(linux_arm_musl.object_format(), ObjectFormat::Elf);
    assert_eq!(linux_arm_musl.default_c_call_conv(), CallingConv::Aapcs64);
    assert_eq!(linux_arm_musl.red_zone_bytes(), 0);
    assert!(linux_arm_musl.uses_eh_frame());
    assert!(!linux_arm_musl.uses_compact_unwind());
    assert!(!linux_arm_musl.uses_seh());
    assert_eq!(linux_arm_musl.symbol_prefix(), "");

    let win_x64 = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    assert_eq!(win_x64.object_format(), ObjectFormat::Coff);
    assert_eq!(win_x64.default_c_call_conv(), CallingConv::Win64);
    assert_eq!(win_x64.red_zone_bytes(), 0);
    assert!(win_x64.uses_seh());
    assert!(!win_x64.uses_compact_unwind());
    assert!(!win_x64.uses_eh_frame());
    assert_eq!(win_x64.symbol_prefix(), "");

    let win_arm = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
    assert_eq!(win_arm.object_format(), ObjectFormat::Coff);
    assert_eq!(win_arm.default_c_call_conv(), CallingConv::Aapcs64);
    assert!(win_arm.uses_seh());
    assert!(!win_arm.uses_compact_unwind());
    assert!(!win_arm.uses_eh_frame());
    assert_eq!(win_arm.symbol_prefix(), "");
}

#[test]
fn android_triples_round_trip_and_reserve_x18() {
    for triple in ["aarch64-linux-android", "x86_64-linux-android"] {
        let target = TargetSpec::parse(triple).unwrap();
        assert_eq!((target.os, target.abi), (Os::Linux, Abi::Android));
        assert_eq!(target.to_string(), triple);
        assert_eq!(target.object_format(), ObjectFormat::Elf);
        assert!(target.reserves_x18() && !target.has_reliable_f128_math());
    }
    assert!(!TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap().reserves_x18());
}

#[test]
fn opt_level_flags_and_parsing() {
    let levels = [
        (OptLevel::None, "-O0", "0", false, false, false),
        (OptLevel::Less, "-O1", "1", false, false, false),
        (OptLevel::Default, "-O2", "2", false, true, false),
        (OptLevel::Aggressive, "-O3", "3", false, true, true),
        (OptLevel::Size, "-Os", "s", true, false, false),
        (OptLevel::MinSize, "-Oz", "z", true, false, false),
    ];

    for (level, flag, rustc_val, for_size, wide_vec, spec_unroll) in levels {
        assert_eq!(level.to_string(), flag);
        assert_eq!(level.rustc_flag(), rustc_val);
        assert_eq!(level.optimize_for_size(), for_size);
        assert_eq!(level.allows_wide_vectorization(), wide_vec);
        assert_eq!(level.allows_speculative_unrolling(), spec_unroll);
        assert_eq!(OptLevel::parse(flag).unwrap(), level);
        assert_eq!(OptLevel::parse(rustc_val).unwrap(), level);
        assert_eq!(flag.parse::<OptLevel>().unwrap(), level);
    }

    assert_eq!(OptLevel::parse("none").unwrap(), OptLevel::None);
    assert_eq!(OptLevel::parse("O2").unwrap(), OptLevel::Default);
    assert_eq!(OptLevel::parse("-Os").unwrap(), OptLevel::Size);
    assert_eq!(OptLevel::parse("min-size").unwrap(), OptLevel::MinSize);
    assert!(OptLevel::parse("-O4").is_err());
    assert!(OptLevel::parse("fast").is_err());
    assert!(OptLevel::parse("").is_err());
}

#[test]
fn simd_width_ordering_and_sizes() {
    assert!(SimdWidth::Scalar < SimdWidth::V128);
    assert!(SimdWidth::V128 < SimdWidth::V256);
    assert!(SimdWidth::V256 < SimdWidth::V512);

    assert_eq!(SimdWidth::Scalar.bytes(), 0);
    assert_eq!(SimdWidth::Scalar.bits(), 0);
    assert_eq!(SimdWidth::V128.bytes(), 16);
    assert_eq!(SimdWidth::V128.bits(), 128);
    assert_eq!(SimdWidth::V256.bytes(), 32);
    assert_eq!(SimdWidth::V256.bits(), 256);
    assert_eq!(SimdWidth::V512.bytes(), 64);
    assert_eq!(SimdWidth::V512.bits(), 512);
}

#[test]
fn cpu_features_and_xsave_gating() {
    // Arm64 baselines
    let arm_baseline = Arm64Features::baseline();
    assert!(arm_baseline.neon);
    assert!(!arm_baseline.lse);
    assert_eq!(arm_baseline.max_simd_width(), SimdWidth::V128);

    let arm_no_neon = Arm64Features::default();
    assert_eq!(arm_no_neon.max_simd_width(), SimdWidth::Scalar);

    let mac_arm = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    assert_eq!(
        mac_arm.features,
        CpuFeatures::AArch64(Arm64Features::apple_silicon())
    );
    assert_eq!(mac_arm.max_simd_width(), SimdWidth::V128);

    // x86-64 baseline (SSE2 architectural)
    let x64_base = X86_64Features::baseline();
    assert_eq!(x64_base.max_simd_width(), SimdWidth::V128);
    assert!(!x64_base.supports_avx2());
    assert!(!x64_base.supports_avx512());

    // AVX2 / AVX-512 WITHOUT xsave_xgetbv must stay gated at V128
    let ungated = X86_64Features {
        avx: true,
        avx2: true,
        avx512f: true,
        avx512bw: true,
        avx512vl: true,
        xsave_xgetbv: false,
        ..X86_64Features::baseline()
    };
    assert!(!ungated.supports_avx());
    assert!(!ungated.supports_avx2());
    assert!(!ungated.supports_avx512());
    assert_eq!(ungated.max_simd_width(), SimdWidth::V128);

    // AVX2 WITH xsave_xgetbv -> V256
    let v3 = X86_64Features::x86_64_v3();
    assert!(v3.supports_avx2());
    assert!(!v3.supports_avx512());
    assert_eq!(v3.max_simd_width(), SimdWidth::V256);

    // AVX-512 WITH xsave_xgetbv -> V512
    let v4 = X86_64Features::x86_64_v4();
    assert!(v4.supports_avx512());
    assert!(v4.supports_avx512_full());
    assert_eq!(v4.max_simd_width(), SimdWidth::V512);

    // Mismatched feature arch must be rejected
    let linux_x64 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    assert!(
        linux_x64
            .with_features(CpuFeatures::AArch64(Arm64Features::baseline()))
            .is_err()
    );
    let linux_x64_v3 = linux_x64
        .with_features(CpuFeatures::X86_64(X86_64Features::x86_64_v3()))
        .unwrap();
    assert_eq!(linux_x64_v3.max_simd_width(), SimdWidth::V256);
}

#[test]
fn calling_conv_variants_display_debug_and_resolution() {
    let linux_x64 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let win_x64 = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let linux_arm = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let mac_arm = TargetSpec::parse("aarch64-apple-darwin").unwrap();

    let all_variants = [
        (CallingConv::C, "c", "C"),
        (CallingConv::Rust, "rust", "Rust"),
        (CallingConv::SysV64, "sysv64", "SysV64"),
        (CallingConv::Win64, "win64", "Win64"),
        (CallingConv::Aapcs64, "aapcs64", "Aapcs64"),
        (CallingConv::AppleAapcs64, "apple-aapcs64", "AppleAapcs64"),
        (CallingConv::Fast, "fast", "Fast"),
        (CallingConv::Tail, "tail", "Tail"),
        (CallingConv::Cold, "cold", "Cold"),
        (CallingConv::PreserveMost, "preserve-most", "PreserveMost"),
        (CallingConv::PreserveAll, "preserve-all", "PreserveAll"),
        (CallingConv::Naked, "naked", "Naked"),
        (CallingConv::Wasm, "wasm", "Wasm"),
        (CallingConv::Vectorcall, "vectorcall", "Vectorcall"),
        (CallingConv::EfiApi, "efiapi", "EfiApi"),
    ];

    for (cc, expected_display, expected_debug) in all_variants {
        assert_eq!(cc.as_str(), expected_display);
        assert_eq!(cc.to_string(), expected_display);
        assert_eq!(format!("{cc:?}"), expected_debug);
        if cc != CallingConv::C {
            assert_eq!(cc.resolve_for(&linux_x64), cc);
            assert_eq!(cc.resolve_for(&win_x64), cc);
            assert_eq!(cc.resolve_for(&linux_arm), cc);
            assert_eq!(cc.resolve_for(&mac_arm), cc);
        }
    }

    assert_eq!(CallingConv::C.resolve_for(&linux_x64), CallingConv::SysV64);
    assert_eq!(CallingConv::C.resolve_for(&win_x64), CallingConv::Win64);
    assert_eq!(CallingConv::C.resolve_for(&linux_arm), CallingConv::Aapcs64);
    assert_eq!(
        CallingConv::C.resolve_for(&mac_arm),
        CallingConv::AppleAapcs64
    );
}

#[test]
fn arm64_features_rcpc_and_set_algebra() {
    let empty = Arm64Features::default();
    let base = Arm64Features::baseline();
    let apple = Arm64Features::apple_silicon();

    assert!(!empty.rcpc);
    assert!(!base.rcpc);
    assert!(apple.rcpc);
    assert!(apple.neon && apple.dotprod && apple.lse && apple.fp16 && apple.crc && apple.sha2);

    // Monotonicity & reflexivity
    assert!(empty.is_subset_of(&empty));
    assert!(empty.is_subset_of(&base));
    assert!(base.is_subset_of(&base));
    assert!(base.is_subset_of(&apple));
    assert!(apple.is_subset_of(&apple));
    assert!(!base.is_subset_of(&empty));
    assert!(!apple.is_subset_of(&base));

    // Every single Arm64 flag is checked by is_subset_of / union / intersection
    let single_flags = [
        Arm64Features { neon: true, ..empty },
        Arm64Features { dotprod: true, ..empty },
        Arm64Features { lse: true, ..empty },
        Arm64Features { fp16: true, ..empty },
        Arm64Features { crc: true, ..empty },
        Arm64Features { sha2: true, ..empty },
        Arm64Features { rcpc: true, ..empty },
        Arm64Features { lse2: true, ..empty },
    ];
    let mut combined = empty;
    for flag in single_flags {
        assert!(!flag.is_subset_of(&empty));
        assert!(flag.is_subset_of(&apple));
        assert_eq!(flag.intersection(&empty), empty);
        assert_eq!(flag.union(&empty), flag);
        assert_eq!(empty.union(&flag), flag);
        assert_eq!(flag.intersection(&apple), flag);
        combined = combined.union(&flag);
    }
    assert_eq!(combined, apple);

    // Disjoint union & intersection
    let a = Arm64Features {
        neon: true,
        lse: true,
        rcpc: true,
        ..empty
    };
    let b = Arm64Features {
        neon: true,
        crc: true,
        sha2: true,
        ..empty
    };
    assert!(!a.is_subset_of(&b));
    assert!(!b.is_subset_of(&a));
    let u = a.union(&b);
    let inter = a.intersection(&b);
    assert_eq!(u, b.union(&a));
    assert_eq!(inter, b.intersection(&a));
    assert_eq!(
        inter,
        Arm64Features {
            neon: true,
            ..empty
        }
    );
    assert!(a.is_subset_of(&u));
    assert!(b.is_subset_of(&u));
    assert!(inter.is_subset_of(&a));
    assert!(inter.is_subset_of(&b));

    // Host probing succeeds cleanly
    let host_arm = Arm64Features::detect_host();
    assert!(host_arm.is_subset_of(&host_arm));
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        assert!(Arm64Features::apple_silicon().is_subset_of(&host_arm));
    }
}

#[test]
fn x86_64_feature_levels_and_set_algebra() {
    let v1 = X86_64Features::baseline();
    let v2 = X86_64Features::x86_64_v2();
    let v3 = X86_64Features::x86_64_v3();
    let v4 = X86_64Features::x86_64_v4();

    // v1: all flags false
    assert_eq!(v1, X86_64Features::default());

    // v2: SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT
    assert!(v2.sse3 && v2.ssse3 && v2.sse41 && v2.sse42 && v2.popcnt);
    assert!(!v2.f16c && !v2.avx && !v2.avx2 && !v2.bmi1 && !v2.xsave_xgetbv);

    // v3: v2 + BMI1, BMI2, LZCNT, F16C, AVX, AVX2, FMA, XSAVE/XGETBV
    assert!(v3.sse3 && v3.ssse3 && v3.sse41 && v3.sse42 && v3.popcnt);
    assert!(v3.bmi1 && v3.bmi2 && v3.lzcnt && v3.f16c && v3.avx && v3.avx2 && v3.fma);
    assert!(v3.xsave_xgetbv);
    assert!(!v3.avx512f && !v3.avx512bw && !v3.avx512dq && !v3.avx512vl);
    assert!(!v3.avx512vbmi && !v3.avx512vpopcntdq);

    // v4: v3 + AVX512F, AVX512BW, AVX512DQ, AVX512VL (not VBMI / VPOPCNTDQ)
    assert!(v4.avx512f && v4.avx512bw && v4.avx512dq && v4.avx512vl);
    assert!(!v4.avx512vbmi && !v4.avx512vpopcntdq);

    // Strict inclusion chain: v1 < v2 < v3 < v4
    assert!(v1.is_subset_of(&v2));
    assert!(v2.is_subset_of(&v3));
    assert!(v3.is_subset_of(&v4));
    assert!(v1.is_subset_of(&v4));
    assert!(!v2.is_subset_of(&v1));
    assert!(!v3.is_subset_of(&v2));
    assert!(!v4.is_subset_of(&v3));
    assert_eq!(v2.union(&v3), v3);
    assert_eq!(v2.intersection(&v3), v2);
    assert_eq!(v3.union(&v4), v4);
    assert_eq!(v3.intersection(&v4), v3);

    // Every individual x86-64 flag is tracked accurately by is_subset_of / union / intersection
    let all_single_flags = [
        X86_64Features { sse3: true, ..v1 },
        X86_64Features { ssse3: true, ..v1 },
        X86_64Features { sse41: true, ..v1 },
        X86_64Features { sse42: true, ..v1 },
        X86_64Features { popcnt: true, ..v1 },
        X86_64Features { bmi1: true, ..v1 },
        X86_64Features { bmi2: true, ..v1 },
        X86_64Features { lzcnt: true, ..v1 },
        X86_64Features { f16c: true, ..v1 },
        X86_64Features { avx: true, ..v1 },
        X86_64Features { avx2: true, ..v1 },
        X86_64Features { fma: true, ..v1 },
        X86_64Features { avx512f: true, ..v1 },
        X86_64Features { avx512bw: true, ..v1 },
        X86_64Features { avx512dq: true, ..v1 },
        X86_64Features { avx512vl: true, ..v1 },
        X86_64Features { avx512vbmi: true, ..v1 },
        X86_64Features { avx512vpopcntdq: true, ..v1 },
        X86_64Features { avx_vnni: true, ..v1 },
        X86_64Features { avx512_vnni: true, ..v1 },
        X86_64Features { avx512_bf16: true, ..v1 },
        X86_64Features { avx512_vbmi2: true, ..v1 },
        X86_64Features { avx_ifma: true, ..v1 },
        X86_64Features { avx512_ifma: true, ..v1 },
        X86_64Features { cx16: true, ..v1 },
        X86_64Features { xsave_xgetbv: true, ..v1 },
    ];
    let mut all_enabled = v1;
    for flag in all_single_flags {
        assert!(!flag.is_subset_of(&v1));
        assert_eq!(flag.intersection(&v1), v1);
        assert_eq!(flag.union(&v1), flag);
        all_enabled = all_enabled.union(&flag);
    }
    assert!(v4.is_subset_of(&all_enabled));
    assert!(!all_enabled.is_subset_of(&v4));
    assert_eq!(all_enabled.intersection(&v4), v4);
    assert!(all_enabled.avx512vbmi && all_enabled.avx512vpopcntdq);

    // Partial overlap
    let with_vbmi = X86_64Features {
        avx512vbmi: true,
        ..v4
    };
    let with_vpopcnt = X86_64Features {
        avx512vpopcntdq: true,
        ..v4
    };
    assert!(!with_vbmi.is_subset_of(&with_vpopcnt));
    assert!(!with_vpopcnt.is_subset_of(&with_vbmi));
    assert_eq!(with_vbmi.intersection(&with_vpopcnt), v4);
    assert_eq!(
        with_vbmi.union(&with_vpopcnt),
        X86_64Features {
            avx512vbmi: true,
            avx512vpopcntdq: true,
            ..v4
        }
    );
    assert!(
        all_enabled.supports_avx_vnni()
            && all_enabled.supports_avx512_vnni()
            && all_enabled.supports_avx512_bf16()
            && all_enabled.supports_avx512_vbmi2()
            && all_enabled.supports_avx_ifma()
            && all_enabled.supports_avx512_ifma()
    );

    // Host probing succeeds cleanly
    let host_x64 = X86_64Features::detect_host();
    assert!(host_x64.is_subset_of(&host_x64));
}

#[test]
fn cpu_features_set_operations_and_arch_mismatch() {
    let arm_base = CpuFeatures::AArch64(Arm64Features::baseline());
    let arm_apple = CpuFeatures::AArch64(Arm64Features::apple_silicon());
    let x64_v2 = CpuFeatures::X86_64(X86_64Features::x86_64_v2());
    let x64_v4 = CpuFeatures::X86_64(X86_64Features::x86_64_v4());

    // Same-arch AArch64
    assert!(arm_base.is_subset_of(&arm_apple));
    assert!(!arm_apple.is_subset_of(&arm_base));
    assert_eq!(arm_base.union(&arm_apple), Some(arm_apple));
    assert_eq!(arm_base.intersection(&arm_apple), Some(arm_base));

    // Same-arch x86-64
    assert!(x64_v2.is_subset_of(&x64_v4));
    assert!(!x64_v4.is_subset_of(&x64_v2));
    assert_eq!(x64_v2.union(&x64_v4), Some(x64_v4));
    assert_eq!(x64_v2.intersection(&x64_v4), Some(x64_v2));

    // Mismatched architectures: is_subset_of -> false, union/intersection -> None
    assert!(!arm_base.is_subset_of(&x64_v4));
    assert!(!x64_v2.is_subset_of(&arm_apple));
    assert_eq!(arm_base.union(&x64_v2), None);
    assert_eq!(x64_v4.union(&arm_apple), None);
    assert_eq!(arm_base.intersection(&x64_v4), None);
    assert_eq!(x64_v2.intersection(&arm_base), None);

    // Even empty default feature sets of different architectures are incompatible
    let arm_empty = CpuFeatures::AArch64(Arm64Features::default());
    let x64_empty = CpuFeatures::X86_64(X86_64Features::default());
    assert!(!arm_empty.is_subset_of(&x64_empty));
    assert!(!x64_empty.is_subset_of(&arm_empty));
    assert_eq!(arm_empty.union(&x64_empty), None);
    assert_eq!(arm_empty.intersection(&x64_empty), None);
}

#[test]
fn x86_64_sse41_ssse3_tier2_preset() {
    let base = X86_64Features::baseline();
    let t2 = X86_64Features::sse41_ssse3();
    let v2 = X86_64Features::x86_64_v2();
    let v3 = X86_64Features::x86_64_v3();

    assert!(!base.supports_sse41_ssse3());
    assert!(t2.supports_sse41_ssse3());
    assert!(t2.sse3 && t2.ssse3 && t2.sse41);
    assert!(!t2.sse42 && !t2.popcnt && !t2.avx && !t2.avx2 && !t2.xsave_xgetbv);
    assert_eq!(t2.max_simd_width(), SimdWidth::V128);
    assert!(base.is_subset_of(&t2));
    assert!(t2.is_subset_of(&v2));
    assert!(t2.is_subset_of(&v3));
    assert!(!v2.is_subset_of(&t2));
}

#[test]
fn wasm32_targets_and_features() {
    let wasi = TargetSpec::parse("wasm32-wasip1").unwrap();
    assert_eq!(wasi.arch, Arch::Wasm32);
    assert_eq!(wasi.os, Os::Wasi);
    assert_eq!(wasi.abi, Abi::WasiP1);
    assert_eq!(wasi.to_string(), "wasm32-wasip1");
    assert_eq!(wasi.pointer_bytes(), 4);
    assert_eq!(wasi.pointer_bits(), 32);
    assert_eq!(wasi.stack_alignment(), 16);
    assert_eq!(wasi.red_zone_bytes(), 0);
    assert_eq!(wasi.object_format(), ObjectFormat::Wasm);
    assert_eq!(wasi.default_c_call_conv(), CallingConv::Wasm);
    assert_eq!(CallingConv::C.resolve_for(&wasi), CallingConv::Wasm);
    assert!(!wasi.uses_seh());
    assert!(!wasi.uses_compact_unwind());
    assert!(!wasi.uses_eh_frame());
    assert_eq!(wasi.symbol_prefix(), "");

    let wasi_3part = TargetSpec::parse("wasm32-unknown-wasip1").unwrap();
    assert_eq!(wasi_3part, wasi);
    assert_eq!(wasi_3part.to_string(), "wasm32-wasip1");

    let unknown = TargetSpec::parse("wasm32-unknown-unknown").unwrap();
    assert_eq!(unknown.arch, Arch::Wasm32);
    assert_eq!(unknown.os, Os::Unknown);
    assert_eq!(unknown.abi, Abi::Default);
    assert_eq!(unknown.to_string(), "wasm32-unknown-unknown");
    assert_eq!(unknown.pointer_bytes(), 4);
    assert_eq!(unknown.object_format(), ObjectFormat::Wasm);
    assert_eq!(unknown.default_c_call_conv(), CallingConv::Wasm);

    let base = WasmFeatures::baseline();
    assert!(base.mutable_globals);
    assert!(!base.simd128);
    assert_eq!(base.max_simd_width(), SimdWidth::Scalar);

    let with_simd = WasmFeatures {
        simd128: true,
        ..base
    };
    assert_eq!(with_simd.max_simd_width(), SimdWidth::V128);
    assert!(base.is_subset_of(&with_simd));
    assert!(!with_simd.is_subset_of(&base));

    let unknown_simd = unknown
        .with_features(CpuFeatures::Wasm32(with_simd))
        .unwrap();
    assert_eq!(unknown_simd.max_simd_width(), SimdWidth::V128);
    assert!(
        unknown
            .with_features(CpuFeatures::X86_64(X86_64Features::baseline()))
            .is_err()
    );
}

#[test]
fn arm64_sve_and_wasm_ext_feature_algebra() {
    let empty_arm = Arm64Features::default();
    let base_arm = Arm64Features::baseline();
    let apple_arm = Arm64Features::apple_silicon();

    let sve_flags = [
        Arm64Features { sve: true, ..empty_arm },
        Arm64Features { sve2: true, ..empty_arm },
        Arm64Features { f32mm: true, ..empty_arm },
        Arm64Features { f64mm: true, ..empty_arm },
        Arm64Features { i8mm: true, ..empty_arm },
        Arm64Features { sve2_aes: true, ..empty_arm },
        Arm64Features { sve2_sm4: true, ..empty_arm },
        Arm64Features { sve2_sha3: true, ..empty_arm },
        Arm64Features { sve2_bitperm: true, ..empty_arm },
    ];
    let mut all_sve = empty_arm;
    for flag in sve_flags {
        assert!(!flag.is_subset_of(&base_arm));
        assert!(!flag.is_subset_of(&apple_arm));
        assert_eq!(flag.intersection(&apple_arm), empty_arm);
        assert_eq!(flag.union(&empty_arm), flag);
        all_sve = all_sve.union(&flag);
    }
    assert!(all_sve.sve && all_sve.sve2 && all_sve.f32mm && all_sve.f64mm && all_sve.i8mm);
    assert!(all_sve.sve2_aes && all_sve.sve2_sm4 && all_sve.sve2_sha3 && all_sve.sve2_bitperm);
    let combined = apple_arm.union(&all_sve);
    assert!(apple_arm.is_subset_of(&combined));
    assert!(all_sve.is_subset_of(&combined));
    assert_eq!(combined.intersection(&all_sve), all_sve);
    assert_eq!(combined.intersection(&apple_arm), apple_arm);

    let empty_wasm = WasmFeatures::default();
    let base_wasm = WasmFeatures::baseline();
    assert!(!base_wasm.relaxed_simd && !base_wasm.atomics && !base_wasm.exception_handling);
    let wasm_ext = [
        WasmFeatures { relaxed_simd: true, ..empty_wasm },
        WasmFeatures { atomics: true, ..empty_wasm },
        WasmFeatures { exception_handling: true, ..empty_wasm },
    ];
    let mut all_wasm_ext = empty_wasm;
    for flag in wasm_ext {
        assert!(!flag.is_subset_of(&base_wasm));
        assert_eq!(flag.intersection(&base_wasm), empty_wasm);
        all_wasm_ext = all_wasm_ext.union(&flag);
    }
    let full_wasm = base_wasm.union(&all_wasm_ext);
    assert!(base_wasm.is_subset_of(&full_wasm));
    assert!(all_wasm_ext.is_subset_of(&full_wasm));
    assert_eq!(full_wasm.intersection(&all_wasm_ext), all_wasm_ext);
}

#[test]
fn target_has_reliable_f128_math() {
    assert!(TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap().has_reliable_f128_math());
    assert!(TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap().has_reliable_f128_math());
    assert!(!TargetSpec::parse("x86_64-unknown-linux-musl").unwrap().has_reliable_f128_math());
    assert!(!TargetSpec::parse("aarch64-unknown-linux-musl").unwrap().has_reliable_f128_math());
    assert!(!TargetSpec::parse("aarch64-apple-darwin").unwrap().has_reliable_f128_math());
    assert!(!TargetSpec::parse("x86_64-apple-darwin").unwrap().has_reliable_f128_math());
    assert!(!TargetSpec::parse("x86_64-pc-windows-msvc").unwrap().has_reliable_f128_math());
    assert!(!TargetSpec::parse("aarch64-pc-windows-msvc").unwrap().has_reliable_f128_math());
    assert!(!TargetSpec::parse("wasm32-wasip1").unwrap().has_reliable_f128_math());
    assert!(!TargetSpec::parse("wasm32-unknown-unknown").unwrap().has_reliable_f128_math());
}
