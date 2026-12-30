use super::*;

// ===========================================================================
// Authoritative wz-target wire tag mappings
// ===========================================================================

pub(super) fn encode_arch(a: Arch) -> u8 {
    match a {
        Arch::AArch64 => 1,
        Arch::X86_64 => 2,
        Arch::Wasm32 => 3,
    }
}

pub(super) fn decode_arch(raw: u8) -> Result<Arch, CodecError> {
    match raw {
        1 => Ok(Arch::AArch64),
        2 => Ok(Arch::X86_64),
        3 => Ok(Arch::Wasm32),
        _ => Err(CodecError::InvalidTag {
            what: "Arch",
            raw: raw as u32,
        }),
    }
}

pub(super) fn encode_os(os: Os) -> u8 {
    match os {
        Os::MacOs => 1,
        Os::Linux => 2,
        Os::Windows => 3,
        Os::Wasi => 4,
        Os::Unknown => 5,
    }
}

pub(super) fn decode_os(raw: u8) -> Result<Os, CodecError> {
    match raw {
        1 => Ok(Os::MacOs),
        2 => Ok(Os::Linux),
        3 => Ok(Os::Windows),
        4 => Ok(Os::Wasi),
        5 => Ok(Os::Unknown),
        _ => Err(CodecError::InvalidTag {
            what: "Os",
            raw: raw as u32,
        }),
    }
}

pub(super) fn encode_abi(abi: Abi) -> u8 {
    match abi {
        Abi::Default => 0,
        Abi::Gnu => 1,
        Abi::Musl => 2,
        Abi::Msvc => 3,
        Abi::WasiP1 => 4,
        Abi::Android => 5,
    }
}

pub(super) fn decode_abi(raw: u8) -> Result<Abi, CodecError> {
    match raw {
        0 => Ok(Abi::Default),
        1 => Ok(Abi::Gnu),
        2 => Ok(Abi::Musl),
        3 => Ok(Abi::Msvc),
        4 => Ok(Abi::WasiP1),
        5 => Ok(Abi::Android),
        _ => Err(CodecError::InvalidTag {
            what: "Abi",
            raw: raw as u32,
        }),
    }
}

pub(super) fn encode_cc(cc: CallingConv) -> u8 {
    match cc {
        CallingConv::C => 0,
        CallingConv::Rust => 1,
        CallingConv::SysV64 => 2,
        CallingConv::Win64 => 3,
        CallingConv::Aapcs64 => 4,
        CallingConv::AppleAapcs64 => 5,
        CallingConv::Fast => 6,
        CallingConv::Tail => 7,
        CallingConv::Cold => 8,
        CallingConv::PreserveMost => 9,
        CallingConv::PreserveAll => 10,
        CallingConv::Naked => 11,
        CallingConv::Wasm => 12,
        CallingConv::Vectorcall => 13,
        CallingConv::EfiApi => 14,
        CallingConv::PreserveNone => 15,
    }
}

pub(super) fn decode_cc(raw: u8) -> Result<CallingConv, CodecError> {
    match raw {
        0 => Ok(CallingConv::C),
        1 => Ok(CallingConv::Rust),
        2 => Ok(CallingConv::SysV64),
        3 => Ok(CallingConv::Win64),
        4 => Ok(CallingConv::Aapcs64),
        5 => Ok(CallingConv::AppleAapcs64),
        6 => Ok(CallingConv::Fast),
        7 => Ok(CallingConv::Tail),
        8 => Ok(CallingConv::Cold),
        9 => Ok(CallingConv::PreserveMost),
        10 => Ok(CallingConv::PreserveAll),
        11 => Ok(CallingConv::Naked),
        12 => Ok(CallingConv::Wasm),
        13 => Ok(CallingConv::Vectorcall),
        14 => Ok(CallingConv::EfiApi),
        15 => Ok(CallingConv::PreserveNone),
        _ => Err(CodecError::InvalidTag {
            what: "CallingConv",
            raw: raw as u32,
        }),
    }
}

pub(super) fn encode_opt_level(level: OptLevel) -> u8 {
    match level {
        OptLevel::None => 0,
        OptLevel::Less => 1,
        OptLevel::Default => 2,
        OptLevel::Aggressive => 3,
        OptLevel::Size => 4,
        OptLevel::MinSize => 5,
    }
}

pub(super) fn decode_opt_level(raw: u8) -> Result<OptLevel, CodecError> {
    match raw {
        0 => Ok(OptLevel::None),
        1 => Ok(OptLevel::Less),
        2 => Ok(OptLevel::Default),
        3 => Ok(OptLevel::Aggressive),
        4 => Ok(OptLevel::Size),
        5 => Ok(OptLevel::MinSize),
        _ => Err(CodecError::InvalidTag {
            what: "OptLevel",
            raw: raw as u32,
        }),
    }
}

pub(super) fn encode_cpu_features(w: &mut Writer, f: CpuFeatures) {
    match f {
        CpuFeatures::AArch64(a) => {
            w.u8(1);
            let mut bits = 0u32;
            if a.neon {
                bits |= 1 << 0;
            }
            if a.dotprod {
                bits |= 1 << 1;
            }
            if a.lse {
                bits |= 1 << 2;
            }
            if a.fp16 {
                bits |= 1 << 3;
            }
            if a.crc {
                bits |= 1 << 4;
            }
            if a.sha2 {
                bits |= 1 << 5;
            }
            if a.rcpc {
                bits |= 1 << 6;
            }
            if a.sve {
                bits |= 1 << 7;
            }
            if a.sve2 {
                bits |= 1 << 8;
            }
            if a.f32mm {
                bits |= 1 << 9;
            }
            if a.f64mm {
                bits |= 1 << 10;
            }
            if a.i8mm {
                bits |= 1 << 11;
            }
            if a.sve2_aes {
                bits |= 1 << 12;
            }
            if a.sve2_sm4 {
                bits |= 1 << 13;
            }
            if a.sve2_sha3 {
                bits |= 1 << 14;
            }
            if a.sve2_bitperm {
                bits |= 1 << 15;
            }
            if a.lse2 {
                bits |= 1 << 16;
            }
            w.u32_le(bits);
        }
        CpuFeatures::X86_64(x) => {
            w.u8(2);
            let mut bits = 0u32;
            if x.sse3 {
                bits |= 1 << 0;
            }
            if x.ssse3 {
                bits |= 1 << 1;
            }
            if x.sse41 {
                bits |= 1 << 2;
            }
            if x.sse42 {
                bits |= 1 << 3;
            }
            if x.popcnt {
                bits |= 1 << 4;
            }
            if x.bmi1 {
                bits |= 1 << 5;
            }
            if x.bmi2 {
                bits |= 1 << 6;
            }
            if x.lzcnt {
                bits |= 1 << 7;
            }
            if x.f16c {
                bits |= 1 << 8;
            }
            if x.avx {
                bits |= 1 << 9;
            }
            if x.avx2 {
                bits |= 1 << 10;
            }
            if x.fma {
                bits |= 1 << 11;
            }
            if x.avx512f {
                bits |= 1 << 12;
            }
            if x.avx512bw {
                bits |= 1 << 13;
            }
            if x.avx512dq {
                bits |= 1 << 14;
            }
            if x.avx512vl {
                bits |= 1 << 15;
            }
            if x.avx512vbmi {
                bits |= 1 << 16;
            }
            if x.avx512vpopcntdq {
                bits |= 1 << 17;
            }
            if x.xsave_xgetbv {
                bits |= 1 << 18;
            }
            if x.avx_vnni {
                bits |= 1 << 19;
            }
            if x.avx512_vnni {
                bits |= 1 << 20;
            }
            if x.avx512_bf16 {
                bits |= 1 << 21;
            }
            if x.avx512_vbmi2 {
                bits |= 1 << 22;
            }
            if x.avx_ifma {
                bits |= 1 << 23;
            }
            if x.avx512_ifma {
                bits |= 1 << 24;
            }
            if x.cx16 {
                bits |= 1 << 25;
            }
            w.u32_le(bits);
        }
        CpuFeatures::Wasm32(wm) => {
            w.u8(3);
            let mut bits = 0u32;
            if wm.simd128 {
                bits |= 1 << 0;
            }
            if wm.bulk_memory {
                bits |= 1 << 1;
            }
            if wm.sign_ext {
                bits |= 1 << 2;
            }
            if wm.nontrapping_fptoint {
                bits |= 1 << 3;
            }
            if wm.mutable_globals {
                bits |= 1 << 4;
            }
            if wm.multivalue {
                bits |= 1 << 5;
            }
            if wm.reference_types {
                bits |= 1 << 6;
            }
            if wm.tail_call {
                bits |= 1 << 7;
            }
            if wm.relaxed_simd {
                bits |= 1 << 8;
            }
            if wm.atomics {
                bits |= 1 << 9;
            }
            if wm.exception_handling {
                bits |= 1 << 10;
            }
            w.u32_le(bits);
        }
    }
}

pub(super) fn decode_cpu_features(r: &mut Reader<'_>) -> Result<CpuFeatures, CodecError> {
    let tag = r.u8()?;
    let bits = r.u32_le()?;
    match tag {
        1 => {
            if (bits & !0x1_FFFF) != 0 {
                return Err(CodecError::InvalidTag {
                    what: "Arm64Features",
                    raw: bits,
                });
            }
            Ok(CpuFeatures::AArch64(Arm64Features {
                neon: (bits & (1 << 0)) != 0,
                dotprod: (bits & (1 << 1)) != 0,
                lse: (bits & (1 << 2)) != 0,
                fp16: (bits & (1 << 3)) != 0,
                crc: (bits & (1 << 4)) != 0,
                sha2: (bits & (1 << 5)) != 0,
                rcpc: (bits & (1 << 6)) != 0,
                sve: (bits & (1 << 7)) != 0,
                sve2: (bits & (1 << 8)) != 0,
                f32mm: (bits & (1 << 9)) != 0,
                f64mm: (bits & (1 << 10)) != 0,
                i8mm: (bits & (1 << 11)) != 0,
                sve2_aes: (bits & (1 << 12)) != 0,
                sve2_sm4: (bits & (1 << 13)) != 0,
                sve2_sha3: (bits & (1 << 14)) != 0,
                sve2_bitperm: (bits & (1 << 15)) != 0,
                lse2: (bits & (1 << 16)) != 0,
            }))
        }
        2 => {
            if (bits & !((1 << 26) - 1)) != 0 {
                return Err(CodecError::InvalidTag {
                    what: "X86_64Features",
                    raw: bits,
                });
            }
            Ok(CpuFeatures::X86_64(X86_64Features {
                sse3: (bits & (1 << 0)) != 0,
                ssse3: (bits & (1 << 1)) != 0,
                sse41: (bits & (1 << 2)) != 0,
                sse42: (bits & (1 << 3)) != 0,
                popcnt: (bits & (1 << 4)) != 0,
                bmi1: (bits & (1 << 5)) != 0,
                bmi2: (bits & (1 << 6)) != 0,
                lzcnt: (bits & (1 << 7)) != 0,
                f16c: (bits & (1 << 8)) != 0,
                avx: (bits & (1 << 9)) != 0,
                avx2: (bits & (1 << 10)) != 0,
                fma: (bits & (1 << 11)) != 0,
                avx512f: (bits & (1 << 12)) != 0,
                avx512bw: (bits & (1 << 13)) != 0,
                avx512dq: (bits & (1 << 14)) != 0,
                avx512vl: (bits & (1 << 15)) != 0,
                avx512vbmi: (bits & (1 << 16)) != 0,
                avx512vpopcntdq: (bits & (1 << 17)) != 0,
                xsave_xgetbv: (bits & (1 << 18)) != 0,
                avx_vnni: (bits & (1 << 19)) != 0,
                avx512_vnni: (bits & (1 << 20)) != 0,
                avx512_bf16: (bits & (1 << 21)) != 0,
                avx512_vbmi2: (bits & (1 << 22)) != 0,
                avx_ifma: (bits & (1 << 23)) != 0,
                avx512_ifma: (bits & (1 << 24)) != 0,
                cx16: (bits & (1 << 25)) != 0,
            }))
        }
        3 => {
            if (bits & !0x7FF) != 0 {
                return Err(CodecError::InvalidTag {
                    what: "WasmFeatures",
                    raw: bits,
                });
            }
            Ok(CpuFeatures::Wasm32(WasmFeatures {
                simd128: (bits & (1 << 0)) != 0,
                bulk_memory: (bits & (1 << 1)) != 0,
                sign_ext: (bits & (1 << 2)) != 0,
                nontrapping_fptoint: (bits & (1 << 3)) != 0,
                mutable_globals: (bits & (1 << 4)) != 0,
                multivalue: (bits & (1 << 5)) != 0,
                reference_types: (bits & (1 << 6)) != 0,
                tail_call: (bits & (1 << 7)) != 0,
                relaxed_simd: (bits & (1 << 8)) != 0,
                atomics: (bits & (1 << 9)) != 0,
                exception_handling: (bits & (1 << 10)) != 0,
            }))
        }
        _ => Err(CodecError::InvalidTag {
            what: "CpuFeatures",
            raw: tag as u32,
        }),
    }
}

// ===========================================================================
// Record encoders / decoders
// ===========================================================================

pub(super) fn encode_sig(w: &mut Writer, sig: &Signature) {
    w.u8(encode_cc(sig.calling_conv));
    w.bool(sig.variadic);
    w.uleb(sig.params.len() as u64);
    for &p in &sig.params {
        w.u16_le(p.raw());
    }
    w.uleb(sig.returns.len() as u64);
    for &r in &sig.returns {
        w.u16_le(r.raw());
    }
    // v2: ABI attributes (stored canonically; empty vectors mean "all plain").
    w.uleb(sig.param_attrs.len() as u64);
    for a in &sig.param_attrs {
        encode_param_attrs(w, *a);
    }
    w.uleb(sig.ret_attrs.len() as u64);
    for a in &sig.ret_attrs {
        w.u8(encode_abi_ext(a.ext));
    }
}

pub(super) fn encode_abi_ext(ext: AbiExt) -> u8 {
    match ext {
        AbiExt::None => 0,
        AbiExt::Zext => 1,
        AbiExt::Sext => 2,
    }
}

pub(super) fn decode_abi_ext(raw: u8) -> Result<AbiExt, CodecError> {
    match raw {
        0 => Ok(AbiExt::None),
        1 => Ok(AbiExt::Zext),
        2 => Ok(AbiExt::Sext),
        other => Err(CodecError::InvalidTag {
            what: "AbiExt",
            raw: u32::from(other),
        }),
    }
}

/// Param attr wire form: `u8` tag = `ext | (kind << 2)`; `ByVal` appends `uleb size, uleb align`.
pub(super) fn encode_param_attrs(w: &mut Writer, a: ParamAttrs) {
    let kind_tag: u8 = match a.kind {
        ParamKind::Plain => 0,
        ParamKind::SRet => 1,
        ParamKind::ByVal { .. } => 2,
        ParamKind::Block { last: false } => 3,
        ParamKind::Block { last: true } => 4,
    };
    w.u8(encode_abi_ext(a.ext) | (kind_tag << 2));
    if let ParamKind::ByVal { size, align } = a.kind {
        w.uleb(u64::from(size));
        w.uleb(u64::from(align));
    }
}

pub(super) fn decode_param_attrs(r: &mut Reader<'_>) -> Result<ParamAttrs, CodecError> {
    let tag = r.u8()?;
    let ext = decode_abi_ext(tag & 0b11)?;
    let kind = match tag >> 2 {
        0 => ParamKind::Plain,
        1 => ParamKind::SRet,
        2 => ParamKind::ByVal {
            size: r.uleb_u32()?,
            align: r.uleb_u32()?,
        },
        3 => ParamKind::Block { last: false },
        4 => ParamKind::Block { last: true },
        _ => {
            return Err(CodecError::InvalidTag {
                what: "ParamAttrs",
                raw: u32::from(tag),
            });
        }
    };
    Ok(ParamAttrs { ext, kind })
}

pub(super) fn decode_sig(r: &mut Reader<'_>) -> Result<Signature, CodecError> {
    let calling_conv = decode_cc(r.u8()?)?;
    let variadic = r.bool()?;
    let p_count = r.read_count("sig.params", MAX_VALUES, 2)?;
    let mut params = Vec::with_capacity(p_count);
    for _ in 0..p_count {
        let raw = r.u16_le()?;
        let ty = TypeId::from_raw(raw).ok_or(CodecError::InvalidTag {
            what: "TypeId",
            raw: raw as u32,
        })?;
        params.push(ty);
    }
    let r_count = r.read_count("sig.returns", 16, 2)?;
    let mut returns = Vec::with_capacity(r_count);
    for _ in 0..r_count {
        let raw = r.u16_le()?;
        let ty = TypeId::from_raw(raw).ok_or(CodecError::InvalidTag {
            what: "TypeId",
            raw: raw as u32,
        })?;
        returns.push(ty);
    }
    let pa_count = r.read_count("sig.param_attrs", MAX_VALUES, 1)?;
    let mut param_attrs = Vec::with_capacity(pa_count);
    for _ in 0..pa_count {
        param_attrs.push(decode_param_attrs(r)?);
    }
    let ra_count = r.read_count("sig.ret_attrs", 16, 1)?;
    let mut ret_attrs = Vec::with_capacity(ra_count);
    for _ in 0..ra_count {
        ret_attrs.push(RetAttrs {
            ext: decode_abi_ext(r.u8()?)?,
        });
    }
    // Attribute vectors are stored verbatim (the verifier enforces length / canonical form)
    // so `decode(encode(M)) == M` holds even for not-yet-verified modules.
    Ok(Signature {
        params,
        returns,
        calling_conv,
        variadic,
        param_attrs,
        ret_attrs,
    })
}

pub(super) fn encode_global_ref(w: &mut Writer, g: GlobalRef) {
    match g {
        GlobalRef::Data(d) => {
            w.u8(0);
            w.uleb(d.raw() as u64);
        }
        GlobalRef::Func(f) => {
            w.u8(1);
            w.uleb(f.raw() as u64);
        }
    }
}

pub(super) fn decode_global_ref(r: &mut Reader<'_>) -> Result<GlobalRef, CodecError> {
    match r.u8()? {
        0 => Ok(GlobalRef::Data(DataId::new(r.uleb_u32()?))),
        1 => Ok(GlobalRef::Func(FuncId::new(r.uleb_u32()?))),
        other => Err(CodecError::InvalidTag {
            what: "GlobalRef",
            raw: other as u32,
        }),
    }
}

