//! Hardened versioned binary codec (`WZIR` v2) with BLAKE3 integrity trailer,
//! indexed sections, LEB128 varint streams, and zero-panic anti-OOM decoding.

use core::fmt;
use std::collections::HashMap;

use wz_target::{
    Abi, Arch, Arm64Features, CallingConv, CpuFeatures, OptLevel, Os, TargetSpec, X86_64Features,
};

use crate::func::{
    Block, Function, FunctionMeta, Linkage, Region, RegionKind, StackSlot, ValueRange, Visibility,
};
use crate::ids::{BlockId, DataId, FuncId, InstId, RegionId, SlotId, ValueId};
use crate::inst::{
    AbiExt, AsmData, AsmOperandKind, AsmOptions, AtomicOrder, AtomicRmwOp, CallData, CallTarget,
    ConstData, EhAux, EhClause, FCmpPred, GlobalRef, ICmpPred, Inst, InstFlags, InstLink, Opcode,
    ParamAttrs, ParamKind, RetAttrs, ShuffleMask, Signature, SwitchData, TrapCode, ValueFlags,
    ValueMeta,
};
use crate::module::{
    DataObject, DataReloc, DataRelocKind, DataSection, ExternFunc, FuncAlias, FuncEntry, Module,
};
use crate::types::TypeId;

/// 4-byte wire magic prefix for Whizzler v2 IR binary streams.
pub const WZIR_MAGIC: [u8; 4] = *b"WZIR";
/// Supported `WZIR` format major version (`2`).
///
/// v2 added per-parameter / per-return ABI attributes to every encoded `Signature`.
/// v1 streams are rejected with [`CodecError::UnsupportedVersion`] rather than decoded
/// with "all plain" attributes: a v1 producer could not express `sret`/`byval`/`zext`/`sext`,
/// so silently treating its signatures as attribute-free would miscompile on AAPCS64.
pub const WZIR_VERSION_MAJOR: u16 = 2;
/// Supported `WZIR` format minor version (`0`).
pub const WZIR_VERSION_MINOR: u16 = 0;
/// Exact 8-byte little-endian header prefix: `b"WZIR\x02\x00\x00\x00"`.
pub const WZIR_HEADER_PREFIX: [u8; 8] = *b"WZIR\x02\x00\x00\x00";

const BLAKE3_TRAILER_LEN: usize = 32;
const FIXED_HEADER_LEN: usize = 8 + 4 + 4 + 8; // prefix(8) + flags(4) + section_count(4) + payload_size(8)
const SECTION_ENTRY_LEN: usize = 4 + 8 + 8; // kind(4) + offset(8) + len(8)

const SEC_STRINGS: u32 = 1;
const SEC_TARGET: u32 = 2;
const SEC_DATA: u32 = 3;
const SEC_EXTERNS: u32 = 4;
const SEC_FUNC_INDEX: u32 = 5;
const SEC_FUNC_BODIES: u32 = 6;
const SEC_ALIASES: u32 = 7;
const MIN_SECTIONS: u32 = 6;
const MAX_SECTIONS: u32 = 7;
// Optional trailing function extension flag byte (all 8 bits of `meta_bits` are assigned).
const FUNC_EXT_PARAM_DEREF: u8 = 1 << 0;

// Hard anti-OOM element count ceilings (always also gated by remaining byte bounds).
const MAX_STRINGS: usize = 1 << 22;
const MAX_FUNCS: usize = 1 << 20;
const MAX_DATA_OBJECTS: usize = 1 << 20;
const MAX_BLOCKS: usize = 1 << 20;
const MAX_INSTS: usize = 1 << 24;
const MAX_VALUES: usize = 1 << 24;
const MAX_OPERANDS: usize = 1 << 26;
const MAX_SLOTS: usize = 1 << 20;
const MAX_AUX: usize = 1 << 22;

/// Structured error returned by [`decode_module`] (zero panics on arbitrary inputs).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CodecError {
    /// Input buffer ended before expected header, section, or field completed.
    UnexpectedEof,
    /// Leading 4 bytes did not match `b"WZIR"`.
    InvalidMagic,
    /// Unsupported `(major, minor)` wire version.
    UnsupportedVersion { major: u16, minor: u16 },
    /// Non-zero reserved header flags.
    InvalidHeaderFlags(u32),
    /// Payload size field did not match actual payload length.
    PayloadSizeMismatch { declared: u64, actual: usize },
    /// BLAKE3 integrity trailer failed verification.
    ChecksumMismatch,
    /// Malformed, missing, duplicate, overlapping, or out-of-bounds section directory entry.
    InvalidSectionDirectory(String),
    /// Malformed or overflowing LEB128 varint.
    InvalidVarint,
    /// String table bytes were not valid UTF-8.
    InvalidUtf8,
    /// Out-of-bounds string table reference.
    StringIndexOutOfBounds(u32),
    /// Forged or excessive collection count rejected by anti-OOM cap.
    CountExceedsLimit { what: &'static str, count: u64 },
    /// Invalid enum discriminant or tag byte/word.
    InvalidTag { what: &'static str, raw: u32 },
    /// Invalid target specification combination.
    InvalidTarget(String),
    /// Structural index or invariant violation inside a decoded record.
    InvalidRecord(String),
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => f.write_str("unexpected EOF in WZIR stream"),
            Self::InvalidMagic => f.write_str("invalid WZIR magic header"),
            Self::UnsupportedVersion { major, minor } => {
                write!(f, "unsupported WZIR version {major}.{minor}")
            }
            Self::InvalidHeaderFlags(fl) => write!(f, "invalid WZIR header flags {fl:#x}"),
            Self::PayloadSizeMismatch { declared, actual } => {
                write!(
                    f,
                    "payload size mismatch: header={declared}, actual={actual}"
                )
            }
            Self::ChecksumMismatch => f.write_str("WZIR BLAKE3 integrity checksum mismatch"),
            Self::InvalidSectionDirectory(msg) => {
                write!(f, "invalid WZIR section directory: {msg}")
            }
            Self::InvalidVarint => f.write_str("invalid or overflowing LEB128 varint"),
            Self::InvalidUtf8 => f.write_str("invalid UTF-8 in WZIR string table"),
            Self::StringIndexOutOfBounds(i) => write!(f, "string index {i} out of bounds"),
            Self::CountExceedsLimit { what, count } => {
                write!(f, "{what} count {count} exceeds safety limit")
            }
            Self::InvalidTag { what, raw } => write!(f, "invalid {what} tag {raw}"),
            Self::InvalidTarget(msg) => write!(f, "invalid target spec: {msg}"),
            Self::InvalidRecord(msg) => write!(f, "invalid WZIR record: {msg}"),
        }
    }
}

impl std::error::Error for CodecError {}

// ===========================================================================
// Low-level deterministic encoder / zero-panic checked decoder primitives
// ===========================================================================

struct StringInterner<'a> {
    strings: Vec<&'a str>,
    map: HashMap<&'a str, u32>,
}

impl<'a> StringInterner<'a> {
    fn new() -> Self {
        Self {
            strings: Vec::new(),
            map: HashMap::new(),
        }
    }

    fn intern(&mut self, s: &'a str) -> u32 {
        if let Some(&id) = self.map.get(s) {
            return id;
        }
        let id = self.strings.len() as u32;
        self.strings.push(s);
        self.map.insert(s, id);
        id
    }
}

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }

    fn u16_le(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u32_le(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u64_le(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn i64_le(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u128_le(&mut self, v: u128) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn i128_le(&mut self, v: i128) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn uleb(&mut self, mut v: u64) {
        loop {
            let mut byte = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                byte |= 0x80;
            }
            self.buf.push(byte);
            if v == 0 {
                break;
            }
        }
    }

    fn bytes(&mut self, slice: &[u8]) {
        self.buf.extend_from_slice(slice);
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], CodecError> {
        let end = self.pos.checked_add(n).ok_or(CodecError::UnexpectedEof)?;
        if end > self.data.len() {
            return Err(CodecError::UnexpectedEof);
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, CodecError> {
        Ok(self.take(1)?[0])
    }

    fn bool(&mut self) -> Result<bool, CodecError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(CodecError::InvalidTag {
                what: "bool",
                raw: other as u32,
            }),
        }
    }

    fn u16_le(&mut self) -> Result<u16, CodecError> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn u32_le(&mut self) -> Result<u32, CodecError> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn u64_le(&mut self) -> Result<u64, CodecError> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn i64_le(&mut self) -> Result<i64, CodecError> {
        Ok(self.u64_le()? as i64)
    }

    fn u128_le(&mut self) -> Result<u128, CodecError> {
        let s = self.take(16)?;
        let mut arr = [0u8; 16];
        arr.copy_from_slice(s);
        Ok(u128::from_le_bytes(arr))
    }

    fn i128_le(&mut self) -> Result<i128, CodecError> {
        Ok(self.u128_le()? as i128)
    }

    fn uleb(&mut self) -> Result<u64, CodecError> {
        let mut result: u64 = 0;
        let mut shift: u32 = 0;
        for _ in 0..10 {
            let byte = self.u8()?;
            let low = (byte & 0x7F) as u64;
            if shift == 63 && low > 1 {
                return Err(CodecError::InvalidVarint);
            }
            result |= low << shift;
            if (byte & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err(CodecError::InvalidVarint)
    }

    fn uleb_u32(&mut self) -> Result<u32, CodecError> {
        let v = self.uleb()?;
        u32::try_from(v).map_err(|_| CodecError::InvalidVarint)
    }

    fn uleb_u16(&mut self) -> Result<u16, CodecError> {
        let v = self.uleb()?;
        u16::try_from(v).map_err(|_| CodecError::InvalidVarint)
    }

    fn read_count(
        &mut self,
        what: &'static str,
        max_limit: usize,
        min_bytes_per_item: usize,
    ) -> Result<usize, CodecError> {
        let raw = self.uleb()?;
        let count =
            usize::try_from(raw).map_err(|_| CodecError::CountExceedsLimit { what, count: raw })?;
        if count > max_limit {
            return Err(CodecError::CountExceedsLimit { what, count: raw });
        }
        if min_bytes_per_item > 0 {
            let min_total = count
                .checked_mul(min_bytes_per_item)
                .ok_or(CodecError::CountExceedsLimit { what, count: raw })?;
            if min_total > self.remaining() {
                return Err(CodecError::UnexpectedEof);
            }
        }
        Ok(count)
    }

    fn read_str<'s>(&mut self, strings: &'s [String]) -> Result<&'s str, CodecError> {
        let idx = self.uleb_u32()?;
        strings
            .get(idx as usize)
            .map(String::as_str)
            .ok_or(CodecError::StringIndexOutOfBounds(idx))
    }

    fn ensure_eof(&self, what: &str) -> Result<(), CodecError> {
        if self.remaining() != 0 {
            return Err(CodecError::InvalidRecord(format!(
                "{what} has {} trailing unread byte(s)",
                self.remaining()
            )));
        }
        Ok(())
    }
}

// ===========================================================================
// Authoritative wz-target wire tag mappings
// ===========================================================================

fn encode_arch(a: Arch) -> u8 {
    match a {
        Arch::AArch64 => 1,
        Arch::X86_64 => 2,
    }
}

fn decode_arch(raw: u8) -> Result<Arch, CodecError> {
    match raw {
        1 => Ok(Arch::AArch64),
        2 => Ok(Arch::X86_64),
        _ => Err(CodecError::InvalidTag {
            what: "Arch",
            raw: raw as u32,
        }),
    }
}

fn encode_os(os: Os) -> u8 {
    match os {
        Os::MacOs => 1,
        Os::Linux => 2,
        Os::Windows => 3,
    }
}

fn decode_os(raw: u8) -> Result<Os, CodecError> {
    match raw {
        1 => Ok(Os::MacOs),
        2 => Ok(Os::Linux),
        3 => Ok(Os::Windows),
        _ => Err(CodecError::InvalidTag {
            what: "Os",
            raw: raw as u32,
        }),
    }
}

fn encode_abi(abi: Abi) -> u8 {
    match abi {
        Abi::Default => 0,
        Abi::Gnu => 1,
        Abi::Musl => 2,
        Abi::Msvc => 3,
    }
}

fn decode_abi(raw: u8) -> Result<Abi, CodecError> {
    match raw {
        0 => Ok(Abi::Default),
        1 => Ok(Abi::Gnu),
        2 => Ok(Abi::Musl),
        3 => Ok(Abi::Msvc),
        _ => Err(CodecError::InvalidTag {
            what: "Abi",
            raw: raw as u32,
        }),
    }
}

fn encode_cc(cc: CallingConv) -> u8 {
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
    }
}

fn decode_cc(raw: u8) -> Result<CallingConv, CodecError> {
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
        _ => Err(CodecError::InvalidTag {
            what: "CallingConv",
            raw: raw as u32,
        }),
    }
}

fn encode_opt_level(level: OptLevel) -> u8 {
    match level {
        OptLevel::None => 0,
        OptLevel::Less => 1,
        OptLevel::Default => 2,
        OptLevel::Aggressive => 3,
        OptLevel::Size => 4,
        OptLevel::MinSize => 5,
    }
}

fn decode_opt_level(raw: u8) -> Result<OptLevel, CodecError> {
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

fn encode_cpu_features(w: &mut Writer, f: CpuFeatures) {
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
            w.u32_le(bits);
        }
    }
}

fn decode_cpu_features(r: &mut Reader<'_>) -> Result<CpuFeatures, CodecError> {
    let tag = r.u8()?;
    let bits = r.u32_le()?;
    match tag {
        1 => {
            if (bits & !0x7F) != 0 {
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
            }))
        }
        2 => {
            if (bits & !((1 << 19) - 1)) != 0 {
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

fn encode_sig(w: &mut Writer, sig: &Signature) {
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

fn encode_abi_ext(ext: AbiExt) -> u8 {
    match ext {
        AbiExt::None => 0,
        AbiExt::Zext => 1,
        AbiExt::Sext => 2,
    }
}

fn decode_abi_ext(raw: u8) -> Result<AbiExt, CodecError> {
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
fn encode_param_attrs(w: &mut Writer, a: ParamAttrs) {
    let kind_tag: u8 = match a.kind {
        ParamKind::Plain => 0,
        ParamKind::SRet => 1,
        ParamKind::ByVal { .. } => 2,
    };
    w.u8(encode_abi_ext(a.ext) | (kind_tag << 2));
    if let ParamKind::ByVal { size, align } = a.kind {
        w.uleb(u64::from(size));
        w.uleb(u64::from(align));
    }
}

fn decode_param_attrs(r: &mut Reader<'_>) -> Result<ParamAttrs, CodecError> {
    let tag = r.u8()?;
    let ext = decode_abi_ext(tag & 0b11)?;
    let kind = match tag >> 2 {
        0 => ParamKind::Plain,
        1 => ParamKind::SRet,
        2 => ParamKind::ByVal {
            size: r.uleb_u32()?,
            align: r.uleb_u32()?,
        },
        _ => {
            return Err(CodecError::InvalidTag {
                what: "ParamAttrs",
                raw: u32::from(tag),
            });
        }
    };
    Ok(ParamAttrs { ext, kind })
}

fn decode_sig(r: &mut Reader<'_>) -> Result<Signature, CodecError> {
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

fn encode_global_ref(w: &mut Writer, g: GlobalRef) {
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

fn decode_global_ref(r: &mut Reader<'_>) -> Result<GlobalRef, CodecError> {
    match r.u8()? {
        0 => Ok(GlobalRef::Data(DataId::new(r.uleb_u32()?))),
        1 => Ok(GlobalRef::Func(FuncId::new(r.uleb_u32()?))),
        other => Err(CodecError::InvalidTag {
            what: "GlobalRef",
            raw: other as u32,
        }),
    }
}

fn encode_function<'a>(w: &mut Writer, func: &'a Function, interner: &mut StringInterner<'a>) {
    w.uleb(func.id.raw() as u64);
    let name_id = interner.intern(&func.name);
    w.uleb(name_id as u64);
    encode_sig(w, &func.sig);

    // FunctionMeta
    w.u8(encode_opt_level(func.meta.opt_level));
    w.u8(encode_cc(func.meta.calling_conv));
    encode_cpu_features(w, func.meta.target_features);
    let mut meta_bits = 0u8;
    if func.meta.cold {
        meta_bits |= 1 << 0;
    }
    if func.meta.inline_hint {
        meta_bits |= 1 << 1;
    }
    if func.meta.no_inline {
        meta_bits |= 1 << 2;
    }
    if func.meta.always_inline {
        meta_bits |= 1 << 3;
    }
    if func.meta.address_significant {
        meta_bits |= 1 << 4;
    }
    if func.meta.personality.is_some() {
        meta_bits |= 1 << 5;
    }
    if !func.branch_weights.is_empty() {
        meta_bits |= 1 << 6;
    }
    if !func.value_ranges.is_empty() {
        meta_bits |= 1 << 7;
    }
    w.u8(meta_bits);
    if let Some(p) = func.meta.personality {
        w.uleb(p.raw() as u64);
    }
    w.u8(func.meta.linkage as u8);
    w.u8(func.meta.visibility as u8);

    // Params
    w.uleb(func.params.len() as u64);
    for &p in &func.params {
        w.uleb(p.raw() as u64);
    }

    // Slots
    w.uleb(func.slots.len() as u64);
    for slot in &func.slots {
        w.uleb(slot.size as u64);
        w.uleb(slot.align as u64);
        let mut sb = u8::from(slot.addr_taken);
        if slot.name.is_some() {
            sb |= 2;
        }
        w.u8(sb);
        if let Some(ref name) = slot.name {
            let sid = interner.intern(name);
            w.uleb(sid as u64);
        }
    }

    // Regions
    w.uleb(func.regions.len() as u64);
    for reg in &func.regions {
        w.uleb(reg.id.raw() as u64);
        w.uleb(reg.parent.raw() as u64);
        match &reg.kind {
            RegionKind::Loop {
                header,
                latches,
                depth,
            } => {
                w.u8(0);
                w.uleb(header.raw() as u64);
                w.uleb(*depth as u64);
                w.uleb(latches.len() as u64);
                for &l in latches {
                    w.uleb(l.raw() as u64);
                }
            }
            RegionKind::Cold => {
                w.u8(1);
            }
            RegionKind::EhScope {
                pad_inst,
                is_funclet,
            } => {
                w.u8(2);
                w.uleb(pad_inst.raw() as u64);
                w.bool(*is_funclet);
            }
        }
    }

    // Blocks
    w.uleb(func.blocks.len() as u64);
    for blk in &func.blocks {
        w.uleb(blk.first_inst.raw() as u64);
        w.uleb(blk.last_inst.raw() as u64);
        w.uleb(blk.region.raw() as u64);
        w.bool(blk.cold);
    }

    // Values
    w.uleb(func.values.len() as u64);
    for v in &func.values {
        w.uleb(v.def as u64);
        w.u16_le(v.ty.raw());
        w.u16_le(v.flags.raw());
    }

    // Instructions + links
    w.uleb(func.insts.len() as u64);
    for (inst, link) in func.insts.iter().zip(func.inst_links.iter()) {
        w.u16_le(inst.op as u16);
        w.u16_le(inst.flags.raw());
        w.uleb(inst.result.raw() as u64);
        w.uleb(inst.ops_start as u64);
        w.uleb(inst.ops_len as u64);
        w.u16_le(inst.aux);
        w.uleb(link.prev.raw() as u64);
        w.uleb(link.next.raw() as u64);
        w.uleb(link.block.raw() as u64);
    }

    // Operand pool
    w.uleb(func.operand_pool.len() as u64);
    for &word in &func.operand_pool {
        w.uleb(word as u64);
    }

    // Aux consts
    w.uleb(func.aux_consts.len() as u64);
    for c in &func.aux_consts {
        match *c {
            ConstData::Int(v) => {
                w.u8(0);
                w.u128_le(v);
            }
            ConstData::Float(bits) => {
                w.u8(1);
                w.u128_le(bits);
            }
            ConstData::Vec { bytes, len } => {
                w.u8(2);
                w.u8(len);
                w.bytes(&bytes[..(len as usize).min(64)]);
            }
        }
    }

    // Aux calls
    w.uleb(func.aux_calls.len() as u64);
    for call in &func.aux_calls {
        match &call.target {
            CallTarget::Direct(fid) => {
                w.u8(0);
                w.uleb(fid.raw() as u64);
            }
            CallTarget::Indirect(sig) => {
                w.u8(1);
                encode_sig(w, sig);
            }
        }
        let mut cbits = 0u8;
        if call.fixed_arg_count.is_some() {
            cbits |= 1;
        }
        if call.funclet.is_some() {
            cbits |= 2;
        }
        w.u8(cbits);
        if let Some(fc) = call.fixed_arg_count {
            w.u16_le(fc);
        }
        if let Some(ft) = call.funclet {
            w.uleb(ft.raw() as u64);
        }
    }

    // Aux switches
    w.uleb(func.aux_switches.len() as u64);
    for sw in &func.aux_switches {
        w.uleb(sw.cases.len() as u64);
        for &(k, bb) in &sw.cases {
            w.u128_le(k);
            w.uleb(bb.raw() as u64);
        }
    }

    // Aux EH
    w.uleb(func.aux_eh.len() as u64);
    for eh in &func.aux_eh {
        match eh {
            EhAux::LandingPad {
                personality,
                is_cleanup,
                clauses,
            } => {
                w.u8(0);
                w.uleb(personality.raw() as u64);
                w.bool(*is_cleanup);
                w.uleb(clauses.len() as u64);
                for cl in clauses {
                    match cl {
                        EhClause::Catch(g) => {
                            w.u8(0);
                            encode_global_ref(w, *g);
                        }
                        EhClause::CatchAll => {
                            w.u8(1);
                        }
                        EhClause::Filter(gs) => {
                            w.u8(2);
                            w.uleb(gs.len() as u64);
                            for &g in gs {
                                encode_global_ref(w, g);
                            }
                        }
                    }
                }
            }
            EhAux::CatchSwitch {
                parent_pad,
                handlers,
                unwind_dest,
            } => {
                w.u8(1);
                let mut ebits = 0u8;
                if parent_pad.is_some() {
                    ebits |= 1;
                }
                if unwind_dest.is_some() {
                    ebits |= 2;
                }
                w.u8(ebits);
                if let Some(p) = *parent_pad {
                    w.uleb(p.raw() as u64);
                }
                if let Some(u) = *unwind_dest {
                    w.uleb(u.raw() as u64);
                }
                w.uleb(handlers.len() as u64);
                for &h in handlers {
                    w.uleb(h.raw() as u64);
                }
            }
        }
    }

    // Aux shuffles
    w.uleb(func.aux_shuffles.len() as u64);
    for sm in &func.aux_shuffles {
        w.u8(sm.len);
        w.bytes(sm.as_slice());
    }

    // Aux asm
    w.uleb(func.aux_asm.len() as u64);
    for asm in &func.aux_asm {
        let tid = interner.intern(&asm.template);
        w.uleb(tid as u64);
        w.uleb(asm.operands.len() as u64);
        for op in &asm.operands {
            match op {
                AsmOperandKind::In { constraint, value } => {
                    w.u8(0);
                    let cid = interner.intern(constraint);
                    w.uleb(cid as u64);
                    w.uleb(value.raw() as u64);
                }
                AsmOperandKind::Out { constraint, ty } => {
                    w.u8(1);
                    let cid = interner.intern(constraint);
                    w.uleb(cid as u64);
                    w.u16_le(ty.raw());
                }
                AsmOperandKind::InOut {
                    constraint,
                    in_value,
                    out_ty,
                } => {
                    w.u8(2);
                    let cid = interner.intern(constraint);
                    w.uleb(cid as u64);
                    w.uleb(in_value.raw() as u64);
                    w.u16_le(out_ty.raw());
                }
                AsmOperandKind::LateOut { constraint, ty } => {
                    w.u8(3);
                    let cid = interner.intern(constraint);
                    w.uleb(cid as u64);
                    w.u16_le(ty.raw());
                }
                AsmOperandKind::InLateOut {
                    constraint,
                    in_value,
                    out_ty,
                } => {
                    w.u8(4);
                    let cid = interner.intern(constraint);
                    w.uleb(cid as u64);
                    w.uleb(in_value.raw() as u64);
                    w.u16_le(out_ty.raw());
                }
                AsmOperandKind::Sym(g) => {
                    w.u8(5);
                    encode_global_ref(w, *g);
                }
                AsmOperandKind::Const(v) => {
                    w.u8(6);
                    w.i128_le(*v);
                }
            }
        }
        w.uleb(asm.clobbers.len() as u64);
        for cl in &asm.clobbers {
            let cid = interner.intern(cl);
            w.uleb(cid as u64);
        }
        let mut obits = 0u8;
        if asm.options.pure_asm {
            obits |= 1 << 0;
        }
        if asm.options.nomem {
            obits |= 1 << 1;
        }
        if asm.options.readonly {
            obits |= 1 << 2;
        }
        if asm.options.preserves_flags {
            obits |= 1 << 3;
        }
        if asm.options.noreturn {
            obits |= 1 << 4;
        }
        if asm.options.nostack {
            obits |= 1 << 5;
        }
        if asm.options.att_syntax {
            obits |= 1 << 6;
        }
        if asm.options.may_unwind {
            obits |= 1 << 7;
        }
        w.u8(obits);
    }

    // Optional branch weights (bit 6 of meta_bits)
    if !func.branch_weights.is_empty() {
        w.uleb(func.branch_weights.len() as u64);
        for &(bb, tw, fw) in &func.branch_weights {
            w.uleb(bb.raw() as u64);
            w.u32_le(tw);
            w.u32_le(fw);
        }
    }

    // Optional value ranges (bit 7 of meta_bits)
    if !func.value_ranges.is_empty() {
        w.uleb(func.value_ranges.len() as u64);
        for &(vid, range) in &func.value_ranges {
            w.uleb(vid.raw() as u64);
            w.u128_le(range.lo);
            w.u128_le(range.hi);
        }
    }

    // Optional trailing extension block (omitted completely when empty so existing
    // WZIR v2 streams without `param_deref` remain bit-identical).
    if !func.param_deref.is_empty() {
        w.u8(FUNC_EXT_PARAM_DEREF);
        w.uleb(func.param_deref.len() as u64);
        for &(param_idx, bytes, align) in &func.param_deref {
            w.uleb(param_idx as u64);
            w.uleb(bytes as u64);
            w.uleb(align as u64);
        }
    }
}

fn decode_function(
    r: &mut Reader<'_>,
    strings: &[String],
    num_funcs: usize,
    num_data: usize,
) -> Result<Function, CodecError> {
    let id = FuncId::new(r.uleb_u32()?);
    let name = r.read_str(strings)?.to_owned();
    let sig = decode_sig(r)?;

    // FunctionMeta
    let opt_level = decode_opt_level(r.u8()?)?;
    let calling_conv = decode_cc(r.u8()?)?;
    let target_features = decode_cpu_features(r)?;
    let meta_bits = r.u8()?;
    let has_branch_weights = (meta_bits & (1 << 6)) != 0;
    let has_value_ranges = (meta_bits & (1 << 7)) != 0;
    let personality = if (meta_bits & (1 << 5)) != 0 {
        Some(FuncId::new(r.uleb_u32()?))
    } else {
        None
    };
    let linkage_raw = r.u8()?;
    let linkage = Linkage::from_u8(linkage_raw).ok_or(CodecError::InvalidTag {
        what: "Linkage",
        raw: linkage_raw as u32,
    })?;
    let vis_raw = r.u8()?;
    let visibility = Visibility::from_u8(vis_raw).ok_or(CodecError::InvalidTag {
        what: "Visibility",
        raw: vis_raw as u32,
    })?;
    let meta = FunctionMeta {
        opt_level,
        calling_conv,
        target_features,
        cold: (meta_bits & (1 << 0)) != 0,
        inline_hint: (meta_bits & (1 << 1)) != 0,
        no_inline: (meta_bits & (1 << 2)) != 0,
        always_inline: (meta_bits & (1 << 3)) != 0,
        address_significant: (meta_bits & (1 << 4)) != 0,
        personality,
        linkage,
        visibility,
        pin_identity: false,
    };

    // Params
    let param_count = r.read_count("func.params", MAX_VALUES, 1)?;
    let mut params = Vec::with_capacity(param_count);
    for _ in 0..param_count {
        params.push(ValueId::new(r.uleb_u32()?));
    }

    // Slots
    let slot_count = r.read_count("func.slots", MAX_SLOTS, 3)?;
    let mut slots = Vec::with_capacity(slot_count);
    for _ in 0..slot_count {
        let size = r.uleb_u32()?;
        let align = r.uleb_u32()?;
        let sb = r.u8()?;
        if (sb & !0x03) != 0 {
            return Err(CodecError::InvalidTag {
                what: "StackSlot.bits",
                raw: sb as u32,
            });
        }
        let addr_taken = (sb & 1) != 0;
        let name = if (sb & 2) != 0 {
            Some(r.read_str(strings)?.to_owned())
        } else {
            None
        };
        slots.push(StackSlot {
            size,
            align,
            addr_taken,
            name,
        });
    }

    // Regions
    let region_count = r.read_count("func.regions", MAX_BLOCKS, 3)?;
    let mut regions = Vec::with_capacity(region_count);
    for _ in 0..region_count {
        let rid = RegionId::new(r.uleb_u32()?);
        let parent = RegionId::new(r.uleb_u32()?);
        let kind_tag = r.u8()?;
        let kind = match kind_tag {
            0 => {
                let header = BlockId::new(r.uleb_u32()?);
                let depth = r.uleb_u16()?;
                let lc = r.read_count("region.latches", MAX_BLOCKS, 1)?;
                let mut latches = Vec::with_capacity(lc);
                for _ in 0..lc {
                    latches.push(BlockId::new(r.uleb_u32()?));
                }
                RegionKind::Loop {
                    header,
                    latches,
                    depth,
                }
            }
            1 => RegionKind::Cold,
            2 => {
                let pad_inst = InstId::new(r.uleb_u32()?);
                let is_funclet = r.bool()?;
                RegionKind::EhScope {
                    pad_inst,
                    is_funclet,
                }
            }
            _ => {
                return Err(CodecError::InvalidTag {
                    what: "RegionKind",
                    raw: kind_tag as u32,
                });
            }
        };
        regions.push(Region {
            id: rid,
            parent,
            kind,
        });
    }

    // Blocks
    let block_count = r.read_count("func.blocks", MAX_BLOCKS, 4)?;
    let mut blocks = Vec::with_capacity(block_count);
    for _ in 0..block_count {
        let first_inst = InstId::new(r.uleb_u32()?);
        let last_inst = InstId::new(r.uleb_u32()?);
        let region = RegionId::new(r.uleb_u32()?);
        let cold = r.bool()?;
        blocks.push(Block {
            first_inst,
            last_inst,
            pred_start: 0,
            pred_len: 0,
            succ_len: 0,
            succ_start: 0,
            region,
            cold,
        });
    }

    // Values
    let val_count = r.read_count("func.values", MAX_VALUES, 5)?;
    let mut values = Vec::with_capacity(val_count);
    for _ in 0..val_count {
        let def = r.uleb_u32()?;
        let ty_raw = r.u16_le()?;
        let ty = TypeId::from_raw(ty_raw).ok_or(CodecError::InvalidTag {
            what: "TypeId",
            raw: ty_raw as u32,
        })?;
        let flags = ValueFlags(r.u16_le()?);
        values.push(ValueMeta { def, ty, flags });
    }

    // Insts + InstLinks
    let inst_count = r.read_count("func.insts", MAX_INSTS, 12)?;
    let mut insts = Vec::with_capacity(inst_count);
    let mut inst_links = Vec::with_capacity(inst_count);
    for _ in 0..inst_count {
        let op_raw = r.u16_le()?;
        let op = Opcode::from_u16(op_raw).ok_or(CodecError::InvalidTag {
            what: "Opcode",
            raw: op_raw as u32,
        })?;
        let flags = InstFlags(r.u16_le()?);
        let result = ValueId::new(r.uleb_u32()?);
        let ops_start = r.uleb_u32()?;
        let ops_len = r.uleb_u16()?;
        let aux = r.u16_le()?;
        let prev = InstId::new(r.uleb_u32()?);
        let next = InstId::new(r.uleb_u32()?);
        let block = BlockId::new(r.uleb_u32()?);
        insts.push(Inst {
            op,
            flags,
            result,
            ops_start,
            ops_len,
            aux,
        });
        inst_links.push(InstLink { prev, next, block });
    }

    // Operand pool
    let op_count = r.read_count("func.operand_pool", MAX_OPERANDS, 1)?;
    let mut operand_pool = Vec::with_capacity(op_count);
    for _ in 0..op_count {
        operand_pool.push(r.uleb_u32()?);
    }

    // Aux consts
    let const_count = r.read_count("func.aux_consts", MAX_AUX, 2)?;
    let mut aux_consts = Vec::with_capacity(const_count);
    for _ in 0..const_count {
        let tag = r.u8()?;
        let c = match tag {
            0 => ConstData::Int(r.u128_le()?),
            1 => ConstData::Float(r.u128_le()?),
            2 => {
                let len = r.u8()?;
                if len != 16 && len != 32 && len != 64 {
                    return Err(CodecError::InvalidRecord(format!(
                        "ConstData::Vec length {len} must be 16, 32, or 64"
                    )));
                }
                let raw = r.take(len as usize)?;
                let mut bytes = [0u8; 64];
                bytes[..len as usize].copy_from_slice(raw);
                ConstData::Vec { bytes, len }
            }
            _ => {
                return Err(CodecError::InvalidTag {
                    what: "ConstData",
                    raw: tag as u32,
                });
            }
        };
        aux_consts.push(c);
    }

    // Aux calls
    let call_count = r.read_count("func.aux_calls", MAX_AUX, 3)?;
    let mut aux_calls = Vec::with_capacity(call_count);
    for _ in 0..call_count {
        let t_tag = r.u8()?;
        let target = match t_tag {
            0 => CallTarget::Direct(FuncId::new(r.uleb_u32()?)),
            1 => CallTarget::Indirect(decode_sig(r)?),
            _ => {
                return Err(CodecError::InvalidTag {
                    what: "CallTarget",
                    raw: t_tag as u32,
                });
            }
        };
        let cbits = r.u8()?;
        if (cbits & !0x03) != 0 {
            return Err(CodecError::InvalidTag {
                what: "CallData.bits",
                raw: cbits as u32,
            });
        }
        let fixed_arg_count = if (cbits & 1) != 0 {
            Some(r.u16_le()?)
        } else {
            None
        };
        let funclet = if (cbits & 2) != 0 {
            Some(ValueId::new(r.uleb_u32()?))
        } else {
            None
        };
        aux_calls.push(CallData {
            target,
            fixed_arg_count,
            funclet,
        });
    }

    // Aux switches
    let sw_count = r.read_count("func.aux_switches", MAX_AUX, 1)?;
    let mut aux_switches = Vec::with_capacity(sw_count);
    for _ in 0..sw_count {
        let cc = r.read_count("switch.cases", MAX_BLOCKS, 17)?;
        let mut cases = Vec::with_capacity(cc);
        for _ in 0..cc {
            let k = r.u128_le()?;
            let bb = BlockId::new(r.uleb_u32()?);
            cases.push((k, bb));
        }
        aux_switches.push(SwitchData { cases });
    }

    // Aux EH
    let eh_count = r.read_count("func.aux_eh", MAX_AUX, 2)?;
    let mut aux_eh = Vec::with_capacity(eh_count);
    for _ in 0..eh_count {
        let tag = r.u8()?;
        let rec = match tag {
            0 => {
                let personality = FuncId::new(r.uleb_u32()?);
                let is_cleanup = r.bool()?;
                let cl_count = r.read_count("eh.clauses", MAX_AUX, 1)?;
                let mut clauses = Vec::with_capacity(cl_count);
                for _ in 0..cl_count {
                    let ctag = r.u8()?;
                    let cl = match ctag {
                        0 => EhClause::Catch(decode_global_ref(r)?),
                        1 => EhClause::CatchAll,
                        2 => {
                            let fc = r.read_count("eh.filter", MAX_AUX, 2)?;
                            let mut gs = Vec::with_capacity(fc);
                            for _ in 0..fc {
                                gs.push(decode_global_ref(r)?);
                            }
                            EhClause::Filter(gs)
                        }
                        _ => {
                            return Err(CodecError::InvalidTag {
                                what: "EhClause",
                                raw: ctag as u32,
                            });
                        }
                    };
                    clauses.push(cl);
                }
                EhAux::LandingPad {
                    personality,
                    is_cleanup,
                    clauses,
                }
            }
            1 => {
                let ebits = r.u8()?;
                if (ebits & !0x03) != 0 {
                    return Err(CodecError::InvalidTag {
                        what: "CatchSwitch.bits",
                        raw: ebits as u32,
                    });
                }
                let parent_pad = if (ebits & 1) != 0 {
                    Some(ValueId::new(r.uleb_u32()?))
                } else {
                    None
                };
                let unwind_dest = if (ebits & 2) != 0 {
                    Some(BlockId::new(r.uleb_u32()?))
                } else {
                    None
                };
                let hc = r.read_count("catchswitch.handlers", MAX_BLOCKS, 1)?;
                let mut handlers = Vec::with_capacity(hc);
                for _ in 0..hc {
                    handlers.push(BlockId::new(r.uleb_u32()?));
                }
                EhAux::CatchSwitch {
                    parent_pad,
                    handlers,
                    unwind_dest,
                }
            }
            _ => {
                return Err(CodecError::InvalidTag {
                    what: "EhAux",
                    raw: tag as u32,
                });
            }
        };
        aux_eh.push(rec);
    }

    // Aux shuffles
    let shuf_count = r.read_count("func.aux_shuffles", MAX_AUX, 1)?;
    let mut aux_shuffles = Vec::with_capacity(shuf_count);
    for _ in 0..shuf_count {
        let len = r.u8()?;
        if len > 64 {
            return Err(CodecError::InvalidRecord(format!(
                "ShuffleMask len {len} > 64"
            )));
        }
        let raw = r.take(len as usize)?;
        let mut lanes = [0u8; 64];
        lanes[..len as usize].copy_from_slice(raw);
        aux_shuffles.push(ShuffleMask { lanes, len });
    }

    // Aux asm
    let asm_count = r.read_count("func.aux_asm", MAX_AUX, 4)?;
    let mut aux_asm = Vec::with_capacity(asm_count);
    for _ in 0..asm_count {
        let template = r.read_str(strings)?.to_owned();
        let oc = r.read_count("asm.operands", MAX_AUX, 1)?;
        let mut operands = Vec::with_capacity(oc);
        for _ in 0..oc {
            let otag = r.u8()?;
            let op = match otag {
                0 => AsmOperandKind::In {
                    constraint: r.read_str(strings)?.to_owned(),
                    value: ValueId::new(r.uleb_u32()?),
                },
                1 => {
                    let constraint = r.read_str(strings)?.to_owned();
                    let raw = r.u16_le()?;
                    let ty = TypeId::from_raw(raw).ok_or(CodecError::InvalidTag {
                        what: "TypeId",
                        raw: raw as u32,
                    })?;
                    AsmOperandKind::Out { constraint, ty }
                }
                2 => {
                    let constraint = r.read_str(strings)?.to_owned();
                    let in_value = ValueId::new(r.uleb_u32()?);
                    let raw = r.u16_le()?;
                    let out_ty = TypeId::from_raw(raw).ok_or(CodecError::InvalidTag {
                        what: "TypeId",
                        raw: raw as u32,
                    })?;
                    AsmOperandKind::InOut {
                        constraint,
                        in_value,
                        out_ty,
                    }
                }
                3 => {
                    let constraint = r.read_str(strings)?.to_owned();
                    let raw = r.u16_le()?;
                    let ty = TypeId::from_raw(raw).ok_or(CodecError::InvalidTag {
                        what: "TypeId",
                        raw: raw as u32,
                    })?;
                    AsmOperandKind::LateOut { constraint, ty }
                }
                4 => {
                    let constraint = r.read_str(strings)?.to_owned();
                    let in_value = ValueId::new(r.uleb_u32()?);
                    let raw = r.u16_le()?;
                    let out_ty = TypeId::from_raw(raw).ok_or(CodecError::InvalidTag {
                        what: "TypeId",
                        raw: raw as u32,
                    })?;
                    AsmOperandKind::InLateOut {
                        constraint,
                        in_value,
                        out_ty,
                    }
                }
                5 => AsmOperandKind::Sym(decode_global_ref(r)?),
                6 => AsmOperandKind::Const(r.i128_le()?),
                _ => {
                    return Err(CodecError::InvalidTag {
                        what: "AsmOperandKind",
                        raw: otag as u32,
                    });
                }
            };
            operands.push(op);
        }
        let cc = r.read_count("asm.clobbers", MAX_AUX, 1)?;
        let mut clobbers = Vec::with_capacity(cc);
        for _ in 0..cc {
            clobbers.push(r.read_str(strings)?.to_owned());
        }
        let obits = r.u8()?;
        let options = AsmOptions {
            pure_asm: (obits & (1 << 0)) != 0,
            nomem: (obits & (1 << 1)) != 0,
            readonly: (obits & (1 << 2)) != 0,
            preserves_flags: (obits & (1 << 3)) != 0,
            noreturn: (obits & (1 << 4)) != 0,
            nostack: (obits & (1 << 5)) != 0,
            att_syntax: (obits & (1 << 6)) != 0,
            may_unwind: (obits & (1 << 7)) != 0,
        };
        aux_asm.push(AsmData {
            template,
            operands,
            clobbers,
            options,
        });
    }

    // Optional branch weights
    let branch_weights = if has_branch_weights {
        let bw_count = r.read_count("func.branch_weights", MAX_BLOCKS, 9)?;
        let mut out = Vec::with_capacity(bw_count);
        for _ in 0..bw_count {
            let bb = BlockId::new(r.uleb_u32()?);
            let tw = r.u32_le()?;
            let fw = r.u32_le()?;
            out.push((bb, tw, fw));
        }
        out
    } else {
        Vec::new()
    };

    // Optional value ranges
    let value_ranges = if has_value_ranges {
        let vr_count = r.read_count("func.value_ranges", MAX_VALUES, 33)?;
        let mut out = Vec::with_capacity(vr_count);
        for _ in 0..vr_count {
            let vid = ValueId::new(r.uleb_u32()?);
            let lo = r.u128_le()?;
            let hi = r.u128_le()?;
            out.push((vid, ValueRange { lo, hi }));
        }
        out
    } else {
        Vec::new()
    };

    // Optional trailing extension block (`ext_bits: u8`). Earlier WZIR v2 function
    // bodies end immediately after `value_ranges`.
    let param_deref = if r.remaining() > 0 {
        let ext_bits = r.u8()?;
        if ext_bits == 0 || (ext_bits & !FUNC_EXT_PARAM_DEREF) != 0 {
            return Err(CodecError::InvalidTag {
                what: "Function.ext_bits",
                raw: ext_bits as u32,
            });
        }
        let pd_count = r.read_count("func.param_deref", MAX_VALUES, 3)?;
        let mut out = Vec::with_capacity(pd_count);
        for _ in 0..pd_count {
            let param_idx = r.uleb_u32()?;
            let bytes = r.uleb_u32()?;
            let align = r.uleb_u32()?;
            out.push((param_idx, bytes, align));
        }
        out
    } else {
        Vec::new()
    };

    r.ensure_eof("function body")?;

    let mut func = Function {
        id,
        name,
        sig,
        meta,
        params,
        blocks,
        insts,
        inst_links,
        values,
        operand_pool,
        cfg_edges: Vec::new(),
        slots,
        regions,
        aux_consts,
        aux_calls,
        aux_switches,
        aux_eh,
        aux_shuffles,
        aux_asm,
        branch_weights,
        value_ranges,
        param_deref,
    };
    validate_decoded_function(&func, num_funcs, num_data)?;
    func.recompute_cfg();
    Ok(func)
}

#[inline]
fn check_id_bound(what: &'static str, raw: u32, len: usize) -> Result<(), CodecError> {
    if raw == u32::MAX || (raw as usize) >= len {
        return Err(CodecError::InvalidRecord(format!(
            "{what}({raw}) out of bounds (len={len})"
        )));
    }
    Ok(())
}

#[inline]
fn check_opt_id_bound(what: &'static str, raw: u32, len: usize) -> Result<(), CodecError> {
    if raw != u32::MAX && (raw as usize) >= len {
        return Err(CodecError::InvalidRecord(format!(
            "{what}({raw}) out of bounds (len={len})"
        )));
    }
    Ok(())
}

#[inline]
fn check_global_ref(g: GlobalRef, num_funcs: usize, num_data: usize) -> Result<(), CodecError> {
    match g {
        GlobalRef::Data(d) => check_id_bound("DataId", d.raw(), num_data),
        GlobalRef::Func(f) => check_id_bound("FuncId", f.raw(), num_funcs),
    }
}

fn checked_inst_operands<'a>(
    func: &'a Function,
    inst_idx: usize,
    inst: &Inst,
) -> Result<&'a [u32], CodecError> {
    if inst.ops_len == 0 {
        return Ok(&[]);
    }
    let start = inst.ops_start as usize;
    if inst.ops_len == u16::MAX {
        let &count = func.operand_pool.get(start).ok_or_else(|| {
            CodecError::InvalidRecord(format!(
                "inst {inst_idx} wide operand header start {start} out of bounds (pool len={})",
                func.operand_pool.len()
            ))
        })?;
        let begin = start.checked_add(1).ok_or_else(|| {
            CodecError::InvalidRecord(format!("inst {inst_idx} wide operand slice overflow"))
        })?;
        let end = begin.checked_add(count as usize).ok_or_else(|| {
            CodecError::InvalidRecord(format!("inst {inst_idx} wide operand slice overflow"))
        })?;
        if end > func.operand_pool.len() {
            return Err(CodecError::InvalidRecord(format!(
                "inst {inst_idx} wide operand slice [{begin}..{end}) exceeds pool len {}",
                func.operand_pool.len()
            )));
        }
        Ok(&func.operand_pool[begin..end])
    } else {
        let end = start.checked_add(inst.ops_len as usize).ok_or_else(|| {
            CodecError::InvalidRecord(format!("inst {inst_idx} operand slice overflow"))
        })?;
        if end > func.operand_pool.len() {
            return Err(CodecError::InvalidRecord(format!(
                "inst {inst_idx} operand slice [{start}..{end}) exceeds pool len {}",
                func.operand_pool.len()
            )));
        }
        Ok(&func.operand_pool[start..end])
    }
}

#[allow(clippy::too_many_lines)]
fn validate_decoded_function(
    func: &Function,
    num_funcs: usize,
    num_data: usize,
) -> Result<(), CodecError> {
    let num_blocks = func.blocks.len();
    let num_insts = func.insts.len();
    let num_values = func.values.len();
    let num_slots = func.slots.len();
    let num_regions = func.regions.len();

    check_id_bound("FuncId", func.id.raw(), num_funcs)?;
    if let Some(p) = func.meta.personality {
        check_id_bound("FuncId", p.raw(), num_funcs)?;
    }

    for &param in &func.params {
        check_id_bound("ValueId", param.raw(), num_values)?;
    }
    for &(bb, _, _) in &func.branch_weights {
        check_id_bound("branch_weights.BlockId", bb.raw(), num_blocks)?;
    }
    for &(vid, _) in &func.value_ranges {
        check_id_bound("ValueId", vid.raw(), num_values)?;
    }
    for &(param_idx, _, _) in &func.param_deref {
        check_id_bound("param_deref.param_idx", param_idx, func.params.len())?;
    }

    for reg in &func.regions {
        check_id_bound("RegionId", reg.id.raw(), num_regions)?;
        check_opt_id_bound("RegionId", reg.parent.raw(), num_regions)?;
        match &reg.kind {
            RegionKind::Loop {
                header, latches, ..
            } => {
                check_id_bound("loop.header.BlockId", header.raw(), num_blocks)?;
                for &latch in latches {
                    check_id_bound("loop.latch.BlockId", latch.raw(), num_blocks)?;
                }
            }
            RegionKind::Cold => {}
            RegionKind::EhScope { pad_inst, .. } => {
                check_id_bound("InstId", pad_inst.raw(), num_insts)?;
            }
        }
    }

    for (bb_idx, blk) in func.blocks.iter().enumerate() {
        check_opt_id_bound("InstId", blk.first_inst.raw(), num_insts)?;
        check_opt_id_bound("InstId", blk.last_inst.raw(), num_insts)?;
        if blk.first_inst.is_invalid() != blk.last_inst.is_invalid() {
            return Err(CodecError::InvalidRecord(format!(
                "block {bb_idx} has mismatched first_inst/last_inst sentinels"
            )));
        }
        check_opt_id_bound("RegionId", blk.region.raw(), num_regions)?;
    }

    for (vi, val) in func.values.iter().enumerate() {
        if val.flags.contains(ValueFlags::IS_PARAM) {
            if (val.def as usize) >= func.params.len() {
                return Err(CodecError::InvalidRecord(format!(
                    "ValueMeta[{vi}] parameter index {} out of bounds (params len={})",
                    val.def,
                    func.params.len()
                )));
            }
        } else {
            check_id_bound("InstId", val.def, num_insts)?;
        }
    }

    for link in &func.inst_links {
        check_opt_id_bound("InstId", link.prev.raw(), num_insts)?;
        check_opt_id_bound("InstId", link.next.raw(), num_insts)?;
        check_opt_id_bound("inst_link.BlockId", link.block.raw(), num_blocks)?;
    }

    for call in &func.aux_calls {
        if let CallTarget::Direct(fid) = call.target {
            check_id_bound("FuncId", fid.raw(), num_funcs)?;
        }
        if let Some(ft) = call.funclet {
            check_id_bound("ValueId", ft.raw(), num_values)?;
        }
    }

    for sw in &func.aux_switches {
        for &(_, bb) in &sw.cases {
            check_id_bound("aux_switch.BlockId", bb.raw(), num_blocks)?;
        }
    }

    for eh in &func.aux_eh {
        match eh {
            EhAux::LandingPad {
                personality,
                clauses,
                ..
            } => {
                check_id_bound("FuncId", personality.raw(), num_funcs)?;
                for cl in clauses {
                    match cl {
                        EhClause::Catch(g) => check_global_ref(*g, num_funcs, num_data)?,
                        EhClause::CatchAll => {}
                        EhClause::Filter(gs) => {
                            for &g in gs {
                                check_global_ref(g, num_funcs, num_data)?;
                            }
                        }
                    }
                }
            }
            EhAux::CatchSwitch {
                parent_pad,
                handlers,
                unwind_dest,
            } => {
                if let Some(p) = *parent_pad {
                    check_id_bound("ValueId", p.raw(), num_values)?;
                }
                if let Some(u) = *unwind_dest {
                    check_id_bound("catch_switch.unwind.BlockId", u.raw(), num_blocks)?;
                }
                for &h in handlers {
                    check_id_bound("catch_switch.handler.BlockId", h.raw(), num_blocks)?;
                }
            }
        }
    }

    for asm in &func.aux_asm {
        for op in &asm.operands {
            match op {
                AsmOperandKind::In { value, .. } => {
                    check_id_bound("ValueId", value.raw(), num_values)?;
                }
                AsmOperandKind::InOut { in_value, .. }
                | AsmOperandKind::InLateOut { in_value, .. } => {
                    check_id_bound("ValueId", in_value.raw(), num_values)?;
                }
                AsmOperandKind::Sym(g) => check_global_ref(*g, num_funcs, num_data)?,
                AsmOperandKind::Out { .. }
                | AsmOperandKind::LateOut { .. }
                | AsmOperandKind::Const(_) => {}
            }
        }
    }

    let expect_exact_ops = |inst_idx: usize, op: Opcode, ops: &[u32], expected: usize| {
        if ops.len() != expected {
            Err(CodecError::InvalidRecord(format!(
                "inst {inst_idx} ({op}) expects {expected} operand word(s), found {}",
                ops.len()
            )))
        } else {
            Ok(())
        }
    };

    for (inst_idx, inst) in func.insts.iter().enumerate() {
        check_opt_id_bound("ValueId", inst.result.raw(), num_values)?;
        if inst.op.supports_fast_math() && (inst.flags.raw() & !InstFlags::FM_ALL.raw()) != 0 {
            return Err(CodecError::InvalidTag {
                what: "FastMathFlags",
                raw: inst.flags.raw() as u32,
            });
        }

        match inst.op {
            Opcode::ConstInt => {
                if inst.ops_len != 0 {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (ConstInt) must have ops_len == 0, found {}",
                        inst.ops_len
                    )));
                }
                if !matches!(
                    func.aux_consts.get(inst.ops_start as usize),
                    Some(ConstData::Int(_))
                ) {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (ConstInt) aux_consts index {} out of bounds or wrong kind",
                        inst.ops_start
                    )));
                }
                continue;
            }
            Opcode::ConstFloat => {
                if inst.ops_len != 0 {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (ConstFloat) must have ops_len == 0, found {}",
                        inst.ops_len
                    )));
                }
                if !matches!(
                    func.aux_consts.get(inst.ops_start as usize),
                    Some(ConstData::Float(_))
                ) {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (ConstFloat) aux_consts index {} out of bounds or wrong kind",
                        inst.ops_start
                    )));
                }
                continue;
            }
            Opcode::ConstVec => {
                if inst.ops_len != 0 {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (ConstVec) must have ops_len == 0, found {}",
                        inst.ops_len
                    )));
                }
                if !matches!(
                    func.aux_consts.get(inst.ops_start as usize),
                    Some(ConstData::Vec { .. })
                ) {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (ConstVec) aux_consts index {} out of bounds or wrong kind",
                        inst.ops_start
                    )));
                }
                continue;
            }
            _ => {}
        }

        let ops = checked_inst_operands(func, inst_idx, inst)?;

        match inst.op {
            Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstVec => unreachable!(),
            Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison | Opcode::Unreachable => {
                expect_exact_ops(inst_idx, inst.op, ops, 0)?;
            }
            Opcode::Trap => {
                expect_exact_ops(inst_idx, inst.op, ops, 0)?;
                if TrapCode::from_u16(inst.aux).is_none() {
                    return Err(CodecError::InvalidTag {
                        what: "TrapCode",
                        raw: inst.aux as u32,
                    });
                }
            }
            Opcode::Phi => {
                if !ops.len().is_multiple_of(2) {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (Phi) has odd operand word count {}",
                        ops.len()
                    )));
                }
                for &[bb_raw, val_raw] in ops.as_chunks::<2>().0 {
                    check_id_bound("phi.BlockId", bb_raw, num_blocks)?;
                    check_id_bound("ValueId", val_raw, num_values)?;
                }
            }
            Opcode::Jump => {
                expect_exact_ops(inst_idx, inst.op, ops, 1)?;
                check_id_bound("jump.BlockId", ops[0], num_blocks)?;
            }
            Opcode::Branch => {
                expect_exact_ops(inst_idx, inst.op, ops, 3)?;
                check_id_bound("ValueId", ops[0], num_values)?;
                check_id_bound("branch.t.BlockId", ops[1], num_blocks)?;
                check_id_bound("branch.f.BlockId", ops[2], num_blocks)?;
            }
            Opcode::Switch => {
                expect_exact_ops(inst_idx, inst.op, ops, 2)?;
                if (inst.aux as usize) >= func.aux_switches.len() {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (Switch) aux_switches index {} out of bounds (len={})",
                        inst.aux,
                        func.aux_switches.len()
                    )));
                }
                check_id_bound("ValueId", ops[0], num_values)?;
                check_id_bound("switch.default.BlockId", ops[1], num_blocks)?;
            }
            Opcode::Return => {
                for &w in ops {
                    check_id_bound("ValueId", w, num_values)?;
                }
            }
            Opcode::Call | Opcode::IndirectCall | Opcode::TailCall => {
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} ({}) aux_calls index {} out of bounds (len={})",
                        inst.op,
                        inst.aux,
                        func.aux_calls.len()
                    )));
                };
                let min_ops = usize::from(matches!(cd.target, CallTarget::Indirect(_)));
                if ops.len() < min_ops {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} ({}) missing callee pointer operand",
                        inst.op
                    )));
                }
                for &w in ops {
                    check_id_bound("ValueId", w, num_values)?;
                }
            }
            Opcode::Invoke => {
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (Invoke) aux_calls index {} out of bounds (len={})",
                        inst.aux,
                        func.aux_calls.len()
                    )));
                };
                let min_ops = if matches!(cd.target, CallTarget::Indirect(_)) {
                    3
                } else {
                    2
                };
                if ops.len() < min_ops {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (Invoke) expects at least {min_ops} operand word(s), found {}",
                        ops.len()
                    )));
                }
                check_id_bound("invoke.normal.BlockId", ops[0], num_blocks)?;
                check_id_bound("invoke.unwind.BlockId", ops[1], num_blocks)?;
                for &w in &ops[2..] {
                    check_id_bound("ValueId", w, num_values)?;
                }
            }
            Opcode::LandingPad => {
                expect_exact_ops(inst_idx, inst.op, ops, 0)?;
                if !matches!(
                    func.aux_eh.get(inst.aux as usize),
                    Some(EhAux::LandingPad { .. })
                ) {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (LandingPad) aux_eh index {} out of bounds or wrong kind",
                        inst.aux
                    )));
                }
            }
            Opcode::CatchSwitch => {
                expect_exact_ops(inst_idx, inst.op, ops, 0)?;
                if !matches!(
                    func.aux_eh.get(inst.aux as usize),
                    Some(EhAux::CatchSwitch { .. })
                ) {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (CatchSwitch) aux_eh index {} out of bounds or wrong kind",
                        inst.aux
                    )));
                }
            }
            Opcode::CatchPad => {
                if ops.is_empty() {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (CatchPad) missing switch_token operand"
                    )));
                }
                for &w in ops {
                    check_id_bound("ValueId", w, num_values)?;
                }
            }
            Opcode::CleanupPad => {
                if inst.flags.contains(InstFlags::HAS_PARENT_PAD) && ops.is_empty() {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (CleanupPad) missing parent_pad operand"
                    )));
                }
                for &w in ops {
                    check_id_bound("ValueId", w, num_values)?;
                }
            }
            Opcode::CatchRet => {
                expect_exact_ops(inst_idx, inst.op, ops, 2)?;
                check_id_bound("ValueId", ops[0], num_values)?;
                check_id_bound("catch_ret.BlockId", ops[1], num_blocks)?;
            }
            Opcode::CleanupRet => {
                if inst.flags.contains(InstFlags::HAS_UNWIND_DEST) {
                    expect_exact_ops(inst_idx, inst.op, ops, 2)?;
                    check_id_bound("ValueId", ops[0], num_values)?;
                    check_id_bound("cleanup_ret.BlockId", ops[1], num_blocks)?;
                } else {
                    expect_exact_ops(inst_idx, inst.op, ops, 1)?;
                    check_id_bound("ValueId", ops[0], num_values)?;
                }
            }
            Opcode::ExtractResult
            | Opcode::Resume
            | Opcode::Neg
            | Opcode::Not
            | Opcode::Clz
            | Opcode::Ctz
            | Opcode::Popcnt
            | Opcode::Bswap
            | Opcode::BitRev
            | Opcode::Trunc
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::PtrToInt
            | Opcode::IntToPtr
            | Opcode::Bitcast
            | Opcode::FNeg
            | Opcode::FAbs
            | Opcode::FSqrt
            | Opcode::FCeil
            | Opcode::FFloor
            | Opcode::FTrunc
            | Opcode::FRound
            | Opcode::FPTrunc
            | Opcode::FPExt
            | Opcode::SIToFP
            | Opcode::UIToFP
            | Opcode::FPToSI
            | Opcode::FPToUI
            | Opcode::FPToSISat
            | Opcode::FPToUISat
            | Opcode::VecSplat
            | Opcode::VecExtractLane
            | Opcode::VecReduceAdd
            | Opcode::VecReduceMin
            | Opcode::VecReduceMax
            | Opcode::VecReduceUMin
            | Opcode::VecReduceUMax
            | Opcode::VecReduceAnd
            | Opcode::VecReduceOr
            | Opcode::VecReduceXor
            | Opcode::VecPopcnt
            | Opcode::VecMovemask => {
                expect_exact_ops(inst_idx, inst.op, ops, 1)?;
                check_id_bound("ValueId", ops[0], num_values)?;
            }
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::SDiv
            | Opcode::UDiv
            | Opcode::SRem
            | Opcode::URem
            | Opcode::AddOverflow
            | Opcode::SubOverflow
            | Opcode::MulOverflow
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr
            | Opcode::Rotl
            | Opcode::Rotr
            | Opcode::FAdd
            | Opcode::FSub
            | Opcode::FMul
            | Opcode::FDiv
            | Opcode::FRem
            | Opcode::FMin
            | Opcode::FMax
            | Opcode::FCopySign
            | Opcode::PtrOffset
            | Opcode::VecInsertLane
            | Opcode::VecSwizzle
            | Opcode::VecAddSatS
            | Opcode::VecAddSatU
            | Opcode::VecSubSatS
            | Opcode::VecSubSatU => {
                expect_exact_ops(inst_idx, inst.op, ops, 2)?;
                check_id_bound("ValueId", ops[0], num_values)?;
                check_id_bound("ValueId", ops[1], num_values)?;
            }
            Opcode::ICmp => {
                if ICmpPred::from_u16(inst.aux).is_none() {
                    return Err(CodecError::InvalidTag {
                        what: "ICmpPred",
                        raw: inst.aux as u32,
                    });
                }
                expect_exact_ops(inst_idx, inst.op, ops, 2)?;
                check_id_bound("ValueId", ops[0], num_values)?;
                check_id_bound("ValueId", ops[1], num_values)?;
            }
            Opcode::FCmp => {
                if FCmpPred::from_u16(inst.aux).is_none() {
                    return Err(CodecError::InvalidTag {
                        what: "FCmpPred",
                        raw: inst.aux as u32,
                    });
                }
                expect_exact_ops(inst_idx, inst.op, ops, 2)?;
                check_id_bound("ValueId", ops[0], num_values)?;
                check_id_bound("ValueId", ops[1], num_values)?;
            }
            Opcode::AddCarry
            | Opcode::SubBorrow
            | Opcode::Select
            | Opcode::Fma
            | Opcode::VecSelect => {
                expect_exact_ops(inst_idx, inst.op, ops, 3)?;
                check_id_bound("ValueId", ops[0], num_values)?;
                check_id_bound("ValueId", ops[1], num_values)?;
                check_id_bound("ValueId", ops[2], num_values)?;
            }
            Opcode::VecShuffle => {
                if (inst.aux as usize) >= func.aux_shuffles.len() {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (VecShuffle) aux_shuffles index {} out of bounds (len={})",
                        inst.aux,
                        func.aux_shuffles.len()
                    )));
                }
                expect_exact_ops(inst_idx, inst.op, ops, 2)?;
                check_id_bound("ValueId", ops[0], num_values)?;
                check_id_bound("ValueId", ops[1], num_values)?;
            }
            Opcode::VecSDot | Opcode::VecUDot => {
                if ops.len() != 2 && ops.len() != 3 {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} ({}) expects 2 or 3 operand words, found {}",
                        inst.op,
                        ops.len()
                    )));
                }
                for &w in ops {
                    check_id_bound("ValueId", w, num_values)?;
                }
            }
            Opcode::VecSadZero => {
                if ops.len() != 1 && ops.len() != 2 {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} ({}) expects 1 or 2 operand words, found {}",
                        inst.op,
                        ops.len()
                    )));
                }
                for &w in ops {
                    check_id_bound("ValueId", w, num_values)?;
                }
            }
            Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                expect_exact_ops(inst_idx, inst.op, ops, 1)?;
                check_id_bound("SlotId", SlotId::new(ops[0]).raw(), num_slots)?;
            }
            Opcode::AddrOfGlobal => {
                expect_exact_ops(inst_idx, inst.op, ops, 1)?;
                if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                    check_id_bound("FuncId", ops[0], num_funcs)?;
                } else {
                    check_id_bound("DataId", ops[0], num_data)?;
                }
            }
            Opcode::Load => {
                expect_exact_ops(inst_idx, inst.op, ops, 2)?;
                check_id_bound("ValueId", ops[0], num_values)?;
            }
            Opcode::Store => {
                expect_exact_ops(inst_idx, inst.op, ops, 3)?;
                check_id_bound("ValueId", ops[0], num_values)?;
                check_id_bound("ValueId", ops[1], num_values)?;
            }
            Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::VecMaskedLoad
            | Opcode::VecMaskedStore => {
                expect_exact_ops(inst_idx, inst.op, ops, 4)?;
                check_id_bound("ValueId", ops[0], num_values)?;
                check_id_bound("ValueId", ops[1], num_values)?;
                check_id_bound("ValueId", ops[2], num_values)?;
            }
            Opcode::AtomicLoad => {
                if inst.aux > 255 || AtomicOrder::from_u8(inst.aux as u8).is_none() {
                    return Err(CodecError::InvalidTag {
                        what: "AtomicOrder",
                        raw: inst.aux as u32,
                    });
                }
                expect_exact_ops(inst_idx, inst.op, ops, 2)?;
                check_id_bound("ValueId", ops[0], num_values)?;
            }
            Opcode::AtomicStore => {
                if inst.aux > 255 || AtomicOrder::from_u8(inst.aux as u8).is_none() {
                    return Err(CodecError::InvalidTag {
                        what: "AtomicOrder",
                        raw: inst.aux as u32,
                    });
                }
                expect_exact_ops(inst_idx, inst.op, ops, 3)?;
                check_id_bound("ValueId", ops[0], num_values)?;
                check_id_bound("ValueId", ops[1], num_values)?;
            }
            Opcode::AtomicRmw => {
                if AtomicRmwOp::from_u16(inst.aux).is_none() {
                    return Err(CodecError::InvalidTag {
                        what: "AtomicRmwOp",
                        raw: inst.aux as u32,
                    });
                }
                if inst.flags.atomic_order().is_none() {
                    return Err(CodecError::InvalidTag {
                        what: "AtomicOrder",
                        raw: ((inst.flags.raw() >> 4) & 0xF) as u32,
                    });
                }
                expect_exact_ops(inst_idx, inst.op, ops, 3)?;
                check_id_bound("ValueId", ops[0], num_values)?;
                check_id_bound("ValueId", ops[1], num_values)?;
            }
            Opcode::AtomicCmpXchg => {
                let succ = (inst.aux & 0xFF) as u8;
                let fail = (inst.aux >> 8) as u8;
                if AtomicOrder::from_u8(succ).is_none() {
                    return Err(CodecError::InvalidTag {
                        what: "AtomicOrder",
                        raw: succ as u32,
                    });
                }
                if AtomicOrder::from_u8(fail).is_none() {
                    return Err(CodecError::InvalidTag {
                        what: "AtomicOrder",
                        raw: fail as u32,
                    });
                }
                expect_exact_ops(inst_idx, inst.op, ops, 4)?;
                check_id_bound("ValueId", ops[0], num_values)?;
                check_id_bound("ValueId", ops[1], num_values)?;
                check_id_bound("ValueId", ops[2], num_values)?;
            }
            Opcode::Fence => {
                if inst.aux > 255 || AtomicOrder::from_u8(inst.aux as u8).is_none() {
                    return Err(CodecError::InvalidTag {
                        what: "AtomicOrder",
                        raw: inst.aux as u32,
                    });
                }
                expect_exact_ops(inst_idx, inst.op, ops, 0)?;
            }
            Opcode::InlineAsm => {
                if (inst.aux as usize) >= func.aux_asm.len() {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (InlineAsm) aux_asm index {} out of bounds (len={})",
                        inst.aux,
                        func.aux_asm.len()
                    )));
                }
                expect_exact_ops(inst_idx, inst.op, ops, 0)?;
            }
        }
    }

    Ok(())
}

// ===========================================================================
// Public encode_module / decode_module
// ===========================================================================

/// Deterministically serializes `module` into the `WZIR` v2 binary format with
/// leading `b"WZIR\x02\x00\x00\x00"` header and trailing 32-byte BLAKE3 digest,
/// appending directly into `out` without allocating an intermediate full-module buffer.
pub fn encode_module_into(module: &Module, out: &mut Vec<u8>) {
    let mut interner = StringInterner::new();

    // 1. Target section
    let mut sec_target = Writer::new();
    sec_target.u8(encode_arch(module.target.arch));
    sec_target.u8(encode_os(module.target.os));
    sec_target.u8(encode_abi(module.target.abi));
    encode_cpu_features(&mut sec_target, module.target.features);

    // 2. Data objects + global_asm section
    let mut sec_data = Writer::new();
    sec_data.uleb(module.data_objects.len() as u64);
    for d in &module.data_objects {
        sec_data.uleb(d.id.raw() as u64);
        let nid = interner.intern(&d.name);
        sec_data.uleb(nid as u64);
        sec_data.uleb(d.align as u64);
        sec_data.u8(d.section as u8);
        sec_data.u8(d.linkage as u8);
        sec_data.u8(d.visibility as u8);
        sec_data.bool(d.writable);
        sec_data.uleb(d.bytes.len() as u64);
        sec_data.bytes(&d.bytes);
        sec_data.uleb(d.relocs.len() as u64);
        for rel in &d.relocs {
            sec_data.uleb(rel.offset as u64);
            encode_global_ref(&mut sec_data, rel.target);
            sec_data.i64_le(rel.addend);
            sec_data.u8(rel.kind as u8);
        }
    }
    sec_data.uleb(module.global_asm.len() as u64);
    for asm in &module.global_asm {
        let sid = interner.intern(asm);
        sec_data.uleb(sid as u64);
    }

    // 3. Extern funcs + unified func_index section
    let mut sec_externs = Writer::new();
    sec_externs.uleb(module.extern_funcs.len() as u64);
    for ext in &module.extern_funcs {
        sec_externs.uleb(ext.id.raw() as u64);
        let nid = interner.intern(&ext.name);
        sec_externs.uleb(nid as u64);
        encode_sig(&mut sec_externs, &ext.sig);
        sec_externs.u8(ext.linkage as u8);
        sec_externs.u8(ext.visibility as u8);
    }
    sec_externs.uleb(module.func_index.len() as u64);
    for entry in &module.func_index {
        match *entry {
            FuncEntry::Defined(i) => {
                sec_externs.u8(0);
                sec_externs.uleb(i as u64);
            }
            FuncEntry::Extern(i) => {
                sec_externs.u8(1);
                sec_externs.uleb(i as u64);
            }
        }
    }

    // 4 & 5. Function bodies + random-access FunctionIndex table
    let mut sec_func_bodies = Writer::new();
    let mut sec_func_index = Writer::new();
    sec_func_index.uleb(module.functions.len() as u64);
    for func in &module.functions {
        let start = sec_func_bodies.buf.len() as u64;
        encode_function(&mut sec_func_bodies, func, &mut interner);
        let len = (sec_func_bodies.buf.len() as u64) - start;
        sec_func_index.u64_le(start);
        sec_func_index.u64_le(len);
    }

    // 6. Optional FunctionAliases section (omitted when empty for v2 backward compatibility)
    let mut sec_aliases = Writer::new();
    if !module.aliases.is_empty() {
        sec_aliases.uleb(module.aliases.len() as u64);
        for alias in &module.aliases {
            let nid = interner.intern(&alias.name);
            sec_aliases.uleb(nid as u64);
            sec_aliases.uleb(alias.target.raw() as u64);
            sec_aliases.u8(alias.linkage as u8);
            sec_aliases.u8(alias.visibility as u8);
        }
    }

    // 7. String table (built last after all strings are interned)
    let mut sec_strings = Writer::new();
    sec_strings.uleb(interner.strings.len() as u64);
    for s in &interner.strings {
        sec_strings.uleb(s.len() as u64);
        sec_strings.bytes(s.as_bytes());
    }

    // Assemble final buffer with header + section directory + sections + BLAKE3 trailer
    let mut sections: Vec<(u32, &[u8])> = vec![
        (SEC_STRINGS, &sec_strings.buf),
        (SEC_TARGET, &sec_target.buf),
        (SEC_DATA, &sec_data.buf),
        (SEC_EXTERNS, &sec_externs.buf),
        (SEC_FUNC_INDEX, &sec_func_index.buf),
        (SEC_FUNC_BODIES, &sec_func_bodies.buf),
    ];
    if !module.aliases.is_empty() {
        sections.push((SEC_ALIASES, &sec_aliases.buf));
    }

    let section_count = sections.len() as u32;
    let dir_bytes = sections.len() * SECTION_ENTRY_LEN;
    let body_start = FIXED_HEADER_LEN + dir_bytes;
    let total_section_bytes: usize = sections.iter().map(|(_, b)| b.len()).sum();
    let payload_size = body_start + total_section_bytes;

    let start = out.len();
    let total_wzir_bytes = payload_size + BLAKE3_TRAILER_LEN;
    if start == 0 {
        out.reserve_exact(total_wzir_bytes);
    } else {
        // When streaming into an existing envelope buffer (e.g. `WZLT`), reserve
        // moderate trailing headroom so subsequent compact metadata/summary records
        // fit without reallocating and copying the multi-MB `WZIR` payload.
        out.reserve(total_wzir_bytes + (total_wzir_bytes / 8).max(4096));
    }
    out.extend_from_slice(&WZIR_HEADER_PREFIX);
    out.extend_from_slice(&0u32.to_le_bytes()); // flags
    out.extend_from_slice(&section_count.to_le_bytes());
    out.extend_from_slice(&(payload_size as u64).to_le_bytes());

    let mut cur_off = body_start as u64;
    for &(kind, bytes) in &sections {
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&cur_off.to_le_bytes());
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        cur_off += bytes.len() as u64;
    }
    for &(_, bytes) in &sections {
        out.extend_from_slice(bytes);
    }

    debug_assert_eq!(out.len() - start, payload_size);
    let digest = blake3::hash(&out[start..]);
    out.extend_from_slice(digest.as_bytes());
}

/// Deterministically serializes `module` into the `WZIR` v2 binary format with
/// leading `b"WZIR\x02\x00\x00\x00"` header and trailing 32-byte BLAKE3 digest.
pub fn encode_module(module: &Module) -> Vec<u8> {
    let mut out = Vec::new();
    encode_module_into(module, &mut out);
    out
}

/// Decodes a `WZIR` v2 binary buffer with strict BLAKE3 verification, bounds checking,
/// and anti-OOM protections. Guaranteed never to panic on arbitrary byte slices.
pub fn decode_module(bytes: &[u8]) -> Result<Module, CodecError> {
    decode_module_inner(bytes, true)
}

/// Decodes a `WZIR` v2 binary buffer while skipping the inner BLAKE3 trailer check.
///
/// Header magic, version, trailer length, header flags, section directory bounds,
/// varints, UTF-8, anti-OOM caps, and record invariants remain strictly validated.
/// Call ONLY on slices whose outer container integrity digest has just been verified
/// (for example, a `WzirBitcode` record extracted via `LtoEnvelopeRef::decode`).
pub fn decode_module_unchecked(bytes: &[u8]) -> Result<Module, CodecError> {
    decode_module_inner(bytes, false)
}

fn decode_module_inner(bytes: &[u8], verify_checksum: bool) -> Result<Module, CodecError> {
    if bytes.len() < FIXED_HEADER_LEN + BLAKE3_TRAILER_LEN {
        return Err(CodecError::UnexpectedEof);
    }
    if bytes[0..4] != WZIR_MAGIC {
        return Err(CodecError::InvalidMagic);
    }
    let major = u16::from_le_bytes([bytes[4], bytes[5]]);
    let minor = u16::from_le_bytes([bytes[6], bytes[7]]);
    if major != WZIR_VERSION_MAJOR || minor != WZIR_VERSION_MINOR {
        return Err(CodecError::UnsupportedVersion { major, minor });
    }

    let payload_len = bytes.len() - BLAKE3_TRAILER_LEN;
    let payload = &bytes[..payload_len];
    if verify_checksum {
        let trailer = &bytes[payload_len..];
        let mut expected_bytes = [0u8; 32];
        expected_bytes.copy_from_slice(trailer);
        let computed = blake3::hash(payload);
        if computed != blake3::Hash::from_bytes(expected_bytes) {
            return Err(CodecError::ChecksumMismatch);
        }
    }

    let mut hdr = Reader::new(&payload[8..]);
    let flags = hdr.u32_le()?;
    if flags != 0 {
        return Err(CodecError::InvalidHeaderFlags(flags));
    }
    let section_count = hdr.u32_le()?;
    if !(MIN_SECTIONS..=MAX_SECTIONS).contains(&section_count) {
        return Err(CodecError::InvalidSectionDirectory(format!(
            "expected {MIN_SECTIONS}..={MAX_SECTIONS} sections, found {section_count}"
        )));
    }
    let declared_payload_size = hdr.u64_le()?;
    if declared_payload_size != payload_len as u64 {
        return Err(CodecError::PayloadSizeMismatch {
            declared: declared_payload_size,
            actual: payload_len,
        });
    }

    let min_section_offset = FIXED_HEADER_LEN
        .checked_add((section_count as usize).saturating_mul(SECTION_ENTRY_LEN))
        .ok_or(CodecError::UnexpectedEof)? as u64;

    let mut sec_slices: [Option<&[u8]>; 7] = [None; 7];
    let mut ranges: Vec<(u64, u64)> = Vec::with_capacity(section_count as usize);

    for _ in 0..section_count {
        let kind = hdr.u32_le()?;
        let offset = hdr.u64_le()?;
        let len = hdr.u64_le()?;
        if offset < min_section_offset {
            return Err(CodecError::InvalidSectionDirectory(format!(
                "section {kind} offset {offset} overlaps header"
            )));
        }
        let end = offset.checked_add(len).ok_or_else(|| {
            CodecError::InvalidSectionDirectory(format!("section {kind} range overflow"))
        })?;
        if end > payload_len as u64 {
            return Err(CodecError::InvalidSectionDirectory(format!(
                "section {kind} end {end} exceeds payload length {payload_len}"
            )));
        }
        let slot = match kind {
            SEC_STRINGS => 0,
            SEC_TARGET => 1,
            SEC_DATA => 2,
            SEC_EXTERNS => 3,
            SEC_FUNC_INDEX => 4,
            SEC_FUNC_BODIES => 5,
            SEC_ALIASES => 6,
            _ => {
                return Err(CodecError::InvalidSectionDirectory(format!(
                    "unknown section kind {kind}"
                )));
            }
        };
        if sec_slices[slot].is_some() {
            return Err(CodecError::InvalidSectionDirectory(format!(
                "duplicate section kind {kind}"
            )));
        }
        sec_slices[slot] = Some(&payload[offset as usize..end as usize]);
        ranges.push((offset, end));
    }

    // Reject overlapping sections
    ranges.sort_unstable();
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(CodecError::InvalidSectionDirectory(
                "overlapping sections detected".to_owned(),
            ));
        }
    }

    let strings_sec = sec_slices[0].ok_or_else(|| {
        CodecError::InvalidSectionDirectory("missing StringTable section".to_owned())
    })?;
    let target_sec = sec_slices[1].ok_or_else(|| {
        CodecError::InvalidSectionDirectory("missing TargetSpec section".to_owned())
    })?;
    let data_sec = sec_slices[2].ok_or_else(|| {
        CodecError::InvalidSectionDirectory("missing DataObjects section".to_owned())
    })?;
    let externs_sec = sec_slices[3].ok_or_else(|| {
        CodecError::InvalidSectionDirectory("missing ExternFuncs section".to_owned())
    })?;
    let func_idx_sec = sec_slices[4].ok_or_else(|| {
        CodecError::InvalidSectionDirectory("missing FunctionIndex section".to_owned())
    })?;
    let func_bodies_sec = sec_slices[5].ok_or_else(|| {
        CodecError::InvalidSectionDirectory("missing FunctionBodies section".to_owned())
    })?;

    // 1. Decode StringTable
    let mut sr = Reader::new(strings_sec);
    let str_count = sr.read_count("strings", MAX_STRINGS, 1)?;
    let mut strings = Vec::with_capacity(str_count);
    for _ in 0..str_count {
        let len = sr.read_count("string.bytes", 1 << 24, 1)?;
        let raw = sr.take(len)?;
        let s = std::str::from_utf8(raw).map_err(|_| CodecError::InvalidUtf8)?;
        strings.push(s.to_owned());
    }
    sr.ensure_eof("StringTable")?;

    // 2. Decode TargetSpec
    let mut tr = Reader::new(target_sec);
    let arch = decode_arch(tr.u8()?)?;
    let os = decode_os(tr.u8()?)?;
    let abi = decode_abi(tr.u8()?)?;
    let features = decode_cpu_features(&mut tr)?;
    tr.ensure_eof("TargetSpec")?;
    let target = TargetSpec::from_parts(arch, os, abi)
        .and_then(|t| t.with_features(features))
        .map_err(|e| CodecError::InvalidTarget(e.to_string()))?;

    // 3. Decode DataObjects + global_asm
    let mut dr = Reader::new(data_sec);
    let data_count = dr.read_count("data_objects", MAX_DATA_OBJECTS, 8)?;
    let mut data_objects = Vec::with_capacity(data_count);
    for _ in 0..data_count {
        let id = DataId::new(dr.uleb_u32()?);
        let name = dr.read_str(&strings)?.to_owned();
        let align = dr.uleb_u32()?;
        let sec_raw = dr.u8()?;
        let section = DataSection::from_u8(sec_raw).ok_or(CodecError::InvalidTag {
            what: "DataSection",
            raw: sec_raw as u32,
        })?;
        let link_raw = dr.u8()?;
        let linkage = Linkage::from_u8(link_raw).ok_or(CodecError::InvalidTag {
            what: "Linkage",
            raw: link_raw as u32,
        })?;
        let vis_raw = dr.u8()?;
        let visibility = Visibility::from_u8(vis_raw).ok_or(CodecError::InvalidTag {
            what: "Visibility",
            raw: vis_raw as u32,
        })?;
        let writable = dr.bool()?;
        let byte_len = dr.read_count("data.bytes", 1 << 28, 1)?;
        let raw_bytes = dr.take(byte_len)?.to_vec();
        let reloc_count = dr.read_count("data.relocs", MAX_AUX, 12)?;
        let mut relocs = Vec::with_capacity(reloc_count);
        for _ in 0..reloc_count {
            let offset = dr.uleb_u32()?;
            let target_ref = decode_global_ref(&mut dr)?;
            let addend = dr.i64_le()?;
            let kind_raw = dr.u8()?;
            let kind = DataRelocKind::from_u8(kind_raw).ok_or(CodecError::InvalidTag {
                what: "DataRelocKind",
                raw: kind_raw as u32,
            })?;
            relocs.push(DataReloc {
                offset,
                target: target_ref,
                addend,
                kind,
            });
        }
        data_objects.push(DataObject {
            id,
            name,
            align,
            section,
            linkage,
            visibility,
            writable,
            bytes: raw_bytes,
            relocs,
        });
    }
    let gasm_count = dr.read_count("global_asm", MAX_AUX, 1)?;
    let mut global_asm = Vec::with_capacity(gasm_count);
    for _ in 0..gasm_count {
        global_asm.push(dr.read_str(&strings)?.to_owned());
    }
    dr.ensure_eof("DataObjects")?;

    // 4. Decode ExternFuncs + func_index
    let mut er = Reader::new(externs_sec);
    let ext_count = er.read_count("extern_funcs", MAX_FUNCS, 6)?;
    let mut extern_funcs = Vec::with_capacity(ext_count);
    for _ in 0..ext_count {
        let id = FuncId::new(er.uleb_u32()?);
        let name = er.read_str(&strings)?.to_owned();
        let sig = decode_sig(&mut er)?;
        let link_raw = er.u8()?;
        let linkage = Linkage::from_u8(link_raw).ok_or(CodecError::InvalidTag {
            what: "Linkage",
            raw: link_raw as u32,
        })?;
        let vis_raw = er.u8()?;
        let visibility = Visibility::from_u8(vis_raw).ok_or(CodecError::InvalidTag {
            what: "Visibility",
            raw: vis_raw as u32,
        })?;
        extern_funcs.push(ExternFunc {
            id,
            name,
            sig,
            linkage,
            visibility,
        });
    }
    let idx_count = er.read_count("func_index", MAX_FUNCS, 2)?;
    let mut func_index = Vec::with_capacity(idx_count);
    for _ in 0..idx_count {
        let kind = er.u8()?;
        let slot = er.uleb_u32()?;
        let entry = match kind {
            0 => FuncEntry::Defined(slot),
            1 => FuncEntry::Extern(slot),
            _ => {
                return Err(CodecError::InvalidTag {
                    what: "FuncEntry",
                    raw: kind as u32,
                });
            }
        };
        func_index.push(entry);
    }
    er.ensure_eof("ExternFuncs")?;

    // 5. Decode & validate FunctionIndex ranges (non-overlapping, non-empty, in-bounds)
    let mut fir = Reader::new(func_idx_sec);
    let fn_count = fir.read_count("functions", MAX_FUNCS, 16)?;
    let mut fn_ranges: Vec<(u64, u64)> = Vec::with_capacity(fn_count);
    for i in 0..fn_count {
        let off = fir.u64_le()?;
        let len = fir.u64_le()?;
        if len == 0 {
            return Err(CodecError::InvalidRecord(format!(
                "function {i} index entry has zero length"
            )));
        }
        let end = off.checked_add(len).ok_or_else(|| {
            CodecError::InvalidRecord(format!("function {i} index range overflow"))
        })?;
        if end > func_bodies_sec.len() as u64 {
            return Err(CodecError::InvalidRecord(format!(
                "function {i} body [{off}..{end}] exceeds FunctionBodies length {}",
                func_bodies_sec.len()
            )));
        }
        fn_ranges.push((off, end));
    }
    fir.ensure_eof("FunctionIndex")?;

    // Reject overlapping or duplicate FunctionIndex ranges to prevent memory amplification
    let mut sorted_fn_ranges = fn_ranges.clone();
    sorted_fn_ranges.sort_unstable();
    for pair in sorted_fn_ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(CodecError::InvalidRecord(format!(
                "overlapping or duplicate FunctionIndex ranges [{}..{}) and [{}..{})",
                pair[0].0, pair[0].1, pair[1].0, pair[1].1
            )));
        }
    }

    // Validate module-level ID ranges per Spec §6.2
    let num_data = data_objects.len();
    let num_funcs = func_index.len();
    let num_externs = extern_funcs.len();

    for d in &data_objects {
        check_id_bound("DataId", d.id.raw(), num_data)?;
        for rel in &d.relocs {
            check_global_ref(rel.target, num_funcs, num_data)?;
        }
    }
    for ext in &extern_funcs {
        check_id_bound("FuncId", ext.id.raw(), num_funcs)?;
    }
    for (idx, entry) in func_index.iter().enumerate() {
        match *entry {
            FuncEntry::Defined(slot) => {
                if (slot as usize) >= fn_count {
                    return Err(CodecError::InvalidRecord(format!(
                        "func_index[{idx}] Defined({slot}) out of bounds (functions len={fn_count})"
                    )));
                }
            }
            FuncEntry::Extern(slot) => {
                if (slot as usize) >= num_externs {
                    return Err(CodecError::InvalidRecord(format!(
                        "func_index[{idx}] Extern({slot}) out of bounds (extern_funcs len={num_externs})"
                    )));
                }
            }
        }
    }

    // 5b. Decode optional FunctionAliases section
    let aliases = if let Some(aliases_sec) = sec_slices[6] {
        let mut ar = Reader::new(aliases_sec);
        let alias_count = ar.read_count("aliases", MAX_FUNCS, 4)?;
        let mut out = Vec::with_capacity(alias_count);
        for _ in 0..alias_count {
            let name = ar.read_str(&strings)?.to_owned();
            let target = FuncId::new(ar.uleb_u32()?);
            let link_raw = ar.u8()?;
            let linkage = Linkage::from_u8(link_raw).ok_or(CodecError::InvalidTag {
                what: "Linkage",
                raw: link_raw as u32,
            })?;
            let vis_raw = ar.u8()?;
            let visibility = Visibility::from_u8(vis_raw).ok_or(CodecError::InvalidTag {
                what: "Visibility",
                raw: vis_raw as u32,
            })?;
            out.push(FuncAlias {
                name,
                target,
                linkage,
                visibility,
            });
        }
        ar.ensure_eof("Aliases")?;
        out
    } else {
        Vec::new()
    };
    for alias in &aliases {
        check_id_bound("FuncId", alias.target.raw(), num_funcs)?;
    }

    // 6. Decode FunctionBodies & validate all per-function ID ranges
    let mut functions = Vec::with_capacity(fn_count);
    for (off, end) in fn_ranges {
        let mut fr = Reader::new(&func_bodies_sec[off as usize..end as usize]);
        functions.push(decode_function(&mut fr, &strings, num_funcs, num_data)?);
    }

    Ok(Module {
        target,
        functions,
        extern_funcs,
        func_index,
        data_objects,
        global_asm,
        aliases,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::ModuleBuilder;

    #[test]
    fn encode_module_into_matches_encode_module_with_or_without_prefix() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "add_one",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let x = fb.param(0);
            let one = fb.const_int(TypeId::I64, 1);
            let y = fb.binop(Opcode::Add, InstFlags::NONE, x, one);
            fb.ret(&[y]);
            fb.finish();
        }
        let module = mb.finish();

        let standalone = encode_module(&module);
        let mut empty_out = Vec::new();
        encode_module_into(&module, &mut empty_out);
        assert_eq!(empty_out, standalone);

        let prefix = b"WZLT_HEADER_PREFIX_BYTES_0123456789abcdef";
        let mut prefixed = prefix.to_vec();
        encode_module_into(&module, &mut prefixed);
        assert_eq!(&prefixed[..prefix.len()], prefix);
        assert_eq!(&prefixed[prefix.len()..], standalone.as_slice());
        assert_eq!(decode_module(&prefixed[prefix.len()..]).unwrap(), module);
    }

    #[test]
    fn decode_module_unchecked_skips_trailer_hash_but_validates_structure() {
        let target = TargetSpec::parse("aarch64-apple-darwin").expect("parse target");
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("id", vec![TypeId::I32], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.param(0);
            fb.ret(&[p]);
            fb.finish();
        }
        let module = mb.finish();
        let mut bytes = encode_module(&module);
        assert_eq!(decode_module_unchecked(&bytes).expect("unchecked valid"), module);

        // Corrupt the trailing BLAKE3 digest: checked decode rejects, unchecked accepts.
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        assert_eq!(decode_module(&bytes), Err(CodecError::ChecksumMismatch));
        assert_eq!(
            decode_module_unchecked(&bytes).expect("unchecked skips trailer"),
            module
        );

        // Header magic and bounds remain strictly enforced.
        bytes[0] ^= 0xFF;
        assert_eq!(decode_module_unchecked(&bytes), Err(CodecError::InvalidMagic));
        assert_eq!(decode_module_unchecked(&bytes[..4]), Err(CodecError::UnexpectedEof));
    }
}
