//! WZIR v3 textual parser extensions: scalable `nxv*` types, extended Arm64/Wasm features,
//! `ExternFunc.import_module`, `StackSlot.scalable`, `AsmOperandKind::Label`, `InlineAsmBr`,
//! `SveOp`, `WasmSimd`, `MemSize`, `MemGrow`, `AtomicWait`, `AtomicNotify`, and `VaStart`.

use super::*;
use crate::sve::{SveData, WasmSimdOp};

pub(super) fn parse_scalable_type(name: &str) -> Option<TypeId> {
    match name {
        "nxv16i8" => Some(TypeId::NXV16_I8),
        "nxv8i16" => Some(TypeId::NXV8_I16),
        "nxv4i32" => Some(TypeId::NXV4_I32),
        "nxv2i64" => Some(TypeId::NXV2_I64),
        "nxv8f16" => Some(TypeId::NXV8_F16),
        "nxv4f32" => Some(TypeId::NXV4_F32),
        "nxv2f64" => Some(TypeId::NXV2_F64),
        "nxv16i1" => Some(TypeId::NXV16_I1),
        "nxv8i1" => Some(TypeId::NXV8_I1),
        "nxv4i1" => Some(TypeId::NXV4_I1),
        "nxv2i1" => Some(TypeId::NXV2_I1),
        "nxv2i8" => Some(TypeId::NXV2_I8),
        "nxv4i8" => Some(TypeId::NXV4_I8),
        "nxv8i8" => Some(TypeId::NXV8_I8),
        "nxv2i16" => Some(TypeId::NXV2_I16),
        "nxv4i16" => Some(TypeId::NXV4_I16),
        "nxv2i32" => Some(TypeId::NXV2_I32),
        _ => None,
    }
}

impl Parser {
    /// Parses optional parameter ABI attributes following a parameter type:
    /// `sret` | `byval(size, align)` | `block` | `block_end` then optional `zext` | `sext`.
    pub(super) fn parse_param_attrs(&mut self) -> Result<ParamAttrs, ParseError> {
        let mut attrs = ParamAttrs::PLAIN;
        let mut kind_set = false;
        while let TokKind::Ident(kw) = self.peek_kind() {
            let kind = match kw.as_str() {
                "sret" => {
                    self.bump();
                    ParamKind::SRet
                }
                "byval" => {
                    self.bump();
                    self.expect(&TokKind::LParen)?;
                    let size = self.expect_u32()?;
                    self.expect(&TokKind::Comma)?;
                    let align = self.expect_u32()?;
                    self.expect(&TokKind::RParen)?;
                    ParamKind::ByVal { size, align }
                }
                "block" | "block_end" => {
                    let last = kw == "block_end";
                    self.bump();
                    ParamKind::Block { last }
                }
                _ => break,
            };
            if kind_set {
                let t = self.cur().clone();
                return Err(self.err_at(t.line, t.col, "conflicting parameter kind attributes"));
            }
            kind_set = true;
            attrs.kind = kind;
        }
        attrs.ext = self.parse_abi_ext()?;
        Ok(attrs)
    }

    pub(super) fn parse_features_ext(&mut self, arch: Arch) -> Result<CpuFeatures, ParseError> {
        self.expect(&TokKind::LBracket)?;
        let mut names = Vec::new();
        if *self.peek_kind() != TokKind::RBracket {
            loop {
                let tok = self.cur().clone();
                let ident = self.expect_ident()?;
                names.push((ident, tok.line, tok.col));
                if *self.peek_kind() == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokKind::RBracket)?;
        match arch {
            Arch::AArch64 => {
                let mut f = Arm64Features::default();
                for (name, line, col) in names {
                    match name.as_str() {
                        "neon" => f.neon = true,
                        "dotprod" => f.dotprod = true,
                        "lse" => f.lse = true,
                        "lse2" => f.lse2 = true,
                        "fp16" => f.fp16 = true,
                        "crc" => f.crc = true,
                        "sha2" => f.sha2 = true,
                        "rcpc" => f.rcpc = true,
                        "sve" => f.sve = true,
                        "sve2" => f.sve2 = true,
                        "f32mm" => f.f32mm = true,
                        "f64mm" => f.f64mm = true,
                        "i8mm" => f.i8mm = true,
                        "sve2_aes" | "sve2-aes" => f.sve2_aes = true,
                        "sve2_sm4" | "sve2-sm4" => f.sve2_sm4 = true,
                        "sve2_sha3" | "sve2-sha3" => f.sve2_sha3 = true,
                        "sve2_bitperm" | "sve2-bitperm" => f.sve2_bitperm = true,
                        _ => {
                            return Err(self.err_at(
                                line,
                                col,
                                format!("unknown AArch64 feature '{name}'"),
                            ));
                        }
                    }
                }
                Ok(CpuFeatures::AArch64(f))
            }
            Arch::X86_64 => {
                let mut f = X86_64Features::default();
                for (name, line, col) in names {
                    match name.as_str() {
                        "sse3" => f.sse3 = true,
                        "ssse3" => f.ssse3 = true,
                        "sse41" | "sse4.1" => f.sse41 = true,
                        "sse42" | "sse4.2" => f.sse42 = true,
                        "popcnt" => f.popcnt = true,
                        "bmi1" => f.bmi1 = true,
                        "bmi2" => f.bmi2 = true,
                        "lzcnt" => f.lzcnt = true,
                        "f16c" => f.f16c = true,
                        "avx" => f.avx = true,
                        "avx2" => f.avx2 = true,
                        "fma" => f.fma = true,
                        "avx512f" => f.avx512f = true,
                        "avx512bw" => f.avx512bw = true,
                        "avx512dq" => f.avx512dq = true,
                        "avx512vl" => f.avx512vl = true,
                        "avx512vbmi" => f.avx512vbmi = true,
                        "avx512vpopcntdq" => f.avx512vpopcntdq = true,
                        "avx_vnni" | "avxvnni" => f.avx_vnni = true,
                        "avx512_vnni" | "avx512vnni" => f.avx512_vnni = true,
                        "avx512_bf16" | "avx512bf16" => f.avx512_bf16 = true,
                        "avx512_vbmi2" | "avx512vbmi2" => f.avx512_vbmi2 = true,
                        "avx_ifma" | "avxifma" => f.avx_ifma = true,
                        "avx512_ifma" | "avx512ifma" => f.avx512_ifma = true,
                        "cx16" | "cmpxchg16b" => f.cx16 = true,
                        "xsave_xgetbv" | "xsave" | "xgetbv" => f.xsave_xgetbv = true,
                        _ => {
                            return Err(self.err_at(
                                line,
                                col,
                                format!("unknown x86_64 feature '{name}'"),
                            ));
                        }
                    }
                }
                Ok(CpuFeatures::X86_64(f))
            }
            Arch::Wasm32 => {
                let mut f = WasmFeatures::default();
                for (name, line, col) in names {
                    match name.as_str() {
                        "simd128" => f.simd128 = true,
                        "bulk_memory" | "bulk-memory" => f.bulk_memory = true,
                        "sign_ext" | "sign-ext" => f.sign_ext = true,
                        "nontrapping_fptoint" | "nontrapping-fptoint" => {
                            f.nontrapping_fptoint = true
                        }
                        "mutable_globals" | "mutable-globals" => f.mutable_globals = true,
                        "multivalue" => f.multivalue = true,
                        "reference_types" | "reference-types" => f.reference_types = true,
                        "tail_call" | "tail-call" => f.tail_call = true,
                        "relaxed_simd" | "relaxed-simd" => f.relaxed_simd = true,
                        "atomics" => f.atomics = true,
                        "exception_handling" | "exception-handling" => f.exception_handling = true,
                        _ => {
                            return Err(self.err_at(
                                line,
                                col,
                                format!("unknown wasm32 feature '{name}'"),
                            ));
                        }
                    }
                }
                Ok(CpuFeatures::Wasm32(f))
            }
        }
    }

    pub(super) fn parse_extern_ext(&mut self) -> Result<ParsedExtern, ParseError> {
        let name = self.expect_sym()?;
        self.expect(&TokKind::LParen)?;
        let mut params = Vec::new();
        let mut param_attrs = Vec::new();
        let mut variadic = false;
        if *self.peek_kind() != TokKind::RParen {
            loop {
                if *self.peek_kind() == TokKind::Dots {
                    self.bump();
                    variadic = true;
                    break;
                }
                params.push(self.parse_type()?);
                param_attrs.push(self.parse_param_attrs()?);
                if *self.peek_kind() == TokKind::Comma {
                    self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect(&TokKind::RParen)?;
        let (returns, ret_attrs) = self.parse_returns()?;
        let mut import_module = if self.try_kw("import") {
            Some(self.expect_str()?)
        } else {
            None
        };
        let mut cc = CallingConv::C;
        let mut linkage = Linkage::External;
        let mut visibility = Visibility::Default;

        if *self.peek_kind() == TokKind::LBracket {
            self.bump();
            while *self.peek_kind() != TokKind::RBracket {
                let kt = self.cur().clone();
                let key = self.expect_ident()?;
                self.expect(&TokKind::Eq)?;
                match key.as_str() {
                    "cc" => {
                        let v = self.expect_ident()?;
                        cc = parse_cc(&v).ok_or_else(|| {
                            self.err_at(kt.line, kt.col, format!("unknown calling conv '{v}'"))
                        })?;
                    }
                    "linkage" => {
                        let v = self.expect_ident()?;
                        linkage = Linkage::parse(&v).ok_or_else(|| {
                            self.err_at(kt.line, kt.col, format!("unknown linkage '{v}'"))
                        })?;
                    }
                    "vis" => {
                        let v = self.expect_ident()?;
                        visibility = Visibility::parse(&v).ok_or_else(|| {
                            self.err_at(kt.line, kt.col, format!("unknown visibility '{v}'"))
                        })?;
                    }
                    "import" => {
                        import_module = Some(self.expect_str()?);
                    }
                    _ => {
                        return Err(self.err_at(
                            kt.line,
                            kt.col,
                            format!("unknown extern attribute '{key}'"),
                        ));
                    }
                }
            }
            self.expect(&TokKind::RBracket)?;
        }

        Ok(ParsedExtern {
            name,
            sig: Signature {
                params,
                returns,
                calling_conv: cc,
                variadic,
                param_attrs: canonical_param_attrs(param_attrs),
                ret_attrs,
            },
            linkage,
            visibility,
            import_module,
        })
    }

    pub(super) fn parse_slot_ext(&mut self) -> Result<ParsedSlot, ParseError> {
        let local_name = self.expect_local()?;
        self.expect(&TokKind::Colon)?;
        self.expect_kw("size")?;
        let size = self.expect_u32()?;
        self.expect(&TokKind::Comma)?;
        self.expect_kw("align")?;
        let align = self.expect_u32()?;
        let scalable = self.try_kw("scalable");
        let mut addr_taken = false;
        let mut name = None;
        if *self.peek_kind() == TokKind::LBracket {
            self.bump();
            while *self.peek_kind() != TokKind::RBracket {
                let kt = self.cur().clone();
                let key = self.expect_ident()?;
                self.expect(&TokKind::Eq)?;
                match key.as_str() {
                    "addr_taken" => addr_taken = self.expect_bool()?,
                    "name" => name = Some(self.expect_str()?),
                    _ => {
                        return Err(self.err_at(
                            kt.line,
                            kt.col,
                            format!("unknown slot attribute '{key}'"),
                        ));
                    }
                }
            }
            self.expect(&TokKind::RBracket)?;
        }
        Ok(ParsedSlot {
            local_name,
            slot: StackSlot {
                size,
                align,
                addr_taken,
                name,
                scalable,
            },
        })
    }

    pub(super) fn parse_v3_inst(
        &mut self,
        op_tok: &Token,
        head: &str,
        parts: &[&str],
    ) -> Result<Option<ParsedInstBody>, ParseError> {
        let body = match head {
            "mem_size" => {
                let mem_idx = if matches!(self.peek_kind(), TokKind::Int(_)) {
                    self.expect_u16()?
                } else {
                    0
                };
                ParsedInstBody::ValOps {
                    op: Opcode::MemSize,
                    flags: InstFlags::NONE,
                    aux: mem_idx,
                    vals: Vec::new(),
                }
            }
            "mem_grow" => {
                let delta = self.expect_local()?;
                let mem_idx = if *self.peek_kind() == TokKind::Comma {
                    self.bump();
                    self.expect_u16()?
                } else {
                    0
                };
                ParsedInstBody::ValOps {
                    op: Opcode::MemGrow,
                    flags: InstFlags::NONE,
                    aux: mem_idx,
                    vals: vec![delta],
                }
            }
            "atomic_wait" => {
                let ptr = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let expected = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let timeout = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                self.expect_kw("align")?;
                let align = self.expect_u32()?;
                ParsedInstBody::MemBulk {
                    op: Opcode::AtomicWait,
                    flags: InstFlags::NONE,
                    a: ptr,
                    b: expected,
                    c: timeout,
                    align,
                }
            }
            "atomic_notify" => {
                let ptr = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                let count = self.expect_local()?;
                self.expect(&TokKind::Comma)?;
                self.expect_kw("align")?;
                let align = self.expect_u32()?;
                ParsedInstBody::MemStore {
                    op: Opcode::AtomicNotify,
                    flags: InstFlags::NONE,
                    aux: 0,
                    ptr,
                    val: count,
                    align,
                }
            }
            "wasm_simd" => {
                let sub_str = parts.get(1).copied().ok_or_else(|| {
                    self.err_at(op_tok.line, op_tok.col, "wasm_simd requires .<op> suffix")
                })?;
                let sub = WasmSimdOp::from_str(sub_str).ok_or_else(|| {
                    self.err_at(
                        op_tok.line,
                        op_tok.col,
                        format!("unknown wasm_simd op '{sub_str}'"),
                    )
                })?;
                let mut vals = Vec::new();
                if matches!(self.peek_kind(), TokKind::Local(_)) {
                    loop {
                        vals.push(self.expect_local()?);
                        if *self.peek_kind() == TokKind::Comma {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                }
                ParsedInstBody::ValOps {
                    op: Opcode::WasmSimd,
                    flags: InstFlags::NONE,
                    aux: sub as u16,
                    vals,
                }
            }
            "sve_op" => {
                self.expect(&TokKind::LParen)?;
                self.expect_kw("op")?;
                self.expect(&TokKind::Eq)?;
                let op = self.expect_u16()?;
                self.expect(&TokKind::Comma)?;
                self.expect_kw("pred")?;
                self.expect(&TokKind::Eq)?;
                let pm_tok = self.cur().clone();
                let pm_str = self.expect_ident()?;
                let pred_mode = SveData::parse_pred_mode(&pm_str).ok_or_else(|| {
                    self.err_at(
                        pm_tok.line,
                        pm_tok.col,
                        format!("unknown sve_op pred mode '{pm_str}'"),
                    )
                })?;
                self.expect(&TokKind::Comma)?;
                self.expect_kw("flags")?;
                self.expect(&TokKind::Eq)?;
                let flags = self.expect_u8()?;
                self.expect(&TokKind::Comma)?;
                self.expect_kw("imm")?;
                self.expect(&TokKind::Eq)?;
                let imm_tok = self.cur().clone();
                let imm_raw = self.expect_i128()?;
                let imm = i32::try_from(imm_raw).map_err(|_| {
                    self.err_at(
                        imm_tok.line,
                        imm_tok.col,
                        format!("sve_op imm {imm_raw} overflows i32"),
                    )
                })?;
                self.expect(&TokKind::RParen)?;
                self.expect(&TokKind::LParen)?;
                let mut vals = Vec::new();
                if *self.peek_kind() != TokKind::RParen {
                    loop {
                        vals.push(self.expect_local()?);
                        if *self.peek_kind() == TokKind::Comma {
                            self.bump();
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&TokKind::RParen)?;
                ParsedInstBody::SveOp {
                    data: SveData {
                        op,
                        pred_mode,
                        flags,
                        imm,
                    },
                    vals,
                }
            }
            "va_start" => {
                let ptr = self.expect_local()?;
                ParsedInstBody::ValOps {
                    op: Opcode::VaStart,
                    flags: InstFlags::NONE,
                    aux: 0,
                    vals: vec![ptr],
                }
            }
            "inline_asm" => self.parse_inline_asm_ext(false)?,
            "inline_asm_br" => self.parse_inline_asm_ext(true)?,
            _ => return Ok(None),
        };
        Ok(Some(body))
    }

    pub(super) fn parse_inline_asm_ext(&mut self, is_br: bool) -> Result<ParsedInstBody, ParseError> {
        let template = self.expect_str()?;
        let mut operands = Vec::new();
        let mut clobbers = Vec::new();
        let mut options = AsmOptions::default();

        if *self.peek_kind() == TokKind::LBracket {
            self.bump();
            while *self.peek_kind() != TokKind::RBracket {
                let kt = self.cur().clone();
                let sec = self.expect_ident()?;
                match sec.as_str() {
                    "operands" => {
                        self.expect(&TokKind::LParen)?;
                        if *self.peek_kind() != TokKind::RParen {
                            loop {
                                let ot = self.cur().clone();
                                let ok = self.expect_ident()?;
                                self.expect(&TokKind::LParen)?;
                                let op = match ok.as_str() {
                                    "in" => {
                                        let constraint = self.expect_str()?;
                                        self.expect(&TokKind::Comma)?;
                                        let value = self.expect_local()?;
                                        ParsedAsmOp::In { constraint, value }
                                    }
                                    "out" => {
                                        let constraint = self.expect_str()?;
                                        self.expect(&TokKind::Comma)?;
                                        let ty = self.parse_type()?;
                                        ParsedAsmOp::Out { constraint, ty }
                                    }
                                    "inout" => {
                                        let constraint = self.expect_str()?;
                                        self.expect(&TokKind::Comma)?;
                                        let in_value = self.expect_local()?;
                                        self.expect(&TokKind::Comma)?;
                                        let out_ty = self.parse_type()?;
                                        ParsedAsmOp::InOut {
                                            constraint,
                                            in_value,
                                            out_ty,
                                        }
                                    }
                                    "lateout" => {
                                        let constraint = self.expect_str()?;
                                        self.expect(&TokKind::Comma)?;
                                        let ty = self.parse_type()?;
                                        ParsedAsmOp::LateOut { constraint, ty }
                                    }
                                    "inlateout" => {
                                        let constraint = self.expect_str()?;
                                        self.expect(&TokKind::Comma)?;
                                        let in_value = self.expect_local()?;
                                        self.expect(&TokKind::Comma)?;
                                        let out_ty = self.parse_type()?;
                                        ParsedAsmOp::InLateOut {
                                            constraint,
                                            in_value,
                                            out_ty,
                                        }
                                    }
                                    "sym" => ParsedAsmOp::Sym(self.parse_global_ref()?),
                                    "const" => ParsedAsmOp::Const(self.expect_i128()?),
                                    "label" => ParsedAsmOp::Label(self.expect_u16()?),
                                    _ => {
                                        return Err(self.err_at(
                                            ot.line,
                                            ot.col,
                                            format!("unknown inline_asm operand '{ok}'"),
                                        ));
                                    }
                                };
                                self.expect(&TokKind::RParen)?;
                                operands.push(op);
                                if *self.peek_kind() == TokKind::Comma {
                                    self.bump();
                                } else {
                                    break;
                                }
                            }
                        }
                        self.expect(&TokKind::RParen)?;
                    }
                    "clobbers" => {
                        self.expect(&TokKind::LParen)?;
                        if *self.peek_kind() != TokKind::RParen {
                            loop {
                                clobbers.push(self.expect_str()?);
                                if *self.peek_kind() == TokKind::Comma {
                                    self.bump();
                                } else {
                                    break;
                                }
                            }
                        }
                        self.expect(&TokKind::RParen)?;
                    }
                    "options" => {
                        self.expect(&TokKind::LParen)?;
                        if *self.peek_kind() != TokKind::RParen {
                            loop {
                                let ot = self.cur().clone();
                                let o = self.expect_ident()?;
                                match o.as_str() {
                                    "pure" => options.pure_asm = true,
                                    "nomem" => options.nomem = true,
                                    "readonly" => options.readonly = true,
                                    "preserves_flags" => options.preserves_flags = true,
                                    "noreturn" => options.noreturn = true,
                                    "nostack" => options.nostack = true,
                                    "att_syntax" => options.att_syntax = true,
                                    "may_unwind" => options.may_unwind = true,
                                    _ => {
                                        return Err(self.err_at(
                                            ot.line,
                                            ot.col,
                                            format!("unknown inline_asm option '{o}'"),
                                        ));
                                    }
                                }
                                if *self.peek_kind() == TokKind::Comma {
                                    self.bump();
                                } else {
                                    break;
                                }
                            }
                        }
                        self.expect(&TokKind::RParen)?;
                    }
                    _ => {
                        return Err(self.err_at(
                            kt.line,
                            kt.col,
                            format!("unknown inline_asm section '{sec}'"),
                        ));
                    }
                }
                if *self.peek_kind() == TokKind::Comma {
                    self.bump();
                }
            }
            self.expect(&TokKind::RBracket)?;
        }

        if !is_br {
            return Ok(ParsedInstBody::InlineAsm {
                template,
                operands,
                clobbers,
                options,
            });
        }

        self.expect_kw("to")?;
        let fallthrough = if self.try_kw("noreturn") {
            None
        } else {
            Some(self.expect_ident()?)
        };
        let mut labels = Vec::new();
        if *self.peek_kind() == TokKind::LBracket {
            self.bump();
            self.expect_kw("labels")?;
            self.expect(&TokKind::LParen)?;
            if *self.peek_kind() != TokKind::RParen {
                loop {
                    labels.push(self.expect_ident()?);
                    if *self.peek_kind() == TokKind::Comma {
                        self.bump();
                    } else {
                        break;
                    }
                }
            }
            self.expect(&TokKind::RParen)?;
            self.expect(&TokKind::RBracket)?;
        }
        Ok(ParsedInstBody::InlineAsmBr {
            template,
            operands,
            clobbers,
            options,
            fallthrough,
            labels,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_inline_asm(
    func: &mut Function,
    op: Opcode,
    res_vid: ValueId,
    template: String,
    operands: Vec<ParsedAsmOp>,
    clobbers: Vec<String>,
    options: AsmOptions,
    fallthrough: Option<Option<String>>,
    labels: Vec<String>,
    line: usize,
    col: usize,
    lookup_val: &dyn Fn(&str, usize, usize) -> Result<ValueId, ParseError>,
    lookup_bb: &dyn Fn(&str, usize, usize) -> Result<BlockId, ParseError>,
    lookup_gref: &dyn Fn(&ParsedGlobalRef, usize, usize) -> Result<GlobalRef, ParseError>,
) -> Result<Inst, ParseError> {
    let mut rops = Vec::with_capacity(operands.len());
    for opnd in operands {
        rops.push(match opnd {
            ParsedAsmOp::In { constraint, value } => AsmOperandKind::In {
                constraint,
                value: lookup_val(&value, line, col)?,
            },
            ParsedAsmOp::Out { constraint, ty } => AsmOperandKind::Out { constraint, ty },
            ParsedAsmOp::InOut {
                constraint,
                in_value,
                out_ty,
            } => AsmOperandKind::InOut {
                constraint,
                in_value: lookup_val(&in_value, line, col)?,
                out_ty,
            },
            ParsedAsmOp::LateOut { constraint, ty } => AsmOperandKind::LateOut { constraint, ty },
            ParsedAsmOp::InLateOut {
                constraint,
                in_value,
                out_ty,
            } => AsmOperandKind::InLateOut {
                constraint,
                in_value: lookup_val(&in_value, line, col)?,
                out_ty,
            },
            ParsedAsmOp::Sym(g) => AsmOperandKind::Sym(lookup_gref(&g, line, col)?),
            ParsedAsmOp::Const(c) => AsmOperandKind::Const(c),
            ParsedAsmOp::Label(idx) => AsmOperandKind::Label(idx),
        });
    }
    let aux = u16::try_from(func.aux_asm.len()).map_err(|_| ParseError {
        line,
        col,
        message: "inline asm auxiliary table overflow (> u16::MAX)".to_owned(),
    })?;
    func.aux_asm.push(AsmData {
        template,
        operands: rops,
        clobbers,
        options,
    });
    let (ops_start, ops_len) = if let Some(ft_opt) = fallthrough {
        let mut words = Vec::with_capacity(1 + labels.len());
        words.push(match ft_opt {
            Some(ft_name) => lookup_bb(&ft_name, line, col)?.raw(),
            None => BlockId::INVALID.raw(),
        });
        for lbl in labels {
            words.push(lookup_bb(&lbl, line, col)?.raw());
        }
        func.push_operands(&words)
    } else {
        (0, 0)
    };
    Ok(Inst {
        op,
        flags: InstFlags::NONE,
        result: res_vid,
        ops_start,
        ops_len,
        aux,
    })
}

pub(super) fn resolve_sve_op(
    func: &mut Function,
    res_vid: ValueId,
    data: SveData,
    vals: Vec<String>,
    line: usize,
    col: usize,
    lookup_val: &dyn Fn(&str, usize, usize) -> Result<ValueId, ParseError>,
) -> Result<Inst, ParseError> {
    let aux = u16::try_from(func.aux_sve.len()).map_err(|_| ParseError {
        line,
        col,
        message: "sve_op auxiliary table overflow (> u16::MAX)".to_owned(),
    })?;
    func.aux_sve.push(data);
    let mut words = Vec::with_capacity(vals.len());
    for v in vals {
        words.push(lookup_val(&v, line, col)?.raw());
    }
    let (ops_start, ops_len) = func.push_operands(&words);
    Ok(Inst {
        op: Opcode::SveOp,
        flags: InstFlags::NONE,
        result: res_vid,
        ops_start,
        ops_len,
        aux,
    })
}
