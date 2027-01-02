use super::*;

/// Ephemeral WZIR for direct in-process transfer only. Never persist this format.
pub const WZIR_FLAG_UNHASHED: u32 = 1;
/// Ephemeral raw little-endian bulk encoding for `blocks`, `values`, `insts`/`inst_links`,
/// and `operand_pool` (paired with [`WZIR_FLAG_UNHASHED`]). Never persist this format.
pub const WZIR_FLAG_FAST_BULK: u32 = 1 << 2;

pub fn encode_module_unhashed_into(module: &Module, out: &mut Vec<u8>) {
    encode_module_inner(module, out, WZIR_FLAG_UNHASHED);
}

/// Encodes `module` into ephemeral in-process `WZIR` using raw little-endian bulk arrays
/// (eliminating per-instruction/operand LEB128 varint encoding and BLAKE3 trailer hashing).
pub fn encode_module_fast_inproc_into(module: &Module, out: &mut Vec<u8>) {
    encode_module_inner(module, out, WZIR_FLAG_UNHASHED | WZIR_FLAG_FAST_BULK);
}

pub(super) fn append_trailer(out: &mut Vec<u8>, start: usize, flags: u32) {
    let trailer = if flags == 0 {
        *blake3::hash(&out[start..]).as_bytes()
    } else {
        [0; BLAKE3_TRAILER_LEN]
    };
    out.extend_from_slice(&trailer);
}

/// Inspect the flags of an already decoded WZIR slice.
pub fn wzir_is_unhashed(bytes: &[u8]) -> bool {
    bytes.get(8..12).is_some_and(|b| {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]]) & WZIR_FLAG_UNHASHED != 0
    })
}

/// Only for freshly encoded in-process IR. Rebuild CFG edges before optimization or LTO.
pub fn decode_module_inproc_trusted(bytes: &[u8], recompute_cfg: bool) -> Result<Module, CodecError> {
    decode_module_inner(bytes, DecodeMode::Trusted { recompute_cfg }, &mut |_, _| true)
}

#[inline]
pub(super) fn encode_func_bulk_arrays(w: &mut Writer, func: &Function, fast_bulk: bool) {
    if !fast_bulk {
        w.uleb(func.blocks.len() as u64);
        for blk in &func.blocks {
            w.uleb(blk.first_inst.raw() as u64);
            w.uleb(blk.last_inst.raw() as u64);
            w.uleb(blk.region.raw() as u64);
            w.bool(blk.cold);
        }
        w.uleb(func.values.len() as u64);
        for v in &func.values {
            w.uleb(v.def as u64);
            w.u16_le(v.ty.raw());
            w.u16_le(v.flags.raw());
        }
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
        w.uleb(func.operand_pool.len() as u64);
        for &word in &func.operand_pool {
            w.uleb(word as u64);
        }
        return;
    }

    let need = 16
        + func.blocks.len() * 13
        + func.values.len() * 8
        + func.insts.len() * 28
        + func.operand_pool.len() * 4;
    w.buf.reserve(need);

    w.u32_le(func.blocks.len() as u32);
    for blk in &func.blocks {
        w.u32_le(blk.first_inst.raw());
        w.u32_le(blk.last_inst.raw());
        w.u32_le(blk.region.raw());
        w.u8(u8::from(blk.cold));
    }

    w.u32_le(func.values.len() as u32);
    for v in &func.values {
        w.u32_le(v.def);
        w.u16_le(v.ty.raw());
        w.u16_le(v.flags.raw());
    }

    w.u32_le(func.insts.len() as u32);
    for (inst, link) in func.insts.iter().zip(func.inst_links.iter()) {
        w.u16_le(inst.op as u16);
        w.u16_le(inst.flags.raw());
        w.u16_le(inst.ops_len);
        w.u16_le(inst.aux);
        w.u32_le(inst.result.raw());
        w.u32_le(inst.ops_start);
        w.u32_le(link.prev.raw());
        w.u32_le(link.next.raw());
        w.u32_le(link.block.raw());
    }

    w.u32_le(func.operand_pool.len() as u32);
    for &word in &func.operand_pool {
        w.u32_le(word);
    }
}

#[allow(clippy::type_complexity)]
pub(super) fn decode_func_bulk_arrays(
    r: &mut Reader<'_>,
    fast_bulk: bool,
) -> Result<(Vec<Block>, Vec<ValueMeta>, Vec<Inst>, Vec<InstLink>, Vec<u32>), CodecError> {
    if !fast_bulk {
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
            insts.push(Inst { op, flags, result, ops_start, ops_len, aux });
            inst_links.push(InstLink { prev, next, block });
        }

        let op_count = r.read_count("func.operand_pool", MAX_OPERANDS, 1)?;
        let mut operand_pool = Vec::with_capacity(op_count);
        for _ in 0..op_count {
            operand_pool.push(r.uleb_u32()?);
        }
        return Ok((blocks, values, insts, inst_links, operand_pool));
    }

    let block_count = r.u32_le()? as usize;
    let b_raw = r.take(block_count.checked_mul(13).ok_or(CodecError::UnexpectedEof)?)?;
    let mut blocks = Vec::with_capacity(block_count);
    for c in b_raw.as_chunks::<13>().0 {
        let first_inst = InstId::new(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        let last_inst = InstId::new(u32::from_le_bytes([c[4], c[5], c[6], c[7]]));
        let region = RegionId::new(u32::from_le_bytes([c[8], c[9], c[10], c[11]]));
        let cold = c[12] != 0;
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

    let val_count = r.u32_le()? as usize;
    let v_raw = r.take(val_count.checked_mul(8).ok_or(CodecError::UnexpectedEof)?)?;
    let mut values = Vec::with_capacity(val_count);
    for c in v_raw.as_chunks::<8>().0 {
        let def = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        let ty_raw = u16::from_le_bytes([c[4], c[5]]);
        let ty = TypeId::from_raw(ty_raw).ok_or(CodecError::InvalidTag {
            what: "TypeId",
            raw: ty_raw as u32,
        })?;
        let flags = ValueFlags(u16::from_le_bytes([c[6], c[7]]));
        values.push(ValueMeta { def, ty, flags });
    }

    let inst_count = r.u32_le()? as usize;
    let i_raw = r.take(inst_count.checked_mul(28).ok_or(CodecError::UnexpectedEof)?)?;
    let mut insts = Vec::with_capacity(inst_count);
    let mut inst_links = Vec::with_capacity(inst_count);
    for c in i_raw.as_chunks::<28>().0 {
        let op_raw = u16::from_le_bytes([c[0], c[1]]);
        let op = Opcode::from_u16(op_raw).ok_or(CodecError::InvalidTag {
            what: "Opcode",
            raw: op_raw as u32,
        })?;
        let flags = InstFlags(u16::from_le_bytes([c[2], c[3]]));
        let ops_len = u16::from_le_bytes([c[4], c[5]]);
        let aux = u16::from_le_bytes([c[6], c[7]]);
        let result = ValueId::new(u32::from_le_bytes([c[8], c[9], c[10], c[11]]));
        let ops_start = u32::from_le_bytes([c[12], c[13], c[14], c[15]]);
        let prev = InstId::new(u32::from_le_bytes([c[16], c[17], c[18], c[19]]));
        let next = InstId::new(u32::from_le_bytes([c[20], c[21], c[22], c[23]]));
        let block = BlockId::new(u32::from_le_bytes([c[24], c[25], c[26], c[27]]));
        insts.push(Inst { op, flags, result, ops_start, ops_len, aux });
        inst_links.push(InstLink { prev, next, block });
    }

    let op_count = r.u32_le()? as usize;
    let o_raw = r.take(op_count.checked_mul(4).ok_or(CodecError::UnexpectedEof)?)?;
    let mut operand_pool = Vec::with_capacity(op_count);
    for c in o_raw.as_chunks::<4>().0 {
        operand_pool.push(u32::from_le_bytes(*c));
    }

    Ok((blocks, values, insts, inst_links, operand_pool))
}

/// Maximum decoded `global_asm` bytes for untrusted WZIR inputs (matching `data.bytes`).
const MAX_UNTRUSTED_GLOBAL_ASM_BYTES: usize = 1 << 28;

/// Decodes `global_asm` entries with an untrusted cumulative byte cap to prevent
/// string-table amplification OOM from malformed inputs while allowing legitimate
/// deduplicated modules to round-trip cleanly.
pub(super) fn decode_global_asm(
    dr: &mut Reader<'_>,
    strings: &[&str],
    mode: DecodeMode,
) -> Result<Vec<String>, CodecError> {
    let gasm_count = dr.read_count("global_asm", MAX_AUX, 1)?;
    let byte_budget = if matches!(mode, DecodeMode::Trusted { .. }) {
        usize::MAX
    } else {
        MAX_UNTRUSTED_GLOBAL_ASM_BYTES
    };
    let mut total_bytes = 0usize;
    let mut global_asm = Vec::with_capacity(gasm_count);
    for _ in 0..gasm_count {
        let s = dr.read_str(strings)?;
        total_bytes = total_bytes.saturating_add(s.len());
        if total_bytes > byte_budget {
            return Err(CodecError::CountExceedsLimit {
                what: "global_asm_bytes",
                count: total_bytes as u64,
            });
        }
        global_asm.push(s.to_owned());
    }
    Ok(global_asm)
}

#[derive(Clone, Copy)]
pub(super) enum DecodeMode {
    Checked,
    Envelope,
    Trusted { recompute_cfg: bool },
}

impl DecodeMode {
    pub(super) fn verify(self, flags: u32, payload: &[u8], trailer: &[u8]) -> Result<(), CodecError> {
        if matches!(self, Self::Checked) && blake3::hash(payload).as_bytes() != trailer {
            return Err(CodecError::ChecksumMismatch);
        }
        if flags != 0 {
            if matches!(flags, WZIR_FLAG_UNHASHED | 5) && matches!(self, Self::Trusted { .. }) {
                return Ok(());
            }
            return Err(CodecError::InvalidHeaderFlags(flags));
        }
        if matches!(self, Self::Trusted { .. }) && blake3::hash(payload).as_bytes() != trailer {
            return Err(CodecError::ChecksumMismatch);
        }
        Ok(())
    }

    pub(super) fn finish(self, f: &mut Function, funcs: usize, data: usize) -> Result<(), CodecError> {
        match self {
            Self::Trusted { recompute_cfg: false } => return Ok(()),
            Self::Trusted { recompute_cfg: true } => {}
            _ => validate_decoded_function(f, funcs, data)?,
        }
        f.recompute_cfg();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModuleBuilder;

    #[test]
    fn ephemeral_wzir_requires_trust_and_optional_cfg_rebuild() {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let id = mb.declare_function("branch", vec![], vec![], CallingConv::C);
        let mut fb = mb.build_function(id);
        let entry = fb.create_block();
        let exit = fb.create_block();
        fb.switch_to_block(entry);
        fb.jump(exit);
        fb.switch_to_block(exit);
        fb.ret(&[]);
        fb.finish();
        let module = mb.finish();
        let mut bytes = Vec::new();
        encode_module_unhashed_into(&module, &mut bytes);
        assert!(wzir_is_unhashed(&bytes));
        assert_eq!(&bytes[bytes.len() - 32..], &[0; 32]);
        let rejected = Err(CodecError::InvalidHeaderFlags(WZIR_FLAG_UNHASHED));
        assert_eq!(decode_module(&bytes), Err(CodecError::ChecksumMismatch));
        assert_eq!(decode_module_unchecked(&bytes), rejected);
        assert_eq!(decode_module_selective_unchecked(&bytes, &mut |_, _| false), rejected);
        assert_eq!(decode_module_inproc_trusted(&bytes, true).unwrap(), module);
        let mut emit = decode_module_inproc_trusted(&bytes, false).unwrap();
        assert!(emit.functions[0].cfg_edges.is_empty());
        emit.functions[0].recompute_cfg();
        assert_eq!(emit, module);
        assert_eq!(emit.functions[0].block_succs(entry), &[exit]);

        let mut fast = Vec::new();
        encode_module_fast_inproc_into(&module, &mut fast);
        assert!(wzir_is_unhashed(&fast));
        assert_eq!(decode_module(&fast), Err(CodecError::ChecksumMismatch));
        assert_eq!(decode_module_unchecked(&fast), Err(CodecError::InvalidHeaderFlags(WZIR_FLAG_UNHASHED | WZIR_FLAG_FAST_BULK)));
        assert_eq!(decode_module_inproc_trusted(&fast, true).unwrap(), module);

        bytes[8] |= 2;
        assert_eq!(decode_module_inproc_trusted(&bytes, false), Err(CodecError::InvalidHeaderFlags(3)));
        let mut hashed = encode_module(&module);
        assert_eq!(hashed.len(), bytes.len());
        *hashed.last_mut().unwrap() ^= 1;
        assert_eq!(decode_module_inproc_trusted(&hashed, true), Err(CodecError::ChecksumMismatch));
    }

    #[test]
    fn repeated_large_global_asm_round_trips_in_checked_and_trusted_modes() {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let big = "a".repeat(1024 * 1024);
        for _ in 0..17 {
            mb.add_global_asm(big.clone());
        }
        let module = mb.finish();
        let hashed = encode_module(&module);
        let decoded = decode_module(&hashed).expect("checked decode must allow 17 MiB global_asm");
        assert_eq!(decoded.global_asm.len(), 17);
        assert_eq!(decoded.global_asm[0].len(), 1024 * 1024);

        let mut unhashed = Vec::new();
        encode_module_unhashed_into(&module, &mut unhashed);
        let trusted = decode_module_inproc_trusted(&unhashed, false)
            .expect("trusted decode must allow deduplicated global_asm");
        assert_eq!(trusted.global_asm.len(), 17);
    }
}
