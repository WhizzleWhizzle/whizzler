use super::*;

/// Ephemeral WZIR for direct in-process transfer only. Never persist this format.
pub const WZIR_FLAG_UNHASHED: u32 = 1;

pub fn encode_module_unhashed_into(module: &Module, out: &mut Vec<u8>) {
    encode_module_inner(module, out, WZIR_FLAG_UNHASHED);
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
            if flags == WZIR_FLAG_UNHASHED && matches!(self, Self::Trusted { .. }) {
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
