//! Pure-Rust, zero-`unsafe`, bounded DWARF `.eh_frame` CIE/FDE parser and
//! delta metadata helpers shared by Linux ELF64 (`x86_64_elf`) and Intel macOS
//! Mach-O (`x86_64_macho`) binary patchers.

/// Magic prefix identifying a 40-byte relocated `.eh_frame` delta trailer
/// stored at the tail of an executable slack segment (`.wz.patch` / `__WHIZZLER_P`).
pub(crate) const EH_FRAME_TRAILER_MAGIC: &[u8; 8] = b"WZEHF1\0\0";

/// Byte size of the serialized [`EhFrameDeltaInfo`] trailer.
pub(crate) const EH_FRAME_TRAILER_LEN: usize = 40;

// DWARF Exception Header Pointer Encoding (LSB Core §10.5).
pub(crate) const DW_EH_PE_ABSPTR: u8 = 0x00;
pub(crate) const DW_EH_PE_ULEB128: u8 = 0x01;
pub(crate) const DW_EH_PE_UDATA2: u8 = 0x02;
pub(crate) const DW_EH_PE_UDATA4: u8 = 0x03;
pub(crate) const DW_EH_PE_UDATA8: u8 = 0x04;
pub(crate) const DW_EH_PE_SLEB128: u8 = 0x09;
pub(crate) const DW_EH_PE_SDATA2: u8 = 0x0A;
pub(crate) const DW_EH_PE_SDATA4: u8 = 0x0B;
pub(crate) const DW_EH_PE_SDATA8: u8 = 0x0C;
pub(crate) const DW_EH_PE_PCREL: u8 = 0x10;
pub(crate) const DW_EH_PE_OMIT: u8 = 0xFF;

/// Descriptor of relocated `.eh_frame` CIE/FDE records written into a patched
/// binary's executable slack segment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EhFrameDeltaInfo {
    /// Virtual address of the relocated `.eh_frame` payload inside the slack segment.
    pub vaddr: u64,
    /// File offset of the relocated `.eh_frame` payload inside the patched binary.
    pub fileoff: u64,
    /// Total byte length of the relocated `.eh_frame` payload (including the 4-byte zero terminator).
    pub byte_len: u64,
    /// Number of CIE records emitted.
    pub cie_count: u32,
    /// Number of FDE records emitted and relocated.
    pub fde_count: u32,
}

impl EhFrameDeltaInfo {
    pub(crate) fn encode_trailer(&self) -> [u8; EH_FRAME_TRAILER_LEN] {
        let mut out = [0u8; EH_FRAME_TRAILER_LEN];
        out[0..8].copy_from_slice(EH_FRAME_TRAILER_MAGIC);
        out[8..16].copy_from_slice(&self.vaddr.to_le_bytes());
        out[16..24].copy_from_slice(&self.fileoff.to_le_bytes());
        out[24..32].copy_from_slice(&self.byte_len.to_le_bytes());
        out[32..36].copy_from_slice(&self.cie_count.to_le_bytes());
        out[36..40].copy_from_slice(&self.fde_count.to_le_bytes());
        out
    }

    pub(crate) fn decode_trailer(
        buf: &[u8],
        seg_vaddr: u64,
        seg_fileoff: u64,
        seg_size: u64,
    ) -> Result<Option<Self>, String> {
        if seg_size < EH_FRAME_TRAILER_LEN as u64 {
            return Ok(None);
        }
        let trailer_off_u64 = seg_fileoff
            .checked_add(seg_size - EH_FRAME_TRAILER_LEN as u64)
            .ok_or_else(|| "eh_frame trailer file offset overflow".to_string())?;
        let trailer_off = usize::try_from(trailer_off_u64)
            .map_err(|_| "eh_frame trailer offset overflows usize".to_string())?;
        let Some(slice) = buf.get(trailer_off..trailer_off + EH_FRAME_TRAILER_LEN) else {
            return Err("eh_frame trailer out of binary bounds".into());
        };
        if &slice[0..8] != EH_FRAME_TRAILER_MAGIC {
            return Ok(None);
        }
        let vaddr = u64::from_le_bytes(slice[8..16].try_into().unwrap());
        let fileoff = u64::from_le_bytes(slice[16..24].try_into().unwrap());
        let byte_len = u64::from_le_bytes(slice[24..32].try_into().unwrap());
        let cie_count = u32::from_le_bytes(slice[32..36].try_into().unwrap());
        let fde_count = u32::from_le_bytes(slice[36..40].try_into().unwrap());

        let max_vaddr = seg_vaddr
            .checked_add(seg_size - EH_FRAME_TRAILER_LEN as u64)
            .ok_or_else(|| "eh_frame segment vaddr overflow".to_string())?;
        let max_fileoff = trailer_off_u64;
        if vaddr < seg_vaddr
            || vaddr.checked_add(byte_len).is_none_or(|end| end > max_vaddr)
            || fileoff < seg_fileoff
            || fileoff
                .checked_add(byte_len)
                .is_none_or(|end| end > max_fileoff)
        {
            return Err("eh_frame trailer payload range out of slack segment bounds".into());
        }
        Ok(Some(Self {
            vaddr,
            fileoff,
            byte_len,
            cie_count,
            fde_count,
        }))
    }
}

/// Parsed DWARF `.eh_frame` Common Information Entry (CIE).
#[derive(Debug, Clone)]
pub(crate) struct ParsedCie {
    /// Start offset of this CIE record within the source `.eh_frame` section.
    pub start: usize,
    /// Exclusive end offset of this CIE record within the source `.eh_frame` section.
    pub end: usize,
    /// Code alignment factor (ULEB128).
    #[allow(dead_code)]
    pub code_align: u64,
    /// Data alignment factor (SLEB128).
    #[allow(dead_code)]
    pub data_align: i64,
    /// Return address register column.
    #[allow(dead_code)]
    pub ret_reg: u64,
    /// FDE pointer encoding byte (`DW_EH_PE_*`).
    pub fde_encoding: u8,
    /// LSDA pointer encoding byte (`DW_EH_PE_OMIT` if absent).
    #[allow(dead_code)]
    pub lsda_encoding: u8,
    /// Section offset of the personality pointer field inside CIE augmentation data (if `'P'`).
    #[allow(dead_code)]
    pub personality_off: Option<usize>,
    /// Byte offset inside [`ParsedCie::bytes`] where initial CFI instructions begin.
    #[allow(dead_code)]
    pub initial_cfi_rel: usize,
    /// True when the CIE augmentation string starts with `'z'`.
    pub has_z: bool,
    /// Raw bytes of the complete CIE record (`[start..end]`).
    pub bytes: Vec<u8>,
}

/// Parsed DWARF `.eh_frame` Frame Description Entry (FDE).
#[derive(Debug, Clone)]
pub(crate) struct ParsedFde {
    /// Start offset of this FDE record within the source `.eh_frame` section.
    pub start: usize,
    /// Exclusive end offset of this FDE record within the source `.eh_frame` section.
    pub end: usize,
    /// True if this record uses 64-bit DWARF extended length & 8-byte CIE pointer.
    pub is_dwarf64: bool,
    /// Index into [`ParsedEhFrame::cies`] for this FDE's parent CIE.
    pub cie_idx: usize,
    /// Section offset of the `cie_pointer` field inside the source `.eh_frame`.
    pub cie_ptr_off: usize,
    /// Section offset of the `pc_begin` field inside the source `.eh_frame`.
    pub pc_begin_off: usize,
    /// Byte width of `pc_begin` (and `pc_range`), e.g. `4` or `8`.
    pub pc_width: usize,
    /// Inherited `fde_encoding` (`DW_EH_PE_*`) from the parent CIE.
    pub fde_encoding: u8,
    /// Initial raw signed value stored in `pc_begin` before relocation.
    pub raw_pc_begin: i64,
    /// Raw unsigned value stored in `pc_range`.
    #[allow(dead_code)]
    pub pc_range: u64,
    /// Section offset of the LSDA pointer field inside FDE augmentation data (when present).
    #[allow(dead_code)]
    pub lsda_off: Option<usize>,
    /// Byte offset inside [`ParsedFde::bytes`] where FDE CFI instructions begin.
    #[allow(dead_code)]
    pub cfi_rel: usize,
    /// Raw bytes of the complete FDE record (`[start..end]`).
    pub bytes: Vec<u8>,
}

/// Fully validated DWARF `.eh_frame` record table.
#[derive(Debug, Clone)]
pub(crate) struct ParsedEhFrame {
    pub cies: Vec<ParsedCie>,
    pub fdes: Vec<ParsedFde>,
}

#[inline]
fn read_le_u32(buf: &[u8], off: usize) -> Result<u32, String> {
    let b: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or_else(|| format!(".eh_frame truncated u32 at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u32::from_le_bytes(b))
}

#[inline]
fn read_le_u64(buf: &[u8], off: usize) -> Result<u64, String> {
    let b: [u8; 8] = buf
        .get(off..off + 8)
        .ok_or_else(|| format!(".eh_frame truncated u64 at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u64::from_le_bytes(b))
}

fn read_uleb128(buf: &[u8], cursor: &mut usize, limit: usize) -> Result<u64, String> {
    let mut result = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        if *cursor >= limit {
            return Err(".eh_frame truncated ULEB128".into());
        }
        let byte = buf[*cursor];
        *cursor += 1;
        let low = (byte & 0x7F) as u64;
        if shift == 63 && low > 1 {
            return Err(".eh_frame ULEB128 overflow".into());
        }
        result |= low << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
    Err(".eh_frame ULEB128 exceeds 10 bytes".into())
}

fn read_sleb128(buf: &[u8], cursor: &mut usize, limit: usize) -> Result<i64, String> {
    let mut result = 0i64;
    let mut shift = 0u32;
    for _ in 0..10 {
        if *cursor >= limit {
            return Err(".eh_frame truncated SLEB128".into());
        }
        let byte = buf[*cursor];
        *cursor += 1;
        result |= ((byte & 0x7F) as i64) << shift;
        shift += 7;
        if (byte & 0x80) == 0 {
            if shift < 64 && (byte & 0x40) != 0 {
                result |= !0i64 << shift;
            }
            return Ok(result);
        }
    }
    Err(".eh_frame SLEB128 exceeds 10 bytes".into())
}

fn skip_sleb128(buf: &[u8], cursor: &mut usize, limit: usize) -> Result<(), String> {
    let _ = read_sleb128(buf, cursor, limit)?;
    Ok(())
}

fn skip_eh_pe_value(enc: u8, buf: &[u8], cursor: &mut usize, limit: usize) -> Result<(), String> {
    if enc == DW_EH_PE_OMIT {
        return Ok(());
    }
    match enc & 0x0F {
        DW_EH_PE_ABSPTR | DW_EH_PE_UDATA8 | DW_EH_PE_SDATA8 => {
            let next = cursor
                .checked_add(8)
                .ok_or_else(|| ".eh_frame cursor overflow".to_string())?;
            if next > limit {
                return Err(".eh_frame truncated 8-byte augmentation value".into());
            }
            *cursor = next;
            Ok(())
        }
        DW_EH_PE_UDATA4 | DW_EH_PE_SDATA4 => {
            let next = cursor
                .checked_add(4)
                .ok_or_else(|| ".eh_frame cursor overflow".to_string())?;
            if next > limit {
                return Err(".eh_frame truncated 4-byte augmentation value".into());
            }
            *cursor = next;
            Ok(())
        }
        DW_EH_PE_UDATA2 | DW_EH_PE_SDATA2 => {
            let next = cursor
                .checked_add(2)
                .ok_or_else(|| ".eh_frame cursor overflow".to_string())?;
            if next > limit {
                return Err(".eh_frame truncated 2-byte augmentation value".into());
            }
            *cursor = next;
            Ok(())
        }
        DW_EH_PE_ULEB128 => {
            let _ = read_uleb128(buf, cursor, limit)?;
            Ok(())
        }
        DW_EH_PE_SLEB128 => skip_sleb128(buf, cursor, limit),
        other => Err(format!(
            ".eh_frame unsupported pointer encoding format {other:#x} (enc={enc:#x})"
        )),
    }
}

pub(crate) fn eh_pe_fixed_width(enc: u8) -> Result<usize, String> {
    if enc == DW_EH_PE_OMIT {
        return Err(".eh_frame FDE omits pc_begin encoding".into());
    }
    match enc & 0x0F {
        DW_EH_PE_ABSPTR | DW_EH_PE_UDATA8 | DW_EH_PE_SDATA8 => Ok(8),
        DW_EH_PE_UDATA4 | DW_EH_PE_SDATA4 => Ok(4),
        DW_EH_PE_UDATA2 | DW_EH_PE_SDATA2 => Ok(2),
        other => Err(format!(
            ".eh_frame unsupported FDE pc_begin encoding format {other:#x} (enc={enc:#x})"
        )),
    }
}

fn read_encoded_signed(buf: &[u8], off: usize, width: usize, enc: u8) -> Result<i64, String> {
    let is_signed = matches!(
        enc & 0x0F,
        DW_EH_PE_SDATA2 | DW_EH_PE_SDATA4 | DW_EH_PE_SDATA8
    ) || (enc & 0x70) == DW_EH_PE_PCREL;
    match width {
        2 => {
            let b: [u8; 2] = buf
                .get(off..off + 2)
                .ok_or_else(|| format!(".eh_frame truncated 2-byte field at {off:#x}"))?
                .try_into()
                .unwrap();
            Ok(if is_signed {
                i16::from_le_bytes(b) as i64
            } else {
                u16::from_le_bytes(b) as i64
            })
        }
        4 => {
            let b: [u8; 4] = buf
                .get(off..off + 4)
                .ok_or_else(|| format!(".eh_frame truncated 4-byte field at {off:#x}"))?
                .try_into()
                .unwrap();
            Ok(if is_signed {
                i32::from_le_bytes(b) as i64
            } else {
                u32::from_le_bytes(b) as i64
            })
        }
        8 => {
            let b: [u8; 8] = buf
                .get(off..off + 8)
                .ok_or_else(|| format!(".eh_frame truncated 8-byte field at {off:#x}"))?
                .try_into()
                .unwrap();
            Ok(i64::from_le_bytes(b))
        }
        _ => Err(format!(".eh_frame unsupported field width {width}")),
    }
}

fn read_encoded_unsigned(buf: &[u8], off: usize, width: usize) -> Result<u64, String> {
    match width {
        2 => {
            let b: [u8; 2] = buf
                .get(off..off + 2)
                .ok_or_else(|| format!(".eh_frame truncated 2-byte range at {off:#x}"))?
                .try_into()
                .unwrap();
            Ok(u16::from_le_bytes(b) as u64)
        }
        4 => {
            let b: [u8; 4] = buf
                .get(off..off + 4)
                .ok_or_else(|| format!(".eh_frame truncated 4-byte range at {off:#x}"))?
                .try_into()
                .unwrap();
            Ok(u32::from_le_bytes(b) as u64)
        }
        8 => read_le_u64(buf, off),
        _ => Err(format!(".eh_frame unsupported range width {width}")),
    }
}

/// Parse and strictly validate all CIE and FDE records in a DWARF `.eh_frame`
/// byte slice. Returns `Err` cleanly on any truncated or malformed structure.
pub(crate) fn parse_eh_frame(data: &[u8]) -> Result<ParsedEhFrame, String> {
    let mut cies: Vec<ParsedCie> = Vec::new();
    let mut fdes: Vec<ParsedFde> = Vec::new();
    let mut pos = 0usize;

    while pos < data.len() {
        if pos + 4 > data.len() {
            return Err(format!(
                ".eh_frame truncated record length at offset {pos:#x} (len={})",
                data.len()
            ));
        }
        let len32 = read_le_u32(data, pos)?;
        if len32 == 0 {
            // Standard 4-byte zero terminator.
            break;
        }
        let (is_dwarf64, hdr_size, body_len) = if len32 == 0xFFFF_FFFF {
            let len64 = read_le_u64(data, pos + 4)?;
            let body = usize::try_from(len64)
                .map_err(|_| ".eh_frame 64-bit record length overflows usize".to_string())?;
            (true, 12usize, body)
        } else {
            (false, 4usize, len32 as usize)
        };

        let id_size = if is_dwarf64 { 8usize } else { 4usize };
        if body_len < id_size {
            return Err(format!(
                ".eh_frame record body ({body_len}B) smaller than CIE ID field ({id_size}B) at {pos:#x}"
            ));
        }
        let record_end = pos
            .checked_add(hdr_size)
            .and_then(|v| v.checked_add(body_len))
            .ok_or_else(|| ".eh_frame record end overflow".to_string())?;
        if record_end > data.len() {
            return Err(format!(
                ".eh_frame record at {pos:#x} extends past section end ({record_end} > {})",
                data.len()
            ));
        }

        let id_off = pos + hdr_size;
        let cie_id = if is_dwarf64 {
            read_le_u64(data, id_off)?
        } else {
            read_le_u32(data, id_off)? as u64
        };

        if cie_id == 0 {
            // Parse CIE.
            let mut cur = id_off + id_size;
            if cur >= record_end {
                return Err(format!(".eh_frame CIE at {pos:#x} missing version byte"));
            }
            let version = data[cur];
            cur += 1;
            if !matches!(version, 1 | 3 | 4) {
                return Err(format!(
                    ".eh_frame unsupported CIE version {version} at {pos:#x}"
                ));
            }
            let aug_start = cur;
            let Some(nul_rel) = data[cur..record_end].iter().position(|&b| b == 0) else {
                return Err(format!(
                    ".eh_frame CIE at {pos:#x} has unterminated augmentation string"
                ));
            };
            let aug = &data[aug_start..aug_start + nul_rel];
            cur = aug_start + nul_rel + 1;

            if version >= 4 {
                if cur + 2 > record_end {
                    return Err(format!(
                        ".eh_frame CIE v{version} at {pos:#x} missing address/segment size"
                    ));
                }
                let addr_size = data[cur];
                let seg_size = data[cur + 1];
                cur += 2;
                if addr_size != 8 || seg_size != 0 {
                    return Err(format!(
                        ".eh_frame CIE v{version} unsupported addr_size={addr_size}, seg_size={seg_size}"
                    ));
                }
            }

            let code_align = read_uleb128(data, &mut cur, record_end)?;
            let data_align = read_sleb128(data, &mut cur, record_end)?;
            let ret_reg = if version == 1 {
                if cur >= record_end {
                    return Err(format!(
                        ".eh_frame CIE at {pos:#x} missing return address register"
                    ));
                }
                let r = data[cur] as u64;
                cur += 1;
                r
            } else {
                read_uleb128(data, &mut cur, record_end)?
            };

            let mut fde_encoding = DW_EH_PE_ABSPTR;
            let mut lsda_encoding = DW_EH_PE_OMIT;
            let mut personality_off = None;
            let mut initial_cfi_off = cur;
            if aug.first() == Some(&b'z') {
                let aug_len_u64 = read_uleb128(data, &mut cur, record_end)?;
                let aug_len = usize::try_from(aug_len_u64)
                    .map_err(|_| ".eh_frame CIE augmentation length overflows usize".to_string())?;
                let aug_end = cur
                    .checked_add(aug_len)
                    .ok_or_else(|| ".eh_frame CIE augmentation end overflow".to_string())?;
                if aug_end > record_end {
                    return Err(format!(
                        ".eh_frame CIE at {pos:#x} augmentation data exceeds record bounds"
                    ));
                }
                let mut acur = cur;
                for &ch in &aug[1..] {
                    match ch {
                        b'R' => {
                            if acur >= aug_end {
                                return Err(format!(
                                    ".eh_frame CIE at {pos:#x} truncated 'R' augmentation"
                                ));
                            }
                            fde_encoding = data[acur];
                            acur += 1;
                        }
                        b'L' => {
                            if acur >= aug_end {
                                return Err(format!(
                                    ".eh_frame CIE at {pos:#x} truncated 'L' augmentation"
                                ));
                            }
                            lsda_encoding = data[acur];
                            acur += 1;
                        }
                        b'P' => {
                            if acur >= aug_end {
                                return Err(format!(
                                    ".eh_frame CIE at {pos:#x} truncated 'P' augmentation"
                                ));
                            }
                            let pers_enc = data[acur];
                            acur += 1;
                            personality_off = Some(acur);
                            skip_eh_pe_value(pers_enc, data, &mut acur, aug_end)?;
                        }
                        b'S' => {}
                        other => {
                            return Err(format!(
                                ".eh_frame CIE at {pos:#x} unsupported augmentation char '{}'",
                                other as char
                            ));
                        }
                    }
                }
                initial_cfi_off = aug_end;
            } else if !aug.is_empty() {
                return Err(format!(
                    ".eh_frame CIE at {pos:#x} unsupported non-'z' augmentation"
                ));
            }

            cies.push(ParsedCie {
                start: pos,
                end: record_end,
                code_align,
                data_align,
                ret_reg,
                fde_encoding,
                lsda_encoding,
                personality_off,
                initial_cfi_rel: initial_cfi_off.saturating_sub(pos),
                has_z: aug.first() == Some(&b'z'),
                bytes: data[pos..record_end].to_vec(),
            });
        } else {
            // Parse FDE.
            let cie_back = usize::try_from(cie_id)
                .map_err(|_| ".eh_frame FDE CIE pointer overflows usize".to_string())?;
            let cie_start = id_off.checked_sub(cie_back).ok_or_else(|| {
                format!(".eh_frame FDE at {pos:#x} has out-of-range CIE back-pointer {cie_back:#x}")
            })?;
            let Some(cie_idx) = cies.iter().position(|c| c.start == cie_start) else {
                return Err(format!(
                    ".eh_frame FDE at {pos:#x} references unknown CIE offset {cie_start:#x}"
                ));
            };
            let cie = &cies[cie_idx];
            let fde_encoding = cie.fde_encoding;
            let cie_lsda_enc = cie.lsda_encoding;
            let cie_has_z = cie.has_z;
            let pc_width = eh_pe_fixed_width(fde_encoding)?;
            let pc_begin_off = id_off + id_size;
            let pc_range_end = pc_begin_off
                .checked_add(pc_width * 2)
                .ok_or_else(|| ".eh_frame FDE header overflow".to_string())?;
            if pc_range_end > record_end {
                return Err(format!(
                    ".eh_frame FDE at {pos:#x} truncated before pc_begin/pc_range"
                ));
            }
            let raw_pc_begin = read_encoded_signed(data, pc_begin_off, pc_width, fde_encoding)?;
            let pc_range = read_encoded_unsigned(data, pc_begin_off + pc_width, pc_width)?;

            let mut fcur = pc_range_end;
            let mut lsda_off = None;
            if cie_has_z {
                let fde_aug_len = usize::try_from(read_uleb128(data, &mut fcur, record_end)?)
                    .map_err(|_| ".eh_frame FDE augmentation length overflows usize".to_string())?;
                let fde_aug_end = fcur
                    .checked_add(fde_aug_len)
                    .ok_or_else(|| ".eh_frame FDE augmentation end overflow".to_string())?;
                if fde_aug_end > record_end {
                    return Err(format!(
                        ".eh_frame FDE at {pos:#x} augmentation data exceeds record bounds"
                    ));
                }
                if cie_lsda_enc != DW_EH_PE_OMIT && fde_aug_len > 0 {
                    lsda_off = Some(fcur);
                }
                fcur = fde_aug_end;
            }

            fdes.push(ParsedFde {
                start: pos,
                end: record_end,
                is_dwarf64,
                cie_idx,
                cie_ptr_off: id_off,
                pc_begin_off,
                pc_width,
                fde_encoding,
                raw_pc_begin,
                pc_range,
                lsda_off,
                cfi_rel: fcur.saturating_sub(pos),
                bytes: data[pos..record_end].to_vec(),
            });
        }

        pos = record_end;
    }

    Ok(ParsedEhFrame { cies, fdes })
}

/// Patch the `pc_begin` field inside an emitted FDE slice for `DW_EH_PE_pcrel`
/// or `DW_EH_PE_absptr` encoding.
pub(crate) fn patch_fde_pc_begin(
    fde_bytes: &mut [u8],
    rel_pc_begin_off: usize,
    pc_width: usize,
    fde_encoding: u8,
    pc_begin_vaddr: u64,
    target_vaddr: u64,
    is_pie: bool,
) -> Result<(), String> {
    if rel_pc_begin_off
        .checked_add(pc_width)
        .is_none_or(|end| end > fde_bytes.len())
    {
        return Err(".eh_frame FDE pc_begin offset out of bounds".into());
    }
    let app = fde_encoding & 0x70;
    match app {
        DW_EH_PE_PCREL => {
            let delta = (target_vaddr as i128) - (pc_begin_vaddr as i128);
            match pc_width {
                4 => {
                    let v = i32::try_from(delta).map_err(|_| {
                        format!(".eh_frame FDE pc_begin pcrel32 overflow: {delta}")
                    })?;
                    fde_bytes[rel_pc_begin_off..rel_pc_begin_off + 4]
                        .copy_from_slice(&v.to_le_bytes());
                }
                8 => {
                    let v = i64::try_from(delta).map_err(|_| {
                        format!(".eh_frame FDE pc_begin pcrel64 overflow: {delta}")
                    })?;
                    fde_bytes[rel_pc_begin_off..rel_pc_begin_off + 8]
                        .copy_from_slice(&v.to_le_bytes());
                }
                other => {
                    return Err(format!(
                        ".eh_frame unsupported FDE pcrel width {other} bytes"
                    ));
                }
            }
            Ok(())
        }
        DW_EH_PE_ABSPTR => {
            if is_pie {
                return Err(
                    ".eh_frame absolute pc_begin encoding unsupported in PIE binary".into(),
                );
            }
            match pc_width {
                8 => {
                    fde_bytes[rel_pc_begin_off..rel_pc_begin_off + 8]
                        .copy_from_slice(&target_vaddr.to_le_bytes());
                }
                4 => {
                    let v = u32::try_from(target_vaddr).map_err(|_| {
                        format!(".eh_frame FDE absolute u32 overflow: {target_vaddr:#x}")
                    })?;
                    fde_bytes[rel_pc_begin_off..rel_pc_begin_off + 4]
                        .copy_from_slice(&v.to_le_bytes());
                }
                other => {
                    return Err(format!(
                        ".eh_frame unsupported FDE absolute width {other} bytes"
                    ));
                }
            }
            Ok(())
        }
        other => Err(format!(
            ".eh_frame unsupported FDE pointer application {other:#x} (enc={fde_encoding:#x})"
        )),
    }
}

/// Rewrite an emitted FDE's backward CIE pointer so it references `new_cie_off`
/// from `new_fde_off + rel_cie_ptr_off`.
pub(crate) fn patch_fde_cie_ptr(
    fde_bytes: &mut [u8],
    rel_cie_ptr_off: usize,
    is_dwarf64: bool,
    new_fde_off: usize,
    new_cie_off: usize,
) -> Result<(), String> {
    let abs_ptr_off = new_fde_off
        .checked_add(rel_cie_ptr_off)
        .ok_or_else(|| ".eh_frame FDE cie_ptr offset overflow".to_string())?;
    let back_delta = abs_ptr_off
        .checked_sub(new_cie_off)
        .ok_or_else(|| ".eh_frame FDE appears before its CIE".to_string())?;
    if is_dwarf64 {
        if rel_cie_ptr_off + 8 > fde_bytes.len() {
            return Err(".eh_frame FDE 64-bit cie_ptr out of bounds".into());
        }
        fde_bytes[rel_cie_ptr_off..rel_cie_ptr_off + 8]
            .copy_from_slice(&(back_delta as u64).to_le_bytes());
    } else {
        if rel_cie_ptr_off + 4 > fde_bytes.len() {
            return Err(".eh_frame FDE 32-bit cie_ptr out of bounds".into());
        }
        let delta32 = u32::try_from(back_delta)
            .map_err(|_| ".eh_frame FDE 32-bit cie_ptr overflow".to_string())?;
        fde_bytes[rel_cie_ptr_off..rel_cie_ptr_off + 4].copy_from_slice(&delta32.to_le_bytes());
    }
    Ok(())
}

/// Compute the effective virtual address of an FDE's `pc_begin` inside an
/// `.eh_frame` section mapped at `eh_frame_vaddr` (useful for tests and
/// Mach-O implicit PC-relative FDE resolution).
pub(crate) fn decode_fde_pc_begin_vaddr(
    fde: &ParsedFde,
    eh_frame_vaddr: u64,
) -> Result<u64, String> {
    let field_vaddr = eh_frame_vaddr
        .checked_add(fde.pc_begin_off as u64)
        .ok_or_else(|| ".eh_frame pc_begin vaddr overflow".to_string())?;
    match fde.fde_encoding & 0x70 {
        DW_EH_PE_PCREL => {
            let addr = (field_vaddr as i128) + (fde.raw_pc_begin as i128);
            u64::try_from(addr).map_err(|_| format!(".eh_frame negative pc_begin address {addr}"))
        }
        DW_EH_PE_ABSPTR => u64::try_from(fde.raw_pc_begin)
            .map_err(|_| format!(".eh_frame negative absolute pc_begin {}", fde.raw_pc_begin)),
        other => Err(format!(
            ".eh_frame unsupported pc_begin application {other:#x}"
        )),
    }
}

/// Fail-closed ELF64 unwind guard used when `ElfPatchOptions::require_unwind` is set.
/// Rejects patching if any non-empty delta object lacks `.eh_frame`, any patched/placed
/// function lacks an FDE in its object's `.eh_frame`, or placing code into `.wz.patch`
/// lacks a base `PT_GNU_EH_FRAME` table to update.
pub(crate) fn verify_elf_require_unwind<'a>(
    objs: impl Iterator<Item = (bool, Option<&'a crate::x86_64_elf::ElfObjEhFrame>)>,
    patched: &[(usize, &str)],
    has_placed: bool,
    has_base_eh_hdr: bool,
) -> Result<(), String> {
    if has_placed && !has_base_eh_hdr {
        return Err(
            "require_unwind: placing ELF functions into .wz.patch requires base PT_GNU_EH_FRAME"
                .into(),
        );
    }
    let collected: Vec<(bool, Option<&crate::x86_64_elf::ElfObjEhFrame>)> = objs.collect();
    for (idx, &(has_funcs, eh)) in collected.iter().enumerate() {
        if has_funcs && eh.is_none() {
            return Err(format!(
                "require_unwind: delta ELF object #{idx} lacks .eh_frame unwind metadata"
            ));
        }
    }
    for &(obj_idx, name) in patched {
        let Some((_, Some(eh))) = collected.get(obj_idx) else {
            return Err(format!(
                "require_unwind: patched ELF function `{name}` lacks .eh_frame section"
            ));
        };
        let has_fde = eh.parsed.fdes.iter().any(|fde| {
            eh.relocs.iter().any(|r| {
                r.offset == fde.pc_begin_off
                    && matches!(
                        &r.target,
                        crate::x86_64_elf::ElfEhRelocTarget::FuncName(n)
                            | crate::x86_64_elf::ElfEhRelocTarget::Symbol(n)
                            if n == name
                    )
            })
        });
        if !has_fde {
            return Err(format!(
                "require_unwind: patched ELF function `{name}` has no FDE in .eh_frame"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn build_minimal_eh_frame_cie_fde(
    fde_encoding: u8,
    initial_pc_begin: i64,
    pc_range: u64,
) -> (Vec<u8>, usize) {
    // CIE with augmentation "zR" and fde_encoding.
    let mut cie_body = Vec::new();
    cie_body.extend_from_slice(&0u32.to_le_bytes()); // CIE ID = 0
    cie_body.push(1); // version 1
    cie_body.extend_from_slice(b"zR\0"); // augmentation
    cie_body.push(1); // code alignment factor = 1
    cie_body.push(0x78); // data alignment factor = -8 (SLEB128)
    cie_body.push(16); // return address register = RIP (16 on x86-64)
    cie_body.push(1); // augmentation data len = 1
    cie_body.push(fde_encoding); // FDE encoding
    // Minimal DW_CFA_def_cfa rsp(7), 8; DW_CFA_offset rip(16), 1
    cie_body.extend_from_slice(&[0x0C, 0x07, 0x08, 0x90, 0x01]);
    while (cie_body.len() + 4) % 8 != 0 {
        cie_body.push(0); // DW_CFA_nop padding
    }

    let mut out = Vec::new();
    out.extend_from_slice(&(cie_body.len() as u32).to_le_bytes());
    out.extend_from_slice(&cie_body);

    // FDE referencing CIE at offset 0.
    let fde_start = out.len();
    let cie_ptr = (fde_start + 4) as u32;
    let mut fde_body = Vec::new();
    fde_body.extend_from_slice(&cie_ptr.to_le_bytes());
    let pc_begin_off = fde_start + 4 + fde_body.len();
    let width = eh_pe_fixed_width(fde_encoding).unwrap();
    match width {
        4 => {
            fde_body.extend_from_slice(&(initial_pc_begin as i32).to_le_bytes());
            fde_body.extend_from_slice(&(pc_range as u32).to_le_bytes());
        }
        8 => {
            fde_body.extend_from_slice(&initial_pc_begin.to_le_bytes());
            fde_body.extend_from_slice(&pc_range.to_le_bytes());
        }
        _ => unreachable!(),
    }
    fde_body.push(0); // augmentation data len = 0
    // DW_CFA_advance_loc 1; DW_CFA_def_cfa_offset 16 (typical `push rbp`)
    fde_body.extend_from_slice(&[0x41, 0x0E, 0x10]);
    while (fde_body.len() + 4) % 8 != 0 {
        fde_body.push(0);
    }

    out.extend_from_slice(&(fde_body.len() as u32).to_le_bytes());
    out.extend_from_slice(&fde_body);
    out.extend_from_slice(&0u32.to_le_bytes()); // zero terminator
    (out, pc_begin_off)
}
