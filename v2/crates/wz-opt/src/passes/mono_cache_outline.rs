//! Outlining metadata persistence (`CachedOutlineMeta`) and unwind funclet
//! reference validation for `WFC6` monomorphization body cache entries.

use super::{ByteEncoder, ByteReader, CachedUnwind, ext};

/// Serializable mirror of `wz_arm64::unwind::ShrinkWrapOffsets`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CachedShrinkWrapOffsets {
    pub slow_prolog_offset: u32,
    /// `(start, restored, end)` of every `UnframedRange`.
    pub unframed_ranges: Vec<(u32, u32, u32)>,
    pub slow_epilog_ranges: Vec<(u32, u32)>,
}

/// Serializable mirror of `wz_arm64::outline::OutlineFuncMeta` persisted inside
/// [`super::CachedMachineBody`] so cache hits retain full outlining safety metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CachedOutlineMeta {
    pub code_end: u32,
    pub prolog_end: u32,
    pub has_jump_table: bool,
    pub has_shrink_wrap: bool,
    pub has_literal_pool: bool,
    pub has_out_args: bool,
    pub is_cold: bool,
    pub non_code_ranges: Vec<(u32, u32)>,
    pub pc_rel_targets: Vec<u32>,
    pub shrink_wrap: Option<CachedShrinkWrapOffsets>,
}

pub(super) fn encode_opt_outline_meta(
    enc: &mut ByteEncoder,
    meta: Option<&CachedOutlineMeta>,
) -> Result<(), String> {
    let Some(m) = meta else {
        enc.u8(0);
        return Ok(());
    };
    let ncr_len = u32::try_from(m.non_code_ranges.len())
        .map_err(|_| "CachedOutlineMeta non_code_ranges exceeds u32::MAX".to_owned())?;
    let pcr_len = u32::try_from(m.pc_rel_targets.len())
        .map_err(|_| "CachedOutlineMeta pc_rel_targets exceeds u32::MAX".to_owned())?;
    enc.u8(1);
    enc.u32(m.code_end);
    enc.u32(m.prolog_end);
    let flags = u8::from(m.has_jump_table)
        | (u8::from(m.has_shrink_wrap) << 1)
        | (u8::from(m.has_literal_pool) << 2)
        | (u8::from(m.has_out_args) << 3)
        | (u8::from(m.is_cold) << 4);
    enc.u8(flags);
    enc.u32(ncr_len);
    for &(s, e) in &m.non_code_ranges {
        enc.u32(s);
        enc.u32(e);
    }
    enc.u32(pcr_len);
    for &t in &m.pc_rel_targets {
        enc.u32(t);
    }
    match &m.shrink_wrap {
        None => enc.u8(0),
        Some(sw) => {
            let ep_len = u32::try_from(sw.slow_epilog_ranges.len())
                .map_err(|_| "CachedShrinkWrapOffsets slow_epilog_ranges exceeds u32::MAX".to_owned())?;
            let uf_len = u32::try_from(sw.unframed_ranges.len())
                .map_err(|_| "CachedShrinkWrapOffsets unframed_ranges exceeds u32::MAX".to_owned())?;
            enc.u8(1);
            enc.u32(sw.slow_prolog_offset);
            enc.u32(uf_len);
            for &(start, restored, end) in &sw.unframed_ranges {
                enc.u32(start);
                enc.u32(restored);
                enc.u32(end);
            }
            enc.u32(ep_len);
            for &(s, e) in &sw.slow_epilog_ranges {
                enc.u32(s);
                enc.u32(e);
            }
        }
    }
    Ok(())
}

pub(super) fn decode_opt_outline_meta(
    rd: &mut ByteReader<'_>,
    code_len: usize,
) -> Option<Option<CachedOutlineMeta>> {
    match rd.read_u8()? {
        0 => Some(None),
        1 => {
            let code_end = rd.read_u32()?;
            let prolog_end = rd.read_u32()?;
            if (code_end as usize) > code_len || prolog_end > code_end {
                return None;
            }
            let flags = rd.read_u8()?;
            if (flags & !0x1F) != 0 {
                return None;
            }
            let ncr_len = rd.read_u32()? as usize;
            if ncr_len.checked_mul(8)? > rd.remaining() {
                return None;
            }
            let mut non_code_ranges = Vec::with_capacity(ncr_len);
            for _ in 0..ncr_len {
                let s = rd.read_u32()?;
                let e = rd.read_u32()?;
                if s > e || (e as usize) > code_len {
                    return None;
                }
                non_code_ranges.push((s, e));
            }
            let pcr_len = rd.read_u32()? as usize;
            if pcr_len.checked_mul(4)? > rd.remaining() {
                return None;
            }
            let mut pc_rel_targets = Vec::with_capacity(pcr_len);
            for _ in 0..pcr_len {
                let t = rd.read_u32()?;
                if (t as usize) > code_len {
                    return None;
                }
                pc_rel_targets.push(t);
            }
            let shrink_wrap = match rd.read_u8()? {
                0 => None,
                1 => {
                    let slow_prolog_offset = rd.read_u32()?;
                    if slow_prolog_offset > code_end {
                        return None;
                    }
                    let uf_len = rd.read_u32()? as usize;
                    if uf_len.checked_mul(12)? > rd.remaining() {
                        return None;
                    }
                    let mut unframed_ranges = Vec::with_capacity(uf_len);
                    for _ in 0..uf_len {
                        let start = rd.read_u32()?;
                        let restored = rd.read_u32()?;
                        let end = rd.read_u32()?;
                        if start > restored || restored > end || end > code_end {
                            return None;
                        }
                        unframed_ranges.push((start, restored, end));
                    }
                    let ep_len = rd.read_u32()? as usize;
                    if ep_len.checked_mul(8)? > rd.remaining() {
                        return None;
                    }
                    let mut slow_epilog_ranges = Vec::with_capacity(ep_len);
                    for _ in 0..ep_len {
                        let s = rd.read_u32()?;
                        let e = rd.read_u32()?;
                        if s > e || e > code_end {
                            return None;
                        }
                        slow_epilog_ranges.push((s, e));
                    }
                    Some(CachedShrinkWrapOffsets {
                        slow_prolog_offset,
                        unframed_ranges,
                        slow_epilog_ranges,
                    })
                }
                _ => return None,
            };
            Some(Some(CachedOutlineMeta {
                code_end,
                prolog_end,
                has_jump_table: (flags & 0x01) != 0,
                has_shrink_wrap: (flags & 0x02) != 0,
                has_literal_pool: (flags & 0x04) != 0,
                has_out_args: (flags & 0x08) != 0,
                is_cold: (flags & 0x10) != 0,
                non_code_ranges,
                pc_rel_targets,
                shrink_wrap,
            }))
        }
        _ => None,
    }
}

pub(super) fn unwind_funclet_refs_valid(unwind: &CachedUnwind, funclet_count: usize) -> bool {
    match unwind {
        CachedUnwind::None | CachedUnwind::RawBytes(_) => true,
        CachedUnwind::Win64 {
            handler,
            seh_func_info,
            chained_parent,
            ..
        } => {
            ext::opt_target_valid(handler, funclet_count)
                && ext::opt_target_valid(chained_parent, funclet_count)
                && ext::msvc_seh_refs_valid(seh_func_info, funclet_count)
        }
        CachedUnwind::WinArm64 {
            handler,
            seh_func_info,
            ..
        } => {
            ext::opt_target_valid(handler, funclet_count)
                && ext::msvc_seh_refs_valid(seh_func_info, funclet_count)
        }
        CachedUnwind::DwarfCfi {
            lsda, personality, ..
        }
        | CachedUnwind::MachoCompact {
            lsda, personality, ..
        }
        | CachedUnwind::CoffGccSeh {
            lsda,
            handler: personality,
            ..
        } => {
            ext::opt_target_valid(personality, funclet_count)
                && lsda.as_ref().is_none_or(|l| {
                    l.type_table.iter().all(|e| {
                        ext::opt_target_valid(e, funclet_count)
                    })
                })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::mono_cache::{
        CachedMachineBody, CachedUnwind, lookup_mono_body, store_mono_body,
    };
    use wz_runtime::ContentCache;

    #[test]
    fn outline_meta_roundtrips_through_wfc6_mono_cache_and_rejects_bad_bounds() {
        let cache = ContentCache::in_memory(1024 * 1024);
        let key = [0x5Au8; 32];
        let meta = CachedOutlineMeta {
            code_end: 40,
            prolog_end: 8,
            has_jump_table: false,
            has_shrink_wrap: true,
            has_literal_pool: true,
            has_out_args: false,
            is_cold: true,
            non_code_ranges: vec![(40, 56)],
            pc_rel_targets: vec![16, 32],
            shrink_wrap: Some(CachedShrinkWrapOffsets {
                slow_prolog_offset: 12,
                unframed_ranges: vec![(4, 4, 12), (20, 28, 32)],
                slow_epilog_ranges: vec![(32, 40)],
            }),
        };
        let body = CachedMachineBody {
            code_bytes: vec![0x1F; 56],
            align: 16,
            relocs: Vec::new(),
            unwind: CachedUnwind::None,
            funclets: Vec::new(),
            inst_offsets: vec![(0, 0), (1, 12)],
            outline_meta: Some(meta.clone()),
        };

        store_mono_body(&cache, &key, &body).expect("store must succeed");
        let got = lookup_mono_body(&cache, &key).expect("lookup must hit");
        assert_eq!(got, body);
        assert_eq!(got.outline_meta, Some(meta));

        // Corrupt code_end > code_len must decode as None.
        let mut enc = ByteEncoder::new();
        encode_opt_outline_meta(
            &mut enc,
            Some(&CachedOutlineMeta {
                code_end: 100,
                prolog_end: 0,
                ..CachedOutlineMeta::default()
            }),
        )
        .unwrap();
        let mut rd = ByteReader::new(&enc.buf);
        assert!(decode_opt_outline_meta(&mut rd, 56).is_none());

        let mut enc = ByteEncoder::new();
        encode_opt_outline_meta(
            &mut enc,
            Some(&CachedOutlineMeta {
                code_end: 40,
                shrink_wrap: Some(CachedShrinkWrapOffsets {
                    unframed_ranges: vec![(20, 32, 28)],
                    ..CachedShrinkWrapOffsets::default()
                }),
                ..CachedOutlineMeta::default()
            }),
        )
        .unwrap();
        let mut rd = ByteReader::new(&enc.buf);
        assert!(decode_opt_outline_meta(&mut rd, 56).is_none());
    }
}
