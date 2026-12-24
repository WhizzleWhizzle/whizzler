//! Legacy `TargetMeta` decoders (`ALL-1070` uleb128 v1 + original JSON) kept for
//! backward compatibility when decoding previously cached `WZLT` v1 bundles.

use super::{WzModuleMeta, linkage_from_tag, visibility_from_tag};
use wz_ir::{DataId, FuncId, Module};

const TARGET_META_BIN_VERSION: u8 = 0x01;

fn read_uleb128(bytes: &[u8], cursor: &mut usize) -> Result<u64, String> {
    let (mut result, mut shift) = (0u64, 0u32);
    loop {
        let &byte = bytes
            .get(*cursor)
            .ok_or_else(|| "truncated TargetMeta varint".to_owned())?;
        *cursor += 1;
        if (shift == 63 && byte > 1) || shift > 63 {
            return Err("TargetMeta varint overflow".to_owned());
        }
        result |= u64::from(byte & 0x7f) << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
}

fn read_meta_u32(bytes: &[u8], cursor: &mut usize) -> Result<u32, String> {
    u32::try_from(read_uleb128(bytes, cursor)?).map_err(|_| "TargetMeta u32 out of range".to_owned())
}

fn read_meta_count(
    bytes: &[u8],
    cursor: &mut usize,
    min_entry_bytes: usize,
) -> Result<usize, String> {
    let count = usize::try_from(read_uleb128(bytes, cursor)?)
        .map_err(|_| "TargetMeta count overflow".to_owned())?;
    let rem = bytes.len().saturating_sub(*cursor);
    if min_entry_bytes > 0 && count > rem / min_entry_bytes {
        return Err("TargetMeta count exceeds remaining bytes".to_owned());
    }
    Ok(count)
}

fn read_meta_str<'a>(bytes: &'a [u8], cursor: &mut usize) -> Result<&'a str, String> {
    let len = usize::try_from(read_uleb128(bytes, cursor)?)
        .map_err(|_| "TargetMeta string length overflow".to_owned())?;
    let end = cursor
        .checked_add(len)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| "truncated TargetMeta string".to_owned())?;
    let s = std::str::from_utf8(&bytes[*cursor..end])
        .map_err(|_| "invalid UTF-8 in TargetMeta string".to_owned())?;
    *cursor = end;
    Ok(s)
}

pub(super) fn decode_target_meta_v1_uleb(
    payload: &[u8],
    ir: &Module,
    meta: &mut WzModuleMeta,
) -> Result<(), String> {
    let mut c = 0usize;
    let ver = *payload
        .get(c)
        .ok_or_else(|| "empty binary TargetMeta".to_owned())?;
    c += 1;
    if ver != TARGET_META_BIN_VERSION {
        return Err(format!("unsupported binary TargetMeta version {ver}"));
    }
    if payload.get(c).is_none() {
        return Err("truncated binary TargetMeta flags".to_owned());
    }
    c += 1;
    meta.module_name = read_meta_str(payload, &mut c)?.to_owned();
    for _ in 0..read_meta_count(payload, &mut c, 1)? {
        let did = DataId::new(read_meta_u32(payload, &mut c)?);
        if did.index() < ir.data_objects.len() {
            meta.extern_data.insert(did);
        }
    }
    for _ in 0..read_meta_count(payload, &mut c, 2)? {
        let fid = FuncId::new(read_meta_u32(payload, &mut c)?);
        let sec = read_meta_str(payload, &mut c)?;
        if fid.index() < ir.func_index.len() {
            meta.fn_link_sections.insert(fid, sec.to_owned());
        }
    }
    for _ in 0..read_meta_count(payload, &mut c, 2)? {
        let did = DataId::new(read_meta_u32(payload, &mut c)?);
        let sec = read_meta_str(payload, &mut c)?;
        if did.index() < ir.data_objects.len() {
            meta.data_link_sections.insert(did, sec.to_owned());
        }
    }
    for _ in 0..read_meta_count(payload, &mut c, 2)? {
        let fid = FuncId::new(read_meta_u32(payload, &mut c)?);
        let align = read_meta_u32(payload, &mut c)?;
        if fid.index() < ir.func_index.len() {
            meta.fn_aligns.insert(fid, align);
        }
    }
    for _ in 0..read_meta_count(payload, &mut c, 4)? {
        let a = read_meta_u32(payload, &mut c)?;
        let t = read_meta_u32(payload, &mut c)?;
        let &l_tag = payload
            .get(c)
            .ok_or_else(|| "truncated TargetMeta data_alias linkage".to_owned())?;
        let &v_tag = payload
            .get(c + 1)
            .ok_or_else(|| "truncated TargetMeta data_alias visibility".to_owned())?;
        c += 2;
        if let (Some(l), Some(v)) = (
            linkage_from_tag(u64::from(l_tag)),
            visibility_from_tag(u64::from(v_tag)),
        ) {
            let (ad, td) = (DataId::new(a), DataId::new(t));
            if ad.index() < ir.data_objects.len() && td.index() < ir.data_objects.len() {
                meta.data_aliases.push((ad, td, l, v));
            }
        }
    }
    let used_count = read_meta_count(payload, &mut c, 1)?;
    meta.used_symbols.reserve(used_count);
    for _ in 0..used_count {
        meta.used_symbols
            .push(read_meta_str(payload, &mut c)?.to_owned());
    }
    if c != payload.len() {
        return Err(format!(
            "TargetMeta trailing bytes: consumed {c} of {}",
            payload.len()
        ));
    }
    Ok(())
}

/// Legacy JSON `TargetMeta` decoder retained for backward compatibility with cached bundles.
pub(super) fn decode_target_meta_json(payload: &[u8], ir: &Module, meta: &mut WzModuleMeta) {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(payload) else {
        return;
    };
    if let Some(name) = val.get("module_name").and_then(|v| v.as_str()) {
        meta.module_name = name.to_owned();
    }
    if let Some(arr) = val.get("extern_data").and_then(|v| v.as_array()) {
        for raw in arr
            .iter()
            .filter_map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok()))
        {
            let did = DataId::new(raw);
            if did.index() < ir.data_objects.len() {
                meta.extern_data.insert(did);
            }
        }
    }
    if let Some(arr) = val.get("fn_link_sections").and_then(|v| v.as_array()) {
        for pair in arr
            .iter()
            .filter_map(|e| e.as_array())
            .filter(|p| p.len() == 2)
        {
            if let (Some(raw), Some(sec)) = (
                pair[0].as_u64().and_then(|n| u32::try_from(n).ok()),
                pair[1].as_str(),
            ) {
                let fid = FuncId::new(raw);
                if fid.index() < ir.func_index.len() {
                    meta.fn_link_sections.insert(fid, sec.to_owned());
                }
            }
        }
    }
    if let Some(arr) = val.get("data_link_sections").and_then(|v| v.as_array()) {
        for pair in arr
            .iter()
            .filter_map(|e| e.as_array())
            .filter(|p| p.len() == 2)
        {
            if let (Some(raw), Some(sec)) = (
                pair[0].as_u64().and_then(|n| u32::try_from(n).ok()),
                pair[1].as_str(),
            ) {
                let did = DataId::new(raw);
                if did.index() < ir.data_objects.len() {
                    meta.data_link_sections.insert(did, sec.to_owned());
                }
            }
        }
    }
    if let Some(arr) = val.get("fn_aligns").and_then(|v| v.as_array()) {
        for pair in arr
            .iter()
            .filter_map(|e| e.as_array())
            .filter(|p| p.len() == 2)
        {
            if let (Some(raw), Some(align)) = (
                pair[0].as_u64().and_then(|n| u32::try_from(n).ok()),
                pair[1].as_u64().and_then(|n| u32::try_from(n).ok()),
            ) {
                let fid = FuncId::new(raw);
                if fid.index() < ir.func_index.len() {
                    meta.fn_aligns.insert(fid, align);
                }
            }
        }
    }
    if let Some(arr) = val.get("data_aliases").and_then(|v| v.as_array()) {
        for q in arr
            .iter()
            .filter_map(|e| e.as_array())
            .filter(|q| q.len() == 4)
        {
            if let (Some(a), Some(t), Some(l), Some(v)) = (
                q[0].as_u64().and_then(|n| u32::try_from(n).ok()),
                q[1].as_u64().and_then(|n| u32::try_from(n).ok()),
                q[2].as_u64().and_then(linkage_from_tag),
                q[3].as_u64().and_then(visibility_from_tag),
            ) {
                let (ad, td) = (DataId::new(a), DataId::new(t));
                if ad.index() < ir.data_objects.len() && td.index() < ir.data_objects.len() {
                    meta.data_aliases.push((ad, td, l, v));
                }
            }
        }
    }
    if let Some(arr) = val.get("used_symbols").and_then(|v| v.as_array()) {
        meta.used_symbols
            .extend(arr.iter().filter_map(|v| v.as_str().map(str::to_owned)));
    }
}
