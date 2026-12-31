//! Decode the prefix common to full and reachability-filtered function records.
use super::*;

pub(super) struct Header {
    pub id: FuncId,
    pub name: String,
    pub sig: Signature,
    pub meta: FunctionMeta,
    pub has_branch_weights: bool,
    pub has_value_ranges: bool,
}

pub(super) fn decode(r: &mut Reader<'_>, strings: &[&str]) -> Result<Header, CodecError> {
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

    Ok(Header {
        id,
        name,
        sig,
        meta,
        has_branch_weights,
        has_value_ranges,
    })
}
