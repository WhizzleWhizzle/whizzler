//! Extended unwind payload types and wire codecs for Windows ARM64 `.xdata`
//! (`WinArm64Unwind`) and COFF GCC SEH (`CoffGccSeh`) stored in [`super::CachedMachineBody`].

use super::{
    ByteEncoder, ByteReader, CachedMsvcHandlerType, CachedMsvcIpToStateEntry,
    CachedMsvcSehFuncInfo, CachedMsvcTryBlockMapEntry, CachedMsvcUnwindMapEntry, CachedUnwind,
    CachedWin64UnwindCode, CachedWin64UnwindOp, RelocTarget, check_funclet_ref,
    decode_opt_reloc_target, decode_reloc_target, encode_opt_reloc_target, encode_reloc_target,
};

/// Cached Windows ARM64 `.xdata` epilogue scope (`WinArm64EpilogScope`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CachedWinArm64EpilogScope {
    pub start_offset: u32,
    pub start_index: u16,
}

/// Cached Windows ARM64 `.pdata`/`.xdata` unwind descriptor (`WinArm64UnwindData`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CachedWinArm64UnwindData {
    Packed(u32),
    Extended {
        epilog_in_header: bool,
        epilog_scopes: Vec<CachedWinArm64EpilogScope>,
        unwind_codes: Vec<u8>,
    },
}

/// Cached COFF GCC SEH base unwind descriptor (`CoffGccUnwindBase`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CachedCoffGccUnwindBase {
    Win64 {
        prolog_size: u8,
        frame_reg: u8,
        frame_offset: u8,
        codes: Vec<CachedWin64UnwindCode>,
    },
    WinArm64(CachedWinArm64UnwindData),
}

pub(super) fn encode_win64_codes(
    enc: &mut ByteEncoder,
    codes: &[CachedWin64UnwindCode],
) -> Result<(), String> {
    let c_count = u32::try_from(codes.len())
        .map_err(|_| "Win64 unwind codes exceed u32::MAX".to_owned())?;
    enc.u32(c_count);
    for c in codes {
        enc.u8(c.prolog_offset);
        match c.op {
            CachedWin64UnwindOp::PushNonVol(reg) => {
                enc.u8(0);
                enc.u8(reg);
            }
            CachedWin64UnwindOp::AllocLarge(size) => {
                enc.u8(1);
                enc.u32(size);
            }
            CachedWin64UnwindOp::AllocSmall(size) => {
                enc.u8(2);
                enc.u32(size);
            }
            CachedWin64UnwindOp::SetFpReg => enc.u8(3),
            CachedWin64UnwindOp::SaveNonVol { reg, stack_offset } => {
                enc.u8(4);
                enc.u8(reg);
                enc.u32(stack_offset);
            }
            CachedWin64UnwindOp::SaveNonVolFar { reg, stack_offset } => {
                enc.u8(5);
                enc.u8(reg);
                enc.u32(stack_offset);
            }
            CachedWin64UnwindOp::SaveXmm128 { reg, stack_offset } => {
                enc.u8(6);
                enc.u8(reg);
                enc.u32(stack_offset);
            }
            CachedWin64UnwindOp::SaveXmm128Far { reg, stack_offset } => {
                enc.u8(7);
                enc.u8(reg);
                enc.u32(stack_offset);
            }
            CachedWin64UnwindOp::PushMachFrame(error_code) => {
                enc.u8(8);
                enc.bool(error_code);
            }
        }
    }
    Ok(())
}

pub(super) fn decode_win64_codes(rd: &mut ByteReader<'_>) -> Option<Vec<CachedWin64UnwindCode>> {
    let c_count = rd.read_u32()? as usize;
    if c_count.checked_mul(2)? > rd.remaining() {
        return None;
    }
    let mut codes = Vec::with_capacity(c_count);
    for _ in 0..c_count {
        let prolog_offset = rd.read_u8()?;
        let op = match rd.read_u8()? {
            0 => CachedWin64UnwindOp::PushNonVol(rd.read_u8()?),
            1 => CachedWin64UnwindOp::AllocLarge(rd.read_u32()?),
            2 => CachedWin64UnwindOp::AllocSmall(rd.read_u32()?),
            3 => CachedWin64UnwindOp::SetFpReg,
            4 => CachedWin64UnwindOp::SaveNonVol {
                reg: rd.read_u8()?,
                stack_offset: rd.read_u32()?,
            },
            5 => CachedWin64UnwindOp::SaveNonVolFar {
                reg: rd.read_u8()?,
                stack_offset: rd.read_u32()?,
            },
            6 => CachedWin64UnwindOp::SaveXmm128 {
                reg: rd.read_u8()?,
                stack_offset: rd.read_u32()?,
            },
            7 => CachedWin64UnwindOp::SaveXmm128Far {
                reg: rd.read_u8()?,
                stack_offset: rd.read_u32()?,
            },
            8 => CachedWin64UnwindOp::PushMachFrame(rd.read_bool()?),
            _ => return None,
        };
        codes.push(CachedWin64UnwindCode { prolog_offset, op });
    }
    Some(codes)
}

pub(super) fn encode_opt_msvc_seh(
    enc: &mut ByteEncoder,
    seh_func_info: &Option<CachedMsvcSehFuncInfo>,
) -> Result<(), String> {
    match seh_func_info {
        None => enc.u8(0),
        Some(info) => {
            enc.u8(1);
            enc.u32(info.magic_number);
            enc.u32(info.max_state as u32);
            enc.u32(
                u32::try_from(info.unwind_map.len())
                    .map_err(|_| "SEH unwind_map exceeds u32::MAX".to_owned())?,
            );
            for u in &info.unwind_map {
                enc.u32(u.to_state as u32);
                encode_opt_reloc_target(enc, &u.action)?;
            }
            enc.u32(
                u32::try_from(info.try_blocks.len())
                    .map_err(|_| "SEH try_blocks exceeds u32::MAX".to_owned())?,
            );
            for tb in &info.try_blocks {
                enc.u32(tb.try_low as u32);
                enc.u32(tb.try_high as u32);
                enc.u32(tb.catch_high as u32);
                enc.u32(
                    u32::try_from(tb.handlers.len())
                        .map_err(|_| "SEH handlers exceed u32::MAX".to_owned())?,
                );
                for h in &tb.handlers {
                    enc.u32(h.adjectives);
                    encode_opt_reloc_target(enc, &h.type_desc)?;
                    enc.u32(h.catch_obj_disp as u32);
                    encode_reloc_target(enc, &h.catch_handler)?;
                    enc.u32(h.disp_frame);
                }
            }
            enc.u32(
                u32::try_from(info.ip_to_state.len())
                    .map_err(|_| "SEH ip_to_state exceeds u32::MAX".to_owned())?,
            );
            for ip in &info.ip_to_state {
                enc.u32(ip.ip_offset);
                enc.u32(ip.state as u32);
            }
            enc.u32(info.disp_unwind_help as u32);
            enc.u32(info.eh_flags);
        }
    }
    Ok(())
}

pub(super) fn decode_opt_msvc_seh(
    rd: &mut ByteReader<'_>,
    funclet_count: usize,
) -> Option<Option<CachedMsvcSehFuncInfo>> {
    match rd.read_u8()? {
        0 => Some(None),
        1 => {
            let magic_number = rd.read_u32()?;
            let max_state = rd.read_u32()? as i32;
            let um_count = rd.read_u32()? as usize;
            if um_count.checked_mul(5)? > rd.remaining() {
                return None;
            }
            let mut unwind_map = Vec::with_capacity(um_count);
            for _ in 0..um_count {
                let to_state = rd.read_u32()? as i32;
                let action = decode_opt_reloc_target(rd)?;
                if let Some(ref t) = action
                    && !check_funclet_ref(t, funclet_count)
                {
                    return None;
                }
                unwind_map.push(CachedMsvcUnwindMapEntry { to_state, action });
            }
            let tb_count = rd.read_u32()? as usize;
            if tb_count.checked_mul(16)? > rd.remaining() {
                return None;
            }
            let mut try_blocks = Vec::with_capacity(tb_count);
            for _ in 0..tb_count {
                let try_low = rd.read_u32()? as i32;
                let try_high = rd.read_u32()? as i32;
                let catch_high = rd.read_u32()? as i32;
                let h_count = rd.read_u32()? as usize;
                if h_count.checked_mul(14)? > rd.remaining() {
                    return None;
                }
                let mut handlers = Vec::with_capacity(h_count);
                for _ in 0..h_count {
                    let adjectives = rd.read_u32()?;
                    let type_desc = decode_opt_reloc_target(rd)?;
                    let catch_obj_disp = rd.read_u32()? as i32;
                    let catch_handler = decode_reloc_target(rd)?;
                    if let Some(ref t) = type_desc
                        && !check_funclet_ref(t, funclet_count)
                    {
                        return None;
                    }
                    if !check_funclet_ref(&catch_handler, funclet_count) {
                        return None;
                    }
                    let disp_frame = rd.read_u32()?;
                    handlers.push(CachedMsvcHandlerType {
                        adjectives,
                        type_desc,
                        catch_obj_disp,
                        catch_handler,
                        disp_frame,
                    });
                }
                try_blocks.push(CachedMsvcTryBlockMapEntry {
                    try_low,
                    try_high,
                    catch_high,
                    handlers,
                });
            }
            let ip_count = rd.read_u32()? as usize;
            if ip_count.checked_mul(8)? > rd.remaining() {
                return None;
            }
            let mut ip_to_state = Vec::with_capacity(ip_count);
            for _ in 0..ip_count {
                ip_to_state.push(CachedMsvcIpToStateEntry {
                    ip_offset: rd.read_u32()?,
                    state: rd.read_u32()? as i32,
                });
            }
            let disp_unwind_help = rd.read_u32()? as i32;
            let eh_flags = rd.read_u32()?;
            Some(Some(CachedMsvcSehFuncInfo {
                magic_number,
                max_state,
                unwind_map,
                try_blocks,
                ip_to_state,
                disp_unwind_help,
                eh_flags,
            }))
        }
        _ => None,
    }
}

pub(super) fn encode_win_arm64_data(
    enc: &mut ByteEncoder,
    data: &CachedWinArm64UnwindData,
) -> Result<(), String> {
    match data {
        CachedWinArm64UnwindData::Packed(word) => {
            enc.u8(0);
            enc.u32(*word);
        }
        CachedWinArm64UnwindData::Extended {
            epilog_in_header,
            epilog_scopes,
            unwind_codes,
        } => {
            enc.u8(1);
            enc.bool(*epilog_in_header);
            enc.u32(
                u32::try_from(epilog_scopes.len())
                    .map_err(|_| "WinArm64 epilog_scopes exceed u32::MAX".to_owned())?,
            );
            for scope in epilog_scopes {
                enc.u32(scope.start_offset);
                enc.u16(scope.start_index);
            }
            enc.u32(
                u32::try_from(unwind_codes.len())
                    .map_err(|_| "WinArm64 unwind_codes exceed u32::MAX".to_owned())?,
            );
            enc.raw_bytes(unwind_codes);
        }
    }
    Ok(())
}

pub(super) fn decode_win_arm64_data(rd: &mut ByteReader<'_>) -> Option<CachedWinArm64UnwindData> {
    match rd.read_u8()? {
        0 => Some(CachedWinArm64UnwindData::Packed(rd.read_u32()?)),
        1 => {
            let epilog_in_header = rd.read_bool()?;
            let s_count = rd.read_u32()? as usize;
            if s_count.checked_mul(6)? > rd.remaining() {
                return None;
            }
            let mut epilog_scopes = Vec::with_capacity(s_count);
            for _ in 0..s_count {
                epilog_scopes.push(CachedWinArm64EpilogScope {
                    start_offset: rd.read_u32()?,
                    start_index: rd.read_u16()?,
                });
            }
            let c_len = rd.read_u32()? as usize;
            let unwind_codes = rd.read_slice(c_len)?.to_vec();
            Some(CachedWinArm64UnwindData::Extended {
                epilog_in_header,
                epilog_scopes,
                unwind_codes,
            })
        }
        _ => None,
    }
}

pub(super) fn encode_coff_gcc_base(
    enc: &mut ByteEncoder,
    base: &CachedCoffGccUnwindBase,
) -> Result<(), String> {
    match base {
        CachedCoffGccUnwindBase::Win64 {
            prolog_size,
            frame_reg,
            frame_offset,
            codes,
        } => {
            enc.u8(0);
            enc.u8(*prolog_size);
            enc.u8(*frame_reg);
            enc.u8(*frame_offset);
            encode_win64_codes(enc, codes)
        }
        CachedCoffGccUnwindBase::WinArm64(data) => {
            enc.u8(1);
            encode_win_arm64_data(enc, data)
        }
    }
}

pub(super) fn decode_coff_gcc_base(rd: &mut ByteReader<'_>) -> Option<CachedCoffGccUnwindBase> {
    match rd.read_u8()? {
        0 => {
            let prolog_size = rd.read_u8()?;
            let frame_reg = rd.read_u8()?;
            let frame_offset = rd.read_u8()?;
            let codes = decode_win64_codes(rd)?;
            Some(CachedCoffGccUnwindBase::Win64 {
                prolog_size,
                frame_reg,
                frame_offset,
                codes,
            })
        }
        1 => Some(CachedCoffGccUnwindBase::WinArm64(decode_win_arm64_data(rd)?)),
        _ => None,
    }
}

pub(super) fn msvc_seh_refs_valid(
    seh_func_info: &Option<CachedMsvcSehFuncInfo>,
    funclet_count: usize,
) -> bool {
    seh_func_info.as_ref().is_none_or(|info| {
        info.unwind_map.iter().all(|u| {
            u.action
                .as_ref()
                .is_none_or(|t| check_funclet_ref(t, funclet_count))
        }) && info.try_blocks.iter().all(|tb| {
            tb.handlers.iter().all(|h| {
                h.type_desc
                    .as_ref()
                    .is_none_or(|t| check_funclet_ref(t, funclet_count))
                    && check_funclet_ref(&h.catch_handler, funclet_count)
            })
        })
    })
}

pub(super) fn encode_win64_unwind(
    enc: &mut ByteEncoder,
    unwind: &CachedUnwind,
) -> Result<(), String> {
    let CachedUnwind::Win64 {
        begin_offset,
        prolog_size,
        frame_reg,
        frame_offset,
        codes,
        handler,
        eh_handler,
        unwind_handler,
        seh_func_info,
        chained_parent,
    } = unwind
    else {
        return Err("expected CachedUnwind::Win64".to_owned());
    };
    if *begin_offset == 0 {
        enc.u8(2);
    } else {
        enc.u8(7);
        enc.u32(*begin_offset);
    }
    enc.u8(*prolog_size);
    enc.u8(*frame_reg);
    enc.u8(*frame_offset);
    encode_win64_codes(enc, codes)?;
    encode_opt_reloc_target(enc, handler)?;
    enc.bool(*eh_handler);
    enc.bool(*unwind_handler);
    encode_opt_msvc_seh(enc, seh_func_info)?;
    encode_opt_reloc_target(enc, chained_parent)?;
    Ok(())
}

pub(super) fn decode_win64_unwind(
    rd: &mut ByteReader<'_>,
    funclet_count: usize,
    has_begin_offset: bool,
) -> Option<CachedUnwind> {
    let begin_offset = if has_begin_offset { rd.read_u32()? } else { 0 };
    let prolog_size = rd.read_u8()?;
    let frame_reg = rd.read_u8()?;
    let frame_offset = rd.read_u8()?;
    let codes = decode_win64_codes(rd)?;
    let handler = decode_opt_reloc_target(rd)?;
    if !opt_target_valid(&handler, funclet_count) {
        return None;
    }
    let eh_handler = rd.read_bool()?;
    let unwind_handler = rd.read_bool()?;
    let seh_func_info = decode_opt_msvc_seh(rd, funclet_count)?;
    let chained_parent = decode_opt_reloc_target(rd)?;
    if !opt_target_valid(&chained_parent, funclet_count) {
        return None;
    }
    Some(CachedUnwind::Win64 {
        begin_offset,
        prolog_size,
        frame_reg,
        frame_offset,
        codes,
        handler,
        eh_handler,
        unwind_handler,
        seh_func_info,
        chained_parent,
    })
}

pub(super) fn opt_target_valid(target: &Option<RelocTarget>, funclet_count: usize) -> bool {
    target
        .as_ref()
        .is_none_or(|t| check_funclet_ref(t, funclet_count))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::mono_cache::{
        CachedFunclet, CachedItaniumAction, CachedItaniumCallSite, CachedItaniumLsda,
        CachedMachineBody, CachedUnwind, decode_mono_body, encode_mono_body,
    };

    #[test]
    fn arm64_section_relative_tags_preserve_v3_addresses() {
        use crate::passes::mono_cache::WireRelocKind;
        for (kind, tag) in [
            (WireRelocKind::CoffArm64SecRelHigh12A, 0x030E),
            (WireRelocKind::CoffArm64SecRelLow12A, 0x030F),
            (WireRelocKind::CoffArm64SecRelLow12L, 0x0310),
        ] {
            assert_eq!(kind.to_tag(), tag);
            assert_eq!(WireRelocKind::from_tag(tag), Some(kind));
        }
    }

    fn roundtrip_body(body: &CachedMachineBody) -> CachedMachineBody {
        let bytes = encode_mono_body(body).expect("encode CachedMachineBody");
        decode_mono_body(&bytes).expect("decode CachedMachineBody")
    }

    #[test]
    fn mono_cache_roundtrip_win_arm64_packed_and_extended_seh() {
        let packed = CachedMachineBody {
            code_bytes: vec![0xC0, 0x03, 0x5F, 0xD6],
            align: 4,
            relocs: Vec::new(),
            unwind: CachedUnwind::WinArm64 {
                packed_or_xdata: CachedWinArm64UnwindData::Packed(0x0040_0001),
                handler: None,
                seh_func_info: None,
            },
            funclets: Vec::new(),
            inst_offsets: Vec::new(),
            outline_meta: None,
        };
        assert_eq!(roundtrip_body(&packed), packed);
        let mut missing_handler = packed;
        if let CachedUnwind::WinArm64 { handler, .. } = &mut missing_handler.unwind {
            *handler = Some(RelocTarget::Funclet(0));
        }
        assert!(decode_mono_body(&encode_mono_body(&missing_handler).unwrap()).is_none());

        let extended_seh = CachedMachineBody {
            code_bytes: vec![0xFD, 0x7B, 0xBF, 0xA9, 0xFD, 0x03, 0x00, 0x91],
            align: 4,
            relocs: Vec::new(),
            unwind: CachedUnwind::WinArm64 {
                packed_or_xdata: CachedWinArm64UnwindData::Extended {
                    epilog_in_header: false,
                    epilog_scopes: vec![CachedWinArm64EpilogScope {
                        start_offset: 16,
                        start_index: 4,
                    }],
                    unwind_codes: vec![0x02, 0xE1, 0x81, 0xE4, 0xE1, 0x81, 0xE4],
                },
                handler: Some(RelocTarget::RuntimeHelper("__CxxFrameHandler3".to_owned())),
                seh_func_info: Some(CachedMsvcSehFuncInfo {
                    magic_number: 0x1993_0522,
                    max_state: 2,
                    unwind_map: vec![
                        CachedMsvcUnwindMapEntry {
                            to_state: -1,
                            action: Some(RelocTarget::Funclet(0)),
                        },
                        CachedMsvcUnwindMapEntry {
                            to_state: 0,
                            action: None,
                        },
                    ],
                    try_blocks: vec![CachedMsvcTryBlockMapEntry {
                        try_low: 0,
                        try_high: 0,
                        catch_high: 1,
                        handlers: vec![CachedMsvcHandlerType {
                            adjectives: 0x40,
                            type_desc: None,
                            catch_obj_disp: 0,
                            catch_handler: RelocTarget::Funclet(1),
                            disp_frame: 16,
                        }],
                    }],
                    ip_to_state: vec![
                        CachedMsvcIpToStateEntry {
                            ip_offset: 0,
                            state: -1,
                        },
                        CachedMsvcIpToStateEntry {
                            ip_offset: 12,
                            state: 0,
                        },
                    ],
                    disp_unwind_help: -8,
                    eh_flags: 1,
                }),
            },
            funclets: vec![
                CachedFunclet {
                    is_catch: false,
                    code_bytes: vec![0xC0, 0x03, 0x5F, 0xD6],
                    align: 4,
                    relocs: Vec::new(),
                    unwind: CachedUnwind::WinArm64 {
                        packed_or_xdata: CachedWinArm64UnwindData::Extended {
                            epilog_in_header: false,
                            epilog_scopes: Vec::new(),
                            unwind_codes: vec![0xE4],
                        },
                        handler: None,
                        seh_func_info: None,
                    },
                    section_override: None,
                },
                CachedFunclet {
                    is_catch: true,
                    code_bytes: vec![0xC0, 0x03, 0x5F, 0xD6],
                    align: 4,
                    relocs: Vec::new(),
                    unwind: CachedUnwind::WinArm64 {
                        packed_or_xdata: CachedWinArm64UnwindData::Extended {
                            epilog_in_header: false,
                            epilog_scopes: Vec::new(),
                            unwind_codes: vec![0xE4],
                        },
                        handler: None,
                        seh_func_info: None,
                    },
                    section_override: None,
                },
            ],
            inst_offsets: vec![(0, 4)],
            outline_meta: None,
        };
        assert_eq!(roundtrip_body(&extended_seh), extended_seh);
    }

    #[test]
    fn mono_cache_roundtrip_coff_gcc_seh_arm64_and_win64() {
        let arm64_gcc = CachedMachineBody {
            code_bytes: vec![0xFD, 0x7B, 0xBF, 0xA9, 0xC0, 0x03, 0x5F, 0xD6],
            align: 4,
            relocs: Vec::new(),
            unwind: CachedUnwind::CoffGccSeh {
                base: CachedCoffGccUnwindBase::WinArm64(CachedWinArm64UnwindData::Extended {
                    epilog_in_header: false,
                    epilog_scopes: vec![CachedWinArm64EpilogScope {
                        start_offset: 4,
                        start_index: 2,
                    }],
                    unwind_codes: vec![0x81, 0xE4, 0x81, 0xE4],
                }),
                handler: Some(RelocTarget::ExtRef(0)),
                lsda: Some(CachedItaniumLsda {
                    call_sites: vec![CachedItaniumCallSite {
                        start: 4,
                        length: 4,
                        landing_pad: 8,
                        action: 1,
                    }],
                    actions: vec![CachedItaniumAction {
                        type_filter: 1,
                        next_disp: 0,
                    }],
                    type_table: vec![Some(RelocTarget::ExtRef(1))],
                    filter_table: Vec::new(),
                }),
            },
            funclets: Vec::new(),
            inst_offsets: Vec::new(),
            outline_meta: None,
        };
        assert_eq!(roundtrip_body(&arm64_gcc), arm64_gcc);

        let win64_gcc = CachedMachineBody {
            code_bytes: vec![0x55, 0x48, 0x89, 0xE5, 0x5D, 0xC3],
            align: 16,
            relocs: Vec::new(),
            unwind: CachedUnwind::CoffGccSeh {
                base: CachedCoffGccUnwindBase::Win64 {
                    prolog_size: 4,
                    frame_reg: 5,
                    frame_offset: 0,
                    codes: vec![
                        CachedWin64UnwindCode {
                            prolog_offset: 1,
                            op: CachedWin64UnwindOp::PushNonVol(5),
                        },
                        CachedWin64UnwindCode {
                            prolog_offset: 4,
                            op: CachedWin64UnwindOp::SetFpReg,
                        },
                    ],
                },
                handler: Some(RelocTarget::ExtRef(0)),
                lsda: None,
            },
            funclets: Vec::new(),
            inst_offsets: Vec::new(),
            outline_meta: None,
        };
        assert_eq!(roundtrip_body(&win64_gcc), win64_gcc);

        let win64_sw = CachedMachineBody {
            code_bytes: vec![0x85, 0xC9, 0x74, 0x01, 0xC3, 0x55, 0x5D, 0xC3],
            align: 16,
            relocs: Vec::new(),
            unwind: CachedUnwind::Win64 {
                begin_offset: 5,
                prolog_size: 1,
                frame_reg: 0,
                frame_offset: 0,
                codes: vec![CachedWin64UnwindCode {
                    prolog_offset: 1,
                    op: CachedWin64UnwindOp::PushNonVol(5),
                }],
                handler: None,
                eh_handler: false,
                unwind_handler: false,
                seh_func_info: None,
                chained_parent: None,
            },
            funclets: Vec::new(),
            inst_offsets: Vec::new(),
            outline_meta: None,
        };
        assert_eq!(roundtrip_body(&win64_sw), win64_sw);
    }
}
