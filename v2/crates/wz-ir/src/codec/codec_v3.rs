//! WZIR v3 binary codec extensions: scalable stack slots, `AsmOperandKind::Label`,
//! `aux_sve` function extension (`FUNC_EXT_SVE`), `ExternFunc.import_module`, and
//! decoded-function validation for v3 opcodes.

use super::*;
use crate::sve::{SveData, WasmSimdOp};

pub(super) const FUNC_EXT_SVE: u8 = 1 << 3;
pub(super) const FUNC_EXT_ALIAS_SCOPES: u8 = 1 << 4;

pub(super) fn encode_slots<'a>(
    w: &mut Writer,
    slots: &'a [StackSlot],
    interner: &mut StringInterner<'a>,
) {
    w.uleb(slots.len() as u64);
    for slot in slots {
        w.uleb(slot.size as u64);
        w.uleb(slot.align as u64);
        let mut sb = u8::from(slot.addr_taken);
        if slot.name.is_some() {
            sb |= 2;
        }
        if slot.scalable {
            sb |= 4;
        }
        w.u8(sb);
        if let Some(ref name) = slot.name {
            let sid = interner.intern(name);
            w.uleb(sid as u64);
        }
    }
}

pub(super) fn decode_slots(
    r: &mut Reader<'_>,
    strings: &[String],
) -> Result<Vec<StackSlot>, CodecError> {
    let slot_count = r.read_count("func.slots", MAX_SLOTS, 3)?;
    let mut slots = Vec::with_capacity(slot_count);
    for _ in 0..slot_count {
        let size = r.uleb_u32()?;
        let align = r.uleb_u32()?;
        let sb = r.u8()?;
        if (sb & !0x07) != 0 {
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
        let scalable = (sb & 4) != 0;
        slots.push(StackSlot {
            size,
            align,
            addr_taken,
            name,
            scalable,
        });
    }
    Ok(slots)
}

pub(super) fn encode_aux_asm<'a>(
    w: &mut Writer,
    aux_asm: &'a [AsmData],
    interner: &mut StringInterner<'a>,
) {
    w.uleb(aux_asm.len() as u64);
    for asm in aux_asm {
        let tid = interner.intern(&asm.template);
        w.uleb(tid as u64);
        w.uleb(asm.operands.len() as u64);
        for op in &asm.operands {
            match op {
                AsmOperandKind::In { constraint, value } => {
                    w.u8(0);
                    w.uleb(interner.intern(constraint) as u64);
                    w.uleb(value.raw() as u64);
                }
                AsmOperandKind::Out { constraint, ty } => {
                    w.u8(1);
                    w.uleb(interner.intern(constraint) as u64);
                    w.u16_le(ty.raw());
                }
                AsmOperandKind::InOut {
                    constraint,
                    in_value,
                    out_ty,
                } => {
                    w.u8(2);
                    w.uleb(interner.intern(constraint) as u64);
                    w.uleb(in_value.raw() as u64);
                    w.u16_le(out_ty.raw());
                }
                AsmOperandKind::LateOut { constraint, ty } => {
                    w.u8(3);
                    w.uleb(interner.intern(constraint) as u64);
                    w.u16_le(ty.raw());
                }
                AsmOperandKind::InLateOut {
                    constraint,
                    in_value,
                    out_ty,
                } => {
                    w.u8(4);
                    w.uleb(interner.intern(constraint) as u64);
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
                AsmOperandKind::Label(idx) => {
                    w.u8(7);
                    w.u16_le(*idx);
                }
            }
        }
        w.uleb(asm.clobbers.len() as u64);
        for cl in &asm.clobbers {
            w.uleb(interner.intern(cl) as u64);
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
}

pub(super) fn decode_aux_asm(
    r: &mut Reader<'_>,
    strings: &[String],
) -> Result<Vec<AsmData>, CodecError> {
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
                7 => AsmOperandKind::Label(r.u16_le()?),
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
    Ok(aux_asm)
}

pub(super) struct DecodedFuncExt {
    pub param_deref: Vec<(u32, u32, u32)>,
    pub pgo_entry_count: Option<u64>,
    pub pgo_block_counts: Vec<(BlockId, u64)>,
    pub pgo_edge_counts: Vec<(BlockId, BlockId, u64)>,
    pub pgo_cfg_hash: u64,
    pub locs: Vec<(BlockId, u32)>,
    pub aux_sve: Vec<SveData>,
    pub alias_scopes: Option<Box<crate::func::AliasScopeTable>>,
}

pub(super) fn encode_func_ext(w: &mut Writer, func: &Function) {
    let has_pgo = func.has_pgo_profile();
    let ext_bits = if !func.param_deref.is_empty() {
        FUNC_EXT_PARAM_DEREF
    } else {
        0
    } | if has_pgo { FUNC_EXT_PGO_PROFILE } else { 0 }
        | if !func.locs.is_empty() {
            FUNC_EXT_LOCS
        } else {
            0
        }
        | if !func.aux_sve.is_empty() {
            FUNC_EXT_SVE
        } else {
            0
        }
        | if func.alias_scopes.as_ref().is_some_and(|t| !t.entries.is_empty() || !t.insts.is_empty()) {
            FUNC_EXT_ALIAS_SCOPES
        } else {
            0
        };
    if ext_bits == 0 {
        return;
    }
    w.u8(ext_bits);
    if (ext_bits & FUNC_EXT_PARAM_DEREF) != 0 {
        w.uleb(func.param_deref.len() as u64);
        for &(param_idx, bytes, align) in &func.param_deref {
            w.uleb(param_idx as u64);
            w.uleb(bytes as u64);
            w.uleb(align as u64);
        }
    }
    if (ext_bits & FUNC_EXT_PGO_PROFILE) != 0 {
        match func.pgo_entry_count {
            Some(c) => {
                w.u8(1);
                w.uleb(c);
            }
            None => w.u8(0),
        }
        w.u64_le(func.pgo_cfg_hash);
        w.uleb(func.pgo_block_counts.len() as u64);
        for &(bb, count) in &func.pgo_block_counts {
            w.uleb(bb.raw() as u64);
            w.uleb(count);
        }
        w.uleb(func.pgo_edge_counts.len() as u64);
        for &(src, dst, count) in &func.pgo_edge_counts {
            w.uleb(src.raw() as u64);
            w.uleb(dst.raw() as u64);
            w.uleb(count);
        }
    }
    if (ext_bits & FUNC_EXT_LOCS) != 0 {
        w.uleb(func.locs.len() as u64);
        for &(bb, line) in &func.locs {
            w.uleb(bb.raw() as u64);
            w.uleb(line as u64);
        }
    }
    if (ext_bits & FUNC_EXT_SVE) != 0 {
        w.uleb(func.aux_sve.len() as u64);
        for sve in &func.aux_sve {
            w.u16_le(sve.op);
            w.u8(sve.pred_mode);
            w.u8(sve.flags);
            w.u32_le(sve.imm as u32);
        }
    }
    if (ext_bits & FUNC_EXT_ALIAS_SCOPES) != 0
        && let Some(tbl) = func.alias_scopes.as_deref()
    {
        w.uleb(tbl.entries.len() as u64);
        for &bb in &tbl.entries {
            w.uleb(bb.raw() as u64);
        }
        w.uleb(tbl.insts.len() as u64);
        for &(iid, scope, noalias) in &tbl.insts {
            w.uleb(iid.raw() as u64);
            w.u64_le(scope);
            w.u64_le(noalias);
        }
    }
}

pub(super) fn decode_func_ext(r: &mut Reader<'_>) -> Result<DecodedFuncExt, CodecError> {
    let mut out = DecodedFuncExt {
        param_deref: Vec::new(),
        pgo_entry_count: None,
        pgo_block_counts: Vec::new(),
        pgo_edge_counts: Vec::new(),
        pgo_cfg_hash: 0,
        locs: Vec::new(),
        aux_sve: Vec::new(),
        alias_scopes: None,
    };
    if r.remaining() == 0 {
        return Ok(out);
    }
    let ext_bits = r.u8()?;
    let allowed = FUNC_EXT_PARAM_DEREF
        | FUNC_EXT_PGO_PROFILE
        | FUNC_EXT_LOCS
        | FUNC_EXT_SVE
        | FUNC_EXT_ALIAS_SCOPES;
    if ext_bits == 0 || (ext_bits & !allowed) != 0 {
        return Err(CodecError::InvalidTag {
            what: "Function.ext_bits",
            raw: ext_bits as u32,
        });
    }
    if (ext_bits & FUNC_EXT_PARAM_DEREF) != 0 {
        let pd_count = r.read_count("func.param_deref", MAX_VALUES, 3)?;
        out.param_deref.reserve(pd_count);
        for _ in 0..pd_count {
            let param_idx = r.uleb_u32()?;
            let bytes = r.uleb_u32()?;
            let align = r.uleb_u32()?;
            out.param_deref.push((param_idx, bytes, align));
        }
    }
    if (ext_bits & FUNC_EXT_PGO_PROFILE) != 0 {
        let entry_flag = r.u8()?;
        out.pgo_entry_count = match entry_flag {
            0 => None,
            1 => Some(r.uleb()?),
            other => {
                return Err(CodecError::InvalidTag {
                    what: "Function.pgo_entry_count",
                    raw: other as u32,
                });
            }
        };
        out.pgo_cfg_hash = r.u64_le()?;
        let bc_count = r.read_count("func.pgo_block_counts", MAX_BLOCKS, 2)?;
        out.pgo_block_counts.reserve(bc_count);
        for _ in 0..bc_count {
            let bb = BlockId::new(r.uleb_u32()?);
            let count = r.uleb()?;
            out.pgo_block_counts.push((bb, count));
        }
        let ec_count = r.read_count("func.pgo_edge_counts", MAX_INSTS, 3)?;
        out.pgo_edge_counts.reserve(ec_count);
        for _ in 0..ec_count {
            let src = BlockId::new(r.uleb_u32()?);
            let dst = BlockId::new(r.uleb_u32()?);
            let count = r.uleb()?;
            out.pgo_edge_counts.push((src, dst, count));
        }
    }
    if (ext_bits & FUNC_EXT_LOCS) != 0 {
        let loc_count = r.read_count("func.locs", MAX_BLOCKS, 2)?;
        out.locs.reserve(loc_count);
        for _ in 0..loc_count {
            let bb = BlockId::new(r.uleb_u32()?);
            let line = r.uleb_u32()?;
            out.locs.push((bb, line));
        }
    }
    if (ext_bits & FUNC_EXT_SVE) != 0 {
        let sve_count = r.read_count("func.aux_sve", MAX_AUX, 8)?;
        out.aux_sve.reserve(sve_count);
        for _ in 0..sve_count {
            let op = r.u16_le()?;
            let pred_mode = r.u8()?;
            if pred_mode > SveData::PRED_DONTCARE {
                return Err(CodecError::InvalidTag {
                    what: "SveData.pred_mode",
                    raw: pred_mode as u32,
                });
            }
            let flags = r.u8()?;
            let imm = r.u32_le()? as i32;
            out.aux_sve.push(SveData {
                op,
                pred_mode,
                flags,
                imm,
            });
        }
    }
    if (ext_bits & FUNC_EXT_ALIAS_SCOPES) != 0 {
        let ent_count = r.read_count("func.alias_scopes.entries", 64, 1)?;
        let mut entries = Vec::with_capacity(ent_count);
        for _ in 0..ent_count {
            entries.push(BlockId::new(r.uleb_u32()?));
        }
        let inst_count = r.read_count("func.alias_scopes.insts", MAX_INSTS, 17)?;
        let mut insts = Vec::with_capacity(inst_count);
        for _ in 0..inst_count {
            let iid = InstId::new(r.uleb_u32()?);
            let scope = r.u64_le()?;
            let noalias = r.u64_le()?;
            insts.push((iid, scope, noalias));
        }
        insts.sort_unstable_by_key(|&(id, _, _)| id.raw());
        out.alias_scopes = Some(Box::new(crate::func::AliasScopeTable { entries, insts }));
    }
    Ok(out)
}

pub(super) fn encode_extern_funcs<'a>(
    w: &mut Writer,
    externs: &'a [ExternFunc],
    interner: &mut StringInterner<'a>,
) {
    w.uleb(externs.len() as u64);
    for ext in externs {
        w.uleb(ext.id.raw() as u64);
        w.uleb(interner.intern(&ext.name) as u64);
        encode_sig(w, &ext.sig);
        w.u8(ext.linkage as u8);
        w.u8(ext.visibility as u8);
        match ext.import_module {
            Some(ref m) => {
                w.u8(1);
                w.uleb(interner.intern(m) as u64);
            }
            None => w.u8(0),
        }
    }
}

pub(super) fn decode_extern_funcs(
    r: &mut Reader<'_>,
    strings: &[String],
) -> Result<Vec<ExternFunc>, CodecError> {
    let ext_count = r.read_count("extern_funcs", MAX_FUNCS, 7)?;
    let mut extern_funcs = Vec::with_capacity(ext_count);
    for _ in 0..ext_count {
        let id = FuncId::new(r.uleb_u32()?);
        let name = r.read_str(strings)?.to_owned();
        let sig = decode_sig(r)?;
        let link_raw = r.u8()?;
        let linkage = Linkage::from_u8(link_raw).ok_or(CodecError::InvalidTag {
            what: "Linkage",
            raw: link_raw as u32,
        })?;
        let vis_raw = r.u8()?;
        let visibility = Visibility::from_u8(vis_raw).ok_or(CodecError::InvalidTag {
            what: "Visibility",
            raw: vis_raw as u32,
        })?;
        let import_module = match r.u8()? {
            0 => None,
            1 => Some(r.read_str(strings)?.to_owned()),
            other => {
                return Err(CodecError::InvalidTag {
                    what: "ExternFunc.import_module",
                    raw: other as u32,
                });
            }
        };
        extern_funcs.push(ExternFunc {
            id,
            name,
            sig,
            linkage,
            visibility,
            import_module,
        });
    }
    Ok(extern_funcs)
}

pub(super) fn validate_v3_inst(
    func: &Function,
    inst_idx: usize,
    inst: &Inst,
    ops: &[u32],
    num_blocks: usize,
    num_values: usize,
) -> Result<(), CodecError> {
    match inst.op {
        Opcode::MemSize => {
            if !ops.is_empty() {
                return Err(CodecError::InvalidRecord(format!(
                    "inst {inst_idx} (mem_size) expects 0 operand words, found {}",
                    ops.len()
                )));
            }
        }
        Opcode::MemGrow | Opcode::VaStart => {
            if ops.len() != 1 {
                return Err(CodecError::InvalidRecord(format!(
                    "inst {inst_idx} ({}) expects 1 operand word, found {}",
                    inst.op,
                    ops.len()
                )));
            }
            check_id_bound("ValueId", ops[0], num_values)?;
        }
        Opcode::AtomicWait => {
            if ops.len() != 4 {
                return Err(CodecError::InvalidRecord(format!(
                    "inst {inst_idx} (atomic_wait) expects 4 operand words, found {}",
                    ops.len()
                )));
            }
            check_id_bound("ValueId", ops[0], num_values)?;
            check_id_bound("ValueId", ops[1], num_values)?;
            check_id_bound("ValueId", ops[2], num_values)?;
        }
        Opcode::AtomicNotify => {
            if ops.len() != 3 {
                return Err(CodecError::InvalidRecord(format!(
                    "inst {inst_idx} (atomic_notify) expects 3 operand words, found {}",
                    ops.len()
                )));
            }
            check_id_bound("ValueId", ops[0], num_values)?;
            check_id_bound("ValueId", ops[1], num_values)?;
        }
        Opcode::WasmSimd => {
            if WasmSimdOp::from_u16(inst.aux).is_none() {
                return Err(CodecError::InvalidTag {
                    what: "WasmSimdOp",
                    raw: inst.aux as u32,
                });
            }
            for &w in ops {
                check_id_bound("ValueId", w, num_values)?;
            }
        }
        Opcode::SveOp => {
            let Some(sve) = func.aux_sve.get(inst.aux as usize) else {
                return Err(CodecError::InvalidRecord(format!(
                    "inst {inst_idx} (sve_op) aux_sve index {} out of bounds (len={})",
                    inst.aux,
                    func.aux_sve.len()
                )));
            };
            if sve.pred_mode > SveData::PRED_DONTCARE {
                return Err(CodecError::InvalidTag {
                    what: "SveData.pred_mode",
                    raw: sve.pred_mode as u32,
                });
            }
            for &w in ops {
                check_id_bound("ValueId", w, num_values)?;
            }
        }
        Opcode::InlineAsm => {
            let Some(asm) = func.aux_asm.get(inst.aux as usize) else {
                return Err(CodecError::InvalidRecord(format!(
                    "inst {inst_idx} (InlineAsm) aux_asm index {} out of bounds (len={})",
                    inst.aux,
                    func.aux_asm.len()
                )));
            };
            if !ops.is_empty() {
                return Err(CodecError::InvalidRecord(format!(
                    "inst {inst_idx} (InlineAsm) expects 0 operand words, found {}",
                    ops.len()
                )));
            }
            for op in &asm.operands {
                if matches!(op, AsmOperandKind::Label(_)) {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (InlineAsm) cannot contain Label operand"
                    )));
                }
            }
        }
        Opcode::InlineAsmBr => {
            let Some(asm) = func.aux_asm.get(inst.aux as usize) else {
                return Err(CodecError::InvalidRecord(format!(
                    "inst {inst_idx} (InlineAsmBr) aux_asm index {} out of bounds (len={})",
                    inst.aux,
                    func.aux_asm.len()
                )));
            };
            let Some((&ft, labels)) = ops.split_first() else {
                return Err(CodecError::InvalidRecord(format!(
                    "inst {inst_idx} (InlineAsmBr) expects >= 1 operand word (fallthrough + labels)"
                )));
            };
            check_opt_id_bound("InlineAsmBr.fallthrough.BlockId", ft, num_blocks)?;
            for &lbl in labels {
                check_id_bound("InlineAsmBr.label.BlockId", lbl, num_blocks)?;
            }
            for op in &asm.operands {
                if let AsmOperandKind::Label(idx) = *op
                    && (idx as usize) >= labels.len()
                {
                    return Err(CodecError::InvalidRecord(format!(
                        "inst {inst_idx} (InlineAsmBr) label operand index {idx} out of bounds (len={})",
                        labels.len()
                    )));
                }
            }
        }
        _ => {}
    }
    Ok(())
}
