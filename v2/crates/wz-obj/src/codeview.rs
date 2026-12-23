//! Clean-room Microsoft CodeView (C13) debug information emitter for PE/COFF 64
//! (`.debug$T` type stream and `.debug$S` symbol, line, file checksum, and string
//! table streams).

use rustc_hash::FxHashMap;
use wz_target::Arch;

use crate::model::{
    DebugBaseEncoding, DebugInfo, DebugLocation, DebugType, DebugTypeId, DefinedFunction, Linkage,
    ObjSymbolId, ObjectError,
};

/// CodeView C13 signature (`CV_SIGNATURE_C13 = 4`).
pub const CV_SIGNATURE_C13: u32 = 4;

// Subsection kinds in `.debug$S`.
pub const DEBUG_S_SYMBOLS: u32 = 0x0000_00F1;
pub const DEBUG_S_LINES: u32 = 0x0000_00F2;
pub const DEBUG_S_STRINGTABLE: u32 = 0x0000_00F3;
pub const DEBUG_S_FILECHKSMS: u32 = 0x0000_00F4;

// Symbol record kinds in `DEBUG_S_SYMBOLS`.
const S_OBJNAME: u16 = 0x1101;
const S_COMPILE3: u16 = 0x113C;
const S_LOCAL: u16 = 0x113E;
const S_DEFRANGE_REGISTER: u16 = 0x1141;
const S_DEFRANGE_FRAMEPOINTER_REL: u16 = 0x1142;
const S_DEFRANGE_REGISTER_REL: u16 = 0x1145;
const S_LPROC32_ID: u16 = 0x1146;
const S_GPROC32_ID: u16 = 0x1147;
const S_PROC_ID_END: u16 = 0x114F;

// Type leaf kinds in `.debug$T`.
const LF_POINTER: u16 = 0x1002;
const LF_PROCEDURE: u16 = 0x1008;
const LF_ARGLIST: u16 = 0x1201;
const LF_FIELDLIST: u16 = 0x1203;
const LF_ENUMERATE: u16 = 0x1502;
const LF_ARRAY: u16 = 0x1503;
const LF_STRUCTURE: u16 = 0x1505;
const LF_ENUM: u16 = 0x1507;
const LF_MEMBER: u16 = 0x150D;
const LF_FUNC_ID: u16 = 0x1601;

// Built-in simple CodeView type indices.
const T_VOID: u32 = 0x0003;
const T_CHAR: u32 = 0x0010;
const T_BOOL08: u32 = 0x0030;
const T_REAL32: u32 = 0x0040;
const T_REAL64: u32 = 0x0041;
const T_INT1: u32 = 0x0068;
const T_UINT1: u32 = 0x0069;
const T_INT2: u32 = 0x0072;
const T_UINT2: u32 = 0x0073;
const T_INT4: u32 = 0x0074;
const T_UINT4: u32 = 0x0075;
const T_INT8: u32 = 0x0076;
const T_UINT8: u32 = 0x0077;
const T_64PVOID: u32 = 0x0603;

const CV_FIRST_NONPRIM_TI: u32 = 0x1000;
const CV_CFL_RUST: u32 = 0x15;
const CV_CFL_X64: u16 = 0x00D0;
const CV_CFL_ARM64: u16 = 0x00F6;

// CodeView stack pointer register numbers for `S_DEFRANGE_REGISTER_REL`.
const CV_AMD64_RSP: u16 = 335;
const CV_ARM64_SP: u16 = 81;

// Checksum kinds in `DEBUG_S_FILECHKSMS`.
const CHKSUM_TYPE_NONE: u8 = 0;
const CHKSUM_TYPE_MD5: u8 = 1;

// Line flag bit for `fStatement`.
const CV_LINE_FLAG_STATEMENT: u32 = 1 << 31;

/// Relocation needed inside `.debug$S`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum CvRelocKind {
    SecRel,
    Section,
}

#[derive(Clone, Debug)]
pub(crate) struct CvReloc {
    pub offset: u32,
    pub symbol: ObjSymbolId,
    pub kind: CvRelocKind,
    pub addend: i64,
}

/// Built CodeView `.debug$T` and `.debug$S` sections.
pub(crate) struct BuiltCodeView {
    pub debug_t: Vec<u8>,
    pub debug_s: Vec<u8>,
    pub debug_s_relocs: Vec<CvReloc>,
}

/// Builds `.debug$T` and `.debug$S` for `debug_info` and `functions`.
pub(crate) fn build_codeview(
    arch: Arch,
    debug_info: &DebugInfo,
    functions: &[DefinedFunction],
) -> Result<BuiltCodeView, ObjectError> {
    // 1. Build `.debug$T` type stream and map every DebugTypeId + function to CodeView TI.
    let mut type_writer = CvTypeStream::new();
    let mut type_map: FxHashMap<DebugTypeId, u32> = FxHashMap::default();
    let mut size_map: FxHashMap<DebugTypeId, u64> = FxHashMap::default();

    let mut sorted_types: Vec<&DebugType> = debug_info.types.iter().collect();
    sorted_types.sort_by_key(|t| t.id());

    // Pass 1: resolve primitive types directly to built-in TIs.
    for ty in &sorted_types {
        if let DebugType::Primitive {
            id,
            byte_size,
            encoding,
            ..
        } = ty
        {
            type_map.insert(*id, map_primitive_ti(*byte_size, *encoding));
            size_map.insert(*id, u64::from(*byte_size));
        }
    }

    // Pass 2: emit compound types iteratively (handle any ordering deterministically).
    for _ in 0..=sorted_types.len() {
        let mut progressed = false;
        for ty in &sorted_types {
            if type_map.contains_key(&ty.id()) {
                continue;
            }
            if let Some((ti, byte_size)) =
                try_emit_compound_type(&mut type_writer, ty, &type_map, &size_map)?
            {
                type_map.insert(ty.id(), ti);
                size_map.insert(ty.id(), byte_size);
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    // Fallback for cyclic references: map any remaining unemitted type IDs to T_64PVOID.
    for ty in &sorted_types {
        type_map.entry(ty.id()).or_insert(T_64PVOID);
        size_map.entry(ty.id()).or_insert(8);
    }

    // Emit LF_ARGLIST + LF_PROCEDURE + LF_FUNC_ID for every defined function.
    let mut func_ids: Vec<u32> = Vec::with_capacity(functions.len());
    let empty_arglist_ti = type_writer.emit_arglist(&[])?;
    let default_proc_ti = type_writer.emit_procedure(T_VOID, empty_arglist_ti, 0)?;

    for func in functions {
        let param_tis: Vec<u32> = func
            .local_vars
            .iter()
            .filter(|v| v.is_param)
            .map(|v| type_map.get(&v.type_id).copied().unwrap_or(T_VOID))
            .collect();
        let proc_ti = if param_tis.is_empty() {
            default_proc_ti
        } else {
            let param_count = u16::try_from(param_tis.len()).map_err(|_| {
                ObjectError::EmitError(format!(
                    "CodeView function {:?} parameter count {} exceeds u16::MAX",
                    func.symbol.name,
                    param_tis.len()
                ))
            })?;
            let arg_ti = type_writer.emit_arglist(&param_tis)?;
            type_writer.emit_procedure(T_VOID, arg_ti, param_count)?
        };
        let (raw_name, _) = func.symbol.raw_name_and_verbatim();
        let func_id_ti = type_writer.emit_func_id(proc_ti, raw_name)?;
        func_ids.push(func_id_ti);
    }

    // 2. Build DEBUG_S_STRINGTABLE and DEBUG_S_FILECHKSMS first so DEBUG_S_LINES knows offsets.
    let mut string_table: Vec<u8> = vec![0];
    let mut file_chksms: Vec<u8> = Vec::new();
    let mut file_chksm_offsets: Vec<u32> = Vec::new();

    if debug_info.files.is_empty() {
        let str_off = append_cstr(&mut string_table, &debug_info.main_file)?;
        let chk_off = checked_u32(file_chksms.len(), "DEBUG_S_FILECHKSMS offset")?;
        file_chksm_offsets.push(chk_off);
        write_file_chksm(&mut file_chksms, str_off, None);
    } else {
        for f in &debug_info.files {
            let full_path = match f.directory.as_deref() {
                Some(dir) if !dir.is_empty() => format!("{dir}\\{}", f.path),
                _ => f.path.clone(),
            };
            let str_off = append_cstr(&mut string_table, &full_path)?;
            let chk_off = checked_u32(file_chksms.len(), "DEBUG_S_FILECHKSMS offset")?;
            file_chksm_offsets.push(chk_off);
            write_file_chksm(&mut file_chksms, str_off, f.md5);
        }
    }

    // 3. Assemble `.debug$S`.
    let mut debug_s: Vec<u8> = Vec::new();
    let mut debug_s_relocs: Vec<CvReloc> = Vec::new();
    debug_s.extend_from_slice(&CV_SIGNATURE_C13.to_le_bytes());

    // 3a. DEBUG_S_SYMBOLS subsection.
    let sym_sub_body_start = begin_subsection(&mut debug_s, DEBUG_S_SYMBOLS);

    // S_OBJNAME
    emit_sym_record(&mut debug_s, S_OBJNAME, |buf| {
        buf.extend_from_slice(&0u32.to_le_bytes()); // signature
        buf.extend_from_slice(debug_info.main_file.as_bytes());
        buf.push(0);
    })?;

    // S_COMPILE3
    let machine = match arch {
        Arch::X86_64 => CV_CFL_X64,
        Arch::AArch64 => CV_CFL_ARM64,
    };
    emit_sym_record(&mut debug_s, S_COMPILE3, |buf| {
        buf.extend_from_slice(&CV_CFL_RUST.to_le_bytes()); // flags (language = Rust)
        buf.extend_from_slice(&machine.to_le_bytes());
        // Front-end version: major, minor, build, QFE.
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        // Back-end version: major, minor, build, QFE.
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(debug_info.producer.as_bytes());
        buf.push(0);
    })?;

    // Per-function S_GPROC32_ID / S_LPROC32_ID + S_LOCAL + S_DEFRANGE_* + S_PROC_ID_END.
    for (func, &func_id_ti) in functions.iter().zip(func_ids.iter()) {
        let proc_kind = if func.symbol.linkage == Linkage::Local {
            S_LPROC32_ID
        } else {
            S_GPROC32_ID
        };
        let code_len = checked_u32(func.bytes.len(), "CodeView function code_len")?;
        let (raw_name, _) = func.symbol.raw_name_and_verbatim();

        emit_sym_record_with_relocs(&mut debug_s, proc_kind, |buf, base_off| {
            buf.extend_from_slice(&0u32.to_le_bytes()); // pParent
            buf.extend_from_slice(&0u32.to_le_bytes()); // pEnd
            buf.extend_from_slice(&0u32.to_le_bytes()); // pNext
            buf.extend_from_slice(&code_len.to_le_bytes()); // len
            buf.extend_from_slice(&0u32.to_le_bytes()); // dbgStart
            buf.extend_from_slice(&code_len.to_le_bytes()); // dbgEnd
            buf.extend_from_slice(&func_id_ti.to_le_bytes()); // func_id
            let secrel_off = checked_u32(base_off + buf.len(), "CodeView S_PROC32 secrel offset")?;
            buf.extend_from_slice(&0u32.to_le_bytes()); // offset
            debug_s_relocs.push(CvReloc {
                offset: secrel_off,
                symbol: func.symbol.id,
                kind: CvRelocKind::SecRel,
                addend: 0,
            });
            let sec_off = checked_u32(base_off + buf.len(), "CodeView S_PROC32 section offset")?;
            buf.extend_from_slice(&0u16.to_le_bytes()); // segment
            debug_s_relocs.push(CvReloc {
                offset: sec_off,
                symbol: func.symbol.id,
                kind: CvRelocKind::Section,
                addend: 0,
            });
            buf.push(0); // flags
            buf.extend_from_slice(raw_name.as_bytes());
            buf.push(0);
            Ok(())
        })?;

        for var in &func.local_vars {
            let var_ti = type_map.get(&var.type_id).copied().unwrap_or(T_VOID);
            let local_flags: u16 = if var.is_param { 0x0001 } else { 0x0000 };
            emit_sym_record(&mut debug_s, S_LOCAL, |buf| {
                buf.extend_from_slice(&var_ti.to_le_bytes());
                buf.extend_from_slice(&local_flags.to_le_bytes());
                buf.extend_from_slice(var.name.as_bytes());
                buf.push(0);
            })?;

            let range_len = (var.scope_end.saturating_sub(var.scope_start))
                .min(u32::from(u16::MAX)) as u16;
            match var.location {
                DebugLocation::Register(reg) => {
                    emit_sym_record_with_relocs(
                        &mut debug_s,
                        S_DEFRANGE_REGISTER,
                        |buf, base_off| {
                            buf.extend_from_slice(&reg.to_le_bytes());
                            buf.extend_from_slice(&0u16.to_le_bytes()); // mayHaveNoName
                            push_cv_addr_range(
                                buf,
                                base_off,
                                func.symbol.id,
                                var.scope_start,
                                range_len,
                                &mut debug_s_relocs,
                            )
                        },
                    )?;
                }
                DebugLocation::FrameOffset(off) => {
                    emit_sym_record_with_relocs(
                        &mut debug_s,
                        S_DEFRANGE_FRAMEPOINTER_REL,
                        |buf, base_off| {
                            buf.extend_from_slice(&off.to_le_bytes());
                            push_cv_addr_range(
                                buf,
                                base_off,
                                func.symbol.id,
                                var.scope_start,
                                range_len,
                                &mut debug_s_relocs,
                            )
                        },
                    )?;
                }
                DebugLocation::StackOffset(off) => {
                    let sp_reg = match arch {
                        Arch::X86_64 => CV_AMD64_RSP,
                        Arch::AArch64 => CV_ARM64_SP,
                    };
                    emit_sym_record_with_relocs(
                        &mut debug_s,
                        S_DEFRANGE_REGISTER_REL,
                        |buf, base_off| {
                            buf.extend_from_slice(&sp_reg.to_le_bytes());
                            buf.extend_from_slice(&0u16.to_le_bytes()); // flags
                            buf.extend_from_slice(&off.to_le_bytes());
                            push_cv_addr_range(
                                buf,
                                base_off,
                                func.symbol.id,
                                var.scope_start,
                                range_len,
                                &mut debug_s_relocs,
                            )
                        },
                    )?;
                }
                DebugLocation::ConstInt(_) => {
                    emit_sym_record_with_relocs(
                        &mut debug_s,
                        S_DEFRANGE_REGISTER,
                        |buf, base_off| {
                            buf.extend_from_slice(&0u16.to_le_bytes());
                            buf.extend_from_slice(&0u16.to_le_bytes());
                            push_cv_addr_range(
                                buf,
                                base_off,
                                func.symbol.id,
                                var.scope_start,
                                range_len,
                                &mut debug_s_relocs,
                            )
                        },
                    )?;
                }
            }
        }

        emit_sym_record(&mut debug_s, S_PROC_ID_END, |_| {})?;
    }

    finish_subsection(&mut debug_s, sym_sub_body_start)?;

    // 3b. DEBUG_S_LINES subsection per function with line entries.
    for func in functions {
        if func.line_entries.is_empty() {
            continue;
        }
        let body_start = begin_subsection(&mut debug_s, DEBUG_S_LINES);

        let off_con = checked_u32(debug_s.len(), "DEBUG_S_LINES offCon offset")?;
        debug_s.extend_from_slice(&0u32.to_le_bytes());
        debug_s_relocs.push(CvReloc {
            offset: off_con,
            symbol: func.symbol.id,
            kind: CvRelocKind::SecRel,
            addend: 0,
        });
        let seg_con = checked_u32(debug_s.len(), "DEBUG_S_LINES segCon offset")?;
        debug_s.extend_from_slice(&0u16.to_le_bytes());
        debug_s_relocs.push(CvReloc {
            offset: seg_con,
            symbol: func.symbol.id,
            kind: CvRelocKind::Section,
            addend: 0,
        });
        debug_s.extend_from_slice(&0u16.to_le_bytes()); // flags
        let cb_con = checked_u32(func.bytes.len(), "DEBUG_S_LINES cbCon")?;
        debug_s.extend_from_slice(&cb_con.to_le_bytes()); // cbCon

        // Group consecutive entries by file_id.
        let mut idx = 0;
        while idx < func.line_entries.len() {
            let file_id = func.line_entries[idx].file_id;
            let start = idx;
            while idx < func.line_entries.len() && func.line_entries[idx].file_id == file_id {
                idx += 1;
            }
            let group = &func.line_entries[start..idx];
            let chksm_off = file_chksm_offsets
                .get(file_id as usize)
                .copied()
                .unwrap_or(0);
            let n_lines = checked_u32(group.len(), "DEBUG_S_LINES nLines")?;
            let cb_block = n_lines
                .checked_mul(8)
                .and_then(|v| v.checked_add(12))
                .ok_or_else(|| {
                    ObjectError::EmitError("CodeView DEBUG_S_LINES block size overflow".into())
                })?;

            debug_s.extend_from_slice(&chksm_off.to_le_bytes());
            debug_s.extend_from_slice(&n_lines.to_le_bytes());
            debug_s.extend_from_slice(&cb_block.to_le_bytes());
            for entry in group {
                debug_s.extend_from_slice(&entry.code_offset.to_le_bytes());
                let mut line_info = entry.line & 0x00ff_ffff;
                if entry.is_stmt {
                    line_info |= CV_LINE_FLAG_STATEMENT;
                }
                debug_s.extend_from_slice(&line_info.to_le_bytes());
            }
        }

        finish_subsection(&mut debug_s, body_start)?;
    }

    // 3c. DEBUG_S_FILECHKSMS subsection.
    let chk_start = begin_subsection(&mut debug_s, DEBUG_S_FILECHKSMS);
    debug_s.extend_from_slice(&file_chksms);
    finish_subsection(&mut debug_s, chk_start)?;

    // 3d. DEBUG_S_STRINGTABLE subsection.
    let str_start = begin_subsection(&mut debug_s, DEBUG_S_STRINGTABLE);
    debug_s.extend_from_slice(&string_table);
    finish_subsection(&mut debug_s, str_start)?;

    Ok(BuiltCodeView {
        debug_t: type_writer.bytes,
        debug_s,
        debug_s_relocs,
    })
}

struct CvTypeStream {
    bytes: Vec<u8>,
    next_ti: u32,
}

impl CvTypeStream {
    fn new() -> Self {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&CV_SIGNATURE_C13.to_le_bytes());
        Self {
            bytes,
            next_ti: CV_FIRST_NONPRIM_TI,
        }
    }

    fn emit_record(&mut self, leaf: u16, f: impl FnOnce(&mut Vec<u8>)) -> Result<u32, ObjectError> {
        let ti = self.next_ti;
        self.next_ti = self
            .next_ti
            .checked_add(1)
            .ok_or_else(|| ObjectError::EmitError("CodeView type index overflow".into()))?;

        let len_pos = self.bytes.len();
        self.bytes.extend_from_slice(&0u16.to_le_bytes());
        self.bytes.extend_from_slice(&leaf.to_le_bytes());
        f(&mut self.bytes);

        // Pad total record (2-byte len + body) to 4-byte boundary using LF_PAD bytes.
        let total = self.bytes.len() - len_pos;
        let rem = total & 3;
        if rem != 0 {
            let pad = 4 - rem;
            for p in (1..=pad).rev() {
                self.bytes.push(0xf0 + p as u8);
            }
        }
        let raw_body_len = self.bytes.len() - len_pos - 2;
        let body_len = u16::try_from(raw_body_len).map_err(|_| {
            ObjectError::EmitError(format!(
                "CodeView type record (leaf 0x{leaf:04x}) length {raw_body_len} exceeds u16::MAX"
            ))
        })?;
        self.bytes[len_pos..len_pos + 2].copy_from_slice(&body_len.to_le_bytes());
        Ok(ti)
    }

    fn emit_pointer(&mut self, pointee_ti: u32, is_ref: bool) -> Result<u32, ObjectError> {
        // Attributes: PointerKind::Near64 (0x0c) | PointerMode (0=ptr, 1=lvalue ref) << 5 | size=8 << 13.
        let mode: u32 = if is_ref { 1 } else { 0 };
        let attrs: u32 = 0x0c | (mode << 5) | (8 << 13);
        self.emit_record(LF_POINTER, |buf| {
            buf.extend_from_slice(&pointee_ti.to_le_bytes());
            buf.extend_from_slice(&attrs.to_le_bytes());
        })
    }

    fn emit_arglist(&mut self, args: &[u32]) -> Result<u32, ObjectError> {
        let count = checked_u32(args.len(), "CodeView LF_ARGLIST count")?;
        self.emit_record(LF_ARGLIST, |buf| {
            buf.extend_from_slice(&count.to_le_bytes());
            for &ti in args {
                buf.extend_from_slice(&ti.to_le_bytes());
            }
        })
    }

    fn emit_procedure(
        &mut self,
        ret_ti: u32,
        arglist_ti: u32,
        param_count: u16,
    ) -> Result<u32, ObjectError> {
        self.emit_record(LF_PROCEDURE, |buf| {
            buf.extend_from_slice(&ret_ti.to_le_bytes());
            buf.push(0); // NearC calling convention
            buf.push(0); // func_attr
            buf.extend_from_slice(&param_count.to_le_bytes());
            buf.extend_from_slice(&arglist_ti.to_le_bytes());
        })
    }

    fn emit_func_id(&mut self, proc_ti: u32, name: &str) -> Result<u32, ObjectError> {
        self.emit_record(LF_FUNC_ID, |buf| {
            buf.extend_from_slice(&0u32.to_le_bytes()); // scope = global
            buf.extend_from_slice(&proc_ti.to_le_bytes());
            buf.extend_from_slice(name.as_bytes());
            buf.push(0);
        })
    }

    fn emit_array(&mut self, elem_ti: u32, byte_len: u64) -> Result<u32, ObjectError> {
        self.emit_record(LF_ARRAY, |buf| {
            buf.extend_from_slice(&elem_ti.to_le_bytes());
            buf.extend_from_slice(&T_UINT8.to_le_bytes()); // index type
            encode_cv_numeric(buf, byte_len);
            buf.push(0); // unnamed
        })
    }

    fn emit_struct(
        &mut self,
        name: &str,
        byte_size: u32,
        members: &[(&str, u32, u32)],
    ) -> Result<u32, ObjectError> {
        let member_count = u16::try_from(members.len()).map_err(|_| {
            ObjectError::EmitError(format!(
                "CodeView struct {name:?} member count {} exceeds u16::MAX",
                members.len()
            ))
        })?;
        let fieldlist_ti = self.emit_record(LF_FIELDLIST, |buf| {
            for &(m_name, m_ti, m_off) in members {
                buf.extend_from_slice(&LF_MEMBER.to_le_bytes());
                buf.extend_from_slice(&0x0003u16.to_le_bytes()); // public access
                buf.extend_from_slice(&m_ti.to_le_bytes());
                encode_cv_numeric(buf, u64::from(m_off));
                buf.extend_from_slice(m_name.as_bytes());
                buf.push(0);
                align_fieldlist_entry(buf);
            }
        })?;
        self.emit_record(LF_STRUCTURE, |buf| {
            buf.extend_from_slice(&member_count.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes()); // properties
            buf.extend_from_slice(&fieldlist_ti.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes()); // derived
            buf.extend_from_slice(&0u32.to_le_bytes()); // vshape
            encode_cv_numeric(buf, u64::from(byte_size));
            buf.extend_from_slice(name.as_bytes());
            buf.push(0);
        })
    }

    fn emit_enum(
        &mut self,
        name: &str,
        byte_size: u32,
        variants: &[(&str, i64)],
    ) -> Result<u32, ObjectError> {
        let variant_count = u16::try_from(variants.len()).map_err(|_| {
            ObjectError::EmitError(format!(
                "CodeView enum {name:?} variant count {} exceeds u16::MAX",
                variants.len()
            ))
        })?;
        let underlying_ti = map_primitive_ti(byte_size, DebugBaseEncoding::Signed);
        let fieldlist_ti = self.emit_record(LF_FIELDLIST, |buf| {
            for &(v_name, v_val) in variants {
                buf.extend_from_slice(&LF_ENUMERATE.to_le_bytes());
                buf.extend_from_slice(&0x0003u16.to_le_bytes()); // public
                encode_cv_signed_numeric(buf, v_val);
                buf.extend_from_slice(v_name.as_bytes());
                buf.push(0);
                align_fieldlist_entry(buf);
            }
        })?;
        self.emit_record(LF_ENUM, |buf| {
            buf.extend_from_slice(&variant_count.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes()); // properties
            buf.extend_from_slice(&underlying_ti.to_le_bytes());
            buf.extend_from_slice(&fieldlist_ti.to_le_bytes());
            buf.extend_from_slice(name.as_bytes());
            buf.push(0);
        })
    }
}

fn align_fieldlist_entry(buf: &mut Vec<u8>) {
    let rem = buf.len() & 3;
    if rem != 0 {
        let pad = 4 - rem;
        for p in (1..=pad).rev() {
            buf.push(0xf0 + p as u8);
        }
    }
}

fn encode_cv_numeric(buf: &mut Vec<u8>, value: u64) {
    if value < 0x8000 {
        buf.extend_from_slice(&(value as u16).to_le_bytes());
    } else if value <= u64::from(u32::MAX) {
        buf.extend_from_slice(&0x8004u16.to_le_bytes()); // LF_ULONG
        buf.extend_from_slice(&(value as u32).to_le_bytes());
    } else {
        buf.extend_from_slice(&0x800au16.to_le_bytes()); // LF_UQUADWORD
        buf.extend_from_slice(&value.to_le_bytes());
    }
}

fn encode_cv_signed_numeric(buf: &mut Vec<u8>, value: i64) {
    if value >= 0 {
        encode_cv_numeric(buf, value as u64);
    } else if let Ok(v) = i8::try_from(value) {
        buf.extend_from_slice(&0x8000u16.to_le_bytes()); // LF_CHAR
        buf.push(v as u8);
    } else if let Ok(v) = i16::try_from(value) {
        buf.extend_from_slice(&0x8001u16.to_le_bytes()); // LF_SHORT
        buf.extend_from_slice(&v.to_le_bytes());
    } else if let Ok(v) = i32::try_from(value) {
        buf.extend_from_slice(&0x8003u16.to_le_bytes()); // LF_LONG
        buf.extend_from_slice(&v.to_le_bytes());
    } else {
        buf.extend_from_slice(&0x8009u16.to_le_bytes()); // LF_QUADWORD
        buf.extend_from_slice(&value.to_le_bytes());
    }
}

fn checked_u32(val: usize, context: &str) -> Result<u32, ObjectError> {
    u32::try_from(val).map_err(|_| {
        ObjectError::EmitError(format!("{context} ({val}) exceeds u32::MAX"))
    })
}

fn map_primitive_ti(byte_size: u32, enc: DebugBaseEncoding) -> u32 {
    match (enc, byte_size) {
        (DebugBaseEncoding::Boolean, _) => T_BOOL08,
        (DebugBaseEncoding::Char, 1) => T_CHAR,
        (DebugBaseEncoding::Utf, 4) => T_UINT4,
        (DebugBaseEncoding::Float, 4) => T_REAL32,
        (DebugBaseEncoding::Float, 8) => T_REAL64,
        (DebugBaseEncoding::Signed, 1) => T_INT1,
        (DebugBaseEncoding::Signed, 2) => T_INT2,
        (DebugBaseEncoding::Signed, 4) => T_INT4,
        (DebugBaseEncoding::Signed, 8) => T_INT8,
        (DebugBaseEncoding::Unsigned, 1) => T_UINT1,
        (DebugBaseEncoding::Unsigned, 2) => T_UINT2,
        (DebugBaseEncoding::Unsigned, 4) => T_UINT4,
        (DebugBaseEncoding::Unsigned, 8) => T_UINT8,
        _ => T_VOID,
    }
}

fn try_emit_compound_type(
    stream: &mut CvTypeStream,
    ty: &DebugType,
    map: &FxHashMap<DebugTypeId, u32>,
    size_map: &FxHashMap<DebugTypeId, u64>,
) -> Result<Option<(u32, u64)>, ObjectError> {
    match ty {
        DebugType::Primitive { .. } => Ok(None),
        DebugType::Pointer { pointee, .. } => match pointee {
            None => Ok(Some((T_64PVOID, 8))),
            Some(p) => {
                let Some(&p_ti) = map.get(p) else {
                    return Ok(None);
                };
                Ok(Some((stream.emit_pointer(p_ti, false)?, 8)))
            }
        },
        DebugType::Reference { referent, .. } => {
            let Some(&r_ti) = map.get(referent) else {
                return Ok(None);
            };
            Ok(Some((stream.emit_pointer(r_ti, true)?, 8)))
        }
        DebugType::Slice { name, elem, .. } => {
            let Some(&e_ti) = map.get(elem) else {
                return Ok(None);
            };
            let ptr_ti = stream.emit_pointer(e_ti, false)?;
            let slice_ti =
                stream.emit_struct(name, 16, &[("data_ptr", ptr_ti, 0), ("length", T_UINT8, 8)])?;
            Ok(Some((slice_ti, 16)))
        }
        DebugType::Array { elem, count, .. } => {
            let (Some(&e_ti), Some(&elem_byte_size)) = (map.get(elem), size_map.get(elem)) else {
                return Ok(None);
            };
            let total_byte_len = count.checked_mul(elem_byte_size).ok_or_else(|| {
                ObjectError::EmitError(format!(
                    "CodeView LF_ARRAY total byte length overflow: count={count} * elem_byte_size={elem_byte_size}"
                ))
            })?;
            Ok(Some((
                stream.emit_array(e_ti, total_byte_len)?,
                total_byte_len,
            )))
        }
        DebugType::Struct {
            name,
            byte_size,
            members,
            ..
        } => {
            let mut resolved = Vec::with_capacity(members.len());
            for m in members {
                let Some(&m_ti) = map.get(&m.type_id) else {
                    return Ok(None);
                };
                resolved.push((m.name.as_str(), m_ti, m.byte_offset));
            }
            Ok(Some((
                stream.emit_struct(name, *byte_size, &resolved)?,
                u64::from(*byte_size),
            )))
        }
        DebugType::Enum {
            name,
            byte_size,
            variants,
            ..
        } => {
            let v: Vec<(&str, i64)> = variants.iter().map(|x| (x.name.as_str(), x.value)).collect();
            Ok(Some((
                stream.emit_enum(name, *byte_size, &v)?,
                u64::from(*byte_size),
            )))
        }
        DebugType::Function {
            return_type,
            params,
            ..
        } => {
            let ret_ti = match return_type {
                None => T_VOID,
                Some(r) => {
                    let Some(&ti) = map.get(r) else {
                        return Ok(None);
                    };
                    ti
                }
            };
            let mut p_tis = Vec::with_capacity(params.len());
            for p in params {
                let Some(&ti) = map.get(p) else {
                    return Ok(None);
                };
                p_tis.push(ti);
            }
            let param_count = u16::try_from(p_tis.len()).map_err(|_| {
                ObjectError::EmitError(format!(
                    "CodeView function type parameter count {} exceeds u16::MAX",
                    p_tis.len()
                ))
            })?;
            let arg_ti = stream.emit_arglist(&p_tis)?;
            Ok(Some((
                stream.emit_procedure(ret_ti, arg_ti, param_count)?,
                0,
            )))
        }
    }
}

fn append_cstr(table: &mut Vec<u8>, s: &str) -> Result<u32, ObjectError> {
    let off = checked_u32(table.len(), "CodeView DEBUG_S_STRINGTABLE offset")?;
    table.extend_from_slice(s.as_bytes());
    table.push(0);
    Ok(off)
}

fn write_file_chksm(out: &mut Vec<u8>, str_off: u32, md5: Option<[u8; 16]>) {
    out.extend_from_slice(&str_off.to_le_bytes());
    match md5 {
        Some(hash) => {
            out.push(16);
            out.push(CHKSUM_TYPE_MD5);
            out.extend_from_slice(&hash);
        }
        None => {
            out.push(0);
            out.push(CHKSUM_TYPE_NONE);
        }
    }
    let rem = out.len() & 3;
    if rem != 0 {
        out.resize(out.len() + (4 - rem), 0);
    }
}

fn begin_subsection(out: &mut Vec<u8>, kind: u32) -> usize {
    out.extend_from_slice(&kind.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // length patched in finish_subsection
    out.len()
}

fn finish_subsection(out: &mut Vec<u8>, body_start: usize) -> Result<(), ObjectError> {
    let body_len = checked_u32(out.len() - body_start, "CodeView subsection length")?;
    out[body_start - 4..body_start].copy_from_slice(&body_len.to_le_bytes());
    let rem = out.len() & 3;
    if rem != 0 {
        out.resize(out.len() + (4 - rem), 0);
    }
    Ok(())
}

fn emit_sym_record(
    out: &mut Vec<u8>,
    kind: u16,
    f: impl FnOnce(&mut Vec<u8>),
) -> Result<(), ObjectError> {
    let len_pos = out.len();
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&kind.to_le_bytes());
    f(out);
    let rem = (out.len() - len_pos) & 3;
    if rem != 0 {
        out.resize(out.len() + (4 - rem), 0);
    }
    let raw_body_len = out.len() - len_pos - 2;
    let body_len = u16::try_from(raw_body_len).map_err(|_| {
        ObjectError::EmitError(format!(
            "CodeView symbol record (kind 0x{kind:04x}) length {raw_body_len} exceeds u16::MAX"
        ))
    })?;
    out[len_pos..len_pos + 2].copy_from_slice(&body_len.to_le_bytes());
    Ok(())
}

fn emit_sym_record_with_relocs(
    out: &mut Vec<u8>,
    kind: u16,
    f: impl FnOnce(&mut Vec<u8>, usize) -> Result<(), ObjectError>,
) -> Result<(), ObjectError> {
    let len_pos = out.len();
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&kind.to_le_bytes());
    let body_start = out.len();
    let mut tmp = Vec::new();
    f(&mut tmp, body_start)?;
    out.extend_from_slice(&tmp);
    let rem = (out.len() - len_pos) & 3;
    if rem != 0 {
        out.resize(out.len() + (4 - rem), 0);
    }
    let raw_body_len = out.len() - len_pos - 2;
    let body_len = u16::try_from(raw_body_len).map_err(|_| {
        ObjectError::EmitError(format!(
            "CodeView symbol record (kind 0x{kind:04x}) length {raw_body_len} exceeds u16::MAX"
        ))
    })?;
    out[len_pos..len_pos + 2].copy_from_slice(&body_len.to_le_bytes());
    Ok(())
}

fn push_cv_addr_range(
    buf: &mut Vec<u8>,
    base_off: usize,
    symbol: ObjSymbolId,
    scope_start: u32,
    range_len: u16,
    relocs: &mut Vec<CvReloc>,
) -> Result<(), ObjectError> {
    let secrel_off = checked_u32(base_off + buf.len(), "CodeView DEFRANGE secrel offset")?;
    buf.extend_from_slice(&0u32.to_le_bytes());
    relocs.push(CvReloc {
        offset: secrel_off,
        symbol,
        kind: CvRelocKind::SecRel,
        addend: i64::from(scope_start),
    });
    let sec_off = checked_u32(base_off + buf.len(), "CodeView DEFRANGE section offset")?;
    buf.extend_from_slice(&0u16.to_le_bytes());
    relocs.push(CvReloc {
        offset: sec_off,
        symbol,
        kind: CvRelocKind::Section,
        addend: 0,
    });
    buf.extend_from_slice(&range_len.to_le_bytes());
    Ok(())
}
