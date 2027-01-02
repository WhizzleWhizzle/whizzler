//! Direct, zero-`SipHash` Mach-O 64-bit relocatable object writer (`aarch64` & `x86_64`).
//!
//! Replaces `object::write::Object` for Mach-O emission, eliminating cryptographic
//! `SipHash-1-3` symbol-map hashing, per-symbol `Vec<u8>` name clones, double-buffered
//! section/relocation vectors, and `StringTable` multi-key quicksort suffix-merging.

use std::cmp::Reverse;

use object::macho;
use wz_target::Arch;

use crate::model::{ObjSymbolId, ObjectError, RelocKind};

const MACH_HEADER_64_SIZE: usize = 32;
const SEGMENT_COMMAND_64_SIZE: usize = 72;
const SECTION_64_SIZE: usize = 80;
const BUILD_VERSION_COMMAND_SIZE: usize = 24;
const SYMTAB_COMMAND_SIZE: usize = 24;
const DYSYMTAB_COMMAND_SIZE: usize = 80;
const RELOCATION_INFO_SIZE: usize = 8;
const NLIST_64_SIZE: usize = 16;
const POINTER_ALIGN: usize = 8;

/// Dense handle to a section inside [`MachoWriter`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(crate) struct MachoSectionId(pub usize);

/// Dense handle to a symbol inside [`MachoWriter`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(crate) struct MachoSymbolId(pub usize);

/// Well-known standard Mach-O sections allocated lazily on first use.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(usize)]
pub(crate) enum StdSection {
    Text = 0,
    TextCold = 1,
    Literal4 = 2,
    Literal8 = 3,
    Literal16 = 4,
    CString = 5,
    Rodata = 6,
    DataRelRo = 7,
    Data = 8,
    Bss = 9,
    Common = 10,
    TlsData = 11,
    TlsBss = 12,
    TlsVariables = 13,
    ModInitFunc = 14,
    ModTermFunc = 15,
}

impl StdSection {
    const COUNT: usize = 16;

    const fn spec(self) -> (&'static [u8], &'static [u8], u32, bool) {
        match self {
            Self::Text => (
                b"__TEXT",
                b"__text",
                macho::S_ATTR_PURE_INSTRUCTIONS | macho::S_ATTR_SOME_INSTRUCTIONS,
                false,
            ),
            Self::TextCold => (
                b"__TEXT",
                b"__text_cold",
                macho::S_ATTR_PURE_INSTRUCTIONS | macho::S_ATTR_SOME_INSTRUCTIONS,
                false,
            ),
            Self::Literal4 => (b"__TEXT", b"__literal4", macho::S_4BYTE_LITERALS, false),
            Self::Literal8 => (b"__TEXT", b"__literal8", macho::S_8BYTE_LITERALS, false),
            Self::Literal16 => (b"__TEXT", b"__literal16", macho::S_16BYTE_LITERALS, false),
            Self::CString => (b"__TEXT", b"__cstring", macho::S_CSTRING_LITERALS, false),
            Self::Rodata => (b"__TEXT", b"__const", macho::S_REGULAR, false),
            Self::DataRelRo => (b"__DATA", b"__const", macho::S_REGULAR, false),
            Self::Data => (b"__DATA", b"__data", macho::S_REGULAR, false),
            Self::Bss => (b"__DATA", b"__bss", macho::S_ZEROFILL, true),
            Self::Common => (b"__DATA", b"__common", macho::S_ZEROFILL, true),
            Self::TlsData => (
                b"__DATA",
                b"__thread_data",
                macho::S_THREAD_LOCAL_REGULAR,
                false,
            ),
            Self::TlsBss => (
                b"__DATA",
                b"__thread_bss",
                macho::S_THREAD_LOCAL_ZEROFILL,
                true,
            ),
            Self::TlsVariables => (
                b"__DATA",
                b"__thread_vars",
                macho::S_THREAD_LOCAL_VARIABLES,
                false,
            ),
            Self::ModInitFunc => (
                b"__DATA",
                b"__mod_init_func",
                macho::S_MOD_INIT_FUNC_POINTERS,
                false,
            ),
            Self::ModTermFunc => (
                b"__DATA",
                b"__mod_term_func",
                macho::S_MOD_TERM_FUNC_POINTERS,
                false,
            ),
        }
    }
}

/// Prefix applied when appending a symbol's name directly into the flat string table.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum NamePrefix {
    None,
    Underscore,
    LocalL,
}

/// Scope controlling `N_EXT` / `N_PEXT` bits and `LC_DYSYMTAB` bucket placement.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum MachoSymScope {
    Local,
    PrivateExtern,
    Extern,
}

/// Target of a Mach-O relocation (`r_extern = 1` for symbol, `r_extern = 0` for section).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum MachoRelocTarget {
    Symbol(MachoSymbolId),
    Section(MachoSectionId),
}

/// Decoded Mach-O relocation descriptor produced by [`map_macho_reloc`] or unwind/DWARF emitters.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct MachoRelocSpec {
    pub r_type: u8,
    pub r_pcrel: bool,
    pub r_length: u8,
    /// Implicit addend to write into section bytes (when `!explicit_addend`),
    /// or signed 24-bit addend for `ARM64_RELOC_ADDEND` (when `explicit_addend`).
    pub addend: i64,
    /// `true` for ARM64 relocations (`BRANCH26`, `PAGE21`, `PAGEOFF12`) that carry
    /// non-zero addends in a preceding `ARM64_RELOC_ADDEND` entry rather than in-place bytes.
    pub explicit_addend: bool,
    /// `true` for `ARM64_RELOC_SUBTRACTOR` / `X86_64_RELOC_SUBTRACTOR` so sorting places
    /// `SUBTRACTOR` immediately before its paired `UNSIGNED` at equal offset.
    pub is_subtractor: bool,
}

#[derive(Copy, Clone)]
struct StoredReloc {
    offset: u64,
    target: MachoRelocTarget,
    r_type: u8,
    r_pcrel: bool,
    r_length: u8,
    explicit_addend: i32,
    is_subtractor: bool,
}

struct MachoSection {
    segname: [u8; 16],
    sectname: [u8; 16],
    flags: u32,
    is_zerofill: bool,
    align: u64,
    size: u64,
    data: Vec<u8>,
    relocs: Vec<StoredReloc>,
}

impl MachoSection {
    fn new(
        seg: &[u8],
        sect: &[u8],
        flags: u32,
        is_zerofill: bool,
    ) -> Result<Self, ObjectError> {
        let mut segname = [0u8; 16];
        let mut sectname = [0u8; 16];
        if seg.len() > 16 {
            return Err(ObjectError::EmitError(format!(
                "Mach-O segment name {:?} exceeds 16 bytes",
                String::from_utf8_lossy(seg)
            )));
        }
        if sect.len() > 16 {
            return Err(ObjectError::EmitError(format!(
                "Mach-O section name {:?} exceeds 16 bytes",
                String::from_utf8_lossy(sect)
            )));
        }
        segname[..seg.len()].copy_from_slice(seg);
        sectname[..sect.len()].copy_from_slice(sect);
        Ok(Self {
            segname,
            sectname,
            flags,
            is_zerofill,
            align: 1,
            size: 0,
            data: Vec::new(),
            relocs: Vec::new(),
        })
    }

    fn append_bytes(&mut self, bytes: &[u8], align: u64) -> Result<u64, ObjectError> {
        if !align.is_power_of_two() {
            return Err(ObjectError::EmitError(format!(
                "Mach-O alignment {align} is not a power of two"
            )));
        }
        if align > self.align {
            self.align = align;
        }
        let align_usize = usize::try_from(align).map_err(|_| {
            ObjectError::EmitError(format!("Mach-O alignment {align} overflows usize"))
        })?;
        let rem = self.data.len() & (align_usize - 1);
        if rem != 0 {
            let pad = align_usize - rem;
            let padded_len = self.data.len().checked_add(pad).ok_or_else(|| {
                ObjectError::EmitError("Mach-O section alignment padding overflow".into())
            })?;
            self.data.resize(padded_len, 0);
        }
        let off = self.data.len() as u64;
        self.data.extend_from_slice(bytes);
        self.size = self.data.len() as u64;
        Ok(off)
    }

    fn append_bss(&mut self, len: u64, align: u64) -> Result<u64, ObjectError> {
        if !align.is_power_of_two() {
            return Err(ObjectError::EmitError(format!(
                "Mach-O BSS alignment {align} is not a power of two"
            )));
        }
        if align > self.align {
            self.align = align;
        }
        let mask = align - 1;
        let aligned_off = if (self.size & mask) != 0 {
            let rounded = self.size.checked_add(mask).ok_or_else(|| {
                ObjectError::EmitError("Mach-O BSS alignment overflow".into())
            })?;
            rounded & !mask
        } else {
            self.size
        };
        self.size = aligned_off
            .checked_add(len)
            .ok_or_else(|| ObjectError::EmitError("Mach-O BSS size overflow".into()))?;
        Ok(aligned_off)
    }
}

struct MachoSymbol {
    strx: u32,
    str_len: u32,
    scope: MachoSymScope,
    is_tls: bool,
    n_desc: u16,
    section: Option<MachoSectionId>,
    offset: u64,
}

/// Direct Mach-O 64-bit relocatable object file builder.
pub(crate) struct MachoWriter {
    arch: Arch,
    platform: u32,
    minos: u32,
    sdk: u32,
    sections: Vec<MachoSection>,
    std_sections: [Option<MachoSectionId>; StdSection::COUNT],
    symbols: Vec<MachoSymbol>,
    /// Flat NUL-terminated string table starting with a single `\0` so `n_strx == 0` is `""`.
    strtab: Vec<u8>,
    tlv_bootstrap: Option<MachoSymbolId>,
}

impl MachoWriter {
    pub(crate) fn new(arch: Arch, platform: Option<u32>, minos: u32, sdk: u32, sym_hint: usize) -> Self {
        let mut strtab = Vec::with_capacity(1 + sym_hint.saturating_mul(48));
        strtab.push(0);
        Self {
            arch,
            platform: platform.unwrap_or(macho::PLATFORM_MACOS),
            minos,
            sdk,
            sections: Vec::with_capacity(16),
            std_sections: [None; StdSection::COUNT],
            symbols: Vec::with_capacity(sym_hint),
            strtab,
            tlv_bootstrap: None,
        }
    }

    pub(crate) fn standard_section(&mut self, std_sec: StdSection) -> MachoSectionId {
        let slot = std_sec as usize;
        if let Some(id) = self.std_sections[slot] {
            return id;
        }
        let (seg, sect, flags, is_zerofill) = std_sec.spec();
        let id = MachoSectionId(self.sections.len());
        self.sections
            .push(MachoSection::new(seg, sect, flags, is_zerofill).expect("valid standard Mach-O section"));
        self.std_sections[slot] = Some(id);
        id
    }

    pub(crate) fn add_section(
        &mut self,
        seg: &[u8],
        sect: &[u8],
        flags: u32,
        is_zerofill: bool,
    ) -> Result<MachoSectionId, ObjectError> {
        let id = MachoSectionId(self.sections.len());
        self.sections
            .push(MachoSection::new(seg, sect, flags, is_zerofill)?);
        Ok(id)
    }

    pub(crate) fn set_section_flags_or(&mut self, sec_id: MachoSectionId, flag_bits: u32) {
        self.sections[sec_id.0].flags |= flag_bits;
    }

    pub(crate) fn section_is_zerofill(&self, sec_id: MachoSectionId) -> bool {
        self.sections[sec_id.0].is_zerofill
    }

    pub(crate) fn append_section_data(
        &mut self,
        sec_id: MachoSectionId,
        bytes: &[u8],
        align: u64,
    ) -> Result<u64, ObjectError> {
        self.sections[sec_id.0].append_bytes(bytes, align)
    }

    /// Adds a symbol with zero per-symbol heap allocations by appending its emitted
    /// name directly into the flat string table.
    pub(crate) fn add_symbol(
        &mut self,
        prefix: NamePrefix,
        raw: &str,
        scope: MachoSymScope,
        is_tls: bool,
        n_desc: u16,
    ) -> Result<MachoSymbolId, ObjectError> {
        let (strx, str_len) = if raw.is_empty() && prefix == NamePrefix::None {
            (0, 0)
        } else {
            let start = self.strtab.len();
            match prefix {
                NamePrefix::None => {}
                NamePrefix::Underscore => self.strtab.push(b'_'),
                NamePrefix::LocalL => self.strtab.extend_from_slice(b"l_"),
            }
            self.strtab.extend_from_slice(raw.as_bytes());
            let len = self.strtab.len() - start;
            self.strtab.push(0);
            let strx = u32::try_from(start)
                .map_err(|_| ObjectError::EmitError("Mach-O string table exceeds u32::MAX".into()))?;
            let str_len = u32::try_from(len)
                .map_err(|_| ObjectError::EmitError("Mach-O symbol name exceeds u32::MAX".into()))?;
            (strx, str_len)
        };
        let id = MachoSymbolId(self.symbols.len());
        self.symbols.push(MachoSymbol {
            strx,
            str_len,
            scope,
            is_tls,
            n_desc,
            section: None,
            offset: 0,
        });
        Ok(id)
    }

    /// Appends `data` to `sec_id` (ensuring at least 1 byte under `MH_SUBSECTIONS_VIA_SYMBOLS`)
    /// and binds `sym_id` to it (or creates a `__DATA,__thread_vars` TLV descriptor if `sym_id`
    /// is a TLS symbol). Returns `(section_offset, effective_size)`.
    pub(crate) fn add_symbol_data(
        &mut self,
        sym_id: MachoSymbolId,
        sec_id: MachoSectionId,
        data: &[u8],
        align: u64,
    ) -> Result<(u64, u64), ObjectError> {
        let effective = if data.is_empty() { &[0u8][..] } else { data };
        let offset = self.sections[sec_id.0].append_bytes(effective, align)?;
        self.set_symbol_data(sym_id, sec_id, offset)?;
        Ok((offset, effective.len() as u64))
    }

    /// Reserves `size` zero-initialized bytes in `sec_id` (at least 1 byte under
    /// `MH_SUBSECTIONS_VIA_SYMBOLS`) and binds `sym_id` to it (or creates a TLV descriptor
    /// if `sym_id` is a TLS symbol). Returns `(section_offset, effective_size)`.
    pub(crate) fn add_symbol_bss(
        &mut self,
        sym_id: MachoSymbolId,
        sec_id: MachoSectionId,
        size: u64,
        align: u64,
    ) -> Result<(u64, u64), ObjectError> {
        let effective = if size == 0 { 1 } else { size };
        let offset = self.sections[sec_id.0].append_bss(effective, align)?;
        self.set_symbol_data(sym_id, sec_id, offset)?;
        Ok((offset, effective))
    }

    /// Binds `sym_id` to `(sec_id, offset)`, emitting a 24-byte `__DATA,__thread_vars`
    /// descriptor and local `<sym>$tlv$init` initializer symbol if `sym_id` is a TLS symbol.
    pub(crate) fn set_symbol_data(
        &mut self,
        sym_id: MachoSymbolId,
        sec_id: MachoSectionId,
        offset: u64,
    ) -> Result<(), ObjectError> {
        if self.symbols[sym_id.0].is_tls {
            let init_sym = self.add_thread_var(sym_id)?;
            self.symbols[init_sym.0].section = Some(sec_id);
            self.symbols[init_sym.0].offset = offset;
        } else {
            self.symbols[sym_id.0].section = Some(sec_id);
            self.symbols[sym_id.0].offset = offset;
        }
        Ok(())
    }

    /// Marks `sym_id` with `N_ALT_ENTRY` so ld64 keeps it attached to its preceding atom.
    pub(crate) fn set_symbol_alt_entry(&mut self, sym_id: MachoSymbolId) {
        self.symbols[sym_id.0].n_desc |= macho::N_ALT_ENTRY;
    }

    fn tlv_bootstrap_symbol(&mut self) -> Result<MachoSymbolId, ObjectError> {
        if let Some(id) = self.tlv_bootstrap {
            return Ok(id);
        }
        // In Mach-O (with leading `_` C mangling), `_tlv_bootstrap` from `libdyld` is `__tlv_bootstrap`.
        let id = self.add_symbol(
            NamePrefix::None,
            "__tlv_bootstrap",
            MachoSymScope::Extern,
            false,
            0,
        )?;
        self.tlv_bootstrap = Some(id);
        Ok(id)
    }

    /// Creates a 24-byte `__DATA,__thread_vars` descriptor for `sym_id`:
    /// - `[0..8]`: `UNSIGNED` 64-bit reloc to undefined `__tlv_bootstrap`
    /// - `[8..16]`: `0` (runtime key slot)
    /// - `[16..24]`: `UNSIGNED` 64-bit reloc to local `<sym>$tlv$init`
    ///
    /// Updates `sym_id` to point to the descriptor and returns `<sym>$tlv$init`.
    fn add_thread_var(&mut self, sym_id: MachoSymbolId) -> Result<MachoSymbolId, ObjectError> {
        let orig_strx = self.symbols[sym_id.0].strx as usize;
        let orig_len = self.symbols[sym_id.0].str_len as usize;
        let init_start = self.strtab.len();
        self.strtab.extend_from_within(orig_strx..orig_strx + orig_len);
        self.strtab.extend_from_slice(b"$tlv$init");
        let init_len = self.strtab.len() - init_start;
        self.strtab.push(0);

        let init_strx = u32::try_from(init_start)
            .map_err(|_| ObjectError::EmitError("Mach-O string table exceeds u32::MAX".into()))?;
        let init_str_len = u32::try_from(init_len)
            .map_err(|_| ObjectError::EmitError("Mach-O symbol name exceeds u32::MAX".into()))?;

        let init_sym_id = MachoSymbolId(self.symbols.len());
        self.symbols.push(MachoSymbol {
            strx: init_strx,
            str_len: init_str_len,
            scope: MachoSymScope::Local,
            is_tls: false,
            n_desc: 0,
            section: None,
            offset: 0,
        });

        let tlv_sec = self.standard_section(StdSection::TlsVariables);
        let tlv_offset = self.sections[tlv_sec.0].append_bytes(&[0u8; 24], 8)?;
        let tlv_bootstrap = self.tlv_bootstrap_symbol()?;
        let unsigned64 = macho_unsigned64(self.arch, 0);

        self.add_relocation(
            tlv_sec,
            tlv_offset,
            MachoRelocTarget::Symbol(tlv_bootstrap),
            unsigned64,
        )?;
        self.add_relocation(
            tlv_sec,
            tlv_offset + 16,
            MachoRelocTarget::Symbol(init_sym_id),
            unsigned64,
        )?;

        self.symbols[sym_id.0].section = Some(tlv_sec);
        self.symbols[sym_id.0].offset = tlv_offset;
        Ok(init_sym_id)
    }

    /// Attaches a relocation to `sec_id`, writing any non-zero implicit addend directly
    /// into the section payload bytes and validating ARM64 explicit 24-bit addends.
    pub(crate) fn add_relocation(
        &mut self,
        sec_id: MachoSectionId,
        offset: u64,
        target: MachoRelocTarget,
        spec: MachoRelocSpec,
    ) -> Result<(), ObjectError> {
        let explicit_addend = if spec.explicit_addend {
            const MIN_ADDEND: i64 = -(1 << 23);
            const MAX_ADDEND: i64 = (1 << 23) - 1;
            if spec.addend < MIN_ADDEND || spec.addend > MAX_ADDEND {
                return Err(ObjectError::EmitError(format!(
                    "ARM64_RELOC_ADDEND addend {} out of signed 24-bit range",
                    spec.addend
                )));
            }
            spec.addend as i32
        } else {
            if spec.addend != 0 {
                let sec = &mut self.sections[sec_id.0];
                let data_len = sec.data.len();
                let off = usize::try_from(offset).map_err(|_| {
                    ObjectError::EmitError(format!("Mach-O relocation offset {offset} overflows usize"))
                })?;
                match spec.r_length {
                    2 => {
                        let end = off.checked_add(4).ok_or_else(|| {
                            ObjectError::EmitError("Mach-O 32-bit relocation offset overflow".into())
                        })?;
                        let slot = sec.data.get_mut(off..end).ok_or_else(|| {
                            ObjectError::EmitError(format!(
                                "invalid Mach-O relocation offset {offset}+4 (max {data_len})"
                            ))
                        })?;
                        slot.copy_from_slice(&(spec.addend as u32).to_le_bytes());
                    }
                    3 => {
                        let end = off.checked_add(8).ok_or_else(|| {
                            ObjectError::EmitError("Mach-O 64-bit relocation offset overflow".into())
                        })?;
                        let slot = sec.data.get_mut(off..end).ok_or_else(|| {
                            ObjectError::EmitError(format!(
                                "invalid Mach-O relocation offset {offset}+8 (max {data_len})"
                            ))
                        })?;
                        slot.copy_from_slice(&(spec.addend as u64).to_le_bytes());
                    }
                    other => {
                        return Err(ObjectError::EmitError(format!(
                            "unsupported Mach-O implicit addend r_length {other}"
                        )));
                    }
                }
            }
            0
        };

        self.sections[sec_id.0].relocs.push(StoredReloc {
            offset,
            target,
            r_type: spec.r_type,
            r_pcrel: spec.r_pcrel,
            r_length: spec.r_length,
            explicit_addend,
            is_subtractor: spec.is_subtractor,
        });
        Ok(())
    }

    /// Finalizes layout and serializes the complete Mach-O 64-bit relocatable object file
    /// into a contiguous `Vec<u8>`.
    pub(crate) fn write(self) -> Result<Vec<u8>, ObjectError> {
        let mut out = Vec::new();
        self.write_to(&mut out)?;
        Ok(out)
    }

    /// Finalizes layout and streams the complete Mach-O 64-bit relocatable object file
    /// sequentially into `sink` without allocating a contiguous full-object `Vec<u8>`.
    pub(crate) fn write_to<W: std::io::Write>(mut self, sink: W) -> Result<(), ObjectError> {
        if self.sections.len() > usize::from(u8::MAX) {
            return Err(ObjectError::EmitError(format!(
                "Mach-O section count {} exceeds u8::MAX (255)",
                self.sections.len()
            )));
        }

        // 1. Sort relocations per section into descending `r_address` order with
        //    `SUBTRACTOR` immediately preceding `UNSIGNED` at equal offset.
        for sec in &mut self.sections {
            if sec.relocs.len() > 1
                && !sec.relocs.windows(2).all(|w| {
                    (Reverse(w[0].offset), !w[0].is_subtractor)
                        <= (Reverse(w[1].offset), !w[1].is_subtractor)
                })
            {
                sec.relocs
                    .sort_by_key(|r| (Reverse(r.offset), !r.is_subtractor));
            }
        }

        // 2. Partition symbols into (locals, sorted extdefs, sorted undefs) for `LC_DYSYMTAB`.
        let mut local_syms: Vec<usize> = Vec::new();
        let mut extdef_syms: Vec<usize> = Vec::new();
        let mut undef_syms: Vec<usize> = Vec::new();
        for (idx, sym) in self.symbols.iter().enumerate() {
            if sym.section.is_none() {
                undef_syms.push(idx);
            } else if sym.scope == MachoSymScope::Local {
                local_syms.push(idx);
            } else {
                extdef_syms.push(idx);
            }
        }
        let strtab_ref = self.strtab.as_slice();
        let sym_name = |idx: usize| -> &[u8] {
            let s = &self.symbols[idx];
            let start = s.strx as usize;
            &strtab_ref[start..start + s.str_len as usize]
        };
        extdef_syms.sort_by(|&a, &b| sym_name(a).cmp(sym_name(b)));
        undef_syms.sort_by(|&a, &b| sym_name(a).cmp(sym_name(b)));

        let nsyms = local_syms.len() + extdef_syms.len() + undef_syms.len();
        if nsyms > 0x00ff_ffff {
            return Err(ObjectError::EmitError(format!(
                "Mach-O symbol count {nsyms} exceeds 24-bit r_symbolnum limit"
            )));
        }
        let mut sym_output_index: Vec<u32> = vec![0; self.symbols.len()];
        for (out_idx, &orig_idx) in local_syms
            .iter()
            .chain(extdef_syms.iter())
            .chain(undef_syms.iter())
            .enumerate()
        {
            sym_output_index[orig_idx] = out_idx as u32;
        }

        // 3. Compute load command, section, relocation, symtab, and strtab offsets.
        let segment_cmd_len = SEGMENT_COMMAND_64_SIZE + self.sections.len() * SECTION_64_SIZE;
        let sizeofcmds = segment_cmd_len
            + BUILD_VERSION_COMMAND_SIZE
            + SYMTAB_COMMAND_SIZE
            + DYSYMTAB_COMMAND_SIZE;
        let segment_file_offset = MACH_HEADER_64_SIZE + sizeofcmds;

        #[derive(Default, Clone, Copy)]
        struct SecLayout {
            addr: u64,
            file_offset: u32,
            reloff: u32,
            nreloc: u32,
        }
        let mut sec_layouts = vec![SecLayout::default(); self.sections.len()];

        let mut vm_addr: u64 = 0;
        for (idx, sec) in self.sections.iter().enumerate() {
            if !sec.is_zerofill {
                vm_addr = align_u64(vm_addr, sec.align)?;
                sec_layouts[idx].addr = vm_addr;
                let file_off = (segment_file_offset as u64)
                    .checked_add(vm_addr)
                    .ok_or_else(|| ObjectError::EmitError("Mach-O section file offset overflow".into()))?;
                sec_layouts[idx].file_offset = u32::try_from(file_off).map_err(|_| {
                    ObjectError::EmitError("Mach-O section file offset exceeds u32::MAX".into())
                })?;
                vm_addr = vm_addr
                    .checked_add(sec.size)
                    .ok_or_else(|| ObjectError::EmitError("Mach-O segment size overflow".into()))?;
            }
        }
        let segment_file_size = vm_addr;
        let mut file_cursor = segment_file_offset
            .checked_add(usize::try_from(segment_file_size).map_err(|_| {
                ObjectError::EmitError("Mach-O segment file size overflows usize".into())
            })?)
            .ok_or_else(|| ObjectError::EmitError("Mach-O file size overflow".into()))?;

        for (idx, sec) in self.sections.iter().enumerate() {
            if sec.is_zerofill {
                vm_addr = align_u64(vm_addr, sec.align)?;
                sec_layouts[idx].addr = vm_addr;
                vm_addr = vm_addr
                    .checked_add(sec.size)
                    .ok_or_else(|| ObjectError::EmitError("Mach-O vmsize overflow".into()))?;
            }
        }
        let segment_vm_size = vm_addr;

        // Relocation tables (8-byte aligned per section).
        for (idx, sec) in self.sections.iter().enumerate() {
            let count: usize = sec
                .relocs
                .iter()
                .map(|r| 1 + usize::from(r.explicit_addend != 0))
                .sum();
            if count != 0 {
                file_cursor = align_usize(file_cursor, POINTER_ALIGN)?;
                sec_layouts[idx].reloff = u32::try_from(file_cursor).map_err(|_| {
                    ObjectError::EmitError("Mach-O reloff exceeds u32::MAX".into())
                })?;
                sec_layouts[idx].nreloc = u32::try_from(count).map_err(|_| {
                    ObjectError::EmitError("Mach-O nreloc exceeds u32::MAX".into())
                })?;
                file_cursor = file_cursor
                    .checked_add(count * RELOCATION_INFO_SIZE)
                    .ok_or_else(|| ObjectError::EmitError("Mach-O relocations size overflow".into()))?;
            }
        }

        // Symbol table (8-byte aligned).
        file_cursor = align_usize(file_cursor, POINTER_ALIGN)?;
        let symtab_offset = file_cursor;
        let symtab_off_u32 = u32::try_from(symtab_offset)
            .map_err(|_| ObjectError::EmitError("Mach-O symoff exceeds u32::MAX".into()))?;
        file_cursor = file_cursor
            .checked_add(nsyms * NLIST_64_SIZE)
            .ok_or_else(|| ObjectError::EmitError("Mach-O symtab size overflow".into()))?;

        // String table (padded to 8-byte alignment).
        let strtab_offset = file_cursor;
        let strtab_off_u32 = u32::try_from(strtab_offset)
            .map_err(|_| ObjectError::EmitError("Mach-O stroff exceeds u32::MAX".into()))?;
        let aligned_strtab_len = align_usize(self.strtab.len(), POINTER_ALIGN)?;
        self.strtab.resize(aligned_strtab_len, 0);
        let strsize_u32 = u32::try_from(self.strtab.len())
            .map_err(|_| ObjectError::EmitError("Mach-O strsize exceeds u32::MAX".into()))?;
        let total_size = file_cursor
            .checked_add(self.strtab.len())
            .ok_or_else(|| ObjectError::EmitError("Mach-O total file size overflow".into()))?;

        // 4. Stream the complete object file sequentially into `sink`.
        struct CountingSink<W> {
            inner: W,
            pos: usize,
        }
        impl<W: std::io::Write> CountingSink<W> {
            #[inline]
            fn write_all(&mut self, bytes: &[u8]) -> Result<(), ObjectError> {
                self.inner
                    .write_all(bytes)
                    .map_err(|e| ObjectError::EmitError(format!("Mach-O stream write failed: {e}")))?;
                self.pos += bytes.len();
                Ok(())
            }
            #[inline]
            fn push_u8(&mut self, v: u8) -> Result<(), ObjectError> {
                self.write_all(&[v])
            }
            #[inline]
            fn push_u32(&mut self, v: u32) -> Result<(), ObjectError> {
                self.write_all(&v.to_le_bytes())
            }
            #[inline]
            fn push_u64(&mut self, v: u64) -> Result<(), ObjectError> {
                self.write_all(&v.to_le_bytes())
            }
            fn pad_to(&mut self, target: usize) -> Result<(), ObjectError> {
                debug_assert!(target >= self.pos);
                const ZEROS: [u8; 64] = [0u8; 64];
                let mut rem = target.saturating_sub(self.pos);
                while rem > 0 {
                    let n = rem.min(ZEROS.len());
                    self.write_all(&ZEROS[..n])?;
                    rem -= n;
                }
                Ok(())
            }
        }
        let mut out = CountingSink {
            inner: sink,
            pos: 0,
        };

        // 4a. `mach_header_64` (32 bytes).
        let (cputype, cpusubtype) = match self.arch {
            Arch::AArch64 => (macho::CPU_TYPE_ARM64, macho::CPU_SUBTYPE_ARM64_ALL),
            Arch::X86_64 => (macho::CPU_TYPE_X86_64, macho::CPU_SUBTYPE_X86_64_ALL),
            Arch::Wasm32 => {
                return Err(ObjectError::EmitError(
                    "Mach-O emission is unsupported for wasm32".into(),
                ));
            }
        };
        out.push_u32(macho::MH_MAGIC_64)?;
        out.push_u32(cputype)?;
        out.push_u32(cpusubtype)?;
        out.push_u32(macho::MH_OBJECT)?;
        out.push_u32(4)?; // LC_SEGMENT_64 + LC_BUILD_VERSION + LC_SYMTAB + LC_DYSYMTAB
        out.push_u32(sizeofcmds as u32)?;
        out.push_u32(macho::MH_SUBSECTIONS_VIA_SYMBOLS)?;
        out.push_u32(0)?; // reserved
        debug_assert_eq!(out.pos, MACH_HEADER_64_SIZE);

        // 4b. Anonymous `LC_SEGMENT_64` (72 bytes) + `section_64` headers (80 bytes each).
        let prot = macho::VM_PROT_READ | macho::VM_PROT_WRITE | macho::VM_PROT_EXECUTE;
        out.push_u32(macho::LC_SEGMENT_64)?;
        out.push_u32(segment_cmd_len as u32)?;
        out.write_all(&[0u8; 16])?; // segname
        out.push_u64(0)?; // vmaddr
        out.push_u64(segment_vm_size)?;
        out.push_u64(segment_file_offset as u64)?;
        out.push_u64(segment_file_size)?;
        out.push_u32(prot)?; // maxprot
        out.push_u32(prot)?; // initprot
        out.push_u32(self.sections.len() as u32)?;
        out.push_u32(0)?; // flags

        for (idx, sec) in self.sections.iter().enumerate() {
            let lay = sec_layouts[idx];
            out.write_all(&sec.sectname)?;
            out.write_all(&sec.segname)?;
            out.push_u64(lay.addr)?;
            out.push_u64(sec.size)?;
            out.push_u32(lay.file_offset)?;
            out.push_u32(sec.align.trailing_zeros())?;
            out.push_u32(lay.reloff)?;
            out.push_u32(lay.nreloc)?;
            out.push_u32(sec.flags)?;
            out.push_u32(0)?; // reserved1
            out.push_u32(0)?; // reserved2
            out.push_u32(0)?; // reserved3
        }

        // 4c. `LC_BUILD_VERSION` (24 bytes).
        out.push_u32(macho::LC_BUILD_VERSION)?;
        out.push_u32(BUILD_VERSION_COMMAND_SIZE as u32)?;
        out.push_u32(self.platform)?;
        out.push_u32(self.minos)?;
        out.push_u32(self.sdk)?;
        out.push_u32(0)?; // ntools

        // 4d. `LC_SYMTAB` (24 bytes).
        out.push_u32(macho::LC_SYMTAB)?;
        out.push_u32(SYMTAB_COMMAND_SIZE as u32)?;
        out.push_u32(symtab_off_u32)?;
        out.push_u32(nsyms as u32)?;
        out.push_u32(strtab_off_u32)?;
        out.push_u32(strsize_u32)?;

        // 4e. `LC_DYSYMTAB` (80 bytes).
        let nlocal = local_syms.len() as u32;
        let nextdef = extdef_syms.len() as u32;
        let nundef = undef_syms.len() as u32;
        out.push_u32(macho::LC_DYSYMTAB)?;
        out.push_u32(DYSYMTAB_COMMAND_SIZE as u32)?;
        out.push_u32(0)?; // ilocalsym
        out.push_u32(nlocal)?; // nlocalsym
        out.push_u32(nlocal)?; // iextdefsym
        out.push_u32(nextdef)?; // nextdefsym
        out.push_u32(nlocal + nextdef)?; // iundefsym
        out.push_u32(nundef)?; // nundefsym
        out.write_all(&[0u8; 48])?; // zero toc/modtab/extref/indirect/extrel/locrel
        debug_assert_eq!(out.pos, segment_file_offset);

        // 4f. Section payload data (non-zerofill sections).
        for (idx, sec) in self.sections.iter().enumerate() {
            if !sec.is_zerofill {
                out.pad_to(sec_layouts[idx].file_offset as usize)?;
                out.write_all(&sec.data)?;
            }
        }
        debug_assert_eq!(out.pos, segment_file_offset + segment_file_size as usize);

        // 4g. Section relocation tables (`relocation_info`, 8 bytes each).
        for (idx, sec) in self.sections.iter().enumerate() {
            if sec.relocs.is_empty() {
                continue;
            }
            let target_off = sec_layouts[idx].reloff as usize;
            out.pad_to(target_off)?;
            for reloc in &sec.relocs {
                let r_address = u32::try_from(reloc.offset).map_err(|_| {
                    ObjectError::EmitError(format!(
                        "Mach-O relocation offset {} exceeds u32::MAX",
                        reloc.offset
                    ))
                })?;
                if reloc.explicit_addend != 0 {
                    debug_assert_eq!(self.arch, Arch::AArch64);
                    let r_word1 = ((reloc.explicit_addend as u32) & 0x00ff_ffff)
                        | (u32::from(reloc.r_length & 0x3) << 25)
                        | (u32::from(macho::ARM64_RELOC_ADDEND & 0xf) << 28);
                    out.push_u32(r_address)?;
                    out.push_u32(r_word1)?;
                }
                let (r_symbolnum, r_extern) = match reloc.target {
                    MachoRelocTarget::Symbol(sym_id) => (sym_output_index[sym_id.0], true),
                    MachoRelocTarget::Section(target_sec) => ((target_sec.0 + 1) as u32, false),
                };
                let r_word1 = (r_symbolnum & 0x00ff_ffff)
                    | (u32::from(reloc.r_pcrel) << 24)
                    | (u32::from(reloc.r_length & 0x3) << 25)
                    | (u32::from(r_extern) << 27)
                    | (u32::from(reloc.r_type & 0xf) << 28);
                out.push_u32(r_address)?;
                out.push_u32(r_word1)?;
            }
        }

        // 4h. Symbol table (`nlist_64`, 16 bytes each).
        out.pad_to(symtab_offset)?;
        for &orig_idx in local_syms
            .iter()
            .chain(extdef_syms.iter())
            .chain(undef_syms.iter())
        {
            let sym = &self.symbols[orig_idx];
            let (mut n_type, n_sect, n_value) = match sym.section {
                Some(sec_id) => (
                    macho::N_SECT,
                    (sec_id.0 + 1) as u8,
                    sec_layouts[sec_id.0].addr + sym.offset,
                ),
                None => (macho::N_UNDF | macho::N_EXT, 0u8, 0u64),
            };
            match sym.scope {
                MachoSymScope::Local => {}
                MachoSymScope::PrivateExtern => {
                    n_type |= macho::N_EXT | macho::N_PEXT;
                }
                MachoSymScope::Extern => {
                    n_type |= macho::N_EXT;
                }
            }
            out.push_u32(sym.strx)?;
            out.push_u8(n_type)?;
            out.push_u8(n_sect)?;
            out.write_all(&sym.n_desc.to_le_bytes())?;
            out.push_u64(n_value)?;
        }

        // 4i. String table.
        debug_assert_eq!(out.pos, strtab_offset);
        out.write_all(&self.strtab)?;
        debug_assert_eq!(out.pos, total_size);

        Ok(())
    }
}

#[inline]
fn align_u64(val: u64, align: u64) -> Result<u64, ObjectError> {
    let mask = align - 1;
    if (val & mask) == 0 {
        Ok(val)
    } else {
        val.checked_add(mask)
            .map(|v| v & !mask)
            .ok_or_else(|| ObjectError::EmitError("Mach-O 64-bit alignment overflow".into()))
    }
}

#[inline]
fn align_usize(val: usize, align: usize) -> Result<usize, ObjectError> {
    let mask = align - 1;
    if (val & mask) == 0 {
        Ok(val)
    } else {
        val.checked_add(mask)
            .map(|v| v & !mask)
            .ok_or_else(|| ObjectError::EmitError("Mach-O file alignment overflow".into()))
    }
}

/// 32-bit `UNSIGNED` Mach-O relocation descriptor for `arch`.
#[inline]
pub(crate) const fn macho_unsigned32(arch: Arch, addend: i64) -> MachoRelocSpec {
    MachoRelocSpec {
        r_type: match arch {
            Arch::AArch64 => macho::ARM64_RELOC_UNSIGNED,
            Arch::X86_64 => macho::X86_64_RELOC_UNSIGNED,
            Arch::Wasm32 => 0,
        },
        r_pcrel: false,
        r_length: 2,
        addend,
        explicit_addend: false,
        is_subtractor: false,
    }
}

/// 32-bit `SUBTRACTOR` Mach-O relocation descriptor for `arch`.
#[inline]
pub(crate) const fn macho_subtractor32(arch: Arch) -> MachoRelocSpec {
    MachoRelocSpec {
        r_type: match arch {
            Arch::AArch64 => macho::ARM64_RELOC_SUBTRACTOR,
            Arch::X86_64 => macho::X86_64_RELOC_SUBTRACTOR,
            Arch::Wasm32 => 0,
        },
        r_pcrel: false,
        r_length: 2,
        addend: 0,
        explicit_addend: false,
        is_subtractor: true,
    }
}

/// Emits one relocation (or a Mach-O ARM64 32-bit `SUBTRACTOR` + `UNSIGNED` pair for
/// `RelocKind::PcRel32`) onto `sec_id` at `base_off + reloc.offset`.
pub(crate) fn add_macho_symbol_reloc(
    writer: &mut MachoWriter,
    sec_id: MachoSectionId,
    base_off: u64,
    owner: (ObjSymbolId, MachoSymbolId),
    target_sym: MachoSymbolId,
    reloc: &crate::model::Relocation,
) -> Result<(), ObjectError> {
    let arch = writer.arch;
    let (owner_id, owner_sym) = owner;
    let abs_off = base_off
        .checked_add(u64::from(reloc.offset))
        .ok_or_else(|| ObjectError::EmitError("Mach-O relocation offset overflow".into()))?;
    if arch == Arch::AArch64 && reloc.kind == RelocKind::PcRel32 {
        let adj = reloc
            .addend
            .checked_sub(i64::from(reloc.offset))
            .ok_or_else(|| ObjectError::EmitError("Mach-O ARM64 PcRel32 addend underflow".into()))?;
        writer.add_relocation(
            sec_id,
            abs_off,
            MachoRelocTarget::Symbol(owner_sym),
            macho_subtractor32(Arch::AArch64),
        )?;
        return writer.add_relocation(
            sec_id,
            abs_off,
            MachoRelocTarget::Symbol(target_sym),
            macho_unsigned32(Arch::AArch64, adj),
        );
    }
    let spec = map_macho_reloc(owner_id, arch, reloc.kind, reloc.addend)?;
    writer.add_relocation(sec_id, abs_off, MachoRelocTarget::Symbol(target_sym), spec)
}

/// 64-bit `UNSIGNED` Mach-O relocation descriptor for `arch`.
#[inline]
pub(crate) const fn macho_unsigned64(arch: Arch, addend: i64) -> MachoRelocSpec {
    MachoRelocSpec {
        r_type: match arch {
            Arch::AArch64 => macho::ARM64_RELOC_UNSIGNED,
            Arch::X86_64 => macho::X86_64_RELOC_UNSIGNED,
            Arch::Wasm32 => panic!("wasm32 does not emit Mach-O relocations"),
        },
        r_pcrel: false,
        r_length: 3,
        addend,
        explicit_addend: false,
        is_subtractor: false,
    }
}

/// 64-bit `SUBTRACTOR` Mach-O relocation descriptor for `arch`.
#[inline]
pub(crate) const fn macho_subtractor64(arch: Arch) -> MachoRelocSpec {
    MachoRelocSpec {
        r_type: match arch {
            Arch::AArch64 => macho::ARM64_RELOC_SUBTRACTOR,
            Arch::X86_64 => macho::X86_64_RELOC_SUBTRACTOR,
            Arch::Wasm32 => panic!("wasm32 does not emit Mach-O relocations"),
        },
        r_pcrel: false,
        r_length: 3,
        addend: 0,
        explicit_addend: false,
        is_subtractor: true,
    }
}

/// 32-bit PC-relative GOT Mach-O relocation descriptor used by `__eh_frame` and
/// `__gcc_except_tab` (`DW_EH_PE_INDIRECT | DW_EH_PE_PCREL | DW_EH_PE_SDATA4`).
#[inline]
pub(crate) fn macho_unwind_got_pcrel32(arch: Arch, addend: i64) -> MachoRelocSpec {
    match arch {
        Arch::AArch64 => MachoRelocSpec {
            r_type: macho::ARM64_RELOC_POINTER_TO_GOT,
            r_pcrel: true,
            r_length: 2,
            addend: 0,
            explicit_addend: false,
            is_subtractor: false,
        },
        Arch::X86_64 => MachoRelocSpec {
            r_type: macho::X86_64_RELOC_GOT,
            r_pcrel: true,
            r_length: 2,
            // Mach-O x86-64 PC-relative relocations measure from `r_address + 4`, so
            // `DW_EH_PE_PCREL` (relative to `r_address`) requires implicit addend `addend + 4`.
            addend: addend.wrapping_add(4),
            explicit_addend: false,
            is_subtractor: false,
        },
        Arch::Wasm32 => unreachable!("wasm32 does not emit Mach-O unwind relocations"),
    }
}

/// Maps a format-neutral [`RelocKind`] + `addend` into a [`MachoRelocSpec`].
pub(crate) fn map_macho_reloc(
    owner: ObjSymbolId,
    arch: Arch,
    kind: RelocKind,
    addend: i64,
) -> Result<MachoRelocSpec, ObjectError> {
    let check_sub_bias = |bias: i64| -> Result<(), ObjectError> {
        addend.checked_sub(bias).map(|_| ()).ok_or_else(|| {
            ObjectError::InvalidRelocationAddend {
                symbol: owner,
                kind,
                addend,
                reason: format!("addend underflows when subtracting Mach-O PC-relative bias {bias}"),
            }
        })
    };

    let spec = match (arch, kind) {
        // ARM64 Mach-O relocations
        (Arch::AArch64, RelocKind::Subtractor64) => macho_subtractor64(Arch::AArch64),
        (Arch::AArch64, RelocKind::Abs64) => macho_unsigned64(Arch::AArch64, addend),
        (Arch::AArch64, RelocKind::Abs32) => MachoRelocSpec {
            r_type: macho::ARM64_RELOC_UNSIGNED,
            r_pcrel: false,
            r_length: 2,
            addend,
            explicit_addend: false,
            is_subtractor: false,
        },
        (Arch::AArch64, RelocKind::Arm64Branch26 | RelocKind::Arm64Call26) => MachoRelocSpec {
            r_type: macho::ARM64_RELOC_BRANCH26,
            r_pcrel: true,
            r_length: 2,
            addend,
            explicit_addend: true,
            is_subtractor: false,
        },
        (Arch::AArch64, RelocKind::Arm64Page21) => MachoRelocSpec {
            r_type: macho::ARM64_RELOC_PAGE21,
            r_pcrel: true,
            r_length: 2,
            addend,
            explicit_addend: true,
            is_subtractor: false,
        },
        (
            Arch::AArch64,
            RelocKind::Arm64PageOff12
            | RelocKind::Arm64PageOff12LdSt1
            | RelocKind::Arm64PageOff12LdSt2
            | RelocKind::Arm64PageOff12LdSt4
            | RelocKind::Arm64PageOff12LdSt8
            | RelocKind::Arm64PageOff12LdSt16,
        ) => MachoRelocSpec {
            r_type: macho::ARM64_RELOC_PAGEOFF12,
            r_pcrel: false,
            r_length: 2,
            addend,
            explicit_addend: true,
            is_subtractor: false,
        },
        (Arch::AArch64, RelocKind::Arm64GotLoadPage21) => MachoRelocSpec {
            r_type: macho::ARM64_RELOC_GOT_LOAD_PAGE21,
            r_pcrel: true,
            r_length: 2,
            addend: 0,
            explicit_addend: false,
            is_subtractor: false,
        },
        (Arch::AArch64, RelocKind::Arm64GotLoadPageOff12) => MachoRelocSpec {
            r_type: macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12,
            r_pcrel: false,
            r_length: 2,
            addend: 0,
            explicit_addend: false,
            is_subtractor: false,
        },
        (Arch::AArch64, RelocKind::Arm64PointerToGot) => MachoRelocSpec {
            r_type: macho::ARM64_RELOC_POINTER_TO_GOT,
            r_pcrel: true,
            r_length: 2,
            addend: 0,
            explicit_addend: false,
            is_subtractor: false,
        },
        (Arch::AArch64, RelocKind::Arm64TlvpLoadPage21) => MachoRelocSpec {
            r_type: macho::ARM64_RELOC_TLVP_LOAD_PAGE21,
            r_pcrel: true,
            r_length: 2,
            addend: 0,
            explicit_addend: false,
            is_subtractor: false,
        },
        (Arch::AArch64, RelocKind::Arm64TlvpLoadPageOff12) => MachoRelocSpec {
            r_type: macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12,
            r_pcrel: false,
            r_length: 2,
            addend: 0,
            explicit_addend: false,
            is_subtractor: false,
        },

        // x86-64 Mach-O relocations (all implicit addends written directly into section bytes).
        (Arch::X86_64, RelocKind::Subtractor64) => macho_subtractor64(Arch::X86_64),
        (Arch::X86_64, RelocKind::Abs64) => macho_unsigned64(Arch::X86_64, addend),
        (Arch::X86_64, RelocKind::Abs32) => MachoRelocSpec {
            r_type: macho::X86_64_RELOC_UNSIGNED,
            r_pcrel: false,
            r_length: 2,
            addend,
            explicit_addend: false,
            is_subtractor: false,
        },
        (Arch::X86_64, RelocKind::PcRel32) => {
            // Raw `S + A - P` relative to relocation site; Mach-O x86-64 SIGNED measures from
            // `r_address + 4`, so implicit disp32 is `addend + 4` (e.g. `-4` -> `0`).
            let implicit = addend.checked_add(4).ok_or_else(|| {
                ObjectError::InvalidRelocationAddend {
                    symbol: owner,
                    kind,
                    addend,
                    reason: "addend overflows when applying Mach-O x86-64 PcRel32 +4 bias".into(),
                }
            })?;
            MachoRelocSpec {
                r_type: macho::X86_64_RELOC_SIGNED,
                r_pcrel: true,
                r_length: 2,
                addend: implicit,
                explicit_addend: false,
                is_subtractor: false,
            }
        }
        (Arch::X86_64, RelocKind::PcRel32Off1) => {
            check_sub_bias(5)?;
            MachoRelocSpec {
                r_type: macho::X86_64_RELOC_SIGNED_1,
                r_pcrel: true,
                r_length: 2,
                addend,
                explicit_addend: false,
                is_subtractor: false,
            }
        }
        (Arch::X86_64, RelocKind::PcRel32Off2) => {
            check_sub_bias(6)?;
            MachoRelocSpec {
                r_type: macho::X86_64_RELOC_SIGNED_2,
                r_pcrel: true,
                r_length: 2,
                addend,
                explicit_addend: false,
                is_subtractor: false,
            }
        }
        (Arch::X86_64, RelocKind::PcRel32Off4) => {
            check_sub_bias(8)?;
            MachoRelocSpec {
                r_type: macho::X86_64_RELOC_SIGNED_4,
                r_pcrel: true,
                r_length: 2,
                addend,
                explicit_addend: false,
                is_subtractor: false,
            }
        }
        (Arch::X86_64, RelocKind::CallRel32) => {
            check_sub_bias(4)?;
            MachoRelocSpec {
                r_type: macho::X86_64_RELOC_BRANCH,
                r_pcrel: true,
                r_length: 2,
                addend,
                explicit_addend: false,
                is_subtractor: false,
            }
        }
        (Arch::X86_64, RelocKind::GotPcRel32) => {
            check_sub_bias(4)?;
            MachoRelocSpec {
                r_type: macho::X86_64_RELOC_GOT,
                r_pcrel: true,
                r_length: 2,
                addend,
                explicit_addend: false,
                is_subtractor: false,
            }
        }
        (Arch::X86_64, RelocKind::GotLoadPcRel32) => {
            check_sub_bias(4)?;
            MachoRelocSpec {
                r_type: macho::X86_64_RELOC_GOT_LOAD,
                r_pcrel: true,
                r_length: 2,
                addend,
                explicit_addend: false,
                is_subtractor: false,
            }
        }
        (Arch::X86_64, RelocKind::TlsTlvX86) => {
            check_sub_bias(4)?;
            MachoRelocSpec {
                r_type: macho::X86_64_RELOC_TLV,
                r_pcrel: true,
                r_length: 2,
                addend,
                explicit_addend: false,
                is_subtractor: false,
            }
        }

        _ => {
            return Err(ObjectError::EmitError(format!(
                "unsupported Mach-O relocation {kind:?} on {arch}"
            )));
        }
    };
    Ok(spec)
}

#[cfg(test)]
mod tests {
    use object::macho;
    use object::{
        Object as _, ObjectSection as _, ObjectSymbol as _, RelocationFlags, RelocationTarget,
        SectionFlags, SymbolFlags, SymbolScope,
    };
    use wz_target::TargetSpec;

    use crate::model::{
        DataObject, DebugFile, DebugFormat, DebugInfo, DefinedFunction, DwarfVersion, LineEntry,
        Linkage, ObjSymbolId, ObjectModule, ObjectOptions, RelocKind, Relocation, SectionKind,
        SymbolDecl, SymbolKind, Visibility,
    };
    use crate::write_object;

    fn sym(id: u32, name: &str, linkage: Linkage, vis: Visibility, kind: SymbolKind) -> SymbolDecl {
        SymbolDecl {
            id: ObjSymbolId(id),
            name: name.to_owned(),
            linkage,
            visibility: vis,
            kind,
            weak_import: false,
            verbatim_name: false,
        }
    }

    #[test]
    fn direct_macho_writer_weak_common_empty_atoms_and_dysymtab_sorting() {
        for triple in ["aarch64-apple-darwin", "x86_64-apple-darwin"] {
            let target = TargetSpec::parse(triple).unwrap();
            let mut m = ObjectModule::new(target);

            // External symbols in unsorted order + weak_import + ExternalWeak.
            m.extern_symbols.push(sym(
                100,
                "z_ext",
                Linkage::External,
                Visibility::Default,
                SymbolKind::Function,
            ));
            let mut wk_imp = sym(
                101,
                "a_weak_imp",
                Linkage::External,
                Visibility::Default,
                SymbolKind::Function,
            );
            wk_imp.weak_import = true;
            m.extern_symbols.push(wk_imp);
            m.extern_symbols.push(sym(
                102,
                "m_ext_weak",
                Linkage::ExternalWeak,
                Visibility::Default,
                SymbolKind::Data,
            ));

            // Weak defined + hidden weak defined + retained weak defined.
            m.functions.push(DefinedFunction {
                symbol: sym(
                    1,
                    "z_weak_fn",
                    Linkage::Weak,
                    Visibility::Default,
                    SymbolKind::Function,
                ),
                bytes: vec![0xc0, 0x03, 0x5f, 0xd6],
                align: 4,
                relocs: Vec::new(),
                unwind: None,
                cold: false,
                address_significant: true,
                comdat: None,
                section_override: None,
                line_entries: Vec::new(),
                local_vars: Vec::new(),
            });
            m.functions.push(DefinedFunction {
                symbol: sym(
                    2,
                    "a_hidden_weak_fn",
                    Linkage::Weak,
                    Visibility::Hidden,
                    SymbolKind::Function,
                ),
                bytes: vec![0xc0, 0x03, 0x5f, 0xd6],
                align: 4,
                relocs: Vec::new(),
                unwind: None,
                cold: false,
                address_significant: true,
                comdat: None,
                section_override: None,
                line_entries: Vec::new(),
                local_vars: Vec::new(),
            });
            m.retained_symbols.push(ObjSymbolId(2));

            // Empty data and empty BSS atoms must each reserve >= 1 byte under MH_SUBSECTIONS_VIA_SYMBOLS.
            m.data.push(DataObject {
                symbol: sym(
                    10,
                    "empty_data_a",
                    Linkage::Global,
                    Visibility::Default,
                    SymbolKind::Data,
                ),
                section: SectionKind::Data,
                bytes: Vec::new(),
                zero_fill_len: 0,
                align: 1,
                relocs: Vec::new(),
                address_significant: true,
                comdat: None,
                section_override: None,
            });
            m.data.push(DataObject {
                symbol: sym(
                    11,
                    "empty_data_b",
                    Linkage::Global,
                    Visibility::Default,
                    SymbolKind::Data,
                ),
                section: SectionKind::Data,
                bytes: Vec::new(),
                zero_fill_len: 0,
                align: 1,
                relocs: Vec::new(),
                address_significant: true,
                comdat: None,
                section_override: None,
            });
            m.data.push(DataObject {
                symbol: sym(
                    12,
                    "empty_bss_a",
                    Linkage::Global,
                    Visibility::Default,
                    SymbolKind::Data,
                ),
                section: SectionKind::Bss,
                bytes: Vec::new(),
                zero_fill_len: 0,
                align: 1,
                relocs: Vec::new(),
                address_significant: true,
                comdat: None,
                section_override: None,
            });
            m.data.push(DataObject {
                symbol: sym(
                    13,
                    "empty_bss_b",
                    Linkage::Global,
                    Visibility::Default,
                    SymbolKind::Data,
                ),
                section: SectionKind::Bss,
                bytes: Vec::new(),
                zero_fill_len: 0,
                align: 1,
                relocs: Vec::new(),
                address_significant: true,
                comdat: None,
                section_override: None,
            });
            m.data.push(DataObject {
                symbol: sym(
                    14,
                    "common_var",
                    Linkage::Common,
                    Visibility::Hidden,
                    SymbolKind::Data,
                ),
                section: SectionKind::Bss,
                bytes: Vec::new(),
                zero_fill_len: 16,
                align: 8,
                relocs: Vec::new(),
                address_significant: true,
                comdat: None,
                section_override: None,
            });

            let opts = ObjectOptions {
                unwind_info: false,
                debug_format: DebugFormat::None,
                ..ObjectOptions::default()
            };
            let bytes = write_object(&target, &m, &opts).unwrap();
            let parsed = object::File::parse(bytes.as_slice()).unwrap();

            // Verify N_WEAK_DEF, N_WEAK_REF, N_PEXT, N_NO_DEAD_STRIP.
            let z_wk = parsed.symbol_by_name("_z_weak_fn").unwrap();
            assert!(matches!(
                z_wk.flags(),
                SymbolFlags::MachO { n_desc } if n_desc == macho::N_WEAK_DEF
            ));
            let a_hwk = parsed.symbol_by_name("_a_hidden_weak_fn").unwrap();
            assert_eq!(a_hwk.scope(), SymbolScope::Linkage);
            assert!(matches!(
                a_hwk.flags(),
                SymbolFlags::MachO { n_desc }
                    if n_desc == (macho::N_WEAK_DEF | macho::N_NO_DEAD_STRIP)
            ));
            let wk_ref = parsed.symbol_by_name("_a_weak_imp").unwrap();
            assert!(wk_ref.is_undefined());
            assert!(matches!(
                wk_ref.flags(),
                SymbolFlags::MachO { n_desc } if n_desc == macho::N_WEAK_REF
            ));
            let ext_wk = parsed.symbol_by_name("_m_ext_weak").unwrap();
            assert!(ext_wk.is_undefined());
            assert!(matches!(
                ext_wk.flags(),
                SymbolFlags::MachO { n_desc } if n_desc == macho::N_WEAK_REF
            ));

            // Verify empty atoms occupy distinct addresses (>= 1 byte each).
            let da = parsed.symbol_by_name("_empty_data_a").unwrap();
            let db = parsed.symbol_by_name("_empty_data_b").unwrap();
            assert_ne!(da.address(), db.address());
            let ba = parsed.symbol_by_name("_empty_bss_a").unwrap();
            let bb = parsed.symbol_by_name("_empty_bss_b").unwrap();
            assert_ne!(ba.address(), bb.address());
            let common = parsed.symbol_by_name("_common_var").unwrap();
            assert_eq!(common.scope(), SymbolScope::Linkage);
            assert!(parsed.section_by_name("__common").is_some());

            // Verify extdef and undef symbol buckets are sorted lexicographically.
            let mut extdefs = Vec::new();
            let mut undefs = Vec::new();
            for s in parsed.symbols() {
                if s.is_undefined() {
                    undefs.push(s.name().unwrap().to_owned());
                } else if s.is_global() {
                    extdefs.push(s.name().unwrap().to_owned());
                }
            }
            let mut sorted_extdefs = extdefs.clone();
            sorted_extdefs.sort();
            assert_eq!(extdefs, sorted_extdefs);
            let mut sorted_undefs = undefs.clone();
            sorted_undefs.sort();
            assert_eq!(undefs, sorted_undefs);
        }
    }

    #[test]
    fn direct_macho_writer_tlv_descriptors_and_init_relocs() {
        for triple in ["aarch64-apple-darwin", "x86_64-apple-darwin"] {
            let target = TargetSpec::parse(triple).unwrap();
            let mut m = ObjectModule::new(target);
            m.extern_symbols.push(sym(
                1,
                "ext_target",
                Linkage::External,
                Visibility::Default,
                SymbolKind::Data,
            ));
            m.data.push(DataObject {
                symbol: sym(
                    2,
                    "tls_ptr",
                    Linkage::Global,
                    Visibility::Default,
                    SymbolKind::Tls,
                ),
                section: SectionKind::TlsData,
                bytes: vec![0u8; 8],
                zero_fill_len: 0,
                align: 8,
                relocs: vec![Relocation {
                    offset: 0,
                    symbol: ObjSymbolId(1),
                    kind: RelocKind::Abs64,
                    addend: 16,
                }],
                address_significant: true,
                comdat: None,
                section_override: None,
            });
            m.data.push(DataObject {
                symbol: sym(
                    3,
                    "tls_zero",
                    Linkage::Local,
                    Visibility::Default,
                    SymbolKind::Tls,
                ),
                section: SectionKind::TlsBss,
                bytes: Vec::new(),
                zero_fill_len: 16,
                align: 8,
                relocs: Vec::new(),
                address_significant: false,
                comdat: None,
                section_override: None,
            });

            let bytes = write_object(&target, &m, &ObjectOptions::default()).unwrap();
            let parsed = object::File::parse(bytes.as_slice()).unwrap();

            let tvars = parsed
                .section_by_name("__thread_vars")
                .expect("missing __thread_vars");
            assert_eq!(tvars.align(), 8);
            assert_eq!(tvars.data().unwrap().len(), 48); // 2 * 24 bytes
            assert!(matches!(
                tvars.flags(),
                SectionFlags::MachO { flags } if flags == macho::S_THREAD_LOCAL_VARIABLES
            ));
            let tdata = parsed
                .section_by_name("__thread_data")
                .expect("missing __thread_data");
            assert!(matches!(
                tdata.flags(),
                SectionFlags::MachO { flags } if flags == macho::S_THREAD_LOCAL_REGULAR
            ));
            // Initializer reloc must land in __thread_data with implicit addend 16.
            assert_eq!(&tdata.data().unwrap()[..8], &16u64.to_le_bytes());
            assert_eq!(tdata.relocations().count(), 1);

            let tbss = parsed
                .section_by_name("__thread_bss")
                .expect("missing __thread_bss");
            assert!(matches!(
                tbss.flags(),
                SectionFlags::MachO { flags } if flags == macho::S_THREAD_LOCAL_ZEROFILL
            ));

            // Undefined __tlv_bootstrap (2 underscores) and local $tlv$init symbols must exist.
            let boot = parsed
                .symbol_by_name("__tlv_bootstrap")
                .expect("missing __tlv_bootstrap");
            assert!(boot.is_undefined());
            assert!(parsed.symbol_by_name("_tls_ptr$tlv$init").is_some());
            assert!(parsed.symbol_by_name("_tls_zero$tlv$init").is_some());

            // Relocations in __thread_vars must be in descending offset order.
            let reloc_offs: Vec<u64> = tvars.relocations().map(|(off, _)| off).collect();
            assert_eq!(reloc_offs, vec![40, 24, 16, 0]);
        }
    }

    #[test]
    fn direct_macho_writer_arm64_signed_addend_dwarf_section_reloc_and_empty_module() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        // 1. Completely empty module emits valid Mach-O64.
        let empty = ObjectModule::new(target);
        let empty_bytes = write_object(&target, &empty, &ObjectOptions::default()).unwrap();
        let empty_parsed = object::File::parse(empty_bytes.as_slice()).unwrap();
        assert_eq!(empty_parsed.sections().count(), 0);
        assert_eq!(empty_parsed.symbols().count(), 0);

        // 2. Negative & positive ARM64_RELOC_ADDEND + section-relative __DWARF reloc.
        let mut m = ObjectModule::new(target);
        m.extern_symbols.push(sym(
            10,
            "target_sym",
            Linkage::External,
            Visibility::Default,
            SymbolKind::Data,
        ));
        m.functions.push(DefinedFunction {
            symbol: sym(
                1,
                "fn_first",
                Linkage::Global,
                Visibility::Default,
                SymbolKind::Function,
            ),
            bytes: vec![0xc0, 0x03, 0x5f, 0xd6, 0xc0, 0x03, 0x5f, 0xd6],
            align: 4,
            relocs: vec![
                Relocation {
                    offset: 0,
                    symbol: ObjSymbolId(10),
                    kind: RelocKind::Arm64Page21,
                    addend: -16,
                },
                Relocation {
                    offset: 4,
                    symbol: ObjSymbolId(10),
                    kind: RelocKind::Arm64PageOff12,
                    addend: 4096,
                },
            ],
            unwind: None,
            cold: false,
            address_significant: true,
            comdat: None,
            section_override: None,
            line_entries: vec![LineEntry {
                code_offset: 0,
                file_id: 0,
                line: 1,
                column: 1,
                is_stmt: true,
            }],
            local_vars: Vec::new(),
        });
        m.functions.push(DefinedFunction {
            symbol: sym(
                2,
                "fn_second",
                Linkage::Global,
                Visibility::Default,
                SymbolKind::Function,
            ),
            bytes: vec![0xc0, 0x03, 0x5f, 0xd6],
            align: 4,
            relocs: Vec::new(),
            unwind: None,
            cold: false,
            address_significant: true,
            comdat: None,
            section_override: None,
            line_entries: vec![LineEntry {
                code_offset: 0,
                file_id: 0,
                line: 5,
                column: 1,
                is_stmt: true,
            }],
            local_vars: Vec::new(),
        });
        m.debug_info = Some(DebugInfo {
            producer: "wz-test".to_owned(),
            comp_dir: "/tmp".to_owned(),
            main_file: "t.rs".to_owned(),
            files: vec![DebugFile {
                path: "t.rs".to_owned(),
                directory: Some("/tmp".to_owned()),
                md5: None,
            }],
            dwarf_version: DwarfVersion::V4,
            emit_codeview: false,
            types: Vec::new(),
        });

        let opts = ObjectOptions {
            unwind_info: false,
            debug_format: DebugFormat::Dwarf,
            ..ObjectOptions::default()
        };
        let bytes = write_object(&target, &m, &opts).unwrap();
        let parsed = object::File::parse(bytes.as_slice()).unwrap();

        let text = parsed.section_by_name("__text").unwrap();
        let text_relocs: Vec<(u64, u8, i64)> = text
            .relocations()
            .map(|(off, r)| match r.flags() {
                RelocationFlags::MachO { r_type, .. } => (off, r_type, r.addend()),
                other => panic!("unexpected flags {other:?}"),
            })
            .collect();
        // Descending offset order: offset 4 (+4096), then offset 0 (-16).
        assert_eq!(
            text_relocs,
            vec![
                (4, macho::ARM64_RELOC_PAGEOFF12, 4096),
                (0, macho::ARM64_RELOC_PAGE21, -16),
            ]
        );

        // Verify `__debug_info` uses section-relative relocs (`r_extern = 0`) pointing to `__text`
        // with `fn_second`'s offset (8) baked directly into its 8-byte slot.
        let dbg_info = parsed.section_by_name("__debug_info").unwrap();
        let dbg_data = dbg_info.data().unwrap();
        let mut saw_fn_second_off = false;
        for (off, reloc) in dbg_info.relocations() {
            assert_eq!(reloc.target(), RelocationTarget::Section(text.index()));
            let slot_val = u64::from_le_bytes(
                dbg_data[off as usize..off as usize + 8].try_into().unwrap(),
            );
            if slot_val == 8 {
                saw_fn_second_off = true;
            }
        }
        assert!(
            saw_fn_second_off,
            "expected section-relative __debug_info reloc with fn_second offset 8 baked into bytes"
        );
    }

    #[test]
    fn custom_regular_section_with_bss_data_materializes_zero_bytes() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = ObjectModule::new(target);
        m.data.push(DataObject {
            symbol: sym(
                1,
                "ctor_guard",
                Linkage::Local,
                Visibility::Default,
                SymbolKind::Data,
            ),
            section: SectionKind::Bss,
            bytes: Vec::new(),
            zero_fill_len: 1,
            align: 1,
            relocs: Vec::new(),
            address_significant: true,
            comdat: None,
            section_override: Some("__DATA,_CTR0GR_ISIZE_FN,regular,no_dead_strip".to_owned()),
        });
        m.retained_symbols.push(ObjSymbolId(1));

        let bytes = write_object(&target, &m, &ObjectOptions::default()).unwrap();
        let parsed = object::File::parse(bytes.as_slice()).unwrap();
        let sec = parsed
            .section_by_name("_CTR0GR_ISIZE_FN")
            .expect("missing custom _CTR0GR_ISIZE_FN section");
        assert_eq!(sec.size(), 1);
        assert_eq!(
            sec.data().unwrap(),
            &[0u8],
            "regular custom section must materialize zero bytes rather than offset 0 (Mach-O header 0xcf)"
        );
        let (file_off, file_sz) = sec.file_range().expect("regular section must have file range");
        assert!(file_off > 0 && file_sz == 1, "unexpected file range ({file_off}, {file_sz})");
    }
}
