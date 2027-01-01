//! Apple Silicon ARM64 Mach-O Thread-Local Variable (TLV) relocation support.
//!
//! Handles `ARM64_RELOC_TLVP_LOAD_PAGE21` (type 8) and
//! `ARM64_RELOC_TLVP_LOAD_PAGEOFF12` (type 9) with strict Apple `ld64`
//! fail-closed semantics:
//! - External/interposable TLV pointer slots in
//!   `S_THREAD_LOCAL_VARIABLE_POINTERS` (`__thread_ptrs`): `ADRP` targets the
//!   8-byte pointer slot and `PAGEOFF12` keeps the 64-bit
//!   `LDR xD, [xN, #(page_off >> 3)]`.
//! - Non-weak local in-image TLV descriptors in `S_THREAD_LOCAL_VARIABLES`
//!   (`__thread_vars`, 24-byte `TLVDescriptor` array elements): `ADRP` targets
//!   the descriptor and `PAGEOFF12` relaxes `LDR xD, [xN, #0]` into
//!   `ADD xD, xN, #page_off` (or patches an already-relaxed 64-bit `ADD`).
//! - Ordinary `__got` (`S_NON_LAZY_SYMBOL_POINTERS`) entries, non-TLS symbols,
//!   `N_WEAK_DEF` local definitions without `__thread_ptrs`, ambiguous duplicate
//!   symbols, interior/truncated descriptors, non-zero inline immediates or
//!   addends, malformed/truncated indirect tables, out-of-function relocations,
//!   and `.o`-defined TLS variables all fail closed so the caller falls back to
//!   the system linker.

use object::macho;
use rustc_hash::{FxHashMap, FxHashSet};

use super::{ExeInfo, ObjReloc, ObjRelocTarget, SectInfo, read_le_u32};

/// Flag stored in `.prepared.symidx` (`SYMIDX_VERSION >= 3`) when a non-weak
/// `N_SECT` symbol points to a validated 24-byte `TLVDescriptor` boundary inside
/// `S_THREAD_LOCAL_VARIABLES`.
pub(super) const SYMIDX_FLAG_TLV_VAR: u32 = 1 << 2;

/// Size in bytes of Darwin's 64-bit `struct tlv_descriptor` (`thunk`, `key`, `offset`).
pub(super) const TLV_DESCRIPTOR_SIZE: u64 = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TlvTarget {
    /// Indirect 8-byte pointer slot in `S_THREAD_LOCAL_VARIABLE_POINTERS` (`__thread_ptrs`).
    IndirectSlot(u64),
    /// Non-weak in-image 24-byte descriptor in `S_THREAD_LOCAL_VARIABLES` (`__thread_vars`).
    LocalDescriptor(u64),
}

impl TlvTarget {
    #[inline]
    pub(super) fn addr(self) -> u64 {
        match self {
            Self::IndirectSlot(a) | Self::LocalDescriptor(a) => a,
        }
    }
}

#[inline]
pub(super) fn is_tlv_reloc(r_type: u8) -> bool {
    matches!(
        r_type,
        macho::ARM64_RELOC_TLVP_LOAD_PAGE21 | macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12
    )
}

#[inline]
pub(crate) fn is_valid_tlv_descriptor_parts(
    flags: u32,
    sect_addr: u64,
    sect_size: u64,
    n_value: u64,
) -> bool {
    (flags & macho::SECTION_TYPE) == macho::S_THREAD_LOCAL_VARIABLES
        && (sect_addr & 7) == 0
        && n_value >= sect_addr
        && (n_value - sect_addr).is_multiple_of(TLV_DESCRIPTOR_SIZE)
        && sect_addr
            .checked_add(sect_size)
            .zip(n_value.checked_add(TLV_DESCRIPTOR_SIZE))
            .is_some_and(|(sect_end, desc_end)| desc_end <= sect_end)
}

/// Read a NUL-terminated symbol name strictly within `buf[stroff..stroff + strsize]`.
/// Returns `None` if `n_strx` is out of bounds or no NUL byte terminates the string
/// before `stroff + strsize`.
#[inline]
pub(crate) fn strtab_cstr_bytes(
    buf: &[u8],
    stroff: usize,
    strsize: usize,
    n_strx: usize,
) -> Option<&[u8]> {
    let end = stroff.checked_add(strsize)?;
    let strtab = buf.get(stroff..end)?;
    let tail = strtab.get(n_strx..)?;
    let nul = tail.iter().position(|&b| b == 0)?;
    Some(&tail[..nul])
}

/// Compute a deterministic 32-byte BLAKE3 digest binding a `.prepared.symidx` header
/// to the exact `LC_SYMTAB` symbol table and string table bytes of the executable.
/// Large tables (>= 4 MiB) hash fixed 4 MiB chunks in parallel so the digest stays
/// independent of host core count while validating 200+ MiB debug binaries in ~10 ms.
pub(crate) fn symtab_digest(
    buf: &[u8],
    symoff: usize,
    nsyms: usize,
    stroff: usize,
    strsize: usize,
) -> Option<[u8; 32]> {
    const CHUNK_BYTES: usize = 4 * 1024 * 1024;
    let sym_end = nsyms.checked_mul(16).and_then(|n| symoff.checked_add(n))?;
    let str_end = stroff.checked_add(strsize)?;
    let symtab = buf.get(symoff..sym_end)?;
    let strtab = buf.get(stroff..str_end)?;

    let hash_slice_chunks = |data: &[u8]| -> Vec<[u8; 32]> {
        if data.is_empty() {
            return Vec::new();
        }
        let chunks: Vec<&[u8]> = data.chunks(CHUNK_BYTES).collect();
        if chunks.len() <= 1 {
            let mut h = wz_runtime::hash::Blake3Hasher::new();
            h.update(chunks[0]);
            return vec![h.finalize()];
        }
        let workers = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4)
            .min(chunks.len());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results: Vec<std::sync::Mutex<[u8; 32]>> =
            (0..chunks.len()).map(|_| std::sync::Mutex::new([0u8; 32])).collect();
        std::thread::scope(|s| {
            for _ in 0..workers {
                let chunks = &chunks;
                let next = &next;
                let results = &results;
                s.spawn(move || loop {
                    let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if idx >= chunks.len() {
                        break;
                    }
                    let mut h = wz_runtime::hash::Blake3Hasher::new();
                    h.update(chunks[idx]);
                    *results[idx].lock().unwrap_or_else(|e| e.into_inner()) = h.finalize();
                });
            }
        });
        results.into_iter().map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner())).collect()
    };

    let mut root = wz_runtime::hash::Blake3Hasher::new_domain("wz-symtab-b3/v1");
    root.field_u64("nsyms", nsyms as u64);
    root.field_u64("strsize", strsize as u64);
    for d in hash_slice_chunks(symtab) {
        root.field_digest("sym", &d);
    }
    for d in hash_slice_chunks(strtab) {
        root.field_digest("str", &d);
    }
    Some(root.finalize())
}

#[inline]
pub(super) fn is_tlv_var_sect_sym(
    sections: &[SectInfo],
    n_sect: u8,
    n_desc: u16,
    n_value: u64,
) -> bool {
    // Apple ld64 (`tlvp.cpp`) does not relax weak/interposable TLV definitions
    // directly to local descriptor addresses.
    if n_sect == 0 || (n_desc & macho::N_WEAK_DEF) != 0 {
        return false;
    }
    sections
        .get((n_sect - 1) as usize)
        .is_some_and(|s| is_valid_tlv_descriptor_parts(s.flags, s.addr, s.size, n_value))
}

#[cfg(unix)]
pub(super) fn verify_symidx_tlv_entry(
    buf: &[u8],
    symoff: usize,
    nsyms: usize,
    sections: &[SectInfo],
    sym_idx: usize,
    expected_n_strx: usize,
    expected_n_value: u64,
) -> bool {
    if sym_idx >= nsyms {
        return false;
    }
    let Some(off) = sym_idx
        .checked_mul(16)
        .and_then(|rel| symoff.checked_add(rel))
    else {
        return false;
    };
    let Some(entry) = buf.get(off..off + 16) else {
        return false;
    };
    let n_strx = u32::from_le_bytes(entry[0..4].try_into().unwrap()) as usize;
    let n_type = entry[4];
    let n_sect = entry[5];
    let n_desc = u16::from_le_bytes([entry[6], entry[7]]);
    let n_value = u64::from_le_bytes(entry[8..16].try_into().unwrap());
    n_strx == expected_n_strx
        && (n_type & macho::N_STAB) == 0
        && (n_type & macho::N_TYPE) == macho::N_SECT
        && n_value == expected_n_value
        && is_tlv_var_sect_sym(sections, n_sect, n_desc, n_value)
}

/// Record a defined `N_SECT` symbol into `sym_addrs` and track unambiguous
/// non-weak local `S_THREAD_LOCAL_VARIABLES` descriptors in `tlv_var_addrs`.
///
/// Order-independent and zero-allocation for non-TLS symbols:
/// - If `name` appears only at one valid `S_THREAD_LOCAL_VARIABLES` descriptor
///   boundary (and is not `N_WEAK_DEF`), `tlv_var_addrs[name]` is `Some(addr)`.
/// - If `name` also appears in any non-TLV section, with `N_WEAK_DEF`, or at a
///   different address (in either order), `tlv_var_addrs[name]` is poisoned to
///   `None` (unless it never had a valid non-weak TLV entry, in which case it
///   remains absent).
///
/// Returns `true` iff `name` was not previously in `sym_addrs`.
pub(super) fn record_sym(
    sym_addrs: &mut FxHashMap<String, u64>,
    tlv_var_addrs: &mut FxHashMap<String, Option<u64>>,
    name: String,
    n_value: u64,
    is_tlv_var: bool,
) -> bool {
    let prev = sym_addrs.insert(name.clone(), n_value);
    if is_tlv_var {
        match tlv_var_addrs.get_mut(&name) {
            Some(slot) => {
                if *slot != Some(n_value) {
                    *slot = None;
                }
            }
            None => {
                let val = if prev.is_none() { Some(n_value) } else { None };
                tlv_var_addrs.insert(name, val);
            }
        }
    } else if let Some(slot) = tlv_var_addrs.get_mut(&name) {
        *slot = None;
    }
    prev.is_none()
}

fn record_tlvp_slot(
    tlvp_addrs: &mut FxHashMap<String, Option<u64>>,
    name: &str,
    slot_addr: u64,
) {
    match tlvp_addrs.get_mut(name) {
        Some(slot) => {
            if *slot != Some(slot_addr) {
                *slot = None;
            }
        }
        None => {
            tlvp_addrs.insert(name.to_string(), Some(slot_addr));
        }
    }
}

/// Shared strict parser for one `S_THREAD_LOCAL_VARIABLE_POINTERS` section.
///
/// Fails closed on misaligned section base/size, overflowing slot addresses,
/// out-of-bounds indirect symbol indices, STAB entries, or malformed symbol
/// table records, and poisons duplicate entries with distinct slot addresses.
#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_tlvp_section_into(
    buf: &[u8],
    segname: &str,
    sectname: &str,
    sect_addr: u64,
    sect_size: u64,
    sect_reserved1: u32,
    symoff: usize,
    nsyms: usize,
    stroff: usize,
    strsize: usize,
    indirectsymoff: usize,
    nindirectsyms: usize,
    needed_syms: Option<&FxHashSet<&[u8]>>,
    is_valid_tlv_var_def: impl Fn(u8, u64) -> bool,
    out: &mut FxHashMap<String, Option<u64>>,
) -> Result<(), String> {
    if sect_size == 0 {
        return Ok(());
    }
    if (sect_addr & 7) != 0 || (sect_size & 7) != 0 {
        return Err(format!(
            "misaligned S_THREAD_LOCAL_VARIABLE_POINTERS section {segname},{sectname} (addr={sect_addr:#x}, size={sect_size:#x})"
        ));
    }
    let indirect_ok = nindirectsyms > 0
        && nindirectsyms
            .checked_mul(4)
            .and_then(|n| indirectsymoff.checked_add(n))
            .is_some_and(|end| end <= buf.len())
        && nsyms
            .checked_mul(16)
            .and_then(|n| symoff.checked_add(n))
            .is_some_and(|end| end <= buf.len())
        && stroff
            .checked_add(strsize)
            .is_some_and(|end| end <= buf.len());
    if !indirect_ok {
        return Err(format!(
            "missing or truncated indirect symbol table for S_THREAD_LOCAL_VARIABLE_POINTERS section {segname},{sectname}"
        ));
    }
    let count = usize::try_from(sect_size / 8)
        .map_err(|_| format!("S_THREAD_LOCAL_VARIABLE_POINTERS count overflow in {segname},{sectname}"))?;
    let start = sect_reserved1 as usize;
    for i in 0..count {
        let idx = start
            .checked_add(i)
            .filter(|&x| x < nindirectsyms)
            .ok_or_else(|| {
                format!(
                    "S_THREAD_LOCAL_VARIABLE_POINTERS indirect symbol index out of bounds in {segname},{sectname}"
                )
            })?;
        let raw_idx = read_le_u32(buf, indirectsymoff + idx * 4)?;
        if raw_idx == macho::INDIRECT_SYMBOL_LOCAL
            || raw_idx == macho::INDIRECT_SYMBOL_ABS
            || raw_idx == (macho::INDIRECT_SYMBOL_LOCAL | macho::INDIRECT_SYMBOL_ABS)
        {
            continue;
        }
        let sym_idx = raw_idx as usize;
        if sym_idx >= nsyms {
            return Err(format!(
                "S_THREAD_LOCAL_VARIABLE_POINTERS symbol index {sym_idx} out of bounds in {segname},{sectname}"
            ));
        }
        let off = symoff + sym_idx * 16;
        let n_type = buf[off + 4];
        if (n_type & macho::N_STAB) != 0 {
            return Err(format!(
                "S_THREAD_LOCAL_VARIABLE_POINTERS references STAB symbol {sym_idx} in {segname},{sectname}"
            ));
        }
        let n_sect = buf[off + 5];
        let n_value = u64::from_le_bytes(buf[off + 8..off + 16].try_into().unwrap());
        let n_strx = read_le_u32(buf, off)? as usize;
        let Some(nb) = strtab_cstr_bytes(buf, stroff, strsize, n_strx) else {
            return Err(format!(
                "S_THREAD_LOCAL_VARIABLE_POINTERS string offset {n_strx:#x} out of bounds or unterminated in {segname},{sectname}"
            ));
        };
        if nb.is_empty() {
            return Err(format!(
                "S_THREAD_LOCAL_VARIABLE_POINTERS references empty symbol name in {segname},{sectname}"
            ));
        }
        let name = std::str::from_utf8(nb).map_err(|_| {
            format!(
                "S_THREAD_LOCAL_VARIABLE_POINTERS references non-UTF-8 symbol in {segname},{sectname}"
            )
        })?;
        let valid_undef = (n_type & macho::N_TYPE) == macho::N_UNDF
            && (n_type & macho::N_EXT) != 0
            && n_value == 0;
        let valid_local_tlv =
            (n_type & macho::N_TYPE) == macho::N_SECT && is_valid_tlv_var_def(n_sect, n_value);
        if !valid_undef && !valid_local_tlv {
            return Err(format!(
                "S_THREAD_LOCAL_VARIABLE_POINTERS references non-TLS symbol `{name}` (n_type={n_type:#x}, n_sect={n_sect}) in {segname},{sectname}"
            ));
        }
        if needed_syms.is_none_or(|f| f.contains(nb)) {
            let byte_off = (i as u64)
                .checked_mul(8)
                .ok_or_else(|| "S_THREAD_LOCAL_VARIABLE_POINTERS offset overflow".to_string())?;
            let slot_addr = sect_addr
                .checked_add(byte_off)
                .ok_or_else(|| "S_THREAD_LOCAL_VARIABLE_POINTERS address overflow".to_string())?;
            record_tlvp_slot(out, name, slot_addr);
        }
    }
    Ok(())
}

pub(super) struct IndirectAddrs {
    pub(super) stub_addrs: FxHashMap<String, u64>,
    pub(super) got_addrs: FxHashMap<String, u64>,
    pub(super) tlvp_addrs: FxHashMap<String, Option<u64>>,
}

/// Parse indirect symbol tables (`S_SYMBOL_STUBS`, `S_NON_LAZY_SYMBOL_POINTERS`,
/// and `S_THREAD_LOCAL_VARIABLE_POINTERS`).
///
/// `S_THREAD_LOCAL_VARIABLE_POINTERS` is never skipped by `skip_stubs_and_got`
/// and fails closed on missing/truncated indirect tables or invalid entries so
/// a weak/interposable TLV can never silently fall through to local relaxation.
#[allow(clippy::too_many_arguments)]
pub(super) fn parse_indirect_addrs(
    buf: &[u8],
    sections: &[SectInfo],
    symoff: usize,
    nsyms: usize,
    stroff: usize,
    strsize: usize,
    indirectsymoff: usize,
    nindirectsyms: usize,
    needed_syms: Option<&FxHashSet<&[u8]>>,
    skip_stubs_and_got: bool,
) -> Result<IndirectAddrs, String> {
    let mut stub_addrs = FxHashMap::default();
    let mut got_addrs = FxHashMap::default();
    let mut tlvp_addrs = FxHashMap::default();

    for sect in sections {
        if (sect.flags & macho::SECTION_TYPE) == macho::S_THREAD_LOCAL_VARIABLE_POINTERS {
            parse_tlvp_section_into(
                buf,
                &sect.segname,
                &sect.sectname,
                sect.addr,
                sect.size,
                sect.reserved1,
                symoff,
                nsyms,
                stroff,
                strsize,
                indirectsymoff,
                nindirectsyms,
                needed_syms,
                |n_sect, n_value| {
                    n_sect > 0
                        && sections
                            .get((n_sect - 1) as usize)
                            .is_some_and(|s| is_valid_tlv_descriptor_parts(s.flags, s.addr, s.size, n_value))
                },
                &mut tlvp_addrs,
            )?;
        }
    }

    let indirect_ok = !skip_stubs_and_got
        && nindirectsyms > 0
        && nindirectsyms
            .checked_mul(4)
            .and_then(|n| indirectsymoff.checked_add(n))
            .is_some_and(|end| end <= buf.len())
        && nsyms
            .checked_mul(16)
            .and_then(|n| symoff.checked_add(n))
            .is_some_and(|end| end <= buf.len())
        && stroff
            .checked_add(strsize)
            .is_some_and(|end| end <= buf.len());
    if !indirect_ok {
        return Ok(IndirectAddrs {
            stub_addrs,
            got_addrs,
            tlvp_addrs,
        });
    }

    let sym_name_bytes = |raw_idx: u32| -> Option<&[u8]> {
        if (raw_idx & (macho::INDIRECT_SYMBOL_LOCAL | macho::INDIRECT_SYMBOL_ABS)) != 0 {
            return None;
        }
        let sym_idx = raw_idx as usize;
        if sym_idx >= nsyms {
            return None;
        }
        let n_strx = read_le_u32(buf, symoff + sym_idx * 16).ok()? as usize;
        let b = strtab_cstr_bytes(buf, stroff, strsize, n_strx)?;
        (!b.is_empty()).then_some(b)
    };

    for sect in sections {
        let stype = sect.flags & macho::SECTION_TYPE;
        if stype == macho::S_SYMBOL_STUBS && sect.reserved2 > 0 {
            let stride = sect.reserved2 as u64;
            let count = usize::try_from(sect.size / stride)
                .map_err(|_| "S_SYMBOL_STUBS count overflow".to_string())?;
            let start = sect.reserved1 as usize;
            for i in 0..count {
                let Some(idx) = start.checked_add(i).filter(|&x| x < nindirectsyms) else {
                    break;
                };
                let raw_idx = read_le_u32(buf, indirectsymoff + idx * 4)?;
                if let Some(nb) = sym_name_bytes(raw_idx)
                    && needed_syms.is_none_or(|f| f.contains(nb))
                    && let Ok(name) = std::str::from_utf8(nb)
                {
                    let slot_addr = (i as u64)
                        .checked_mul(stride)
                        .and_then(|off| sect.addr.checked_add(off))
                        .ok_or_else(|| "S_SYMBOL_STUBS address overflow".to_string())?;
                    stub_addrs.insert(name.to_string(), slot_addr);
                }
            }
        } else if stype == macho::S_NON_LAZY_SYMBOL_POINTERS {
            let count = usize::try_from(sect.size / 8)
                .map_err(|_| "S_NON_LAZY_SYMBOL_POINTERS count overflow".to_string())?;
            let start = sect.reserved1 as usize;
            for i in 0..count {
                let Some(idx) = start.checked_add(i).filter(|&x| x < nindirectsyms) else {
                    break;
                };
                let raw_idx = read_le_u32(buf, indirectsymoff + idx * 4)?;
                if let Some(nb) = sym_name_bytes(raw_idx)
                    && needed_syms.is_none_or(|f| f.contains(nb))
                    && let Ok(name) = std::str::from_utf8(nb)
                {
                    let slot_addr = (i as u64)
                        .checked_mul(8)
                        .and_then(|off| sect.addr.checked_add(off))
                        .ok_or_else(|| "S_NON_LAZY_SYMBOL_POINTERS address overflow".to_string())?;
                    got_addrs.insert(name.to_string(), slot_addr);
                }
            }
        }
    }

    Ok(IndirectAddrs {
        stub_addrs,
        got_addrs,
        tlvp_addrs,
    })
}

/// Validate an object-file ARM64 TLV relocation's address, flags, addend, and target symbol.
///
/// Only 4-byte-aligned relocations completely inside `__TEXT,__text` targeting
/// external undefined symbol references (`N_UNDF | N_EXT`, `n_value == 0`) with
/// exact Mach-O flags and no `ARM64_RELOC_ADDEND` are accepted.
#[allow(clippy::too_many_arguments)]
pub(super) fn validate_obj_tlv_reloc(
    r_address: usize,
    text_len: usize,
    r_type: u8,
    r_length: u8,
    r_pcrel: bool,
    r_extern: bool,
    has_addend: bool,
    addend: i64,
    sym: Option<(&str, u8, u64)>,
) -> Result<ObjRelocTarget, String> {
    if (r_address & 3) != 0 || r_address.checked_add(4).is_none_or(|end| end > text_len) {
        return Err(format!(
            "ARM64 TLS relocation type {r_type} at {r_address:#x} is unaligned or outside __TEXT,__text ({text_len:#x} bytes)"
        ));
    }
    let expected_pcrel = r_type == macho::ARM64_RELOC_TLVP_LOAD_PAGE21;
    if !r_extern {
        return Err(format!(
            "unsupported non-extern ARM64 TLS relocation type {r_type}"
        ));
    }
    if r_length != 2 || r_pcrel != expected_pcrel {
        return Err(format!(
            "invalid ARM64 TLS relocation flags for type {r_type} (len={r_length}, pcrel={r_pcrel})"
        ));
    }
    if has_addend || addend != 0 {
        return Err(format!(
            "unsupported addend ({addend}) on ARM64 TLS relocation type {r_type}"
        ));
    }
    let Some((name, n_type, n_value)) = sym else {
        return Err(format!(
            "ARM64 TLS relocation type {r_type} symbol index out of bounds"
        ));
    };
    if (n_type & macho::N_STAB) != 0
        || (n_type & macho::N_TYPE) != macho::N_UNDF
        || (n_type & macho::N_EXT) == 0
        || n_value != 0
        || name.is_empty()
    {
        return Err(format!(
            "ARM64 TLS relocation type {r_type} requires an undefined external symbol (got `{name}`, n_type={n_type:#x}, n_value={n_value:#x})"
        ));
    }
    Ok(ObjRelocTarget::Symbol(name.to_string()))
}

/// Ensure every parsed TLS relocation in `__TEXT,__text` falls completely inside
/// a parsed function span (never silently dropped outside or straddling a span).
pub(super) fn verify_tlv_relocs_covered(
    tlv_reloc_addrs: &[usize],
    func_spans: &[(usize, usize, String)],
) -> Result<(), String> {
    for &addr in tlv_reloc_addrs {
        let covered = func_spans
            .iter()
            .any(|(start, end, _)| addr >= *start && addr.checked_add(4).is_some_and(|e| e <= *end));
        if !covered {
            return Err(format!(
                "ARM64 TLS relocation at {addr:#x} is not contained in any __TEXT,__text function"
            ));
        }
    }
    Ok(())
}

pub(super) fn resolve_tlv_target(r: &ObjReloc, exe: &ExeInfo) -> Result<TlvTarget, String> {
    let expected_pcrel = r.r_type == macho::ARM64_RELOC_TLVP_LOAD_PAGE21;
    if r.r_length != 2 || r.r_pcrel != expected_pcrel {
        return Err(format!(
            "invalid ARM64 TLS relocation flags for type {} (len={}, pcrel={})",
            r.r_type, r.r_length, r.r_pcrel
        ));
    }
    if r.addend != 0 {
        return Err(format!(
            "unsupported non-zero addend {} on ARM64 TLS relocation type {}",
            r.addend, r.r_type
        ));
    }
    let ObjRelocTarget::Symbol(name) = &r.target else {
        return Err(format!(
            "ARM64 TLS relocation type {} requires an external symbol target",
            r.r_type
        ));
    };
    if matches!(exe.tlv_var_addrs.get(name), Some(None)) {
        return Err(format!("ambiguous local TLV descriptor symbol `{name}`"));
    }
    match exe.tlvp_addrs.get(name) {
        Some(Some(slot_addr)) => {
            if (*slot_addr & 7) != 0 {
                return Err(format!(
                    "unaligned TLV pointer slot {slot_addr:#x} for `{name}`"
                ));
            }
            return Ok(TlvTarget::IndirectSlot(*slot_addr));
        }
        Some(None) => return Err(format!("ambiguous TLV pointer slot symbol `{name}`")),
        None => {}
    }
    match exe.tlv_var_addrs.get(name) {
        Some(Some(desc_addr)) => {
            if (*desc_addr & 7) != 0 {
                return Err(format!(
                    "unaligned local TLV descriptor {desc_addr:#x} for `{name}`"
                ));
            }
            Ok(TlvTarget::LocalDescriptor(*desc_addr))
        }
        Some(None) => Err(format!("ambiguous local TLV descriptor symbol `{name}`")),
        None => Err(format!("unresolved TLV symbol `{name}`")),
    }
}

/// Apply `ARM64_RELOC_TLVP_LOAD_PAGE21` (type 8) or
/// `ARM64_RELOC_TLVP_LOAD_PAGEOFF12` (type 9) to `insn` at `pc`.
pub(super) fn apply_tlv_reloc(
    r: &ObjReloc,
    pc: u64,
    insn: u32,
    exe: &ExeInfo,
) -> Result<u32, String> {
    if (r.offset & 3) != 0 || (pc & 3) != 0 {
        return Err(format!(
            "unaligned ARM64 TLS relocation offset {:#x} (pc={pc:#x})",
            r.offset
        ));
    }
    let target = resolve_tlv_target(r, exe)?;
    let addr = target.addr();

    match r.r_type {
        macho::ARM64_RELOC_TLVP_LOAD_PAGE21 => {
            if (insn & 0x9F00_0000) != 0x9000_0000 || (insn & 0x1F) == 31 {
                return Err(format!(
                    "unsupported TLVP_LOAD_PAGE21 instruction {insn:#010x} (expected ADRP x0..x30)"
                ));
            }
            if (insn & 0x60FF_FFE0) != 0 {
                return Err(format!(
                    "unexpected non-zero inline ADRP immediate in TLVP_LOAD_PAGE21 instruction {insn:#010x}"
                ));
            }
            let target_page = (addr & !0xFFF) as i128;
            let pc_page = (pc & !0xFFF) as i128;
            let page_delta = (target_page - pc_page) >> 12;
            if !(-(1 << 20)..(1 << 20)).contains(&page_delta) {
                return Err(format!(
                    "TLVP_LOAD_PAGE21 target out of ±4 GiB range ({page_delta} pages)"
                ));
            }
            let imm = (page_delta as u32) & 0x001F_FFFF;
            let immlo = (imm & 3) << 29;
            let immhi = ((imm >> 2) & 0x7_FFFF) << 5;
            Ok((insn & 0x9F00_001F) | immlo | immhi)
        }
        macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12 => {
            let rd = insn & 0x1F;
            let rn = (insn >> 5) & 0x1F;
            let existing_imm12 = (insn >> 10) & 0xFFF;
            if rd == 31 || rn == 31 {
                return Err(format!(
                    "unsupported XZR/SP register in TLVP_LOAD_PAGEOFF12 instruction {insn:#010x}"
                ));
            }
            if existing_imm12 != 0 {
                return Err(format!(
                    "unexpected non-zero inline imm12 ({existing_imm12:#x}) in TLVP_LOAD_PAGEOFF12 instruction {insn:#010x}"
                ));
            }
            let page_off = (addr & 0xFFF) as u32;
            match target {
                TlvTarget::IndirectSlot(_) => {
                    if (insn & 0xFFC0_0000) != 0xF940_0000 {
                        return Err(format!(
                            "external TLVP_LOAD_PAGEOFF12 requires 64-bit LDR (got {insn:#010x})"
                        ));
                    }
                    if (page_off & 7) != 0 {
                        return Err(format!(
                            "unaligned TLVP_LOAD_PAGEOFF12 slot offset {page_off:#x}"
                        ));
                    }
                    let imm12 = (page_off >> 3) & 0xFFF;
                    Ok((insn & 0xFFC0_03FF) | (imm12 << 10))
                }
                TlvTarget::LocalDescriptor(_) => {
                    if (insn & 0xFFC0_0000) == 0xF940_0000 {
                        // Relax `LDR xD, [xN, #0]` -> `ADD xD, xN, #page_off`.
                        Ok(0x9100_0000 | (page_off << 10) | (insn & 0x0000_03FF))
                    } else if (insn & 0xFFC0_0000) == 0x9100_0000 {
                        // Already-relaxed 64-bit `ADD xD, xN, #0` (sh == 0).
                        Ok((insn & 0xFFC0_03FF) | (page_off << 10))
                    } else {
                        Err(format!(
                            "unsupported local TLVP_LOAD_PAGEOFF12 instruction {insn:#010x}"
                        ))
                    }
                }
            }
        }
        other => Err(format!("unexpected non-TLV relocation type {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arm64_macho::{
        apply_arm64_relocs, parse_executable_needed, parse_object_file,
        write_symbol_index_for_binary,
    };
    #[cfg(unix)]
    use crate::arm64_macho::lookup_needed_via_symbol_index;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    use crate::arm64_macho::{
        PatchOutcome, patch_macho_arm64_with_roots,
        patch_macho_arm64_with_roots_and_symbol_index, prepare_patchable_base,
    };

    fn empty_exe() -> ExeInfo {
        ExeInfo {
            ncmds: 0,
            sizeofcmds: 0,
            first_section_fileoff: 0,
            text_vmaddr: 0x1_0000_0000,
            segments: Vec::new(),
            linkedit_idx: 0,
            existing_patch_seg_idx: None,
            sym_addrs: FxHashMap::default(),
            text_slots: FxHashMap::default(),
            stub_addrs: FxHashMap::default(),
            got_addrs: FxHashMap::default(),
            tlvp_addrs: FxHashMap::default(),
            tlv_var_addrs: FxHashMap::default(),
        }
    }

    fn tlv_reloc(offset: usize, r_type: u8, name: &str) -> ObjReloc {
        ObjReloc {
            offset,
            r_type,
            r_length: 2,
            r_pcrel: r_type == macho::ARM64_RELOC_TLVP_LOAD_PAGE21,
            target: ObjRelocTarget::Symbol(name.to_string()),
            addend: 0,
        }
    }

    #[test]
    fn local_tlv_descriptor_patches_adrp_and_relaxes_ldr_to_add() {
        let mut exe = empty_exe();
        // Matches observed rustc 1.101.0 + ld64 values: pc=0x100001ce8, target=0x100050d20.
        exe.tlv_var_addrs
            .insert("_KEYS".into(), Some(0x1_0005_0d20));
        let mut code = Vec::new();
        code.extend_from_slice(&0x9000_0000u32.to_le_bytes()); // adrp x0, 0
        code.extend_from_slice(&0xF940_0000u32.to_le_bytes()); // ldr  x0, [x0]
        // Non-x0 registers: adrp x8, 0; ldr x9, [x8]
        code.extend_from_slice(&0x9000_0008u32.to_le_bytes());
        code.extend_from_slice(&0xF940_0109u32.to_le_bytes());
        // Already-relaxed `add x3, x2, #0`
        code.extend_from_slice(&0x9100_0043u32.to_le_bytes());

        let relocs = vec![
            tlv_reloc(0, macho::ARM64_RELOC_TLVP_LOAD_PAGE21, "_KEYS"),
            tlv_reloc(4, macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12, "_KEYS"),
            tlv_reloc(8, macho::ARM64_RELOC_TLVP_LOAD_PAGE21, "_KEYS"),
            tlv_reloc(12, macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12, "_KEYS"),
            tlv_reloc(16, macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12, "_KEYS"),
        ];
        apply_arm64_relocs(
            &mut code,
            0x1_0000_1ce8,
            &relocs,
            &exe,
            &FxHashMap::default(),
            &FxHashMap::default(),
            &FxHashMap::default(),
            None,
            None,
        )
        .expect("local TLV relocs should patch");

        // Bit-for-bit identical to Apple ld64.
        assert_eq!(read_le_u32(&code, 0).unwrap(), 0xF000_0260);
        assert_eq!(read_le_u32(&code, 4).unwrap(), 0x9134_8000);
        assert_eq!(read_le_u32(&code, 8).unwrap(), 0xF000_0268);
        assert_eq!(read_le_u32(&code, 12).unwrap(), 0x9134_8109);
        assert_eq!(read_le_u32(&code, 16).unwrap(), 0x9134_8043);
    }

    #[test]
    fn external_tlvp_slot_keeps_ldr_and_takes_precedence_over_unambiguous_local_var() {
        let mut exe = empty_exe();
        exe.tlvp_addrs.insert("_ext_tl".into(), Some(0x1_0004_0c18));
        exe.tlv_var_addrs
            .insert("_ext_tl".into(), Some(0x1_0005_0d20));

        let mut code = Vec::new();
        code.extend_from_slice(&0x9000_0000u32.to_le_bytes()); // adrp x0, 0
        code.extend_from_slice(&0xF940_0000u32.to_le_bytes()); // ldr  x0, [x0]
        let relocs = vec![
            tlv_reloc(0, macho::ARM64_RELOC_TLVP_LOAD_PAGE21, "_ext_tl"),
            tlv_reloc(4, macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12, "_ext_tl"),
        ];
        apply_arm64_relocs(
            &mut code,
            0x1_0000_4000,
            &relocs,
            &exe,
            &FxHashMap::default(),
            &FxHashMap::default(),
            &FxHashMap::default(),
            None,
            None,
        )
        .expect("external TLVP slot should patch");

        // page_delta = (0x100040000 - 0x100004000) >> 12 = 0x3c -> immlo=0, immhi=0x0f
        assert_eq!(read_le_u32(&code, 0).unwrap(), 0x9000_01E0);
        // page_off = 0xc18 -> imm12 = 0xc18 >> 3 = 0x183; stays LDR (0xF94...)
        assert_eq!(read_le_u32(&code, 4).unwrap(), 0xF940_0000 | (0x183 << 10));

        // External slot MUST NOT accept an ADD instruction.
        let mut bad_add = 0x9100_0000u32.to_le_bytes().to_vec();
        let err = apply_arm64_relocs(
            &mut bad_add,
            0x1_0000_4000,
            &[tlv_reloc(0, macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12, "_ext_tl")],
            &exe,
            &FxHashMap::default(),
            &FxHashMap::default(),
            &FxHashMap::default(),
            None,
            None,
        )
        .unwrap_err();
        assert!(err.contains("requires 64-bit LDR"), "unexpected err: {err}");
    }

    #[test]
    fn tlv_reloc_rejects_ordinary_got_ambiguous_inline_adrp_and_malformed_inputs() {
        let mut exe = empty_exe();
        // Ordinary external GOT global (NOT in sym_addrs, NOT in stub_addrs, ONLY in got_addrs!).
        exe.got_addrs.insert("_ext_global".into(), 0x1_0004_0000);
        exe.sym_addrs.insert("_not_tls".into(), 0x1_0005_0000);
        exe.stub_addrs.insert("_printf".into(), 0x1_0000_8000);
        exe.tlv_var_addrs.insert("_ambig_local".into(), None);
        // Even if tlvp_addrs has a slot, poisoned tlv_var_addrs MUST still fail closed.
        exe.tlvp_addrs.insert("_ambig_local".into(), Some(0x1_0004_0010));
        // Poisoned indirect tlvp_addrs MUST fail closed even if tlv_var_addrs is valid.
        exe.tlvp_addrs.insert("_ambig_ptr".into(), None);
        exe.tlv_var_addrs
            .insert("_ambig_ptr".into(), Some(0x1_0005_0030));
        exe.tlv_var_addrs
            .insert("_misaligned_var".into(), Some(0x1_0005_0004));
        exe.tlvp_addrs
            .insert("_misaligned_ptr".into(), Some(0x1_0004_0004));
        exe.tlv_var_addrs.insert("_ok".into(), Some(0x1_0005_0018));

        for sym in [
            "_ext_global",
            "_not_tls",
            "_printf",
            "_ambig_local",
            "_ambig_ptr",
            "_misaligned_var",
            "_misaligned_ptr",
        ] {
            let r = tlv_reloc(0, macho::ARM64_RELOC_TLVP_LOAD_PAGE21, sym);
            assert!(
                apply_tlv_reloc(&r, 0x1_0000_1000, 0x9000_0000, &exe).is_err(),
                "expected {sym} to fail closed"
            );
        }

        // Wrong flags, addend, non-Symbol target, unaligned offset.
        let mut bad = tlv_reloc(0, macho::ARM64_RELOC_TLVP_LOAD_PAGE21, "_ok");
        bad.r_pcrel = false;
        assert!(apply_tlv_reloc(&bad, 0x1_0000_1000, 0x9000_0000, &exe).is_err());

        let mut bad = tlv_reloc(0, macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12, "_ok");
        bad.r_pcrel = true;
        assert!(apply_tlv_reloc(&bad, 0x1_0000_1000, 0xF940_0000, &exe).is_err());

        let mut bad = tlv_reloc(0, macho::ARM64_RELOC_TLVP_LOAD_PAGE21, "_ok");
        bad.r_length = 3;
        assert!(apply_tlv_reloc(&bad, 0x1_0000_1000, 0x9000_0000, &exe).is_err());

        let mut bad = tlv_reloc(0, macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12, "_ok");
        bad.addend = 8;
        assert!(apply_tlv_reloc(&bad, 0x1_0000_1000, 0xF940_0000, &exe).is_err());

        let mut bad = tlv_reloc(0, macho::ARM64_RELOC_TLVP_LOAD_PAGE21, "_ok");
        bad.target = ObjRelocTarget::LocalText("_ok".into());
        assert!(apply_tlv_reloc(&bad, 0x1_0000_1000, 0x9000_0000, &exe).is_err());

        let bad = tlv_reloc(2, macho::ARM64_RELOC_TLVP_LOAD_PAGE21, "_ok");
        assert!(apply_tlv_reloc(&bad, 0x1_0000_1002, 0x9000_0000, &exe).is_err());

        // Bad instruction encodings: ADR, ADRP xzr, nonzero inline immlo/immhi,
        // LDR xzr (would relax to SP!), LDR from SP, 32-bit LDR, nonzero inline imm12, ±4 GiB range.
        let p21 = tlv_reloc(0, macho::ARM64_RELOC_TLVP_LOAD_PAGE21, "_ok");
        assert!(apply_tlv_reloc(&p21, 0x1_0000_1000, 0x1000_0000, &exe).is_err()); // ADR
        assert!(apply_tlv_reloc(&p21, 0x1_0000_1000, 0x9000_001F, &exe).is_err()); // ADRP xzr
        assert!(apply_tlv_reloc(&p21, 0x1_0000_1000, 0xB000_0000, &exe).is_err()); // nonzero immlo
        assert!(apply_tlv_reloc(&p21, 0x1_0000_1000, 0x9000_0020, &exe).is_err()); // nonzero immhi
        assert!(apply_tlv_reloc(&p21, 0x2_8000_1000, 0x9000_0000, &exe).is_err()); // > ±4 GiB

        let p12 = tlv_reloc(0, macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12, "_ok");
        assert!(apply_tlv_reloc(&p12, 0x1_0000_1000, 0xF940_001F, &exe).is_err()); // LDR xzr, [x0]
        assert!(apply_tlv_reloc(&p12, 0x1_0000_1000, 0xF940_03E0, &exe).is_err()); // LDR x0, [sp]
        assert!(apply_tlv_reloc(&p12, 0x1_0000_1000, 0xB940_0000, &exe).is_err()); // 32-bit LDR w0
        assert!(apply_tlv_reloc(&p12, 0x1_0000_1000, 0xF940_0400, &exe).is_err()); // nonzero imm12
    }

    #[test]
    fn record_sym_poisons_ambiguous_tlv_regardless_of_order() {
        let mut syms = FxHashMap::default();
        let mut tlvs = FxHashMap::default();
        record_sym(&mut syms, &mut tlvs, "_a".into(), 0x1000, false);
        record_sym(&mut syms, &mut tlvs, "_a".into(), 0x2000, true);
        assert_eq!(tlvs.get("_a"), Some(&None));

        record_sym(&mut syms, &mut tlvs, "_b".into(), 0x2018, true);
        record_sym(&mut syms, &mut tlvs, "_b".into(), 0x1004, false);
        assert_eq!(tlvs.get("_b"), Some(&None));

        record_sym(&mut syms, &mut tlvs, "_c".into(), 0x2030, true);
        record_sym(&mut syms, &mut tlvs, "_c".into(), 0x2048, true);
        assert_eq!(tlvs.get("_c"), Some(&None));

        record_sym(&mut syms, &mut tlvs, "_plain".into(), 0x1008, false);
        assert!(!tlvs.contains_key("_plain"));
    }

    /// Build a synthetic ARM64 Mach-O executable with `__TEXT,__text`,
    /// `__DATA,__thread_vars` (`S_THREAD_LOCAL_VARIABLES`), and
    /// `__DATA,__thread_ptrs` (`S_THREAD_LOCAL_VARIABLE_POINTERS`).
    fn build_synthetic_tlv_exe(extra_pad_syms: usize, truncate_indirect: bool) -> Vec<u8> {
        let mut strtab = vec![0u8];
        let mut add_str = |s: &str| -> u32 {
            let off = strtab.len() as u32;
            strtab.extend_from_slice(s.as_bytes());
            strtab.push(0);
            off
        };

        let s_fn = add_str("_fn_a");
        let s_local_tlv = add_str("_local_tlv");
        let s_interior8 = add_str("_interior8");
        let s_interior16 = add_str("_interior16");
        let s_trunc_tlv = add_str("_trunc_tlv");
        let s_weak_only = add_str("_weak_only");
        let s_ambig_tlv = add_str("_ambig_tlv");
        let s_ext_tlv = add_str("_ext_tlv");
        let s_weak_both = add_str("_weak_both");
        let s_dup_ptr = add_str("_dup_ptr");
        let s_pad = add_str("_pad_sym");

        let text_va = 0x1_0000_0000u64;
        let data_va = 0x1_0000_4000u64;
        let tvars_va = data_va;
        let tptrs_va = data_va + 0x100;

        // __thread_vars size = 0x40 (64B): valid descriptors start at +0x00 and +0x18;
        // +0x08 and +0x10 are interior fields, +0x30 has only 16B left.
        let mut syms: Vec<(u32, u8, u8, u16, u64)> = vec![
            (s_fn, macho::N_SECT | macho::N_EXT, 1, 0, text_va + 0x1000),
            (s_local_tlv, macho::N_SECT, 2, 0, tvars_va),
            (s_interior8, macho::N_SECT, 2, 0, tvars_va + 0x08),
            (s_interior16, macho::N_SECT, 2, 0, tvars_va + 0x10),
            (s_trunc_tlv, macho::N_SECT, 2, 0, tvars_va + 0x30),
            (
                s_weak_only,
                macho::N_SECT | macho::N_EXT,
                2,
                macho::N_WEAK_DEF,
                tvars_va + 0x18,
            ),
            (s_ambig_tlv, macho::N_SECT, 2, 0, tvars_va + 0x18),
            (s_ext_tlv, macho::N_UNDF | macho::N_EXT, 0, 0, 0),
            (
                s_weak_both,
                macho::N_SECT | macho::N_EXT,
                2,
                macho::N_WEAK_DEF,
                tvars_va + 0x18,
            ),
            (s_dup_ptr, macho::N_UNDF | macho::N_EXT, 0, 0, 0),
        ];
        // Pad symbols so parallel LC_SYMTAB (>= 32,768) splits `_ambig_tlv` across chunks.
        for _ in 0..extra_pad_syms {
            syms.push((s_pad, macho::N_SECT, 1, 0, text_va + 0x1020));
        }
        // Second `_ambig_tlv` in __text placed at the end (different chunk when padded).
        syms.push((s_ambig_tlv, macho::N_SECT, 1, 0, text_va + 0x1010));

        // Indirect table: [7 (_ext_tlv), 8 (_weak_both), 9 (_dup_ptr), 9 (_dup_ptr)]
        let indirect_entries: [u32; 4] = [7, 8, 9, 9];

        let symoff = 0x5000usize;
        let symtab_bytes = syms.len() * 16;
        let indirectsymoff = symoff + symtab_bytes;
        let indirect_bytes = indirect_entries.len() * 4;
        let stroff = indirectsymoff + indirect_bytes;
        let total_size = ((stroff + strtab.len() + 0xFFF) & !0xFFF).max(0x8000);
        let mut buf = vec![0u8; total_size];

        for (i, &(strx, n_type, n_sect, n_desc, n_val)) in syms.iter().enumerate() {
            let o = symoff + i * 16;
            buf[o..o + 4].copy_from_slice(&strx.to_le_bytes());
            buf[o + 4] = n_type;
            buf[o + 5] = n_sect;
            buf[o + 6..o + 8].copy_from_slice(&n_desc.to_le_bytes());
            buf[o + 8..o + 16].copy_from_slice(&n_val.to_le_bytes());
        }
        for (i, &idx) in indirect_entries.iter().enumerate() {
            let o = indirectsymoff + i * 4;
            buf[o..o + 4].copy_from_slice(&idx.to_le_bytes());
        }
        buf[stroff..stroff + strtab.len()].copy_from_slice(&strtab);

        let put_sect = |buf: &mut [u8],
                        off: usize,
                        sect: &[u8],
                        seg: &[u8],
                        addr: u64,
                        size: u64,
                        foff: u32,
                        flags: u32,
                        res1: u32| {
            buf[off..off + sect.len()].copy_from_slice(sect);
            buf[off + 16..off + 16 + seg.len()].copy_from_slice(seg);
            buf[off + 32..off + 40].copy_from_slice(&addr.to_le_bytes());
            buf[off + 40..off + 48].copy_from_slice(&size.to_le_bytes());
            buf[off + 48..off + 52].copy_from_slice(&foff.to_le_bytes());
            buf[off + 64..off + 68].copy_from_slice(&flags.to_le_bytes());
            buf[off + 68..off + 72].copy_from_slice(&res1.to_le_bytes());
        };

        let mut pos = 32usize;
        let text_cmd_sz = 72 + 80;
        buf[pos..pos + 4].copy_from_slice(&macho::LC_SEGMENT_64.to_le_bytes());
        buf[pos + 4..pos + 8].copy_from_slice(&(text_cmd_sz as u32).to_le_bytes());
        buf[pos + 8..pos + 14].copy_from_slice(b"__TEXT");
        buf[pos + 24..pos + 32].copy_from_slice(&text_va.to_le_bytes());
        buf[pos + 32..pos + 40].copy_from_slice(&0x4000u64.to_le_bytes());
        buf[pos + 48..pos + 56].copy_from_slice(&0x4000u64.to_le_bytes());
        buf[pos + 64..pos + 68].copy_from_slice(&1u32.to_le_bytes());
        put_sect(
            &mut buf,
            pos + 72,
            b"__text",
            b"__TEXT",
            text_va + 0x1000,
            0x1000,
            0x1000,
            macho::S_REGULAR | macho::S_ATTR_PURE_INSTRUCTIONS,
            0,
        );
        pos += text_cmd_sz;

        let data_cmd_sz = 72 + 160;
        buf[pos..pos + 4].copy_from_slice(&macho::LC_SEGMENT_64.to_le_bytes());
        buf[pos + 4..pos + 8].copy_from_slice(&(data_cmd_sz as u32).to_le_bytes());
        buf[pos + 8..pos + 14].copy_from_slice(b"__DATA");
        buf[pos + 24..pos + 32].copy_from_slice(&data_va.to_le_bytes());
        buf[pos + 32..pos + 40].copy_from_slice(&0x1000u64.to_le_bytes());
        buf[pos + 40..pos + 48].copy_from_slice(&0x4000u64.to_le_bytes());
        buf[pos + 48..pos + 56].copy_from_slice(&0x1000u64.to_le_bytes());
        buf[pos + 64..pos + 68].copy_from_slice(&2u32.to_le_bytes());
        put_sect(
            &mut buf,
            pos + 72,
            b"__thread_vars",
            b"__DATA",
            tvars_va,
            0x40,
            0x4000,
            macho::S_THREAD_LOCAL_VARIABLES,
            0,
        );
        put_sect(
            &mut buf,
            pos + 72 + 80,
            b"__thread_ptrs",
            b"__DATA",
            tptrs_va,
            (indirect_entries.len() * 8) as u64,
            0x4100,
            macho::S_THREAD_LOCAL_VARIABLE_POINTERS,
            0,
        );
        pos += data_cmd_sz;

        let le_cmd_sz = 72;
        let le_size = (total_size - 0x5000) as u64;
        buf[pos..pos + 4].copy_from_slice(&macho::LC_SEGMENT_64.to_le_bytes());
        buf[pos + 4..pos + 8].copy_from_slice(&(le_cmd_sz as u32).to_le_bytes());
        buf[pos + 8..pos + 18].copy_from_slice(b"__LINKEDIT");
        buf[pos + 24..pos + 32].copy_from_slice(&(data_va + 0x1000).to_le_bytes());
        buf[pos + 32..pos + 40].copy_from_slice(&le_size.to_le_bytes());
        buf[pos + 40..pos + 48].copy_from_slice(&0x5000u64.to_le_bytes());
        buf[pos + 48..pos + 56].copy_from_slice(&le_size.to_le_bytes());
        pos += le_cmd_sz;

        buf[pos..pos + 4].copy_from_slice(&macho::LC_SYMTAB.to_le_bytes());
        buf[pos + 4..pos + 8].copy_from_slice(&24u32.to_le_bytes());
        buf[pos + 8..pos + 12].copy_from_slice(&(symoff as u32).to_le_bytes());
        buf[pos + 12..pos + 16].copy_from_slice(&(syms.len() as u32).to_le_bytes());
        buf[pos + 16..pos + 20].copy_from_slice(&(stroff as u32).to_le_bytes());
        buf[pos + 20..pos + 24].copy_from_slice(&(strtab.len() as u32).to_le_bytes());
        pos += 24;

        let reported_indirect = if truncate_indirect { 1u32 } else { indirect_entries.len() as u32 };
        buf[pos..pos + 4].copy_from_slice(&macho::LC_DYSYMTAB.to_le_bytes());
        buf[pos + 4..pos + 8].copy_from_slice(&80u32.to_le_bytes());
        buf[pos + 56..pos + 60].copy_from_slice(&(indirectsymoff as u32).to_le_bytes());
        buf[pos + 60..pos + 64].copy_from_slice(&reported_indirect.to_le_bytes());
        pos += 80;

        buf[0..4].copy_from_slice(&macho::MH_MAGIC_64.to_le_bytes());
        buf[4..8].copy_from_slice(&macho::CPU_TYPE_ARM64.to_le_bytes());
        buf[12..16].copy_from_slice(&macho::MH_EXECUTE.to_le_bytes());
        buf[16..20].copy_from_slice(&5u32.to_le_bytes());
        buf[20..24].copy_from_slice(&((pos - 32) as u32).to_le_bytes());
        buf
    }

    #[test]
    fn parse_executable_symidx_v3_and_parallel_scan_enforce_all_tlv_invariants() {
        let exe_bytes = build_synthetic_tlv_exe(0, false);
        let dir = std::env::temp_dir().join(format!("wz-arm64-tlv-symidx-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let symidx = dir.join("exe.prepared.symidx");
        write_symbol_index_for_binary(&exe_bytes, exe_bytes.len() as u64, &symidx).unwrap();

        let needed: FxHashSet<&[u8]> = [
            b"_local_tlv".as_slice(),
            b"_interior8".as_slice(),
            b"_interior16".as_slice(),
            b"_trunc_tlv".as_slice(),
            b"_weak_only".as_slice(),
            b"_ambig_tlv".as_slice(),
            b"_ext_tlv".as_slice(),
            b"_weak_both".as_slice(),
            b"_dup_ptr".as_slice(),
        ]
        .into_iter()
        .collect();

        // Prove SYMIDX v3 fast path actually executes (no silent fallback to LC_SYMTAB).
        #[cfg(unix)]
        {
            let mut s_addrs = FxHashMap::default();
            let mut t_slots = FxHashMap::default();
            let mut tlv_vars = FxHashMap::default();
            let (mut symoff, mut nsyms, mut stroff, mut strsize) = (0usize, 0usize, 0usize, 0usize);
            let ncmds = u32::from_le_bytes(exe_bytes[16..20].try_into().unwrap());
            let mut pos = 32usize;
            for _ in 0..ncmds {
                let cmd = u32::from_le_bytes(exe_bytes[pos..pos + 4].try_into().unwrap());
                let cmdsize = u32::from_le_bytes(exe_bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
                if cmd == macho::LC_SYMTAB {
                    symoff = u32::from_le_bytes(exe_bytes[pos + 8..pos + 12].try_into().unwrap()) as usize;
                    nsyms = u32::from_le_bytes(exe_bytes[pos + 12..pos + 16].try_into().unwrap()) as usize;
                    stroff = u32::from_le_bytes(exe_bytes[pos + 16..pos + 20].try_into().unwrap()) as usize;
                    strsize = u32::from_le_bytes(exe_bytes[pos + 20..pos + 24].try_into().unwrap()) as usize;
                    break;
                }
                pos += cmdsize;
            }
            let dummy_sects = [
                SectInfo {
                    segname: "__TEXT".into(),
                    sectname: "__text".into(),
                    addr: 0x1_0000_1000,
                    size: 0x1000,
                    offset: 0x1000,
                    flags: macho::S_REGULAR,
                    reserved1: 0,
                    reserved2: 0,
                },
                SectInfo {
                    segname: "__DATA".into(),
                    sectname: "__thread_vars".into(),
                    addr: 0x1_0000_4000,
                    size: 0x40,
                    offset: 0x4000,
                    flags: macho::S_THREAD_LOCAL_VARIABLES,
                    reserved1: 0,
                    reserved2: 0,
                },
            ];
            assert!(lookup_needed_via_symbol_index(
                &exe_bytes,
                &symidx,
                symoff,
                nsyms,
                stroff,
                strsize,
                0x1_0000_1000,
                0x1000,
                &dummy_sects,
                &needed,
                &mut s_addrs,
                &mut t_slots,
                &mut tlv_vars,
            ));
            assert_eq!(tlv_vars.get("_local_tlv"), Some(&Some(0x1_0000_4000)));
            assert!(!tlv_vars.contains_key("_interior8"));
            assert!(!tlv_vars.contains_key("_interior16"));
            assert!(!tlv_vars.contains_key("_weak_only"));
            assert_eq!(tlv_vars.get("_ambig_tlv"), Some(&None));
        }

        // Check sequential LC_SYMTAB, SYMIDX v3, AND forced parallel LC_SYMTAB (>= 32,768 syms).
        let big_exe_bytes = build_synthetic_tlv_exe(33_000, false);
        let cases: [(&[u8], Option<&std::path::Path>); 3] = [
            (&exe_bytes, None),
            (&exe_bytes, Some(symidx.as_path())),
            (&big_exe_bytes, None),
        ];
        for (bytes, idx_opt) in cases {
            let exe = parse_executable_needed(bytes, Some(&needed), idx_opt).unwrap();
            assert_eq!(exe.tlv_var_addrs.get("_local_tlv"), Some(&Some(0x1_0000_4000)));
            assert!(!exe.tlv_var_addrs.contains_key("_interior8"));
            assert!(!exe.tlv_var_addrs.contains_key("_interior16"));
            assert!(!exe.tlv_var_addrs.contains_key("_trunc_tlv"));
            assert!(!exe.tlv_var_addrs.contains_key("_weak_only"));
            assert_eq!(exe.tlv_var_addrs.get("_ambig_tlv"), Some(&None));
            assert_eq!(exe.tlvp_addrs.get("_ext_tlv"), Some(&Some(0x1_0000_4100)));
            assert_eq!(exe.tlvp_addrs.get("_weak_both"), Some(&Some(0x1_0000_4108)));
            // Distinct slots for `_dup_ptr` (0x4110 and 0x4118) MUST be poisoned!
            assert_eq!(exe.tlvp_addrs.get("_dup_ptr"), Some(&None));
            assert!(
                resolve_tlv_target(
                    &tlv_reloc(0, macho::ARM64_RELOC_TLVP_LOAD_PAGE21, "_dup_ptr"),
                    &exe
                )
                .is_err()
            );
            assert!(
                resolve_tlv_target(
                    &tlv_reloc(0, macho::ARM64_RELOC_TLVP_LOAD_PAGE21, "_weak_only"),
                    &exe
                )
                .is_err()
            );
        }

        // Even when every needed symbol is in `sym_addrs` (`skip_indirect == true`),
        // weak `_weak_both` still resolves via `__thread_ptrs` (`IndirectSlot`).
        let only_weak: FxHashSet<&[u8]> = [b"_weak_both".as_slice()].into_iter().collect();
        let exe = parse_executable_needed(&exe_bytes, Some(&only_weak), Some(&symidx)).unwrap();
        assert_eq!(
            resolve_tlv_target(
                &tlv_reloc(0, macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12, "_weak_both"),
                &exe
            )
            .unwrap(),
            TlvTarget::IndirectSlot(0x1_0000_4108)
        );

        // Truncated indirect table with non-empty `__thread_ptrs` MUST fail closed.
        let trunc_bytes = build_synthetic_tlv_exe(0, true);
        assert!(parse_executable_needed(&trunc_bytes, Some(&only_weak), None).is_err());

        // Malformed indirect sentinel values (0x8000_0001 / 0xFFFF_FFFF) MUST fail closed.
        for bad_sentinel in [0x8000_0001u32, 0xFFFF_FFFFu32] {
            let mut bad_ind = exe_bytes.clone();
            let ind_off = 0x5000 + 11 * 16;
            bad_ind[ind_off..ind_off + 4].copy_from_slice(&bad_sentinel.to_le_bytes());
            assert!(
                parse_executable_needed(&bad_ind, Some(&needed), None).is_err(),
                "expected malformed sentinel {bad_sentinel:#x} to fail closed"
            );
        }

        // Unterminated string-table name inside `strsize` MUST fail closed even if bytes after `strsize` are 0.
        {
            let mut bad_str = exe_bytes.clone();
            // Locate LC_SYMTAB and shrink `strsize` to stop right inside `_ext_tlv` before its NUL.
            let ncmds = u32::from_le_bytes(bad_str[16..20].try_into().unwrap());
            let mut pos = 32usize;
            for _ in 0..ncmds {
                let cmd = u32::from_le_bytes(bad_str[pos..pos + 4].try_into().unwrap());
                let cmdsize = u32::from_le_bytes(bad_str[pos + 4..pos + 8].try_into().unwrap()) as usize;
                if cmd == macho::LC_SYMTAB {
                    let symoff = u32::from_le_bytes(bad_str[pos + 8..pos + 12].try_into().unwrap()) as usize;
                    let ext_strx = u32::from_le_bytes(bad_str[symoff + 7 * 16..symoff + 7 * 16 + 4].try_into().unwrap());
                    // Cut strsize 3 bytes into `_ext_tlv` (before its NUL).
                    bad_str[pos + 20..pos + 24].copy_from_slice(&(ext_strx + 3).to_le_bytes());
                    break;
                }
                pos += cmdsize;
            }
            assert!(
                parse_executable_needed(&bad_str, Some(&needed), None).is_err(),
                "expected unterminated string-table entry to fail closed"
            );
        }

        // Stale SYMIDX whose backing binary changed `_local_tlv`'s `n_desc` to `N_WEAK_DEF`
        // OR renamed another symbol to `_local_tlv` (introducing ambiguity) without changing
        // layout MUST invalidate SYMIDX via the BLAKE3 symtab+strtab digest!
        #[cfg(unix)]
        {
            let mut mutated = exe_bytes.clone();
            mutated[0x5016..0x5018].copy_from_slice(&macho::N_WEAK_DEF.to_le_bytes());
            let exe = parse_executable_needed(&mutated, Some(&needed), Some(&symidx)).unwrap();
            assert!(
                !exe.tlv_var_addrs.contains_key("_local_tlv"),
                "stale SYMIDX must not relax descriptor mutated to N_WEAK_DEF"
            );

            // Mutate sym 0 (`_fn_a`) n_strx to point to `_local_tlv`'s string offset!
            let mut renamed = exe_bytes.clone();
            let local_strx = u32::from_le_bytes(renamed[0x5010..0x5014].try_into().unwrap());
            renamed[0x5000..0x5004].copy_from_slice(&local_strx.to_le_bytes());
            let exe = parse_executable_needed(&renamed, Some(&needed), Some(&symidx)).unwrap();
            assert_eq!(
                exe.tlv_var_addrs.get("_local_tlv"),
                Some(&None),
                "stale SYMIDX must detect renamed duplicate symbol and poison _local_tlv"
            );
        }

        // Indirect `__thread_ptrs` entry targeting an ordinary `__TEXT,__text` symbol (`_fn_a`, sym 0)
        // MUST fail closed!
        {
            let mut bad_target = exe_bytes.clone();
            let ind_off = 0x5000 + 11 * 16;
            bad_target[ind_off..ind_off + 4].copy_from_slice(&0u32.to_le_bytes());
            assert!(
                parse_executable_needed(&bad_target, Some(&needed), None).is_err(),
                "expected __thread_ptrs referencing non-TLS _fn_a to fail closed"
            );
        }

        // Unterminated local TLV name at end of `strsize` MUST NOT resolve `_local_tlv`.
        {
            let mut trunc_str = exe_bytes.clone();
            let ncmds = u32::from_le_bytes(trunc_str[16..20].try_into().unwrap());
            let mut pos = 32usize;
            for _ in 0..ncmds {
                let cmd = u32::from_le_bytes(trunc_str[pos..pos + 4].try_into().unwrap());
                let cmdsize = u32::from_le_bytes(trunc_str[pos + 4..pos + 8].try_into().unwrap()) as usize;
                if cmd == macho::LC_SYMTAB {
                    let symoff = u32::from_le_bytes(trunc_str[pos + 8..pos + 12].try_into().unwrap()) as usize;
                    let local_strx = u32::from_le_bytes(trunc_str[symoff + 16..symoff + 20].try_into().unwrap());
                    // End strsize right at the end of `_local_tlv` (excluding its NUL byte).
                    trunc_str[pos + 20..pos + 24]
                        .copy_from_slice(&(local_strx + "_local_tlv".len() as u32).to_le_bytes());
                    break;
                }
                pos += cmdsize;
            }
            // Also zero __thread_ptrs size so we test local descriptor parsing directly.
            let mut pos = 32usize;
            for _ in 0..ncmds {
                let cmd = u32::from_le_bytes(trunc_str[pos..pos + 4].try_into().unwrap());
                let cmdsize = u32::from_le_bytes(trunc_str[pos + 4..pos + 8].try_into().unwrap()) as usize;
                if cmd == macho::LC_SEGMENT_64 && &trunc_str[pos + 8..pos + 14] == b"__DATA" {
                    let s2 = pos + 72 + 80;
                    trunc_str[s2 + 40..s2 + 48].copy_from_slice(&0u64.to_le_bytes());
                    break;
                }
                pos += cmdsize;
            }
            let exe = parse_executable_needed(&trunc_str, Some(&needed), None).unwrap();
            assert!(!exe.tlv_var_addrs.contains_key("_local_tlv"));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_object_file_rejects_malformed_and_uncovered_tlv_relocs() {
        let make_obj = |fn_addr: u64,
                        sym_n_type: u8,
                        sym_n_sect: u8,
                        sym_n_val: u64,
                        relocs: &[(u32, u32)]|
         -> Vec<u8> {
            let mut buf = vec![0u8; 0x1000];
            let strtab = b"\0_f\0_tl\0";
            let text_off = 0x400usize;
            buf[text_off..text_off + 4].copy_from_slice(&0x9000_0000u32.to_le_bytes());
            buf[text_off + 4..text_off + 8].copy_from_slice(&0xF940_0000u32.to_le_bytes());
            let reloff = 0x500usize;
            for (i, &(r_addr, r_info)) in relocs.iter().enumerate() {
                buf[reloff + i * 8..reloff + i * 8 + 4].copy_from_slice(&r_addr.to_le_bytes());
                buf[reloff + i * 8 + 4..reloff + i * 8 + 8].copy_from_slice(&r_info.to_le_bytes());
            }
            let symoff = 0x600usize;
            // sym 0: _f in sect 1 at fn_addr
            buf[symoff..symoff + 4].copy_from_slice(&1u32.to_le_bytes());
            buf[symoff + 4] = macho::N_SECT | macho::N_EXT;
            buf[symoff + 5] = 1;
            buf[symoff + 8..symoff + 16].copy_from_slice(&fn_addr.to_le_bytes());
            // sym 1: _tl
            buf[symoff + 16..symoff + 20].copy_from_slice(&4u32.to_le_bytes());
            buf[symoff + 20] = sym_n_type;
            buf[symoff + 21] = sym_n_sect;
            buf[symoff + 24..symoff + 32].copy_from_slice(&sym_n_val.to_le_bytes());
            let stroff = 0x700usize;
            buf[stroff..stroff + strtab.len()].copy_from_slice(strtab);

            let mut pos = 32usize;
            let seg_sz = 72 + 80;
            buf[pos..pos + 4].copy_from_slice(&macho::LC_SEGMENT_64.to_le_bytes());
            buf[pos + 4..pos + 8].copy_from_slice(&(seg_sz as u32).to_le_bytes());
            buf[pos + 64..pos + 68].copy_from_slice(&1u32.to_le_bytes());
            let s = pos + 72;
            buf[s..s + 6].copy_from_slice(b"__text");
            buf[s + 16..s + 22].copy_from_slice(b"__TEXT");
            buf[s + 40..s + 48].copy_from_slice(&8u64.to_le_bytes());
            buf[s + 48..s + 52].copy_from_slice(&(text_off as u32).to_le_bytes());
            buf[s + 56..s + 60].copy_from_slice(&(reloff as u32).to_le_bytes());
            buf[s + 60..s + 64].copy_from_slice(&(relocs.len() as u32).to_le_bytes());
            pos += seg_sz;

            buf[pos..pos + 4].copy_from_slice(&macho::LC_SYMTAB.to_le_bytes());
            buf[pos + 4..pos + 8].copy_from_slice(&24u32.to_le_bytes());
            buf[pos + 8..pos + 12].copy_from_slice(&(symoff as u32).to_le_bytes());
            buf[pos + 12..pos + 16].copy_from_slice(&2u32.to_le_bytes());
            buf[pos + 16..pos + 20].copy_from_slice(&(stroff as u32).to_le_bytes());
            buf[pos + 20..pos + 24].copy_from_slice(&(strtab.len() as u32).to_le_bytes());
            pos += 24;

            buf[0..4].copy_from_slice(&macho::MH_MAGIC_64.to_le_bytes());
            buf[4..8].copy_from_slice(&macho::CPU_TYPE_ARM64.to_le_bytes());
            buf[12..16].copy_from_slice(&macho::MH_OBJECT.to_le_bytes());
            buf[16..20].copy_from_slice(&2u32.to_le_bytes());
            buf[20..24].copy_from_slice(&((pos - 32) as u32).to_le_bytes());
            buf
        };

        let r_info = |sym: u32, pcrel: bool, len: u32, ext: bool, rtype: u8| -> u32 {
            (sym & 0x00FF_FFFF)
                | ((pcrel as u32) << 24)
                | ((len & 3) << 25)
                | ((ext as u32) << 27)
                | ((rtype as u32) << 28)
        };

        let ok = make_obj(
            0,
            macho::N_UNDF | macho::N_EXT,
            0,
            0,
            &[
                (0, r_info(1, true, 2, true, macho::ARM64_RELOC_TLVP_LOAD_PAGE21)),
                (4, r_info(1, false, 2, true, macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12)),
            ],
        );
        assert!(parse_object_file(&ok, false).is_ok());

        // Non-extern, .o-defined N_SECT, N_COMM, paired ADDEND, past-end, and pre-function spans all fail closed.
        for bad in [
            make_obj(0, macho::N_UNDF | macho::N_EXT, 0, 0, &[(0, r_info(1, true, 2, false, macho::ARM64_RELOC_TLVP_LOAD_PAGE21))]),
            make_obj(0, macho::N_SECT | macho::N_EXT, 1, 0, &[(0, r_info(1, true, 2, true, macho::ARM64_RELOC_TLVP_LOAD_PAGE21))]),
            make_obj(0, macho::N_UNDF | macho::N_EXT, 0, 24, &[(0, r_info(1, true, 2, true, macho::ARM64_RELOC_TLVP_LOAD_PAGE21))]),
            make_obj(0, macho::N_UNDF | macho::N_EXT, 0, 0, &[
                (0, r_info(0, false, 2, false, macho::ARM64_RELOC_ADDEND)),
                (0, r_info(1, true, 2, true, macho::ARM64_RELOC_TLVP_LOAD_PAGE21)),
            ]),
            make_obj(0, macho::N_UNDF | macho::N_EXT, 0, 0, &[
                (0, r_info(1, true, 2, true, macho::ARM64_RELOC_TLVP_LOAD_PAGE21)),
                (8, r_info(1, false, 2, true, macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12)),
            ]),
            make_obj(4, macho::N_UNDF | macho::N_EXT, 0, 0, &[
                (0, r_info(1, true, 2, true, macho::ARM64_RELOC_TLVP_LOAD_PAGE21)),
            ]),
        ] {
            assert!(parse_object_file(&bad, false).is_err());
        }

        // Duplicate `__TEXT,__text` sections MUST fail closed (never silently drop first section's relocs).
        let mut dup_text = vec![0u8; 0x1000];
        let seg_sz = 72 + 160;
        dup_text[0..4].copy_from_slice(&macho::MH_MAGIC_64.to_le_bytes());
        dup_text[4..8].copy_from_slice(&macho::CPU_TYPE_ARM64.to_le_bytes());
        dup_text[12..16].copy_from_slice(&macho::MH_OBJECT.to_le_bytes());
        dup_text[16..20].copy_from_slice(&1u32.to_le_bytes());
        dup_text[20..24].copy_from_slice(&(seg_sz as u32).to_le_bytes());
        dup_text[32..36].copy_from_slice(&macho::LC_SEGMENT_64.to_le_bytes());
        dup_text[36..40].copy_from_slice(&(seg_sz as u32).to_le_bytes());
        dup_text[32 + 64..32 + 68].copy_from_slice(&2u32.to_le_bytes());
        for s_i in 0..2 {
            let s = 32 + 72 + s_i * 80;
            dup_text[s..s + 6].copy_from_slice(b"__text");
            dup_text[s + 16..s + 22].copy_from_slice(b"__TEXT");
        }
        assert!(parse_object_file(&dup_text, false).is_err());

        // Object symbol with unterminated string-table entry MUST fail closed (never merge function spans).
        let mut bad_obj_str = ok.clone();
        // LC_SYMTAB is at offset 32 + 72 + 80 = 184; shrink strsize so `_tl` lacks its NUL terminator.
        bad_obj_str[184 + 20..184 + 24].copy_from_slice(&6u32.to_le_bytes());
        assert!(parse_object_file(&bad_obj_str, false).is_err());
    }

    /// Real Apple Silicon end-to-end C fixture verifying:
    /// 1. Local `__DATA,__thread_vars` (`S_THREAD_LOCAL_VARIABLES`, relaxed `LDR -> ADD`)
    ///    patches via `SYMIDX` v3 and executes cleanly across two pthreads.
    /// 2. Ordinary external dylib GOT global targeted by `TLVP_LOAD_*` fails closed.
    /// 3. Brand-new `_Thread_local` defined in delta `.o` and unknown extern TLS fail closed.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn real_macos_arm64_c_local_tlv_and_got_fail_closed() {
        use std::process::Command;

        let dir = std::env::temp_dir().join(format!("wz-arm64-tlv-c-e2e-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let dylib_c = dir.join("ext_global.c");
        std::fs::write(&dylib_c, "#include <stdint.h>\nuint64_t ext_global = 999;\n").unwrap();
        let dylib = dir.join("libext_global.dylib");
        assert!(
            Command::new("cc")
                .args(["-O0", "-dynamiclib", "-install_name", "@rpath/libext_global.dylib", "-o"])
                .arg(&dylib)
                .arg(&dylib_c)
                .status()
                .expect("cc dylib")
                .success()
        );

        let base_c = dir.join("tls_base.c");
        std::fs::write(
            &base_c,
            r#"
            #include <stdint.h>
            #include <stdio.h>
            #include <pthread.h>

            _Thread_local uint64_t existing_tl = 100;
            extern uint64_t ext_global;

            __attribute__((noinline))
            uint64_t compute_tl(uint64_t delta) {
                existing_tl += delta;
                return existing_tl + (ext_global & 0);
            }

            static void *worker(void *arg) {
                (void)arg;
                uint64_t a = compute_tl(5);
                uint64_t b = compute_tl(7);
                return (void *)(uintptr_t)(a * 1000 + b);
            }

            int main(void) {
                uint64_t m1 = compute_tl(1);
                uint64_t m2 = compute_tl(2);
                pthread_t th;
                void *res = NULL;
                pthread_create(&th, NULL, worker, NULL);
                pthread_join(th, &res);
                printf("%llu,%llu,%llu\n",
                       (unsigned long long)m1,
                       (unsigned long long)m2,
                       (unsigned long long)(uintptr_t)res);
                return 0;
            }
            "#,
        )
        .unwrap();

        let base_exe = dir.join("tls_app");
        assert!(
            Command::new("cc")
                .args(["-O0", "-Wl,-headerpad,0x200"])
                .arg(format!("-Wl,-rpath,{}", dir.display()))
                .arg("-o")
                .arg(&base_exe)
                .arg(&base_c)
                .arg(&dylib)
                .status()
                .expect("cc base_exe")
                .success()
        );

        let out0 = Command::new(&base_exe).output().expect("run base");
        assert!(out0.status.success());
        assert_eq!(String::from_utf8_lossy(&out0.stdout).trim(), "101,103,105112");

        let prep = dir.join("tls_app.prepared");
        assert!(prepare_patchable_base(&base_exe, &prep).unwrap());
        let symidx = prep.with_extension("prepared.symidx");
        assert!(symidx.is_file());

        let delta_c = dir.join("tls_delta.c");
        std::fs::write(
            &delta_c,
            r#"
            #include <stdint.h>
            extern _Thread_local uint64_t existing_tl;

            __attribute__((noinline))
            uint64_t compute_tl(uint64_t delta) {
                existing_tl += delta * 10;
                return existing_tl + 1;
            }
            "#,
        )
        .unwrap();
        let delta_o = dir.join("tls_delta.o");
        assert!(
            Command::new("cc")
                .args(["-O0", "-c", "-o"])
                .arg(&delta_o)
                .arg(&delta_c)
                .status()
                .expect("cc delta_o")
                .success()
        );

        let parsed = parse_object_file(&std::fs::read(&delta_o).unwrap(), false).unwrap();
        let reloc_types: Vec<u8> = parsed
            .funcs
            .iter()
            .flat_map(|f| f.relocs.iter().map(|r| r.r_type))
            .collect();
        assert!(reloc_types.contains(&macho::ARM64_RELOC_TLVP_LOAD_PAGE21));
        assert!(reloc_types.contains(&macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12));

        let work = dir.join("tls_app_patched");
        std::fs::copy(&prep, &work).unwrap();
        let outcome = patch_macho_arm64_with_roots_and_symbol_index(
            &work,
            &[delta_o.as_path()],
            &["_compute_tl"],
            Some(&symidx),
            false,
        )
        .unwrap();
        assert!(matches!(outcome, PatchOutcome::Patched(_)), "got {outcome:?}");

        let out1 = Command::new(&work).output().expect("run patched");
        assert!(
            out1.status.success(),
            "patched binary failed: {:?} stderr={}",
            out1.status,
            String::from_utf8_lossy(&out1.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out1.stdout).trim(), "111,131,151221");

        // Negative 1: misdeclaring ordinary external GOT global as `_Thread_local` MUST fail closed!
        let bad_got_c = dir.join("bad_got_tl.c");
        std::fs::write(
            &bad_got_c,
            r#"
            #include <stdint.h>
            extern _Thread_local uint64_t ext_global;
            __attribute__((noinline))
            uint64_t compute_tl(uint64_t delta) { return ext_global + delta; }
            "#,
        )
        .unwrap();
        let bad_got_o = dir.join("bad_got_tl.o");
        assert!(
            Command::new("cc")
                .args(["-O0", "-c", "-o"])
                .arg(&bad_got_o)
                .arg(&bad_got_c)
                .status()
                .unwrap()
                .success()
        );
        let before = std::fs::read(&work).unwrap();
        let fb_got = patch_macho_arm64_with_roots_and_symbol_index(
            &work,
            &[bad_got_o.as_path()],
            &["_compute_tl"],
            Some(&symidx),
            false,
        )
        .unwrap();
        assert!(
            matches!(fb_got, PatchOutcome::Fallback(ref msg) if msg.contains("unresolved TLV symbol")),
            "ordinary GOT global must fail closed, got {fb_got:?}"
        );
        assert_eq!(std::fs::read(&work).unwrap(), before);

        // Negative 2: brand-new `_Thread_local` defined in delta `.o` MUST fail closed.
        let new_tl_c = dir.join("new_tl.c");
        std::fs::write(
            &new_tl_c,
            r#"
            #include <stdint.h>
            _Thread_local uint64_t brand_new_tl = 77;
            __attribute__((noinline))
            uint64_t compute_tl(uint64_t delta) { brand_new_tl += delta; return brand_new_tl; }
            "#,
        )
        .unwrap();
        let new_tl_o = dir.join("new_tl.o");
        assert!(
            Command::new("cc")
                .args(["-O0", "-c", "-o"])
                .arg(&new_tl_o)
                .arg(&new_tl_c)
                .status()
                .unwrap()
                .success()
        );
        let fb_new =
            patch_macho_arm64_with_roots(&work, &[new_tl_o.as_path()], &["_compute_tl"]).unwrap();
        assert!(matches!(fb_new, PatchOutcome::Fallback(_)), "got {fb_new:?}");
        assert_eq!(std::fs::read(&work).unwrap(), before);

        // Negative 3: unknown extern TLS symbol MUST fail closed.
        let unk_tl_c = dir.join("unk_tl.c");
        std::fs::write(
            &unk_tl_c,
            r#"
            #include <stdint.h>
            extern _Thread_local uint64_t nonexistent_tl;
            __attribute__((noinline))
            uint64_t compute_tl(uint64_t delta) { return nonexistent_tl + delta; }
            "#,
        )
        .unwrap();
        let unk_tl_o = dir.join("unk_tl.o");
        assert!(
            Command::new("cc")
                .args(["-O0", "-c", "-o"])
                .arg(&unk_tl_o)
                .arg(&unk_tl_c)
                .status()
                .unwrap()
                .success()
        );
        let fb_unk =
            patch_macho_arm64_with_roots(&work, &[unk_tl_o.as_path()], &["_compute_tl"]).unwrap();
        assert!(
            matches!(fb_unk, PatchOutcome::Fallback(ref msg) if msg.contains("unresolved TLV symbol")),
            "got {fb_unk:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Real Apple Silicon Rust fixture compiled with `rustc`:
    /// patches a prepared Rust executable with a `rustc --emit=obj` delta object
    /// whose function calls `HashMap::new()` (emitting `ARM64_RELOC_TLVP_LOAD_PAGE21`
    /// and `PAGEOFF12` against `std::hash::random::RandomState::new::KEYS`) and
    /// executes the patched binary across two threads.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn real_macos_arm64_rustc_hashmap_keys_tlv_patch_and_execute() {
        use std::process::Command;

        let dir =
            std::env::temp_dir().join(format!("wz-arm64-tlv-rust-e2e-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let base_rs = dir.join("base.rs");
        std::fs::write(
            &base_rs,
            r#"
            use std::collections::HashMap;

            #[unsafe(no_mangle)]
            #[inline(never)]
            pub extern "C" fn compute_map(x: u64) -> u64 {
                let mut m: HashMap<u64, u64> = HashMap::new();
                m.insert(1, x + 10);
                *m.get(&1).unwrap()
            }

            fn main() {
                let a = compute_map(5);
                let b = std::thread::spawn(|| compute_map(9)).join().unwrap();
                println!("{a},{b}");
            }
            "#,
        )
        .unwrap();

        let base_exe = dir.join("rust_tls_app");
        let st = Command::new("rustc")
            .args([
                "--edition=2024",
                "-C",
                "link-arg=-Wl,-headerpad,0x200",
                "-o",
            ])
            .arg(&base_exe)
            .arg(&base_rs)
            .status()
            .expect("rustc base_exe");
        assert!(st.success(), "rustc failed building base_exe");

        let out0 = Command::new(&base_exe).output().expect("run rust base");
        assert!(out0.status.success());
        assert_eq!(String::from_utf8_lossy(&out0.stdout).trim(), "15,19");

        let prep = dir.join("rust_tls_app.prepared");
        assert!(prepare_patchable_base(&base_exe, &prep).unwrap());
        let symidx = prep.with_extension("prepared.symidx");
        assert!(symidx.is_file());

        // Real rustc-compiled delta object calling `HashMap::new()` -> emits
        // ARM64_RELOC_TLVP_LOAD_PAGE21 (8) + PAGEOFF12 (9) for `RandomState::new::KEYS`.
        let delta_rs = dir.join("delta.rs");
        std::fs::write(
            &delta_rs,
            r#"
            use std::collections::HashMap;

            #[unsafe(no_mangle)]
            #[inline(never)]
            pub extern "C" fn compute_map(x: u64) -> u64 {
                let mut m: HashMap<u64, u64> = HashMap::new();
                m.insert(1, x.wrapping_mul(100));
                m.insert(2, 7);
                m.get(&1).copied().unwrap_or(0).wrapping_add(m.get(&2).copied().unwrap_or(0))
            }
            "#,
        )
        .unwrap();
        let delta_o = dir.join("delta.o");
        let st = Command::new("rustc")
            .args([
                "--edition=2024",
                "--crate-type=lib",
                "--crate-name=rust_tls_delta",
                "--emit=obj",
                "-C",
                "panic=abort",
                "-o",
            ])
            .arg(&delta_o)
            .arg(&delta_rs)
            .status()
            .expect("rustc delta.o");
        assert!(st.success(), "rustc failed building delta.o");

        let parsed = parse_object_file(&std::fs::read(&delta_o).unwrap(), false).unwrap();
        let reloc_types: Vec<u8> = parsed
            .funcs
            .iter()
            .flat_map(|f| f.relocs.iter().map(|r| r.r_type))
            .collect();
        assert!(
            reloc_types.contains(&macho::ARM64_RELOC_TLVP_LOAD_PAGE21),
            "expected rustc delta.o to emit ARM64_RELOC_TLVP_LOAD_PAGE21"
        );
        assert!(
            reloc_types.contains(&macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12),
            "expected rustc delta.o to emit ARM64_RELOC_TLVP_LOAD_PAGEOFF12"
        );

        let work = dir.join("rust_tls_app_patched");
        std::fs::copy(&prep, &work).unwrap();
        let outcome = patch_macho_arm64_with_roots_and_symbol_index(
            &work,
            &[delta_o.as_path()],
            &["_compute_map"],
            Some(&symidx),
            false,
        )
        .unwrap();
        assert!(
            matches!(outcome, PatchOutcome::Patched(_)),
            "expected real rustc HashMap::new() delta to patch cleanly, got {outcome:?}"
        );

        let out1 = Command::new(&work).output().expect("run patched rust bin");
        assert!(
            out1.status.success(),
            "patched rust binary failed: {:?} stderr={}",
            out1.status,
            String::from_utf8_lossy(&out1.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out1.stdout).trim(), "507,907");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
