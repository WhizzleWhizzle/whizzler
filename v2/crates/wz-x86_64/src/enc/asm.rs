//! High-level x86-64 function assembler (`07-wz-x86_64.md` §1, §3.4, §5, §6 Gate G1).
//!
//! Zero `unsafe` code. Wraps [`Encoder`] with label management, iterative
//! short/near branch relaxation, deduplicated aligned constant pools,
//! PIC 32-bit relative jump tables, patchable prologue enforcement
//! (`wz-patcher` contract), and exact `wz_obj::Relocation` translation across
//! ELF64, Mach-O 64, and PE/COFF 64.

use core::ops::{Deref, DerefMut};

use wz_obj::{ObjSymbolId, RelocKind, Relocation};
use wz_target::ObjectFormat;

use crate::enc::branch_peephole::{RelaxableJump, SavedFenwick, run_branch_peephole};
use crate::enc::encode::{EncodeError, Encoder, PendingFixup, RelocFixup};
use crate::enc::regs::{Gpr, GprSize, LabelId, SymRef, SymReloc};

/// Deduplicated function-local constant pool entry emitted after the function body.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ConstantPoolEntry {
    pub label: LabelId,
    pub align: u32,
    pub bytes: Vec<u8>,
}

/// PIC 32-bit relative jump table emitted after the function body (4-byte aligned,
/// zero text relocations). Each entry stores `(target_off - table_off) as i32`.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct JumpTableDef {
    pub label: LabelId,
    pub targets: Vec<LabelId>,
}

/// Finalized machine-code buffer, object relocations, required alignment, and resolved label offsets.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AssembledCode {
    pub bytes: Vec<u8>,
    pub relocs: Vec<Relocation>,
    pub align: u32,
    pub label_offsets: Vec<u32>,
    /// Byte offset where executable instructions end (before any inline const pool / jump table).
    pub code_end: u32,
}

/// PC-relative fixup referencing an externalized constant pool entry (`pool_idx`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct ExternalConstPoolFixup {
    pub offset: u32,
    pub pool_idx: u32,
    pub addend: i32,
    pub imm_bytes: u8,
}

/// Finalized machine code with constant pool entries separated out of `.text` so the
/// module compiler can deduplicate and emit them into `.rodata` / literal sections.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AssembledCodeSplit {
    pub code: AssembledCode,
    pub const_pool: Vec<ConstantPoolEntry>,
    pub const_pool_fixups: Vec<ExternalConstPoolFixup>,
}

/// Stateful x86-64 function assembler built on top of [`Encoder`].
#[derive(Clone, Debug, Default)]
pub struct Assembler {
    enc: Encoder,
    /// Bound byte offsets for code labels (`None` until bound or placed in pool/JT).
    labels: Vec<Option<u32>>,
    /// Parallel to `labels`: `true` for non-branch observation labels (debug lines, CFI,
    /// EH call sites) that must be remapped across relaxation/shifts without triggering
    /// patchable-prologue NOP prepending.
    marker_labels: Vec<bool>,
    /// Parallel to `labels`: `code_aligns.len()` at the moment `bind_label` was called,
    /// separating labels bound before vs after an aligned code label at the same byte offset.
    label_align_epoch: Vec<u32>,
    /// Requested post-relaxation multi-byte NOP code alignments `(orig_off, align)`.
    code_aligns: Vec<(u32, u32)>,
    /// Minimum required function alignment raised by explicit inline-asm alignment directives.
    min_code_align: u32,
    /// Symbol relocations emitted directly by `Assembler` helpers (e.g. TLS Local-Exec).
    extra_sym_relocs: Vec<RelocFixup>,
    /// RIP-relative local-label fixups emitted directly by `Assembler` extension helpers.
    extra_rip_label_fixups: Vec<(u32, LabelId, i32, u8)>,
    const_pool: Vec<ConstantPoolEntry>,
    jump_tables: Vec<JumpTableDef>,
    min_patchable_prefix: usize,
    deferred_err: Option<EncodeError>,
}

impl Deref for Assembler {
    type Target = Encoder;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.enc
    }
}

impl DerefMut for Assembler {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.enc
    }
}

impl Assembler {
    /// Creates an empty function assembler.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an assembler with preallocated code buffer capacity.
    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            enc: Encoder::with_capacity(cap),
            labels: Vec::new(),
            marker_labels: Vec::new(),
            label_align_epoch: Vec::new(),
            code_aligns: Vec::new(),
            min_code_align: 0,
            extra_sym_relocs: Vec::new(),
            extra_rip_label_fixups: Vec::new(),
            const_pool: Vec::new(),
            jump_tables: Vec::new(),
            min_patchable_prefix: 0,
            deferred_err: None,
        }
    }

    /// Borrows the underlying [`Encoder`].
    #[inline]
    pub fn encoder(&self) -> &Encoder {
        &self.enc
    }

    /// Mutably borrows the underlying [`Encoder`].
    #[inline]
    pub fn encoder_mut(&mut self) -> &mut Encoder {
        &mut self.enc
    }

    /// Records a symbol relocation fixup emitted by `encode_ext` helpers.
    #[inline]
    pub(crate) fn push_sym_reloc(&mut self, fixup: RelocFixup) {
        self.extra_sym_relocs.push(fixup);
    }

    /// Records a RIP-relative local-label fixup emitted by `encode_ext` helpers.
    #[inline]
    pub(crate) fn push_rip_label_fixup(
        &mut self,
        offset: u32,
        label: LabelId,
        addend: i32,
        imm_bytes: u8,
    ) {
        self.extra_rip_label_fixups
            .push((offset, label, addend, imm_bytes));
    }

    /// Borrows the queued constant pool entries.
    #[inline]
    pub fn const_pool(&self) -> &[ConstantPoolEntry] {
        &self.const_pool
    }

    /// Borrows the queued jump tables.
    #[inline]
    pub fn jump_tables(&self) -> &[JumpTableDef] {
        &self.jump_tables
    }

    /// Allocates a fresh unbound [`LabelId`].
    pub fn create_label(&mut self) -> LabelId {
        let id = LabelId(self.labels.len() as u32);
        self.labels.push(None);
        self.marker_labels.push(false);
        self.label_align_epoch.push(0);
        id
    }

    /// Allocates a fresh unbound observation/marker [`LabelId`] (for debug line offsets,
    /// DWARF CFI locations, or EH call-site spans). Remapped through relaxation and shifts
    /// without acting as an internal branch target for `pad_patchable_prologue`.
    pub fn create_marker_label(&mut self) -> LabelId {
        let id = LabelId(self.labels.len() as u32);
        self.labels.push(None);
        self.marker_labels.push(true);
        self.label_align_epoch.push(0);
        id
    }

    /// Binds `label` to the current code offset.
    ///
    /// Binding the same label twice records [`EncodeError::DuplicateLabel`] to be
    /// surfaced by [`Self::finish`].
    pub fn bind_label(&mut self, label: LabelId) {
        let idx = label.0 as usize;
        if idx >= self.labels.len() {
            self.labels.resize(idx + 1, None);
            self.marker_labels.resize(idx + 1, false);
            self.label_align_epoch.resize(idx + 1, 0);
        }
        if self.labels[idx].is_some() {
            if self.deferred_err.is_none() {
                self.deferred_err = Some(EncodeError::DuplicateLabel(label));
            }
            return;
        }
        self.labels[idx] = Some(self.enc.offset());
        self.label_align_epoch[idx] = self.code_aligns.len() as u32;
    }

    /// Aligns the upcoming code stream to `align` bytes (power-of-two `<= 16`) with
    /// canonical multi-byte NOPs after branch relaxation, then binds `label` at the
    /// aligned offset. Labels bound earlier at the same offset remain before the NOPs.
    pub fn bind_aligned_label(&mut self, label: LabelId, align: u32) {
        if align > 1 && align <= 16 && align.is_power_of_two() {
            self.code_aligns.push((self.enc.offset(), align));
        }
        self.bind_label(label);
    }

    /// Explicit inline-asm code alignment (`.p2align` / `.balign`, power-of-two `<= 4096`):
    /// pads with canonical multi-byte NOPs and raises the function's required alignment.
    pub fn align_code(&mut self, align: u32) {
        if align > 1 && align <= 4096 && align.is_power_of_two() {
            self.code_aligns.push((self.enc.offset(), align));
            self.min_code_align = self.min_code_align.max(align);
        }
    }

    /// Emits `mov dst, qword ptr fs:[0]` (`64 [REX.W+R] 8B /r 25 00 00 00 00`)
    /// to load the Linux x86-64 thread pointer.
    pub fn mov_fs_zero(&mut self, dst: Gpr) {
        let rex = 0x48 | (u8::from(dst.high_bit()) << 2);
        let modrm = (dst.low3() << 3) | 0x04;
        self.enc
            .emit_raw(&[0x64, rex, 0x8B, modrm, 0x25, 0x00, 0x00, 0x00, 0x00]);
    }

    /// Emits `mov dst, qword ptr gs:[disp32]` (`65 [REX.W+R] 8B /r 25 disp32`)
    /// using absolute SIB disp32 addressing (e.g., `gs:[0x58]` for Win64 TEB
    /// `ThreadLocalStoragePointer`).
    pub fn mov_gs_disp32(&mut self, dst: Gpr, disp: u32) {
        let rex = 0x48 | (u8::from(dst.high_bit()) << 2);
        let modrm = (dst.low3() << 3) | 0x04;
        let d = disp.to_le_bytes();
        self.enc
            .emit_raw(&[0x65, rex, 0x8B, modrm, 0x25, d[0], d[1], d[2], d[3]]);
    }

    /// Emits `lea dst, [dst + sym@SECREL32]` with a PE/COFF `IMAGE_REL_AMD64_SECREL`
    /// (`SymReloc::CoffSecRel`) relocation for Win64 TLS (preserves `EFLAGS`).
    pub fn lea_coff_secrel(&mut self, dst: Gpr, sym: SymRef, addend: i64) {
        let hi = u8::from(dst.high_bit());
        let rex = 0x48 | (hi << 2) | hi;
        let modrm = 0x80 | (dst.low3() << 3) | dst.low3();
        self.enc.emit_raw(&[rex, 0x8D, modrm]);
        if dst.low3() == 4 {
            self.enc.emit_raw(&[0x24]);
        }
        let disp_off = self.enc.offset();
        self.enc.emit_raw(&[0x00, 0x00, 0x00, 0x00]);
        self.extra_sym_relocs.push(RelocFixup {
            offset: disp_off,
            sym,
            reloc: SymReloc::CoffSecRel,
            addend,
            imm_bytes: 0,
        });
    }

    /// Alias for [`Self::tls_gd_elf64`].
    pub fn tls_gd_x86(&mut self, sym: SymRef, tls_get_addr: SymRef) {
        self.tls_gd_elf64(sym, tls_get_addr);
    }

    /// Emits `lea dst, [dst + sym@TPOFF]` with an `R_X86_64_TPOFF32` (`SymReloc::TlsLe`)
    /// relocation for ELF64 Local-Exec TLS (preserves `EFLAGS`).
    pub fn lea_tls_le(&mut self, dst: Gpr, sym: SymRef, addend: i64) {
        let hi = u8::from(dst.high_bit());
        let rex = 0x48 | (hi << 2) | hi;
        let modrm = 0x80 | (dst.low3() << 3) | dst.low3();
        self.enc.emit_raw(&[rex, 0x8D, modrm]);
        if dst.low3() == 4 {
            self.enc.emit_raw(&[0x24]);
        }
        let disp_off = self.enc.offset();
        self.enc.emit_raw(&[0x00, 0x00, 0x00, 0x00]);
        self.extra_sym_relocs.push(RelocFixup {
            offset: disp_off,
            sym,
            reloc: SymReloc::TlsLe,
            addend,
            imm_bytes: 0,
        });
    }

    /// Emits the exact 16-byte ELF64 x86-64 General-Dynamic linker-relaxable TLS
    /// sequence (Ulrich Drepper ELF TLS spec §4.2.3):
    ///
    /// - `66 48 8D 3D 00 00 00 00`: `data16 lea rdi, [rip + sym@TLSGD]` with
    ///   `RelocKind::TlsGdX86` (`R_X86_64_TLSGD`, addend `0` -> `-4` in ELF) at `+4`.
    /// - `66 66 48 E8 00 00 00 00`: `data16 data16 rex.W call __tls_get_addr@PLT` with
    ///   `RelocKind::CallRel32` (`R_X86_64_PLT32`, addend `0` -> `-4` in ELF) at `+12`.
    ///
    /// Returns the resolved thread-local address in `rax`.
    pub fn tls_gd_elf64(&mut self, sym: SymRef, tls_get_addr: SymRef) {
        let base = self.enc.offset();
        self.enc.emit_raw(&[
            0x66, 0x48, 0x8D, 0x3D, 0x00, 0x00, 0x00, 0x00,
            0x66, 0x66, 0x48, 0xE8, 0x00, 0x00, 0x00, 0x00,
        ]);
        self.extra_sym_relocs.push(RelocFixup {
            offset: base + 4,
            sym,
            reloc: SymReloc::TlsGd,
            addend: 0,
            imm_bytes: 0,
        });
        self.extra_sym_relocs.push(RelocFixup {
            offset: base + 12,
            sym: tls_get_addr,
            reloc: SymReloc::Call,
            addend: 0,
            imm_bytes: 0,
        });
    }

    /// Emits `inc dst` (`FE /0` for 8-bit, `FF /0` for 16/32/64-bit; preserves `CF`).
    pub fn inc(&mut self, size: GprSize, dst: Gpr) {
        self.emit_inc_dec(size, dst, 0);
    }

    /// Emits `dec dst` (`FE /1` for 8-bit, `FF /1` for 16/32/64-bit; preserves `CF`).
    pub fn dec(&mut self, size: GprSize, dst: Gpr) {
        self.emit_inc_dec(size, dst, 1);
    }

    fn emit_inc_dec(&mut self, size: GprSize, dst: Gpr, ext: u8) {
        let modrm = 0xC0 | ((ext & 7) << 3) | dst.low3();
        match size {
            GprSize::B8 => {
                if dst.high_bit() || dst.needs_rex_for_byte() {
                    self.enc.emit_raw(&[0x40 | u8::from(dst.high_bit())]);
                }
                self.enc.emit_raw(&[0xFE, modrm]);
            }
            GprSize::B16 => {
                self.enc.emit_raw(&[0x66]);
                if dst.high_bit() {
                    self.enc.emit_raw(&[0x41]);
                }
                self.enc.emit_raw(&[0xFF, modrm]);
            }
            GprSize::B32 => {
                if dst.high_bit() {
                    self.enc.emit_raw(&[0x41]);
                }
                self.enc.emit_raw(&[0xFF, modrm]);
            }
            GprSize::B64 => {
                self.enc
                    .emit_raw(&[0x48 | u8::from(dst.high_bit()), 0xFF, modrm]);
            }
        }
    }

    /// `pause` (`F3 90`).
    pub fn pause(&mut self) {
        self.enc.emit_raw(&[0xF3, 0x90]);
    }

    /// `lfence` (`0F AE E8`).
    pub fn lfence(&mut self) {
        self.enc.emit_raw(&[0x0F, 0xAE, 0xE8]);
    }

    /// `sfence` (`0F AE F8`).
    pub fn sfence(&mut self) {
        self.enc.emit_raw(&[0x0F, 0xAE, 0xF8]);
    }

    /// `rdtsc` (`0F 31`).
    pub fn rdtsc(&mut self) {
        self.enc.emit_raw(&[0x0F, 0x31]);
    }

    /// `rdtscp` (`0F 01 F9`).
    pub fn rdtscp(&mut self) {
        self.enc.emit_raw(&[0x0F, 0x01, 0xF9]);
    }

    /// `cld` (`FC`).
    pub fn cld(&mut self) {
        self.enc.emit_raw(&[0xFC]);
    }

    /// `std` (`FD`).
    pub fn std_flag(&mut self) {
        self.enc.emit_raw(&[0xFD]);
    }

    /// Adds a deduplicated function-local PC-relative constant pool entry.
    ///
    /// If an entry with identical `bytes` already exists, its alignment is bumped
    /// to `existing.align.max(align)` and its existing [`LabelId`] is returned.
    pub fn add_const_pool(&mut self, align: u32, bytes: Vec<u8>) -> LabelId {
        if align == 0 || !align.is_power_of_two() {
            if self.deferred_err.is_none() {
                self.deferred_err = Some(EncodeError::InvalidAlignment(align));
            }
            return self.create_label();
        }
        for entry in &mut self.const_pool {
            if entry.bytes == bytes {
                entry.align = entry.align.max(align);
                return entry.label;
            }
        }
        let label = self.create_label();
        self.const_pool.push(ConstantPoolEntry {
            label,
            align,
            bytes,
        });
        label
    }

    /// Adds a PIC 32-bit relative jump table emitted after the function body.
    ///
    /// Each slot stores `(target_off - table_off) as i32` (4-byte aligned, zero
    /// text relocations).
    pub fn add_jump_table(&mut self, targets: Vec<LabelId>) -> LabelId {
        let label = self.create_label();
        self.jump_tables.push(JumpTableDef { label, targets });
        label
    }

    /// Guarantees a patch-friendly entry prefix of at least `min_prefix_bytes`
    /// (`>= 5` for 5-byte `jmp rel32` detours or `>= 14` for wide indirect detours)
    /// with zero internal branch targets inside offsets `1..min_prefix_bytes`
    /// (`07-wz-x86_64.md` §5).
    pub fn pad_patchable_prologue(&mut self, min_prefix_bytes: usize) {
        self.min_patchable_prefix = self.min_patchable_prefix.max(min_prefix_bytes);
    }

    /// Finalizes label layout, relaxes near jumps to short jumps when in `rel8`
    /// range, enforces patchable prologue padding, appends aligned constant pools
    /// and PIC jump tables, patches all local fixups, and translates symbol fixups
    /// into target-accurate `wz_obj::Relocation` records.
    pub fn finish(self, format: ObjectFormat) -> Result<AssembledCode, EncodeError> {
        Ok(self.finish_impl(format, false, false)?.code)
    }

    /// Finalizes machine code with constant pools separated out of `.text` into
    /// [`AssembledCodeSplit::const_pool`] + [`AssembledCodeSplit::const_pool_fixups`],
    /// and uses 1-byte alignment when `opt_size` is set.
    pub fn finish_split(
        self,
        format: ObjectFormat,
        opt_size: bool,
    ) -> Result<AssembledCodeSplit, EncodeError> {
        self.finish_impl(format, true, opt_size)
    }

    fn finish_impl(
        self,
        format: ObjectFormat,
        external_const_pool: bool,
        opt_size: bool,
    ) -> Result<AssembledCodeSplit, EncodeError> {
        if let Some(err) = self.deferred_err {
            return Err(err);
        }

        let (raw_bytes, raw_fixups) = self.enc.into_parts();
        let label_count = self.labels.len();

        // Mark labels that will be placed after the function body (constant pool / jump tables).
        let mut is_trailing_data_label = vec![false; label_count];
        for cp in &self.const_pool {
            is_trailing_data_label[cp.label.0 as usize] = true;
        }
        for jt in &self.jump_tables {
            is_trailing_data_label[jt.label.0 as usize] = true;
        }

        // Helper to fetch a bound code label offset.
        let code_label_off = |label: LabelId| -> Result<u32, EncodeError> {
            self.labels
                .get(label.0 as usize)
                .copied()
                .flatten()
                .ok_or(EncodeError::UnboundLabel(label))
        };

        // Validate all label references up front.
        for fixup in &raw_fixups {
            match *fixup {
                PendingFixup::LabelJmp { label, .. }
                | PendingFixup::LabelJcc { label, .. }
                | PendingFixup::LabelRel8 { label, .. }
                | PendingFixup::LabelRel32 { label, .. } => {
                    code_label_off(label)?;
                }
                PendingFixup::LabelRipRel32 { label, .. } => {
                    let idx = label.0 as usize;
                    let valid = idx < label_count
                        && (self.labels[idx].is_some() || is_trailing_data_label[idx]);
                    if !valid {
                        return Err(EncodeError::UnboundLabel(label));
                    }
                }
                PendingFixup::SymReloc(_) => {}
            }
        }
        for &(_, label, _, _) in &self.extra_rip_label_fixups {
            let idx = label.0 as usize;
            let valid = idx < label_count
                && (self.labels[idx].is_some() || is_trailing_data_label[idx]);
            if !valid {
                return Err(EncodeError::UnboundLabel(label));
            }
        }
        for jt in &self.jump_tables {
            for &target in &jt.targets {
                code_label_off(target)?;
            }
        }

        // Collect all relaxable jump fixups in ascending offset order.
        let mut relaxables: Vec<RelaxableJump> = Vec::new();
        for (fixup_idx, fixup) in raw_fixups.iter().enumerate() {
            match *fixup {
                PendingFixup::LabelJmp { offset, label } => {
                    relaxables.push(RelaxableJump {
                        fixup_idx,
                        orig_off: offset,
                        orig_len: 5,
                        shrink_bytes: 3,
                        target: label,
                        cc: None,
                        is_short: false,
                        eliminated: false,
                    });
                }
                PendingFixup::LabelJcc { offset, cc, label } => {
                    relaxables.push(RelaxableJump {
                        fixup_idx,
                        orig_off: offset,
                        orig_len: 6,
                        shrink_bytes: 4,
                        target: label,
                        cc: Some(cc),
                        is_short: false,
                        eliminated: false,
                    });
                }
                _ => {}
            }
        }
        relaxables.sort_by_key(|r| r.orig_off);

        let mut saved = SavedFenwick::new(relaxables.len());
        run_branch_peephole(&mut relaxables, &mut saved, &self.labels, &self.code_aligns);

        let apply_aligns = !self.code_aligns.is_empty()
            && (!opt_size || self.min_code_align > 0)
            && self.min_patchable_prefix == 0
            && !raw_fixups
                .iter()
                .any(|f| matches!(f, PendingFixup::LabelRel8 { .. }));

        // Monotonic fixed-point shrinking: `is_short` only transitions `false -> true`.
        loop {
            let mut changed = false;
            for i in 0..relaxables.len() {
                if relaxables[i].is_short || relaxables[i].eliminated {
                    continue;
                }
                let src_orig = relaxables[i].orig_off;
                let target_orig = code_label_off(relaxables[i].target)?;
                let src_new = saved.remap(src_orig, &relaxables);
                let mut dst_new = saved.remap(target_orig, &relaxables);
                if target_orig > src_orig {
                    dst_new -= relaxables[i].shrink_bytes;
                }
                let disp = i64::from(dst_new) - i64::from(src_new + 2);
                let fits = if apply_aligns {
                    let mut pad_budget = 0i64;
                    if target_orig > src_orig {
                        for &(a_off, align) in &self.code_aligns {
                            if a_off > src_orig && a_off <= target_orig {
                                pad_budget += i64::from(align - 1);
                            }
                        }
                        (-128..=127).contains(&disp) && (-128..=127).contains(&(disp + pad_budget))
                    } else {
                        for &(a_off, align) in &self.code_aligns {
                            if a_off >= target_orig && a_off <= src_orig {
                                pad_budget += i64::from(align - 1);
                            }
                        }
                        (-128..=127).contains(&disp) && (-128..=127).contains(&(disp - pad_budget))
                    }
                } else {
                    (-128..=127).contains(&disp)
                };
                if fits {
                    relaxables[i].is_short = true;
                    saved.add(i, relaxables[i].shrink_bytes);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // Materialize relaxed machine-code bytes in a single linear pass.
        let mut code = Vec::with_capacity(raw_bytes.len());
        let mut cursor = 0usize;
        for r in &relaxables {
            let start = r.orig_off as usize;
            let end = start + r.orig_len as usize;
            code.extend_from_slice(&raw_bytes[cursor..start]);
            if r.eliminated {
                // Emits zero bytes.
            } else if r.is_short {
                match r.cc {
                    None => code.extend_from_slice(&[0xEB, 0x00]),
                    Some(cc) => code.extend_from_slice(&[0x70 + cc.code(), 0x00]),
                }
            } else {
                match r.cc {
                    None => code.extend_from_slice(&[0xE9, 0x00, 0x00, 0x00, 0x00]),
                    Some(cc) => {
                        code.extend_from_slice(&[0x0F, 0x80 + cc.code(), 0x00, 0x00, 0x00, 0x00]);
                    }
                }
            }
            cursor = end;
        }
        code.extend_from_slice(&raw_bytes[cursor..]);

        // Map `fixup_idx -> relaxable_idx` for fast lookup (preserves inverted `cc`/target).
        let mut relax_by_fixup: Vec<Option<usize>> = vec![None; raw_fixups.len()];
        for (ri, r) in relaxables.iter().enumerate() {
            relax_by_fixup[r.fixup_idx] = Some(ri);
        }

        // Remap all bound code label offsets.
        let mut label_offsets = vec![0u32; label_count];
        for (idx, maybe_off) in self.labels.iter().enumerate() {
            if let Some(off) = *maybe_off {
                label_offsets[idx] = saved.remap(off, &relaxables);
            }
        }

        // Remap all fixups into resolved post-relaxation fixups.
        let mut resolved_fixups = Vec::with_capacity(
            raw_fixups.len() + self.extra_sym_relocs.len() + self.extra_rip_label_fixups.len(),
        );
        for (idx, fixup) in raw_fixups.into_iter().enumerate() {
            match fixup {
                PendingFixup::LabelJmp { offset, .. } => {
                    let r = &relaxables[relax_by_fixup[idx].expect("LabelJmp tracked")];
                    if r.eliminated {
                        continue;
                    }
                    let new_off = saved.remap(offset, &relaxables);
                    if r.is_short {
                        resolved_fixups.push(ResolvedFixup::Rel8 {
                            offset: new_off + 1,
                            label: r.target,
                        });
                    } else {
                        resolved_fixups.push(ResolvedFixup::Rel32 {
                            offset: new_off + 1,
                            label: r.target,
                        });
                    }
                }
                PendingFixup::LabelJcc { offset, .. } => {
                    let r = &relaxables[relax_by_fixup[idx].expect("LabelJcc tracked")];
                    if r.eliminated {
                        continue;
                    }
                    let new_off = saved.remap(offset, &relaxables);
                    if r.is_short {
                        resolved_fixups.push(ResolvedFixup::Rel8 {
                            offset: new_off + 1,
                            label: r.target,
                        });
                    } else {
                        resolved_fixups.push(ResolvedFixup::Rel32 {
                            offset: new_off + 2,
                            label: r.target,
                        });
                    }
                }
                PendingFixup::LabelRel8 { offset, label } => {
                    resolved_fixups.push(ResolvedFixup::Rel8 {
                        offset: saved.remap(offset, &relaxables),
                        label,
                    });
                }
                PendingFixup::LabelRel32 { offset, label } => {
                    resolved_fixups.push(ResolvedFixup::Rel32 {
                        offset: saved.remap(offset, &relaxables),
                        label,
                    });
                }
                PendingFixup::LabelRipRel32 {
                    offset,
                    label,
                    addend,
                    imm_bytes,
                } => {
                    resolved_fixups.push(ResolvedFixup::RipRel32 {
                        offset: saved.remap(offset, &relaxables),
                        label,
                        addend,
                        imm_bytes,
                    });
                }
                PendingFixup::SymReloc(mut r) => {
                    r.offset = saved.remap(r.offset, &relaxables);
                    resolved_fixups.push(ResolvedFixup::Sym(r));
                }
            }
        }
        for mut r in self.extra_sym_relocs {
            r.offset = saved.remap(r.offset, &relaxables);
            resolved_fixups.push(ResolvedFixup::Sym(r));
        }
        for (offset, label, addend, imm_bytes) in self.extra_rip_label_fixups {
            resolved_fixups.push(ResolvedFixup::RipRel32 {
                offset: saved.remap(offset, &relaxables),
                label,
                addend,
                imm_bytes,
            });
        }

        // Insert exact post-relaxation multi-byte NOPs for aligned hot loop headers.
        if apply_aligns {
            let mut applied: Vec<(u32, u32, u32)> = Vec::new();
            let mut aligned_code =
                Vec::with_capacity(code.len() + self.code_aligns.len() * 16);
            let mut cursor = 0usize;
            for (epoch_idx, &(orig_off, align)) in self.code_aligns.iter().enumerate() {
                let post_off = saved.remap(orig_off, &relaxables);
                let po = post_off as usize;
                if po > cursor {
                    aligned_code.extend_from_slice(&code[cursor..po]);
                    cursor = po;
                }
                let mask = (align as usize) - 1;
                let pad = (align as usize - (aligned_code.len() & mask)) & mask;
                if pad > 0 {
                    let mut nop_enc = Encoder::with_capacity(pad);
                    nop_enc.nop_len(pad);
                    aligned_code.extend_from_slice(nop_enc.bytes());
                    applied.push((post_off, pad as u32, epoch_idx as u32));
                }
            }
            aligned_code.extend_from_slice(&code[cursor..]);
            if !applied.is_empty() {
                code = aligned_code;
                for (idx, bound) in self.labels.iter().enumerate() {
                    if bound.is_some() {
                        let off = label_offsets[idx];
                        let ep = self.label_align_epoch.get(idx).copied().unwrap_or(0);
                        let mut delta = 0u32;
                        for &(p_off, pad, p_ep) in &applied {
                            if off > p_off || (off == p_off && ep > p_ep) {
                                delta += pad;
                            }
                        }
                        label_offsets[idx] = off + delta;
                    }
                }
                for fixup in &mut resolved_fixups {
                    let foff = fixup.offset();
                    let mut delta = 0u32;
                    for &(p_off, pad, _) in &applied {
                        if foff >= p_off {
                            delta += pad;
                        }
                    }
                    if delta > 0 {
                        fixup.shift_offset(delta);
                    }
                }
            }
        }

        // Enforce patchable prologue contract (`07-wz-x86_64.md` §5):
        // 1. No referenced branch/jump-table target may lie in offsets `0..min_patchable_prefix`
        //    after prepending (an offset-0 target gets shifted to `>= min_prefix`; unreferenced
        //    offset-0 entry labels stay at `0`).
        // 2. Total code body length must be `>= min_patchable_prefix`.
        if self.min_patchable_prefix > 0 {
            let min_prefix = self.min_patchable_prefix;
            let mut referenced = vec![false; self.labels.len()];
            for fixup in &resolved_fixups {
                match fixup {
                    ResolvedFixup::Rel8 { label, .. }
                    | ResolvedFixup::Rel32 { label, .. }
                    | ResolvedFixup::RipRel32 { label, .. } => {
                        referenced[label.0 as usize] = true;
                    }
                    ResolvedFixup::Sym(_) => {}
                }
            }
            for jt in &self.jump_tables {
                referenced[jt.label.0 as usize] = true;
                for &t in &jt.targets {
                    referenced[t.0 as usize] = true;
                }
            }

            let first_target = self
                .labels
                .iter()
                .enumerate()
                .filter_map(|(idx, bound)| {
                    if bound.is_some() && !self.marker_labels.get(idx).copied().unwrap_or(false) {
                        let off = label_offsets[idx] as usize;
                        if (off > 0 || referenced[idx]) && off < min_prefix {
                            return Some(off);
                        }
                    }
                    None
                })
                .min();

            if let Some(first_off) = first_target {
                let prepend_len = min_prefix - first_off;
                let mut nop_enc = Encoder::with_capacity(prepend_len + code.len());
                nop_enc.nop_len(prepend_len);
                let (mut shifted, _) = nop_enc.into_parts();
                shifted.extend_from_slice(&code);
                code = shifted;

                let delta = prepend_len as u32;
                for (idx, bound) in self.labels.iter().enumerate() {
                    if bound.is_some() {
                        let off = label_offsets[idx];
                        let is_marker = self.marker_labels.get(idx).copied().unwrap_or(false);
                        if off > 0 || referenced[idx] || is_marker {
                            label_offsets[idx] = off + delta;
                        }
                    }
                }
                for fixup in &mut resolved_fixups {
                    fixup.shift_offset(delta);
                }
            }

            if code.len() < min_prefix {
                let pad_len = min_prefix - code.len();
                let mut nop_enc = Encoder::with_capacity(pad_len);
                nop_enc.nop_len(pad_len);
                code.extend_from_slice(nop_enc.bytes());
            }
        }

        let code_end = code.len() as u32;

        // Map each constant pool label to its pool index when externalizing to `.rodata`.
        let mut const_pool_label_idx: Vec<Option<u32>> = vec![None; label_count];
        if external_const_pool {
            for (idx, cp) in self.const_pool.iter().enumerate() {
                const_pool_label_idx[cp.label.0 as usize] = Some(idx as u32);
            }
        } else {
            // Emit deduplicated aligned constant pool after the function body.
            for cp in &self.const_pool {
                let align = cp.align as usize;
                let rem = code.len() & (align - 1);
                if rem != 0 {
                    code.resize(code.len() + (align - rem), 0x00);
                }
                label_offsets[cp.label.0 as usize] = code.len() as u32;
                code.extend_from_slice(&cp.bytes);
            }
        }

        // Emit 4-byte aligned PIC 32-bit relative jump tables after the function body.
        for jt in &self.jump_tables {
            let rem = code.len() & 3;
            if rem != 0 {
                code.resize(code.len() + (4 - rem), 0x00);
            }
            let table_off = code.len() as u32;
            label_offsets[jt.label.0 as usize] = table_off;
            for &target in &jt.targets {
                let target_off = label_offsets[target.0 as usize];
                let disp = i64::from(target_off) - i64::from(table_off);
                let disp32 = i32::try_from(disp)
                    .map_err(|_| EncodeError::DisplacementOverflow { label: target, disp })?;
                code.extend_from_slice(&disp32.to_le_bytes());
            }
        }

        // Patch all local fixups and convert symbol fixups into `wz_obj::Relocation`.
        let mut relocs = Vec::new();
        let mut const_pool_fixups = Vec::new();
        for fixup in resolved_fixups {
            match fixup {
                ResolvedFixup::Rel8 { offset, label } => {
                    let target_off = label_offsets[label.0 as usize];
                    let disp = i64::from(target_off) - i64::from(offset + 1);
                    let disp8 = i8::try_from(disp)
                        .map_err(|_| EncodeError::DisplacementOverflow { label, disp })?;
                    code[offset as usize] = disp8 as u8;
                }
                ResolvedFixup::Rel32 { offset, label } => {
                    let target_off = label_offsets[label.0 as usize];
                    let disp = i64::from(target_off) - i64::from(offset + 4);
                    let disp32 = i32::try_from(disp)
                        .map_err(|_| EncodeError::DisplacementOverflow { label, disp })?;
                    let pos = offset as usize;
                    code[pos..pos + 4].copy_from_slice(&disp32.to_le_bytes());
                }
                ResolvedFixup::RipRel32 {
                    offset,
                    label,
                    addend,
                    imm_bytes,
                } => {
                    if let Some(pool_idx) = const_pool_label_idx[label.0 as usize] {
                        const_pool_fixups.push(ExternalConstPoolFixup {
                            offset,
                            pool_idx,
                            addend,
                            imm_bytes,
                        });
                    } else {
                        let target_off = label_offsets[label.0 as usize];
                        let next_pc = i64::from(offset) + 4 + i64::from(imm_bytes);
                        let disp = i64::from(target_off) - next_pc + i64::from(addend);
                        let disp32 = i32::try_from(disp)
                            .map_err(|_| EncodeError::DisplacementOverflow { label, disp })?;
                        let pos = offset as usize;
                        code[pos..pos + 4].copy_from_slice(&disp32.to_le_bytes());
                    }
                }
                ResolvedFixup::Sym(fixup) => {
                    relocs.push(translate_sym_reloc(format, fixup)?);
                }
            }
        }

        let align = if external_const_pool {
            if opt_size {
                1
            } else {
                16
            }
        } else {
            self.const_pool
                .iter()
                .map(|cp| cp.align)
                .max()
                .unwrap_or(16)
                .max(16)
        }
        .max(self.min_code_align);

        let out_pool = if external_const_pool {
            self.const_pool
        } else {
            Vec::new()
        };

        Ok(AssembledCodeSplit {
            code: AssembledCode {
                bytes: code,
                relocs,
                align,
                label_offsets,
                code_end,
            },
            const_pool: out_pool,
            const_pool_fixups,
        })
    }
}

/// Translates an externalized constant pool PC-relative fixup against its assigned object symbol.
pub(crate) fn translate_const_pool_reloc(
    format: ObjectFormat,
    fixup: ExternalConstPoolFixup,
    sym: SymRef,
) -> Result<Relocation, EncodeError> {
    translate_sym_reloc(
        format,
        RelocFixup {
            offset: fixup.offset,
            sym,
            reloc: SymReloc::PcRel,
            addend: i64::from(fixup.addend),
            imm_bytes: fixup.imm_bytes,
        },
    )
}

enum ResolvedFixup {
    Rel8 {
        offset: u32,
        label: LabelId,
    },
    Rel32 {
        offset: u32,
        label: LabelId,
    },
    RipRel32 {
        offset: u32,
        label: LabelId,
        addend: i32,
        imm_bytes: u8,
    },
    Sym(RelocFixup),
}

impl ResolvedFixup {
    #[inline]
    fn offset(&self) -> u32 {
        match self {
            Self::Rel8 { offset, .. }
            | Self::Rel32 { offset, .. }
            | Self::RipRel32 { offset, .. } => *offset,
            Self::Sym(r) => r.offset,
        }
    }

    fn shift_offset(&mut self, delta: u32) {
        match self {
            Self::Rel8 { offset, .. }
            | Self::Rel32 { offset, .. }
            | Self::RipRel32 { offset, .. } => *offset += delta,
            Self::Sym(r) => r.offset += delta,
        }
    }
}

fn translate_sym_reloc(
    format: ObjectFormat,
    fixup: RelocFixup,
) -> Result<Relocation, EncodeError> {
    let (kind, addend) = match (format, fixup.reloc, fixup.imm_bytes) {
        // Direct PC-relative memory references (adjusted for trailing immediate bytes!)
        (ObjectFormat::Coff, SymReloc::PcRel, 0) => (RelocKind::CoffRel32, fixup.addend),
        (ObjectFormat::Coff, SymReloc::PcRel, 1) => (RelocKind::CoffRel32Off1, fixup.addend),
        (ObjectFormat::Coff, SymReloc::PcRel, 2) => (RelocKind::CoffRel32Off2, fixup.addend),
        (ObjectFormat::Coff, SymReloc::PcRel, 3) => (RelocKind::CoffRel32Off3, fixup.addend),
        (ObjectFormat::Coff, SymReloc::PcRel, 4) => (RelocKind::CoffRel32Off4, fixup.addend),
        (ObjectFormat::Coff, SymReloc::PcRel, 5) => (RelocKind::CoffRel32Off5, fixup.addend),

        (ObjectFormat::Elf, SymReloc::PcRel, 0) => {
            // `wz-obj` PcRel32 uses raw PC-relative addend (`S + A - P`), so bias by -4.
            (RelocKind::PcRel32, fixup.addend - 4)
        }
        (ObjectFormat::Elf, SymReloc::PcRel, 1) => (RelocKind::PcRel32Off1, fixup.addend),
        (ObjectFormat::Elf, SymReloc::PcRel, 2) => (RelocKind::PcRel32Off2, fixup.addend),
        (ObjectFormat::Elf, SymReloc::PcRel, 3) => (RelocKind::PcRel32Off3, fixup.addend),
        (ObjectFormat::Elf, SymReloc::PcRel, 4) => (RelocKind::PcRel32Off4, fixup.addend),
        (ObjectFormat::Elf, SymReloc::PcRel, 5) => (RelocKind::PcRel32Off5, fixup.addend),

        (ObjectFormat::MachO, SymReloc::PcRel, 0) => (RelocKind::PcRel32, fixup.addend - 4),
        (ObjectFormat::MachO, SymReloc::PcRel, 1) => (RelocKind::PcRel32Off1, fixup.addend),
        (ObjectFormat::MachO, SymReloc::PcRel, 2) => (RelocKind::PcRel32Off2, fixup.addend),
        (ObjectFormat::MachO, SymReloc::PcRel, 4) => (RelocKind::PcRel32Off4, fixup.addend),

        // GOT loads (`mov reg, [rip + sym@GOTPCREL]` on ELF/Mach-O; IAT load on COFF)
        (ObjectFormat::Elf | ObjectFormat::MachO, SymReloc::GotPcRel, 0) => {
            (RelocKind::GotLoadPcRel32, fixup.addend)
        }
        (ObjectFormat::Coff, SymReloc::GotPcRel, 0) => (RelocKind::CoffRel32, fixup.addend),

        // Direct calls / tail jumps
        (ObjectFormat::Elf | ObjectFormat::MachO, SymReloc::Call, 0) => {
            (RelocKind::CallRel32, fixup.addend)
        }
        (ObjectFormat::Coff, SymReloc::Call, 0) => (RelocKind::CoffRel32, fixup.addend),

        // Thread-local storage
        (ObjectFormat::Elf, SymReloc::TlsGd, 0) => (RelocKind::TlsGdX86, fixup.addend),
        (ObjectFormat::Elf, SymReloc::TlsIe, 0) => (RelocKind::TlsIeX86, fixup.addend),
        (ObjectFormat::Elf, SymReloc::TlsLe, 0) => (RelocKind::TlsLeX86, fixup.addend),
        (ObjectFormat::MachO, SymReloc::TlsTlv, 0) => (RelocKind::TlsTlvX86, fixup.addend),
        (ObjectFormat::Coff, SymReloc::CoffSecRel, 0) => (RelocKind::CoffSecRel, fixup.addend),

        _ => {
            return Err(EncodeError::UnsupportedRelocation {
                reloc: fixup.reloc,
                imm_bytes: fixup.imm_bytes,
                reason: "relocation kind or trailing immediate width unsupported for object format",
            });
        }
    };

    Ok(Relocation {
        offset: fixup.offset,
        symbol: ObjSymbolId(fixup.sym.0),
        kind,
        addend,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::encode::AluOp;
    use crate::enc::regs::{Cc, Gpr, GprSize, Mem, Scale, SymRef, VecReg, VecRm};

    #[test]
    fn g1_rip_relative_trailing_immediates_elf_macho_coff() {
        let sym = SymRef(7);
        let build = |format: ObjectFormat| {
            let mut asm = Assembler::new();
            // mov byte ptr [rip + sym], 0x42  -> imm_bytes = 1
            asm.mov_mi(
                GprSize::B8,
                Mem::rip_sym(sym, SymReloc::PcRel, 0),
                0x42,
            )
            .unwrap();
            // mov dword ptr [rip + sym + 8], 0x11223344 -> imm_bytes = 4
            asm.mov_mi(
                GprSize::B32,
                Mem::rip_sym(sym, SymReloc::PcRel, 8),
                0x1122_3344,
            )
            .unwrap();
            // mov rax, [rip + sym@GOTPCREL] -> imm_bytes = 0
            asm.mov_rm(
                GprSize::B64,
                Gpr::Rax,
                Mem::rip_sym(sym, SymReloc::GotPcRel, 0),
            )
            .unwrap();
            // call sym
            asm.call_sym(sym);
            asm.finish(format).unwrap()
        };

        // ELF64
        let elf = build(ObjectFormat::Elf);
        assert_eq!(elf.relocs.len(), 4);
        // `C6 05 <disp32> 42` => disp32 at offset 2
        assert_eq!(elf.relocs[0].offset, 2);
        assert_eq!(elf.relocs[0].kind, RelocKind::PcRel32Off1);
        assert_eq!(elf.relocs[0].addend, 0);
        // `C7 05 <disp32> 44 33 22 11` starts at offset 7 => disp32 at offset 9
        assert_eq!(elf.relocs[1].offset, 9);
        assert_eq!(elf.relocs[1].kind, RelocKind::PcRel32Off4);
        assert_eq!(elf.relocs[1].addend, 8);
        // GOT load
        assert_eq!(elf.relocs[2].kind, RelocKind::GotLoadPcRel32);
        // Call
        assert_eq!(elf.relocs[3].kind, RelocKind::CallRel32);

        // COFF PE64
        let coff = build(ObjectFormat::Coff);
        assert_eq!(coff.relocs[0].kind, RelocKind::CoffRel32Off1);
        assert_eq!(coff.relocs[1].kind, RelocKind::CoffRel32Off4);
        assert_eq!(coff.relocs[1].addend, 8);
        assert_eq!(coff.relocs[2].kind, RelocKind::CoffRel32);
        assert_eq!(coff.relocs[3].kind, RelocKind::CoffRel32);

        // Mach-O 64
        let macho = build(ObjectFormat::MachO);
        assert_eq!(macho.relocs[0].kind, RelocKind::PcRel32Off1);
        assert_eq!(macho.relocs[1].kind, RelocKind::PcRel32Off4);
        assert_eq!(macho.relocs[2].kind, RelocKind::GotLoadPcRel32);
        assert_eq!(macho.relocs[3].kind, RelocKind::CallRel32);
    }

    #[test]
    fn g1_label_relaxation_short_and_near() {
        // Short forward & backward branches relax to 2-byte `7x`/`EB` forms.
        let mut asm = Assembler::new();
        let loop_head = asm.create_label();
        let done = asm.create_label();

        asm.bind_label(loop_head);
        asm.alu_rr(AluOp::Cmp, GprSize::B64, Gpr::Rax, Gpr::Rcx)
            .unwrap(); // 3 bytes: 48 39 C8
        asm.jcc_label(Cc::E, done); // relaxes from 6B to 2B: 74 05
        asm.alu_rr(AluOp::Add, GprSize::B64, Gpr::Rax, Gpr::Rdx)
            .unwrap(); // 3 bytes: 48 01 D0
        asm.jmp_label(loop_head); // relaxes from 5B to 2B: EB F6 (-10)
        asm.bind_label(done);
        asm.ret(); // 1 byte: C3

        let out = asm.finish(ObjectFormat::Elf).unwrap();
        assert_eq!(out.label_offsets[loop_head.0 as usize], 0);
        assert_eq!(out.label_offsets[done.0 as usize], 10);
        assert_eq!(
            out.bytes,
            &[
                0x48, 0x39, 0xC8, // cmp rax, rcx (0..3)
                0x74, 0x05, // je +5 -> 5 + 5 = 10 (3..5)
                0x48, 0x01, 0xD0, // add rax, rdx (5..8)
                0xEB, 0xF6, // jmp -10 -> 10 - 10 = 0 (8..10)
                0xC3, // ret (10..11)
            ]
        );

        // Long forward branch (> 127 bytes) stays 6-byte near `0F 84 rel32`.
        let mut asm = Assembler::new();
        let far = asm.create_label();
        asm.jcc_label(Cc::E, far);
        asm.nop_len(140);
        asm.bind_label(far);
        asm.ret();

        let out = asm.finish(ObjectFormat::Elf).unwrap();
        assert_eq!(&out.bytes[0..2], &[0x0F, 0x84]);
        let disp = i32::from_le_bytes(out.bytes[2..6].try_into().unwrap());
        assert_eq!(disp, 140);
        assert_eq!(out.label_offsets[far.0 as usize], 146);
    }

    #[test]
    fn g1_constant_pool_dedup_and_pic_jump_table() {
        let mut asm = Assembler::new();
        let bb0 = asm.create_label();
        let bb1 = asm.create_label();

        // Identical 16-byte constant added twice with different alignments -> deduplicated, align=16!
        let c1 = asm.add_const_pool(8, vec![0xAA; 16]);
        let c2 = asm.add_const_pool(16, vec![0xAA; 16]);
        assert_eq!(c1, c2);
        assert_eq!(asm.const_pool().len(), 1);
        assert_eq!(asm.const_pool()[0].align, 16);

        let jt = asm.add_jump_table(vec![bb0, bb1]);

        // Load constant via RIP-relative movaps, then dispatch through PIC jump table.
        asm.movaps_rm(VecReg::XMM0, VecRm::Mem(Mem::rip_label(c1)))
            .unwrap();
        asm.lea(GprSize::B64, Gpr::Rdx, Mem::rip_label(jt)).unwrap();
        asm.movsxd(
            Gpr::Rax,
            crate::enc::regs::GprRm::Mem(Mem::base_index(Gpr::Rdx, Gpr::Rcx, Scale::S4, 0)),
        )
        .unwrap();
        asm.alu_rr(AluOp::Add, GprSize::B64, Gpr::Rax, Gpr::Rdx)
            .unwrap();
        asm.jmp_reg(Gpr::Rax);

        asm.bind_label(bb0);
        asm.mov_ri32(GprSize::B32, Gpr::Rax, 1);
        asm.ret();

        asm.bind_label(bb1);
        asm.mov_ri32(GprSize::B32, Gpr::Rax, 2);
        asm.ret();

        let out = asm.finish(ObjectFormat::Elf).unwrap();
        // Zero text relocations for both constant pool and PIC jump table!
        assert!(out.relocs.is_empty());

        let cp_off = out.label_offsets[c1.0 as usize] as usize;
        assert_eq!(cp_off & 15, 0);
        assert_eq!(&out.bytes[cp_off..cp_off + 16], &[0xAA; 16]);

        let jt_off = out.label_offsets[jt.0 as usize] as usize;
        assert_eq!(jt_off & 3, 0);
        let slot0 = i32::from_le_bytes(out.bytes[jt_off..jt_off + 4].try_into().unwrap());
        let slot1 = i32::from_le_bytes(out.bytes[jt_off + 4..jt_off + 8].try_into().unwrap());
        assert_eq!(
            (jt_off as i64) + i64::from(slot0),
            i64::from(out.label_offsets[bb0.0 as usize])
        );
        assert_eq!(
            (jt_off as i64) + i64::from(slot1),
            i64::from(out.label_offsets[bb1.0 as usize])
        );
    }

    #[test]
    fn g1_patchable_prologue_enforces_prefix_and_internal_label_safety() {
        // Tiny 3-byte leaf `xor eax, eax; ret` padded to 5 bytes.
        let mut asm = Assembler::new();
        asm.alu_rr(AluOp::Xor, GprSize::B32, Gpr::Rax, Gpr::Rax)
            .unwrap();
        asm.ret();
        asm.pad_patchable_prologue(5);
        let out = asm.finish(ObjectFormat::Elf).unwrap();
        assert_eq!(out.bytes.len(), 5);
        assert_eq!(&out.bytes[0..3], &[0x31, 0xC0, 0xC3]);
        assert_eq!(&out.bytes[3..5], &[0x66, 0x90]);

        // Internal loop label at offset 2 gets pushed to offset 5 by prepended 3-byte NOP!
        let mut asm = Assembler::new();
        let loop_lbl = asm.create_label();
        asm.alu_rr(AluOp::Xor, GprSize::B32, Gpr::Rax, Gpr::Rax)
            .unwrap(); // 2 bytes
        asm.bind_label(loop_lbl);
        asm.alu_ri(AluOp::Add, GprSize::B32, crate::enc::regs::GprRm::Reg(Gpr::Rax), 1)
            .unwrap(); // 3 bytes
        asm.jmp_label(loop_lbl); // relaxes to 2 bytes: EB FB (-5)
        asm.pad_patchable_prologue(5);

        let out = asm.finish(ObjectFormat::Elf).unwrap();
        assert_eq!(out.label_offsets[loop_lbl.0 as usize], 5);
        assert_eq!(&out.bytes[0..3], &[0x0F, 0x1F, 0x00]); // prepended 3-byte NOP
        assert_eq!(&out.bytes[3..5], &[0x31, 0xC0]); // xor eax, eax
        assert_eq!(&out.bytes[8..10], &[0xEB, 0xFB]); // jmp -5 -> 10 - 5 = 5 == loop_lbl

        // Referenced offset-0 label must move to `>= 5` (never land inside `1..5`).
        let mut asm = Assembler::new();
        let l0 = asm.create_label();
        let l1 = asm.create_label();
        asm.bind_label(l0); // offset 0
        asm.alu_rr(AluOp::Xor, GprSize::B32, Gpr::Rax, Gpr::Rax)
            .unwrap(); // 2 bytes
        asm.bind_label(l1); // offset 2 (unreferenced)
        asm.jmp_label(l0); // targets l0
        asm.pad_patchable_prologue(5);
        let out = asm.finish(ObjectFormat::Elf).unwrap();
        assert!(
            out.label_offsets[l0.0 as usize] >= 5,
            "referenced offset-0 label landed inside detour prefix: {}",
            out.label_offsets[l0.0 as usize]
        );
        assert!(out.label_offsets[l1.0 as usize] >= 5);
    }

    #[test]
    fn wave3_win64_tls_gs_disp32_and_coff_secrel() {
        let mut asm = Assembler::new();
        // mov rcx, qword ptr gs:[0x58] -> 65 48 8B 0C 25 58 00 00 00
        asm.mov_gs_disp32(Gpr::Rcx, 0x58);
        // lea rcx, [rcx + sym@SECREL32] -> 48 8D 89 00 00 00 00 + CoffSecRel at offset 9 + 3 = 12
        let tls_sym = SymRef(42);
        asm.lea_coff_secrel(Gpr::Rcx, tls_sym, 0);
        let out = asm.finish(ObjectFormat::Coff).unwrap();
        assert_eq!(
            &out.bytes[0..9],
            &[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00]
        );
        assert_eq!(&out.bytes[9..16], &[0x48, 0x8D, 0x89, 0, 0, 0, 0]);
        assert_eq!(out.relocs.len(), 1);
        assert_eq!(out.relocs[0].offset, 12);
        assert_eq!(out.relocs[0].kind, RelocKind::CoffSecRel);
        assert_eq!(out.relocs[0].symbol.0, 42);
        assert_eq!(out.relocs[0].addend, 0);
    }
}
