//! External relocations recorded by the [`super::Assembler`].
//!
//! [`RelocKind`] is the AArch64 subset the backend emits; every variant maps
//! 1:1 onto a `wz_obj::RelocKind` (see [`RelocKind::to_obj`]), and therefore
//! onto a Mach-O `ARM64_RELOC_*` type when written by `wz_obj`.

/// Reference to a symbol in the enclosing object module (maps to
/// `wz_obj::ObjSymbolId`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct SymRef(pub u32);

impl From<SymRef> for wz_obj::ObjSymbolId {
    fn from(s: SymRef) -> Self {
        wz_obj::ObjSymbolId(s.0)
    }
}

/// AArch64 relocation kinds emitted by the assembler.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum RelocKind {
    /// `b sym` (tail call) — `ARM64_RELOC_BRANCH26`.
    Branch26,
    /// `bl sym` — `ARM64_RELOC_BRANCH26`.
    Call26,
    /// `adrp xd, sym@PAGE` — `ARM64_RELOC_PAGE21`.
    Page21,
    /// `add xd, xn, sym@PAGEOFF` — `ARM64_RELOC_PAGEOFF12`.
    PageOff12,
    /// `ldr/str` (1-byte access) `[xn, sym@PAGEOFF]`.
    PageOff12LdSt1,
    /// 2-byte access.
    PageOff12LdSt2,
    /// 4-byte access.
    PageOff12LdSt4,
    /// 8-byte access.
    PageOff12LdSt8,
    /// 16-byte access.
    PageOff12LdSt16,
    /// `adrp xd, sym@GOTPAGE` — `ARM64_RELOC_GOT_LOAD_PAGE21`.
    GotLoadPage21,
    /// `ldr xd, [xn, sym@GOTPAGEOFF]` — `ARM64_RELOC_GOT_LOAD_PAGEOFF12`.
    GotLoadPageOff12,
    /// `adrp x0, sym@TLVPPAGE` — `ARM64_RELOC_TLVP_LOAD_PAGE21`.
    TlvpLoadPage21,
    /// `ldr x0, [x0, sym@TLVPPAGEOFF]` — `ARM64_RELOC_TLVP_LOAD_PAGEOFF12`.
    TlvpLoadPageOff12,
    /// ELF TLS Initial-Exec `adrp xt, :gottprel:sym` — `R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21`.
    TlsIePage21,
    /// ELF TLS Initial-Exec `ldr xt, [xt, :gottprel_lo12:sym]` — `R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC`.
    TlsIePageOff12,
    /// ELF TLS Local-Exec `add xd, xn, :tprel_hi12:sym, lsl #12` — `R_AARCH64_TLSLE_ADD_TPREL_HI12`.
    TlsLeHi12,
    /// ELF TLS Local-Exec `add xd, xn, :tprel_lo12_nc:sym` — `R_AARCH64_TLSLE_ADD_TPREL_LO12_NC`.
    TlsLeLo12,
    /// 8-byte absolute address — `ARM64_RELOC_UNSIGNED` / `R_AARCH64_ABS64` / `IMAGE_REL_ARM64_ADDR64`.
    Abs64,
}

impl RelocKind {
    /// The corresponding `wz_obj` relocation kind (ELF / Mach-O default).
    pub const fn to_obj(self) -> wz_obj::RelocKind {
        use wz_obj::RelocKind as O;
        match self {
            RelocKind::Branch26 => O::Arm64Branch26,
            RelocKind::Call26 => O::Arm64Call26,
            RelocKind::Page21 => O::Arm64Page21,
            RelocKind::PageOff12 => O::Arm64PageOff12,
            RelocKind::PageOff12LdSt1 => O::Arm64PageOff12LdSt1,
            RelocKind::PageOff12LdSt2 => O::Arm64PageOff12LdSt2,
            RelocKind::PageOff12LdSt4 => O::Arm64PageOff12LdSt4,
            RelocKind::PageOff12LdSt8 => O::Arm64PageOff12LdSt8,
            RelocKind::PageOff12LdSt16 => O::Arm64PageOff12LdSt16,
            RelocKind::GotLoadPage21 => O::Arm64GotLoadPage21,
            RelocKind::GotLoadPageOff12 => O::Arm64GotLoadPageOff12,
            RelocKind::TlvpLoadPage21 => O::Arm64TlvpLoadPage21,
            RelocKind::TlvpLoadPageOff12 => O::Arm64TlvpLoadPageOff12,
            RelocKind::TlsIePage21 => O::Arm64TlsIePage21,
            RelocKind::TlsIePageOff12 => O::Arm64TlsIePageOff12,
            RelocKind::TlsLeHi12 => O::Arm64TlsLeHi12,
            RelocKind::TlsLeLo12 => O::Arm64TlsLeLo12,
            RelocKind::Abs64 => O::Abs64,
        }
    }

    /// Format-specific `wz_obj` relocation kind (`MachO`, `Elf`, `Coff`).
    pub const fn to_obj_for(self, format: wz_target::ObjectFormat) -> wz_obj::RelocKind {
        use wz_obj::RelocKind as O;
        match format {
            wz_target::ObjectFormat::Coff => match self {
                RelocKind::Branch26 | RelocKind::Call26 => O::CoffArm64Branch26,
                RelocKind::Page21 => O::CoffArm64PageBaseRel21,
                RelocKind::PageOff12 => O::CoffArm64PageOffset12A,
                RelocKind::PageOff12LdSt1
                | RelocKind::PageOff12LdSt2
                | RelocKind::PageOff12LdSt4
                | RelocKind::PageOff12LdSt8
                | RelocKind::PageOff12LdSt16 => O::CoffArm64PageOffset12L,
                RelocKind::Abs64 => O::CoffAddr64,
                _ => self.to_obj(),
            },
            wz_target::ObjectFormat::MachO | wz_target::ObjectFormat::Elf => self.to_obj(),
        }
    }

    /// The `PAGEOFF12` load/store kind for an access of `1 << log2` bytes.
    pub const fn pageoff_ldst(log2: u32) -> RelocKind {
        match log2 {
            0 => RelocKind::PageOff12LdSt1,
            1 => RelocKind::PageOff12LdSt2,
            2 => RelocKind::PageOff12LdSt4,
            3 => RelocKind::PageOff12LdSt8,
            _ => RelocKind::PageOff12LdSt16,
        }
    }
}

/// An external relocation: patch the instruction (or 8-byte datum) at
/// `offset` within the function's code with the address of `symbol + addend`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ExtReloc {
    pub offset: u32,
    pub kind: RelocKind,
    pub symbol: SymRef,
    pub addend: i64,
}

impl ExtReloc {
    /// Converts to a `wz_obj` relocation.
    pub fn to_obj(&self) -> wz_obj::Relocation {
        wz_obj::Relocation {
            offset: self.offset,
            symbol: self.symbol.into(),
            kind: self.kind.to_obj(),
            addend: self.addend,
        }
    }

    /// Converts to a `wz_obj` relocation for the given container `format`.
    pub fn to_obj_for(&self, format: wz_target::ObjectFormat) -> wz_obj::Relocation {
        wz_obj::Relocation {
            offset: self.offset,
            symbol: self.symbol.into(),
            kind: self.kind.to_obj_for(format),
            addend: self.addend,
        }
    }
}
