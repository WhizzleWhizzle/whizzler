//! Top-level [`Module`], [`ExternFunc`], and [`DataObject`] arenas.

use core::fmt;

use wz_target::TargetSpec;

use crate::func::{Function, FunctionMeta, Linkage, Visibility};
use crate::ids::{DataId, FuncId};
use crate::inst::{GlobalRef, Signature};

/// Target section placement for a static [`DataObject`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum DataSection {
    /// Immutable read-only data (`.rodata` / `__TEXT,__const`).
    #[default]
    Rodata = 0,
    /// Writable initialized data (`.data` / `__DATA,__data`).
    Data = 1,
    /// Writable zero-initialized data (`.bss` / `__DATA,__bss`).
    Bss = 2,
    /// Thread-local storage (`.tdata`/`.tbss` / Darwin TLV / Win64 `.tls$`).
    Tls = 3,
}

impl DataSection {
    /// Decodes a `DataSection` from its `u8` wire tag.
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Rodata),
            1 => Some(Self::Data),
            2 => Some(Self::Bss),
            3 => Some(Self::Tls),
            _ => None,
        }
    }

    /// Returns the canonical lowercase textual name.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rodata => "rodata",
            Self::Data => "data",
            Self::Bss => "bss",
            Self::Tls => "tls",
        }
    }

    /// Parses a `DataSection` from its textual name.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "rodata" => Some(Self::Rodata),
            "data" => Some(Self::Data),
            "bss" => Some(Self::Bss),
            "tls" => Some(Self::Tls),
            _ => None,
        }
    }
}

impl fmt::Display for DataSection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Relocation encoding kind for a static [`DataReloc`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum DataRelocKind {
    /// Full pointer-width absolute address relocation (`Abs64` / `CoffAddr64`).
    #[default]
    AbsPtr = 0,
    /// 32-bit image-base-relative RVA relocation (`IMAGE_REL_*_ADDR32NB`, `@IMGREL`).
    ImgRel32 = 1,
}

impl DataRelocKind {
    /// Decodes a `DataRelocKind` from its `u8` wire tag.
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::AbsPtr),
            1 => Some(Self::ImgRel32),
            _ => None,
        }
    }

    /// Returns the byte footprint written by this relocation kind for a target with
    /// `ptr_bytes`-byte pointers.
    #[inline]
    pub const fn byte_width(self, ptr_bytes: u64) -> u64 {
        match self {
            Self::AbsPtr => ptr_bytes,
            Self::ImgRel32 => 4,
        }
    }
}

/// Static relocation embedded inside a [`DataObject`] (e.g., vtables, static pointers,
/// or Windows MSVC `@IMGREL` RVA tables).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct DataReloc {
    /// Byte offset inside `DataObject::bytes`.
    pub offset: u32,
    /// Referenced function or static data symbol.
    pub target: GlobalRef,
    /// Signed byte addend added to the target address.
    pub addend: i64,
    /// Relocation width and encoding kind.
    pub kind: DataRelocKind,
}

impl DataReloc {
    /// Constructs a pointer-width absolute relocation ([`DataRelocKind::AbsPtr`]).
    #[inline]
    pub const fn abs_ptr(offset: u32, target: GlobalRef, addend: i64) -> Self {
        Self {
            offset,
            target,
            addend,
            kind: DataRelocKind::AbsPtr,
        }
    }

    /// Constructs a 32-bit image-relative RVA relocation ([`DataRelocKind::ImgRel32`]).
    #[inline]
    pub const fn img_rel32(offset: u32, target: GlobalRef, addend: i64) -> Self {
        Self {
            offset,
            target,
            addend,
            kind: DataRelocKind::ImgRel32,
        }
    }
}

/// Static global data object within a [`Module`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DataObject {
    /// Dense data object handle (`DataId(index)`).
    pub id: DataId,
    /// Symbol name.
    pub name: String,
    /// Non-zero power-of-two byte alignment.
    pub align: u32,
    /// Target object section kind.
    pub section: DataSection,
    /// Symbol linkage.
    pub linkage: Linkage,
    /// Symbol visibility.
    pub visibility: Visibility,
    /// Whether runtime writes to this object are legal (`false` for `rodata`).
    pub writable: bool,
    /// Raw initial byte contents.
    pub bytes: Vec<u8>,
    /// Embedded static relocations.
    pub relocs: Vec<DataReloc>,
}

/// External (imported) function declaration within a [`Module`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ExternFunc {
    /// Module-assigned function handle.
    pub id: FuncId,
    /// External symbol name.
    pub name: String,
    /// External ABI signature.
    pub sig: Signature,
    /// Symbol linkage.
    pub linkage: Linkage,
    /// Symbol visibility.
    pub visibility: Visibility,
}

/// Zero-byte function symbol alias mapping `name` directly onto `target`
/// (`06-wz-opt.md` §4.2 pre-late bisimulation ICF for non-address-significant functions).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FuncAlias {
    /// Alias symbol name.
    pub name: String,
    /// Canonical target function handle in this [`Module`].
    pub target: FuncId,
    /// Symbol linkage.
    pub linkage: Linkage,
    /// Symbol visibility.
    pub visibility: Visibility,
}

/// Dispatch index entry mapping a dense [`FuncId`] to either a defined [`Function`]
/// or an [`ExternFunc`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum FuncEntry {
    /// Index into `Module::functions`.
    Defined(u32),
    /// Index into `Module::extern_funcs`.
    Extern(u32),
}

/// Complete compilation unit containing target spec, data objects, external declarations,
/// defined SSA functions, and optional module-level inline assembly.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Module {
    /// Target architecture, OS, ABI, and baseline CPU features.
    pub target: TargetSpec,
    /// Defined SSA functions.
    pub functions: Vec<Function>,
    /// External function declarations.
    pub extern_funcs: Vec<ExternFunc>,
    /// Unified `FuncId` dispatch table (`func_index[fid.index()]`).
    pub func_index: Vec<FuncEntry>,
    /// Static data objects / globals.
    pub data_objects: Vec<DataObject>,
    /// Optional module-level `global_asm!` blocks.
    pub global_asm: Vec<String>,
    /// Function symbol aliases (e.g., from pre-late bisimulation ICF).
    pub aliases: Vec<FuncAlias>,
}

impl Module {
    /// Creates an empty module for `target`.
    pub fn new(target: TargetSpec) -> Self {
        Self {
            target,
            functions: Vec::new(),
            extern_funcs: Vec::new(),
            func_index: Vec::new(),
            data_objects: Vec::new(),
            global_asm: Vec::new(),
            aliases: Vec::new(),
        }
    }

    /// Declares an external function and returns its stable [`FuncId`].
    pub fn declare_extern_func(&mut self, name: impl Into<String>, sig: Signature) -> FuncId {
        let id = FuncId::from_usize(self.func_index.len());
        let ext_idx = self.extern_funcs.len() as u32;
        self.extern_funcs.push(ExternFunc {
            id,
            name: name.into(),
            sig,
            linkage: Linkage::External,
            visibility: Visibility::Default,
        });
        self.func_index.push(FuncEntry::Extern(ext_idx));
        id
    }

    /// Adds a defined empty [`Function`] with default [`FunctionMeta`] for `self.target`
    /// and returns its stable [`FuncId`].
    pub fn define_function(
        &mut self,
        name: impl Into<String>,
        sig: Signature,
        meta: Option<FunctionMeta>,
    ) -> FuncId {
        let id = FuncId::from_usize(self.func_index.len());
        let fn_idx = self.functions.len() as u32;
        let meta = meta.unwrap_or_else(|| FunctionMeta::new(self.target.features));
        self.functions.push(Function::new(id, name, sig, meta));
        self.func_index.push(FuncEntry::Defined(fn_idx));
        id
    }

    /// Adds a static [`DataObject`] and returns its [`DataId`].
    pub fn add_data_object(
        &mut self,
        name: impl Into<String>,
        align: u32,
        section: DataSection,
        bytes: Vec<u8>,
    ) -> DataId {
        let id = DataId::from_usize(self.data_objects.len());
        let writable = !matches!(section, DataSection::Rodata);
        self.data_objects.push(DataObject {
            id,
            name: name.into(),
            align,
            section,
            linkage: Linkage::External,
            visibility: Visibility::Default,
            writable,
            bytes,
            relocs: Vec::new(),
        });
        id
    }

    /// Returns the total number of functions (defined + external).
    #[inline]
    pub fn total_funcs(&self) -> usize {
        self.func_index.len()
    }

    /// Looks up a defined [`Function`] by [`FuncId`].
    #[inline]
    pub fn defined_func(&self, id: FuncId) -> Option<&Function> {
        if id.is_invalid() {
            return None;
        }
        match self.func_index.get(id.index())? {
            FuncEntry::Defined(idx) => self.functions.get(*idx as usize),
            FuncEntry::Extern(_) => None,
        }
    }

    /// Looks up a mutable defined [`Function`] by [`FuncId`].
    #[inline]
    pub fn defined_func_mut(&mut self, id: FuncId) -> Option<&mut Function> {
        if id.is_invalid() {
            return None;
        }
        match *self.func_index.get(id.index())? {
            FuncEntry::Defined(idx) => self.functions.get_mut(idx as usize),
            FuncEntry::Extern(_) => None,
        }
    }

    /// Looks up an [`ExternFunc`] by [`FuncId`].
    #[inline]
    pub fn extern_func(&self, id: FuncId) -> Option<&ExternFunc> {
        if id.is_invalid() {
            return None;
        }
        match self.func_index.get(id.index())? {
            FuncEntry::Extern(idx) => self.extern_funcs.get(*idx as usize),
            FuncEntry::Defined(_) => None,
        }
    }

    /// Returns the [`Signature`] of any defined or external function.
    #[inline]
    pub fn func_signature(&self, id: FuncId) -> Option<&Signature> {
        if id.is_invalid() {
            return None;
        }
        match self.func_index.get(id.index())? {
            FuncEntry::Defined(idx) => self.functions.get(*idx as usize).map(|f| &f.sig),
            FuncEntry::Extern(idx) => self.extern_funcs.get(*idx as usize).map(|f| &f.sig),
        }
    }

    /// Returns the symbol name of any defined or external function.
    #[inline]
    pub fn func_name(&self, id: FuncId) -> Option<&str> {
        if id.is_invalid() {
            return None;
        }
        match self.func_index.get(id.index())? {
            FuncEntry::Defined(idx) => self.functions.get(*idx as usize).map(|f| f.name.as_str()),
            FuncEntry::Extern(idx) => self
                .extern_funcs
                .get(*idx as usize)
                .map(|f| f.name.as_str()),
        }
    }

    /// Looks up a [`FuncId`] by symbol name.
    pub fn find_func_by_name(&self, name: &str) -> Option<FuncId> {
        for (i, entry) in self.func_index.iter().enumerate() {
            let entry_name = match entry {
                FuncEntry::Defined(idx) => self.functions[*idx as usize].name.as_str(),
                FuncEntry::Extern(idx) => self.extern_funcs[*idx as usize].name.as_str(),
            };
            if entry_name == name {
                return Some(FuncId::from_usize(i));
            }
        }
        None
    }

    /// Adds a function symbol alias referencing `target`.
    pub fn add_alias(
        &mut self,
        name: impl Into<String>,
        target: FuncId,
        linkage: Linkage,
        visibility: Visibility,
    ) {
        self.aliases.push(FuncAlias {
            name: name.into(),
            target,
            linkage,
            visibility,
        });
    }

    /// Looks up a [`FuncAlias`] by symbol name.
    pub fn find_alias_by_name(&self, name: &str) -> Option<&FuncAlias> {
        self.aliases.iter().find(|a| a.name == name)
    }

    /// Looks up a [`DataObject`] by [`DataId`].
    #[inline]
    pub fn data_object(&self, id: DataId) -> Option<&DataObject> {
        if id.is_invalid() {
            return None;
        }
        self.data_objects.get(id.index())
    }

    /// Looks up a [`DataId`] by symbol name.
    pub fn find_data_by_name(&self, name: &str) -> Option<DataId> {
        self.data_objects
            .iter()
            .find(|d| d.name == name)
            .map(|d| d.id)
    }
}
