//! Deterministic small-step reference interpreter for `wz-ir`.
//!
//! Provides bounded fuel execution, provenance-tracked shadow memory catching
//! OOB/UAF/uninitialized/read-only/alignment violations, exact scalar, IEEE-754 float,
//! wide SIMD (`V128`/`V256`/`V512`), atomic, call/tail-call, and dual Itanium + MSVC SEH
//! unwinding semantics.

use core::fmt;
use std::collections::{BTreeMap, HashMap};

use crate::func::Function;
use crate::ids::{BlockId, DataId, FuncId, InstId, SlotId, ValueId};
use crate::inst::{
    AbiExt, AtomicRmwOp, CallTarget, ConstData, EhAux, FCmpPred, GlobalRef, ICmpPred, Inst,
    InstFlags, Opcode, Signature, TrapCode,
};
use crate::module::Module;
use crate::types::{LaneType, TypeId, VecWidth};

/// Unique allocation identifier inside [`ShadowMemory`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct AllocId(pub u64);

/// Provenance-tracked pointer value inside the reference interpreter.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct Pointer {
    /// Target allocation, or `None` for null / provenance-less integer-cast pointers.
    pub alloc: Option<AllocId>,
    /// Signed byte offset relative to `alloc`'s base (or raw address if `alloc == None`).
    pub offset: i64,
}

impl Pointer {
    /// Null pointer (`alloc = None, offset = 0`).
    pub const NULL: Self = Self {
        alloc: None,
        offset: 0,
    };
}

/// Runtime value held by an SSA register during interpretation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InterpValue {
    /// Two's-complement integer value masked to `width` bits (`1`, `8`, `16`, `32`, `64`, `128`).
    Int { bits: u128, width: u8 },
    /// Exact IEEE-754 float bits (`16`, `32`, `64`, or `128` bits).
    Float { bits: u128, width: u8 },
    /// Provenance-tracked pointer (may also point to a function allocation).
    Ptr(Pointer),
    /// Fixed-width SIMD vector stored in little-endian bytes (`width.bytes()` active bytes).
    Vec {
        bytes: [u8; 64],
        width: VecWidth,
        lane: LaneType,
    },
    /// 2-element pair value `(first, second)`.
    Pair(Box<InterpValue>, Box<InterpValue>),
    /// 3- or 4-element homogeneous multi-return tuple value.
    Multi(Vec<InterpValue>),
    /// Structured EH funclet / catch-switch token.
    Token {
        /// Defining pad/switch instruction.
        def_inst: InstId,
        /// Optional enclosing parent pad token.
        parent: Option<InstId>,
    },
    /// Uninitialized `undef` value.
    Undef(TypeId),
    /// Deferred-UB `poison` value.
    Poison(TypeId),
}

impl InterpValue {
    /// Creates an integer value masked to `width` bits.
    #[inline]
    pub fn int(bits: u128, width: u8) -> Self {
        Self::Int {
            bits: bits & int_mask(width),
            width,
        }
    }

    /// Creates an `I1` boolean value.
    #[inline]
    pub fn bool_val(b: bool) -> Self {
        Self::Int {
            bits: u128::from(b),
            width: 1,
        }
    }

    /// Creates an `I32` value.
    #[inline]
    pub fn i32(v: i32) -> Self {
        Self::Int {
            bits: (v as u32) as u128,
            width: 32,
        }
    }

    /// Creates an `I64` value.
    #[inline]
    pub fn i64(v: i64) -> Self {
        Self::Int {
            bits: (v as u64) as u128,
            width: 64,
        }
    }

    /// Creates an `F32` value.
    #[inline]
    pub fn f32(v: f32) -> Self {
        Self::Float {
            bits: v.to_bits() as u128,
            width: 32,
        }
    }

    /// Creates an `F64` value.
    #[inline]
    pub fn f64(v: f64) -> Self {
        Self::Float {
            bits: v.to_bits() as u128,
            width: 64,
        }
    }

    /// Returns the `u64` value if this is an integer fitting in 64 bits.
    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::Int { bits, width } if width <= 64 => Some(bits as u64),
            _ => None,
        }
    }

    /// Returns the `i64` sign-extended value if this is an integer fitting in 64 bits.
    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::Int { bits, width } if width <= 64 => Some(sign_extend(bits, width) as i64),
            _ => None,
        }
    }

    /// Returns the `u128` raw bits if this is an integer.
    #[inline]
    pub fn as_int_bits(&self) -> Option<(u128, u8)> {
        match *self {
            Self::Int { bits, width } => Some((bits, width)),
            _ => None,
        }
    }

    /// Constructs a canonical zero value for `ty`.
    pub fn zero_of(ty: TypeId) -> Option<Self> {
        if let Some(w) = ty.int_bits() {
            Some(Self::Int { bits: 0, width: w })
        } else if let Some(w) = ty.float_bits() {
            Some(Self::Float { bits: 0, width: w })
        } else if ty.is_ptr() {
            Some(Self::Ptr(Pointer::NULL))
        } else if let Some((width, lane, _)) = ty.vec_info() {
            Some(Self::Vec {
                bytes: [0u8; 64],
                width,
                lane,
            })
        } else if let Some((a, b)) = ty.pair_elements() {
            Some(Self::Pair(
                Box::new(Self::zero_of(a)?),
                Box::new(Self::zero_of(b)?),
            ))
        } else if let Some((elem, count)) = ty.multi_elements() {
            let z = Self::zero_of(elem)?;
            Some(Self::Multi(vec![z; count as usize]))
        } else {
            None
        }
    }
}

/// Structured runtime error or UB trap produced by [`Interpreter`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InterpError {
    /// Execution exceeded `step_fuel`.
    OutOfFuel,
    /// Call stack exceeded `max_call_depth`.
    StackOverflow,
    /// Executed `Unreachable`.
    UnreachableReached,
    /// Division or remainder by zero.
    DivisionByZero,
    /// Signed `MIN / -1` or `MIN % -1` overflow.
    SignedDivisionOverflow,
    /// Float-to-int truncating cast out of range or NaN.
    InvalidFloatToIntCast,
    /// Consumed a `poison` value in control flow, memory, division, or side-effecting op.
    PoisonUse,
    /// Consumed an `undef` value in control flow, memory, or division.
    UndefUse,
    /// Dereferenced a null or provenance-less invalid pointer.
    NullOrInvalidPtr,
    /// Memory access outside `[0, alloc_size)`.
    OutOfBounds {
        alloc: AllocId,
        offset: i64,
        access_size: usize,
        alloc_size: usize,
    },
    /// Access to a dead stack frame or slot outside `LifetimeStart`..`LifetimeEnd`.
    UseAfterFree { alloc: AllocId },
    /// Read from an uninitialized byte in shadow memory.
    UninitializedRead { alloc: AllocId, offset: usize },
    /// Write to immutable `rodata` or function memory.
    WriteToReadOnly { alloc: AllocId },
    /// Memory access violated explicit alignment requirement.
    MisalignedAccess { addr: u64, align: u32 },
    /// `Memcpy` source and destination byte ranges overlapped.
    OverlappingMemcpy,
    /// Called an external function with no registered handler.
    UnhandledExternCall(String),
    /// Executed an `InlineAsm` instruction (not supported by target-neutral interpreter).
    UnsupportedInlineAsm,
    /// Invalid function pointer or malformed IR encountered at runtime.
    InvalidRuntimeState(String),
}

impl fmt::Display for InterpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for InterpError {}

/// Observable termination status of an interpreter run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InterpStatus {
    /// Root function returned normally with zero, one, or two values.
    Returned(Vec<InterpValue>),
    /// Executed a deterministic `Trap(code)` instruction.
    Trapped(TrapCode),
    /// An exception unwound past the root frame without being caught.
    Unwound {
        /// Exception object pointer.
        exn_ptr: Pointer,
        /// Exception selector code.
        selector: i32,
    },
}

/// Complete deterministic outcome returned by [`Interpreter::run`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InterpOutcome {
    /// Return values, deterministic trap, or unhandled unwind state.
    pub status: InterpStatus,
    /// Total number of IR instructions executed.
    pub steps_executed: u64,
    /// Deterministic BLAKE3 digest of all writable static data memory after execution.
    pub memory_digest: [u8; 32],
}

/// Action returned by a host-registered external function callback.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ExternAction {
    /// External function returned normally with `vals`.
    Return(Vec<InterpValue>),
    /// External function raised an exception triggering stack unwinding.
    Unwind {
        /// Exception object pointer.
        exn_ptr: Pointer,
        /// Exception selector value.
        selector: i32,
    },
}

/// Callback type for simulating external function calls in [`Interpreter`].
pub type ExternHandler = fn(&mut ShadowMemory, &[InterpValue]) -> Result<ExternAction, InterpError>;

// ===========================================================================
// Shadow Memory Model
// ===========================================================================

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum AllocKind {
    StackSlot,
    GlobalData(DataId),
    FunctionCode(FuncId),
    External,
}

#[derive(Clone, Debug)]
struct Allocation {
    id: AllocId,
    base_addr: u64,
    size: usize,
    writable: bool,
    live: bool,
    kind: AllocKind,
    bytes: Vec<u8>,
    init: Vec<bool>,
    /// Pointer provenance tracked at byte offsets where 8-byte pointers were stored.
    provenance: BTreeMap<usize, AllocId>,
}

/// Provenance-tracking shadow memory enforcing bounds, liveness, mutability,
/// alignment, and per-byte initialization safety.
#[derive(Clone, Debug)]
pub struct ShadowMemory {
    allocs: BTreeMap<AllocId, Allocation>,
    next_id: u64,
    next_addr: u64,
    data_allocs: HashMap<DataId, AllocId>,
    func_allocs: HashMap<FuncId, AllocId>,
    zero_init_stack_slots: bool,
}

impl ShadowMemory {
    fn new() -> Self {
        Self {
            allocs: BTreeMap::new(),
            next_id: 1,
            next_addr: 0x1000_0000,
            data_allocs: HashMap::new(),
            func_allocs: HashMap::new(),
            zero_init_stack_slots: false,
        }
    }

    fn alloc_internal(
        &mut self,
        size: usize,
        align: u32,
        writable: bool,
        live: bool,
        initialized: bool,
        kind: AllocKind,
    ) -> AllocId {
        let id = AllocId(self.next_id);
        self.next_id += 1;
        let a = (align.max(16) as u64).next_power_of_two();
        let base_addr = (self.next_addr + a - 1) & !(a - 1);
        let stride = (size as u64).max(16);
        self.next_addr = base_addr.saturating_add(stride).saturating_add(64);
        self.allocs.insert(
            id,
            Allocation {
                id,
                base_addr,
                size,
                writable,
                live,
                kind,
                bytes: vec![0u8; size],
                init: vec![initialized; size],
                provenance: BTreeMap::new(),
            },
        );
        id
    }

    /// Allocates an external host buffer initialized with `bytes` and returns its pointer.
    pub fn alloc_external(&mut self, bytes: &[u8], align: u32, writable: bool) -> Pointer {
        let id = self.alloc_internal(
            bytes.len(),
            align,
            writable,
            true,
            true,
            AllocKind::External,
        );
        if let Some(a) = self.allocs.get_mut(&id) {
            a.bytes.copy_from_slice(bytes);
        }
        Pointer {
            alloc: Some(id),
            offset: 0,
        }
    }

    /// Reads raw bytes from an external allocation (for host inspection).
    pub fn read_alloc_bytes(&self, id: AllocId) -> Option<&[u8]> {
        self.allocs.get(&id).map(|a| a.bytes.as_slice())
    }

    fn ptr_to_addr(&self, p: Pointer) -> u64 {
        match p.alloc {
            Some(id) => self
                .allocs
                .get(&id)
                .map_or(0, |a| a.base_addr.wrapping_add(p.offset as u64)),
            None => p.offset as u64,
        }
    }

    fn addr_to_ptr(&self, addr: u64) -> Pointer {
        if addr == 0 {
            return Pointer::NULL;
        }
        for alloc in self.allocs.values() {
            let end = alloc.base_addr.saturating_add(alloc.size as u64);
            if addr >= alloc.base_addr && addr <= end {
                return Pointer {
                    alloc: Some(alloc.id),
                    offset: (addr - alloc.base_addr) as i64,
                };
            }
        }
        Pointer {
            alloc: None,
            offset: addr as i64,
        }
    }

    fn resolve_func_ptr(&self, p: Pointer) -> Option<FuncId> {
        let id = p.alloc?;
        if p.offset != 0 {
            return None;
        }
        let alloc = self.allocs.get(&id)?;
        match alloc.kind {
            AllocKind::FunctionCode(fid) => Some(fid),
            _ => None,
        }
    }

    fn check_access(
        &self,
        ptr: Pointer,
        size: usize,
        align: u32,
        write: bool,
    ) -> Result<(AllocId, usize), InterpError> {
        if align == 0 || !align.is_power_of_two() {
            return Err(InterpError::MisalignedAccess { addr: 0, align });
        }
        let alloc_id = ptr.alloc.ok_or(InterpError::NullOrInvalidPtr)?;
        let alloc = self
            .allocs
            .get(&alloc_id)
            .ok_or(InterpError::UseAfterFree { alloc: alloc_id })?;
        if !alloc.live {
            return Err(InterpError::UseAfterFree { alloc: alloc_id });
        }
        let addr = alloc.base_addr.wrapping_add(ptr.offset as u64);
        if addr % (align as u64) != 0 {
            return Err(InterpError::MisalignedAccess { addr, align });
        }
        if ptr.offset < 0 {
            return Err(InterpError::OutOfBounds {
                alloc: alloc_id,
                offset: ptr.offset,
                access_size: size,
                alloc_size: alloc.size,
            });
        }
        let off = ptr.offset as usize;
        let end = off.checked_add(size).ok_or(InterpError::OutOfBounds {
            alloc: alloc_id,
            offset: ptr.offset,
            access_size: size,
            alloc_size: alloc.size,
        })?;
        if end > alloc.size {
            return Err(InterpError::OutOfBounds {
                alloc: alloc_id,
                offset: ptr.offset,
                access_size: size,
                alloc_size: alloc.size,
            });
        }
        if write && !alloc.writable {
            return Err(InterpError::WriteToReadOnly { alloc: alloc_id });
        }
        Ok((alloc_id, off))
    }

    fn check_base_alignment(&self, ptr: Pointer, align: u32) -> Result<(), InterpError> {
        if align == 0 || !align.is_power_of_two() {
            return Err(InterpError::MisalignedAccess { addr: 0, align });
        }
        let alloc_id = ptr.alloc.ok_or(InterpError::NullOrInvalidPtr)?;
        let alloc = self
            .allocs
            .get(&alloc_id)
            .ok_or(InterpError::UseAfterFree { alloc: alloc_id })?;
        if !alloc.live {
            return Err(InterpError::UseAfterFree { alloc: alloc_id });
        }
        let addr = alloc.base_addr.wrapping_add(ptr.offset as u64);
        if addr % (align as u64) != 0 {
            return Err(InterpError::MisalignedAccess { addr, align });
        }
        Ok(())
    }

    fn read_checked(&self, ptr: Pointer, size: usize, align: u32) -> Result<Vec<u8>, InterpError> {
        let (alloc_id, off) = self.check_access(ptr, size, align, false)?;
        let alloc = &self.allocs[&alloc_id];
        for (i, &is_init) in alloc.init.iter().enumerate().skip(off).take(size) {
            if !is_init {
                return Err(InterpError::UninitializedRead {
                    alloc: alloc_id,
                    offset: i,
                });
            }
        }
        Ok(alloc.bytes[off..off + size].to_vec())
    }

    fn read_ptr_checked(&self, ptr: Pointer, align: u32) -> Result<Pointer, InterpError> {
        let (alloc_id, off) = self.check_access(ptr, 8, align, false)?;
        let alloc = &self.allocs[&alloc_id];
        for (i, &is_init) in alloc.init.iter().enumerate().skip(off).take(8) {
            if !is_init {
                return Err(InterpError::UninitializedRead {
                    alloc: alloc_id,
                    offset: i,
                });
            }
        }
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&alloc.bytes[off..off + 8]);
        let addr = u64::from_le_bytes(raw);
        if let Some(&prov_id) = alloc.provenance.get(&off)
            && let Some(target_alloc) = self.allocs.get(&prov_id)
        {
            return Ok(Pointer {
                alloc: Some(prov_id),
                offset: addr.wrapping_sub(target_alloc.base_addr) as i64,
            });
        }
        Ok(self.addr_to_ptr(addr))
    }

    fn write_checked(&mut self, ptr: Pointer, data: &[u8], align: u32) -> Result<(), InterpError> {
        let (alloc_id, off) = self.check_access(ptr, data.len(), align, true)?;
        let end = off + data.len();
        let alloc = self.allocs.get_mut(&alloc_id).unwrap();
        alloc.bytes[off..end].copy_from_slice(data);
        for b in &mut alloc.init[off..end] {
            *b = true;
        }
        clear_provenance_range(&mut alloc.provenance, off, end);
        Ok(())
    }

    fn write_ptr_checked(
        &mut self,
        ptr: Pointer,
        val: Pointer,
        align: u32,
    ) -> Result<(), InterpError> {
        let addr = self.ptr_to_addr(val);
        let (alloc_id, off) = self.check_access(ptr, 8, align, true)?;
        let end = off + 8;
        let alloc = self.allocs.get_mut(&alloc_id).unwrap();
        alloc.bytes[off..end].copy_from_slice(&addr.to_le_bytes());
        for b in &mut alloc.init[off..end] {
            *b = true;
        }
        clear_provenance_range(&mut alloc.provenance, off, end);
        if let Some(prov) = val.alloc {
            alloc.provenance.insert(off, prov);
        }
        Ok(())
    }

    fn copy_memory(
        &mut self,
        dst: Pointer,
        src: Pointer,
        len: usize,
        align: u32,
        allow_overlap: bool,
    ) -> Result<(), InterpError> {
        if len == 0 {
            return Ok(());
        }
        let (dst_id, dst_off) = self.check_access(dst, len, align, true)?;
        let (src_id, src_off) = self.check_access(src, len, align, false)?;
        if !allow_overlap && dst_id == src_id {
            let d_end = dst_off + len;
            let s_end = src_off + len;
            if dst_off < s_end && src_off < d_end {
                return Err(InterpError::OverlappingMemcpy);
            }
        }
        // Snapshot source bytes, init flags, and contained pointer provenances
        let (src_bytes, src_init, src_provs) = {
            let s = &self.allocs[&src_id];
            let bytes = s.bytes[src_off..src_off + len].to_vec();
            let init = s.init[src_off..src_off + len].to_vec();
            let provs: Vec<(usize, AllocId)> = s
                .provenance
                .range(src_off..src_off + len)
                .filter(|&(&k, _)| k + 8 <= src_off + len)
                .map(|(&k, &v)| (k - src_off, v))
                .collect();
            (bytes, init, provs)
        };
        let d = self.allocs.get_mut(&dst_id).unwrap();
        d.bytes[dst_off..dst_off + len].copy_from_slice(&src_bytes);
        d.init[dst_off..dst_off + len].copy_from_slice(&src_init);
        clear_provenance_range(&mut d.provenance, dst_off, dst_off + len);
        for (rel, prov) in src_provs {
            d.provenance.insert(dst_off + rel, prov);
        }
        Ok(())
    }

    fn memset_memory(
        &mut self,
        dst: Pointer,
        byte: u8,
        len: usize,
        align: u32,
    ) -> Result<(), InterpError> {
        if len == 0 {
            return Ok(());
        }
        let (dst_id, dst_off) = self.check_access(dst, len, align, true)?;
        let d = self.allocs.get_mut(&dst_id).unwrap();
        for b in &mut d.bytes[dst_off..dst_off + len] {
            *b = byte;
        }
        for i in &mut d.init[dst_off..dst_off + len] {
            *i = true;
        }
        clear_provenance_range(&mut d.provenance, dst_off, dst_off + len);
        Ok(())
    }

    fn compute_writable_global_digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        for alloc in self.allocs.values() {
            if let AllocKind::GlobalData(did) = alloc.kind
                && alloc.writable
            {
                hasher.update(&did.raw().to_le_bytes());
                hasher.update(&(alloc.size as u64).to_le_bytes());
                hasher.update(&alloc.bytes);
                for &init in &alloc.init {
                    hasher.update(&[u8::from(init)]);
                }
            }
        }
        *hasher.finalize().as_bytes()
    }
}

fn clear_provenance_range(prov: &mut BTreeMap<usize, AllocId>, start: usize, end: usize) {
    let lo = start.saturating_sub(7);
    let keys: Vec<usize> = prov
        .range(lo..end)
        .filter(|&(&k, _)| k + 8 > start && k < end)
        .map(|(&k, _)| k)
        .collect();
    for k in keys {
        prov.remove(&k);
    }
}

// ===========================================================================
// Interpreter Configuration & Execution Engine
// ===========================================================================

/// Configuration knobs for [`Interpreter`].
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct InterpConfig {
    /// Maximum number of IR instructions executed before returning [`InterpError::OutOfFuel`].
    pub step_fuel: u64,
    /// Maximum active call stack depth before returning [`InterpError::StackOverflow`].
    pub max_call_depth: usize,
}

impl Default for InterpConfig {
    fn default() -> Self {
        Self {
            step_fuel: 1_000_000,
            max_call_depth: 256,
        }
    }
}

#[derive(Clone, Debug)]
struct Frame {
    func_id: FuncId,
    cur_bb: BlockId,
    cur_inst: InstId,
    regs: Vec<Option<InterpValue>>,
    slot_allocs: Vec<AllocId>,
    /// Where to store the result and continue when a callee returns normally.
    return_target: Option<ReturnCont>,
    /// LIFO stack of active pending unwind payloads in this frame (supports nested SEH funclets).
    pending_unwinds: Vec<PendingUnwind>,
}

#[derive(Clone, Debug)]
struct ReturnCont {
    result_vid: ValueId,
    /// If `Some((normal_bb, unwind_bb))`, this call was an `Invoke`.
    invoke_targets: Option<(BlockId, BlockId)>,
}

#[derive(Copy, Clone, Debug)]
struct PendingUnwind {
    exn_ptr: Pointer,
    selector: i32,
}

/// Deterministic small-step reference interpreter for verified `wz-ir` modules.
pub struct Interpreter<'m> {
    module: &'m Module,
    config: InterpConfig,
    memory: ShadowMemory,
    extern_handlers: HashMap<String, ExternHandler>,
}

impl<'m> Interpreter<'m> {
    /// Initializes a new interpreter with fresh shadow memory populated from `module`'s
    /// static [`DataObject`](crate::DataObject)s and function symbols.
    pub fn new(module: &'m Module, config: InterpConfig) -> Self {
        let mut memory = ShadowMemory::new();

        // Allocate immutable function-code stubs so AddrOfGlobal(FuncId) produces valid pointers
        for i in 0..module.func_index.len() {
            let fid = FuncId::from_usize(i);
            let aid =
                memory.alloc_internal(16, 16, false, true, true, AllocKind::FunctionCode(fid));
            memory.func_allocs.insert(fid, aid);
        }

        // Allocate static data objects
        for d in &module.data_objects {
            let aid = memory.alloc_internal(
                d.bytes.len(),
                d.align,
                d.writable,
                true,
                true,
                AllocKind::GlobalData(d.id),
            );
            if let Some(alloc) = memory.allocs.get_mut(&aid) {
                alloc.bytes.copy_from_slice(&d.bytes);
            }
            memory.data_allocs.insert(d.id, aid);
        }

        // Apply static data relocations
        for d in &module.data_objects {
            let aid = memory.data_allocs[&d.id];
            for reloc in &d.relocs {
                let target_alloc = match reloc.target {
                    GlobalRef::Data(did) => memory.data_allocs.get(&did).copied(),
                    GlobalRef::Func(fid) => memory.func_allocs.get(&fid).copied(),
                };
                if let Some(ta) = target_alloc {
                    let target_base = memory.allocs[&ta].base_addr;
                    let patched = target_base.wrapping_add(reloc.addend as u64);
                    let off = reloc.offset as usize;
                    if let Some(alloc) = memory.allocs.get_mut(&aid) {
                        match reloc.kind {
                            crate::module::DataRelocKind::AbsPtr => {
                                if off + 8 <= alloc.bytes.len() {
                                    alloc.bytes[off..off + 8]
                                        .copy_from_slice(&patched.to_le_bytes());
                                    alloc.provenance.insert(off, ta);
                                }
                            }
                            crate::module::DataRelocKind::ImgRel32 => {
                                if off + 4 <= alloc.bytes.len() {
                                    alloc.bytes[off..off + 4]
                                        .copy_from_slice(&(patched as u32).to_le_bytes());
                                }
                            }
                        }
                    }
                }
            }
        }

        Self {
            module,
            config,
            memory,
            extern_handlers: HashMap::new(),
        }
    }

    /// Configures whether stack slots start zero-initialized (including across
    /// `Opcode::LifetimeStart`). Defaults to `false` so uninitialized reads trap
    /// with [`InterpError::UninitializedRead`]; set to `true` when interpreting
    /// MIR-lowered Rust functions whose ABI/aggregate loads may read padding bytes.
    pub fn with_zero_init_stack_slots(mut self, enabled: bool) -> Self {
        self.memory.zero_init_stack_slots = enabled;
        self
    }

    /// Registers a host callback for an external function symbol.
    pub fn register_extern(&mut self, name: impl Into<String>, handler: ExternHandler) {
        self.extern_handlers.insert(name.into(), handler);
    }

    /// Borrows the interpreter's [`ShadowMemory`].
    #[inline]
    pub fn memory(&self) -> &ShadowMemory {
        &self.memory
    }

    /// Mutably borrows the interpreter's [`ShadowMemory`] (e.g. to allocate external buffers).
    #[inline]
    pub fn memory_mut(&mut self) -> &mut ShadowMemory {
        &mut self.memory
    }

    /// Executes `entry` with `args`, returning deterministic [`InterpOutcome`] or [`InterpError`].
    pub fn run(
        &mut self,
        entry: FuncId,
        args: &[InterpValue],
    ) -> Result<InterpOutcome, InterpError> {
        let mut stack: Vec<Frame> = Vec::new();
        let entry_frame = self.create_frame(entry, args)?;
        stack.push(entry_frame);

        let mut steps: u64 = 0;

        while let Some(frame) = stack.last_mut() {
            if steps >= self.config.step_fuel {
                return Err(InterpError::OutOfFuel);
            }
            let func = self
                .module
                .defined_func(frame.func_id)
                .ok_or_else(|| InterpError::InvalidRuntimeState("missing function".to_owned()))?;
            let inst_id = frame.cur_inst;
            if inst_id.is_invalid() || inst_id.index() >= func.insts.len() {
                return Err(InterpError::InvalidRuntimeState(
                    "instruction pointer out of bounds".to_owned(),
                ));
            }
            let inst = func.insts[inst_id.index()];
            let next_in_bb = func.inst_links[inst_id.index()].next;
            steps += 1;

            match inst.op {
                Opcode::Phi => {
                    // Phis are resolved simultaneously on block transition; advance past them.
                    frame.cur_inst = next_in_bb;
                }
                Opcode::Jump => {
                    let ops = func.inst_raw_operands(&inst);
                    let target = BlockId::new(ops[0]);
                    let from_bb = frame.cur_bb;
                    transition_block(func, frame, from_bb, target)?;
                }
                Opcode::Branch => {
                    let ops = func.inst_raw_operands(&inst);
                    let cond = read_reg(frame, ValueId::new(ops[0]))?;
                    let taken = require_bool(&cond)?;
                    let target = BlockId::new(if taken { ops[1] } else { ops[2] });
                    let from_bb = frame.cur_bb;
                    transition_block(func, frame, from_bb, target)?;
                }
                Opcode::Switch => {
                    let ops = func.inst_raw_operands(&inst);
                    let scrut = read_reg(frame, ValueId::new(ops[0]))?;
                    let (key, _) = require_int(&scrut)?;
                    let def_bb = BlockId::new(ops[1]);
                    let sw = &func.aux_switches[inst.aux as usize];
                    let target = sw
                        .cases
                        .iter()
                        .find(|&&(k, _)| k == key)
                        .map_or(def_bb, |&(_, bb)| bb);
                    let from_bb = frame.cur_bb;
                    transition_block(func, frame, from_bb, target)?;
                }
                Opcode::Return => {
                    let ops = func.inst_raw_operands(&inst);
                    let mut ret_vals = Vec::with_capacity(ops.len());
                    for &raw in ops {
                        ret_vals.push(read_reg(frame, ValueId::new(raw))?);
                    }
                    let popped = stack.pop().unwrap();
                    self.kill_frame_slots(&popped);

                    if let Some(caller) = stack.last_mut() {
                        let caller_fn = self.module.defined_func(caller.func_id).unwrap();
                        let cont = caller.return_target.take().unwrap();
                        assign_call_return(caller, cont.result_vid, ret_vals);
                        if let Some((normal_bb, _)) = cont.invoke_targets {
                            let from_bb = caller.cur_bb;
                            transition_block(caller_fn, caller, from_bb, normal_bb)?;
                        }
                    } else {
                        return Ok(InterpOutcome {
                            status: InterpStatus::Returned(ret_vals),
                            steps_executed: steps,
                            memory_digest: self.memory.compute_writable_global_digest(),
                        });
                    }
                }
                Opcode::Unreachable => return Err(InterpError::UnreachableReached),
                Opcode::Trap => {
                    let code = TrapCode::from_u16(inst.aux).unwrap_or(TrapCode::Abort);
                    return Ok(InterpOutcome {
                        status: InterpStatus::Trapped(code),
                        steps_executed: steps,
                        memory_digest: self.memory.compute_writable_global_digest(),
                    });
                }
                Opcode::Call | Opcode::IndirectCall | Opcode::TailCall | Opcode::Invoke => {
                    let cd = &func.aux_calls[inst.aux as usize];
                    let ops = func.inst_raw_operands(&inst);
                    let (callee_id, args, invoke_targets) = match (inst.op, &cd.target) {
                        (Opcode::Call, CallTarget::Direct(fid)) => {
                            let a = eval_args(frame, ops)?;
                            (*fid, a, None)
                        }
                        (Opcode::IndirectCall, CallTarget::Indirect(_)) => {
                            let ptr_val = read_reg(frame, ValueId::new(ops[0]))?;
                            let fid = self.resolve_callee_ptr(&ptr_val)?;
                            let a = eval_args(frame, &ops[1..])?;
                            (fid, a, None)
                        }
                        (Opcode::TailCall, CallTarget::Direct(fid)) => {
                            let a = eval_args(frame, ops)?;
                            (*fid, a, None)
                        }
                        (Opcode::TailCall, CallTarget::Indirect(_)) => {
                            let ptr_val = read_reg(frame, ValueId::new(ops[0]))?;
                            let fid = self.resolve_callee_ptr(&ptr_val)?;
                            let a = eval_args(frame, &ops[1..])?;
                            (fid, a, None)
                        }
                        (Opcode::Invoke, CallTarget::Direct(fid)) => {
                            let normal = BlockId::new(ops[0]);
                            let unwind = BlockId::new(ops[1]);
                            let a = eval_args(frame, &ops[2..])?;
                            (*fid, a, Some((normal, unwind)))
                        }
                        (Opcode::Invoke, CallTarget::Indirect(_)) => {
                            let normal = BlockId::new(ops[0]);
                            let unwind = BlockId::new(ops[1]);
                            let ptr_val = read_reg(frame, ValueId::new(ops[2]))?;
                            let fid = self.resolve_callee_ptr(&ptr_val)?;
                            let a = eval_args(frame, &ops[3..])?;
                            (fid, a, Some((normal, unwind)))
                        }
                        _ => {
                            return Err(InterpError::InvalidRuntimeState(
                                "call opcode / CallTarget mismatch".to_owned(),
                            ));
                        }
                    };

                    if inst.op == Opcode::TailCall {
                        let popped = stack.pop().unwrap();
                        self.kill_frame_slots(&popped);
                        if self.module.defined_func(callee_id).is_some() {
                            let next_frame = self.create_frame(callee_id, &args)?;
                            stack.push(next_frame);
                        } else {
                            let action = self.call_extern(callee_id, &args)?;
                            match action {
                                ExternAction::Return(ret_vals) => {
                                    if let Some(caller) = stack.last_mut() {
                                        let caller_fn =
                                            self.module.defined_func(caller.func_id).unwrap();
                                        let cont = caller.return_target.take().unwrap();
                                        assign_call_return(caller, cont.result_vid, ret_vals);
                                        if let Some((normal_bb, _)) = cont.invoke_targets {
                                            let from_bb = caller.cur_bb;
                                            transition_block(
                                                caller_fn, caller, from_bb, normal_bb,
                                            )?;
                                        }
                                    } else {
                                        return Ok(InterpOutcome {
                                            status: InterpStatus::Returned(ret_vals),
                                            steps_executed: steps,
                                            memory_digest: self
                                                .memory
                                                .compute_writable_global_digest(),
                                        });
                                    }
                                }
                                ExternAction::Unwind { exn_ptr, selector } => {
                                    if let Some(outcome) = self.propagate_unwind(
                                        &mut stack,
                                        PendingUnwind { exn_ptr, selector },
                                        steps,
                                    )? {
                                        return Ok(outcome);
                                    }
                                }
                            }
                        }
                    } else {
                        // Advance caller PC before pushing callee (or handling extern)
                        frame.cur_inst = next_in_bb;
                        frame.return_target = Some(ReturnCont {
                            result_vid: inst.result,
                            invoke_targets,
                        });

                        if self.module.defined_func(callee_id).is_some() {
                            if stack.len() >= self.config.max_call_depth {
                                return Err(InterpError::StackOverflow);
                            }
                            let callee_frame = self.create_frame(callee_id, &args)?;
                            stack.push(callee_frame);
                        } else {
                            let action = self.call_extern(callee_id, &args)?;
                            match action {
                                ExternAction::Return(ret_vals) => {
                                    let caller = stack.last_mut().unwrap();
                                    let caller_fn =
                                        self.module.defined_func(caller.func_id).unwrap();
                                    let cont = caller.return_target.take().unwrap();
                                    assign_call_return(caller, cont.result_vid, ret_vals);
                                    if let Some((normal_bb, _)) = cont.invoke_targets {
                                        let from_bb = caller.cur_bb;
                                        transition_block(caller_fn, caller, from_bb, normal_bb)?;
                                    }
                                }
                                ExternAction::Unwind { exn_ptr, selector } => {
                                    let uw = PendingUnwind { exn_ptr, selector };
                                    if let Some((_, unwind_bb)) = invoke_targets {
                                        let caller = stack.last_mut().unwrap();
                                        let caller_fn =
                                            self.module.defined_func(caller.func_id).unwrap();
                                        caller.return_target = None;
                                        caller.pending_unwinds.push(uw);
                                        let from_bb = caller.cur_bb;
                                        transition_block(caller_fn, caller, from_bb, unwind_bb)?;
                                    } else {
                                        let popped = stack.pop().unwrap();
                                        self.kill_frame_slots(&popped);
                                        if let Some(outcome) =
                                            self.propagate_unwind(&mut stack, uw, steps)?
                                        {
                                            return Ok(outcome);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Opcode::LandingPad => {
                    let uw = frame.pending_unwinds.pop().ok_or_else(|| {
                        InterpError::InvalidRuntimeState(
                            "entered LandingPad without active unwind".to_owned(),
                        )
                    })?;
                    let res_ty = func.value_type(inst.result).unwrap_or(TypeId::PTR);
                    let val = if let Some((t0, t1)) = res_ty.pair_elements() {
                        let first = if t0.is_ptr() {
                            InterpValue::Ptr(uw.exn_ptr)
                        } else {
                            InterpValue::zero_of(t0).unwrap_or(InterpValue::i64(0))
                        };
                        let second = if let Some(w) = t1.int_bits() {
                            InterpValue::int((uw.selector as i128) as u128, w)
                        } else {
                            InterpValue::zero_of(t1).unwrap_or(InterpValue::i32(0))
                        };
                        InterpValue::Pair(Box::new(first), Box::new(second))
                    } else {
                        InterpValue::Ptr(uw.exn_ptr)
                    };
                    write_reg(frame, inst.result, val);
                    frame.cur_inst = next_in_bb;
                }
                Opcode::Resume => {
                    let ops = func.inst_raw_operands(&inst);
                    let exn_val = read_reg(frame, ValueId::new(ops[0]))?;
                    let uw = match exn_val {
                        InterpValue::Poison(_) => return Err(InterpError::PoisonUse),
                        InterpValue::Undef(_) => return Err(InterpError::UndefUse),
                        InterpValue::Pair(a, b) => {
                            let exn_ptr = match *a {
                                InterpValue::Ptr(p) => p,
                                InterpValue::Poison(_) => return Err(InterpError::PoisonUse),
                                InterpValue::Undef(_) => return Err(InterpError::UndefUse),
                                _ => Pointer::NULL,
                            };
                            let selector = match *b {
                                InterpValue::Poison(_) => return Err(InterpError::PoisonUse),
                                InterpValue::Undef(_) => return Err(InterpError::UndefUse),
                                ref other => other.as_i64().unwrap_or(0) as i32,
                            };
                            PendingUnwind { exn_ptr, selector }
                        }
                        InterpValue::Ptr(p) => PendingUnwind {
                            exn_ptr: p,
                            selector: 0,
                        },
                        _ => PendingUnwind {
                            exn_ptr: Pointer::NULL,
                            selector: 0,
                        },
                    };
                    let popped = stack.pop().unwrap();
                    self.kill_frame_slots(&popped);
                    if let Some(outcome) = self.propagate_unwind(&mut stack, uw, steps)? {
                        return Ok(outcome);
                    }
                }
                Opcode::CatchSwitch => {
                    let EhAux::CatchSwitch {
                        parent_pad,
                        handlers,
                        unwind_dest,
                    } = &func.aux_eh[inst.aux as usize]
                    else {
                        return Err(InterpError::InvalidRuntimeState(
                            "invalid CatchSwitch aux".to_owned(),
                        ));
                    };
                    let parent_inst = parent_pad.and_then(|pv| {
                        frame.regs.get(pv.index()).and_then(|o| match o {
                            Some(InterpValue::Token { def_inst, .. }) => Some(*def_inst),
                            _ => None,
                        })
                    });
                    write_reg(
                        frame,
                        inst.result,
                        InterpValue::Token {
                            def_inst: inst_id,
                            parent: parent_inst,
                        },
                    );
                    if let Some(&first_handler) = handlers.first() {
                        let from_bb = frame.cur_bb;
                        transition_block(func, frame, from_bb, first_handler)?;
                    } else if let Some(u) = *unwind_dest {
                        let from_bb = frame.cur_bb;
                        transition_block(func, frame, from_bb, u)?;
                    } else {
                        let uw = frame.pending_unwinds.pop().unwrap_or(PendingUnwind {
                            exn_ptr: Pointer::NULL,
                            selector: 0,
                        });
                        let popped = stack.pop().unwrap();
                        self.kill_frame_slots(&popped);
                        if let Some(outcome) = self.propagate_unwind(&mut stack, uw, steps)? {
                            return Ok(outcome);
                        }
                    }
                }
                Opcode::CatchPad => {
                    let ops = func.inst_raw_operands(&inst);
                    let sw_tok = read_reg(frame, ValueId::new(ops[0]))?;
                    let parent = match sw_tok {
                        InterpValue::Token { parent, .. } => parent,
                        _ => None,
                    };
                    // CatchPad handles the innermost active exception without clobbering outer cleanups
                    let caught = frame.pending_unwinds.pop();
                    // On MSVC SEH, `catchpad [type_desc, adjectives, catch_obj_slot]` populates the
                    // catch-object stack slot (`ops[3]`) with the caught exception pointer.
                    if let Some(&catch_obj_raw) = ops.get(3)
                        && let Ok(InterpValue::Ptr(slot_ptr)) =
                            read_reg(frame, ValueId::new(catch_obj_raw))
                        && slot_ptr.alloc.is_some()
                    {
                        let exn_ptr = caught.map_or(Pointer::NULL, |uw| uw.exn_ptr);
                        self.memory.write_ptr_checked(slot_ptr, exn_ptr, 8)?;
                    }
                    write_reg(
                        frame,
                        inst.result,
                        InterpValue::Token {
                            def_inst: inst_id,
                            parent,
                        },
                    );
                    frame.cur_inst = next_in_bb;
                }
                Opcode::CleanupPad => {
                    let ops = func.inst_raw_operands(&inst);
                    let parent = if inst.flags.contains(InstFlags::HAS_PARENT_PAD) {
                        match read_reg(frame, ValueId::new(ops[0]))? {
                            InterpValue::Token { def_inst, .. } => Some(def_inst),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    write_reg(
                        frame,
                        inst.result,
                        InterpValue::Token {
                            def_inst: inst_id,
                            parent,
                        },
                    );
                    frame.cur_inst = next_in_bb;
                }
                Opcode::CatchRet => {
                    let ops = func.inst_raw_operands(&inst);
                    let target = BlockId::new(ops[1]);
                    // The caught exception was already popped by CatchPad; preserve any outer cleanup unwind.
                    let from_bb = frame.cur_bb;
                    transition_block(func, frame, from_bb, target)?;
                }
                Opcode::CleanupRet => {
                    let ops = func.inst_raw_operands(&inst);
                    if inst.flags.contains(InstFlags::HAS_UNWIND_DEST) {
                        let dest = BlockId::new(ops[1]);
                        let from_bb = frame.cur_bb;
                        transition_block(func, frame, from_bb, dest)?;
                    } else {
                        let uw = frame.pending_unwinds.pop().unwrap_or(PendingUnwind {
                            exn_ptr: Pointer::NULL,
                            selector: 0,
                        });
                        let popped = stack.pop().unwrap();
                        self.kill_frame_slots(&popped);
                        if let Some(outcome) = self.propagate_unwind(&mut stack, uw, steps)? {
                            return Ok(outcome);
                        }
                    }
                }
                Opcode::InlineAsm => return Err(InterpError::UnsupportedInlineAsm),
                _ => {
                    // Pure / Memory / Atomic / SIMD non-terminator instructions
                    let val_opt = exec_non_terminator(func, frame, &mut self.memory, &inst)?;
                    if let Some(val) = val_opt {
                        write_reg(frame, inst.result, val);
                    }
                    frame.cur_inst = next_in_bb;
                }
            }
        }

        Ok(InterpOutcome {
            status: InterpStatus::Returned(Vec::new()),
            steps_executed: steps,
            memory_digest: self.memory.compute_writable_global_digest(),
        })
    }

    fn create_frame(
        &mut self,
        func_id: FuncId,
        args: &[InterpValue],
    ) -> Result<Frame, InterpError> {
        let func = self
            .module
            .defined_func(func_id)
            .ok_or_else(|| InterpError::InvalidRuntimeState(format!("{func_id} is not defined")))?;
        if args.len() != func.params.len() {
            return Err(InterpError::InvalidRuntimeState(format!(
                "function '{}' expects {} arg(s), got {}",
                func.name,
                func.params.len(),
                args.len()
            )));
        }
        if func.blocks.is_empty() {
            return Err(InterpError::InvalidRuntimeState(format!(
                "function '{}' has no entry block",
                func.name
            )));
        }

        // Determine which stack slots use explicit LifetimeStart markers
        // (scan only linked instructions reachable via block lists so detached arena entries are ignored).
        let mut has_lifetime_start = vec![false; func.slots.len()];
        for bb_idx in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bb_idx);
            for inst_id in func.block_insts(bb) {
                let inst = &func.insts[inst_id.index()];
                if inst.op == Opcode::LifetimeStart {
                    let ops = func.inst_raw_operands(inst);
                    if let Some(&raw) = ops.first() {
                        let sid = SlotId::new(raw);
                        if sid.index() < has_lifetime_start.len() {
                            has_lifetime_start[sid.index()] = true;
                        }
                    }
                }
            }
        }

        let mut slot_allocs = Vec::with_capacity(func.slots.len());
        let zero_init = self.memory.zero_init_stack_slots;
        for (idx, slot) in func.slots.iter().enumerate() {
            let born_live = !has_lifetime_start[idx];
            let aid = self.memory.alloc_internal(
                slot.size as usize,
                slot.align,
                true,
                born_live,
                zero_init,
                AllocKind::StackSlot,
            );
            slot_allocs.push(aid);
        }

        let mut regs = vec![None; func.values.len()];
        for (&pvid, arg) in func.params.iter().zip(args.iter()) {
            regs[pvid.index()] = Some(arg.clone());
        }

        Ok(Frame {
            func_id,
            cur_bb: BlockId::new(0),
            cur_inst: func.blocks[0].first_inst,
            regs,
            slot_allocs,
            return_target: None,
            pending_unwinds: Vec::new(),
        })
    }

    fn kill_frame_slots(&mut self, frame: &Frame) {
        for &aid in &frame.slot_allocs {
            if let Some(alloc) = self.memory.allocs.get_mut(&aid) {
                alloc.live = false;
            }
        }
    }

    fn resolve_callee_ptr(&self, val: &InterpValue) -> Result<FuncId, InterpError> {
        match val {
            InterpValue::Ptr(p) => self
                .memory
                .resolve_func_ptr(*p)
                .ok_or(InterpError::NullOrInvalidPtr),
            InterpValue::Poison(_) => Err(InterpError::PoisonUse),
            InterpValue::Undef(_) => Err(InterpError::UndefUse),
            _ => Err(InterpError::InvalidRuntimeState(
                "indirect call operand is not a pointer".to_owned(),
            )),
        }
    }

    fn call_extern(
        &mut self,
        callee_id: FuncId,
        args: &[InterpValue],
    ) -> Result<ExternAction, InterpError> {
        let name = self
            .module
            .func_name(callee_id)
            .ok_or_else(|| InterpError::InvalidRuntimeState("invalid extern FuncId".to_owned()))?
            .to_owned();

        if let Some(&handler) = self.extern_handlers.get(&name) {
            let action = handler(&mut self.memory, args)?;
            return match action {
                ExternAction::Return(vals) => match self.module.func_signature(callee_id) {
                    Some(sig) => Ok(ExternAction::Return(narrow_ext_returns(&name, sig, vals)?)),
                    None => Ok(ExternAction::Return(vals)),
                },
                other => Ok(other),
            };
        }

        // Built-in unwind simulation hooks for Itanium / SEH tests
        if name == "__wz_throw" || name == "_Unwind_RaiseException" || name == "__cxa_throw" {
            let exn_ptr = match args.first() {
                Some(InterpValue::Ptr(p)) => *p,
                _ => Pointer::NULL,
            };
            let selector = args.get(1).and_then(InterpValue::as_i64).unwrap_or(1) as i32;
            return Ok(ExternAction::Unwind { exn_ptr, selector });
        }

        Err(InterpError::UnhandledExternCall(name))
    }

    fn propagate_unwind(
        &mut self,
        stack: &mut Vec<Frame>,
        uw: PendingUnwind,
        steps: u64,
    ) -> Result<Option<InterpOutcome>, InterpError> {
        while let Some(caller) = stack.last_mut() {
            let cont = caller.return_target.take();
            if let Some(ReturnCont {
                invoke_targets: Some((_, unwind_bb)),
                ..
            }) = cont
            {
                let caller_fn = self.module.defined_func(caller.func_id).unwrap();
                caller.pending_unwinds.push(uw);
                let from_bb = caller.cur_bb;
                transition_block(caller_fn, caller, from_bb, unwind_bb)?;
                return Ok(None);
            }
            let popped = stack.pop().unwrap();
            self.kill_frame_slots(&popped);
        }
        Ok(Some(InterpOutcome {
            status: InterpStatus::Unwound {
                exn_ptr: uw.exn_ptr,
                selector: uw.selector,
            },
            steps_executed: steps,
            memory_digest: self.memory.compute_writable_global_digest(),
        }))
    }
}

fn read_reg(frame: &Frame, vid: ValueId) -> Result<InterpValue, InterpError> {
    frame
        .regs
        .get(vid.index())
        .and_then(|o| o.clone())
        .ok_or_else(|| InterpError::InvalidRuntimeState(format!("uninitialized SSA reg {vid}")))
}

fn write_reg(frame: &mut Frame, vid: ValueId, val: InterpValue) {
    if vid.is_valid() && vid.index() < frame.regs.len() {
        frame.regs[vid.index()] = Some(val);
    }
}

fn eval_args(frame: &Frame, raw_args: &[u32]) -> Result<Vec<InterpValue>, InterpError> {
    let mut out = Vec::with_capacity(raw_args.len());
    for &raw in raw_args {
        out.push(read_reg(frame, ValueId::new(raw))?);
    }
    Ok(out)
}

/// Honours `zext` / `sext` return attributes at the host-extern boundary.
///
/// Inside the interpreter every integer is held at exactly its IR width, so ABI
/// extension is invisible for IR-to-IR calls (no IR operation can observe bits above a
/// value's type width) and arguments are handed to host handlers at their exact IR
/// width. A host handler modelling native code may, however, return the 32-bit
/// register image of a narrow extended return: such a value is checked against the
/// declared extension (upper bits must be all-zero for `zext`, copies of the sign bit
/// for `sext`) and narrowed to the IR width; a violation is a runtime error.
fn narrow_ext_returns(
    name: &str,
    sig: &Signature,
    mut vals: Vec<InterpValue>,
) -> Result<Vec<InterpValue>, InterpError> {
    for (idx, val) in vals.iter_mut().enumerate() {
        let ext = sig.ret_attr(idx).ext;
        let Some(&ret_ty) = sig.returns.get(idx) else {
            continue;
        };
        let narrow = match ret_ty {
            TypeId::I1 => 1u8,
            TypeId::I8 => 8,
            TypeId::I16 => 16,
            _ => continue,
        };
        let InterpValue::Int { bits, width } = *val else {
            continue;
        };
        if ext == AbiExt::None || width <= narrow {
            continue;
        }
        let low = bits & int_mask(narrow);
        let expected = match ext {
            AbiExt::Zext => low,
            AbiExt::Sext => {
                let sign = (low >> (narrow - 1)) & 1 == 1;
                if sign {
                    (low | !int_mask(narrow)) & int_mask(width)
                } else {
                    low
                }
            }
            AbiExt::None => low,
        };
        if bits != expected {
            return Err(InterpError::InvalidRuntimeState(format!(
                "extern '{name}' return {idx} violates its {} contract: {width}-bit image {bits:#x} \
                 is not an extension of {ret_ty}",
                ext.keyword().unwrap_or("ext"),
            )));
        }
        *val = InterpValue::int(low, narrow);
    }
    Ok(vals)
}

fn assign_call_return(caller: &mut Frame, result_vid: ValueId, mut vals: Vec<InterpValue>) {
    if result_vid.is_invalid() {
        return;
    }
    match vals.len() {
        0 => {}
        1 => write_reg(caller, result_vid, vals.pop().unwrap()),
        2 => {
            let second = vals.pop().unwrap();
            let first = vals.pop().unwrap();
            write_reg(
                caller,
                result_vid,
                InterpValue::Pair(Box::new(first), Box::new(second)),
            );
        }
        3 | 4 => write_reg(caller, result_vid, InterpValue::Multi(vals)),
        _ => {}
    }
}

fn transition_block(
    func: &Function,
    frame: &mut Frame,
    from_bb: BlockId,
    to_bb: BlockId,
) -> Result<(), InterpError> {
    if to_bb.is_invalid() || to_bb.index() >= func.blocks.len() {
        return Err(InterpError::InvalidRuntimeState(format!(
            "branch target {to_bb} out of bounds"
        )));
    }

    // Parallel evaluation of all Phi nodes at head of `to_bb`
    let mut phi_updates: Vec<(ValueId, InterpValue)> = Vec::new();
    let mut first_non_phi = func.blocks[to_bb.index()].first_inst;
    for inst_id in func.block_insts(to_bb) {
        let inst = func.insts[inst_id.index()];
        if inst.op != Opcode::Phi {
            first_non_phi = inst_id;
            break;
        }
        let ops = func.inst_raw_operands(&inst);
        let mut found = None;
        let mut i = 0;
        while i + 1 < ops.len() {
            if BlockId::new(ops[i]) == from_bb {
                found = Some(read_reg(frame, ValueId::new(ops[i + 1]))?);
                break;
            }
            i += 2;
        }
        let val = found.ok_or_else(|| {
            InterpError::InvalidRuntimeState(format!(
                "Phi in {to_bb} missing incoming value for predecessor {from_bb}"
            ))
        })?;
        phi_updates.push((inst.result, val));
        first_non_phi = func.inst_links[inst_id.index()].next;
    }
    for (vid, val) in phi_updates {
        write_reg(frame, vid, val);
    }

    frame.cur_bb = to_bb;
    frame.cur_inst = first_non_phi;
    Ok(())
}

// ===========================================================================
// Non-Terminator Instruction Execution
// ===========================================================================

#[inline]
fn int_mask(width: u8) -> u128 {
    if width >= 128 {
        u128::MAX
    } else {
        (1u128 << width) - 1
    }
}

#[inline]
fn sign_extend(bits: u128, width: u8) -> i128 {
    let shift = 128u32.saturating_sub(width as u32);
    ((bits << shift) as i128) >> shift
}

fn require_bool(val: &InterpValue) -> Result<bool, InterpError> {
    match *val {
        InterpValue::Int { bits, width: 1 } => Ok((bits & 1) != 0),
        InterpValue::Poison(_) => Err(InterpError::PoisonUse),
        InterpValue::Undef(_) => Err(InterpError::UndefUse),
        _ => Err(InterpError::InvalidRuntimeState(
            "expected i1 bool".to_owned(),
        )),
    }
}

fn require_int(val: &InterpValue) -> Result<(u128, u8), InterpError> {
    match *val {
        InterpValue::Int { bits, width } => Ok((bits & int_mask(width), width)),
        InterpValue::Poison(_) => Err(InterpError::PoisonUse),
        InterpValue::Undef(_) => Err(InterpError::UndefUse),
        _ => Err(InterpError::InvalidRuntimeState(
            "expected integer".to_owned(),
        )),
    }
}

fn require_ptr(val: &InterpValue) -> Result<Pointer, InterpError> {
    match *val {
        InterpValue::Ptr(p) => Ok(p),
        InterpValue::Poison(_) => Err(InterpError::PoisonUse),
        InterpValue::Undef(_) => Err(InterpError::UndefUse),
        _ => Err(InterpError::InvalidRuntimeState(
            "expected pointer".to_owned(),
        )),
    }
}

fn encode_value_to_bytes(
    val: &InterpValue,
    mem: &ShadowMemory,
    ty: TypeId,
) -> Result<Vec<u8>, InterpError> {
    match val {
        InterpValue::Int { bits, .. } => {
            let n = ty.byte_size(8).unwrap_or(1) as usize;
            Ok(bits.to_le_bytes()[..n].to_vec())
        }
        InterpValue::Float { bits, .. } => {
            let n = ty.byte_size(8).unwrap_or(4) as usize;
            Ok(bits.to_le_bytes()[..n].to_vec())
        }
        InterpValue::Ptr(p) => Ok(mem.ptr_to_addr(*p).to_le_bytes().to_vec()),
        InterpValue::Vec { bytes, width, .. } => Ok(bytes[..width.bytes() as usize].to_vec()),
        InterpValue::Poison(_) => Err(InterpError::PoisonUse),
        InterpValue::Undef(_) => Err(InterpError::UndefUse),
        _ => Err(InterpError::InvalidRuntimeState(format!(
            "cannot serialize {val:?} as memory bytes"
        ))),
    }
}

fn decode_bytes_to_value(
    raw: &[u8],
    ty: TypeId,
    mem: &ShadowMemory,
) -> Result<InterpValue, InterpError> {
    if let Some(w) = ty.int_bits() {
        let mut arr = [0u8; 16];
        arr[..raw.len().min(16)].copy_from_slice(&raw[..raw.len().min(16)]);
        Ok(InterpValue::int(u128::from_le_bytes(arr), w))
    } else if let Some(w) = ty.float_bits() {
        let mut arr = [0u8; 16];
        arr[..raw.len().min(16)].copy_from_slice(&raw[..raw.len().min(16)]);
        Ok(InterpValue::Float {
            bits: u128::from_le_bytes(arr),
            width: w,
        })
    } else if ty.is_ptr() {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&raw[..8]);
        Ok(InterpValue::Ptr(mem.addr_to_ptr(u64::from_le_bytes(arr))))
    } else if let Some((width, lane, _)) = ty.vec_info() {
        let mut bytes = [0u8; 64];
        let n = width.bytes() as usize;
        bytes[..n].copy_from_slice(&raw[..n]);
        Ok(InterpValue::Vec { bytes, width, lane })
    } else {
        Err(InterpError::InvalidRuntimeState(format!(
            "cannot decode memory bytes as {ty}"
        )))
    }
}

#[allow(clippy::too_many_lines)]
fn exec_non_terminator(
    func: &Function,
    frame: &Frame,
    mem: &mut ShadowMemory,
    inst: &Inst,
) -> Result<Option<InterpValue>, InterpError> {
    let ops = func.inst_raw_operands(inst);
    let res_ty = if inst.result.is_valid() {
        func.value_type(inst.result).unwrap_or(TypeId::VOID)
    } else {
        TypeId::VOID
    };

    match inst.op {
        Opcode::ConstInt => {
            let ConstData::Int(v) = func.aux_consts[inst.ops_start as usize] else {
                return Err(InterpError::InvalidRuntimeState("bad ConstInt".to_owned()));
            };
            let w = res_ty.int_bits().unwrap_or(64);
            Ok(Some(InterpValue::int(v, w)))
        }
        Opcode::ConstFloat => {
            let ConstData::Float(bits) = func.aux_consts[inst.ops_start as usize] else {
                return Err(InterpError::InvalidRuntimeState(
                    "bad ConstFloat".to_owned(),
                ));
            };
            let w = res_ty.float_bits().unwrap_or(64);
            Ok(Some(InterpValue::Float { bits, width: w }))
        }
        Opcode::ConstZero => {
            let v = InterpValue::zero_of(res_ty)
                .ok_or_else(|| InterpError::InvalidRuntimeState("bad ConstZero type".to_owned()))?;
            Ok(Some(v))
        }
        Opcode::ConstUndef => Ok(Some(InterpValue::Undef(res_ty))),
        Opcode::ConstPoison => Ok(Some(InterpValue::Poison(res_ty))),
        Opcode::ConstVec => {
            let ConstData::Vec { bytes, .. } = func.aux_consts[inst.ops_start as usize] else {
                return Err(InterpError::InvalidRuntimeState("bad ConstVec".to_owned()));
            };
            let (width, lane, _) = res_ty
                .vec_info()
                .ok_or_else(|| InterpError::InvalidRuntimeState("bad ConstVec ty".to_owned()))?;
            Ok(Some(InterpValue::Vec { bytes, width, lane }))
        }
        Opcode::ExtractResult => {
            let pair = read_reg(frame, ValueId::new(ops[0]))?;
            match pair {
                InterpValue::Pair(a, b) => Ok(Some(if inst.aux == 0 { *a } else { *b })),
                InterpValue::Multi(elems) => elems
                    .get(inst.aux as usize)
                    .cloned()
                    .map(Some)
                    .ok_or_else(|| {
                        InterpError::InvalidRuntimeState(
                            "extract_result multi index out of range".to_owned(),
                        )
                    }),
                InterpValue::Poison(_) => Ok(Some(InterpValue::Poison(res_ty))),
                InterpValue::Undef(_) => Ok(Some(InterpValue::Undef(res_ty))),
                _ => Err(InterpError::InvalidRuntimeState(
                    "extract_result on non-pair".to_owned(),
                )),
            }
        }

        // Integer & Bitwise binary ops (scalar or vector)
        Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::SDiv
        | Opcode::UDiv
        | Opcode::SRem
        | Opcode::URem
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr
        | Opcode::Rotl
        | Opcode::Rotr => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            let b = read_reg(frame, ValueId::new(ops[1]))?;
            Ok(Some(eval_int_binop(inst.op, inst.flags, res_ty, &a, &b)?))
        }

        Opcode::Neg
        | Opcode::Not
        | Opcode::Clz
        | Opcode::Ctz
        | Opcode::Popcnt
        | Opcode::Bswap
        | Opcode::BitRev => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            Ok(Some(eval_int_unop(inst.op, inst.flags, res_ty, &a)?))
        }

        Opcode::AddOverflow | Opcode::SubOverflow | Opcode::MulOverflow => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            let b = read_reg(frame, ValueId::new(ops[1]))?;
            if matches!(a, InterpValue::Poison(_)) || matches!(b, InterpValue::Poison(_)) {
                return Ok(Some(InterpValue::Poison(res_ty)));
            }
            let (av, w) = require_int(&a)?;
            let (bv, _) = require_int(&b)?;
            let signed = inst.flags.contains(InstFlags::SIGNED);
            let (res_bits, ovf) = eval_overflow_op(inst.op, signed, av, bv, w);
            Ok(Some(InterpValue::Pair(
                Box::new(InterpValue::int(res_bits, w)),
                Box::new(InterpValue::bool_val(ovf)),
            )))
        }
        Opcode::AddCarry | Opcode::SubBorrow => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            let b = read_reg(frame, ValueId::new(ops[1]))?;
            let c = read_reg(frame, ValueId::new(ops[2]))?;
            let (av, w) = require_int(&a)?;
            let (bv, _) = require_int(&b)?;
            let cin = u128::from(require_bool(&c)?);
            let (res_bits, cout) = if inst.op == Opcode::AddCarry {
                if w == 128 {
                    let (s1, c1) = av.overflowing_add(bv);
                    let (s2, c2) = s1.overflowing_add(cin);
                    (s2, c1 || c2)
                } else {
                    let mask = int_mask(w);
                    let sum = av + bv + cin;
                    (sum & mask, sum > mask)
                }
            } else if w == 128 {
                let (d1, b1) = av.overflowing_sub(bv);
                let (d2, b2) = d1.overflowing_sub(cin);
                (d2, b1 || b2)
            } else {
                let mask = int_mask(w);
                let rhs = bv + cin;
                let borrow = av < rhs;
                (av.wrapping_sub(rhs) & mask, borrow)
            };
            Ok(Some(InterpValue::Pair(
                Box::new(InterpValue::int(res_bits, w)),
                Box::new(InterpValue::bool_val(cout)),
            )))
        }

        Opcode::ICmp => {
            let pred = ICmpPred::from_u16(inst.aux).unwrap_or(ICmpPred::Eq);
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            let b = read_reg(frame, ValueId::new(ops[1]))?;
            Ok(Some(eval_icmp(pred, res_ty, &a, &b, mem)?))
        }
        Opcode::Select => {
            let c = read_reg(frame, ValueId::new(ops[0]))?;
            let t = read_reg(frame, ValueId::new(ops[1]))?;
            let f = read_reg(frame, ValueId::new(ops[2]))?;
            if matches!(c, InterpValue::Poison(_)) {
                return Ok(Some(InterpValue::Poison(res_ty)));
            }
            let cond = require_bool(&c)?;
            Ok(Some(if cond { t } else { f }))
        }
        Opcode::Trunc => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            if matches!(a, InterpValue::Poison(_)) {
                return Ok(Some(InterpValue::Poison(res_ty)));
            }
            let (bits, _) = require_int(&a)?;
            let dw = res_ty.int_bits().unwrap_or(64);
            Ok(Some(InterpValue::int(bits, dw)))
        }
        Opcode::ZExt | Opcode::SExt => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            if matches!(a, InterpValue::Poison(_)) {
                return Ok(Some(InterpValue::Poison(res_ty)));
            }
            if matches!(a, InterpValue::Undef(_)) {
                return Err(InterpError::UndefUse);
            }
            let signed = inst.op == Opcode::SExt;
            if let InterpValue::Vec {
                bytes: sb,
                lane: src_lane,
                ..
            } = a
            {
                let Some((dst_width, dst_lane, lanes)) = res_ty.vec_info() else {
                    return Err(InterpError::InvalidRuntimeState(
                        "expected vec dst for vec ext".to_owned(),
                    ));
                };
                let s_bytes = src_lane.bytes() as usize;
                let d_bytes = dst_lane.bytes() as usize;
                let s_bits = src_lane.bits() as u8;
                let mut out = [0u8; 64];
                for k in 0..usize::from(lanes) {
                    let mut raw = 0u128;
                    for j in 0..s_bytes {
                        raw |= u128::from(sb[k * s_bytes + j]) << (8 * j);
                    }
                    let val = if signed {
                        sign_extend(raw, s_bits) as u128
                    } else {
                        raw
                    };
                    for j in 0..d_bytes {
                        out[k * d_bytes + j] = (val >> (8 * j)) as u8;
                    }
                }
                return Ok(Some(InterpValue::Vec {
                    bytes: out,
                    width: dst_width,
                    lane: dst_lane,
                }));
            }
            let (bits, sw) = require_int(&a)?;
            let dw = res_ty.int_bits().unwrap_or(64);
            let val = if signed {
                sign_extend(bits, sw) as u128
            } else {
                bits
            };
            Ok(Some(InterpValue::int(val, dw)))
        }
        Opcode::PtrToInt => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            if matches!(a, InterpValue::Poison(_)) {
                return Ok(Some(InterpValue::Poison(res_ty)));
            }
            let p = require_ptr(&a)?;
            let addr = mem.ptr_to_addr(p);
            let dw = res_ty.int_bits().unwrap_or(64);
            Ok(Some(InterpValue::int(addr as u128, dw)))
        }
        Opcode::IntToPtr => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            if matches!(a, InterpValue::Poison(_)) {
                return Ok(Some(InterpValue::Poison(res_ty)));
            }
            let (bits, _) = require_int(&a)?;
            Ok(Some(InterpValue::Ptr(mem.addr_to_ptr(bits as u64))))
        }
        Opcode::Bitcast => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            if matches!(a, InterpValue::Poison(_)) {
                return Ok(Some(InterpValue::Poison(res_ty)));
            }
            let src_ty = func.value_type(ValueId::new(ops[0])).unwrap();
            let raw = encode_value_to_bytes(&a, mem, src_ty)?;
            Ok(Some(decode_bytes_to_value(&raw, res_ty, mem)?))
        }

        // IEEE-754 Float ops
        Opcode::FAdd
        | Opcode::FSub
        | Opcode::FMul
        | Opcode::FDiv
        | Opcode::FRem
        | Opcode::FMin
        | Opcode::FMax
        | Opcode::FCopySign => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            let b = read_reg(frame, ValueId::new(ops[1]))?;
            Ok(Some(eval_float_binop(inst.op, res_ty, &a, &b)?))
        }
        Opcode::FNeg
        | Opcode::FAbs
        | Opcode::FSqrt
        | Opcode::FCeil
        | Opcode::FFloor
        | Opcode::FTrunc
        | Opcode::FRound => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            Ok(Some(eval_float_unop(inst.op, res_ty, &a)?))
        }
        Opcode::Fma => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            let b = read_reg(frame, ValueId::new(ops[1]))?;
            let c = read_reg(frame, ValueId::new(ops[2]))?;
            Ok(Some(eval_fma(res_ty, &a, &b, &c)?))
        }
        Opcode::FCmp => {
            let pred = FCmpPred::from_u16(inst.aux).unwrap_or(FCmpPred::Oeq);
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            let b = read_reg(frame, ValueId::new(ops[1]))?;
            Ok(Some(eval_fcmp(pred, res_ty, &a, &b)?))
        }
        Opcode::FPTrunc | Opcode::FPExt => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            if matches!(a, InterpValue::Poison(_)) {
                return Ok(Some(InterpValue::Poison(res_ty)));
            }
            if matches!(a, InterpValue::Undef(_)) {
                return Err(InterpError::UndefUse);
            }
            let InterpValue::Float { bits, width } = a else {
                return Err(InterpError::InvalidRuntimeState(
                    "expected float".to_owned(),
                ));
            };
            let dw = res_ty.float_bits().unwrap_or(64);
            let out_bits = convert_float_bits(bits, width, dw);
            Ok(Some(InterpValue::Float {
                bits: out_bits,
                width: dw,
            }))
        }
        Opcode::SIToFP => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            let (bits, sw) = require_int(&a)?;
            let sval = sign_extend(bits, sw);
            let dw = res_ty.float_bits().unwrap_or(64);
            let out_bits = match dw {
                16 => f32_to_f16_bits(sval as f32) as u128,
                32 => (sval as f32).to_bits() as u128,
                64 => (sval as f64).to_bits() as u128,
                128 => f64_to_f128_bits(sval as f64),
                _ => 0,
            };
            Ok(Some(InterpValue::Float {
                bits: out_bits,
                width: dw,
            }))
        }
        Opcode::UIToFP => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            let (bits, _) = require_int(&a)?;
            let dw = res_ty.float_bits().unwrap_or(64);
            let out_bits = match dw {
                16 => f32_to_f16_bits(bits as f32) as u128,
                32 => (bits as f32).to_bits() as u128,
                64 => (bits as f64).to_bits() as u128,
                128 => f64_to_f128_bits(bits as f64),
                _ => 0,
            };
            Ok(Some(InterpValue::Float {
                bits: out_bits,
                width: dw,
            }))
        }
        Opcode::FPToSI | Opcode::FPToUI | Opcode::FPToSISat | Opcode::FPToUISat => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            let sat = matches!(inst.op, Opcode::FPToSISat | Opcode::FPToUISat);
            if matches!(a, InterpValue::Poison(_)) {
                return if sat {
                    Ok(Some(InterpValue::Poison(res_ty)))
                } else {
                    Err(InterpError::PoisonUse)
                };
            }
            if matches!(a, InterpValue::Undef(_)) {
                return Err(InterpError::UndefUse);
            }
            let InterpValue::Float { bits, width } = a else {
                return Err(InterpError::InvalidRuntimeState(
                    "expected float".to_owned(),
                ));
            };
            let fval = float_bits_to_f64(bits, width);
            let dw = res_ty.int_bits().unwrap_or(64);
            let signed = matches!(inst.op, Opcode::FPToSI | Opcode::FPToSISat);
            let out_bits = float_to_int(fval, dw, signed, sat)?;
            Ok(Some(InterpValue::int(out_bits, dw)))
        }

        // Memory, Lifetimes & Atomics
        Opcode::AddrOfSlot => {
            let sid = SlotId::new(ops[0]);
            let aid = frame
                .slot_allocs
                .get(sid.index())
                .copied()
                .ok_or_else(|| InterpError::InvalidRuntimeState(format!("slot {sid} OOB")))?;
            Ok(Some(InterpValue::Ptr(Pointer {
                alloc: Some(aid),
                offset: 0,
            })))
        }
        Opcode::AddrOfGlobal => {
            let aid = if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                mem.func_allocs.get(&FuncId::new(ops[0])).copied()
            } else {
                mem.data_allocs.get(&DataId::new(ops[0])).copied()
            }
            .ok_or(InterpError::NullOrInvalidPtr)?;
            Ok(Some(InterpValue::Ptr(Pointer {
                alloc: Some(aid),
                offset: 0,
            })))
        }
        Opcode::PtrOffset => {
            let base = require_ptr(&read_reg(frame, ValueId::new(ops[0]))?)?;
            let (off_bits, off_w) = require_int(&read_reg(frame, ValueId::new(ops[1]))?)?;
            let delta = sign_extend(off_bits, off_w) as i64;
            Ok(Some(InterpValue::Ptr(Pointer {
                alloc: base.alloc,
                offset: base.offset.wrapping_add(delta),
            })))
        }
        Opcode::Load => {
            let ptr = require_ptr(&read_reg(frame, ValueId::new(ops[0]))?)?;
            let align = ops[1];
            if res_ty.is_ptr() {
                let p = mem.read_ptr_checked(ptr, align)?;
                Ok(Some(InterpValue::Ptr(p)))
            } else {
                let size = res_ty.byte_size(8).unwrap_or(1) as usize;
                let raw = mem.read_checked(ptr, size, align)?;
                Ok(Some(decode_bytes_to_value(&raw, res_ty, mem)?))
            }
        }
        Opcode::Store => {
            let ptr = require_ptr(&read_reg(frame, ValueId::new(ops[0]))?)?;
            let val_id = ValueId::new(ops[1]);
            let val = read_reg(frame, val_id)?;
            let align = ops[2];
            let val_ty = func.value_type(val_id).unwrap();
            if val_ty.is_ptr() {
                let pv = require_ptr(&val)?;
                mem.write_ptr_checked(ptr, pv, align)?;
            } else {
                let raw = encode_value_to_bytes(&val, mem, val_ty)?;
                mem.write_checked(ptr, &raw, align)?;
            }
            Ok(None)
        }
        Opcode::Memcpy | Opcode::Memmove => {
            let dst = require_ptr(&read_reg(frame, ValueId::new(ops[0]))?)?;
            let src = require_ptr(&read_reg(frame, ValueId::new(ops[1]))?)?;
            let (len, _) = require_int(&read_reg(frame, ValueId::new(ops[2]))?)?;
            let align = ops[3];
            let len_usize = usize::try_from(len).map_err(|_| InterpError::OutOfFuel)?;
            mem.copy_memory(dst, src, len_usize, align, inst.op == Opcode::Memmove)?;
            Ok(None)
        }
        Opcode::Memset => {
            let dst = require_ptr(&read_reg(frame, ValueId::new(ops[0]))?)?;
            let (byte, _) = require_int(&read_reg(frame, ValueId::new(ops[1]))?)?;
            let (len, _) = require_int(&read_reg(frame, ValueId::new(ops[2]))?)?;
            let align = ops[3];
            let len_usize = usize::try_from(len).map_err(|_| InterpError::OutOfFuel)?;
            mem.memset_memory(dst, byte as u8, len_usize, align)?;
            Ok(None)
        }
        Opcode::LifetimeStart => {
            let sid = SlotId::new(ops[0]);
            let aid = frame.slot_allocs[sid.index()];
            let zero_init = mem.zero_init_stack_slots;
            if let Some(alloc) = mem.allocs.get_mut(&aid) {
                alloc.live = true;
                if zero_init {
                    alloc.bytes.fill(0);
                    alloc.init.fill(true);
                } else {
                    alloc.init.fill(false);
                }
                alloc.provenance.clear();
            }
            Ok(None)
        }
        Opcode::LifetimeEnd => {
            let sid = SlotId::new(ops[0]);
            let aid = frame.slot_allocs[sid.index()];
            if let Some(alloc) = mem.allocs.get_mut(&aid) {
                alloc.live = false;
                alloc.provenance.clear();
            }
            Ok(None)
        }
        Opcode::AtomicLoad => {
            let ptr = require_ptr(&read_reg(frame, ValueId::new(ops[0]))?)?;
            let align = ops[1];
            if res_ty.is_ptr() {
                Ok(Some(InterpValue::Ptr(mem.read_ptr_checked(ptr, align)?)))
            } else {
                let size = res_ty.byte_size(8).unwrap_or(1) as usize;
                let raw = mem.read_checked(ptr, size, align)?;
                Ok(Some(decode_bytes_to_value(&raw, res_ty, mem)?))
            }
        }
        Opcode::AtomicStore => {
            let ptr = require_ptr(&read_reg(frame, ValueId::new(ops[0]))?)?;
            let val_id = ValueId::new(ops[1]);
            let val = read_reg(frame, val_id)?;
            let align = ops[2];
            let val_ty = func.value_type(val_id).unwrap();
            if val_ty.is_ptr() {
                let pv = require_ptr(&val)?;
                mem.write_ptr_checked(ptr, pv, align)?;
            } else {
                let raw = encode_value_to_bytes(&val, mem, val_ty)?;
                mem.write_checked(ptr, &raw, align)?;
            }
            Ok(None)
        }
        Opcode::AtomicRmw => {
            let ptr = require_ptr(&read_reg(frame, ValueId::new(ops[0]))?)?;
            let val = read_reg(frame, ValueId::new(ops[1]))?;
            let align = ops[2];
            let rmw = AtomicRmwOp::from_u16(inst.aux).unwrap_or(AtomicRmwOp::Xchg);
            let old = if res_ty.is_ptr() {
                InterpValue::Ptr(mem.read_ptr_checked(ptr, align)?)
            } else {
                let size = res_ty.byte_size(8).unwrap_or(1) as usize;
                let raw = mem.read_checked(ptr, size, align)?;
                decode_bytes_to_value(&raw, res_ty, mem)?
            };
            let new_val = match rmw {
                AtomicRmwOp::Xchg => val,
                AtomicRmwOp::FAdd => eval_float_binop(Opcode::FAdd, res_ty, &old, &val)?,
                _ => {
                    let (a, w) = require_int(&old)?;
                    let (b, _) = require_int(&val)?;
                    let mask = int_mask(w);
                    let r = match rmw {
                        AtomicRmwOp::Add => a.wrapping_add(b) & mask,
                        AtomicRmwOp::Sub => a.wrapping_sub(b) & mask,
                        AtomicRmwOp::And => a & b,
                        AtomicRmwOp::Nand => !(a & b) & mask,
                        AtomicRmwOp::Or => a | b,
                        AtomicRmwOp::Xor => a ^ b,
                        AtomicRmwOp::Max => {
                            if sign_extend(a, w) >= sign_extend(b, w) {
                                a
                            } else {
                                b
                            }
                        }
                        AtomicRmwOp::Min => {
                            if sign_extend(a, w) <= sign_extend(b, w) {
                                a
                            } else {
                                b
                            }
                        }
                        AtomicRmwOp::UMax => a.max(b),
                        AtomicRmwOp::UMin => a.min(b),
                        AtomicRmwOp::Xchg | AtomicRmwOp::FAdd => unreachable!(),
                    };
                    InterpValue::int(r, w)
                }
            };
            if res_ty.is_ptr() {
                mem.write_ptr_checked(ptr, require_ptr(&new_val)?, align)?;
            } else {
                let raw = encode_value_to_bytes(&new_val, mem, res_ty)?;
                mem.write_checked(ptr, &raw, align)?;
            }
            Ok(Some(old))
        }
        Opcode::AtomicCmpXchg => {
            let ptr = require_ptr(&read_reg(frame, ValueId::new(ops[0]))?)?;
            let exp_vid = ValueId::new(ops[1]);
            let expected = read_reg(frame, exp_vid)?;
            let desired = read_reg(frame, ValueId::new(ops[2]))?;
            let align = ops[3];
            let val_ty = func.value_type(exp_vid).unwrap();

            let (old, eq) = if val_ty.is_ptr() {
                let cur = mem.read_ptr_checked(ptr, align)?;
                let exp_p = require_ptr(&expected)?;
                let eq = mem.ptr_to_addr(cur) == mem.ptr_to_addr(exp_p);
                if eq {
                    mem.write_ptr_checked(ptr, require_ptr(&desired)?, align)?;
                }
                (InterpValue::Ptr(cur), eq)
            } else {
                let size = val_ty.byte_size(8).unwrap_or(1) as usize;
                let cur_raw = mem.read_checked(ptr, size, align)?;
                let exp_raw = encode_value_to_bytes(&expected, mem, val_ty)?;
                let eq = cur_raw == exp_raw;
                if eq {
                    let des_raw = encode_value_to_bytes(&desired, mem, val_ty)?;
                    mem.write_checked(ptr, &des_raw, align)?;
                }
                (decode_bytes_to_value(&cur_raw, val_ty, mem)?, eq)
            };
            Ok(Some(InterpValue::Pair(
                Box::new(old),
                Box::new(InterpValue::bool_val(eq)),
            )))
        }
        Opcode::Fence => Ok(None),

        // Dedicated Wide SIMD ops
        Opcode::VecSplat => {
            let s = read_reg(frame, ValueId::new(ops[0]))?;
            let (width, lane, lanes) = res_ty.vec_info().unwrap();
            let elem = encode_value_to_bytes(&s, mem, lane.scalar_type())?;
            let lb = lane.bytes() as usize;
            let mut bytes = [0u8; 64];
            for i in 0..lanes as usize {
                bytes[i * lb..(i + 1) * lb].copy_from_slice(&elem);
            }
            Ok(Some(InterpValue::Vec { bytes, width, lane }))
        }
        Opcode::VecExtractLane => {
            let v = read_reg(frame, ValueId::new(ops[0]))?;
            if matches!(v, InterpValue::Poison(_)) {
                return Ok(Some(InterpValue::Poison(res_ty)));
            }
            if matches!(v, InterpValue::Undef(_)) {
                return Err(InterpError::UndefUse);
            }
            let InterpValue::Vec { bytes, lane, .. } = v else {
                return Err(InterpError::InvalidRuntimeState("expected vec".to_owned()));
            };
            let lb = lane.bytes() as usize;
            let idx = inst.aux as usize;
            Ok(Some(decode_bytes_to_value(
                &bytes[idx * lb..(idx + 1) * lb],
                lane.scalar_type(),
                mem,
            )?))
        }
        Opcode::VecInsertLane => {
            let v = read_reg(frame, ValueId::new(ops[0]))?;
            let s = read_reg(frame, ValueId::new(ops[1]))?;
            if matches!(v, InterpValue::Poison(_)) || matches!(s, InterpValue::Poison(_)) {
                return Ok(Some(InterpValue::Poison(res_ty)));
            }
            if matches!(v, InterpValue::Undef(_)) || matches!(s, InterpValue::Undef(_)) {
                return Err(InterpError::UndefUse);
            }
            let InterpValue::Vec {
                mut bytes,
                width,
                lane,
            } = v
            else {
                return Err(InterpError::InvalidRuntimeState("expected vec".to_owned()));
            };
            let elem = encode_value_to_bytes(&s, mem, lane.scalar_type())?;
            let lb = lane.bytes() as usize;
            let idx = inst.aux as usize;
            bytes[idx * lb..(idx + 1) * lb].copy_from_slice(&elem);
            Ok(Some(InterpValue::Vec { bytes, width, lane }))
        }
        Opcode::VecShuffle => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            let b = read_reg(frame, ValueId::new(ops[1]))?;
            if matches!(a, InterpValue::Poison(_)) || matches!(b, InterpValue::Poison(_)) {
                return Ok(Some(InterpValue::Poison(res_ty)));
            }
            if matches!(a, InterpValue::Undef(_)) || matches!(b, InterpValue::Undef(_)) {
                return Err(InterpError::UndefUse);
            }
            let (
                InterpValue::Vec {
                    bytes: ab,
                    width,
                    lane,
                },
                InterpValue::Vec { bytes: bb, .. },
            ) = (a, b)
            else {
                return Err(InterpError::InvalidRuntimeState("expected vec".to_owned()));
            };
            let sm = &func.aux_shuffles[inst.aux as usize];
            let lanes = (width.bytes() / lane.bytes()) as usize;
            let lb = lane.bytes() as usize;
            let mut out = [0u8; 64];
            for (dst_i, &src_idx) in sm.as_slice().iter().enumerate().take(lanes) {
                let s = src_idx as usize;
                let src_slice = if s < lanes {
                    &ab[s * lb..(s + 1) * lb]
                } else {
                    let s2 = s - lanes;
                    &bb[s2 * lb..(s2 + 1) * lb]
                };
                out[dst_i * lb..(dst_i + 1) * lb].copy_from_slice(src_slice);
            }
            Ok(Some(InterpValue::Vec {
                bytes: out,
                width,
                lane,
            }))
        }
        Opcode::VecSwizzle => {
            let table = read_reg(frame, ValueId::new(ops[0]))?;
            let indices = read_reg(frame, ValueId::new(ops[1]))?;
            if matches!(table, InterpValue::Poison(_)) || matches!(indices, InterpValue::Poison(_))
            {
                return Ok(Some(InterpValue::Poison(res_ty)));
            }
            if matches!(table, InterpValue::Undef(_)) || matches!(indices, InterpValue::Undef(_)) {
                return Err(InterpError::UndefUse);
            }
            let (
                InterpValue::Vec {
                    bytes: tb,
                    width,
                    lane,
                },
                InterpValue::Vec {
                    bytes: ib,
                    lane: idx_lane,
                    ..
                },
            ) = (table, indices)
            else {
                return Err(InterpError::InvalidRuntimeState("expected vec".to_owned()));
            };
            let lanes = (width.bytes() / lane.bytes()) as usize;
            let lb = lane.bytes() as usize;
            let ilb = idx_lane.bytes() as usize;
            let mut out = [0u8; 64];
            for i in 0..lanes {
                let idx_val = read_le_lane_u64(&ib[i * ilb..(i + 1) * ilb]);
                if (idx_val as usize) < lanes {
                    let s = idx_val as usize;
                    out[i * lb..(i + 1) * lb].copy_from_slice(&tb[s * lb..(s + 1) * lb]);
                }
                // Out-of-range lane index yields 0 (out is zero-initialized)
            }
            Ok(Some(InterpValue::Vec {
                bytes: out,
                width,
                lane,
            }))
        }
        Opcode::VecReduceAdd
        | Opcode::VecReduceMin
        | Opcode::VecReduceMax
        | Opcode::VecReduceUMin
        | Opcode::VecReduceUMax
        | Opcode::VecReduceAnd
        | Opcode::VecReduceOr
        | Opcode::VecReduceXor => {
            let v = read_reg(frame, ValueId::new(ops[0]))?;
            Ok(Some(eval_vec_reduce(inst.op, res_ty, &v)?))
        }
        Opcode::VecPopcnt => {
            let v = read_reg(frame, ValueId::new(ops[0]))?;
            if matches!(v, InterpValue::Poison(_)) {
                return Ok(Some(InterpValue::Poison(res_ty)));
            }
            if matches!(v, InterpValue::Undef(_)) {
                return Err(InterpError::UndefUse);
            }
            let InterpValue::Vec { bytes, width, lane } = v else {
                return Err(InterpError::InvalidRuntimeState("expected vec".to_owned()));
            };
            let lanes = (width.bytes() / lane.bytes()) as usize;
            let lb = lane.bytes() as usize;
            let mut out = [0u8; 64];
            for i in 0..lanes {
                let val = read_le_lane_u64(&bytes[i * lb..(i + 1) * lb]);
                let pc = val.count_ones() as u64;
                out[i * lb..(i + 1) * lb].copy_from_slice(&pc.to_le_bytes()[..lb]);
            }
            Ok(Some(InterpValue::Vec {
                bytes: out,
                width,
                lane,
            }))
        }
        Opcode::VecAddSatS | Opcode::VecAddSatU | Opcode::VecSubSatS | Opcode::VecSubSatU => {
            let a = read_reg(frame, ValueId::new(ops[0]))?;
            let b = read_reg(frame, ValueId::new(ops[1]))?;
            Ok(Some(eval_vec_sat(inst.op, res_ty, &a, &b)?))
        }
        Opcode::VecSDot | Opcode::VecUDot => {
            let (acc_bytes, a_val, b_val) = if ops.len() == 3 {
                let acc = read_reg(frame, ValueId::new(ops[0]))?;
                if matches!(acc, InterpValue::Poison(_)) {
                    return Ok(Some(InterpValue::Poison(res_ty)));
                }
                if matches!(acc, InterpValue::Undef(_)) {
                    return Err(InterpError::UndefUse);
                }
                let InterpValue::Vec { bytes, .. } = acc else {
                    return Err(InterpError::InvalidRuntimeState(
                        "expected vec acc".to_owned(),
                    ));
                };
                (
                    bytes,
                    read_reg(frame, ValueId::new(ops[1]))?,
                    read_reg(frame, ValueId::new(ops[2]))?,
                )
            } else {
                (
                    [0u8; 64],
                    read_reg(frame, ValueId::new(ops[0]))?,
                    read_reg(frame, ValueId::new(ops[1]))?,
                )
            };
            if matches!(a_val, InterpValue::Poison(_)) || matches!(b_val, InterpValue::Poison(_)) {
                return Ok(Some(InterpValue::Poison(res_ty)));
            }
            if matches!(a_val, InterpValue::Undef(_)) || matches!(b_val, InterpValue::Undef(_)) {
                return Err(InterpError::UndefUse);
            }
            let (
                InterpValue::Vec {
                    bytes: ab,
                    width,
                    lane,
                },
                InterpValue::Vec { bytes: bb, .. },
            ) = (a_val, b_val)
            else {
                return Err(InterpError::InvalidRuntimeState("expected vec".to_owned()));
            };
            let i32_lanes = (width.bytes() / 4) as usize;
            let mut out = [0u8; 64];
            let signed = inst.op == Opcode::VecSDot;
            if signed && lane == LaneType::I16 {
                for k in 0..i32_lanes {
                    let mut acc = i32::from_le_bytes([
                        acc_bytes[4 * k],
                        acc_bytes[4 * k + 1],
                        acc_bytes[4 * k + 2],
                        acc_bytes[4 * k + 3],
                    ]);
                    for j in 0..2 {
                        let a_i16 =
                            i16::from_le_bytes([ab[4 * k + 2 * j], ab[4 * k + 2 * j + 1]]) as i32;
                        let b_i16 =
                            i16::from_le_bytes([bb[4 * k + 2 * j], bb[4 * k + 2 * j + 1]]) as i32;
                        acc = acc.wrapping_add(a_i16.wrapping_mul(b_i16));
                    }
                    out[4 * k..4 * k + 4].copy_from_slice(&acc.to_le_bytes());
                }
            } else {
                for k in 0..i32_lanes {
                    let mut acc = i32::from_le_bytes([
                        acc_bytes[4 * k],
                        acc_bytes[4 * k + 1],
                        acc_bytes[4 * k + 2],
                        acc_bytes[4 * k + 3],
                    ]);
                    for j in 0..4 {
                        let prod = if signed {
                            (ab[4 * k + j] as i8 as i32) * (bb[4 * k + j] as i8 as i32)
                        } else {
                            ((ab[4 * k + j] as u32) * (bb[4 * k + j] as u32)) as i32
                        };
                        acc = acc.wrapping_add(prod);
                    }
                    out[4 * k..4 * k + 4].copy_from_slice(&acc.to_le_bytes());
                }
            }
            Ok(Some(InterpValue::Vec {
                bytes: out,
                width,
                lane: LaneType::I32,
            }))
        }
        Opcode::VecSadZero => {
            let (acc_bytes, x_val) = if ops.len() == 2 {
                let acc = read_reg(frame, ValueId::new(ops[0]))?;
                if matches!(acc, InterpValue::Poison(_)) {
                    return Ok(Some(InterpValue::Poison(res_ty)));
                }
                if matches!(acc, InterpValue::Undef(_)) {
                    return Err(InterpError::UndefUse);
                }
                let InterpValue::Vec { bytes, .. } = acc else {
                    return Err(InterpError::InvalidRuntimeState(
                        "expected vec acc".to_owned(),
                    ));
                };
                (bytes, read_reg(frame, ValueId::new(ops[1]))?)
            } else {
                ([0u8; 64], read_reg(frame, ValueId::new(ops[0]))?)
            };
            if matches!(x_val, InterpValue::Poison(_)) {
                return Ok(Some(InterpValue::Poison(res_ty)));
            }
            if matches!(x_val, InterpValue::Undef(_)) {
                return Err(InterpError::UndefUse);
            }
            let InterpValue::Vec {
                bytes: xb, width, ..
            } = x_val
            else {
                return Err(InterpError::InvalidRuntimeState("expected vec".to_owned()));
            };
            let i64_lanes = (width.bytes() / 8) as usize;
            let mut out = [0u8; 64];
            for k in 0..i64_lanes {
                let mut acc = u64::from_le_bytes(
                    acc_bytes[8 * k..8 * k + 8]
                        .try_into()
                        .expect("8-byte lane slice"),
                );
                let mut sum = 0u64;
                for j in 0..8 {
                    sum += u64::from(xb[8 * k + j]);
                }
                acc = acc.wrapping_add(sum);
                out[8 * k..8 * k + 8].copy_from_slice(&acc.to_le_bytes());
            }
            Ok(Some(InterpValue::Vec {
                bytes: out,
                width,
                lane: LaneType::I64,
            }))
        }
        Opcode::VecMovemask => {
            let v = read_reg(frame, ValueId::new(ops[0]))?;
            if matches!(v, InterpValue::Poison(_)) {
                return Ok(Some(InterpValue::Poison(res_ty)));
            }
            if matches!(v, InterpValue::Undef(_)) {
                return Err(InterpError::UndefUse);
            }
            let InterpValue::Vec { bytes, width, lane } = v else {
                return Err(InterpError::InvalidRuntimeState("expected vec".to_owned()));
            };
            let lanes = (width.bytes() / lane.bytes()) as usize;
            let lb = lane.bytes() as usize;
            let mut mask_bits = 0u128;
            for i in 0..lanes {
                // MSB of little-endian lane is bit 7 of the highest byte in the lane
                if (bytes[i * lb + lb - 1] & 0x80) != 0 {
                    mask_bits |= 1u128 << i;
                }
            }
            let dw = res_ty.int_bits().unwrap_or(64);
            Ok(Some(InterpValue::int(mask_bits, dw)))
        }
        Opcode::VecSelect => {
            let m = read_reg(frame, ValueId::new(ops[0]))?;
            let t = read_reg(frame, ValueId::new(ops[1]))?;
            let f = read_reg(frame, ValueId::new(ops[2]))?;
            if matches!(m, InterpValue::Poison(_))
                || matches!(t, InterpValue::Poison(_))
                || matches!(f, InterpValue::Poison(_))
            {
                return Ok(Some(InterpValue::Poison(res_ty)));
            }
            if matches!(m, InterpValue::Undef(_))
                || matches!(t, InterpValue::Undef(_))
                || matches!(f, InterpValue::Undef(_))
            {
                return Err(InterpError::UndefUse);
            }
            let (
                InterpValue::Vec { bytes: mb, .. },
                InterpValue::Vec {
                    bytes: tb,
                    width,
                    lane,
                },
                InterpValue::Vec { bytes: fb, .. },
            ) = (m, t, f)
            else {
                return Err(InterpError::InvalidRuntimeState("expected vec".to_owned()));
            };
            let total = width.bytes() as usize;
            let mut out = [0u8; 64];
            if inst.flags.contains(InstFlags::MSB_SELECT) {
                let lb = lane.bytes() as usize;
                let lanes = total / lb;
                for i in 0..lanes {
                    let active = (mb[i * lb + lb - 1] & 0x80) != 0;
                    let src = if active { &tb } else { &fb };
                    out[i * lb..(i + 1) * lb].copy_from_slice(&src[i * lb..(i + 1) * lb]);
                }
            } else {
                for i in 0..total {
                    out[i] = (mb[i] & tb[i]) | (!mb[i] & fb[i]);
                }
            }
            Ok(Some(InterpValue::Vec {
                bytes: out,
                width,
                lane,
            }))
        }
        Opcode::VecMaskedLoad => {
            let ptr = require_ptr(&read_reg(frame, ValueId::new(ops[0]))?)?;
            let m = read_reg(frame, ValueId::new(ops[1]))?;
            let pass = read_reg(frame, ValueId::new(ops[2]))?;
            let align = ops[3];
            if matches!(m, InterpValue::Poison(_)) || matches!(pass, InterpValue::Poison(_)) {
                return Err(InterpError::PoisonUse);
            }
            if matches!(m, InterpValue::Undef(_)) || matches!(pass, InterpValue::Undef(_)) {
                return Err(InterpError::UndefUse);
            }
            let (
                InterpValue::Vec { bytes: mb, .. },
                InterpValue::Vec {
                    bytes: pb,
                    width,
                    lane,
                },
            ) = (m, pass)
            else {
                return Err(InterpError::InvalidRuntimeState("expected vec".to_owned()));
            };
            let lb = lane.bytes() as usize;
            let lanes = (width.bytes() / lane.bytes()) as usize;
            let any_active = (0..lanes).any(|i| (mb[i * lb + lb - 1] & 0x80) != 0);
            if any_active {
                mem.check_base_alignment(ptr, align)?;
            }
            let lane_align = align.min(lb as u32).max(1);
            let mut out = pb;
            for i in 0..lanes {
                let active = (mb[i * lb + lb - 1] & 0x80) != 0;
                if active {
                    let lane_ptr = Pointer {
                        alloc: ptr.alloc,
                        offset: ptr.offset.wrapping_add((i * lb) as i64),
                    };
                    let data = mem.read_checked(lane_ptr, lb, lane_align)?;
                    out[i * lb..(i + 1) * lb].copy_from_slice(&data);
                }
            }
            Ok(Some(InterpValue::Vec {
                bytes: out,
                width,
                lane,
            }))
        }
        Opcode::VecMaskedStore => {
            let ptr = require_ptr(&read_reg(frame, ValueId::new(ops[0]))?)?;
            let m = read_reg(frame, ValueId::new(ops[1]))?;
            let v = read_reg(frame, ValueId::new(ops[2]))?;
            let align = ops[3];
            if matches!(m, InterpValue::Poison(_)) || matches!(v, InterpValue::Poison(_)) {
                return Err(InterpError::PoisonUse);
            }
            if matches!(m, InterpValue::Undef(_)) || matches!(v, InterpValue::Undef(_)) {
                return Err(InterpError::UndefUse);
            }
            let (
                InterpValue::Vec { bytes: mb, .. },
                InterpValue::Vec {
                    bytes: vb,
                    width,
                    lane,
                },
            ) = (m, v)
            else {
                return Err(InterpError::InvalidRuntimeState("expected vec".to_owned()));
            };
            let lb = lane.bytes() as usize;
            let lanes = (width.bytes() / lane.bytes()) as usize;
            let any_active = (0..lanes).any(|i| (mb[i * lb + lb - 1] & 0x80) != 0);
            if any_active {
                mem.check_base_alignment(ptr, align)?;
            }
            let lane_align = align.min(lb as u32).max(1);
            for i in 0..lanes {
                let active = (mb[i * lb + lb - 1] & 0x80) != 0;
                if active {
                    let lane_ptr = Pointer {
                        alloc: ptr.alloc,
                        offset: ptr.offset.wrapping_add((i * lb) as i64),
                    };
                    mem.write_checked(lane_ptr, &vb[i * lb..(i + 1) * lb], lane_align)?;
                }
            }
            Ok(None)
        }
        _ => Err(InterpError::InvalidRuntimeState(format!(
            "unexpected opcode {} in non-terminator executor",
            inst.op
        ))),
    }
}

// ===========================================================================
// Scalar & Vector Integer Arithmetic Helpers
// ===========================================================================

fn read_le_lane_u64(slice: &[u8]) -> u64 {
    let mut arr = [0u8; 8];
    arr[..slice.len().min(8)].copy_from_slice(&slice[..slice.len().min(8)]);
    u64::from_le_bytes(arr)
}

fn eval_overflow_op(op: Opcode, signed: bool, a: u128, b: u128, w: u8) -> (u128, bool) {
    let mask = int_mask(w);
    match op {
        Opcode::AddOverflow => {
            let res = a.wrapping_add(b) & mask;
            let ovf = if signed {
                let sa = sign_extend(a, w);
                let sb = sign_extend(b, w);
                let sr = sign_extend(res, w);
                (sa >= 0 && sb >= 0 && sr < 0) || (sa < 0 && sb < 0 && sr >= 0)
            } else if w == 128 {
                a.overflowing_add(b).1
            } else {
                (a + b) > mask
            };
            (res, ovf)
        }
        Opcode::SubOverflow => {
            let res = a.wrapping_sub(b) & mask;
            let ovf = if signed {
                let sa = sign_extend(a, w);
                let sb = sign_extend(b, w);
                let sr = sign_extend(res, w);
                (sa >= 0 && sb < 0 && sr < 0) || (sa < 0 && sb >= 0 && sr >= 0)
            } else {
                a < b
            };
            (res, ovf)
        }
        Opcode::MulOverflow => {
            let res = a.wrapping_mul(b) & mask;
            let ovf = if signed {
                if w == 128 {
                    (a as i128).overflowing_mul(b as i128).1
                } else {
                    let sa = sign_extend(a, w);
                    let sb = sign_extend(b, w);
                    let min_v = -(1i128 << (w - 1));
                    let max_v = (1i128 << (w - 1)) - 1;
                    match sa.checked_mul(sb) {
                        Some(p) => p < min_v || p > max_v,
                        None => true,
                    }
                }
            } else if w == 128 {
                a.overflowing_mul(b).1
            } else {
                match a.checked_mul(b) {
                    Some(p) => p > mask,
                    None => true,
                }
            };
            (res, ovf)
        }
        _ => (0, false),
    }
}

fn eval_scalar_int_binop(
    op: Opcode,
    flags: InstFlags,
    a: u128,
    b: u128,
    w: u8,
) -> Result<Option<u128>, InterpError> {
    // Returns Ok(None) to signal poison result
    let mask = int_mask(w);
    match op {
        Opcode::Add => {
            let res = a.wrapping_add(b) & mask;
            if flags.contains(InstFlags::NSW)
                && eval_overflow_op(Opcode::AddOverflow, true, a, b, w).1
            {
                return Ok(None);
            }
            if flags.contains(InstFlags::NUW)
                && eval_overflow_op(Opcode::AddOverflow, false, a, b, w).1
            {
                return Ok(None);
            }
            Ok(Some(res))
        }
        Opcode::Sub => {
            let res = a.wrapping_sub(b) & mask;
            if flags.contains(InstFlags::NSW)
                && eval_overflow_op(Opcode::SubOverflow, true, a, b, w).1
            {
                return Ok(None);
            }
            if flags.contains(InstFlags::NUW)
                && eval_overflow_op(Opcode::SubOverflow, false, a, b, w).1
            {
                return Ok(None);
            }
            Ok(Some(res))
        }
        Opcode::Mul => {
            let res = a.wrapping_mul(b) & mask;
            if flags.contains(InstFlags::NSW)
                && eval_overflow_op(Opcode::MulOverflow, true, a, b, w).1
            {
                return Ok(None);
            }
            if flags.contains(InstFlags::NUW)
                && eval_overflow_op(Opcode::MulOverflow, false, a, b, w).1
            {
                return Ok(None);
            }
            Ok(Some(res))
        }
        Opcode::SDiv => {
            if b == 0 {
                return Err(InterpError::DivisionByZero);
            }
            let sa = sign_extend(a, w);
            let sb = sign_extend(b, w);
            let min_v = if w == 128 {
                i128::MIN
            } else {
                -(1i128 << (w - 1))
            };
            if sa == min_v && sb == -1 {
                return Err(InterpError::SignedDivisionOverflow);
            }
            if flags.contains(InstFlags::EXACT) && (sa % sb) != 0 {
                return Ok(None);
            }
            Ok(Some((sa / sb) as u128 & mask))
        }
        Opcode::UDiv => {
            if b == 0 {
                return Err(InterpError::DivisionByZero);
            }
            let a_m = a & mask;
            let b_m = b & mask;
            if flags.contains(InstFlags::EXACT) && !a_m.is_multiple_of(b_m) {
                return Ok(None);
            }
            Ok(Some((a_m / b_m) & mask))
        }
        Opcode::SRem => {
            if b == 0 {
                return Err(InterpError::DivisionByZero);
            }
            let sa = sign_extend(a, w);
            let sb = sign_extend(b, w);
            let min_v = if w == 128 {
                i128::MIN
            } else {
                -(1i128 << (w - 1))
            };
            if sa == min_v && sb == -1 {
                return Err(InterpError::SignedDivisionOverflow);
            }
            Ok(Some((sa % sb) as u128 & mask))
        }
        Opcode::URem => {
            if b == 0 {
                return Err(InterpError::DivisionByZero);
            }
            Ok(Some((a % b) & mask))
        }
        Opcode::And => Ok(Some((a & b) & mask)),
        Opcode::Or => Ok(Some((a | b) & mask)),
        Opcode::Xor => Ok(Some((a ^ b) & mask)),
        Opcode::Shl => {
            if b >= w as u128 {
                return Ok(None);
            }
            let amt = b as u32;
            let a_m = a & mask;
            let res = a_m.wrapping_shl(amt) & mask;
            if amt > 0 {
                if flags.contains(InstFlags::NUW) && (res >> amt) != a_m {
                    return Ok(None);
                }
                if flags.contains(InstFlags::NSW) {
                    let sres = sign_extend(res, w);
                    let restored = ((sres >> amt) as u128) & mask;
                    if restored != a_m {
                        return Ok(None);
                    }
                }
            }
            Ok(Some(res))
        }
        Opcode::LShr => {
            if b >= w as u128 {
                return Ok(None);
            }
            let amt = b as u32;
            let a_m = a & mask;
            if flags.contains(InstFlags::EXACT) && amt > 0 && (a_m & ((1u128 << amt) - 1)) != 0 {
                return Ok(None);
            }
            Ok(Some((a_m >> amt) & mask))
        }
        Opcode::AShr => {
            if b >= w as u128 {
                return Ok(None);
            }
            let amt = b as u32;
            let a_m = a & mask;
            if flags.contains(InstFlags::EXACT) && amt > 0 && (a_m & ((1u128 << amt) - 1)) != 0 {
                return Ok(None);
            }
            let sa = sign_extend(a_m, w);
            Ok(Some(((sa >> amt) as u128) & mask))
        }
        Opcode::Rotl => {
            let amt = (b % (w as u128)) as u32;
            if amt == 0 {
                Ok(Some(a & mask))
            } else {
                let left = (a << amt) & mask;
                let right = a >> (w as u32 - amt);
                Ok(Some((left | right) & mask))
            }
        }
        Opcode::Rotr => {
            let amt = (b % (w as u128)) as u32;
            if amt == 0 {
                Ok(Some(a & mask))
            } else {
                let right = a >> amt;
                let left = (a << (w as u32 - amt)) & mask;
                Ok(Some((left | right) & mask))
            }
        }
        _ => Err(InterpError::InvalidRuntimeState(format!(
            "unhandled int binop {op}"
        ))),
    }
}

fn eval_int_binop(
    op: Opcode,
    flags: InstFlags,
    res_ty: TypeId,
    a: &InterpValue,
    b: &InterpValue,
) -> Result<InterpValue, InterpError> {
    if matches!(a, InterpValue::Poison(_)) || matches!(b, InterpValue::Poison(_)) {
        if matches!(
            op,
            Opcode::SDiv | Opcode::UDiv | Opcode::SRem | Opcode::URem
        ) {
            return Err(InterpError::PoisonUse);
        }
        return Ok(InterpValue::Poison(res_ty));
    }
    if matches!(a, InterpValue::Undef(_)) || matches!(b, InterpValue::Undef(_)) {
        return Err(InterpError::UndefUse);
    }
    match (a, b) {
        (InterpValue::Int { bits: av, width }, InterpValue::Int { bits: bv, .. }) => {
            match eval_scalar_int_binop(op, flags, *av, *bv, *width)? {
                Some(r) => Ok(InterpValue::int(r, *width)),
                None => Ok(InterpValue::Poison(res_ty)),
            }
        }
        (
            InterpValue::Vec {
                bytes: ab,
                width,
                lane,
            },
            InterpValue::Vec { bytes: bb, .. },
        ) => {
            let lanes = (width.bytes() / lane.bytes()) as usize;
            let lb = lane.bytes() as usize;
            let lw = lane.bits() as u8;
            let mut out = [0u8; 64];
            for i in 0..lanes {
                let av = read_le_lane_u64(&ab[i * lb..(i + 1) * lb]) as u128;
                let bv = read_le_lane_u64(&bb[i * lb..(i + 1) * lb]) as u128;
                match eval_scalar_int_binop(op, flags, av, bv, lw)? {
                    Some(r) => out[i * lb..(i + 1) * lb].copy_from_slice(&r.to_le_bytes()[..lb]),
                    None => return Ok(InterpValue::Poison(res_ty)),
                }
            }
            Ok(InterpValue::Vec {
                bytes: out,
                width: *width,
                lane: *lane,
            })
        }
        _ => Err(InterpError::InvalidRuntimeState(format!(
            "type mismatch in {op}"
        ))),
    }
}

fn eval_scalar_int_unop(op: Opcode, flags: InstFlags, a: u128, w: u8) -> Option<u128> {
    let mask = int_mask(w);
    match op {
        Opcode::Neg => {
            let min_v = if w == 128 {
                1u128 << 127
            } else {
                1u128 << (w - 1)
            };
            if flags.contains(InstFlags::NSW) && a == min_v {
                return None;
            }
            Some(a.wrapping_neg() & mask)
        }
        Opcode::Not => Some((!a) & mask),
        Opcode::Clz => {
            let shifted = if w == 128 { a } else { a << (128 - w) };
            let lz = if a == 0 {
                w as u32
            } else {
                shifted.leading_zeros()
            };
            Some(lz as u128)
        }
        Opcode::Ctz => {
            let tz = if a == 0 { w as u32 } else { a.trailing_zeros() };
            Some(tz as u128)
        }
        Opcode::Popcnt => Some((a & mask).count_ones() as u128),
        Opcode::Bswap => match w {
            16 => Some((a as u16).swap_bytes() as u128),
            32 => Some((a as u32).swap_bytes() as u128),
            64 => Some((a as u64).swap_bytes() as u128),
            128 => Some(a.swap_bytes()),
            _ => Some(a & mask),
        },
        Opcode::BitRev => {
            let rev = a.reverse_bits();
            Some((rev >> (128 - w as u32)) & mask)
        }
        _ => Some(0),
    }
}

fn eval_int_unop(
    op: Opcode,
    flags: InstFlags,
    res_ty: TypeId,
    a: &InterpValue,
) -> Result<InterpValue, InterpError> {
    if matches!(a, InterpValue::Poison(_)) {
        return Ok(InterpValue::Poison(res_ty));
    }
    if matches!(a, InterpValue::Undef(_)) {
        return Err(InterpError::UndefUse);
    }
    match a {
        InterpValue::Int { bits, width } => match eval_scalar_int_unop(op, flags, *bits, *width) {
            Some(r) => Ok(InterpValue::int(r, *width)),
            None => Ok(InterpValue::Poison(res_ty)),
        },
        InterpValue::Vec { bytes, width, lane } => {
            let lanes = (width.bytes() / lane.bytes()) as usize;
            let lb = lane.bytes() as usize;
            let lw = lane.bits() as u8;
            let mut out = [0u8; 64];
            for i in 0..lanes {
                let av = read_le_lane_u64(&bytes[i * lb..(i + 1) * lb]) as u128;
                match eval_scalar_int_unop(op, flags, av, lw) {
                    Some(r) => out[i * lb..(i + 1) * lb].copy_from_slice(&r.to_le_bytes()[..lb]),
                    None => return Ok(InterpValue::Poison(res_ty)),
                }
            }
            Ok(InterpValue::Vec {
                bytes: out,
                width: *width,
                lane: *lane,
            })
        }
        _ => Err(InterpError::InvalidRuntimeState(format!(
            "bad operand for {op}"
        ))),
    }
}

fn eval_icmp_scalar(pred: ICmpPred, a: u128, b: u128, w: u8) -> bool {
    match pred {
        ICmpPred::Eq => a == b,
        ICmpPred::Ne => a != b,
        ICmpPred::Slt => sign_extend(a, w) < sign_extend(b, w),
        ICmpPred::Sle => sign_extend(a, w) <= sign_extend(b, w),
        ICmpPred::Sgt => sign_extend(a, w) > sign_extend(b, w),
        ICmpPred::Sge => sign_extend(a, w) >= sign_extend(b, w),
        ICmpPred::Ult => a < b,
        ICmpPred::Ule => a <= b,
        ICmpPred::Ugt => a > b,
        ICmpPred::Uge => a >= b,
    }
}

fn eval_icmp(
    pred: ICmpPred,
    res_ty: TypeId,
    a: &InterpValue,
    b: &InterpValue,
    mem: &ShadowMemory,
) -> Result<InterpValue, InterpError> {
    if matches!(a, InterpValue::Poison(_)) || matches!(b, InterpValue::Poison(_)) {
        return Ok(InterpValue::Poison(res_ty));
    }
    if matches!(a, InterpValue::Undef(_)) || matches!(b, InterpValue::Undef(_)) {
        return Err(InterpError::UndefUse);
    }
    match (a, b) {
        (InterpValue::Int { bits: av, width }, InterpValue::Int { bits: bv, .. }) => Ok(
            InterpValue::bool_val(eval_icmp_scalar(pred, *av, *bv, *width)),
        ),
        (InterpValue::Ptr(ap), InterpValue::Ptr(bp)) => {
            let av = mem.ptr_to_addr(*ap) as u128;
            let bv = mem.ptr_to_addr(*bp) as u128;
            Ok(InterpValue::bool_val(eval_icmp_scalar(pred, av, bv, 64)))
        }
        (
            InterpValue::Vec {
                bytes: ab,
                width,
                lane,
            },
            InterpValue::Vec { bytes: bb, .. },
        ) => {
            let lanes = (width.bytes() / lane.bytes()) as usize;
            let lb = lane.bytes() as usize;
            let lw = lane.bits() as u8;
            let mut out = [0u8; 64];
            for i in 0..lanes {
                let av = read_le_lane_u64(&ab[i * lb..(i + 1) * lb]) as u128;
                let bv = read_le_lane_u64(&bb[i * lb..(i + 1) * lb]) as u128;
                if eval_icmp_scalar(pred, av, bv, lw) {
                    for byte in &mut out[i * lb..(i + 1) * lb] {
                        *byte = 0xFF;
                    }
                }
            }
            Ok(InterpValue::Vec {
                bytes: out,
                width: *width,
                lane: lane.mask_lane(),
            })
        }
        _ => Err(InterpError::InvalidRuntimeState(
            "invalid icmp operands".to_owned(),
        )),
    }
}

// ===========================================================================
// IEEE-754 Float Helpers (F16, F32, F64, F128)
// ===========================================================================

/// Exact IEEE-754 binary16 -> binary32 conversion (handles normals, subnormals, +/-0, +/-Inf, NaN).
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal binary16 -> normal binary32
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f32_exp = ((e + 127) as u32) << 23;
            sign | f32_exp | (m << 13)
        }
    } else if exp == 0x1F {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        let f32_exp = ((exp as u32) + 112) << 23;
        sign | f32_exp | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Exact IEEE-754 binary32 -> binary16 conversion with round-to-nearest-ties-to-even.
pub fn f32_to_f16_bits(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // Inf or NaN
        if mant == 0 {
            return sign | 0x7C00;
        }
        let payload = ((mant >> 13) as u16).max(1);
        return sign | 0x7E00 | payload;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // overflow to Inf
    }
    if unbiased < -25 {
        return sign; // underflow to signed zero (< 0.5 * 2^-24)
    }
    if unbiased < -14 {
        // Subnormal binary16 (including unbiased == -25 halfway rounding) with round-to-nearest-even
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half = 1u32 << (shift - 1);
        let rem = full_mant & ((1u32 << shift) - 1);
        let mut res = full_mant >> shift;
        if rem > half || (rem == half && (res & 1) != 0) {
            res += 1;
        }
        return sign | (res as u16);
    }

    // Normal binary16 with round-to-nearest-even
    let h_exp = ((unbiased + 15) as u32) << 10;
    let rem = mant & 0x1FFF;
    let mut h_mant = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            // Mantissa overflow increments exponent
            let next_exp = h_exp + 0x0400;
            if next_exp >= 0x7C00 {
                return sign | 0x7C00;
            }
            return sign | (next_exp as u16);
        }
    }
    sign | (h_exp as u16) | (h_mant as u16)
}

/// Converts IEEE-754 binary64 to binary128 bit representation.
pub fn f64_to_f128_bits(f: f64) -> u128 {
    let bits = f.to_bits();
    let sign = ((bits >> 63) as u128) << 127;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let mant = (bits & 0x000F_FFFF_FFFF_FFFF) as u128;
    if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = -1022i32;
            while (m & (1u128 << 52)) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= (1u128 << 52) - 1;
            let q_exp = ((e + 16383) as u128) << 112;
            sign | q_exp | (m << 60)
        }
    } else if exp == 0x7FF {
        if mant == 0 {
            sign | (0x7FFFu128 << 112)
        } else {
            sign | (0x7FFFu128 << 112) | (1u128 << 111) | (mant << 60)
        }
    } else {
        let q_exp = ((exp - 1023 + 16383) as u128) << 112;
        sign | q_exp | (mant << 60)
    }
}

/// Converts IEEE-754 binary128 bit representation to binary64.
pub fn f128_bits_to_f64(q: u128) -> f64 {
    let sign = ((q >> 127) as u64) << 63;
    let exp = ((q >> 112) & 0x7FFF) as i32;
    let mant = q & ((1u128 << 112) - 1);
    if exp == 0x7FFF {
        if mant == 0 {
            return f64::from_bits(sign | 0x7FF0_0000_0000_0000);
        }
        return f64::from_bits(sign | 0x7FF8_0000_0000_0000 | ((mant >> 60) as u64));
    }
    let unbiased = exp - 16383;
    if exp == 0 || unbiased < -1074 {
        return f64::from_bits(sign);
    }
    if unbiased > 1023 {
        return f64::from_bits(sign | 0x7FF0_0000_0000_0000);
    }
    if unbiased < -1022 {
        let full = mant | (1u128 << 112);
        let shift = (-1022 - unbiased) as u32 + 60;
        let res = (full >> shift) as u64;
        return f64::from_bits(sign | res);
    }
    let d_exp = ((unbiased + 1023) as u64) << 52;
    let d_mant = (mant >> 60) as u64;
    f64::from_bits(sign | d_exp | d_mant)
}

fn float_bits_to_f64(bits: u128, width: u8) -> f64 {
    match width {
        16 => f16_bits_to_f32(bits as u16) as f64,
        32 => f32::from_bits(bits as u32) as f64,
        64 => f64::from_bits(bits as u64),
        128 => f128_bits_to_f64(bits),
        _ => 0.0,
    }
}

fn convert_float_bits(bits: u128, src_w: u8, dst_w: u8) -> u128 {
    if src_w == dst_w {
        return bits;
    }
    match (src_w, dst_w) {
        (16, 32) => f16_bits_to_f32(bits as u16).to_bits() as u128,
        (16, 64) => (f16_bits_to_f32(bits as u16) as f64).to_bits() as u128,
        (16, 128) => f64_to_f128_bits(f16_bits_to_f32(bits as u16) as f64),
        (32, 16) => f32_to_f16_bits(f32::from_bits(bits as u32)) as u128,
        (32, 64) => (f32::from_bits(bits as u32) as f64).to_bits() as u128,
        (32, 128) => f64_to_f128_bits(f32::from_bits(bits as u32) as f64),
        (64, 16) => f32_to_f16_bits(f64::from_bits(bits as u64) as f32) as u128,
        (64, 32) => (f64::from_bits(bits as u64) as f32).to_bits() as u128,
        (64, 128) => f64_to_f128_bits(f64::from_bits(bits as u64)),
        (128, 16) => f32_to_f16_bits(f128_bits_to_f64(bits) as f32) as u128,
        (128, 32) => (f128_bits_to_f64(bits) as f32).to_bits() as u128,
        (128, 64) => f128_bits_to_f64(bits).to_bits() as u128,
        _ => bits,
    }
}

fn ieee_min_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else if a < b {
        a
    } else {
        b
    }
}

fn ieee_max_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        }
    } else if a > b {
        a
    } else {
        b
    }
}

fn ieee_min_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else if a < b {
        a
    } else {
        b
    }
}

fn ieee_max_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        }
    } else if a > b {
        a
    } else {
        b
    }
}

fn eval_scalar_float_binop(op: Opcode, a: u128, b: u128, w: u8) -> u128 {
    match w {
        16 => {
            let fa = f16_bits_to_f32(a as u16);
            let fb = f16_bits_to_f32(b as u16);
            let r = match op {
                Opcode::FAdd => fa + fb,
                Opcode::FSub => fa - fb,
                Opcode::FMul => fa * fb,
                Opcode::FDiv => fa / fb,
                Opcode::FRem => fa % fb,
                Opcode::FMin => ieee_min_f32(fa, fb),
                Opcode::FMax => ieee_max_f32(fa, fb),
                Opcode::FCopySign => return ((a & 0x7FFF) | (b & 0x8000)) & 0xFFFF,
                _ => 0.0,
            };
            f32_to_f16_bits(r) as u128
        }
        32 => {
            let fa = f32::from_bits(a as u32);
            let fb = f32::from_bits(b as u32);
            let r = match op {
                Opcode::FAdd => fa + fb,
                Opcode::FSub => fa - fb,
                Opcode::FMul => fa * fb,
                Opcode::FDiv => fa / fb,
                Opcode::FRem => fa % fb,
                Opcode::FMin => ieee_min_f32(fa, fb),
                Opcode::FMax => ieee_max_f32(fa, fb),
                Opcode::FCopySign => fa.copysign(fb),
                _ => 0.0,
            };
            r.to_bits() as u128
        }
        64 => {
            let fa = f64::from_bits(a as u64);
            let fb = f64::from_bits(b as u64);
            let r = match op {
                Opcode::FAdd => fa + fb,
                Opcode::FSub => fa - fb,
                Opcode::FMul => fa * fb,
                Opcode::FDiv => fa / fb,
                Opcode::FRem => fa % fb,
                Opcode::FMin => ieee_min_f64(fa, fb),
                Opcode::FMax => ieee_max_f64(fa, fb),
                Opcode::FCopySign => fa.copysign(fb),
                _ => 0.0,
            };
            r.to_bits() as u128
        }
        128 => {
            if op == Opcode::FCopySign {
                let sign_mask = 1u128 << 127;
                return (a & !sign_mask) | (b & sign_mask);
            }
            let fa = f128_bits_to_f64(a);
            let fb = f128_bits_to_f64(b);
            let r = match op {
                Opcode::FAdd => fa + fb,
                Opcode::FSub => fa - fb,
                Opcode::FMul => fa * fb,
                Opcode::FDiv => fa / fb,
                Opcode::FRem => fa % fb,
                Opcode::FMin => ieee_min_f64(fa, fb),
                Opcode::FMax => ieee_max_f64(fa, fb),
                _ => 0.0,
            };
            f64_to_f128_bits(r)
        }
        _ => 0,
    }
}

fn eval_float_binop(
    op: Opcode,
    res_ty: TypeId,
    a: &InterpValue,
    b: &InterpValue,
) -> Result<InterpValue, InterpError> {
    if matches!(a, InterpValue::Poison(_)) || matches!(b, InterpValue::Poison(_)) {
        return Ok(InterpValue::Poison(res_ty));
    }
    if matches!(a, InterpValue::Undef(_)) || matches!(b, InterpValue::Undef(_)) {
        return Err(InterpError::UndefUse);
    }
    match (a, b) {
        (InterpValue::Float { bits: av, width }, InterpValue::Float { bits: bv, .. }) => {
            Ok(InterpValue::Float {
                bits: eval_scalar_float_binop(op, *av, *bv, *width),
                width: *width,
            })
        }
        (
            InterpValue::Vec {
                bytes: ab,
                width,
                lane,
            },
            InterpValue::Vec { bytes: bb, .. },
        ) => {
            let lanes = (width.bytes() / lane.bytes()) as usize;
            let lb = lane.bytes() as usize;
            let lw = lane.bits() as u8;
            let mut out = [0u8; 64];
            for i in 0..lanes {
                let av = read_le_lane_u64(&ab[i * lb..(i + 1) * lb]) as u128;
                let bv = read_le_lane_u64(&bb[i * lb..(i + 1) * lb]) as u128;
                let r = eval_scalar_float_binop(op, av, bv, lw);
                out[i * lb..(i + 1) * lb].copy_from_slice(&r.to_le_bytes()[..lb]);
            }
            Ok(InterpValue::Vec {
                bytes: out,
                width: *width,
                lane: *lane,
            })
        }
        _ => Err(InterpError::InvalidRuntimeState(format!(
            "bad float binop {op}"
        ))),
    }
}

fn eval_scalar_float_unop(op: Opcode, a: u128, w: u8) -> u128 {
    match w {
        16 => match op {
            Opcode::FNeg => (a ^ 0x8000) & 0xFFFF,
            Opcode::FAbs => a & 0x7FFF,
            _ => {
                let fa = f16_bits_to_f32(a as u16);
                let r = match op {
                    Opcode::FSqrt => fa.sqrt(),
                    Opcode::FCeil => fa.ceil(),
                    Opcode::FFloor => fa.floor(),
                    Opcode::FTrunc => fa.trunc(),
                    Opcode::FRound => fa.round(),
                    _ => fa,
                };
                f32_to_f16_bits(r) as u128
            }
        },
        32 => {
            let fa = f32::from_bits(a as u32);
            match op {
                Opcode::FNeg => ((a as u32) ^ 0x8000_0000) as u128,
                Opcode::FAbs => ((a as u32) & 0x7FFF_FFFF) as u128,
                Opcode::FSqrt => fa.sqrt().to_bits() as u128,
                Opcode::FCeil => fa.ceil().to_bits() as u128,
                Opcode::FFloor => fa.floor().to_bits() as u128,
                Opcode::FTrunc => fa.trunc().to_bits() as u128,
                Opcode::FRound => fa.round().to_bits() as u128,
                _ => a,
            }
        }
        64 => {
            let fa = f64::from_bits(a as u64);
            match op {
                Opcode::FNeg => ((a as u64) ^ 0x8000_0000_0000_0000) as u128,
                Opcode::FAbs => ((a as u64) & 0x7FFF_FFFF_FFFF_FFFF) as u128,
                Opcode::FSqrt => fa.sqrt().to_bits() as u128,
                Opcode::FCeil => fa.ceil().to_bits() as u128,
                Opcode::FFloor => fa.floor().to_bits() as u128,
                Opcode::FTrunc => fa.trunc().to_bits() as u128,
                Opcode::FRound => fa.round().to_bits() as u128,
                _ => a,
            }
        }
        128 => match op {
            Opcode::FNeg => a ^ (1u128 << 127),
            Opcode::FAbs => a & !(1u128 << 127),
            _ => {
                let fa = f128_bits_to_f64(a);
                let r = match op {
                    Opcode::FSqrt => fa.sqrt(),
                    Opcode::FCeil => fa.ceil(),
                    Opcode::FFloor => fa.floor(),
                    Opcode::FTrunc => fa.trunc(),
                    Opcode::FRound => fa.round(),
                    _ => fa,
                };
                f64_to_f128_bits(r)
            }
        },
        _ => a,
    }
}

fn eval_float_unop(
    op: Opcode,
    res_ty: TypeId,
    a: &InterpValue,
) -> Result<InterpValue, InterpError> {
    if matches!(a, InterpValue::Poison(_)) {
        return Ok(InterpValue::Poison(res_ty));
    }
    if matches!(a, InterpValue::Undef(_)) {
        return Err(InterpError::UndefUse);
    }
    match a {
        InterpValue::Float { bits, width } => Ok(InterpValue::Float {
            bits: eval_scalar_float_unop(op, *bits, *width),
            width: *width,
        }),
        InterpValue::Vec { bytes, width, lane } => {
            let lanes = (width.bytes() / lane.bytes()) as usize;
            let lb = lane.bytes() as usize;
            let lw = lane.bits() as u8;
            let mut out = [0u8; 64];
            for i in 0..lanes {
                let av = read_le_lane_u64(&bytes[i * lb..(i + 1) * lb]) as u128;
                let r = eval_scalar_float_unop(op, av, lw);
                out[i * lb..(i + 1) * lb].copy_from_slice(&r.to_le_bytes()[..lb]);
            }
            Ok(InterpValue::Vec {
                bytes: out,
                width: *width,
                lane: *lane,
            })
        }
        _ => Err(InterpError::InvalidRuntimeState(format!(
            "bad float unop {op}"
        ))),
    }
}

fn eval_scalar_fma(a: u128, b: u128, c: u128, w: u8) -> u128 {
    match w {
        16 => {
            let fa = f16_bits_to_f32(a as u16) as f64;
            let fb = f16_bits_to_f32(b as u16) as f64;
            let fc = f16_bits_to_f32(c as u16) as f64;
            f32_to_f16_bits(fa.mul_add(fb, fc) as f32) as u128
        }
        32 => f32::from_bits(a as u32)
            .mul_add(f32::from_bits(b as u32), f32::from_bits(c as u32))
            .to_bits() as u128,
        64 => f64::from_bits(a as u64)
            .mul_add(f64::from_bits(b as u64), f64::from_bits(c as u64))
            .to_bits() as u128,
        128 => {
            let r = f128_bits_to_f64(a).mul_add(f128_bits_to_f64(b), f128_bits_to_f64(c));
            f64_to_f128_bits(r)
        }
        _ => 0,
    }
}

fn eval_fma(
    res_ty: TypeId,
    a: &InterpValue,
    b: &InterpValue,
    c: &InterpValue,
) -> Result<InterpValue, InterpError> {
    if matches!(a, InterpValue::Poison(_))
        || matches!(b, InterpValue::Poison(_))
        || matches!(c, InterpValue::Poison(_))
    {
        return Ok(InterpValue::Poison(res_ty));
    }
    if matches!(a, InterpValue::Undef(_))
        || matches!(b, InterpValue::Undef(_))
        || matches!(c, InterpValue::Undef(_))
    {
        return Err(InterpError::UndefUse);
    }
    match (a, b, c) {
        (
            InterpValue::Float { bits: av, width },
            InterpValue::Float { bits: bv, .. },
            InterpValue::Float { bits: cv, .. },
        ) => Ok(InterpValue::Float {
            bits: eval_scalar_fma(*av, *bv, *cv, *width),
            width: *width,
        }),
        (
            InterpValue::Vec {
                bytes: ab,
                width,
                lane,
            },
            InterpValue::Vec { bytes: bb, .. },
            InterpValue::Vec { bytes: cb, .. },
        ) => {
            let lanes = (width.bytes() / lane.bytes()) as usize;
            let lb = lane.bytes() as usize;
            let lw = lane.bits() as u8;
            let mut out = [0u8; 64];
            for i in 0..lanes {
                let av = read_le_lane_u64(&ab[i * lb..(i + 1) * lb]) as u128;
                let bv = read_le_lane_u64(&bb[i * lb..(i + 1) * lb]) as u128;
                let cv = read_le_lane_u64(&cb[i * lb..(i + 1) * lb]) as u128;
                let r = eval_scalar_fma(av, bv, cv, lw);
                out[i * lb..(i + 1) * lb].copy_from_slice(&r.to_le_bytes()[..lb]);
            }
            Ok(InterpValue::Vec {
                bytes: out,
                width: *width,
                lane: *lane,
            })
        }
        _ => Err(InterpError::InvalidRuntimeState(
            "bad fma operands".to_owned(),
        )),
    }
}

fn eval_fcmp_f64(pred: FCmpPred, a: f64, b: f64) -> bool {
    let uno = a.is_nan() || b.is_nan();
    match pred {
        FCmpPred::Oeq => !uno && a == b,
        FCmpPred::One => !uno && a != b,
        FCmpPred::Olt => !uno && a < b,
        FCmpPred::Ole => !uno && a <= b,
        FCmpPred::Ogt => !uno && a > b,
        FCmpPred::Oge => !uno && a >= b,
        FCmpPred::Ord => !uno,
        FCmpPred::Ueq => uno || a == b,
        FCmpPred::Une => uno || a != b,
        FCmpPred::Ult => uno || a < b,
        FCmpPred::Ule => uno || a <= b,
        FCmpPred::Ugt => uno || a > b,
        FCmpPred::Uge => uno || a >= b,
        FCmpPred::Uno => uno,
    }
}

fn eval_fcmp(
    pred: FCmpPred,
    res_ty: TypeId,
    a: &InterpValue,
    b: &InterpValue,
) -> Result<InterpValue, InterpError> {
    if matches!(a, InterpValue::Poison(_)) || matches!(b, InterpValue::Poison(_)) {
        return Ok(InterpValue::Poison(res_ty));
    }
    if matches!(a, InterpValue::Undef(_)) || matches!(b, InterpValue::Undef(_)) {
        return Err(InterpError::UndefUse);
    }
    match (a, b) {
        (InterpValue::Float { bits: av, width }, InterpValue::Float { bits: bv, .. }) => {
            let fa = float_bits_to_f64(*av, *width);
            let fb = float_bits_to_f64(*bv, *width);
            Ok(InterpValue::bool_val(eval_fcmp_f64(pred, fa, fb)))
        }
        (
            InterpValue::Vec {
                bytes: ab,
                width,
                lane,
            },
            InterpValue::Vec { bytes: bb, .. },
        ) => {
            let lanes = (width.bytes() / lane.bytes()) as usize;
            let lb = lane.bytes() as usize;
            let lw = lane.bits() as u8;
            let mut out = [0u8; 64];
            for i in 0..lanes {
                let fa = float_bits_to_f64(read_le_lane_u64(&ab[i * lb..(i + 1) * lb]) as u128, lw);
                let fb = float_bits_to_f64(read_le_lane_u64(&bb[i * lb..(i + 1) * lb]) as u128, lw);
                if eval_fcmp_f64(pred, fa, fb) {
                    for byte in &mut out[i * lb..(i + 1) * lb] {
                        *byte = 0xFF;
                    }
                }
            }
            Ok(InterpValue::Vec {
                bytes: out,
                width: *width,
                lane: lane.mask_lane(),
            })
        }
        _ => Err(InterpError::InvalidRuntimeState(
            "invalid fcmp operands".to_owned(),
        )),
    }
}

fn float_to_int(
    f: f64,
    dst_width: u8,
    signed: bool,
    saturating: bool,
) -> Result<u128, InterpError> {
    if f.is_nan() {
        return if saturating {
            Ok(0)
        } else {
            Err(InterpError::InvalidFloatToIntCast)
        };
    }
    let trunc = f.trunc();
    if signed {
        let min_f = -(2.0f64.powi((dst_width - 1) as i32));
        let max_excl = 2.0f64.powi((dst_width - 1) as i32);
        let min_i: i128 = if dst_width == 128 {
            i128::MIN
        } else {
            -(1i128 << (dst_width - 1))
        };
        let max_i: i128 = if dst_width == 128 {
            i128::MAX
        } else {
            (1i128 << (dst_width - 1)) - 1
        };
        if trunc < min_f {
            return if saturating {
                Ok((min_i as u128) & int_mask(dst_width))
            } else {
                Err(InterpError::InvalidFloatToIntCast)
            };
        }
        if trunc >= max_excl {
            return if saturating {
                Ok((max_i as u128) & int_mask(dst_width))
            } else {
                Err(InterpError::InvalidFloatToIntCast)
            };
        }
        Ok(((trunc as i128) as u128) & int_mask(dst_width))
    } else {
        let max_excl = 2.0f64.powi(dst_width as i32);
        let max_u = int_mask(dst_width);
        if trunc < 0.0 {
            return if saturating {
                Ok(0)
            } else {
                Err(InterpError::InvalidFloatToIntCast)
            };
        }
        if trunc >= max_excl {
            return if saturating {
                Ok(max_u)
            } else {
                Err(InterpError::InvalidFloatToIntCast)
            };
        }
        Ok((trunc as u128) & max_u)
    }
}

// ===========================================================================
// SIMD Reductions & Saturating Arithmetic
// ===========================================================================

fn eval_vec_reduce(
    op: Opcode,
    res_ty: TypeId,
    v: &InterpValue,
) -> Result<InterpValue, InterpError> {
    if matches!(v, InterpValue::Poison(_)) {
        return Ok(InterpValue::Poison(res_ty));
    }
    if matches!(v, InterpValue::Undef(_)) {
        return Err(InterpError::UndefUse);
    }
    let InterpValue::Vec { bytes, width, lane } = v else {
        return Err(InterpError::InvalidRuntimeState("expected vec".to_owned()));
    };
    let lanes = (width.bytes() / lane.bytes()) as usize;
    let lb = lane.bytes() as usize;
    let lw = lane.bits() as u8;

    if lane.is_float() {
        let mut acc = read_le_lane_u64(&bytes[0..lb]) as u128;
        let binop = match op {
            Opcode::VecReduceAdd => Opcode::FAdd,
            Opcode::VecReduceMin => Opcode::FMin,
            Opcode::VecReduceMax => Opcode::FMax,
            _ => {
                return Err(InterpError::InvalidRuntimeState(
                    "integer reduction on float vec".to_owned(),
                ));
            }
        };
        for i in 1..lanes {
            let cur = read_le_lane_u64(&bytes[i * lb..(i + 1) * lb]) as u128;
            acc = eval_scalar_float_binop(binop, acc, cur, lw);
        }
        Ok(InterpValue::Float {
            bits: acc,
            width: lw,
        })
    } else {
        let mask = int_mask(lw);
        let mut acc = read_le_lane_u64(&bytes[0..lb]) as u128;
        for i in 1..lanes {
            let cur = read_le_lane_u64(&bytes[i * lb..(i + 1) * lb]) as u128;
            acc = match op {
                Opcode::VecReduceAdd => acc.wrapping_add(cur) & mask,
                Opcode::VecReduceMin => {
                    if sign_extend(cur, lw) < sign_extend(acc, lw) {
                        cur
                    } else {
                        acc
                    }
                }
                Opcode::VecReduceMax => {
                    if sign_extend(cur, lw) > sign_extend(acc, lw) {
                        cur
                    } else {
                        acc
                    }
                }
                Opcode::VecReduceUMin => acc.min(cur),
                Opcode::VecReduceUMax => acc.max(cur),
                Opcode::VecReduceAnd => acc & cur,
                Opcode::VecReduceOr => acc | cur,
                Opcode::VecReduceXor => acc ^ cur,
                _ => acc,
            };
        }
        Ok(InterpValue::int(acc, lw))
    }
}

fn eval_vec_sat(
    op: Opcode,
    res_ty: TypeId,
    a: &InterpValue,
    b: &InterpValue,
) -> Result<InterpValue, InterpError> {
    if matches!(a, InterpValue::Poison(_)) || matches!(b, InterpValue::Poison(_)) {
        return Ok(InterpValue::Poison(res_ty));
    }
    if matches!(a, InterpValue::Undef(_)) || matches!(b, InterpValue::Undef(_)) {
        return Err(InterpError::UndefUse);
    }
    let (
        InterpValue::Vec {
            bytes: ab,
            width,
            lane,
        },
        InterpValue::Vec { bytes: bb, .. },
    ) = (a, b)
    else {
        return Err(InterpError::InvalidRuntimeState(
            "expected int vec".to_owned(),
        ));
    };
    let lanes = (width.bytes() / lane.bytes()) as usize;
    let lb = lane.bytes() as usize;
    let lw = lane.bits() as u8;
    let mut out = [0u8; 64];
    for i in 0..lanes {
        let av = read_le_lane_u64(&ab[i * lb..(i + 1) * lb]);
        let bv = read_le_lane_u64(&bb[i * lb..(i + 1) * lb]);
        let r: u64 = match (op, lw) {
            (Opcode::VecAddSatS, 8) => (av as i8).saturating_add(bv as i8) as u8 as u64,
            (Opcode::VecAddSatS, 16) => (av as i16).saturating_add(bv as i16) as u16 as u64,
            (Opcode::VecAddSatS, 32) => (av as i32).saturating_add(bv as i32) as u32 as u64,
            (Opcode::VecAddSatS, 64) => (av as i64).saturating_add(bv as i64) as u64,
            (Opcode::VecAddSatU, 8) => (av as u8).saturating_add(bv as u8) as u64,
            (Opcode::VecAddSatU, 16) => (av as u16).saturating_add(bv as u16) as u64,
            (Opcode::VecAddSatU, 32) => (av as u32).saturating_add(bv as u32) as u64,
            (Opcode::VecAddSatU, 64) => av.saturating_add(bv),
            (Opcode::VecSubSatS, 8) => (av as i8).saturating_sub(bv as i8) as u8 as u64,
            (Opcode::VecSubSatS, 16) => (av as i16).saturating_sub(bv as i16) as u16 as u64,
            (Opcode::VecSubSatS, 32) => (av as i32).saturating_sub(bv as i32) as u32 as u64,
            (Opcode::VecSubSatS, 64) => (av as i64).saturating_sub(bv as i64) as u64,
            (Opcode::VecSubSatU, 8) => (av as u8).saturating_sub(bv as u8) as u64,
            (Opcode::VecSubSatU, 16) => (av as u16).saturating_sub(bv as u16) as u64,
            (Opcode::VecSubSatU, 32) => (av as u32).saturating_sub(bv as u32) as u64,
            (Opcode::VecSubSatU, 64) => av.saturating_sub(bv),
            _ => 0,
        };
        out[i * lb..(i + 1) * lb].copy_from_slice(&r.to_le_bytes()[..lb]);
    }
    Ok(InterpValue::Vec {
        bytes: out,
        width: *width,
        lane: *lane,
    })
}

#[cfg(test)]
mod vec_sdot_i16_interp_tests {
    use super::{InterpConfig, InterpStatus, InterpValue, Interpreter};
    use crate::builder::ModuleBuilder;
    use crate::types::{LaneType, TypeId, VecWidth};
    use crate::verify::verify_module;
    use wz_target::{CallingConv, TargetSpec};

    fn pack_i16_lanes<const N: usize>(lanes: &[i16]) -> [u8; N] {
        let mut out = [0u8; N];
        for (i, &v) in lanes.iter().enumerate() {
            out[2 * i..2 * i + 2].copy_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn pack_i32_lanes<const N: usize>(lanes: &[i32]) -> [u8; N] {
        let mut out = [0u8; N];
        for (i, &v) in lanes.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn unpack_i32_lanes(val: &InterpValue, expected_width: VecWidth) -> Vec<i32> {
        let InterpValue::Vec { bytes, width, lane } = *val else {
            panic!("expected InterpValue::Vec, got {val:?}");
        };
        assert_eq!(width, expected_width);
        assert_eq!(lane, LaneType::I32);
        let n = (width.bytes() / 4) as usize;
        (0..n)
            .map(|k| {
                i32::from_le_bytes([
                    bytes[4 * k],
                    bytes[4 * k + 1],
                    bytes[4 * k + 2],
                    bytes[4 * k + 3],
                ])
            })
            .collect()
    }

    #[test]
    fn vec_sdot_i16_v128_2op_3op_and_min_overflow_wrap() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "test_sdot_i16_v128",
            vec![],
            vec![TypeId::V128_I32, TypeId::V128_I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);

            // Lane pairs:
            //   0: (-32768, -32768) · (-32768, -32768) = (1<<30).wrapping_add(1<<30) == i32::MIN
            //   1: (32767, -32768) · (32767, 1) = 1_073_676_289 - 32768 = 1_073_643_521
            //   2: (-100, 250) · (30, -40) = -3000 - 10000 = -13000
            //   3: (0, 1234) · (999, -2) = -2468
            let a_bytes = pack_i16_lanes::<16>(&[
                i16::MIN,
                i16::MIN,
                i16::MAX,
                i16::MIN,
                -100,
                250,
                0,
                1234,
            ]);
            let b_bytes = pack_i16_lanes::<16>(&[
                i16::MIN,
                i16::MIN,
                i16::MAX,
                1,
                30,
                -40,
                999,
                -2,
            ]);
            let acc_bytes = pack_i32_lanes::<16>(&[5, -1, 13_000, i32::MIN]);
            let va = fb.const_vec(TypeId::V128_I16, &a_bytes);
            let vb = fb.const_vec(TypeId::V128_I16, &b_bytes);
            let vacc = fb.const_vec(TypeId::V128_I32, &acc_bytes);

            let d2 = fb.vec_sdot(None, va, vb);
            let d3 = fb.vec_sdot(Some(vacc), va, vb);
            fb.ret(&[d2, d3]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).expect("module must verify");

        let mut interp = Interpreter::new(&module, InterpConfig::default());
        let outcome = interp.run(fid, &[]).expect("interp must succeed");
        let InterpStatus::Returned(rets) = outcome.status else {
            panic!("expected Returned, got {:?}", outcome.status);
        };
        assert_eq!(rets.len(), 2);

        let expected_2op = vec![i32::MIN, 1_073_643_521, -13_000, -2_468];
        let expected_3op = vec![
            i32::MIN.wrapping_add(5),
            1_073_643_520,
            0,
            i32::MIN.wrapping_add(-2_468),
        ];
        assert_eq!(unpack_i32_lanes(&rets[0], VecWidth::V128), expected_2op);
        assert_eq!(unpack_i32_lanes(&rets[1], VecWidth::V128), expected_3op);
    }

    #[test]
    fn vec_sdot_i16_v256_2op_and_3op() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "test_sdot_i16_v256",
            vec![],
            vec![TypeId::V256_I32, TypeId::V256_I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);

            let a_lanes: [i16; 16] = [
                1, 2, -3, 4, 5, -6, 7, 8, -9, -10, 11, 12, i16::MIN, i16::MIN, 300, -400,
            ];
            let b_lanes: [i16; 16] = [
                10, 20, 30, 40, -50, -60, 70, -80, 90, -100, 110, 120, i16::MIN, i16::MIN, -5, 6,
            ];
            let acc_lanes: [i32; 8] = [100, 200, 300, 400, -500, -600, 1, 10_000];
            let va = fb.const_vec(TypeId::V256_I16, &pack_i16_lanes::<32>(&a_lanes));
            let vb = fb.const_vec(TypeId::V256_I16, &pack_i16_lanes::<32>(&b_lanes));
            let vacc = fb.const_vec(TypeId::V256_I32, &pack_i32_lanes::<32>(&acc_lanes));

            let d2 = fb.vec_sdot(None, va, vb);
            let d3 = fb.vec_sdot(Some(vacc), va, vb);
            fb.ret(&[d2, d3]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).expect("module must verify");

        let mut interp = Interpreter::new(&module, InterpConfig::default());
        let outcome = interp.run(fid, &[]).expect("interp must succeed");
        let InterpStatus::Returned(rets) = outcome.status else {
            panic!("expected Returned, got {:?}", outcome.status);
        };
        assert_eq!(rets.len(), 2);

        let expected_2op = vec![
            50,       // 1*10 + 2*20
            70,       // -90 + 160
            110,      // -250 + 360
            -150,     // 490 - 640
            190,      // -810 + 1000
            2_650,    // 1210 + 1440
            i32::MIN, // (-32768)^2 + (-32768)^2 wraps to i32::MIN
            -3_900,   // -1500 - 2400
        ];
        let expected_3op = vec![
            150,
            270,
            410,
            250,
            -310,
            2_050,
            i32::MIN.wrapping_add(1),
            6_100,
        ];
        assert_eq!(unpack_i32_lanes(&rets[0], VecWidth::V256), expected_2op);
        assert_eq!(unpack_i32_lanes(&rets[1], VecWidth::V256), expected_3op);
    }
}
