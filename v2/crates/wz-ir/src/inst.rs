//! Compact 16-byte [`Inst`] records, 8-byte [`ValueMeta`] descriptors,
//! opcodes, flags, predicates, and side-pool auxiliary payloads.

use core::fmt;

use wz_target::CallingConv;

use crate::ids::{BlockId, DataId, FuncId, InstId, ValueId};
use crate::types::TypeId;

/// Complete `wz-ir` instruction opcode set (`u16` tag).
#[repr(u16)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Opcode {
    // --- Constants, SSA & Multi-Value (1..=9) ---
    /// Integer constant (`ops_start` indexes `aux_consts` -> `ConstData::Int`).
    ConstInt = 1,
    /// IEEE-754 float constant (`ops_start` indexes `aux_consts` -> `ConstData::Float`).
    ConstFloat = 2,
    /// Zero-initialized constant of any non-void, non-token type.
    ConstZero = 3,
    /// Undef value of any non-void, non-token type.
    ConstUndef = 4,
    /// Poison value of any non-void, non-token type.
    ConstPoison = 5,
    /// Fixed-width SIMD vector constant (`ops_start` indexes `aux_consts` -> `ConstData::Vec`).
    ConstVec = 6,
    /// Explicit block-header SSA merge node (`[(pred_bb, val), ...]` in operand pool).
    Phi = 7,
    /// Extracts lane `0` or `1` (`aux`) from a pair value (`(T0, T1)`).
    ExtractResult = 8,

    // --- CFG Terminators (10..=19) ---
    /// Unconditional branch `Jump(target_bb)`.
    Jump = 10,
    /// Conditional branch `Branch(cond: I1, then_bb, else_bb)`.
    Branch = 11,
    /// Multi-way switch `Switch(scrutinee: Int, default_bb)` + `aux_switches[aux]`.
    Switch = 12,
    /// Function return `Return(vals...)`.
    Return = 13,
    /// Static UB terminator.
    Unreachable = 14,
    /// Deterministic runtime trap (`aux = TrapCode`).
    Trap = 15,

    // --- Calls (20..=24) ---
    /// Direct function call (`aux_calls[aux]`, args in operand pool).
    Call = 20,
    /// Indirect call through function pointer (`aux_calls[aux]`, `[callee_ptr, args...]`).
    IndirectCall = 21,
    /// Guaranteed tail call terminator (`aux_calls[aux]`, direct or indirect).
    TailCall = 22,

    // --- Structured Exception Handling: Itanium & Windows MSVC SEH (25..=34) ---
    /// Unwinding call terminator (`aux_calls[aux]`, `[normal_bb, unwind_bb, (callee_ptr?,) args...]`).
    Invoke = 25,
    /// Itanium unwind landing pad (`aux_eh[aux] = EhAux::LandingPad`).
    LandingPad = 26,
    /// Itanium unwind resume terminator (`[exn_val]`).
    Resume = 27,
    /// Windows MSVC SEH catch-switch terminator (`aux_eh[aux] = EhAux::CatchSwitch`, result = `Token`).
    CatchSwitch = 28,
    /// Windows MSVC SEH catch funclet entry (`[switch_token, args...]`, result = `Token`).
    CatchPad = 29,
    /// Windows MSVC SEH cleanup funclet entry (`[(parent_pad?,) args...]`, result = `Token`).
    CleanupPad = 30,
    /// Windows MSVC SEH catch funclet normal return terminator (`[pad_token, target_bb]`).
    CatchRet = 31,
    /// Windows MSVC SEH cleanup funclet unwind return terminator (`[pad_token (, unwind_dest)?]`).
    CleanupRet = 32,

    // --- Integer Arithmetic (40..=59) ---
    /// Integer addition (scalar or vector; flags: Wrap / NSW / NUW).
    Add = 40,
    /// Integer subtraction (scalar or vector; flags: Wrap / NSW / NUW).
    Sub = 41,
    /// Integer multiplication (scalar or vector; flags: Wrap / NSW / NUW).
    Mul = 42,
    /// Integer two's-complement negation (scalar or vector; flags: Wrap / NSW).
    Neg = 43,
    /// Signed integer division (scalar or vector).
    SDiv = 44,
    /// Unsigned integer division (scalar or vector).
    UDiv = 45,
    /// Signed integer remainder (scalar or vector).
    SRem = 46,
    /// Unsigned integer remainder (scalar or vector).
    URem = 47,
    /// Checked addition returning `(sum, overflowed: i1)` (`InstFlags::SIGNED` for signed).
    AddOverflow = 48,
    /// Checked subtraction returning `(diff, overflowed: i1)` (`InstFlags::SIGNED` for signed).
    SubOverflow = 49,
    /// Checked multiplication returning `(prod, overflowed: i1)` (`InstFlags::SIGNED` for signed).
    MulOverflow = 50,
    /// Unsigned add-with-carry `(a, b, carry_in: i1) -> (sum, carry_out: i1)`.
    AddCarry = 51,
    /// Unsigned sub-with-borrow `(a, b, borrow_in: i1) -> (diff, borrow_out: i1)`.
    SubBorrow = 52,

    // --- Bitwise & Bit-Manipulation (60..=79) ---
    /// Bitwise AND (scalar or vector).
    And = 60,
    /// Bitwise OR (scalar or vector).
    Or = 61,
    /// Bitwise XOR (scalar or vector).
    Xor = 62,
    /// Bitwise NOT (scalar or vector).
    Not = 63,
    /// Shift left (scalar or vector).
    Shl = 64,
    /// Logical shift right (scalar or vector).
    LShr = 65,
    /// Arithmetic shift right (scalar or vector).
    AShr = 66,
    /// Rotate left (scalar or vector).
    Rotl = 67,
    /// Rotate right (scalar or vector).
    Rotr = 68,
    /// Count leading zeros (scalar or vector).
    Clz = 69,
    /// Count trailing zeros (scalar or vector).
    Ctz = 70,
    /// Population count (scalar or vector).
    Popcnt = 71,
    /// Byte swap (integer width >= 16 or int-vec lane >= 16).
    Bswap = 72,
    /// Bit reversal (scalar or vector).
    BitRev = 73,

    // --- Comparisons, Selection & Conversions (80..=94) ---
    /// Integer/pointer comparison (`aux = ICmpPred`; scalar -> `I1`, vector -> mask vector).
    ICmp = 80,
    /// Scalar conditional select `Select(cond: I1, true_val, false_val)`.
    Select = 81,
    /// Integer truncation to narrower integer type.
    Trunc = 82,
    /// Integer zero-extension to wider integer type.
    ZExt = 83,
    /// Integer sign-extension to wider integer type.
    SExt = 84,
    /// Pointer-to-integer conversion.
    PtrToInt = 85,
    /// Integer-to-pointer conversion.
    IntToPtr = 86,
    /// Bit-preserving reinterpret cast between equal-bit-width types.
    Bitcast = 87,

    // --- IEEE-754 Floating-Point (95..=124) ---
    /// Floating-point addition (scalar or vector).
    FAdd = 95,
    /// Floating-point subtraction (scalar or vector).
    FSub = 96,
    /// Floating-point multiplication (scalar or vector).
    FMul = 97,
    /// Floating-point division (scalar or vector).
    FDiv = 98,
    /// Floating-point remainder (scalar or vector).
    FRem = 99,
    /// Floating-point negation (scalar or vector).
    FNeg = 100,
    /// Floating-point absolute value (scalar or vector).
    FAbs = 101,
    /// Floating-point square root (scalar or vector).
    FSqrt = 102,
    /// IEEE-754 minNum (scalar or vector).
    FMin = 103,
    /// IEEE-754 maxNum (scalar or vector).
    FMax = 104,
    /// Ceiling (scalar or vector).
    FCeil = 105,
    /// Floor (scalar or vector).
    FFloor = 106,
    /// Truncate toward zero (scalar or vector).
    FTrunc = 107,
    /// Round ties away from zero (scalar or vector).
    FRound = 108,
    /// Copy sign `FCopySign(mag, sign)` (scalar or vector).
    FCopySign = 109,
    /// Single-rounding fused multiply-add `(a * b) + c` (scalar or vector).
    Fma = 110,
    /// IEEE-754 floating-point comparison (`aux = FCmpPred`; scalar -> `I1`, vector -> mask vector).
    FCmp = 111,
    /// Float truncation to narrower float type.
    FPTrunc = 112,
    /// Float extension to wider float type.
    FPExt = 113,
    /// Signed integer to float conversion.
    SIToFP = 114,
    /// Unsigned integer to float conversion.
    UIToFP = 115,
    /// Float to signed integer truncating conversion.
    FPToSI = 116,
    /// Float to unsigned integer truncating conversion.
    FPToUI = 117,
    /// Float to signed integer saturating conversion (NaN -> 0, clamps to `[MIN, MAX]`).
    FPToSISat = 118,
    /// Float to unsigned integer saturating conversion (NaN -> 0, clamps to `[0, MAX]`).
    FPToUISat = 119,

    // --- Memory, Stack Lifetimes & Atomics (130..=149) ---
    /// Address of stack slot (`[slot_id] -> Ptr`).
    AddrOfSlot = 130,
    /// Address of static data object or function (`[id] -> Ptr`; `InstFlags::GLOBAL_IS_FUNC` selects `FuncId`).
    AddrOfGlobal = 131,
    /// Pointer byte-offset arithmetic (`[base: Ptr, byte_offset: I32|I64] -> Ptr`).
    PtrOffset = 132,
    /// Typed memory load (`[ptr, align] -> T`; flags: `VOLATILE`, `NONTEMPORAL`).
    Load = 133,
    /// Typed memory store (`[ptr, val, align]`; flags: `VOLATILE`, `NONTEMPORAL`).
    Store = 134,
    /// Non-overlapping bulk copy (`[dst, src, len: I64, align]`; flag: `VOLATILE`).
    Memcpy = 135,
    /// Overlap-safe bulk copy (`[dst, src, len: I64, align]`; flag: `VOLATILE`).
    Memmove = 136,
    /// Bulk byte fill (`[dst, byte: I8, len: I64, align]`; flag: `VOLATILE`).
    Memset = 137,
    /// Marks stack slot live and resets bytes to uninitialized (`[slot_id]`).
    LifetimeStart = 138,
    /// Marks stack slot dead (`[slot_id]`).
    LifetimeEnd = 139,
    /// Atomic load (`[ptr, align] -> T`, `aux = AtomicOrder`).
    AtomicLoad = 140,
    /// Atomic store (`[ptr, val, align]`, `aux = AtomicOrder`).
    AtomicStore = 141,
    /// Atomic read-modify-write (`[ptr, val, align] -> T`, `aux = AtomicRmwOp`, order in `flags`).
    AtomicRmw = 142,
    /// Atomic compare-exchange (`[ptr, expected, desired, align] -> (T, I1)`, `aux = succ | (fail << 8)`, flag: `WEAK`).
    AtomicCmpXchg = 143,
    /// Memory fence (`aux = AtomicOrder`, flag: `SINGLE_THREAD`).
    Fence = 144,
    /// Non-trapping cache prefetch hint (`[ptr]`, `aux = rw | (locality << 1)` where
    /// `rw = 0` read / `1` write and `locality in 0..=3`; no result).
    Prefetch = 145,
    /// Query linear memory size in pages (`aux = mem_idx`; result `I32`).
    MemSize = 146,
    /// Grow linear memory by `delta` pages (`[delta: I32]`, `aux = mem_idx`; result `I32`).
    MemGrow = 147,
    /// Wait on atomic address (`[ptr: PTR, expected: I32|I64, timeout: I64, align]`; result `I32`).
    AtomicWait = 148,
    /// Wake waiters on atomic address (`[ptr: PTR, count: I32, align]`; result `I32`).
    AtomicNotify = 149,

    // --- Native Wide SIMD (V128, V256, V512) (160..=189) ---
    /// Broadcast scalar to all vector lanes (`[scalar] -> Vec`).
    VecSplat = 160,
    /// Extract scalar lane `aux` (`[vec] -> scalar`).
    VecExtractLane = 161,
    /// Insert scalar into lane `aux` (`[vec, scalar] -> Vec`).
    VecInsertLane = 162,
    /// Constant lane shuffle (`[a, b] -> Vec`, `aux_shuffles[aux]`).
    VecShuffle = 163,
    /// Runtime index swizzle (`[table, indices] -> Vec`; OOB index yields 0).
    VecSwizzle = 164,
    /// Horizontal sum reduction (`[vec] -> scalar`).
    VecReduceAdd = 165,
    /// Horizontal signed-int / IEEE-float minimum reduction (`[vec] -> scalar`).
    VecReduceMin = 166,
    /// Horizontal signed-int / IEEE-float maximum reduction (`[vec] -> scalar`).
    VecReduceMax = 167,
    /// Horizontal unsigned-int minimum reduction (`[vec] -> scalar`).
    VecReduceUMin = 168,
    /// Horizontal unsigned-int maximum reduction (`[vec] -> scalar`).
    VecReduceUMax = 169,
    /// Horizontal bitwise AND reduction (`[vec] -> scalar`).
    VecReduceAnd = 170,
    /// Horizontal bitwise OR reduction (`[vec] -> scalar`).
    VecReduceOr = 171,
    /// Horizontal bitwise XOR reduction (`[vec] -> scalar`).
    VecReduceXor = 172,
    /// Per-lane population count (`[vec] -> vec`).
    VecPopcnt = 173,
    /// Signed saturating vector add (`[a, b] -> Vec`).
    VecAddSatS = 174,
    /// Unsigned saturating vector add (`[a, b] -> Vec`).
    VecAddSatU = 175,
    /// Signed saturating vector sub (`[a, b] -> Vec`).
    VecSubSatS = 176,
    /// Unsigned saturating vector sub (`[a, b] -> Vec`).
    VecSubSatU = 177,
    /// Signed 4-way `i8*i8 -> i32` dot product (`[acc, a, b]` or `[a, b]` -> `V*(I32)`).
    VecSDot = 178,
    /// Unsigned 4-way `u8*u8 -> i32` dot product (`[acc, a, b]` or `[a, b]` -> `V*(I32)`).
    VecUDot = 179,
    /// Extract MSB of each lane into scalar integer bitmask (`[vec] -> I16|I32|I64`).
    VecMovemask = 180,
    /// Per-bit or MSB-lane vector select (`[mask, true_vec, false_vec] -> Vec`; flag: `MSB_SELECT`).
    VecSelect = 181,
    /// Predicated vector load (`[ptr, mask, passthru, align] -> Vec`).
    VecMaskedLoad = 182,
    /// Predicated vector store (`[ptr, mask, val, align]`).
    VecMaskedStore = 183,
    /// Horizontal unsigned 8-byte-group sum of `u8` lanes into `u64` lanes
    /// (`[acc, x]` or `[x]` -> `V*(I64)`, matching x86 `psadbw(x, 0) + paddq`).
    VecSadZero = 184,
    /// WebAssembly SIMD / Relaxed SIMD operation (`aux = WasmSimdOp`).
    WasmSimd = 185,
    /// AArch64 Scalable Vector Extension operation (`aux_sve[aux]`).
    SveOp = 186,
    /// Initialize C variadic argument list (`[va_list_ptr: PTR]`; always void).
    VaStart = 187,

    // --- Inline Assembly (190..=191) ---
    /// Target inline assembly (`aux_asm[aux]`).
    InlineAsm = 190,
    /// Branching inline assembly terminator (`aux_asm[aux]`, `[fallthrough_or_INVALID, labels...]`).
    InlineAsmBr = 191,
}

impl Opcode {
    /// Decodes an [`Opcode`] from its `u16` wire discriminant without panicking.
    pub const fn from_u16(raw: u16) -> Option<Self> {
        if raw == Self::VecSadZero as u16 {
            return Some(Self::VecSadZero);
        }
        match raw {
            1 => Some(Self::ConstInt),
            2 => Some(Self::ConstFloat),
            3 => Some(Self::ConstZero),
            4 => Some(Self::ConstUndef),
            5 => Some(Self::ConstPoison),
            6 => Some(Self::ConstVec),
            7 => Some(Self::Phi),
            8 => Some(Self::ExtractResult),

            10 => Some(Self::Jump),
            11 => Some(Self::Branch),
            12 => Some(Self::Switch),
            13 => Some(Self::Return),
            14 => Some(Self::Unreachable),
            15 => Some(Self::Trap),

            20 => Some(Self::Call),
            21 => Some(Self::IndirectCall),
            22 => Some(Self::TailCall),

            25 => Some(Self::Invoke),
            26 => Some(Self::LandingPad),
            27 => Some(Self::Resume),
            28 => Some(Self::CatchSwitch),
            29 => Some(Self::CatchPad),
            30 => Some(Self::CleanupPad),
            31 => Some(Self::CatchRet),
            32 => Some(Self::CleanupRet),

            40 => Some(Self::Add),
            41 => Some(Self::Sub),
            42 => Some(Self::Mul),
            43 => Some(Self::Neg),
            44 => Some(Self::SDiv),
            45 => Some(Self::UDiv),
            46 => Some(Self::SRem),
            47 => Some(Self::URem),
            48 => Some(Self::AddOverflow),
            49 => Some(Self::SubOverflow),
            50 => Some(Self::MulOverflow),
            51 => Some(Self::AddCarry),
            52 => Some(Self::SubBorrow),

            60 => Some(Self::And),
            61 => Some(Self::Or),
            62 => Some(Self::Xor),
            63 => Some(Self::Not),
            64 => Some(Self::Shl),
            65 => Some(Self::LShr),
            66 => Some(Self::AShr),
            67 => Some(Self::Rotl),
            68 => Some(Self::Rotr),
            69 => Some(Self::Clz),
            70 => Some(Self::Ctz),
            71 => Some(Self::Popcnt),
            72 => Some(Self::Bswap),
            73 => Some(Self::BitRev),

            80 => Some(Self::ICmp),
            81 => Some(Self::Select),
            82 => Some(Self::Trunc),
            83 => Some(Self::ZExt),
            84 => Some(Self::SExt),
            85 => Some(Self::PtrToInt),
            86 => Some(Self::IntToPtr),
            87 => Some(Self::Bitcast),

            95 => Some(Self::FAdd),
            96 => Some(Self::FSub),
            97 => Some(Self::FMul),
            98 => Some(Self::FDiv),
            99 => Some(Self::FRem),
            100 => Some(Self::FNeg),
            101 => Some(Self::FAbs),
            102 => Some(Self::FSqrt),
            103 => Some(Self::FMin),
            104 => Some(Self::FMax),
            105 => Some(Self::FCeil),
            106 => Some(Self::FFloor),
            107 => Some(Self::FTrunc),
            108 => Some(Self::FRound),
            109 => Some(Self::FCopySign),
            110 => Some(Self::Fma),
            111 => Some(Self::FCmp),
            112 => Some(Self::FPTrunc),
            113 => Some(Self::FPExt),
            114 => Some(Self::SIToFP),
            115 => Some(Self::UIToFP),
            116 => Some(Self::FPToSI),
            117 => Some(Self::FPToUI),
            118 => Some(Self::FPToSISat),
            119 => Some(Self::FPToUISat),

            130 => Some(Self::AddrOfSlot),
            131 => Some(Self::AddrOfGlobal),
            132 => Some(Self::PtrOffset),
            133 => Some(Self::Load),
            134 => Some(Self::Store),
            135 => Some(Self::Memcpy),
            136 => Some(Self::Memmove),
            137 => Some(Self::Memset),
            138 => Some(Self::LifetimeStart),
            139 => Some(Self::LifetimeEnd),
            140 => Some(Self::AtomicLoad),
            141 => Some(Self::AtomicStore),
            142 => Some(Self::AtomicRmw),
            143 => Some(Self::AtomicCmpXchg),
            144 => Some(Self::Fence),
            145 => Some(Self::Prefetch),
            146 => Some(Self::MemSize),
            147 => Some(Self::MemGrow),
            148 => Some(Self::AtomicWait),
            149 => Some(Self::AtomicNotify),

            160 => Some(Self::VecSplat),
            161 => Some(Self::VecExtractLane),
            162 => Some(Self::VecInsertLane),
            163 => Some(Self::VecShuffle),
            164 => Some(Self::VecSwizzle),
            165 => Some(Self::VecReduceAdd),
            166 => Some(Self::VecReduceMin),
            167 => Some(Self::VecReduceMax),
            168 => Some(Self::VecReduceUMin),
            169 => Some(Self::VecReduceUMax),
            170 => Some(Self::VecReduceAnd),
            171 => Some(Self::VecReduceOr),
            172 => Some(Self::VecReduceXor),
            173 => Some(Self::VecPopcnt),
            174 => Some(Self::VecAddSatS),
            175 => Some(Self::VecAddSatU),
            176 => Some(Self::VecSubSatS),
            177 => Some(Self::VecSubSatU),
            178 => Some(Self::VecSDot),
            179 => Some(Self::VecUDot),
            180 => Some(Self::VecMovemask),
            181 => Some(Self::VecSelect),
            182 => Some(Self::VecMaskedLoad),
            183 => Some(Self::VecMaskedStore),
            185 => Some(Self::WasmSimd),
            186 => Some(Self::SveOp),
            187 => Some(Self::VaStart),

            190 => Some(Self::InlineAsm),
            191 => Some(Self::InlineAsmBr),
            _ => None,
        }
    }

    /// Returns `true` if this opcode terminates a basic block.
    #[inline]
    pub const fn is_terminator(self) -> bool {
        matches!(
            self,
            Self::Jump
                | Self::Branch
                | Self::Switch
                | Self::Return
                | Self::Unreachable
                | Self::Trap
                | Self::TailCall
                | Self::Invoke
                | Self::Resume
                | Self::CatchSwitch
                | Self::CatchRet
                | Self::CleanupRet
                | Self::InlineAsmBr
        )
    }

    /// Returns `true` if this opcode is an exception-handling pad entry.
    #[inline]
    pub const fn is_eh_pad(self) -> bool {
        matches!(
            self,
            Self::LandingPad | Self::CatchSwitch | Self::CatchPad | Self::CleanupPad
        )
    }

    /// Returns `true` if this opcode MUST never define an SSA result (`result == ValueId::INVALID`).
    #[inline]
    pub const fn is_always_void(self) -> bool {
        matches!(
            self,
            Self::Jump
                | Self::Branch
                | Self::Switch
                | Self::Return
                | Self::Unreachable
                | Self::Trap
                | Self::TailCall
                | Self::Resume
                | Self::CatchRet
                | Self::CleanupRet
                | Self::Store
                | Self::Memcpy
                | Self::Memmove
                | Self::Memset
                | Self::LifetimeStart
                | Self::LifetimeEnd
                | Self::AtomicStore
                | Self::Fence
                | Self::Prefetch
                | Self::VecMaskedStore
                | Self::VaStart
        )
    }

    /// Returns `true` if this opcode may optionally produce either `Void` or a value.
    #[inline]
    pub const fn has_optional_result(self) -> bool {
        matches!(
            self,
            Self::Call
                | Self::IndirectCall
                | Self::Invoke
                | Self::InlineAsm
                | Self::InlineAsmBr
                | Self::SveOp
        )
    }

    /// Returns `true` if this opcode accepts floating-point fast-math flags (`InstFlags::FM_*`).
    #[inline]
    pub const fn supports_fast_math(self) -> bool {
        matches!(
            self,
            Self::FAdd
                | Self::FSub
                | Self::FMul
                | Self::FDiv
                | Self::FRem
                | Self::FNeg
                | Self::FAbs
                | Self::FSqrt
                | Self::FMin
                | Self::FMax
                | Self::FCeil
                | Self::FFloor
                | Self::FTrunc
                | Self::FRound
                | Self::FCopySign
                | Self::Fma
                | Self::FCmp
        )
    }

    /// Returns the canonical lowercase mnemonic string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ConstInt => "const",
            Self::ConstFloat => "const_float",
            Self::ConstZero => "const_zero",
            Self::ConstUndef => "undef",
            Self::ConstPoison => "poison",
            Self::ConstVec => "const_vec",
            Self::Phi => "phi",
            Self::ExtractResult => "extract_result",
            Self::Jump => "jmp",
            Self::Branch => "br",
            Self::Switch => "switch",
            Self::Return => "ret",
            Self::Unreachable => "unreachable",
            Self::Trap => "trap",
            Self::Call => "call",
            Self::IndirectCall => "indirect_call",
            Self::TailCall => "tail_call",
            Self::Invoke => "invoke",
            Self::LandingPad => "landingpad",
            Self::Resume => "resume",
            Self::CatchSwitch => "catchswitch",
            Self::CatchPad => "catchpad",
            Self::CleanupPad => "cleanuppad",
            Self::CatchRet => "catchret",
            Self::CleanupRet => "cleanupret",
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Neg => "neg",
            Self::SDiv => "sdiv",
            Self::UDiv => "udiv",
            Self::SRem => "srem",
            Self::URem => "urem",
            Self::AddOverflow => "add_overflow",
            Self::SubOverflow => "sub_overflow",
            Self::MulOverflow => "mul_overflow",
            Self::AddCarry => "add_carry",
            Self::SubBorrow => "sub_borrow",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Not => "not",
            Self::Shl => "shl",
            Self::LShr => "lshr",
            Self::AShr => "ashr",
            Self::Rotl => "rotl",
            Self::Rotr => "rotr",
            Self::Clz => "clz",
            Self::Ctz => "ctz",
            Self::Popcnt => "popcnt",
            Self::Bswap => "bswap",
            Self::BitRev => "bitrev",
            Self::ICmp => "icmp",
            Self::Select => "select",
            Self::Trunc => "trunc",
            Self::ZExt => "zext",
            Self::SExt => "sext",
            Self::PtrToInt => "ptrtoint",
            Self::IntToPtr => "inttoptr",
            Self::Bitcast => "bitcast",
            Self::FAdd => "fadd",
            Self::FSub => "fsub",
            Self::FMul => "fmul",
            Self::FDiv => "fdiv",
            Self::FRem => "frem",
            Self::FNeg => "fneg",
            Self::FAbs => "fabs",
            Self::FSqrt => "fsqrt",
            Self::FMin => "fmin",
            Self::FMax => "fmax",
            Self::FCeil => "fceil",
            Self::FFloor => "ffloor",
            Self::FTrunc => "ftrunc",
            Self::FRound => "fround",
            Self::FCopySign => "fcopysign",
            Self::Fma => "fma",
            Self::FCmp => "fcmp",
            Self::FPTrunc => "fptrunc",
            Self::FPExt => "fpext",
            Self::SIToFP => "sitofp",
            Self::UIToFP => "uitofp",
            Self::FPToSI => "fptosi",
            Self::FPToUI => "fptoui",
            Self::FPToSISat => "fptosi_sat",
            Self::FPToUISat => "fptoui_sat",
            Self::AddrOfSlot => "slot_addr",
            Self::AddrOfGlobal => "global_addr",
            Self::PtrOffset => "ptr_offset",
            Self::Load => "load",
            Self::Store => "store",
            Self::Memcpy => "memcpy",
            Self::Memmove => "memmove",
            Self::Memset => "memset",
            Self::LifetimeStart => "lifetime_start",
            Self::LifetimeEnd => "lifetime_end",
            Self::AtomicLoad => "atomic_load",
            Self::AtomicStore => "atomic_store",
            Self::AtomicRmw => "atomic_rmw",
            Self::AtomicCmpXchg => "atomic_cmpxchg",
            Self::Fence => "fence",
            Self::Prefetch => "prefetch",
            Self::MemSize => "mem_size",
            Self::MemGrow => "mem_grow",
            Self::AtomicWait => "atomic_wait",
            Self::AtomicNotify => "atomic_notify",
            Self::VecSplat => "vec_splat",
            Self::VecExtractLane => "vec_extract",
            Self::VecInsertLane => "vec_insert",
            Self::VecShuffle => "vec_shuffle",
            Self::VecSwizzle => "vec_swizzle",
            Self::VecReduceAdd => "vec_reduce_add",
            Self::VecReduceMin => "vec_reduce_min",
            Self::VecReduceMax => "vec_reduce_max",
            Self::VecReduceUMin => "vec_reduce_umin",
            Self::VecReduceUMax => "vec_reduce_umax",
            Self::VecReduceAnd => "vec_reduce_and",
            Self::VecReduceOr => "vec_reduce_or",
            Self::VecReduceXor => "vec_reduce_xor",
            Self::VecPopcnt => "vec_popcnt",
            Self::VecAddSatS => "vec_add_sats",
            Self::VecAddSatU => "vec_add_satu",
            Self::VecSubSatS => "vec_sub_sats",
            Self::VecSubSatU => "vec_sub_satu",
            Self::VecSDot => "vec_sdot",
            Self::VecUDot => "vec_udot",
            Self::VecMovemask => "vec_movemask",
            Self::VecSelect => "vec_select",
            Self::VecMaskedLoad => "vec_masked_load",
            Self::VecMaskedStore => "vec_masked_store",
            Self::VecSadZero => "vec_sad_zero",
            Self::WasmSimd => "wasm_simd",
            Self::SveOp => "sve_op",
            Self::VaStart => "va_start",
            Self::InlineAsm => "inline_asm",
            Self::InlineAsmBr => "inline_asm_br",
        }
    }
}

impl fmt::Display for Opcode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Compact 16-bit instruction modifier flags.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct InstFlags(pub u16);

impl InstFlags {
    /// No flags set (default wrapping arithmetic, non-volatile memory, strict IEEE-754).
    pub const NONE: Self = Self(0);

    // Integer overflow / exact flags
    /// No signed wrap (`Add`, `Sub`, `Mul`, `Neg`, `Shl`).
    pub const NSW: Self = Self(1 << 0);
    /// No unsigned wrap (`Add`, `Sub`, `Mul`, `Shl`).
    pub const NUW: Self = Self(1 << 1);
    /// Exact division or shift (`SDiv`, `UDiv`, `LShr`, `AShr`).
    pub const EXACT: Self = Self(1 << 2);
    /// Signed overflow check (`AddOverflow`, `SubOverflow`, `MulOverflow`).
    pub const SIGNED: Self = Self(1 << 3);

    // Memory flags
    /// Volatile memory access (`Load`, `Store`, `Memcpy`, `Memmove`, `Memset`).
    pub const VOLATILE: Self = Self(1 << 0);
    /// Non-temporal memory access hint (`Load`, `Store`).
    pub const NONTEMPORAL: Self = Self(1 << 1);

    // Atomic / Fence flags
    /// Single-thread / signal fence (`Fence`).
    pub const SINGLE_THREAD: Self = Self(1 << 0);
    /// Weak compare-exchange (`AtomicCmpXchg`).
    pub const WEAK: Self = Self(1 << 1);

    // Addressing / EH / Call flags
    /// `AddrOfGlobal` references a `FuncId` instead of a `DataId`.
    pub const GLOBAL_IS_FUNC: Self = Self(1 << 0);
    /// `CleanupPad` carries a leading `parent_pad` token operand.
    pub const HAS_PARENT_PAD: Self = Self(1 << 0);
    /// `CleanupRet` carries a target `unwind_dest` block operand.
    pub const HAS_UNWIND_DEST: Self = Self(1 << 0);

    /// `TailCall` written as `become`: a backend that can't jump must refuse it, not call and return.
    pub const MUST_TAIL: Self = Self(1 << 0);

    // SIMD flags
    /// `VecSelect` selects per lane by mask MSB instead of bitwise select.
    pub const MSB_SELECT: Self = Self(1 << 0);

    // Float fast-math flags (optional, default 0 = strict IEEE-754)
    /// No-NaNs fast-math flag.
    pub const FM_NNAN: Self = Self(1 << 0);
    /// No-Infs fast-math flag.
    pub const FM_NINF: Self = Self(1 << 1);
    /// No-signed-zeros fast-math flag.
    pub const FM_NSZ: Self = Self(1 << 2);
    /// Allow reciprocal fast-math flag.
    pub const FM_ARCP: Self = Self(1 << 3);
    /// Allow floating-point contraction fast-math flag.
    pub const FM_CONTRACT: Self = Self(1 << 4);
    /// Allow floating-point reassociation fast-math flag (`wz-opt` §5.6A).
    pub const FM_REASSOC: Self = Self(1 << 5);
    /// Bitmask of all valid floating-point fast-math flags (`FM_NNAN..=FM_REASSOC`).
    pub const FM_ALL: Self = Self(
        Self::FM_NNAN.0
            | Self::FM_NINF.0
            | Self::FM_NSZ.0
            | Self::FM_ARCP.0
            | Self::FM_CONTRACT.0
            | Self::FM_REASSOC.0,
    );

    /// Returns the raw `u16` bitmask.
    #[inline]
    pub const fn raw(self) -> u16 {
        self.0
    }

    /// Returns `true` if all bits in `flag` are set in `self`.
    #[inline]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Returns the bitwise OR of two flag sets.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Encodes an [`AtomicOrder`] into bits `4..=7` (used by `AtomicRmw`).
    #[inline]
    pub const fn with_atomic_order(self, order: AtomicOrder) -> Self {
        Self((self.0 & !0x00F0) | (((order as u16) & 0xF) << 4))
    }

    /// Decodes the [`AtomicOrder`] stored in bits `4..=7` (used by `AtomicRmw`).
    #[inline]
    pub const fn atomic_order(self) -> Option<AtomicOrder> {
        AtomicOrder::from_u8(((self.0 >> 4) & 0xF) as u8)
    }
}

/// Compact 16-bit SSA value metadata flags stored inside [`ValueMeta`].
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct ValueFlags(pub u16);

impl ValueFlags {
    /// No flags set.
    pub const NONE: Self = Self(0);
    /// Value is a function parameter (`ValueMeta::def` holds the parameter index).
    pub const IS_PARAM: Self = Self(1 << 0);
    /// Value has been marked dead by an optimization pass.
    pub const IS_DEAD: Self = Self(1 << 1);
    /// Pointer value is guaranteed non-null.
    pub const NON_NULL: Self = Self(1 << 2);
    /// Value is guaranteed not `undef` or `poison`.
    pub const NO_UNDEF: Self = Self(1 << 3);
    /// Sub-word integer parameter/result is zero-extended at ABI boundary.
    pub const ZERO_EXT: Self = Self(1 << 4);
    /// Sub-word integer parameter/result is sign-extended at ABI boundary.
    pub const SIGN_EXT: Self = Self(1 << 5);
    /// Value is defined by a compile-time constant opcode.
    pub const CONST: Self = Self(1 << 6);
    /// Pointer parameter/value does not alias other accessible memory.
    pub const NO_ALIAS: Self = Self(1 << 7);
    /// Memory reachable through this pointer is read-only.
    pub const READ_ONLY: Self = Self(1 << 8);

    /// Returns the raw `u16` bitmask.
    #[inline]
    pub const fn raw(self) -> u16 {
        self.0
    }

    /// Returns `true` if all bits in `flag` are set in `self`.
    #[inline]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    /// Returns the bitwise OR of two flag sets.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `self` with the bits of `other` cleared.
    #[inline]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

/// Fixed 16-byte flat instruction record stored in [`crate::Function::insts`].
///
/// Zero per-instruction heap allocations: operands live in `Function::operand_pool`
/// and variable-sized payloads live in typed side pools indexed via `aux` / `ops_start`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Inst {
    /// Instruction opcode tag (`u16`).
    pub op: Opcode,
    /// Instruction modifier flags (`u16`).
    pub flags: InstFlags,
    /// Defined SSA value, or [`ValueId::INVALID`] for void instructions.
    pub result: ValueId,
    /// Start index into `Function::operand_pool` (or index into `aux_consts` for constant ops).
    pub ops_start: u32,
    /// Operand word count in `operand_pool` (`0xFFFF` stores the full `u32` count at `operand_pool[ops_start]`).
    pub ops_len: u16,
    /// Sub-tag, lane index, predicate, trap code, or side-pool index.
    pub aux: u16,
}

const _: () = assert!(core::mem::size_of::<Inst>() == 16);

/// Fixed 8-byte SSA value metadata record stored in [`crate::Function::values`].
///
/// Packs 8 records per 64-byte L1 cache line.
#[repr(C)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ValueMeta {
    /// Defining [`InstId`] raw value, or parameter index when [`ValueFlags::IS_PARAM`] is set.
    pub def: u32,
    /// Compact 16-bit SSA type descriptor.
    pub ty: TypeId,
    /// Value attribute flags.
    pub flags: ValueFlags,
}

const _: () = assert!(core::mem::size_of::<ValueMeta>() == 8);

/// Intrusive doubly-linked instruction order node stored parallel to `Function::insts`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct InstLink {
    /// Previous instruction in the containing basic block, or [`InstId::INVALID`].
    pub prev: InstId,
    /// Next instruction in the containing basic block, or [`InstId::INVALID`].
    pub next: InstId,
    /// Containing basic block, or [`BlockId::INVALID`] if detached.
    pub block: BlockId,
}

impl Default for InstLink {
    #[inline]
    fn default() -> Self {
        Self {
            prev: InstId::INVALID,
            next: InstId::INVALID,
            block: BlockId::INVALID,
        }
    }
}

/// All 10 integer / pointer comparison predicates.
#[repr(u16)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum ICmpPred {
    /// Equal (`==`).
    Eq = 0,
    /// Not equal (`!=`).
    Ne = 1,
    /// Signed less than (`<s`).
    Slt = 2,
    /// Signed less than or equal (`<=s`).
    Sle = 3,
    /// Signed greater than (`>s`).
    Sgt = 4,
    /// Signed greater than or equal (`>=s`).
    Sge = 5,
    /// Unsigned less than (`<u`).
    Ult = 6,
    /// Unsigned less than or equal (`<=u`).
    Ule = 7,
    /// Unsigned greater than (`>u`).
    Ugt = 8,
    /// Unsigned greater than or equal (`>=u`).
    Uge = 9,
}

impl ICmpPred {
    /// All 10 predicates in canonical order.
    pub const ALL: [Self; 10] = [
        Self::Eq,
        Self::Ne,
        Self::Slt,
        Self::Sle,
        Self::Sgt,
        Self::Sge,
        Self::Ult,
        Self::Ule,
        Self::Ugt,
        Self::Uge,
    ];

    /// Decodes a predicate from its `u16` tag.
    #[inline]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            0 => Some(Self::Eq),
            1 => Some(Self::Ne),
            2 => Some(Self::Slt),
            3 => Some(Self::Sle),
            4 => Some(Self::Sgt),
            5 => Some(Self::Sge),
            6 => Some(Self::Ult),
            7 => Some(Self::Ule),
            8 => Some(Self::Ugt),
            9 => Some(Self::Uge),
            _ => None,
        }
    }

    /// Returns the lowercase textual suffix.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Slt => "slt",
            Self::Sle => "sle",
            Self::Sgt => "sgt",
            Self::Sge => "sge",
            Self::Ult => "ult",
            Self::Ule => "ule",
            Self::Ugt => "ugt",
            Self::Uge => "uge",
        }
    }

    /// Parses a predicate from its lowercase suffix.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "eq" => Some(Self::Eq),
            "ne" => Some(Self::Ne),
            "slt" => Some(Self::Slt),
            "sle" => Some(Self::Sle),
            "sgt" => Some(Self::Sgt),
            "sge" => Some(Self::Sge),
            "ult" => Some(Self::Ult),
            "ule" => Some(Self::Ule),
            "ugt" => Some(Self::Ugt),
            "uge" => Some(Self::Uge),
            _ => None,
        }
    }
}

impl fmt::Display for ICmpPred {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// All 14 IEEE-754 ordered and unordered floating-point comparison predicates.
#[repr(u16)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum FCmpPred {
    /// Ordered and equal.
    Oeq = 0,
    /// Ordered and not equal.
    One = 1,
    /// Ordered and less than.
    Olt = 2,
    /// Ordered and less than or equal.
    Ole = 3,
    /// Ordered and greater than.
    Ogt = 4,
    /// Ordered and greater than or equal.
    Oge = 5,
    /// Ordered (neither operand is NaN).
    Ord = 6,
    /// Unordered or equal.
    Ueq = 7,
    /// Unordered or not equal.
    Une = 8,
    /// Unordered or less than.
    Ult = 9,
    /// Unordered or less than or equal.
    Ule = 10,
    /// Unordered or greater than.
    Ugt = 11,
    /// Unordered or greater than or equal.
    Uge = 12,
    /// Unordered (either operand is NaN).
    Uno = 13,
}

impl FCmpPred {
    /// All 14 predicates in canonical order.
    pub const ALL: [Self; 14] = [
        Self::Oeq,
        Self::One,
        Self::Olt,
        Self::Ole,
        Self::Ogt,
        Self::Oge,
        Self::Ord,
        Self::Ueq,
        Self::Une,
        Self::Ult,
        Self::Ule,
        Self::Ugt,
        Self::Uge,
        Self::Uno,
    ];

    /// Decodes a predicate from its `u16` tag.
    #[inline]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            0 => Some(Self::Oeq),
            1 => Some(Self::One),
            2 => Some(Self::Olt),
            3 => Some(Self::Ole),
            4 => Some(Self::Ogt),
            5 => Some(Self::Oge),
            6 => Some(Self::Ord),
            7 => Some(Self::Ueq),
            8 => Some(Self::Une),
            9 => Some(Self::Ult),
            10 => Some(Self::Ule),
            11 => Some(Self::Ugt),
            12 => Some(Self::Uge),
            13 => Some(Self::Uno),
            _ => None,
        }
    }

    /// Returns the lowercase textual suffix.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Oeq => "oeq",
            Self::One => "one",
            Self::Olt => "olt",
            Self::Ole => "ole",
            Self::Ogt => "ogt",
            Self::Oge => "oge",
            Self::Ord => "ord",
            Self::Ueq => "ueq",
            Self::Une => "une",
            Self::Ult => "ult",
            Self::Ule => "ule",
            Self::Ugt => "ugt",
            Self::Uge => "uge",
            Self::Uno => "uno",
        }
    }

    /// Parses a predicate from its lowercase suffix.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "oeq" => Some(Self::Oeq),
            "one" => Some(Self::One),
            "olt" => Some(Self::Olt),
            "ole" => Some(Self::Ole),
            "ogt" => Some(Self::Ogt),
            "oge" => Some(Self::Oge),
            "ord" => Some(Self::Ord),
            "ueq" => Some(Self::Ueq),
            "une" => Some(Self::Une),
            "ult" => Some(Self::Ult),
            "ule" => Some(Self::Ule),
            "ugt" => Some(Self::Ugt),
            "uge" => Some(Self::Uge),
            "uno" => Some(Self::Uno),
            _ => None,
        }
    }
}

impl fmt::Display for FCmpPred {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// C++11 / Rust atomic memory orderings.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum AtomicOrder {
    /// No synchronization constraints (atomicity only).
    Relaxed = 0,
    /// Acquire memory ordering.
    Acquire = 1,
    /// Release memory ordering.
    Release = 2,
    /// Acquire-Release memory ordering.
    AcqRel = 3,
    /// Sequentially consistent memory ordering.
    SeqCst = 4,
}

impl AtomicOrder {
    /// Decodes an `AtomicOrder` from its `u8` tag.
    #[inline]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Relaxed),
            1 => Some(Self::Acquire),
            2 => Some(Self::Release),
            3 => Some(Self::AcqRel),
            4 => Some(Self::SeqCst),
            _ => None,
        }
    }

    /// Returns `true` if legal for `AtomicLoad`.
    #[inline]
    pub const fn is_valid_load(self) -> bool {
        matches!(self, Self::Relaxed | Self::Acquire | Self::SeqCst)
    }

    /// Returns `true` if legal for `AtomicStore`.
    #[inline]
    pub const fn is_valid_store(self) -> bool {
        matches!(self, Self::Relaxed | Self::Release | Self::SeqCst)
    }

    /// Returns `true` if legal for `Fence`.
    #[inline]
    pub const fn is_valid_fence(self) -> bool {
        !matches!(self, Self::Relaxed)
    }

    /// Returns `true` if `failure` is a legal failure ordering paired with `success` in `AtomicCmpXchg`.
    ///
    /// Per the C++11/Rust memory model, `failure` cannot be `Release` or `AcqRel`, and
    /// cannot be stronger than `success`.
    #[inline]
    pub const fn is_valid_cmpxchg_pair(success: Self, failure: Self) -> bool {
        if matches!(failure, Self::Release | Self::AcqRel) {
            return false;
        }
        match failure {
            Self::Relaxed => true,
            Self::Acquire => matches!(success, Self::Acquire | Self::AcqRel | Self::SeqCst),
            Self::SeqCst => matches!(success, Self::SeqCst),
            Self::Release | Self::AcqRel => false,
        }
    }

    /// Returns the lowercase textual name.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Relaxed => "relaxed",
            Self::Acquire => "acquire",
            Self::Release => "release",
            Self::AcqRel => "acq_rel",
            Self::SeqCst => "seq_cst",
        }
    }

    /// Parses an `AtomicOrder` from its textual name.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "relaxed" => Some(Self::Relaxed),
            "acquire" => Some(Self::Acquire),
            "release" => Some(Self::Release),
            "acq_rel" | "acqrel" => Some(Self::AcqRel),
            "seq_cst" | "seqcst" => Some(Self::SeqCst),
            _ => None,
        }
    }
}

impl fmt::Display for AtomicOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// All 12 atomic read-modify-write operations.
#[repr(u16)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum AtomicRmwOp {
    /// Swap (`*ptr = val`).
    Xchg = 0,
    /// Wrapping integer add (`*ptr += val`).
    Add = 1,
    /// Wrapping integer sub (`*ptr -= val`).
    Sub = 2,
    /// Bitwise AND (`*ptr &= val`).
    And = 3,
    /// Bitwise NAND (`*ptr = !(*ptr & val)`).
    Nand = 4,
    /// Bitwise OR (`*ptr |= val`).
    Or = 5,
    /// Bitwise XOR (`*ptr ^= val`).
    Xor = 6,
    /// Signed maximum (`*ptr = max_s(*ptr, val)`).
    Max = 7,
    /// Signed minimum (`*ptr = min_s(*ptr, val)`).
    Min = 8,
    /// Unsigned maximum (`*ptr = max_u(*ptr, val)`).
    UMax = 9,
    /// Unsigned minimum (`*ptr = min_u(*ptr, val)`).
    UMin = 10,
    /// Floating-point atomic add (`*ptr += val` for `F32`/`F64`).
    FAdd = 11,
}

impl AtomicRmwOp {
    /// All 12 atomic RMW operations in canonical order.
    pub const ALL: [Self; 12] = [
        Self::Xchg,
        Self::Add,
        Self::Sub,
        Self::And,
        Self::Nand,
        Self::Or,
        Self::Xor,
        Self::Max,
        Self::Min,
        Self::UMax,
        Self::UMin,
        Self::FAdd,
    ];

    /// Decodes an `AtomicRmwOp` from its `u16` tag.
    #[inline]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            0 => Some(Self::Xchg),
            1 => Some(Self::Add),
            2 => Some(Self::Sub),
            3 => Some(Self::And),
            4 => Some(Self::Nand),
            5 => Some(Self::Or),
            6 => Some(Self::Xor),
            7 => Some(Self::Max),
            8 => Some(Self::Min),
            9 => Some(Self::UMax),
            10 => Some(Self::UMin),
            11 => Some(Self::FAdd),
            _ => None,
        }
    }

    /// Returns the lowercase textual name.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Xchg => "xchg",
            Self::Add => "add",
            Self::Sub => "sub",
            Self::And => "and",
            Self::Nand => "nand",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Max => "max",
            Self::Min => "min",
            Self::UMax => "umax",
            Self::UMin => "umin",
            Self::FAdd => "fadd",
        }
    }

    /// Parses an `AtomicRmwOp` from its lowercase name.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "xchg" => Some(Self::Xchg),
            "add" => Some(Self::Add),
            "sub" => Some(Self::Sub),
            "and" => Some(Self::And),
            "nand" => Some(Self::Nand),
            "or" => Some(Self::Or),
            "xor" => Some(Self::Xor),
            "max" => Some(Self::Max),
            "min" => Some(Self::Min),
            "umax" => Some(Self::UMax),
            "umin" => Some(Self::UMin),
            "fadd" => Some(Self::FAdd),
            _ => None,
        }
    }
}

impl fmt::Display for AtomicRmwOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Deterministic runtime trap codes for [`Opcode::Trap`].
#[repr(u16)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum TrapCode {
    /// Generic / user-requested abort trap.
    Abort = 0,
    /// Arithmetic overflow trap.
    Overflow = 1,
    /// Slice/array bounds check trap.
    BoundsCheck = 2,
    /// Integer division or remainder by zero trap.
    DivisionByZero = 3,
    /// Reached explicitly trapped unreachable panic.
    Unreachable = 4,
    /// Null or misaligned pointer check trap.
    NullOrMisaligned = 5,
}

impl TrapCode {
    /// Decodes a `TrapCode` from its `u16` tag.
    #[inline]
    pub const fn from_u16(raw: u16) -> Option<Self> {
        match raw {
            0 => Some(Self::Abort),
            1 => Some(Self::Overflow),
            2 => Some(Self::BoundsCheck),
            3 => Some(Self::DivisionByZero),
            4 => Some(Self::Unreachable),
            5 => Some(Self::NullOrMisaligned),
            _ => None,
        }
    }

    /// Returns the lowercase textual name.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Abort => "abort",
            Self::Overflow => "overflow",
            Self::BoundsCheck => "bounds_check",
            Self::DivisionByZero => "div_by_zero",
            Self::Unreachable => "unreachable",
            Self::NullOrMisaligned => "null_or_misaligned",
        }
    }

    /// Parses a `TrapCode` from its textual name.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "abort" => Some(Self::Abort),
            "overflow" => Some(Self::Overflow),
            "bounds_check" => Some(Self::BoundsCheck),
            "div_by_zero" => Some(Self::DivisionByZero),
            "unreachable" => Some(Self::Unreachable),
            "null_or_misaligned" => Some(Self::NullOrMisaligned),
            _ => None,
        }
    }
}

impl fmt::Display for TrapCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Wide constant payload stored in `Function::aux_consts`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ConstData {
    /// Unsigned/two's-complement integer constant bit pattern (low N bits used).
    Int(u128),
    /// Exact IEEE-754 bit pattern (low 16/32/64/128 bits used for F16/F32/F64/F128).
    Float(u128),
    /// Little-endian raw vector bytes (`len` is `16`, `32`, or `64`).
    Vec {
        /// Byte storage (indices `len..64` must be 0).
        bytes: [u8; 64],
        /// Active byte length (`16`, `32`, or `64`).
        len: u8,
    },
}

/// Integer extension contract for a narrow (`i1`/`i8`/`i16`) parameter or return value.
///
/// The IR value itself is always exactly its type's width; the extension only defines
/// the upper bits of the physical 32-bit register image at the call boundary. For a
/// parameter the *caller* extends (Apple ARM64 / x86-64 SysV); for a return value the
/// *callee* extends.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum AbiExt {
    /// No extension contract (upper register bits unspecified).
    #[default]
    None,
    /// Zero-extend to 32 bits (text: `zext`).
    Zext,
    /// Sign-extend to 32 bits (text: `sext`).
    Sext,
}

impl AbiExt {
    /// Canonical textual keyword (`None` has no keyword).
    pub const fn keyword(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Zext => Some("zext"),
            Self::Sext => Some("sext"),
        }
    }
}

/// How a parameter's value is passed by the target calling convention.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum ParamKind {
    /// Ordinary value passed per the calling convention's normal classification.
    #[default]
    Plain,
    /// Hidden indirect-return pointer (text: `sret`). Must be a `ptr` param; at most one
    /// per signature, at index 0 or 1. AAPCS64 passes it in `x8` rather than `x0`;
    /// x86-64 passes it in the first integer argument register.
    SRet,
    /// By-value aggregate (text: `byval(size, align)`). The `ptr` operand points at the
    /// source bytes; the backend copies `size` bytes into the outgoing stack-argument
    /// area at `align`, and the callee's `ptr` param addresses that copy.
    ByVal {
        /// Aggregate size in bytes (non-zero).
        size: u32,
        /// Non-zero power-of-two aggregate alignment in bytes.
        align: u32,
    },
    /// One of the equal scalars or vectors an AAPCS64 aggregate is passed as (text: `block`,
    /// or `block_end` for the final one). The parameters of a block all travel in registers or
    /// all on the stack; other architectures pass them as `Plain`.
    Block {
        /// Whether this parameter completes its aggregate.
        last: bool,
    },
}

/// Per-parameter ABI attributes stored in [`Signature::param_attrs`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct ParamAttrs {
    /// Narrow-integer extension contract (`Plain` integer params `i1`/`i8`/`i16` only).
    pub ext: AbiExt,
    /// Passing kind.
    pub kind: ParamKind,
}

impl ParamAttrs {
    /// Plain parameter with no extension.
    pub const PLAIN: Self = Self {
        ext: AbiExt::None,
        kind: ParamKind::Plain,
    };
    /// Hidden struct-return pointer.
    pub const SRET: Self = Self {
        ext: AbiExt::None,
        kind: ParamKind::SRet,
    };

    /// Plain parameter with the given extension.
    pub const fn ext(ext: AbiExt) -> Self {
        Self {
            ext,
            kind: ParamKind::Plain,
        }
    }

    /// By-value aggregate parameter.
    pub const fn byval(size: u32, align: u32) -> Self {
        Self {
            ext: AbiExt::None,
            kind: ParamKind::ByVal { size, align },
        }
    }

    /// Parameter `idx` of the `len` that one aggregate is passed as.
    pub const fn block(idx: usize, len: usize) -> Self {
        Self {
            ext: AbiExt::None,
            kind: ParamKind::Block { last: idx + 1 == len },
        }
    }

    /// True if this is the default (plain, unextended) attribute set.
    pub fn is_plain(&self) -> bool {
        *self == Self::PLAIN
    }
}

/// Per-return-value ABI attributes stored in [`Signature::ret_attrs`].
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct RetAttrs {
    /// Narrow-integer extension contract (`i1`/`i8`/`i16` returns only).
    pub ext: AbiExt,
}

impl RetAttrs {
    /// Plain return value with no extension.
    pub const PLAIN: Self = Self { ext: AbiExt::None };

    /// True if this is the default (unextended) attribute set.
    pub fn is_plain(&self) -> bool {
        *self == Self::PLAIN
    }
}

/// Function / indirect-call ABI signature.
///
/// ABI attributes are stored in canonical form so derived `Eq`/`Hash` are semantic:
/// `param_attrs` / `ret_attrs` are either empty (every entry plain) or exactly parallel
/// to `params` / `returns` with at least one non-plain entry. Use
/// [`Signature::with_param_attrs`] / [`Signature::with_ret_attrs`] (which canonicalize)
/// rather than assigning the vectors directly; the verifier rejects non-canonical forms.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Signature {
    /// Parameter types in ABI order.
    pub params: Vec<TypeId>,
    /// Return types (0 for void, 1 for single value, or 2 for scalar pair).
    pub returns: Vec<TypeId>,
    /// Calling convention (authoritative `wz_target::CallingConv`).
    pub calling_conv: CallingConv,
    /// Whether this signature accepts C variadic arguments after `params`.
    pub variadic: bool,
    /// Per-parameter ABI attributes (empty = all plain; else `len == params.len()`).
    pub param_attrs: Vec<ParamAttrs>,
    /// Per-return ABI attributes (empty = all plain; else `len == returns.len()`).
    pub ret_attrs: Vec<RetAttrs>,
}

impl Signature {
    /// Creates a non-variadic signature with the given calling convention and no ABI attributes.
    pub fn new(params: Vec<TypeId>, returns: Vec<TypeId>, calling_conv: CallingConv) -> Self {
        Self {
            params,
            returns,
            calling_conv,
            variadic: false,
            param_attrs: Vec::new(),
            ret_attrs: Vec::new(),
        }
    }

    /// Replaces the parameter attributes (canonicalized: all-plain becomes empty).
    #[must_use]
    pub fn with_param_attrs(mut self, attrs: Vec<ParamAttrs>) -> Self {
        self.param_attrs = attrs;
        self.canonicalize_attrs();
        self
    }

    /// Replaces the return attributes (canonicalized: all-plain becomes empty).
    #[must_use]
    pub fn with_ret_attrs(mut self, attrs: Vec<RetAttrs>) -> Self {
        self.ret_attrs = attrs;
        self.canonicalize_attrs();
        self
    }

    /// Clears attribute vectors whose entries are all plain (canonical form).
    pub fn canonicalize_attrs(&mut self) {
        if self.param_attrs.iter().all(ParamAttrs::is_plain) {
            self.param_attrs.clear();
        }
        if self.ret_attrs.iter().all(RetAttrs::is_plain) {
            self.ret_attrs.clear();
        }
    }

    /// True if any parameter or return carries a non-plain ABI attribute.
    pub fn has_abi_attrs(&self) -> bool {
        !self.param_attrs.is_empty() || !self.ret_attrs.is_empty()
    }

    /// ABI attributes of fixed parameter `idx` (plain when absent).
    pub fn param_attr(&self, idx: usize) -> ParamAttrs {
        self.param_attrs.get(idx).copied().unwrap_or_default()
    }

    /// ABI attributes of return value `idx` (plain when absent).
    pub fn ret_attr(&self, idx: usize) -> RetAttrs {
        self.ret_attrs.get(idx).copied().unwrap_or_default()
    }

    /// Index of the hidden struct-return (`sret`) parameter, if any.
    pub fn sret_index(&self) -> Option<usize> {
        self.param_attrs
            .iter()
            .position(|a| a.kind == ParamKind::SRet)
    }

    /// Semantic equality of ABI attributes only (independent of canonical form).
    pub fn abi_attrs_eq(&self, other: &Self) -> bool {
        let np = self.params.len().max(other.params.len());
        let nr = self.returns.len().max(other.returns.len());
        (0..np).all(|i| self.param_attr(i) == other.param_attr(i))
            && (0..nr).all(|i| self.ret_attr(i) == other.ret_attr(i))
    }

    /// Computes the single SSA result [`TypeId`] produced by calling this signature
    /// (`VOID` for 0 returns, `returns[0]` for 1 return, `Pair(r0, r1)` for 2 returns,
    /// `Multi(elem, 3|4)` for 3- or 4-element homogeneous returns such as ARM64 HFA/HVA).
    pub fn call_result_type(&self) -> Option<TypeId> {
        match self.returns.as_slice() {
            [] => Some(TypeId::VOID),
            [single] => Some(*single),
            [a, b] => TypeId::pair(*a, *b),
            [a, b, c] if a == b && b == c => TypeId::multi(*a, 3),
            [a, b, c, d] if a == b && b == c && c == d => TypeId::multi(*a, 4),
            _ => None,
        }
    }
}

/// Direct or indirect call target stored in [`CallData`].
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum CallTarget {
    /// Direct call to a module function or extern function.
    Direct(FuncId),
    /// Indirect call through a function pointer using an explicit [`Signature`].
    Indirect(Signature),
}

/// Auxiliary call descriptor stored in `Function::aux_calls`.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct CallData {
    /// Direct `FuncId` or indirect `Signature`.
    pub target: CallTarget,
    /// Optional fixed argument count boundary for variadic calls (required on Apple ARM64).
    pub fixed_arg_count: Option<u16>,
    /// Optional enclosing Windows MSVC SEH funclet pad token (`CatchPad` / `CleanupPad`).
    pub funclet: Option<ValueId>,
}

/// Multi-way switch case table stored in `Function::aux_switches`.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct SwitchData {
    /// Pairs of `(case_key, target_bb)` with distinct keys fitting the scrutinee width.
    pub cases: Vec<(u128, BlockId)>,
}

/// Reference to a module-level static data object or function symbol.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum GlobalRef {
    /// Static data object (`DataId`).
    Data(DataId),
    /// Defined or external function (`FuncId`).
    Func(FuncId),
}

/// Itanium `LandingPad` clause descriptor.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum EhClause {
    /// Catch clause matching a specific typeinfo global.
    Catch(GlobalRef),
    /// Catch-all clause (null typeinfo pointer).
    CatchAll,
    /// Exception filter specification list.
    Filter(Vec<GlobalRef>),
}

/// Exception-handling auxiliary record stored in `Function::aux_eh`.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum EhAux {
    /// Itanium `LandingPad` descriptor.
    LandingPad {
        /// Personality routine `FuncId`.
        personality: FuncId,
        /// Whether this landing pad executes cleanup code.
        is_cleanup: bool,
        /// Ordered catch/filter clauses.
        clauses: Vec<EhClause>,
    },
    /// Windows MSVC SEH `CatchSwitch` descriptor.
    CatchSwitch {
        /// Optional enclosing parent funclet pad token (`None` at root function scope).
        parent_pad: Option<ValueId>,
        /// Target blocks beginning with [`Opcode::CatchPad`].
        handlers: Vec<BlockId>,
        /// Optional enclosing unwind destination block (`None` unwinds to caller).
        unwind_dest: Option<BlockId>,
    },
}

/// Fixed-capacity compile-time lane shuffle mask stored in `Function::aux_shuffles`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct ShuffleMask {
    /// Lane indices in `0..2*len` (unused entries `len..64` must be `0`).
    pub lanes: [u8; 64],
    /// Number of lanes (2, 4, 8, 16, 32, or 64).
    pub len: u8,
}

impl ShuffleMask {
    /// Constructs a [`ShuffleMask`] from a slice of lane indices (up to 64 lanes).
    pub fn from_slice(slice: &[u8]) -> Option<Self> {
        if slice.len() > 64 {
            return None;
        }
        let mut lanes = [0u8; 64];
        lanes[..slice.len()].copy_from_slice(slice);
        Some(Self {
            lanes,
            len: slice.len() as u8,
        })
    }

    /// Returns the active lane mask slice.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.lanes[..(self.len as usize).min(64)]
    }
}

/// Inline assembly behavioral options matching Rust `asm!(..., options(...))`.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct AsmOptions {
    /// Side-effect free and depends solely on inputs.
    pub pure_asm: bool,
    /// Does not read or write memory.
    pub nomem: bool,
    /// Reads memory only.
    pub readonly: bool,
    /// Preserves CPU status flags.
    pub preserves_flags: bool,
    /// Does not return control to the following instruction.
    pub noreturn: bool,
    /// Does not touch the stack pointer or red zone.
    pub nostack: bool,
    /// Uses AT&T syntax (x86-64).
    pub att_syntax: bool,
    /// May unwind out of the inline assembly block.
    pub may_unwind: bool,
}

/// Inline assembly operand specification.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum AsmOperandKind {
    /// Read-only input operand.
    In {
        /// Register class or explicit physical register constraint.
        constraint: String,
        /// Input SSA value.
        value: ValueId,
    },
    /// Write-only output operand.
    Out {
        /// Register class or explicit physical register constraint.
        constraint: String,
        /// Output SSA type.
        ty: TypeId,
    },
    /// Tied input/output operand.
    InOut {
        /// Register class or explicit physical register constraint.
        constraint: String,
        /// Input SSA value.
        in_value: ValueId,
        /// Output SSA type.
        out_ty: TypeId,
    },
    /// Write-only late-clobbered output operand.
    LateOut {
        /// Register class or explicit physical register constraint.
        constraint: String,
        /// Output SSA type.
        ty: TypeId,
    },
    /// Tied input/late-output operand.
    InLateOut {
        /// Register class or explicit physical register constraint.
        constraint: String,
        /// Input SSA value.
        in_value: ValueId,
        /// Output SSA type.
        out_ty: TypeId,
    },
    /// Symbol reference operand (`FuncId` or `DataId`).
    Sym(GlobalRef),
    /// Compile-time integer constant operand.
    Const(i128),
    /// Label target operand indexing `InlineAsmBr`'s label list (`operand_pool[1..]`).
    Label(u16),
}

/// Auxiliary record for [`Opcode::InlineAsm`] and [`Opcode::InlineAsmBr`] stored in `Function::aux_asm`.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct AsmData {
    /// Assembly template string.
    pub template: String,
    /// Ordered assembly operands.
    pub operands: Vec<AsmOperandKind>,
    /// Explicitly clobbered registers or ABI clobber names.
    pub clobbers: Vec<String>,
    /// Inline assembly options.
    pub options: AsmOptions,
}

impl AsmData {
    /// Returns the SSA types of all output operands (`Out`, `LateOut`, `InOut`,
    /// `InLateOut`) in operand order.
    pub fn output_types(&self) -> Vec<TypeId> {
        self.operands
            .iter()
            .filter_map(|op| match *op {
                AsmOperandKind::Out { ty, .. }
                | AsmOperandKind::LateOut { ty, .. }
                | AsmOperandKind::InOut { out_ty: ty, .. }
                | AsmOperandKind::InLateOut { out_ty: ty, .. } => Some(ty),
                AsmOperandKind::In { .. }
                | AsmOperandKind::Sym(_)
                | AsmOperandKind::Const(_)
                | AsmOperandKind::Label(_) => None,
            })
            .collect()
    }
}
