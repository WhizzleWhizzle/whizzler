//! Clean-room x86-64 machine-code encoder and assembler (`07-wz-x86_64.md` §1–§3, §5).

pub mod asm;
pub mod encode;
pub mod regs;

pub use asm::{AssembledCode, Assembler, ConstantPoolEntry, JumpTableDef};
pub use encode::{
    AluOp, CodeEmitter, EncodeError, Encoder, EvexConfig, PendingFixup, RelocFixup, ShiftOp,
};
pub use regs::{
    Cc, EvexMask, EvexRounding, Gpr, GprRm, GprSize, HighByteGpr, KReg, LabelId, Mem, Scale,
    Segment, SymRef, SymReloc, TupleType, VecReg, VecRm, VecWidth,
};
