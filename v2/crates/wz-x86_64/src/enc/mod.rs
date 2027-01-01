//! Clean-room x86-64 machine-code encoder and assembler (`07-wz-x86_64.md` §1–§3, §5).

pub mod asm;
mod branch_peephole;
pub mod encode;
pub(crate) mod encode_ext;
pub(crate) mod encode_vex;
pub mod isa_tables;
pub mod peephole_mine;
pub mod regs;
pub mod table_emit;
pub mod x64_decode;

pub use asm::{AssembledCode, Assembler, ConstantPoolEntry, JumpTableDef};
pub use encode::{
    AluOp, CodeEmitter, EncodeError, Encoder, EvexConfig, PendingFixup, RelocFixup, ShiftOp,
};
pub use regs::{
    Cc, EvexMask, EvexRounding, Gpr, GprRm, GprSize, HighByteGpr, KReg, LabelId, Mem, Scale,
    Segment, SymRef, SymReloc, TupleType, VecReg, VecRm, VecWidth,
};
