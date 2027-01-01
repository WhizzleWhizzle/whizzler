//! AArch64 machine-code encoder and assembler.
//!
//! - [`regs`]: physical registers ([`Gpr`] with distinct [`Gpr::SP`] /
//!   [`Gpr::ZR`], [`VReg`]), widths, conditions, vector arrangements.
//! - [`inst`]: the typed instruction model [`A64Inst`] plus alias
//!   constructors (`mov`, `cmp`, `lsl #imm`, `cset`, `mul`, ...).
//! - [`encode()`] / [`try_encode`]: instruction -> 32-bit word.
//! - [`bitmask`]: logical-immediate encoder/decoder.
//! - [`imm`]: [`materialize_imm64`] and FP 8-bit immediates.
//! - [`asm`]: [`Assembler`] with labels, branch relaxation, literal pools,
//!   jump tables and external relocations ([`reloc`]).

pub mod asm;
pub mod bitmask;
mod encode;
pub mod imm;
pub mod inst;
pub mod isa_tables;
pub mod peephole_extra;
pub mod peephole_mine;
pub mod peephole_ord;
pub mod peephole_range;
pub mod peephole_sp_pair;
pub mod regs;
pub mod reloc;
pub mod sve;

pub use asm::{AsmError, AsmOutput, Assembler, Label, POOL_HARD_DISTANCE, POOL_SOFT_DISTANCE, PoolDst, SymAccess};
pub use bitmask::{BitmaskImm, decode_bitmask, encode_bitmask};
pub use encode::{EncodeError, encode, try_encode};
pub use imm::{InstSeq, fp_imm8_from_f32, fp_imm8_from_f64, fp_imm8_to_f64, materialize_imm64};
pub use inst::*;
pub use regs::{Cond, ElemSize, Extend, FpMemSize, FpSize, Gpr, MemSize, Shift, Size, VArr, VReg, v, x};
pub use reloc::{ExtReloc, RelocKind, SymRef};
