//! Clean-room Region/CFG-SSA intermediate representation, verifier, `WZIR` v2
//! binary codec, textual printer/parser, reference interpreter, and structure-aware
//! differential fuzzer for Whizzler v2.

pub mod builder;
pub mod codec;
pub mod func;
pub mod fuzz_gen;
pub mod ids;
pub mod inst;
pub mod interp;
pub mod module;
pub mod parse;
pub mod print;
pub mod types;
pub mod verify;

/// Authoritative target ABI, optimization level, and CPU feature types re-exported
/// directly from `wz-target` (single source of truth; zero duplicate enums).
pub use wz_target::{
    Abi, Arch, Arm64Features, CallingConv, CpuFeatures, OptLevel, Os, SimdWidth, TargetSpec,
    X86_64Features,
};

pub use builder::{FunctionBuilder, ModuleBuilder};
pub use codec::{
    CodecError, WZIR_HEADER_PREFIX, WZIR_MAGIC, WZIR_VERSION_MAJOR, WZIR_VERSION_MINOR,
    decode_module, encode_module,
};
pub use func::{
    Block, BlockInstIter, Function, FunctionMeta, Linkage, Region, RegionKind, StackSlot,
    ValueRange, Visibility,
};
pub use fuzz_gen::{FuzzGenConfig, RandomIrGenerator, reduce_module};
pub use ids::{Align, BlockId, DataId, FuncId, InstId, RegionId, SlotId, ValueId};
pub use inst::{
    AbiExt, AsmData, AsmOperandKind, AsmOptions, AtomicOrder, AtomicRmwOp, CallData, CallTarget,
    ConstData, EhAux, EhClause, FCmpPred, GlobalRef, ICmpPred, Inst, InstFlags, InstLink, Opcode,
    ParamAttrs, ParamKind, RetAttrs, ShuffleMask, Signature, SwitchData, TrapCode, ValueFlags,
    ValueMeta,
};
pub use interp::{
    AllocId, ExternAction, ExternHandler, InterpConfig, InterpError, InterpOutcome, InterpStatus,
    InterpValue, Interpreter, Pointer, ShadowMemory,
};
pub use module::{
    DataObject, DataReloc, DataRelocKind, DataSection, ExternFunc, FuncAlias, FuncEntry, Module,
};
pub use parse::{ParseError, parse_module};
pub use print::{print_function, print_module};
pub use types::{LaneType, TypeId, VecWidth};
pub use verify::{DomTree, VerifyError, VerifyErrorKind, verify_function, verify_module};
