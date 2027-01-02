//! Exhaustive 135-IR-opcode x TypeId x CPU tier x OptLevel completeness ratchet
//! for `wz-arm64` (`TS-1995`). Runs in-process with `verify_regalloc: true`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

use wz_arm64::enc::SymRef;
use wz_arm64::{ModuleCtx, compile_module_with_opt};
use wz_ir::sve::SveOpCode;
use wz_ir::{
    AsmData, AsmOptions, AtomicOrder, AtomicRmwOp, DataSection, FCmpPred, ICmpPred, InstFlags,
    LaneType, Module, ModuleBuilder, Opcode, Signature, SveData, TrapCode, TypeId, WasmSimdOp,
    verify_module,
};
use wz_target::{Arm64Features, CallingConv, CpuFeatures, OptLevel, TargetSpec};

const INT_SCALARS: &[TypeId] = &[
    TypeId::I1,
    TypeId::I8,
    TypeId::I16,
    TypeId::I32,
    TypeId::I64,
    TypeId::I128,
];

const INT_VECS: &[TypeId] = &[
    TypeId::V128_I8,
    TypeId::V128_I16,
    TypeId::V128_I32,
    TypeId::V128_I64,
    TypeId::V256_I8,
    TypeId::V256_I16,
    TypeId::V256_I32,
    TypeId::V256_I64,
    TypeId::V512_I8,
    TypeId::V512_I16,
    TypeId::V512_I32,
    TypeId::V512_I64,
];

const FLOAT_SCALARS: &[TypeId] = &[TypeId::F16, TypeId::F32, TypeId::F64, TypeId::F128];

const FLOAT_VECS: &[TypeId] = &[
    TypeId::V128_F16,
    TypeId::V128_F32,
    TypeId::V128_F64,
    TypeId::V256_F16,
    TypeId::V256_F32,
    TypeId::V256_F64,
    TypeId::V512_F16,
    TypeId::V512_F32,
    TypeId::V512_F64,
];

const ALL_OPCODES: &[Opcode] = &[
    Opcode::ConstInt,
    Opcode::ConstFloat,
    Opcode::ConstZero,
    Opcode::ConstUndef,
    Opcode::ConstPoison,
    Opcode::ConstVec,
    Opcode::Phi,
    Opcode::ExtractResult,
    Opcode::Jump,
    Opcode::Branch,
    Opcode::Switch,
    Opcode::Return,
    Opcode::Unreachable,
    Opcode::Trap,
    Opcode::Call,
    Opcode::IndirectCall,
    Opcode::TailCall,
    Opcode::Invoke,
    Opcode::LandingPad,
    Opcode::Resume,
    Opcode::CatchSwitch,
    Opcode::CatchPad,
    Opcode::CleanupPad,
    Opcode::CatchRet,
    Opcode::CleanupRet,
    Opcode::Add,
    Opcode::Sub,
    Opcode::Mul,
    Opcode::Neg,
    Opcode::SDiv,
    Opcode::UDiv,
    Opcode::SRem,
    Opcode::URem,
    Opcode::AddOverflow,
    Opcode::SubOverflow,
    Opcode::MulOverflow,
    Opcode::AddCarry,
    Opcode::SubBorrow,
    Opcode::And,
    Opcode::Or,
    Opcode::Xor,
    Opcode::Not,
    Opcode::Shl,
    Opcode::LShr,
    Opcode::AShr,
    Opcode::Rotl,
    Opcode::Rotr,
    Opcode::Clz,
    Opcode::Ctz,
    Opcode::Popcnt,
    Opcode::Bswap,
    Opcode::BitRev,
    Opcode::ICmp,
    Opcode::Select,
    Opcode::Trunc,
    Opcode::ZExt,
    Opcode::SExt,
    Opcode::PtrToInt,
    Opcode::IntToPtr,
    Opcode::Bitcast,
    Opcode::FAdd,
    Opcode::FSub,
    Opcode::FMul,
    Opcode::FDiv,
    Opcode::FRem,
    Opcode::FNeg,
    Opcode::FAbs,
    Opcode::FSqrt,
    Opcode::FMin,
    Opcode::FMax,
    Opcode::FCeil,
    Opcode::FFloor,
    Opcode::FTrunc,
    Opcode::FRound,
    Opcode::FCopySign,
    Opcode::Fma,
    Opcode::FCmp,
    Opcode::FPTrunc,
    Opcode::FPExt,
    Opcode::SIToFP,
    Opcode::UIToFP,
    Opcode::FPToSI,
    Opcode::FPToUI,
    Opcode::FPToSISat,
    Opcode::FPToUISat,
    Opcode::AddrOfSlot,
    Opcode::AddrOfGlobal,
    Opcode::PtrOffset,
    Opcode::Load,
    Opcode::Store,
    Opcode::Memcpy,
    Opcode::Memmove,
    Opcode::Memset,
    Opcode::LifetimeStart,
    Opcode::LifetimeEnd,
    Opcode::AtomicLoad,
    Opcode::AtomicStore,
    Opcode::AtomicRmw,
    Opcode::AtomicCmpXchg,
    Opcode::Fence,
    Opcode::Prefetch,
    Opcode::MemSize,
    Opcode::MemGrow,
    Opcode::AtomicWait,
    Opcode::AtomicNotify,
    Opcode::VecSplat,
    Opcode::VecExtractLane,
    Opcode::VecInsertLane,
    Opcode::VecShuffle,
    Opcode::VecSwizzle,
    Opcode::VecReduceAdd,
    Opcode::VecReduceMin,
    Opcode::VecReduceMax,
    Opcode::VecReduceUMin,
    Opcode::VecReduceUMax,
    Opcode::VecReduceAnd,
    Opcode::VecReduceOr,
    Opcode::VecReduceXor,
    Opcode::VecPopcnt,
    Opcode::VecAddSatS,
    Opcode::VecAddSatU,
    Opcode::VecSubSatS,
    Opcode::VecSubSatU,
    Opcode::VecSDot,
    Opcode::VecUDot,
    Opcode::VecMovemask,
    Opcode::VecSelect,
    Opcode::VecMaskedLoad,
    Opcode::VecMaskedStore,
    Opcode::VecSadZero,
    Opcode::WasmSimd,
    Opcode::SveOp,
    Opcode::VaStart,
    Opcode::InlineAsm,
    Opcode::InlineAsmBr,
];

/// Compile-time exhaustive opcode naming — adding a 136th `Opcode` breaks compilation here.
fn opcode_name(op: Opcode) -> &'static str {
    match op {
        Opcode::ConstInt => "ConstInt",
        Opcode::ConstFloat => "ConstFloat",
        Opcode::ConstZero => "ConstZero",
        Opcode::ConstUndef => "ConstUndef",
        Opcode::ConstPoison => "ConstPoison",
        Opcode::ConstVec => "ConstVec",
        Opcode::Phi => "Phi",
        Opcode::ExtractResult => "ExtractResult",
        Opcode::Jump => "Jump",
        Opcode::Branch => "Branch",
        Opcode::Switch => "Switch",
        Opcode::Return => "Return",
        Opcode::Unreachable => "Unreachable",
        Opcode::Trap => "Trap",
        Opcode::Call => "Call",
        Opcode::IndirectCall => "IndirectCall",
        Opcode::TailCall => "TailCall",
        Opcode::Invoke => "Invoke",
        Opcode::LandingPad => "LandingPad",
        Opcode::Resume => "Resume",
        Opcode::CatchSwitch => "CatchSwitch",
        Opcode::CatchPad => "CatchPad",
        Opcode::CleanupPad => "CleanupPad",
        Opcode::CatchRet => "CatchRet",
        Opcode::CleanupRet => "CleanupRet",
        Opcode::Add => "Add",
        Opcode::Sub => "Sub",
        Opcode::Mul => "Mul",
        Opcode::Neg => "Neg",
        Opcode::SDiv => "SDiv",
        Opcode::UDiv => "UDiv",
        Opcode::SRem => "SRem",
        Opcode::URem => "URem",
        Opcode::AddOverflow => "AddOverflow",
        Opcode::SubOverflow => "SubOverflow",
        Opcode::MulOverflow => "MulOverflow",
        Opcode::AddCarry => "AddCarry",
        Opcode::SubBorrow => "SubBorrow",
        Opcode::And => "And",
        Opcode::Or => "Or",
        Opcode::Xor => "Xor",
        Opcode::Not => "Not",
        Opcode::Shl => "Shl",
        Opcode::LShr => "LShr",
        Opcode::AShr => "AShr",
        Opcode::Rotl => "Rotl",
        Opcode::Rotr => "Rotr",
        Opcode::Clz => "Clz",
        Opcode::Ctz => "Ctz",
        Opcode::Popcnt => "Popcnt",
        Opcode::Bswap => "Bswap",
        Opcode::BitRev => "BitRev",
        Opcode::ICmp => "ICmp",
        Opcode::Select => "Select",
        Opcode::Trunc => "Trunc",
        Opcode::ZExt => "ZExt",
        Opcode::SExt => "SExt",
        Opcode::PtrToInt => "PtrToInt",
        Opcode::IntToPtr => "IntToPtr",
        Opcode::Bitcast => "Bitcast",
        Opcode::FAdd => "FAdd",
        Opcode::FSub => "FSub",
        Opcode::FMul => "FMul",
        Opcode::FDiv => "FDiv",
        Opcode::FRem => "FRem",
        Opcode::FNeg => "FNeg",
        Opcode::FAbs => "FAbs",
        Opcode::FSqrt => "FSqrt",
        Opcode::FMin => "FMin",
        Opcode::FMax => "FMax",
        Opcode::FCeil => "FCeil",
        Opcode::FFloor => "FFloor",
        Opcode::FTrunc => "FTrunc",
        Opcode::FRound => "FRound",
        Opcode::FCopySign => "FCopySign",
        Opcode::Fma => "Fma",
        Opcode::FCmp => "FCmp",
        Opcode::FPTrunc => "FPTrunc",
        Opcode::FPExt => "FPExt",
        Opcode::SIToFP => "SIToFP",
        Opcode::UIToFP => "UIToFP",
        Opcode::FPToSI => "FPToSI",
        Opcode::FPToUI => "FPToUI",
        Opcode::FPToSISat => "FPToSISat",
        Opcode::FPToUISat => "FPToUISat",
        Opcode::AddrOfSlot => "AddrOfSlot",
        Opcode::AddrOfGlobal => "AddrOfGlobal",
        Opcode::PtrOffset => "PtrOffset",
        Opcode::Load => "Load",
        Opcode::Store => "Store",
        Opcode::Memcpy => "Memcpy",
        Opcode::Memmove => "Memmove",
        Opcode::Memset => "Memset",
        Opcode::LifetimeStart => "LifetimeStart",
        Opcode::LifetimeEnd => "LifetimeEnd",
        Opcode::AtomicLoad => "AtomicLoad",
        Opcode::AtomicStore => "AtomicStore",
        Opcode::AtomicRmw => "AtomicRmw",
        Opcode::AtomicCmpXchg => "AtomicCmpXchg",
        Opcode::Fence => "Fence",
        Opcode::Prefetch => "Prefetch",
        Opcode::MemSize => "MemSize",
        Opcode::MemGrow => "MemGrow",
        Opcode::AtomicWait => "AtomicWait",
        Opcode::AtomicNotify => "AtomicNotify",
        Opcode::VecSplat => "VecSplat",
        Opcode::VecExtractLane => "VecExtractLane",
        Opcode::VecInsertLane => "VecInsertLane",
        Opcode::VecShuffle => "VecShuffle",
        Opcode::VecSwizzle => "VecSwizzle",
        Opcode::VecReduceAdd => "VecReduceAdd",
        Opcode::VecReduceMin => "VecReduceMin",
        Opcode::VecReduceMax => "VecReduceMax",
        Opcode::VecReduceUMin => "VecReduceUMin",
        Opcode::VecReduceUMax => "VecReduceUMax",
        Opcode::VecReduceAnd => "VecReduceAnd",
        Opcode::VecReduceOr => "VecReduceOr",
        Opcode::VecReduceXor => "VecReduceXor",
        Opcode::VecPopcnt => "VecPopcnt",
        Opcode::VecAddSatS => "VecAddSatS",
        Opcode::VecAddSatU => "VecAddSatU",
        Opcode::VecSubSatS => "VecSubSatS",
        Opcode::VecSubSatU => "VecSubSatU",
        Opcode::VecSDot => "VecSDot",
        Opcode::VecUDot => "VecUDot",
        Opcode::VecMovemask => "VecMovemask",
        Opcode::VecSelect => "VecSelect",
        Opcode::VecMaskedLoad => "VecMaskedLoad",
        Opcode::VecMaskedStore => "VecMaskedStore",
        Opcode::VecSadZero => "VecSadZero",
        Opcode::WasmSimd => "WasmSimd",
        Opcode::SveOp => "SveOp",
        Opcode::VaStart => "VaStart",
        Opcode::InlineAsm => "InlineAsm",
        Opcode::InlineAsmBr => "InlineAsmBr",
    }
}

fn ty_name(ty: TypeId) -> String {
    format!("{ty}").to_uppercase().replace(['<', '>'], "_").trim_end_matches('_').to_owned()
}

fn ty_align(ty: TypeId) -> u32 {
    ty.byte_size(8).unwrap_or(16).clamp(1, 64)
}

fn vec_mask_ty(vec_ty: TypeId) -> TypeId {
    vec_ty.vec_mask_type().expect("vector mask type")
}

fn vec_lane_scalar(vec_ty: TypeId) -> TypeId {
    let (_, lane, _) = vec_ty.vec_info().expect("vector");
    match lane {
        LaneType::I8 => TypeId::I8,
        LaneType::I16 => TypeId::I16,
        LaneType::I32 => TypeId::I32,
        LaneType::I64 => TypeId::I64,
        LaneType::F16 => TypeId::F16,
        LaneType::F32 => TypeId::F32,
        LaneType::F64 => TypeId::F64,
    }
}

fn sig_simple(params: Vec<TypeId>, returns: Vec<TypeId>, cc: CallingConv) -> Signature {
    Signature::new(params, returns, cc)
}

fn compile_ir(module: &Module, opt: OptLevel) -> Result<(), String> {
    if let Err(e) = verify_module(module) {
        panic!("opcode_matrix built invalid IR: {e:?}");
    }
    let nf = module.func_index.len() as u32;
    let nd = module.data_objects.len() as u32;
    let func_syms: Vec<SymRef> = (0..nf).map(SymRef).collect();
    let data_syms: Vec<SymRef> = (0..nd).map(|i| SymRef(nf + i)).collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &data_syms,
        extern_data: &[],
        first_free_sym: nf + nd,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        compile_module_with_opt(module, &ctx, opt)
    })) {
        Ok(Ok(_)) => Ok(()),
        Ok(Err(e)) => Err(e.to_string()),
        Err(p) => {
            let msg = p
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| p.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("non-string panic");
            Err(format!("PANIC: {msg}"))
        }
    }
}

fn build_unary(target: TargetSpec, cc: CallingConv, op: Opcode, ty: TypeId) -> Module {
    let mut mb = ModuleBuilder::new(target);
    let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR], vec![], cc);
    let mut fb = mb.build_function(f);
    let bb = fb.create_block();
    fb.switch_to_block(bb);
    let a = fb.load(fb.param(0), ty, ty_align(ty));
    let r = fb.unop(op, InstFlags::NONE, a);
    fb.store(fb.param(1), r, ty_align(ty));
    fb.ret(&[]);
    fb.finish();
    mb.finish()
}

fn build_binary(target: TargetSpec, cc: CallingConv, op: Opcode, ty: TypeId) -> Module {
    let mut mb = ModuleBuilder::new(target);
    let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR, TypeId::PTR], vec![], cc);
    let mut fb = mb.build_function(f);
    let bb = fb.create_block();
    fb.switch_to_block(bb);
    let a = fb.load(fb.param(0), ty, ty_align(ty));
    let b = fb.load(fb.param(1), ty, ty_align(ty));
    let r = fb.binop(op, InstFlags::NONE, a, b);
    fb.store(fb.param(2), r, ty_align(ty));
    fb.ret(&[]);
    fb.finish();
    mb.finish()
}

fn build_cell(target: TargetSpec, cc: CallingConv, op: Opcode, ty: TypeId, sub_tag: &str) -> Module {
    match op {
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
        | Opcode::Rotr
        | Opcode::FAdd
        | Opcode::FSub
        | Opcode::FMul
        | Opcode::FDiv
        | Opcode::FRem
        | Opcode::FMin
        | Opcode::FMax
        | Opcode::FCopySign
        | Opcode::VecAddSatS
        | Opcode::VecAddSatU
        | Opcode::VecSubSatS
        | Opcode::VecSubSatU => build_binary(target, cc, op, ty),

        Opcode::Neg
        | Opcode::Not
        | Opcode::Clz
        | Opcode::Ctz
        | Opcode::Popcnt
        | Opcode::Bswap
        | Opcode::BitRev
        | Opcode::FNeg
        | Opcode::FAbs
        | Opcode::FSqrt
        | Opcode::FCeil
        | Opcode::FFloor
        | Opcode::FTrunc
        | Opcode::FRound => build_unary(target, cc, op, ty),

        Opcode::ConstInt => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let v = fb.const_int(ty, 1);
            fb.store(fb.param(0), v, ty_align(ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::ConstFloat => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let bits = match ty {
                TypeId::F16 => 0x3c00u128,
                TypeId::F32 => 0x3f80_0000u128,
                TypeId::F64 => 0x3ff0_0000_0000_0000u128,
                _ => 0x3fff_0000_0000_0000_0000_0000_0000_0000u128,
            };
            let v = fb.const_float_bits(ty, bits);
            fb.store(fb.param(0), v, ty_align(ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison | Opcode::ConstVec => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let v = match op {
                Opcode::ConstZero => fb.const_zero(ty),
                Opcode::ConstUndef => fb.const_undef(ty),
                Opcode::ConstPoison => fb.const_poison(ty),
                Opcode::ConstVec => {
                    let bytes = vec![1u8; ty.byte_size(8).unwrap_or(16) as usize];
                    fb.const_vec(ty, &bytes)
                }
                _ => unreachable!(),
            };
            fb.store(fb.param(0), v, ty_align(ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::Phi | Opcode::Branch | Opcode::Jump => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::I1, TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let entry = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let merge = fb.create_block();
            fb.switch_to_block(entry);
            let v0 = fb.load(fb.param(1), ty, ty_align(ty));
            fb.branch(fb.param(0), b1, b2);
            fb.switch_to_block(b1);
            let v1 = fb.const_zero(ty);
            fb.jump(merge);
            fb.switch_to_block(b2);
            fb.jump(merge);
            fb.switch_to_block(merge);
            let (_, p) = fb.phi(ty, &[(b1, v1), (b2, v0)]);
            fb.store(fb.param(2), p, ty_align(ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::Switch => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::I32], vec![TypeId::I32], cc);
            let mut fb = mb.build_function(f);
            let entry = fb.create_block();
            let c0 = fb.create_block();
            let def = fb.create_block();
            fb.switch_to_block(entry);
            fb.switch(fb.param(0), def, vec![(0, c0)]);
            fb.switch_to_block(c0);
            let one = fb.const_int(TypeId::I32, 1);
            fb.ret(&[one]);
            fb.switch_to_block(def);
            let two = fb.const_int(TypeId::I32, 2);
            fb.ret(&[two]);
            fb.finish();
            mb.finish()
        }
        Opcode::Return => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::Unreachable | Opcode::Trap => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            if op == Opcode::Trap {
                fb.trap(TrapCode::Abort);
            } else {
                fb.unreachable();
            }
            fb.finish();
            mb.finish()
        }
        Opcode::Call | Opcode::IndirectCall | Opcode::TailCall => {
            let mut mb = ModuleBuilder::new(target);
            let sig = sig_simple(vec![TypeId::I64], vec![TypeId::I64], cc);
            let ext = mb.declare_extern("ext_fn", sig.clone());
            let f = mb.declare_function("f", vec![TypeId::I64, TypeId::PTR], vec![TypeId::I64], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            match op {
                Opcode::Call => {
                    let r = fb.call(ext, &[fb.param(0)], TypeId::I64, None, None).unwrap();
                    fb.ret(&[r]);
                }
                Opcode::IndirectCall => {
                    let r = fb
                        .indirect_call(fb.param(1), sig, &[fb.param(0)], None, None)
                        .unwrap();
                    fb.ret(&[r]);
                }
                Opcode::TailCall => {
                    fb.tail_call(ext, &[fb.param(0)], None);
                }
                _ => unreachable!(),
            }
            fb.finish();
            mb.finish()
        }
        Opcode::Invoke | Opcode::LandingPad | Opcode::Resume => {
            let mut mb = ModuleBuilder::new(target);
            let ext = mb.declare_extern("may_throw", sig_simple(vec![], vec![], cc));
            let pers = mb.declare_extern("rust_eh_personality", sig_simple(vec![], vec![TypeId::I32], cc));
            let f = mb.declare_function("f", vec![], vec![], cc);
            let mut fb = mb.build_function(f);
            let entry = fb.create_block();
            let normal = fb.create_block();
            let unwind = fb.create_block();
            fb.switch_to_block(entry);
            fb.invoke(ext, &[], TypeId::VOID, normal, unwind, None, None);
            fb.switch_to_block(normal);
            fb.ret(&[]);
            fb.switch_to_block(unwind);
            let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
            let (_, exn) = fb.landingpad(lp_ty, pers, true, vec![]);
            fb.resume(exn);
            fb.finish();
            mb.finish()
        }
        Opcode::CatchSwitch
        | Opcode::CatchPad
        | Opcode::CleanupPad
        | Opcode::CatchRet
        | Opcode::CleanupRet => {
            let mut mb = ModuleBuilder::new(target);
            let ext = mb.declare_extern("may_throw", sig_simple(vec![], vec![], cc));
            let pers = mb.declare_extern("__CxxFrameHandler3", sig_simple(vec![], vec![TypeId::I32], cc));
            let f = mb.declare_function("f", vec![], vec![], cc);
            mb.module_mut().functions[0].meta.personality = Some(pers);
            let mut fb = mb.build_function(f);
            let entry = fb.create_block();
            let normal = fb.create_block();
            let dispatch = fb.create_block();
            let handler = fb.create_block();
            fb.switch_to_block(entry);
            let null = fb.const_zero(TypeId::PTR);
            let z = fb.const_int(TypeId::I32, 0);
            fb.invoke(ext, &[], TypeId::VOID, normal, dispatch, None, None);
            fb.switch_to_block(normal);
            fb.ret(&[]);
            if matches!(op, Opcode::CleanupPad | Opcode::CleanupRet) {
                fb.switch_to_block(dispatch);
                let (_, tok) = fb.cleanup_pad(None, &[]);
                fb.cleanup_ret(tok, None);
                fb.switch_to_block(handler);
                fb.unreachable();
            } else {
                fb.switch_to_block(dispatch);
                let (_, sw) = fb.catch_switch(None, vec![handler], None);
                fb.switch_to_block(handler);
                let (_, cp) = fb.catch_pad(sw, &[null, z, null]);
                fb.catch_ret(cp, normal);
            }
            fb.finish();
            mb.finish()
        }
        Opcode::AddOverflow | Opcode::SubOverflow | Opcode::MulOverflow | Opcode::ExtractResult => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR, TypeId::PTR], vec![TypeId::I1], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.load(fb.param(0), ty, ty_align(ty));
            let b = fb.load(fb.param(1), ty, ty_align(ty));
            let real_op = if op == Opcode::ExtractResult { Opcode::AddOverflow } else { op };
            let pair = fb.int_overflow(real_op, true, a, b);
            let val = fb.extract_result(pair, 0);
            let ovf = fb.extract_result(pair, 1);
            fb.store(fb.param(2), val, ty_align(ty));
            fb.ret(&[ovf]);
            fb.finish();
            mb.finish()
        }
        Opcode::AddCarry | Opcode::SubBorrow => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR, TypeId::I1, TypeId::PTR], vec![TypeId::I1], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.load(fb.param(0), ty, ty_align(ty));
            let b = fb.load(fb.param(1), ty, ty_align(ty));
            let pair = if op == Opcode::AddCarry {
                fb.add_carry(a, b, fb.param(2))
            } else {
                fb.sub_borrow(a, b, fb.param(2))
            };
            let v = fb.extract_result(pair, 0);
            let c = fb.extract_result(pair, 1);
            fb.store(fb.param(3), v, ty_align(ty));
            fb.ret(&[c]);
            fb.finish();
            mb.finish()
        }
        Opcode::ICmp | Opcode::FCmp => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.load(fb.param(0), ty, ty_align(ty));
            let b = fb.load(fb.param(1), ty, ty_align(ty));
            let r = if op == Opcode::ICmp {
                fb.icmp(ICmpPred::Slt, a, b)
            } else {
                fb.fcmp(FCmpPred::Olt, a, b)
            };
            let rty = if ty.is_vec() { vec_mask_ty(ty) } else { TypeId::I1 };
            fb.store(fb.param(2), r, ty_align(rty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::Select => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::I1, TypeId::PTR, TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.load(fb.param(1), ty, ty_align(ty));
            let b = fb.load(fb.param(2), ty, ty_align(ty));
            let r = fb.select(fb.param(0), a, b);
            fb.store(fb.param(3), r, ty_align(ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::Trunc
        | Opcode::ZExt
        | Opcode::SExt
        | Opcode::PtrToInt
        | Opcode::IntToPtr
        | Opcode::Bitcast
        | Opcode::FPTrunc
        | Opcode::FPExt
        | Opcode::SIToFP
        | Opcode::UIToFP
        | Opcode::FPToSI
        | Opcode::FPToUI
        | Opcode::FPToSISat
        | Opcode::FPToUISat => {
            let (src_ty, dst_ty) = match op {
                Opcode::Trunc => (TypeId::I64, ty),
                Opcode::ZExt | Opcode::SExt => (ty, TypeId::I64),
                Opcode::PtrToInt => (TypeId::PTR, ty),
                Opcode::IntToPtr => (ty, TypeId::PTR),
                Opcode::Bitcast => match ty {
                    TypeId::I32 => (TypeId::I32, TypeId::F32),
                    TypeId::I64 => (TypeId::I64, TypeId::F64),
                    TypeId::V128_I32 => (TypeId::V128_I32, TypeId::V128_F32),
                    TypeId::V256_I32 => (TypeId::V256_I32, TypeId::V256_F32),
                    TypeId::V512_I32 => (TypeId::V512_I32, TypeId::V512_F32),
                    _ => (TypeId::I32, TypeId::F32),
                },
                Opcode::FPTrunc => (TypeId::F64, ty),
                Opcode::FPExt => (ty, TypeId::F64),
                Opcode::SIToFP | Opcode::UIToFP => (TypeId::I32, ty),
                Opcode::FPToSI | Opcode::FPToUI | Opcode::FPToSISat | Opcode::FPToUISat => {
                    (ty, TypeId::I32)
                }
                _ => unreachable!(),
            };
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let v = fb.load(fb.param(0), src_ty, ty_align(src_ty));
            let r = fb.cast(op, v, dst_ty);
            fb.store(fb.param(1), r, ty_align(dst_ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::Fma => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.load(fb.param(0), ty, ty_align(ty));
            let b = fb.load(fb.param(1), ty, ty_align(ty));
            let c = fb.load(fb.param(2), ty, ty_align(ty));
            let r = fb.fma(a, b, c);
            fb.store(fb.param(3), r, ty_align(ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![], vec![TypeId::I64], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let slot = fb.create_slot(8, 8);
            fb.lifetime_start(slot);
            let p = fb.addr_of_slot(slot);
            let z = fb.const_int(TypeId::I64, 42);
            fb.store(p, z, 8);
            let v = fb.load(p, TypeId::I64, 8);
            fb.lifetime_end(slot);
            fb.ret(&[v]);
            fb.finish();
            mb.finish()
        }
        Opcode::AddrOfGlobal => {
            let mut mb = ModuleBuilder::new(target);
            let d = mb.add_data("g0", 8, DataSection::Rodata, vec![1, 2, 3, 4, 5, 6, 7, 8]);
            let f = mb.declare_function("f", vec![], vec![TypeId::PTR], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.addr_of_data(d);
            fb.ret(&[p]);
            fb.finish();
            mb.finish()
        }
        Opcode::PtrOffset => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::I64], vec![TypeId::PTR], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.ptr_offset(fb.param(0), fb.param(1));
            fb.ret(&[p]);
            fb.finish();
            mb.finish()
        }
        Opcode::Load | Opcode::Store => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let v = fb.load(fb.param(0), ty, ty_align(ty));
            fb.store(fb.param(1), v, ty_align(ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR, TypeId::I64], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            match op {
                Opcode::Memcpy => {
                    fb.memcpy(fb.param(0), fb.param(1), fb.param(2), 8, false);
                }
                Opcode::Memmove => {
                    fb.memmove(fb.param(0), fb.param(1), fb.param(2), 8, false);
                }
                Opcode::Memset => {
                    let b = fb.const_int(TypeId::I8, 0);
                    fb.memset(fb.param(0), b, fb.param(2), 8, false);
                }
                _ => unreachable!(),
            }
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::AtomicLoad | Opcode::AtomicStore => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let v = fb.atomic_load(fb.param(0), ty, ty_align(ty), AtomicOrder::SeqCst);
            fb.atomic_store(fb.param(1), v, ty_align(ty), AtomicOrder::SeqCst);
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::AtomicRmw => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let val = fb.load(fb.param(1), ty, ty_align(ty));
            let rmw = if sub_tag == "FAdd" { AtomicRmwOp::FAdd } else { AtomicRmwOp::Add };
            let old = fb.atomic_rmw(rmw, fb.param(0), val, ty_align(ty), AtomicOrder::SeqCst);
            fb.store(fb.param(2), old, ty_align(ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::AtomicCmpXchg => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR], vec![TypeId::I1], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let exp = fb.load(fb.param(1), ty, ty_align(ty));
            let des = fb.load(fb.param(2), ty, ty_align(ty));
            let pair = fb.atomic_cmpxchg(
                fb.param(0),
                exp,
                des,
                ty_align(ty),
                AtomicOrder::SeqCst,
                AtomicOrder::Acquire,
                false,
            );
            let old = fb.extract_result(pair, 0);
            let ok = fb.extract_result(pair, 1);
            fb.store(fb.param(3), old, ty_align(ty));
            fb.ret(&[ok]);
            fb.finish();
            mb.finish()
        }
        Opcode::Fence | Opcode::Prefetch => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            if op == Opcode::Fence {
                fb.fence(AtomicOrder::SeqCst, false);
            } else {
                fb.prefetch(fb.param(0), false, 3);
            }
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::MemSize | Opcode::MemGrow | Opcode::AtomicWait | Opcode::AtomicNotify | Opcode::WasmSimd => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::I32, TypeId::I64], vec![TypeId::I32], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let r = match op {
                Opcode::MemSize => fb.mem_size(0),
                Opcode::MemGrow => fb.mem_grow(fb.param(1), 0),
                Opcode::AtomicWait => fb.atomic_wait(fb.param(0), fb.param(1), fb.param(2), 4),
                Opcode::AtomicNotify => fb.atomic_notify(fb.param(0), fb.param(1), 4),
                Opcode::WasmSimd => {
                    let v = fb.const_zero(TypeId::V128_I8);
                    fb.wasm_simd(WasmSimdOp::AnyTrue, &[v], TypeId::I32)
                }
                _ => unreachable!(),
            };
            fb.ret(&[r]);
            fb.finish();
            mb.finish()
        }
        Opcode::VecSplat => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let sc_ty = vec_lane_scalar(ty);
            let sc = fb.load(fb.param(0), sc_ty, ty_align(sc_ty));
            let v = fb.vec_splat(sc, ty);
            fb.store(fb.param(1), v, ty_align(ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::VecExtractLane => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let v = fb.load(fb.param(0), ty, ty_align(ty));
            let sc = fb.vec_extract_lane(v, 1);
            let sc_ty = vec_lane_scalar(ty);
            fb.store(fb.param(1), sc, ty_align(sc_ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::VecInsertLane => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let v = fb.load(fb.param(0), ty, ty_align(ty));
            let sc_ty = vec_lane_scalar(ty);
            let sc = fb.load(fb.param(1), sc_ty, ty_align(sc_ty));
            let r = fb.vec_insert_lane(v, 1, sc);
            fb.store(fb.param(2), r, ty_align(ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::VecShuffle => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.load(fb.param(0), ty, ty_align(ty));
            let b = fb.load(fb.param(1), ty, ty_align(ty));
            let lanes = ty.vec_info().map_or(4, |(_, _, n)| n);
            let mask: Vec<u8> = (0..lanes).map(|i| if i % 2 == 0 { i } else { lanes + i }).collect();
            let r = fb.vec_shuffle(a, b, &mask);
            fb.store(fb.param(2), r, ty_align(ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::VecSwizzle => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.load(fb.param(0), ty, ty_align(ty));
            let idx = fb.load(fb.param(1), ty, ty_align(ty));
            let r = fb.vec_swizzle(a, idx);
            fb.store(fb.param(2), r, ty_align(ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::VecReduceAdd
        | Opcode::VecReduceMin
        | Opcode::VecReduceMax
        | Opcode::VecReduceUMin
        | Opcode::VecReduceUMax
        | Opcode::VecReduceAnd
        | Opcode::VecReduceOr
        | Opcode::VecReduceXor => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let v = fb.load(fb.param(0), ty, ty_align(ty));
            let r = fb.vec_reduce(op, v);
            let sc_ty = vec_lane_scalar(ty);
            fb.store(fb.param(1), r, ty_align(sc_ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::VecPopcnt => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let v = fb.load(fb.param(0), ty, ty_align(ty));
            let r = fb.vec_popcnt(v);
            fb.store(fb.param(1), r, ty_align(ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::VecSDot | Opcode::VecUDot => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.load(fb.param(0), ty, ty_align(ty));
            let b = fb.load(fb.param(1), ty, ty_align(ty));
            let r = if op == Opcode::VecSDot {
                fb.vec_sdot(None, a, b)
            } else {
                fb.vec_udot(None, a, b)
            };
            let rty = TypeId::vec(ty.vec_info().unwrap().0, LaneType::I32);
            fb.store(fb.param(2), r, ty_align(rty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::VecSadZero => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.load(fb.param(0), ty, ty_align(ty));
            let r = fb.vec_sad_zero(None, x);
            let rty = TypeId::vec(ty.vec_info().unwrap().0, LaneType::I64);
            fb.store(fb.param(1), r, ty_align(rty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::VecMovemask => {
            let mut mb = ModuleBuilder::new(target);
            let dst_ty = if ty.vec_info().map_or(16, |(_, _, n)| n) > 32 { TypeId::I64 } else { TypeId::I32 };
            let f = mb.declare_function("f", vec![TypeId::PTR], vec![dst_ty], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let v = fb.load(fb.param(0), ty, ty_align(ty));
            let r = fb.vec_movemask(v, dst_ty);
            fb.ret(&[r]);
            fb.finish();
            mb.finish()
        }
        Opcode::VecSelect => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let mty = vec_mask_ty(ty);
            let m = fb.load(fb.param(0), mty, ty_align(mty));
            let a = fb.load(fb.param(1), ty, ty_align(ty));
            let b = fb.load(fb.param(2), ty, ty_align(ty));
            let r = fb.vec_select(m, a, b, true);
            fb.store(fb.param(3), r, ty_align(ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::VecMaskedLoad => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let mty = vec_mask_ty(ty);
            let m = fb.load(fb.param(1), mty, ty_align(mty));
            let pt = fb.load(fb.param(2), ty, ty_align(ty));
            let r = fb.vec_masked_load(fb.param(0), m, pt, ty.vec_info().unwrap().1.bytes());
            fb.store(fb.param(3), r, ty_align(ty));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::VecMaskedStore => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR, TypeId::PTR, TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let mty = vec_mask_ty(ty);
            let m = fb.load(fb.param(1), mty, ty_align(mty));
            let v = fb.load(fb.param(2), ty, ty_align(ty));
            fb.vec_masked_store(fb.param(0), m, v, ty.vec_info().unwrap().1.bytes());
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::SveOp => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![TypeId::PTR], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb
                .sve_op(
                    SveData { op: SveOpCode::Ptrue as u16, pred_mode: 0, flags: 0, imm: 31 },
                    &[],
                    TypeId::NXV4_I1,
                )
                .unwrap();
            let v = fb
                .sve_op(
                    SveData { op: SveOpCode::Ld1 as u16, pred_mode: 0, flags: 0, imm: 0 },
                    &[p, fb.param(0)],
                    TypeId::NXV4_I32,
                )
                .unwrap();
            let _ = fb.sve_op(
                SveData { op: SveOpCode::St1 as u16, pred_mode: 0, flags: 0, imm: 0 },
                &[p, fb.param(0), v],
                TypeId::VOID,
            );
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::VaStart => {
            let mut mb = ModuleBuilder::new(target);
            let mut sig = sig_simple(vec![TypeId::PTR], vec![], cc);
            sig.variadic = true;
            let f = mb.declare_function_sig("f", sig);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.va_start(fb.param(0));
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::InlineAsm => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![], vec![], cc);
            let mut fb = mb.build_function(f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.inline_asm(
                AsmData {
                    template: "nop".to_owned(),
                    operands: vec![],
                    clobbers: vec![],
                    options: AsmOptions { nostack: true, ..AsmOptions::default() },
                },
                TypeId::VOID,
            );
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
        Opcode::InlineAsmBr => {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function("f", vec![], vec![], cc);
            let mut fb = mb.build_function(f);
            let entry = fb.create_block();
            let fall = fb.create_block();
            let lbl = fb.create_block();
            fb.switch_to_block(entry);
            fb.inline_asm_br(
                AsmData {
                    template: "b ${0}".to_owned(),
                    operands: vec![],
                    clobbers: vec![],
                    options: AsmOptions { nostack: true, ..AsmOptions::default() },
                },
                TypeId::VOID,
                Some(fall),
                &[lbl],
            );
            fb.switch_to_block(fall);
            fb.ret(&[]);
            fb.switch_to_block(lbl);
            fb.ret(&[]);
            fb.finish();
            mb.finish()
        }
    }
}

fn cell_specs(op: Opcode) -> Vec<(&'static str, TypeId)> {
    match op {
        Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::And | Opcode::Or | Opcode::Xor
        | Opcode::Shl | Opcode::LShr | Opcode::AShr | Opcode::Rotl | Opcode::Rotr
        | Opcode::Neg | Opcode::Not | Opcode::Clz | Opcode::Ctz | Opcode::Popcnt
        | Opcode::BitRev | Opcode::ICmp | Opcode::SDiv | Opcode::UDiv | Opcode::SRem
        | Opcode::URem => {
            let mut v: Vec<_> = INT_SCALARS.iter().map(|&t| ("", t)).collect();
            v.extend(INT_VECS.iter().map(|&t| ("", t)));
            v
        }
        Opcode::Bswap => {
            let mut v: Vec<_> = [TypeId::I16, TypeId::I32, TypeId::I64, TypeId::I128]
                .into_iter()
                .map(|t| ("", t))
                .collect();
            v.extend(
                INT_VECS
                    .iter()
                    .copied()
                    .filter(|t| t.vec_info().is_some_and(|(_, l, _)| l.bytes() >= 2))
                    .map(|t| ("", t)),
            );
            v
        }
        Opcode::AddOverflow | Opcode::SubOverflow | Opcode::MulOverflow | Opcode::AddCarry
        | Opcode::SubBorrow | Opcode::ExtractResult => [TypeId::I8, TypeId::I16, TypeId::I32, TypeId::I64, TypeId::I128]
            .into_iter()
            .map(|t| ("", t))
            .collect(),
        Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv | Opcode::FRem | Opcode::FNeg
        | Opcode::FAbs | Opcode::FSqrt | Opcode::FMin | Opcode::FMax | Opcode::FCeil
        | Opcode::FFloor | Opcode::FTrunc | Opcode::FRound | Opcode::FCopySign | Opcode::Fma
        | Opcode::FCmp => {
            let mut v: Vec<_> = FLOAT_SCALARS.iter().map(|&t| ("", t)).collect();
            v.extend(FLOAT_VECS.iter().map(|&t| ("", t)));
            v
        }
        Opcode::ConstInt => INT_SCALARS.iter().map(|&t| ("", t)).collect(),
        Opcode::ConstFloat => FLOAT_SCALARS.iter().map(|&t| ("", t)).collect(),
        Opcode::ConstVec => {
            let mut v: Vec<_> = INT_VECS.iter().map(|&t| ("", t)).collect();
            v.extend(FLOAT_VECS.iter().map(|&t| ("", t)));
            v
        }
        Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison | Opcode::Load | Opcode::Store
        | Opcode::Select | Opcode::Phi => {
            vec![
                ("", TypeId::I1),
                ("", TypeId::I32),
                ("", TypeId::I128),
                ("", TypeId::F16),
                ("", TypeId::F64),
                ("", TypeId::F128),
                ("", TypeId::V128_I32),
                ("", TypeId::V256_F32),
                ("", TypeId::V512_I64),
            ]
        }
        Opcode::Trunc => vec![("", TypeId::I1), ("", TypeId::I8), ("", TypeId::I16), ("", TypeId::I32)],
        Opcode::ZExt | Opcode::SExt => vec![("", TypeId::I1), ("", TypeId::I8), ("", TypeId::I16), ("", TypeId::I32)],
        Opcode::PtrToInt | Opcode::IntToPtr => vec![("", TypeId::I32), ("", TypeId::I64)],
        Opcode::Bitcast => vec![
            ("", TypeId::I32),
            ("", TypeId::I64),
            ("", TypeId::V128_I32),
            ("", TypeId::V256_I32),
            ("", TypeId::V512_I32),
        ],
        Opcode::FPTrunc => vec![("", TypeId::F16), ("", TypeId::F32)],
        Opcode::FPExt => vec![("", TypeId::F16), ("", TypeId::F32)],
        Opcode::SIToFP | Opcode::UIToFP | Opcode::FPToSI | Opcode::FPToUI | Opcode::FPToSISat
        | Opcode::FPToUISat => FLOAT_SCALARS.iter().map(|&t| ("", t)).collect(),
        Opcode::AtomicLoad | Opcode::AtomicStore | Opcode::AtomicCmpXchg => {
            vec![("", TypeId::I8), ("", TypeId::I16), ("", TypeId::I32), ("", TypeId::I64), ("", TypeId::I128)]
        }
        Opcode::AtomicRmw => vec![
            ("Add", TypeId::I32),
            ("Add", TypeId::I64),
            ("Add", TypeId::I128),
            ("FAdd", TypeId::F32),
        ],
        Opcode::VecSplat | Opcode::VecExtractLane | Opcode::VecInsertLane | Opcode::VecShuffle
        | Opcode::VecSelect | Opcode::VecMaskedLoad | Opcode::VecMaskedStore => {
            let mut v: Vec<_> = INT_VECS.iter().map(|&t| ("", t)).collect();
            v.extend(FLOAT_VECS.iter().map(|&t| ("", t)));
            v
        }
        Opcode::VecSwizzle => vec![("", TypeId::V128_I8), ("", TypeId::V256_I8), ("", TypeId::V512_I8)],
        Opcode::VecReduceAdd | Opcode::VecReduceMin | Opcode::VecReduceMax => {
            let mut v: Vec<_> = INT_VECS.iter().map(|&t| ("", t)).collect();
            v.extend(FLOAT_VECS.iter().map(|&t| ("", t)));
            v
        }
        Opcode::VecReduceUMin | Opcode::VecReduceUMax | Opcode::VecReduceAnd
        | Opcode::VecReduceOr | Opcode::VecReduceXor | Opcode::VecPopcnt | Opcode::VecAddSatS
        | Opcode::VecAddSatU | Opcode::VecSubSatS | Opcode::VecSubSatU | Opcode::VecMovemask => {
            INT_VECS.iter().map(|&t| ("", t)).collect()
        }
        Opcode::VecSDot | Opcode::VecUDot | Opcode::VecSadZero => {
            vec![("", TypeId::V128_I8), ("", TypeId::V256_I8), ("", TypeId::V512_I8)]
        }
        Opcode::Jump | Opcode::Branch => vec![("", TypeId::I64)],
        Opcode::SveOp => vec![("", TypeId::NXV4_I32)],
        _ => vec![("", TypeId::VOID)],
    }
}

fn find_json_object_slice<'a>(raw: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let pos = raw.find(&needle)?;
    let rest = &raw[pos + needle.len()..];
    let lb = rest.find('{')?;
    let bytes = &rest.as_bytes()[lb..];
    let mut depth = 0usize;
    let mut in_str = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(&rest[lb..lb + i + 1]);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

fn load_allowlist(path: &Path, arch: &str) -> BTreeSet<String> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return BTreeSet::new();
    };
    let Some(section) = find_json_object_slice(&raw, "ir_matrix") else {
        return BTreeSet::new();
    };
    let key = format!("\"{arch}\"");
    let Some(arch_pos) = section.find(&key) else {
        return BTreeSet::new();
    };
    let after_arch = &section[arch_pos + key.len()..];
    let Some(lb) = after_arch.find('[') else {
        return BTreeSet::new();
    };
    let bytes = &after_arch.as_bytes()[lb + 1..];
    let mut set = BTreeSet::new();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b']' => break,
            b'"' => {
                i += 1;
                let mut s = String::new();
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 1;
                        s.push(bytes[i] as char);
                        i += 1;
                    } else if bytes[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        s.push(bytes[i] as char);
                        i += 1;
                    }
                }
                set.insert(s);
            }
            _ => i += 1,
        }
    }
    set
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct DumpPayload<'a> {
    arch: &'a str,
    total: usize,
    passed: usize,
    expected_gaps: &'a [String],
    unexpected: &'a [String],
    newly_passing: &'a [String],
    details: &'a BTreeMap<String, String>,
    elapsed_ms: u128,
}

fn write_dump(path: &Path, p: &DumpPayload<'_>) {
    let fmt_list = |xs: &[String]| -> String {
        let inner: Vec<String> = xs.iter().map(|x| json_escape(x)).collect();
        format!("[{}]", inner.join(","))
    };
    let det_entries: Vec<String> = p
        .details
        .iter()
        .map(|(k, v)| format!("{}:{}", json_escape(k), json_escape(v)))
        .collect();
    let json = format!(
        "{{\"arch\":{},\"total_cells\":{},\"passed\":{},\"expected_gaps\":{},\"unexpected_failures\":{},\"newly_passing\":{},\"failure_details\":{{{}}},\"elapsed_ms\":{}}}\n",
        json_escape(p.arch),
        p.total,
        p.passed,
        fmt_list(p.expected_gaps),
        fmt_list(p.unexpected),
        fmt_list(p.newly_passing),
        det_entries.join(","),
        p.elapsed_ms
    );
    std::fs::write(path, json).expect("failed to write WZ_OPCODE_MATRIX_DUMP");
}

#[test]
fn arm64_opcode_matrix_ratchet() {
    assert_eq!(ALL_OPCODES.len(), 135, "ALL_OPCODES must cover every wz-ir Opcode");
    let t0 = Instant::now();

    let sve2_feats = Arm64Features {
        sve: true,
        sve2: true,
        fp16: true,
        dotprod: true,
        lse: true,
        ..Arm64Features::baseline()
    };
    let tiers: &[(&str, &str, CallingConv, Arm64Features)] = &[
        ("baseline", "aarch64-unknown-linux-gnu", CallingConv::Aapcs64, Arm64Features::baseline()),
        ("apple_silicon", "aarch64-apple-darwin", CallingConv::AppleAapcs64, Arm64Features::apple_silicon()),
        ("sve2", "aarch64-unknown-linux-gnu", CallingConv::Aapcs64, sve2_feats),
    ];
    let opts: &[(&str, OptLevel)] = &[("O0", OptLevel::None), ("O2", OptLevel::Default)];

    let baseline_path = std::env::var_os("WZ_OPCODE_MATRIX_BASELINE")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../../tools/opcode_audit/expected_gaps.json")
        });
    let allowlist = load_allowlist(&baseline_path, "arm64");

    let mut total = 0usize;
    let mut passed = 0usize;
    let mut observed_failures = BTreeSet::new();
    let mut details = BTreeMap::new();

    for &op in ALL_OPCODES {
        let is_seh = matches!(
            op,
            Opcode::CatchSwitch
                | Opcode::CatchPad
                | Opcode::CleanupPad
                | Opcode::CatchRet
                | Opcode::CleanupRet
        );
        let specs = cell_specs(op);
        if is_seh {
            for &(opt_label, opt_level) in opts {
                let mut target = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
                target.features = CpuFeatures::AArch64(Arm64Features::baseline());
                for &(sub, ty) in &specs {
                    total += 1;
                    let mut module = build_cell(target, CallingConv::Aapcs64, op, ty, sub);
                    for f in &mut module.functions {
                        f.meta.opt_level = opt_level;
                    }
                    let key = format!("arm64|win_arm64|{opt_label}|{}|{}", opcode_name(op), ty_name(ty));
                    match compile_ir(&module, opt_level) {
                        Ok(()) => passed += 1,
                        Err(err) => {
                            observed_failures.insert(key.clone());
                            details.insert(key, err);
                        }
                    }
                }
            }
            continue;
        }

        for &(tier_name, triple, cc, feats) in tiers {
            for &(opt_label, opt_level) in opts {
                let mut target = TargetSpec::parse(triple).unwrap();
                target.features = CpuFeatures::AArch64(feats);
                for &(sub, ty) in &specs {
                    total += 1;
                    let mut module = build_cell(target, cc, op, ty, sub);
                    for f in &mut module.functions {
                        f.meta.opt_level = opt_level;
                    }
                    let op_lbl = if sub.is_empty() {
                        opcode_name(op).to_owned()
                    } else {
                        format!("{}:{sub}", opcode_name(op))
                    };
                    let key = format!("arm64|{tier_name}|{opt_label}|{op_lbl}|{}", ty_name(ty));
                    match compile_ir(&module, opt_level) {
                        Ok(()) => passed += 1,
                        Err(err) => {
                            observed_failures.insert(key.clone());
                            details.insert(key, err);
                        }
                    }
                }
            }
        }
    }

    let expected_gaps: Vec<String> = observed_failures.intersection(&allowlist).cloned().collect();
    let unexpected: Vec<String> = observed_failures.difference(&allowlist).cloned().collect();
    let newly_passing: Vec<String> = allowlist.difference(&observed_failures).cloned().collect();
    let elapsed_ms = t0.elapsed().as_millis();

    if let Ok(dump) = std::env::var("WZ_OPCODE_MATRIX_DUMP") {
        write_dump(
            Path::new(&dump),
            &DumpPayload {
                arch: "arm64",
                total,
                passed,
                expected_gaps: &expected_gaps,
                unexpected: &unexpected,
                newly_passing: &newly_passing,
                details: &details,
                elapsed_ms,
            },
        );
    }

    eprintln!(
        "[opcode_matrix/arm64] {passed}/{total} passed in {elapsed_ms}ms \
         (known_gaps={}, regressions={}, newly_passing={})",
        expected_gaps.len(),
        unexpected.len(),
        newly_passing.len()
    );
    if !newly_passing.is_empty() {
        eprintln!(
            "[ratchet/arm64] {} allowlisted gap(s) now PASS — run `python3 -m tools.opcode_audit --update-baseline`",
            newly_passing.len()
        );
    }

    let no_fail = std::env::var("WZ_OPCODE_MATRIX_NO_FAIL").as_deref() == Ok("1");
    let strict_ratchet = std::env::var("WZ_OPCODE_MATRIX_STRICT_RATCHET").as_deref() == Ok("1");
    if !no_fail {
        assert!(
            unexpected.is_empty(),
            "wz-arm64 IR opcode matrix found {} new regression(s):\n{}",
            unexpected.len(),
            unexpected
                .iter()
                .take(40)
                .map(|k| format!("  - {k}: {}", details.get(k).map_or("", String::as_str)))
                .collect::<Vec<_>>()
                .join("\n")
        );
        if strict_ratchet {
            assert!(
                newly_passing.is_empty(),
                "strict ratchet: {} stale allowlist entry(ies) now pass: {:?}",
                newly_passing.len(),
                &newly_passing[..newly_passing.len().min(20)]
            );
        }
    }
}
