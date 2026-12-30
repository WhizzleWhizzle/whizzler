//! Canonical human-readable textual printer for `wz-ir` modules and functions.
//!
//! Designed for 100% lossless round-trip with [`crate::parse::parse_module`]:
//! `parse_module(&print_module(&m)) == Ok(m)`.

use core::fmt::Write;

use wz_target::{Arm64Features, CallingConv, CpuFeatures, OptLevel, WasmFeatures, X86_64Features};

use crate::func::{Function, RegionKind};
use crate::ids::{BlockId, DataId, FuncId, SlotId, ValueId};
use crate::inst::{
    AbiExt, AsmOperandKind, AtomicOrder, AtomicRmwOp, CallTarget, ConstData, EhAux, EhClause,
    FCmpPred, GlobalRef, ICmpPred, Inst, InstFlags, Opcode, ParamAttrs, ParamKind, Signature,
    TrapCode, ValueFlags,
};
use crate::module::{DataRelocKind, FuncEntry, Module};
use crate::sve::{SveData, WasmSimdOp};
use crate::types::TypeId;

/// Renders an entire [`Module`] to canonical textual `wz-ir` syntax.
pub fn print_module(module: &Module) -> String {
    let mut out = String::new();
    let _ = write_module(&mut out, module);
    out
}

/// Renders a single [`Function`] to canonical textual `wz-ir` syntax.
pub fn print_function(module: &Module, func: &Function) -> String {
    let mut out = String::new();
    let _ = write_function(&mut out, module, func);
    out
}

fn write_escaped_str(w: &mut String, s: &str) {
    w.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => w.push_str("\\\\"),
            '"' => w.push_str("\\\""),
            '\n' => w.push_str("\\n"),
            '\r' => w.push_str("\\r"),
            '\t' => w.push_str("\\t"),
            '\0' => w.push_str("\\0"),
            c if c.is_control() => {
                let _ = write!(w, "\\u{{{:x}}}", c as u32);
            }
            c => w.push(c),
        }
    }
    w.push('"');
}

fn is_simple_sym(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$'))
}

fn write_sym(w: &mut String, name: &str) {
    w.push('@');
    if is_simple_sym(name) {
        w.push_str(name);
    } else {
        write_escaped_str(w, name);
    }
}

fn write_func_sym(w: &mut String, module: &Module, fid: FuncId) {
    if let Some(name) = module.func_name(fid) {
        write_sym(w, name);
    } else {
        let _ = write!(w, "@__unknown_func_{}", fid.raw());
    }
}

fn write_data_sym(w: &mut String, module: &Module, did: DataId) {
    if let Some(d) = module.data_object(did) {
        write_sym(w, &d.name);
    } else {
        let _ = write!(w, "@__unknown_data_{}", did.raw());
    }
}

fn write_global_ref(w: &mut String, module: &Module, g: GlobalRef) {
    match g {
        GlobalRef::Data(d) => {
            w.push_str("data:");
            write_data_sym(w, module, d);
        }
        GlobalRef::Func(f) => {
            w.push_str("func:");
            write_func_sym(w, module, f);
        }
    }
}

fn opt_level_name(level: OptLevel) -> &'static str {
    match level {
        OptLevel::None => "none",
        OptLevel::Less => "less",
        OptLevel::Default => "default",
        OptLevel::Aggressive => "aggressive",
        OptLevel::Size => "size",
        OptLevel::MinSize => "min_size",
    }
}

fn cc_name(cc: CallingConv) -> &'static str {
    match cc {
        CallingConv::C => "c",
        CallingConv::Rust => "rust",
        CallingConv::SysV64 => "sysv64",
        CallingConv::Win64 => "win64",
        CallingConv::Aapcs64 => "aapcs64",
        CallingConv::AppleAapcs64 => "apple_aapcs64",
        CallingConv::Fast => "fast",
        CallingConv::Tail => "tail",
        CallingConv::Cold => "cold",
        CallingConv::PreserveMost => "preserve_most",
        CallingConv::PreserveAll => "preserve_all",
        CallingConv::PreserveNone => "preserve_none",
        CallingConv::Naked => "naked",
        CallingConv::Wasm => "wasm",
        CallingConv::Vectorcall => "vectorcall",
        CallingConv::EfiApi => "efiapi",
    }
}

fn write_features(w: &mut String, f: CpuFeatures) {
    w.push('[');
    let mut first = true;
    let mut push = |name: &str, enabled: bool| {
        if enabled {
            if !first {
                w.push(',');
            }
            first = false;
            w.push_str(name);
        }
    };
    match f {
        CpuFeatures::AArch64(Arm64Features {
            neon,
            dotprod,
            lse,
            fp16,
            crc,
            sha2,
            rcpc,
            sve,
            sve2,
            f32mm,
            f64mm,
            i8mm,
            sve2_aes,
            sve2_sm4,
            sve2_sha3,
            sve2_bitperm,
            lse2,
        }) => {
            push("neon", neon);
            push("dotprod", dotprod);
            push("lse", lse);
            push("fp16", fp16);
            push("crc", crc);
            push("sha2", sha2);
            push("rcpc", rcpc);
            push("sve", sve);
            push("sve2", sve2);
            push("f32mm", f32mm);
            push("f64mm", f64mm);
            push("i8mm", i8mm);
            push("sve2_aes", sve2_aes);
            push("sve2_sm4", sve2_sm4);
            push("sve2_sha3", sve2_sha3);
            push("sve2_bitperm", sve2_bitperm);
            push("lse2", lse2);
        }
        CpuFeatures::X86_64(X86_64Features {
            sse3,
            ssse3,
            sse41,
            sse42,
            popcnt,
            bmi1,
            bmi2,
            lzcnt,
            f16c,
            avx,
            avx2,
            fma,
            avx512f,
            avx512bw,
            avx512dq,
            avx512vl,
            avx512vbmi,
            avx512vpopcntdq,
            avx_vnni,
            avx512_vnni,
            avx512_bf16,
            avx512_vbmi2,
            avx_ifma,
            avx512_ifma,
            cx16,
            xsave_xgetbv,
        }) => {
            push("sse3", sse3);
            push("ssse3", ssse3);
            push("sse41", sse41);
            push("sse42", sse42);
            push("popcnt", popcnt);
            push("bmi1", bmi1);
            push("bmi2", bmi2);
            push("lzcnt", lzcnt);
            push("f16c", f16c);
            push("avx", avx);
            push("avx2", avx2);
            push("fma", fma);
            push("avx512f", avx512f);
            push("avx512bw", avx512bw);
            push("avx512dq", avx512dq);
            push("avx512vl", avx512vl);
            push("avx512vbmi", avx512vbmi);
            push("avx512vpopcntdq", avx512vpopcntdq);
            push("avx_vnni", avx_vnni);
            push("avx512_vnni", avx512_vnni);
            push("avx512_bf16", avx512_bf16);
            push("avx512_vbmi2", avx512_vbmi2);
            push("avx_ifma", avx_ifma);
            push("avx512_ifma", avx512_ifma);
            push("cx16", cx16);
            push("xsave_xgetbv", xsave_xgetbv);
        }
        CpuFeatures::Wasm32(WasmFeatures {
            simd128,
            bulk_memory,
            sign_ext,
            nontrapping_fptoint,
            mutable_globals,
            multivalue,
            reference_types,
            tail_call,
            relaxed_simd,
            atomics,
            exception_handling,
        }) => {
            push("simd128", simd128);
            push("bulk_memory", bulk_memory);
            push("sign_ext", sign_ext);
            push("nontrapping_fptoint", nontrapping_fptoint);
            push("mutable_globals", mutable_globals);
            push("multivalue", multivalue);
            push("reference_types", reference_types);
            push("tail_call", tail_call);
            push("relaxed_simd", relaxed_simd);
            push("atomics", atomics);
            push("exception_handling", exception_handling);
        }
    }
    w.push(']');
}

fn write_value_flags(w: &mut String, flags: ValueFlags) {
    let f = flags.without(ValueFlags::IS_PARAM);
    if f == ValueFlags::NONE {
        return;
    }
    w.push_str(" [");
    let mut first = true;
    let mut add = |name: &str, flag: ValueFlags| {
        if f.contains(flag) {
            if !first {
                w.push(' ');
            }
            first = false;
            w.push_str(name);
        }
    };
    add("dead", ValueFlags::IS_DEAD);
    add("nonnull", ValueFlags::NON_NULL);
    add("noundef", ValueFlags::NO_UNDEF);
    add("zext", ValueFlags::ZERO_EXT);
    add("sext", ValueFlags::SIGN_EXT);
    add("const", ValueFlags::CONST);
    add("noalias", ValueFlags::NO_ALIAS);
    add("readonly", ValueFlags::READ_ONLY);
    w.push(']');
}

/// Writes ` sret` / ` byval(size, align)` then ` zext` / ` sext` (nothing for plain params).
fn write_param_attrs(w: &mut String, a: ParamAttrs) {
    match a.kind {
        ParamKind::Plain => {}
        ParamKind::SRet => w.push_str(" sret"),
        ParamKind::ByVal { size, align } => {
            let _ = write!(w, " byval({size}, {align})");
        }
        ParamKind::Block { last: false } => w.push_str(" block"),
        ParamKind::Block { last: true } => w.push_str(" block_end"),
    }
    write_abi_ext(w, a.ext);
}

fn write_abi_ext(w: &mut String, ext: AbiExt) {
    if let Some(kw) = ext.keyword() {
        w.push(' ');
        w.push_str(kw);
    }
}

fn write_sig_returns(w: &mut String, sig: &Signature) {
    match sig.returns.as_slice() {
        [] => {}
        [single] => {
            let _ = write!(w, " -> {single}");
            write_abi_ext(w, sig.ret_attr(0).ext);
        }
        many => {
            w.push_str(" -> [");
            for (i, ty) in many.iter().enumerate() {
                if i > 0 {
                    w.push_str(", ");
                }
                let _ = write!(w, "{ty}");
                write_abi_ext(w, sig.ret_attr(i).ext);
            }
            w.push(']');
        }
    }
}

fn write_sig_inline(w: &mut String, sig: &Signature) {
    w.push_str("sig((");
    for (i, ty) in sig.params.iter().enumerate() {
        if i > 0 {
            w.push_str(", ");
        }
        let _ = write!(w, "{ty}");
        write_param_attrs(w, sig.param_attr(i));
    }
    if sig.variadic {
        if !sig.params.is_empty() {
            w.push_str(", ");
        }
        w.push_str("...");
    }
    w.push(')');
    write_sig_returns(w, sig);
    let _ = write!(w, " cc={})", cc_name(sig.calling_conv));
}

fn write_module(w: &mut String, module: &Module) -> core::fmt::Result {
    w.push_str("target = ");
    write_escaped_str(w, &module.target.to_string());
    let baseline = CpuFeatures::baseline_for(module.target.arch, module.target.os);
    if module.target.features != baseline {
        w.push_str(" [features=");
        write_features(w, module.target.features);
        w.push(']');
    }
    w.push('\n');

    for asm in &module.global_asm {
        w.push_str("global_asm ");
        write_escaped_str(w, asm);
        w.push('\n');
    }

    if !module.data_objects.is_empty() {
        w.push('\n');
        for d in &module.data_objects {
            w.push_str("data ");
            write_sym(w, &d.name);
            write!(
                w,
                " align {} {} [linkage={} vis={} writable={}] = [",
                d.align, d.section, d.linkage, d.visibility, d.writable
            )?;
            for (i, b) in d.bytes.iter().enumerate() {
                if i > 0 {
                    w.push_str(", ");
                }
                write!(w, "{b}")?;
            }
            w.push(']');
            if !d.relocs.is_empty() {
                w.push_str(" relocs [");
                for (i, rel) in d.relocs.iter().enumerate() {
                    if i > 0 {
                        w.push_str(", ");
                    }
                    write!(w, "{} -> ", rel.offset)?;
                    write_global_ref(w, module, rel.target);
                    if rel.addend >= 0 {
                        write!(w, " + {}", rel.addend)?;
                    } else {
                        write!(w, " - {}", rel.addend.unsigned_abs())?;
                    }
                    match rel.kind {
                        DataRelocKind::AbsPtr => {}
                        DataRelocKind::ImgRel32 => w.push_str(" @imgrel32"),
                        DataRelocKind::PcRel32 => w.push_str(" @pcrel32"),
                    }
                }
                w.push(']');
            }
            w.push('\n');
        }
    }

    // Emit externs and defined functions in unified FuncId order so FuncIds round-trip verbatim.
    for entry in &module.func_index {
        w.push('\n');
        match *entry {
            FuncEntry::Extern(idx) => {
                let ext = &module.extern_funcs[idx as usize];
                w.push_str("extern func ");
                write_sym(w, &ext.name);
                w.push('(');
                for (i, ty) in ext.sig.params.iter().enumerate() {
                    if i > 0 {
                        w.push_str(", ");
                    }
                    write!(w, "{ty}")?;
                    write_param_attrs(w, ext.sig.param_attr(i));
                }
                if ext.sig.variadic {
                    if !ext.sig.params.is_empty() {
                        w.push_str(", ");
                    }
                    w.push_str("...");
                }
                w.push(')');
                write_sig_returns(w, &ext.sig);
                if let Some(ref import_mod) = ext.import_module {
                    w.push_str(" import ");
                    write_escaped_str(w, import_mod);
                }
                writeln!(
                    w,
                    " [cc={} linkage={} vis={}]",
                    cc_name(ext.sig.calling_conv),
                    ext.linkage,
                    ext.visibility
                )?;
            }
            FuncEntry::Defined(idx) => {
                let func = &module.functions[idx as usize];
                write_function(w, module, func)?;
            }
        }
    }
    if !module.aliases.is_empty() {
        w.push('\n');
        for alias in &module.aliases {
            w.push_str("alias ");
            write_sym(w, &alias.name);
            w.push_str(" = ");
            write_func_sym(w, module, alias.target);
            writeln!(w, " [linkage={} vis={}]", alias.linkage, alias.visibility)?;
        }
    }
    Ok(())
}

fn write_function(w: &mut String, module: &Module, func: &Function) -> core::fmt::Result {
    w.push_str("func ");
    write_sym(w, &func.name);
    w.push('(');
    for (i, &vid) in func.params.iter().enumerate() {
        if i > 0 {
            w.push_str(", ");
        }
        let meta = func.values[vid.index()];
        write!(w, "{vid}: {}", meta.ty)?;
        write_param_attrs(w, func.sig.param_attr(i));
        write_value_flags(w, meta.flags);
    }
    if func.sig.variadic {
        if !func.params.is_empty() {
            w.push_str(", ");
        }
        w.push_str("...");
    }
    w.push(')');
    write_sig_returns(w, &func.sig);

    write!(
        w,
        " [opt={} cc={} cold={} inline_hint={} no_inline={} always_inline={} linkage={} vis={} addr_sig={}",
        opt_level_name(func.meta.opt_level),
        cc_name(func.meta.calling_conv),
        func.meta.cold,
        func.meta.inline_hint,
        func.meta.no_inline,
        func.meta.always_inline,
        func.meta.linkage,
        func.meta.visibility,
        func.meta.address_significant,
    )?;
    if let Some(pers) = func.meta.personality {
        w.push_str(" personality=");
        write_func_sym(w, module, pers);
    }
    if func.meta.target_features != module.target.features {
        w.push_str(" features=");
        write_features(w, func.meta.target_features);
    }
    w.push_str("] {\n");

    // Stack slots
    for (idx, slot) in func.slots.iter().enumerate() {
        let sid = SlotId::from_usize(idx);
        write!(w, "  slot {sid}: size {}, align {}", slot.size, slot.align)?;
        if slot.scalable {
            w.push_str(" scalable");
        }
        if slot.addr_taken || slot.name.is_some() {
            w.push_str(" [");
            let mut first = true;
            if slot.addr_taken {
                w.push_str("addr_taken=true");
                first = false;
            }
            if let Some(ref name) = slot.name {
                if !first {
                    w.push(' ');
                }
                w.push_str("name=");
                write_escaped_str(w, name);
            }
            w.push(']');
        }
        w.push('\n');
    }

    // Regions
    for reg in &func.regions {
        write!(w, "  region {}", reg.id)?;
        if reg.parent.is_valid() {
            write!(w, " [parent={}]", reg.parent)?;
        }
        w.push_str(": ");
        match &reg.kind {
            RegionKind::Loop {
                header,
                latches,
                depth,
            } => {
                write!(w, "loop(header={header}, latches=[")?;
                for (i, l) in latches.iter().enumerate() {
                    if i > 0 {
                        w.push_str(", ");
                    }
                    write!(w, "{l}")?;
                }
                writeln!(w, "], depth={depth})")?;
            }
            RegionKind::Cold => {
                writeln!(w, "cold")?;
            }
            RegionKind::EhScope {
                pad_inst,
                is_funclet,
            } => {
                if let Some((bb, pos)) = func.inst_position(*pad_inst) {
                    writeln!(w, "eh_scope(pad={bb}:{pos}, funclet={is_funclet})")?;
                } else {
                    writeln!(
                        w,
                        "eh_scope(pad_raw={}, funclet={is_funclet})",
                        pad_inst.raw()
                    )?;
                }
            }
        }
    }

    // Optional branch weights
    for &(bb, tw, fw) in &func.branch_weights {
        writeln!(w, "  branch_weight {bb}: {tw}, {fw}")?;
    }

    // Optional integer value ranges
    for &(vid, range) in &func.value_ranges {
        writeln!(w, "  value_range {vid}: [{}, {}]", range.lo, range.hi)?;
    }

    // Optional parameter dereferenceability metadata
    for &(param_idx, bytes, align) in &func.param_deref {
        writeln!(w, "  param_deref {param_idx}: {bytes}, {align}")?;
    }

    // Optional PGO profile metadata
    if let Some(entry) = func.pgo_entry_count {
        writeln!(w, "  pgo_entry {entry}")?;
    }
    if func.pgo_cfg_hash != 0 {
        writeln!(w, "  pgo_cfg_hash {}", func.pgo_cfg_hash)?;
    }
    for &(bb, count) in &func.pgo_block_counts {
        writeln!(w, "  pgo_block {bb}: {count}")?;
    }
    for &(src, dst, count) in &func.pgo_edge_counts {
        writeln!(w, "  pgo_edge {src} -> {dst}: {count}")?;
    }
    for &(bb, line) in &func.locs {
        writeln!(w, "  loc {bb}: {line}")?;
    }

    // Basic blocks
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        let blk = &func.blocks[bb_idx];
        w.push('\n');
        write!(w, "{bb}")?;
        if blk.region.is_valid() || blk.cold {
            w.push_str(" [");
            let mut first = true;
            if blk.region.is_valid() {
                write!(w, "region={}", blk.region)?;
                first = false;
            }
            if blk.cold {
                if !first {
                    w.push(' ');
                }
                w.push_str("cold");
            }
            w.push(']');
        }
        w.push_str(":\n");

        for inst_id in func.block_insts(bb) {
            let inst = func.insts[inst_id.index()];
            w.push_str("  ");
            write_inst(w, module, func, &inst)?;
            w.push('\n');
        }
    }

    w.push_str("}\n");
    Ok(())
}

fn write_int_flags(w: &mut String, op: Opcode, flags: InstFlags) {
    match op {
        Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Shl => {
            if flags == InstFlags::NONE {
                w.push_str(".wrap");
            } else {
                if flags.contains(InstFlags::NSW) {
                    w.push_str(".nsw");
                }
                if flags.contains(InstFlags::NUW) {
                    w.push_str(".nuw");
                }
            }
        }
        Opcode::Neg => {
            if flags.contains(InstFlags::NSW) {
                w.push_str(".nsw");
            } else {
                w.push_str(".wrap");
            }
        }
        Opcode::SDiv | Opcode::UDiv | Opcode::LShr | Opcode::AShr
            if flags.contains(InstFlags::EXACT) =>
        {
            w.push_str(".exact");
        }
        _ => {}
    }
}

fn write_fast_math_flags(w: &mut String, flags: InstFlags) {
    if flags == InstFlags::NONE {
        return;
    }
    w.push_str(" [");
    let mut first = true;
    let mut add = |name: &str, f: InstFlags| {
        if flags.contains(f) {
            if !first {
                w.push(' ');
            }
            first = false;
            w.push_str(name);
        }
    };
    add("nnan", InstFlags::FM_NNAN);
    add("ninf", InstFlags::FM_NINF);
    add("nsz", InstFlags::FM_NSZ);
    add("arcp", InstFlags::FM_ARCP);
    add("contract", InstFlags::FM_CONTRACT);
    add("reassoc", InstFlags::FM_REASSOC);
    w.push(']');
}

fn write_mem_flags(w: &mut String, flags: InstFlags) {
    if flags == InstFlags::NONE {
        return;
    }
    w.push_str(" [");
    let mut first = true;
    if flags.contains(InstFlags::VOLATILE) {
        w.push_str("volatile");
        first = false;
    }
    if flags.contains(InstFlags::NONTEMPORAL) {
        if !first {
            w.push(' ');
        }
        w.push_str("nontemporal");
    }
    w.push(']');
}

fn write_call_attrs(w: &mut String, fixed: Option<u16>, funclet: Option<ValueId>) {
    if fixed.is_none() && funclet.is_none() {
        return;
    }
    w.push_str(" [");
    let mut first = true;
    if let Some(fc) = fixed {
        let _ = write!(w, "fixed={fc}");
        first = false;
    }
    if let Some(ft) = funclet {
        if !first {
            w.push(' ');
        }
        let _ = write!(w, "funclet={ft}");
    }
    w.push(']');
}

#[allow(clippy::too_many_lines)]
fn write_inst(w: &mut String, module: &Module, func: &Function, inst: &Inst) -> core::fmt::Result {
    let ops = func.inst_raw_operands(inst);
    let mut res_ty = TypeId::VOID;
    if inst.result.is_valid() {
        if let Some(meta) = func.value_meta(inst.result) {
            res_ty = meta.ty;
            write!(w, "{}: {}", inst.result, meta.ty)?;
            write_value_flags(w, meta.flags);
            w.push_str(" = ");
        } else {
            write!(w, "{} = ", inst.result)?;
        }
    }

    match inst.op {
        Opcode::ConstInt => {
            let val = match func.aux_consts.get(inst.ops_start as usize) {
                Some(ConstData::Int(v)) => *v,
                _ => 0,
            };
            write!(w, "const.{res_ty} {val}")?;
        }
        Opcode::ConstFloat => {
            let bits = match func.aux_consts.get(inst.ops_start as usize) {
                Some(ConstData::Float(b)) => *b,
                _ => 0,
            };
            match res_ty {
                TypeId::F16 => write!(w, "const_float.f16 0x{:04x}", bits as u16)?,
                TypeId::F32 => write!(w, "const_float.f32 0x{:08x}", bits as u32)?,
                TypeId::F64 => write!(w, "const_float.f64 0x{:016x}", bits as u64)?,
                TypeId::F128 => write!(w, "const_float.f128 0x{:032x}", bits)?,
                _ => write!(w, "const_float.{res_ty} 0x{bits:x}")?,
            }
        }
        Opcode::ConstZero => w.push_str("const_zero"),
        Opcode::ConstUndef => w.push_str("undef"),
        Opcode::ConstPoison => w.push_str("poison"),
        Opcode::ConstVec => {
            w.push_str("const_vec [");
            if let Some(ConstData::Vec { bytes, len }) =
                func.aux_consts.get(inst.ops_start as usize)
            {
                for (i, b) in bytes[..(*len as usize).min(64)].iter().enumerate() {
                    if i > 0 {
                        w.push_str(", ");
                    }
                    write!(w, "{b}")?;
                }
            }
            w.push(']');
        }
        Opcode::Phi => {
            w.push_str("phi");
            let mut i = 0;
            while i + 1 < ops.len() {
                if i > 0 {
                    w.push(',');
                }
                write!(
                    w,
                    " [{}: {}]",
                    BlockId::new(ops[i]),
                    ValueId::new(ops[i + 1])
                )?;
                i += 2;
            }
        }
        Opcode::ExtractResult => {
            write!(w, "extract_result {}, {}", ValueId::new(ops[0]), inst.aux)?;
        }
        Opcode::Jump => write!(w, "jmp {}", BlockId::new(ops[0]))?,
        Opcode::Branch => write!(
            w,
            "br {}, {}, {}",
            ValueId::new(ops[0]),
            BlockId::new(ops[1]),
            BlockId::new(ops[2])
        )?,
        Opcode::Switch => {
            write!(
                w,
                "switch {}, default {} [",
                ValueId::new(ops[0]),
                BlockId::new(ops[1])
            )?;
            if let Some(sw) = func.aux_switches.get(inst.aux as usize) {
                for (i, &(k, bb)) in sw.cases.iter().enumerate() {
                    if i > 0 {
                        w.push_str(", ");
                    }
                    write!(w, "{k} -> {bb}")?;
                }
            }
            w.push(']');
        }
        Opcode::Return => {
            w.push_str("ret");
            for (i, &raw) in ops.iter().enumerate() {
                if i == 0 {
                    w.push(' ');
                } else {
                    w.push_str(", ");
                }
                write!(w, "{}", ValueId::new(raw))?;
            }
        }
        Opcode::Unreachable => w.push_str("unreachable"),
        Opcode::Trap => {
            let code = TrapCode::from_u16(inst.aux).unwrap_or(TrapCode::Abort);
            write!(w, "trap.{code}")?;
        }
        Opcode::Call => {
            let cd = &func.aux_calls[inst.aux as usize];
            w.push_str("call ");
            if let CallTarget::Direct(callee) = cd.target {
                write_func_sym(w, module, callee);
            }
            w.push('(');
            for (i, &raw) in ops.iter().enumerate() {
                if i > 0 {
                    w.push_str(", ");
                }
                write!(w, "{}", ValueId::new(raw))?;
            }
            w.push(')');
            write_call_attrs(w, cd.fixed_arg_count, cd.funclet);
        }
        Opcode::IndirectCall => {
            let cd = &func.aux_calls[inst.aux as usize];
            write!(w, "indirect_call {} ", ValueId::new(ops[0]))?;
            if let CallTarget::Indirect(ref sig) = cd.target {
                write_sig_inline(w, sig);
            }
            w.push_str(" (");
            for (i, &raw) in ops[1..].iter().enumerate() {
                if i > 0 {
                    w.push_str(", ");
                }
                write!(w, "{}", ValueId::new(raw))?;
            }
            w.push(')');
            write_call_attrs(w, cd.fixed_arg_count, cd.funclet);
        }
        Opcode::TailCall => {
            let cd = &func.aux_calls[inst.aux as usize];
            w.push_str("tail_call ");
            let args = match &cd.target {
                CallTarget::Direct(callee) => {
                    write_func_sym(w, module, *callee);
                    ops
                }
                CallTarget::Indirect(sig) => {
                    write!(w, "indirect {} ", ValueId::new(ops[0]))?;
                    write_sig_inline(w, sig);
                    w.push(' ');
                    &ops[1..]
                }
            };
            w.push('(');
            for (i, &raw) in args.iter().enumerate() {
                if i > 0 {
                    w.push_str(", ");
                }
                write!(w, "{}", ValueId::new(raw))?;
            }
            w.push(')');
            write_call_attrs(w, cd.fixed_arg_count, cd.funclet);
        }
        Opcode::Invoke => {
            let cd = &func.aux_calls[inst.aux as usize];
            let normal = BlockId::new(ops[0]);
            let unwind = BlockId::new(ops[1]);
            w.push_str("invoke ");
            let args = match &cd.target {
                CallTarget::Direct(callee) => {
                    write_func_sym(w, module, *callee);
                    &ops[2..]
                }
                CallTarget::Indirect(sig) => {
                    write!(w, "indirect {} ", ValueId::new(ops[2]))?;
                    write_sig_inline(w, sig);
                    w.push(' ');
                    &ops[3..]
                }
            };
            w.push('(');
            for (i, &raw) in args.iter().enumerate() {
                if i > 0 {
                    w.push_str(", ");
                }
                write!(w, "{}", ValueId::new(raw))?;
            }
            write!(w, ") to {normal} unwind {unwind}")?;
            write_call_attrs(w, cd.fixed_arg_count, cd.funclet);
        }
        Opcode::LandingPad => {
            w.push_str("landingpad");
            if let Some(EhAux::LandingPad {
                personality,
                is_cleanup,
                clauses,
            }) = func.aux_eh.get(inst.aux as usize)
            {
                w.push_str(" personality=");
                write_func_sym(w, module, *personality);
                write!(w, " cleanup={is_cleanup} [")?;
                for (i, cl) in clauses.iter().enumerate() {
                    if i > 0 {
                        w.push_str(", ");
                    }
                    match cl {
                        EhClause::Catch(g) => {
                            w.push_str("catch ");
                            write_global_ref(w, module, *g);
                        }
                        EhClause::CatchAll => w.push_str("catch_all"),
                        EhClause::Filter(gs) => {
                            w.push_str("filter [");
                            for (j, g) in gs.iter().enumerate() {
                                if j > 0 {
                                    w.push_str(", ");
                                }
                                write_global_ref(w, module, *g);
                            }
                            w.push(']');
                        }
                    }
                }
                w.push(']');
            }
        }
        Opcode::Resume => write!(w, "resume {}", ValueId::new(ops[0]))?,
        Opcode::CatchSwitch => {
            w.push_str("catchswitch");
            if let Some(EhAux::CatchSwitch {
                parent_pad,
                handlers,
                unwind_dest,
            }) = func.aux_eh.get(inst.aux as usize)
            {
                if let Some(p) = *parent_pad {
                    write!(w, " [parent={p}]")?;
                }
                w.push_str(" [handlers ");
                for (i, h) in handlers.iter().enumerate() {
                    if i > 0 {
                        w.push_str(", ");
                    }
                    write!(w, "{h}")?;
                }
                w.push(']');
                if let Some(u) = *unwind_dest {
                    write!(w, " [unwind {u}]")?;
                }
            }
        }
        Opcode::CatchPad => {
            write!(w, "catchpad {} [", ValueId::new(ops[0]))?;
            for (i, &raw) in ops[1..].iter().enumerate() {
                if i > 0 {
                    w.push_str(", ");
                }
                write!(w, "{}", ValueId::new(raw))?;
            }
            w.push(']');
        }
        Opcode::CleanupPad => {
            w.push_str("cleanuppad");
            let args = if inst.flags.contains(InstFlags::HAS_PARENT_PAD) {
                write!(w, " [parent={}]", ValueId::new(ops[0]))?;
                &ops[1..]
            } else {
                ops
            };
            w.push_str(" [");
            for (i, &raw) in args.iter().enumerate() {
                if i > 0 {
                    w.push_str(", ");
                }
                write!(w, "{}", ValueId::new(raw))?;
            }
            w.push(']');
        }
        Opcode::CatchRet => write!(
            w,
            "catchret {} to {}",
            ValueId::new(ops[0]),
            BlockId::new(ops[1])
        )?,
        Opcode::CleanupRet => {
            write!(w, "cleanupret {}", ValueId::new(ops[0]))?;
            if inst.flags.contains(InstFlags::HAS_UNWIND_DEST) {
                write!(w, " unwind {}", BlockId::new(ops[1]))?;
            }
        }

        // Integer & Bitwise binary ops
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
        | Opcode::VecAddSatS
        | Opcode::VecAddSatU
        | Opcode::VecSubSatS
        | Opcode::VecSubSatU
        | Opcode::VecSwizzle => {
            w.push_str(inst.op.as_str());
            write_int_flags(w, inst.op, inst.flags);
            write!(w, " {}, {}", ValueId::new(ops[0]), ValueId::new(ops[1]))?;
        }

        // Integer & Bitwise & SIMD unary ops + casts
        Opcode::Neg
        | Opcode::Not
        | Opcode::Clz
        | Opcode::Ctz
        | Opcode::Popcnt
        | Opcode::Bswap
        | Opcode::BitRev
        | Opcode::Trunc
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
        | Opcode::FPToUISat
        | Opcode::VecSplat
        | Opcode::VecReduceAdd
        | Opcode::VecReduceMin
        | Opcode::VecReduceMax
        | Opcode::VecReduceUMin
        | Opcode::VecReduceUMax
        | Opcode::VecReduceAnd
        | Opcode::VecReduceOr
        | Opcode::VecReduceXor
        | Opcode::VecPopcnt
        | Opcode::VecMovemask => {
            w.push_str(inst.op.as_str());
            write_int_flags(w, inst.op, inst.flags);
            write!(w, " {}", ValueId::new(ops[0]))?;
        }

        Opcode::AddOverflow | Opcode::SubOverflow | Opcode::MulOverflow => {
            let suffix = if inst.flags.contains(InstFlags::SIGNED) {
                "s"
            } else {
                "u"
            };
            write!(
                w,
                "{}.{suffix} {}, {}",
                inst.op,
                ValueId::new(ops[0]),
                ValueId::new(ops[1])
            )?;
        }
        Opcode::AddCarry | Opcode::SubBorrow => {
            write!(
                w,
                "{} {}, {}, {}",
                inst.op,
                ValueId::new(ops[0]),
                ValueId::new(ops[1]),
                ValueId::new(ops[2])
            )?;
        }
        Opcode::ICmp => {
            let pred = ICmpPred::from_u16(inst.aux).unwrap_or(ICmpPred::Eq);
            write!(
                w,
                "icmp.{pred} {}, {}",
                ValueId::new(ops[0]),
                ValueId::new(ops[1])
            )?;
        }
        Opcode::Select => {
            write!(
                w,
                "select {}, {}, {}",
                ValueId::new(ops[0]),
                ValueId::new(ops[1]),
                ValueId::new(ops[2])
            )?;
        }

        // Float binary / unary / ternary / cmp
        Opcode::FAdd
        | Opcode::FSub
        | Opcode::FMul
        | Opcode::FDiv
        | Opcode::FRem
        | Opcode::FMin
        | Opcode::FMax
        | Opcode::FCopySign => {
            write!(
                w,
                "{} {}, {}",
                inst.op,
                ValueId::new(ops[0]),
                ValueId::new(ops[1])
            )?;
            write_fast_math_flags(w, inst.flags);
        }
        Opcode::FNeg
        | Opcode::FAbs
        | Opcode::FSqrt
        | Opcode::FCeil
        | Opcode::FFloor
        | Opcode::FTrunc
        | Opcode::FRound => {
            write!(w, "{} {}", inst.op, ValueId::new(ops[0]))?;
            write_fast_math_flags(w, inst.flags);
        }
        Opcode::Fma => {
            write!(
                w,
                "fma {}, {}, {}",
                ValueId::new(ops[0]),
                ValueId::new(ops[1]),
                ValueId::new(ops[2])
            )?;
            write_fast_math_flags(w, inst.flags);
        }
        Opcode::FCmp => {
            let pred = FCmpPred::from_u16(inst.aux).unwrap_or(FCmpPred::Oeq);
            write!(
                w,
                "fcmp.{pred} {}, {}",
                ValueId::new(ops[0]),
                ValueId::new(ops[1])
            )?;
            write_fast_math_flags(w, inst.flags);
        }

        // Memory, Lifetimes & Atomics
        Opcode::AddrOfSlot => write!(w, "slot_addr {}", SlotId::new(ops[0]))?,
        Opcode::AddrOfGlobal => {
            w.push_str("global_addr ");
            if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                write_global_ref(w, module, GlobalRef::Func(FuncId::new(ops[0])));
            } else {
                write_global_ref(w, module, GlobalRef::Data(DataId::new(ops[0])));
            }
        }
        Opcode::PtrOffset => {
            write!(
                w,
                "ptr_offset {}, {}",
                ValueId::new(ops[0]),
                ValueId::new(ops[1])
            )?;
        }
        Opcode::Load => {
            write!(w, "load {}, align {}", ValueId::new(ops[0]), ops[1])?;
            write_mem_flags(w, inst.flags);
        }
        Opcode::Store => {
            write!(
                w,
                "store {}, {}, align {}",
                ValueId::new(ops[0]),
                ValueId::new(ops[1]),
                ops[2]
            )?;
            write_mem_flags(w, inst.flags);
        }
        Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => {
            write!(
                w,
                "{} {}, {}, {}, align {}",
                inst.op,
                ValueId::new(ops[0]),
                ValueId::new(ops[1]),
                ValueId::new(ops[2]),
                ops[3]
            )?;
            write_mem_flags(w, inst.flags);
        }
        Opcode::LifetimeStart => write!(w, "lifetime_start {}", SlotId::new(ops[0]))?,
        Opcode::LifetimeEnd => write!(w, "lifetime_end {}", SlotId::new(ops[0]))?,
        Opcode::AtomicLoad => {
            let ord = AtomicOrder::from_u8(inst.aux as u8).unwrap_or(AtomicOrder::SeqCst);
            write!(
                w,
                "atomic_load.{ord} {}, align {}",
                ValueId::new(ops[0]),
                ops[1]
            )?;
        }
        Opcode::AtomicStore => {
            let ord = AtomicOrder::from_u8(inst.aux as u8).unwrap_or(AtomicOrder::SeqCst);
            write!(
                w,
                "atomic_store.{ord} {}, {}, align {}",
                ValueId::new(ops[0]),
                ValueId::new(ops[1]),
                ops[2]
            )?;
        }
        Opcode::AtomicRmw => {
            let rmw = AtomicRmwOp::from_u16(inst.aux).unwrap_or(AtomicRmwOp::Xchg);
            let ord = inst.flags.atomic_order().unwrap_or(AtomicOrder::SeqCst);
            write!(
                w,
                "atomic_rmw.{rmw}.{ord} {}, {}, align {}",
                ValueId::new(ops[0]),
                ValueId::new(ops[1]),
                ops[2]
            )?;
        }
        Opcode::AtomicCmpXchg => {
            let succ = AtomicOrder::from_u8((inst.aux & 0xFF) as u8).unwrap_or(AtomicOrder::SeqCst);
            let fail = AtomicOrder::from_u8((inst.aux >> 8) as u8).unwrap_or(AtomicOrder::Relaxed);
            write!(w, "atomic_cmpxchg.{succ}.{fail}")?;
            if inst.flags.contains(InstFlags::WEAK) {
                w.push_str(" weak");
            }
            write!(
                w,
                " {}, {}, {}, align {}",
                ValueId::new(ops[0]),
                ValueId::new(ops[1]),
                ValueId::new(ops[2]),
                ops[3]
            )?;
        }
        Opcode::Fence => {
            let ord = AtomicOrder::from_u8(inst.aux as u8).unwrap_or(AtomicOrder::SeqCst);
            write!(w, "fence.{ord}")?;
            if inst.flags.contains(InstFlags::SINGLE_THREAD) {
                w.push_str(" single_thread");
            }
        }
        Opcode::Prefetch => {
            let rw = if (inst.aux & 1) != 0 { "write" } else { "read" };
            let loc = (inst.aux >> 1) & 3;
            write!(w, "prefetch.{rw} {}, {loc}", ValueId::new(ops[0]))?;
        }
        Opcode::MemSize => {
            write!(w, "mem_size {}", inst.aux)?;
        }
        Opcode::MemGrow => {
            write!(w, "mem_grow {}, {}", ValueId::new(ops[0]), inst.aux)?;
        }
        Opcode::AtomicWait => {
            write!(
                w,
                "atomic_wait {}, {}, {}, align {}",
                ValueId::new(ops[0]),
                ValueId::new(ops[1]),
                ValueId::new(ops[2]),
                ops[3]
            )?;
        }
        Opcode::AtomicNotify => {
            write!(
                w,
                "atomic_notify {}, {}, align {}",
                ValueId::new(ops[0]),
                ValueId::new(ops[1]),
                ops[2]
            )?;
        }
        Opcode::WasmSimd => {
            let sub = WasmSimdOp::from_u16(inst.aux)
                .map_or("unknown", WasmSimdOp::as_str);
            write!(w, "wasm_simd.{sub}")?;
            for (i, &raw) in ops.iter().enumerate() {
                if i == 0 {
                    w.push(' ');
                } else {
                    w.push_str(", ");
                }
                write!(w, "{}", ValueId::new(raw))?;
            }
        }
        Opcode::SveOp => {
            if let Some(sve) = func.aux_sve.get(inst.aux as usize) {
                let pm = SveData::pred_mode_str(sve.pred_mode).unwrap_or("none");
                write!(
                    w,
                    "sve_op(op={}, pred={pm}, flags={}, imm={}) (",
                    sve.op, sve.flags, sve.imm
                )?;
            } else {
                w.push_str("sve_op(op=0, pred=none, flags=0, imm=0) (");
            }
            for (i, &raw) in ops.iter().enumerate() {
                if i > 0 {
                    w.push_str(", ");
                }
                write!(w, "{}", ValueId::new(raw))?;
            }
            w.push(')');
        }
        Opcode::VaStart => {
            write!(w, "va_start {}", ValueId::new(ops[0]))?;
        }

        // Remaining SIMD ops
        Opcode::VecExtractLane => {
            write!(w, "vec_extract {}, {}", ValueId::new(ops[0]), inst.aux)?;
        }
        Opcode::VecInsertLane => {
            write!(
                w,
                "vec_insert {}, {}, {}",
                ValueId::new(ops[0]),
                inst.aux,
                ValueId::new(ops[1])
            )?;
        }
        Opcode::VecShuffle => {
            write!(
                w,
                "vec_shuffle {}, {}, [",
                ValueId::new(ops[0]),
                ValueId::new(ops[1])
            )?;
            if let Some(sm) = func.aux_shuffles.get(inst.aux as usize) {
                for (i, &l) in sm.as_slice().iter().enumerate() {
                    if i > 0 {
                        w.push_str(", ");
                    }
                    write!(w, "{l}")?;
                }
            }
            w.push(']');
        }
        Opcode::VecSDot | Opcode::VecUDot | Opcode::VecSadZero => {
            w.push_str(inst.op.as_str());
            for (i, &raw) in ops.iter().enumerate() {
                if i == 0 {
                    w.push(' ');
                } else {
                    w.push_str(", ");
                }
                write!(w, "{}", ValueId::new(raw))?;
            }
        }
        Opcode::VecSelect => {
            w.push_str("vec_select");
            if inst.flags.contains(InstFlags::MSB_SELECT) {
                w.push_str(" msb");
            }
            write!(
                w,
                " {}, {}, {}",
                ValueId::new(ops[0]),
                ValueId::new(ops[1]),
                ValueId::new(ops[2])
            )?;
        }
        Opcode::VecMaskedLoad => {
            write!(
                w,
                "vec_masked_load {}, {}, {}, align {}",
                ValueId::new(ops[0]),
                ValueId::new(ops[1]),
                ValueId::new(ops[2]),
                ops[3]
            )?;
        }
        Opcode::VecMaskedStore => {
            write!(
                w,
                "vec_masked_store {}, {}, {}, align {}",
                ValueId::new(ops[0]),
                ValueId::new(ops[1]),
                ValueId::new(ops[2]),
                ops[3]
            )?;
        }

        // Inline Assembly
        Opcode::InlineAsm | Opcode::InlineAsmBr => {
            if inst.op == Opcode::InlineAsmBr {
                w.push_str("inline_asm_br ");
            } else {
                w.push_str("inline_asm ");
            }
            if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                write_escaped_str(w, &asm.template);
                w.push_str(" [operands (");
                for (i, op) in asm.operands.iter().enumerate() {
                    if i > 0 {
                        w.push_str(", ");
                    }
                    match op {
                        AsmOperandKind::In { constraint, value } => {
                            w.push_str("in(");
                            write_escaped_str(w, constraint);
                            write!(w, ", {value})")?;
                        }
                        AsmOperandKind::Out { constraint, ty } => {
                            w.push_str("out(");
                            write_escaped_str(w, constraint);
                            write!(w, ", {ty})")?;
                        }
                        AsmOperandKind::InOut {
                            constraint,
                            in_value,
                            out_ty,
                        } => {
                            w.push_str("inout(");
                            write_escaped_str(w, constraint);
                            write!(w, ", {in_value}, {out_ty})")?;
                        }
                        AsmOperandKind::LateOut { constraint, ty } => {
                            w.push_str("lateout(");
                            write_escaped_str(w, constraint);
                            write!(w, ", {ty})")?;
                        }
                        AsmOperandKind::InLateOut {
                            constraint,
                            in_value,
                            out_ty,
                        } => {
                            w.push_str("inlateout(");
                            write_escaped_str(w, constraint);
                            write!(w, ", {in_value}, {out_ty})")?;
                        }
                        AsmOperandKind::Sym(g) => {
                            w.push_str("sym(");
                            write_global_ref(w, module, *g);
                            w.push(')');
                        }
                        AsmOperandKind::Const(v) => {
                            write!(w, "const({v})")?;
                        }
                        AsmOperandKind::Label(idx) => {
                            write!(w, "label({idx})")?;
                        }
                    }
                }
                w.push_str("), clobbers (");
                for (i, cl) in asm.clobbers.iter().enumerate() {
                    if i > 0 {
                        w.push_str(", ");
                    }
                    write_escaped_str(w, cl);
                }
                w.push_str("), options (");
                let mut first = true;
                let mut add_opt = |name: &str, enabled: bool| {
                    if enabled {
                        if !first {
                            w.push_str(", ");
                        }
                        first = false;
                        w.push_str(name);
                    }
                };
                add_opt("pure", asm.options.pure_asm);
                add_opt("nomem", asm.options.nomem);
                add_opt("readonly", asm.options.readonly);
                add_opt("preserves_flags", asm.options.preserves_flags);
                add_opt("noreturn", asm.options.noreturn);
                add_opt("nostack", asm.options.nostack);
                add_opt("att_syntax", asm.options.att_syntax);
                add_opt("may_unwind", asm.options.may_unwind);
                w.push_str(")]");
            }
            if inst.op == Opcode::InlineAsmBr {
                let ft = ops.first().copied().map(BlockId::new).unwrap_or(BlockId::INVALID);
                if ft.is_valid() {
                    write!(w, " to {ft}")?;
                } else {
                    w.push_str(" to noreturn");
                }
                if ops.len() > 1 {
                    w.push_str(" [labels (");
                    for (i, &raw) in ops[1..].iter().enumerate() {
                        if i > 0 {
                            w.push_str(", ");
                        }
                        write!(w, "{}", BlockId::new(raw))?;
                    }
                    w.push_str(")]");
                }
            }
        }
    }
    Ok(())
}
