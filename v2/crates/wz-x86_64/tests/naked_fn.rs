//! End-to-end tests for `CallingConv::Naked` in `wz-x86_64`.
//!
//! Covers:
//! - Exact byte-for-byte emission across Win64 COFF, Linux ELF, and macOS Mach-O (zero
//!   prologue, zero epilogue, zero `ud2`, zero `patchable_min_prefix` NOP padding).
//! - Minimal/empty platform unwind metadata and `wz-obj` object emission on all 3 formats.
//! - `Opcode::Return` in naked functions emitting zero extra compiler `ret` / epilogue bytes.
//! - Direct emitter suppression of `MKind::Trap { code: TrapCode::Unreachable }`.
//! - Free use of scratch (`r11`) and callee-saved (`rbx`) GPRs, `const` operands, `meta`
//!   naked overrides, and trivial `Jump` / constant `Branch` blocks.
//! - Fail-closed rejection of non-asm IR instructions, stack-slot ops, non-constant branches,
//!   and register-allocated inline-asm operands.
//! - Native Win64 linking & hardware execution calling `CallingConv::Naked` functions from
//!   a normal Win64 caller.

use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, FunctionBuilder, FunctionMeta, Module, ModuleBuilder,
    Signature, TrapCode, TypeId, verify_module,
};
use wz_obj::{
    DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule, ObjectOptions, SymbolDecl,
    SymbolKind, UnwindRecord, Visibility as ObjVisibility, write_object,
};
use wz_regalloc::PRegSet;
use wz_target::{CallingConv, ObjectFormat, TargetSpec, X86_64Features};
use wz_x86_64::abi::AbiKind;
use wz_x86_64::emit::{EmitConfig, emit_function};
use wz_x86_64::frame::FrameLayout;
use wz_x86_64::regs::win64_env;
use wz_x86_64::vcode::{MKind, VCode};
use wz_x86_64::{CompiledModule, ModuleCtx, SymRef, compile_module};

/// Exact machine code for `mov eax, 42; ret` (`b8 2a 00 00 00 c3`).
const MOV_EAX_42_RET: [u8; 6] = [0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3];

fn compile_single(m: &Module, patchable_min_prefix: usize) -> CompiledModule {
    verify_module(m).expect("naked module must verify");
    let func_syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: func_syms.len() as u32,
        pic: true,
        emit_debug: true,
        verify_regalloc: true,
        patchable_min_prefix,
    };
    compile_module(m, &ctx).expect("wz-x86_64 must compile naked module")
}

fn emit_object_bytes(ir: &Module, compiled: &CompiledModule) -> Vec<u8> {
    let mut obj = ObjectModule::new(ir.target);
    for (idx, entry) in ir.func_index.iter().enumerate() {
        let id = ObjSymbolId(idx as u32);
        if let wz_ir::FuncEntry::Defined(fi) = *entry {
            let f = &ir.functions[fi as usize];
            let cf = compiled
                .functions
                .iter()
                .find(|c| c.func == f.id)
                .expect("compiled func");
            obj.functions.push(DefinedFunction {
                symbol: SymbolDecl {
                    id,
                    name: f.name.clone(),
                    linkage: ObjLinkage::Global,
                    visibility: ObjVisibility::Default,
                    kind: SymbolKind::Function,
                    weak_import: false,
                    verbatim_name: false,
                },
                bytes: cf.bytes.clone(),
                align: cf.align,
                relocs: cf.relocs.clone(),
                unwind: Some(cf.unwind.clone()),
                cold: false,
                address_significant: true,
                comdat: None,
                section_override: None,
                line_entries: Vec::new(),
                local_vars: Vec::new(),
            });
        }
    }
    write_object(&ir.target, &obj, &ObjectOptions::default())
        .expect("wz_obj::write_object must succeed for naked function")
}

#[test]
fn naked_inline_asm_unreachable_emits_exact_bytes_across_all_targets() {
    let targets = [
        ("x86_64-pc-windows-msvc", ObjectFormat::Coff),
        ("x86_64-unknown-linux-gnu", ObjectFormat::Elf),
        ("x86_64-apple-darwin", ObjectFormat::MachO),
    ];

    for (triple, expected_fmt) in targets {
        let target = TargetSpec::parse(triple).unwrap();
        assert_eq!(target.object_format(), expected_fmt);

        // Include pointer and narrow integer params to ensure naked lowering emits zero
        // incoming-parameter setup or canonicalization instructions.
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "naked_ret_42",
            vec![TypeId::PTR, TypeId::I8],
            vec![TypeId::I32],
            CallingConv::Naked,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let _ = fb.inline_asm(
                AsmData {
                    template: "mov eax, 42; ret".into(),
                    operands: Vec::new(),
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        noreturn: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::VOID,
            );
            fb.unreachable();
            fb.finish();
        }
        let m = mb.finish();

        // Must emit exact user bytes even with non-zero `patchable_min_prefix` (5 and 14).
        for prefix in [0usize, 5, 14] {
            let compiled = compile_single(&m, prefix);
            let cf = &compiled.functions[0];
            assert_eq!(
                cf.bytes, MOV_EAX_42_RET,
                "{triple} (prefix={prefix}): naked fn must emit ONLY `mov eax, 42; ret` (no prologue, epilogue, ud2, or NOP prefix)"
            );
            assert!(cf.relocs.is_empty());

            match expected_fmt {
                ObjectFormat::Coff => {
                    assert_eq!(
                        cf.unwind,
                        UnwindRecord::Win64Unwind {
                            begin_offset: 0,
                            prolog_size: 0,
                            frame_reg: 0,
                            frame_offset: 0,
                            codes: Vec::new(),
                            handler: None,
                            eh_handler: false,
                            unwind_handler: false,
                            seh_func_info: None,
                            chained_parent: None,
                        },
                        "{triple}: Win64 naked unwind record must be empty leaf"
                    );
                }
                ObjectFormat::Elf | ObjectFormat::MachO => {
                    assert_eq!(
                        cf.unwind,
                        UnwindRecord::DwarfCfi {
                            cfi_ops: Vec::new(),
                            lsda: None,
                            personality: None,
                        },
                        "{triple}: DWARF CFI naked unwind record must have empty ops"
                    );
                }
                ObjectFormat::Wasm => unreachable!(),
            }

            let obj_bytes = emit_object_bytes(&m, &compiled);
            assert!(!obj_bytes.is_empty(), "{triple}: empty object output");
        }
    }
}

#[test]
fn naked_meta_override_with_c_signature_and_const_operand() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut meta = FunctionMeta::new(target.features);
    meta.calling_conv = CallingConv::Naked;

    let mut module = Module::new(target);
    // Match the wz-mir pattern: source-level C signature with `meta.calling_conv = Naked`.
    let fid = module.define_function(
        "naked_meta_const",
        Signature::new(vec![TypeId::PTR], vec![TypeId::I32], CallingConv::C),
        Some(meta),
    );
    let f = module.defined_func_mut(fid).unwrap();
    let entry = f.create_block();
    let mut fb = FunctionBuilder::new(f);
    fb.switch_to_block(entry);
    let _ = fb.inline_asm(
        AsmData {
            template: "mov eax, ${0}\nret".into(),
            operands: vec![AsmOperandKind::Const(42)],
            clobbers: Vec::new(),
            options: AsmOptions {
                noreturn: true,
                ..AsmOptions::default()
            },
        },
        TypeId::VOID,
    );
    fb.unreachable();
    fb.finish();

    let compiled = compile_single(&module, 5);
    assert_eq!(compiled.functions[0].bytes, MOV_EAX_42_RET);
}

#[test]
fn naked_opcode_return_emits_no_extra_compiler_ret() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();

    // Case 1: Void naked function with `mov eax, 42; ret` followed by `Opcode::Return`.
    {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("naked_void_ret", vec![], vec![], CallingConv::Naked);
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let _ = fb.inline_asm(
            AsmData {
                template: "mov eax, 42; ret".into(),
                operands: Vec::new(),
                clobbers: Vec::new(),
                options: AsmOptions::default(),
            },
            TypeId::VOID,
        );
        fb.ret(&[]);
        fb.finish();
        let m = mb.finish();
        let compiled = compile_single(&m, 5);
        assert_eq!(
            compiled.functions[0].bytes, MOV_EAX_42_RET,
            "Opcode::Return in naked fn must NOT append an extra 0xC3 `ret`"
        );
    }

    // Case 2: Single `nop` + `Opcode::Return` must emit ONLY `[0x90]` (zero `0xC3`).
    {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("naked_nop_ret", vec![], vec![], CallingConv::Naked);
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let _ = fb.inline_asm(
            AsmData {
                template: "nop".into(),
                operands: Vec::new(),
                clobbers: Vec::new(),
                options: AsmOptions::default(),
            },
            TypeId::VOID,
        );
        fb.ret(&[]);
        fb.finish();
        let m = mb.finish();
        let compiled = compile_single(&m, 5);
        assert_eq!(
            compiled.functions[0].bytes,
            vec![0x90],
            "Opcode::Return in naked fn must emit zero bytes"
        );
    }

    // Case 3: Non-void return signature with dummy `ConstUndef` operand to `Opcode::Return`.
    {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "naked_i32_ret",
            vec![TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Naked,
        );
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let _ = fb.inline_asm(
            AsmData {
                template: "mov eax, 42; ret".into(),
                operands: Vec::new(),
                clobbers: Vec::new(),
                options: AsmOptions::default(),
            },
            TypeId::VOID,
        );
        let dummy = fb.const_undef(TypeId::I32);
        fb.ret(&[dummy]);
        fb.finish();
        let m = mb.finish();
        let compiled = compile_single(&m, 5);
        assert_eq!(
            compiled.functions[0].bytes, MOV_EAX_42_RET,
            "dummy Return value in naked fn must emit zero mov/xor/ret instructions"
        );
    }
}

#[test]
fn naked_emitter_suppresses_trap_unreachable_and_patchable_prefix() {
    let mut vcode = VCode::new();
    let b0 = vcode.begin_block(0);
    vcode.push_inst(
        MKind::Trap {
            code: TrapCode::Unreachable,
        },
        &[],
    );
    vcode.end_block(b0, &[]);
    vcode.finalize_preds();

    let features = X86_64Features::baseline();
    let env = win64_env(features, false);
    let alloc = wz_regalloc::allocate(&vcode, &env).expect("regalloc");
    let frame = FrameLayout::compute_with_cc(
        AbiKind::Win64,
        CallingConv::Naked,
        &[],
        &alloc.spill_slots,
        PRegSet::empty(),
        false,
        0,
        true,
        false,
    );
    assert!(frame.is_naked);

    let cfg = EmitConfig {
        format: ObjectFormat::Coff,
        pic: true,
        features,
        patchable_min_prefix: 5,
        chkstk_sym: None,
        returns_wide_avx: false,
        emit_debug: false,
        opt_size: false,
        external_const_pool: false,
    };
    let emitted = emit_function(&vcode, &alloc, &frame, &cfg).expect("emit_function");
    assert!(
        emitted.bytes.is_empty(),
        "MKind::Trap(Unreachable) in naked fn must emit zero bytes (got {:02x?})",
        emitted.bytes
    );
}

#[test]
fn naked_allows_r11_callee_saved_and_trivial_control_flow() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "naked_r11_rbx",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Naked,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb0 = fb.create_block();
        let bb1 = fb.create_block();
        let bb2 = fb.create_block();
        let dead_bb = fb.create_block();

        fb.switch_to_block(bb0);
        let always_true = fb.const_int(TypeId::I1, 1);
        fb.branch(always_true, bb1, dead_bb);

        fb.switch_to_block(dead_bb);
        fb.unreachable();

        fb.switch_to_block(bb1);
        fb.jump(bb2);

        fb.switch_to_block(bb2);
        let _ = fb.inline_asm(
            AsmData {
                template: "push rbx\nmov r11, rcx\nmov rbx, rdx\nadd r11, rbx\nmov rax, r11\npop rbx\nret".into(),
                operands: Vec::new(),
                clobbers: Vec::new(),
                options: AsmOptions {
                    noreturn: true,
                    ..AsmOptions::default()
                },
            },
            TypeId::VOID,
        );
        fb.unreachable();
        fb.finish();
    }
    let m = mb.finish();
    let compiled = compile_single(&m, 5);
    let bytes = &compiled.functions[0].bytes;
    // Must start directly with `push rbx` (0x53) and end with `pop rbx; ret` (0x5B, 0xC3),
    // with zero extra compiler pushes/pops/jumps/ud2.
    assert_eq!(bytes.first(), Some(&0x53), "must start with user `push rbx`: {bytes:02x?}");
    assert_eq!(
        &bytes[bytes.len() - 2..],
        &[0x5B, 0xC3],
        "must end with user `pop rbx; ret`: {bytes:02x?}"
    );
    assert_eq!(
        bytes.iter().filter(|&&b| b == 0x53).count(),
        1,
        "compiler must not emit an extra `push rbx`"
    );
}

#[test]
fn naked_fails_closed_on_non_asm_ir_and_register_operands() {
    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let compile_err = |m: &Module| {
        verify_module(m).expect("negative test IR must verify");
        let syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
        let ctx = ModuleCtx {
            func_syms: &syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: syms.len() as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        };
        compile_module(m, &ctx)
    };

    // 1. Non-asm arithmetic (`Opcode::Add`).
    {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "bad_add",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Naked,
        );
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p0 = fb.param(0);
        let p1 = fb.param(1);
        let sum = fb.add(p0, p1);
        fb.ret(&[sum]);
        fb.finish();
        assert!(compile_err(&mb.finish()).is_err(), "Add in naked fn must fail closed");
    }

    // 2. Stack slot access (`Opcode::AddrOfSlot` / `Store`).
    {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("bad_slot", vec![], vec![], CallingConv::Naked);
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        let slot = fb.create_slot(8, 8);
        fb.switch_to_block(bb);
        let ptr = fb.addr_of_slot(slot);
        let zero = fb.const_int(TypeId::I64, 0);
        fb.store(ptr, zero, 8);
        fb.ret(&[]);
        fb.finish();
        assert!(
            compile_err(&mb.finish()).is_err(),
            "stack slot store in naked fn must fail closed"
        );
    }

    // 3. Register operand (`AsmOperandKind::In`) inside naked `InlineAsm`.
    {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("bad_reg_op", vec![TypeId::I64], vec![], CallingConv::Naked);
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p0 = fb.param(0);
        let _ = fb.inline_asm(
            AsmData {
                template: "mov rax, {0}\nret".into(),
                operands: vec![AsmOperandKind::In {
                    constraint: "reg".into(),
                    value: p0,
                }],
                clobbers: Vec::new(),
                options: AsmOptions {
                    noreturn: true,
                    ..AsmOptions::default()
                },
            },
            TypeId::VOID,
        );
        fb.unreachable();
        fb.finish();
        assert!(
            compile_err(&mb.finish()).is_err(),
            "register operand in naked inline_asm must fail closed"
        );
    }

    // 4. Non-constant conditional branch on parameter.
    {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("bad_branch", vec![TypeId::I1], vec![], CallingConv::Naked);
        let mut fb = mb.build_function(fid);
        let b0 = fb.create_block();
        let b1 = fb.create_block();
        let b2 = fb.create_block();
        fb.switch_to_block(b0);
        let cond = fb.param(0);
        fb.branch(cond, b1, b2);
        fb.switch_to_block(b1);
        fb.unreachable();
        fb.switch_to_block(b2);
        fb.unreachable();
        fb.finish();
        assert!(
            compile_err(&mb.finish()).is_err(),
            "non-constant conditional branch in naked fn must fail closed"
        );
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod native_win64 {
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::atomic::{AtomicU64, Ordering};

    use wz_ir::{
        AsmData, AsmOperandKind, AsmOptions, ICmpPred, Linkage, Module, ModuleBuilder, TypeId,
        verify_module,
    };
    use wz_obj::{
        DefinedFunction, Linkage as ObjLinkage, ObjSymbolId, ObjectModule, ObjectOptions,
        SymbolDecl, SymbolKind, Visibility as ObjVisibility, write_object,
    };
    use wz_target::{CallingConv, TargetSpec};
    use wz_x86_64::{ModuleCtx, SymRef, compile_module};

    use super::MOV_EAX_42_RET;

    static UNIQUE_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_temp_dir(tag: &str) -> TempDirGuard {
        let n = UNIQUE_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "wz_x86_64_naked_fn_{}_{}_{}",
            tag,
            std::process::id(),
            n
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        TempDirGuard(dir)
    }

    fn link_and_run_win64(tag: &str, ir: &Module) -> (i32, wz_x86_64::CompiledModule) {
        verify_module(ir).expect("IR must verify");
        let num_funcs = ir.func_index.len();
        let func_syms: Vec<SymRef> = (0..num_funcs as u32).map(SymRef).collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: num_funcs as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 5,
        };
        let compiled = compile_module(ir, &ctx).expect("compile_module");

        let mut obj = ObjectModule::new(ir.target);
        for (idx, entry) in ir.func_index.iter().enumerate() {
            let id = ObjSymbolId(func_syms[idx].0);
            if let wz_ir::FuncEntry::Defined(fi) = *entry {
                let f = &ir.functions[fi as usize];
                let cf = compiled
                    .functions
                    .iter()
                    .find(|c| c.func == f.id)
                    .expect("compiled func");
                let linkage = match f.meta.linkage {
                    Linkage::Internal | Linkage::Private => ObjLinkage::Local,
                    _ => ObjLinkage::Global,
                };
                obj.functions.push(DefinedFunction {
                    symbol: SymbolDecl {
                        id,
                        name: f.name.clone(),
                        linkage,
                        visibility: ObjVisibility::Default,
                        kind: SymbolKind::Function,
                        weak_import: false,
                        verbatim_name: false,
                    },
                    bytes: cf.bytes.clone(),
                    align: cf.align,
                    relocs: cf.relocs.clone(),
                    unwind: Some(cf.unwind.clone()),
                    cold: false,
                    address_significant: true,
                    comdat: None,
                    section_override: None,
                    line_entries: Vec::new(),
                    local_vars: Vec::new(),
                });
            }
        }
        let coff = write_object(&ir.target, &obj, &ObjectOptions::default()).expect("write_object");

        let dir = make_temp_dir(tag);
        let obj_path = dir.0.join("test.obj");
        let exe_path = dir.0.join("test.exe");
        std::fs::write(&obj_path, &coff).expect("write test.obj");

        let link = Command::new("link.exe")
            .arg("/NOLOGO")
            .arg("/SUBSYSTEM:CONSOLE")
            .arg("/INCREMENTAL:NO")
            .arg(format!("/OUT:{}", exe_path.display()))
            .arg(&obj_path)
            .arg("libcmt.lib")
            .arg("libvcruntime.lib")
            .arg("libucrt.lib")
            .arg("kernel32.lib")
            .output()
            .expect("invoke MSVC link.exe");
        assert!(
            link.status.success(),
            "MSVC link.exe failed ({tag}):\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&link.stdout),
            String::from_utf8_lossy(&link.stderr)
        );

        let run = Command::new(&exe_path).output().expect("execute test.exe");
        (run.status.code().expect("exit code"), compiled)
    }

    #[test]
    fn win64_caller_invokes_naked_functions_and_verifies_return_values() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // 1. Zero-arg naked function returning 42.
        let naked_42 = mb.declare_function(
            "naked_const_42",
            vec![],
            vec![TypeId::I32],
            CallingConv::Naked,
        );
        {
            let mut fb = mb.build_function(naked_42);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let _ = fb.inline_asm(
                AsmData {
                    template: "mov eax, 42; ret".into(),
                    operands: Vec::new(),
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        noreturn: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::VOID,
            );
            fb.unreachable();
            fb.finish();
        }

        // 2. Win64 2-arg naked function adding `(rcx, rdx)` via `r11`.
        let naked_add = mb.declare_function(
            "naked_add_win64",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Naked,
        );
        {
            let mut fb = mb.build_function(naked_add);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let _ = fb.inline_asm(
                AsmData {
                    template: "mov r11, rcx\nadd r11, rdx\nmov rax, r11\nret".into(),
                    operands: Vec::new(),
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        noreturn: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::VOID,
            );
            fb.unreachable();
            fb.finish();
        }

        // 3. Naked function manually saving/restoring callee-saved `rbx` and using `const`.
        let naked_sub_const = mb.declare_function(
            "naked_sub_const",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Naked,
        );
        {
            let mut fb = mb.build_function(naked_sub_const);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let _ = fb.inline_asm(
                AsmData {
                    template: "push rbx\nmov rbx, rcx\nsub rbx, ${0}\nmov rax, rbx\npop rbx\nret"
                        .into(),
                    operands: vec![AsmOperandKind::Const(8)],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        noreturn: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::VOID,
            );
            fb.unreachable();
            fb.finish();
        }

        // Normal Win64 `main() -> i32`: calls all three naked functions and returns 0 on match.
        let main_id = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::Win64);
        {
            let mut fb = mb.build_function(main_id);
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let ok = fb.create_block();
            let fail1 = fb.create_block();
            let fail2 = fb.create_block();
            let fail3 = fb.create_block();

            fb.switch_to_block(b0);
            let r1 = fb
                .call(naked_42, &[], TypeId::I32, None, None)
                .expect("i32 return");
            let exp1 = fb.const_int(TypeId::I32, 42);
            let c1 = fb.icmp(ICmpPred::Eq, r1, exp1);
            fb.branch(c1, b1, fail1);

            fb.switch_to_block(b1);
            let a = fb.const_int(TypeId::I64, 100);
            let b = fb.const_int(TypeId::I64, 23);
            let r2 = fb
                .call(naked_add, &[a, b], TypeId::I64, None, None)
                .expect("i64 return");
            let exp2 = fb.const_int(TypeId::I64, 123);
            let c2 = fb.icmp(ICmpPred::Eq, r2, exp2);
            fb.branch(c2, b2, fail2);

            fb.switch_to_block(b2);
            let x = fb.const_int(TypeId::I64, 50);
            let r3 = fb
                .call(naked_sub_const, &[x], TypeId::I64, None, None)
                .expect("i64 return");
            let exp3 = fb.const_int(TypeId::I64, 42);
            let c3 = fb.icmp(ICmpPred::Eq, r3, exp3);
            fb.branch(c3, ok, fail3);

            fb.switch_to_block(ok);
            let zero = fb.const_int(TypeId::I32, 0);
            fb.ret(&[zero]);

            fb.switch_to_block(fail1);
            let e1 = fb.const_int(TypeId::I32, 1);
            fb.ret(&[e1]);

            fb.switch_to_block(fail2);
            let e2 = fb.const_int(TypeId::I32, 2);
            fb.ret(&[e2]);

            fb.switch_to_block(fail3);
            let e3 = fb.const_int(TypeId::I32, 3);
            fb.ret(&[e3]);
            fb.finish();
        }

        let ir = mb.finish();
        let (exit_code, compiled) = link_and_run_win64("live_exec", &ir);
        assert_eq!(
            compiled.functions[0].bytes, MOV_EAX_42_RET,
            "naked_const_42 must emit exact 6 bytes even under patchable_min_prefix=5"
        );
        assert_eq!(exit_code, 0, "native Win64 naked_fn execution failed (code={exit_code})");
    }
}
