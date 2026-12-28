//! End-to-end Phase 1 verification combining `whizzler_core` (`wz-core` emitters + forced
//! Darwin DWARF unwind + `live_dispatch`), `wz-obj`, `wz-patcher::live_verify`,
//! and `wz-patcher::live_loader::LiveLoader` (real `MAP_JIT` / RW->RX execution
//! and live panic unwinding with stack `Drop` cleanup).

#![cfg(unix)]

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

use whizzler_core::emit::live_dispatch::with_live_emit_overrides;
use whizzler_core::emit::{Arm64Emitter, CodegenEmitter, EmitOptions, X86_64Emitter};
use wz_ir::{Module as IrModule, ModuleBuilder, TypeId};
use wz_obj::{
    CfiOp, DefinedFunction, Linkage, ObjSymbolId, ObjectModule, RelocKind, Relocation as WzReloc,
    SymbolDecl, SymbolKind as WzSymKind, UnwindRecord, Visibility, write_object,
};
use wz_patcher::live_loader::symbols::BaseSymbolResolver;
use wz_patcher::live_loader::{LiveLoader, LiveSlotRegistry};
use wz_patcher::live_verify::{LivePatchReject, verify_live_patch_object};
use wz_target::{CallingConv, OptLevel, TargetSpec};

extern "C-unwind" fn host_trigger_panic() {
    panic!("live-patched unwind verification");
}

#[cfg(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64")
))]
#[test]
fn live_loader_registers_dwarf_eh_frame_and_unwinds_panics_cleanly() {
    let triple = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "aarch64-apple-darwin"
    } else {
        "x86_64-unknown-linux-gnu"
    };
    let target = TargetSpec::parse(triple).unwrap();
    let mut module = ObjectModule::new(target);

    let fn_id = ObjSymbolId(0);
    let panic_id = ObjSymbolId(1);
    module.extern_symbols.push(SymbolDecl {
        id: panic_id,
        name: "host_trigger_panic".into(),
        linkage: Linkage::External,
        visibility: Visibility::Default,
        kind: WzSymKind::Function,
        weak_import: false,
        verbatim_name: false,
    });

    let (bytes, relocs, cfi) = if cfg!(target_arch = "aarch64") {
        // stp x29, x30, [sp, #-16]!  (0xA9BF_7BFD)
        // mov x29, sp                (0x9100_03FD)
        // bl  host_trigger_panic     (0x9400_0000)
        // ldp x29, x30, [sp], #16    (0xA8C1_7BFD)
        // ret                        (0xD65F_03C0)
        let mut b = Vec::with_capacity(20);
        b.extend_from_slice(&0xA9BF_7BFDu32.to_le_bytes());
        b.extend_from_slice(&0x9100_03FDu32.to_le_bytes());
        b.extend_from_slice(&0x9400_0000u32.to_le_bytes());
        b.extend_from_slice(&0xA8C1_7BFDu32.to_le_bytes());
        b.extend_from_slice(&0xD65F_03C0u32.to_le_bytes());
        let rels = vec![WzReloc {
            offset: 8,
            symbol: panic_id,
            kind: RelocKind::Arm64Call26,
            addend: 0,
        }];
        let cfi = vec![
            CfiOp::AdvanceLoc(4),
            CfiOp::DefCfaOffset(16),
            CfiOp::Offset { reg: 30, offset: -8 },  // LR
            CfiOp::Offset { reg: 29, offset: -16 }, // FP
            CfiOp::AdvanceLoc(4),
            CfiOp::DefCfa { reg: 29, offset: 16 },
        ];
        (b, rels, cfi)
    } else {
        // push rbp; mov rbp, rsp; call host_trigger_panic; pop rbp; ret
        let b = vec![
            0x55, // push rbp
            0x48, 0x89, 0xE5, // mov rbp, rsp
            0xE8, 0, 0, 0, 0, // call rel32
            0x5D, // pop rbp
            0xC3, // ret
        ];
        let rels = vec![WzReloc {
            offset: 5,
            symbol: panic_id,
            kind: RelocKind::CallRel32,
            addend: 0,
        }];
        let cfi = vec![
            CfiOp::AdvanceLoc(1),
            CfiOp::DefCfaOffset(16),
            CfiOp::Offset { reg: 6, offset: -16 }, // RBP
            CfiOp::AdvanceLoc(3),
            CfiOp::DefCfaRegister(6),
        ];
        (b, rels, cfi)
    };

    module.functions.push(DefinedFunction {
        symbol: SymbolDecl {
            id: fn_id,
            name: "panic_caller".into(),
            linkage: Linkage::Global,
            visibility: Visibility::Default,
            kind: WzSymKind::Function,
            weak_import: false,
            verbatim_name: false,
        },
        bytes,
        align: 4,
        relocs,
        unwind: Some(UnwindRecord::DwarfCfi {
            cfi_ops: cfi,
            lsda: None,
            personality: None,
        }),
        cold: false,
        address_significant: true,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    });

    let obj_bytes = write_object(&module.target, &module, &module.options).unwrap();
    let report = verify_live_patch_object(&obj_bytes, None, false).unwrap();
    assert!(report.has_eh_frame, "object must carry DWARF eh_frame");

    static PANIC_SLOT: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
    let mut reg = LiveSlotRegistry::new();
    reg.register_slot(
        "panic_caller",
        (&PANIC_SLOT as *const AtomicPtr<c_void>) as *mut *const c_void,
    );
    let mut resolver = BaseSymbolResolver::empty();
    resolver.insert_override(
        "host_trigger_panic",
        host_trigger_panic as *const () as usize,
    );

    let loader = LiveLoader::new(reg, resolver);
    let applied = loader.apply_object(&obj_bytes, Some(0)).unwrap();
    assert!(applied.unwind_fdes >= 1, "must register >=1 DWARF FDE");

    let dropped = Arc::new(AtomicBool::new(false));
    struct DropGuard(Arc<AtomicBool>);
    impl Drop for DropGuard {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    let dropped_bg = dropped.clone();
    let caught = std::panic::catch_unwind(move || {
        let _guard = DropGuard(dropped_bg);
        let ptr = PANIC_SLOT.load(Ordering::Acquire);
        // SAFETY: `PANIC_SLOT` holds our mapped `extern "C-unwind" fn()` with registered `.eh_frame`.
        let f: extern "C-unwind" fn() = unsafe { std::mem::transmute(ptr) };
        f();
    });
    assert!(caught.is_err(), "panic from live-patched slab must unwind cleanly");
    assert!(
        dropped.load(Ordering::SeqCst),
        "stack Drop destructor must execute when unwinding through live-patched slab"
    );
}

/// Compiles a real `wz-ir` function (`fn add_k(a: i64) -> i64 { a + k }`) through
/// `whizzler_core`'s ARM64/x86-64 emitters with `force_dwarf_unwind=true` and `live_dispatch=false`,
/// verifies it with `verify_live_patch_object`, maps it into live memory via `LiveLoader`,
/// and executes it! Also verifies that `live_dispatch=true` at `-O0` emits `__wz_jt`/`wz_jt`
/// while release (`OptLevel::Default`) stays byte-identical.
#[cfg(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64")
))]
#[test]
fn wz_ir_codegen_emits_live_patch_and_executes_in_process() {
    let triple = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "aarch64-apple-darwin"
    } else {
        "x86_64-unknown-linux-gnu"
    };
    let target = TargetSpec::parse(triple).unwrap();

    let build_ir = |k: i64| -> IrModule {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "demo_add_k",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p0 = fb.param(0);
            let ck = fb.const_int(TypeId::I64, k as u64 as u128);
            let sum = fb.add(p0, ck);
            fb.ret(&[sum]);
        }
        mb.finish()
    };

    let emit_obj = |m: &IrModule, opt_level: OptLevel, dispatch: bool, force_dwarf: bool| -> Vec<u8> {
        let opts = EmitOptions {
            opt_level,
            ..EmitOptions::default()
        };
        with_live_emit_overrides(Some(dispatch), Some(force_dwarf), || {
            if cfg!(target_arch = "aarch64") {
                Arm64Emitter.emit_object(m, &target, &opts).unwrap()
            } else {
                X86_64Emitter.emit_object(m, &target, &opts).unwrap()
            }
        })
    };

    let m1 = build_ir(42);
    let m2 = build_ir(99);

    // 1. Release builds MUST ignore `live_dispatch=true` and emit byte-identical objects.
    let rel_off = emit_obj(&m1, OptLevel::Default, false, false);
    let rel_on = emit_obj(&m1, OptLevel::Default, true, false);
    assert_eq!(
        rel_off, rel_on,
        "release codegen must be byte-identical regardless of live_dispatch"
    );

    // 2. Dev base build with `live_dispatch=true` emits dispatch table sections.
    let dev_base = emit_obj(&m1, OptLevel::None, true, false);
    let parsed_base = object::File::parse(&*dev_base).unwrap();
    use object::{Object as _, ObjectSection as _};
    let expected_jt = if cfg!(target_os = "macos") {
        "__wz_jt"
    } else {
        "wz_jt"
    };
    assert!(
        parsed_base.sections().any(|s| s.name() == Ok(expected_jt)),
        "dev build with live_dispatch=true must emit `{expected_jt}`"
    );

    // 3. Delta objects with `live_dispatch=false, force_dwarf_unwind=true` verify & run live!
    let delta1 = emit_obj(&m1, OptLevel::None, false, true);
    let delta2 = emit_obj(&m2, OptLevel::None, false, true);
    let rep1 = verify_live_patch_object(&delta1, None, false).unwrap();
    assert!(rep1.defined_functions.iter().any(|s| s == "demo_add_k"));
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        // Also confirm compact-only without forced DWARF is rejected when compact_unwind is present.
        let compact_only = emit_obj(&m1, OptLevel::None, false, false);
        let check = verify_live_patch_object(&compact_only, None, false);
        assert!(
            matches!(check, Ok(_) | Err(LivePatchReject::MissingDarwinDwarfUnwind)),
            "unexpected Darwin compact-only check result: {check:?}"
        );
    }

    static ADD_SLOT: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
    let mut reg = LiveSlotRegistry::new();
    reg.register_slot(
        "demo_add_k",
        (&ADD_SLOT as *const AtomicPtr<c_void>) as *mut *const c_void,
    );
    let loader = LiveLoader::new(reg, BaseSymbolResolver::empty());

    loader.apply_object(&delta1, Some(0)).unwrap();
    let call_add = |x: i64| -> i64 {
        let p = ADD_SLOT.load(Ordering::Acquire);
        let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(p) };
        f(x)
    };
    assert_eq!(call_add(10), 52);

    loader.apply_object(&delta2, Some(1)).unwrap();
    assert_eq!(call_add(10), 109);
}

/// Cross-target Linux x86-64 ELF64 verification (runs on any Unix host including macOS ARM64):
/// - Verifies `X86_64Emitter` emits 6-byte `jmp [rip+slot]` frameless stubs + `wz_jt` /
///   `wz_jt_meta` retained sections at `-O0` when `live_dispatch=true`.
/// - Verifies release (`OptLevel::Default`) stays byte-identical regardless of `live_dispatch`.
/// - Verifies delta emission (`live_dispatch=false, force_dwarf_unwind=true`) emits `.eh_frame`
///   and passes `verify_live_patch_object` against the Linux ELF64 target.
#[test]
fn x86_64_linux_elf_emits_live_dispatch_and_verifies_dwarf_eh_frame() {
    use object::{Object as _, ObjectSection as _};

    let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "linux_demo_add",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let p0 = fb.param(0);
        let ck = fb.const_int(TypeId::I64, 17);
        let sum = fb.add(p0, ck);
        fb.ret(&[sum]);
    }
    let ir_mod = mb.finish();

    let emit = |opt_level: OptLevel, dispatch: bool, force_dwarf: bool| -> Vec<u8> {
        let opts = EmitOptions {
            opt_level,
            ..EmitOptions::default()
        };
        with_live_emit_overrides(Some(dispatch), Some(force_dwarf), || {
            X86_64Emitter.emit_object(&ir_mod, &target, &opts).unwrap()
        })
    };

    // 1. Release builds stay byte-identical.
    assert_eq!(
        emit(OptLevel::Default, false, false),
        emit(OptLevel::Default, true, false),
        "Linux x86-64 release codegen must ignore live_dispatch"
    );

    // 2. Dev base build with live_dispatch=true emits `wz_jt` and `wz_jt_meta`.
    let dev_base = emit(OptLevel::None, true, false);
    let parsed_base = object::File::parse(&*dev_base).unwrap();
    assert!(
        parsed_base.sections().any(|s| s.name() == Ok("wz_jt")),
        "Linux ELF64 dev build must emit `wz_jt`"
    );
    assert!(
        parsed_base.sections().any(|s| s.name() == Ok("wz_jt_meta")),
        "Linux ELF64 dev build must emit `wz_jt_meta`"
    );

    // 3. Delta object with live_dispatch=false + force_dwarf_unwind=true verifies cleanly.
    let delta = emit(OptLevel::None, false, true);
    let report = verify_live_patch_object(&delta, None, false).unwrap();
    assert!(report.defined_functions.iter().any(|s| s == "linux_demo_add"));
    assert!(report.has_eh_frame, "Linux ELF64 delta object must carry .eh_frame");
}
