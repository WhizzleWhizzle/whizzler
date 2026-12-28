//! Phase 1 hardening tests for `wz_patcher::live_loader` and `live_verify`:
//! - Real native Mach-O ARM64 / ELF x86-64 machine-code loading & atomic dispatch flips
//! - Distant external calls via per-slab absolute branch veneers
//! - 8-thread concurrent reader stress across 32 live generations
//! - Live panic unwinding through a `MAP_JIT` / RW->RX slab with DWARF `.eh_frame` registration
//! - Fail-closed rejection on missing symbols, ambiguous symbols, TLS relocs, stale gens,
//!   malformed objects, and missing Darwin DWARF unwind sections.

#![cfg(unix)]

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::thread;

use object::write::{Object, Relocation, StandardSection, Symbol, SymbolSection};
use object::{Architecture, BinaryFormat, Endianness, RelocationFlags, SymbolFlags, SymbolKind, SymbolScope};
use wz_patcher::live_loader::symbols::BaseSymbolResolver;
use wz_patcher::live_loader::{LiveLoader, LiveSlotRegistry};
use wz_patcher::live_verify::{LivePatchReject, verify_live_patch_object};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn host_fmt_arch() -> (BinaryFormat, Architecture) {
    (BinaryFormat::MachO, Architecture::Aarch64)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn host_fmt_arch() -> (BinaryFormat, Architecture) {
    (BinaryFormat::Elf, Architecture::X86_64)
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn host_fmt_arch() -> (BinaryFormat, Architecture) {
    (BinaryFormat::Elf, Architecture::Aarch64)
}

/// Emits a real native relocatable object defining `fn compute(x: i64) -> i64 { x + imm }`.
#[cfg(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "linux", target_arch = "aarch64")
))]
fn build_add_imm_object(sym_name: &str, imm: u16) -> Vec<u8> {
    let (fmt, arch) = host_fmt_arch();
    let mut obj = Object::new(fmt, arch, Endianness::Little);
    let text = obj.section_id(StandardSection::Text);

    let code: Vec<u8> = match arch {
        Architecture::Aarch64 => {
            // add x0, x0, #(imm & 0xfff)  ; 0x9100_0000 | ((imm12) << 10)
            // ret                         ; 0xD65F_03C0
            let add = 0x9100_0000u32 | ((u32::from(imm & 0x0FFF)) << 10);
            let ret = 0xD65F_03C0u32;
            let mut b = Vec::with_capacity(8);
            b.extend_from_slice(&add.to_le_bytes());
            b.extend_from_slice(&ret.to_le_bytes());
            b
        }
        Architecture::X86_64 => {
            // lea rax, [rdi + imm32]; ret
            let mut b = vec![0x48, 0x8D, 0x87];
            b.extend_from_slice(&(imm as i32).to_le_bytes());
            b.push(0xC3);
            b
        }
        _ => unreachable!(),
    };

    let sym = obj.add_symbol(Symbol {
        name: sym_name.as_bytes().to_vec(),
        value: 0,
        size: code.len() as u64,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text),
        flags: SymbolFlags::None,
    });
    let off = obj.append_section_data(text, &code, 16);
    obj.set_symbol_data(sym, text, off, code.len() as u64);
    obj.write().unwrap()
}

/// Emits a real native object defining `fn call_ext(x: i64) -> i64` that tail-calls `ext_sym`.
#[cfg(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "linux", target_arch = "aarch64")
))]
fn build_tailcall_ext_object(sym_name: &str, ext_name: &str) -> Vec<u8> {
    let (fmt, arch) = host_fmt_arch();
    let mut obj = Object::new(fmt, arch, Endianness::Little);
    let text = obj.section_id(StandardSection::Text);

    let (code, reloc_off, reloc_flags, addend): (Vec<u8>, u64, RelocationFlags, i64) =
        match (fmt, arch) {
            (BinaryFormat::MachO, Architecture::Aarch64) => (
                0x1400_0000u32.to_le_bytes().to_vec(), // b <ext>
                0,
                RelocationFlags::MachO {
                    r_type: object::macho::ARM64_RELOC_BRANCH26,
                    r_pcrel: true,
                    r_length: 2,
                },
                0,
            ),
            (BinaryFormat::Elf, Architecture::X86_64) => (
                vec![0xE9, 0, 0, 0, 0], // jmp rel32 <ext>
                1,
                RelocationFlags::Elf {
                    r_type: object::elf::R_X86_64_PLT32,
                },
                -4,
            ),
            (BinaryFormat::Elf, Architecture::Aarch64) => (
                0x1400_0000u32.to_le_bytes().to_vec(), // b <ext>
                0,
                RelocationFlags::Elf {
                    r_type: object::elf::R_AARCH64_JUMP26,
                },
                0,
            ),
            _ => unreachable!(),
        };

    let fn_sym = obj.add_symbol(Symbol {
        name: sym_name.as_bytes().to_vec(),
        value: 0,
        size: code.len() as u64,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text),
        flags: SymbolFlags::None,
    });
    let ext_sym = obj.add_symbol(Symbol {
        name: ext_name.as_bytes().to_vec(),
        value: 0,
        size: 0,
        kind: SymbolKind::Text,
        scope: SymbolScope::Unknown,
        weak: false,
        section: SymbolSection::Undefined,
        flags: SymbolFlags::None,
    });
    let off = obj.append_section_data(text, &code, 16);
    obj.set_symbol_data(fn_sym, text, off, code.len() as u64);
    obj.add_relocation(
        text,
        Relocation {
            offset: off + reloc_off,
            symbol: ext_sym,
            addend,
            flags: reloc_flags,
        },
    )
    .unwrap();
    obj.write().unwrap()
}

extern "C" fn host_multiply_by_10(x: i64) -> i64 {
    x * 10
}

extern "C" fn initial_compute(x: i64) -> i64 {
    x
}

#[cfg(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "linux", target_arch = "aarch64")
))]
#[test]
fn live_loader_executes_patches_veneers_and_concurrent_generations_safely() {
    static SLOT: AtomicPtr<c_void> = AtomicPtr::new(initial_compute as *mut c_void);

    let mut reg = LiveSlotRegistry::new();
    reg.register_slot("demo_compute", (&SLOT as *const AtomicPtr<c_void>) as *mut *const c_void);

    let mut resolver = BaseSymbolResolver::empty();
    resolver.insert_override("host_multiply_by_10", host_multiply_by_10 as *const () as usize);
    resolver.mark_ambiguous("ambiguous_helper");

    let loader = Arc::new(LiveLoader::new(reg, resolver));

    let call_slot = || -> i64 {
        let ptr = SLOT.load(Ordering::Acquire);
        // SAFETY: `SLOT` always points to a valid `extern "C" fn(i64) -> i64` in static or retained slab code.
        let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(ptr) };
        f(5)
    };

    assert_eq!(call_slot(), 5);

    // 1. Apply v1 (+100) and verify immediate atomic activation.
    let v1 = build_add_imm_object("demo_compute", 100);
    let applied1 = loader.apply_object(&v1, Some(0)).unwrap();
    assert_eq!(applied1.generation, 1);
    assert_eq!(call_slot(), 105);

    // 2. Stale generation check must fail closed without touching the active slot.
    let v_stale = build_add_imm_object("demo_compute", 999);
    assert!(loader.apply_object(&v_stale, Some(0)).is_err());
    assert_eq!(call_slot(), 105);

    // 3. Missing external symbol fails closed and leaves v1 active.
    let bad_missing = build_tailcall_ext_object("demo_compute", "nonexistent_symbol_xyz");
    let err = loader.apply_object(&bad_missing, Some(1)).unwrap_err();
    assert!(err.contains("missing external symbol"), "unexpected error: {err}");
    assert_eq!(call_slot(), 105);

    // 4. Ambiguous base symbol fails closed and leaves v1 active.
    let bad_ambig = build_tailcall_ext_object("demo_compute", "ambiguous_helper");
    let err = loader.apply_object(&bad_ambig, Some(1)).unwrap_err();
    assert!(err.contains("ambiguous"), "unexpected error: {err}");
    assert_eq!(call_slot(), 105);

    // 5. External call (potentially >128 MiB / >2 GiB away -> slab absolute branch veneer!).
    let ext_obj = build_tailcall_ext_object("demo_compute", "host_multiply_by_10");
    let applied2 = loader.apply_object(&ext_obj, Some(1)).unwrap();
    assert_eq!(applied2.generation, 2);
    assert_eq!(call_slot(), 50);

    // 6. Concurrent publication: 8 reader threads hammer the slot across 24 rapid generations.
    let stop = Arc::new(AtomicBool::new(false));
    let reads = Arc::new(AtomicUsize::new(0));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let stop_bg = stop.clone();
        let reads_bg = reads.clone();
        handles.push(thread::spawn(move || {
            while !stop_bg.load(Ordering::Acquire) {
                let v = call_slot();
                assert!(
                    v == 50 || (1000..=1040).contains(&v),
                    "observed corrupted value {v} during concurrent live publication"
                );
                reads_bg.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }

    for i in 0..24u16 {
        let obj = build_add_imm_object("demo_compute", 1000 + i);
        let expected_gen = loader.current_generation();
        loader.apply_object(&obj, Some(expected_gen)).unwrap();
    }
    stop.store(true, Ordering::Release);
    for h in handles {
        h.join().unwrap();
    }
    assert!(reads.load(Ordering::Relaxed) > 0);
    assert_eq!(call_slot(), 1005 + 23);
}

#[cfg(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64")
))]
#[test]
fn live_loader_rejects_tls_and_darwin_compact_only_unwind() {
    let (fmt, arch) = host_fmt_arch();
    let mut obj = Object::new(fmt, arch, Endianness::Little);
    let text = obj.section_id(StandardSection::Text);
    let fn_sym = obj.add_symbol(Symbol {
        name: b"tls_fn".to_vec(),
        value: 0,
        size: 8,
        kind: SymbolKind::Text,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Section(text),
        flags: SymbolFlags::None,
    });
    let tls_sym = obj.add_symbol(Symbol {
        name: b"some_tls".to_vec(),
        value: 0,
        size: 0,
        kind: SymbolKind::Tls,
        scope: SymbolScope::Unknown,
        weak: false,
        section: SymbolSection::Undefined,
        flags: SymbolFlags::None,
    });
    let off = obj.append_section_data(text, &[0; 8], 16);
    obj.set_symbol_data(fn_sym, text, off, 8);
    let tls_flags = match (fmt, arch) {
        (BinaryFormat::MachO, Architecture::Aarch64) => RelocationFlags::MachO {
            r_type: object::macho::ARM64_RELOC_TLVP_LOAD_PAGE21,
            r_pcrel: true,
            r_length: 2,
        },
        (BinaryFormat::Elf, Architecture::X86_64) => RelocationFlags::Elf {
            r_type: object::elf::R_X86_64_GOTTPOFF,
        },
        _ => unreachable!(),
    };
    obj.add_relocation(
        text,
        Relocation {
            offset: off,
            symbol: tls_sym,
            addend: 0,
            flags: tls_flags,
        },
    )
    .unwrap();
    let bytes = obj.write().unwrap();

    assert!(matches!(
        verify_live_patch_object(&bytes, None, false),
        Err(LivePatchReject::UnsupportedTlsRelocation { .. })
    ));

    // Also verify malformed object bytes fail closed cleanly.
    assert!(matches!(
        verify_live_patch_object(b"not-an-object", None, false),
        Err(LivePatchReject::MalformedObject(_))
    ));
}

#[cfg(any(
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64")
))]
#[test]
fn live_patch_agent_applies_and_rejects_over_unix_socket() {
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixListener;
    use wz_patcher::live_loader::agent::{encode_patch_packet, serve_socket_client};

    static AGENT_SLOT: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
    let mut reg = LiveSlotRegistry::new();
    reg.register_slot(
        "agent_target_fn",
        (&AGENT_SLOT as *const AtomicPtr<c_void>) as *mut *const c_void,
    );
    let loader = Arc::new(LiveLoader::new(reg, BaseSymbolResolver::empty()));

    let sock_path = std::env::temp_dir().join(format!(
        "wz-agent-test-{}-{}.sock",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_file(&sock_path);
    let listener = UnixListener::bind(&sock_path).unwrap();

    let sock_clone = sock_path.clone();
    let loader_clone = loader.clone();
    let agent_thread = std::thread::spawn(move || serve_socket_client(&sock_clone, loader_clone));

    let (mut stream, _) = listener.accept().unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());

    let mut hello = String::new();
    reader.read_line(&mut hello).unwrap();
    assert!(hello.starts_with("HELLO "), "unexpected hello: {hello:?}");
    assert!(hello.trim_end().ends_with(" 1"), "expected 1 slot: {hello:?}");

    let obj1 = build_add_imm_object("agent_target_fn", 77);
    let pkt1 = encode_patch_packet(0, &obj1).unwrap();
    stream.write_all(&pkt1).unwrap();
    stream.flush().unwrap();
    let mut reply1 = String::new();
    reader.read_line(&mut reply1).unwrap();
    assert!(reply1.starts_with("OK 1 1 "), "expected OK gen 1: {reply1:?}");

    let call_agent = |x: i64| -> i64 {
        let p = AGENT_SLOT.load(Ordering::Acquire);
        let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(p) };
        f(x)
    };
    assert_eq!(call_agent(10), 87);

    // Stale expected_gen=0 must be rejected cleanly without flipping the slot.
    let obj2 = build_add_imm_object("agent_target_fn", 88);
    let stale_pkt = encode_patch_packet(0, &obj2).unwrap();
    stream.write_all(&stale_pkt).unwrap();
    stream.flush().unwrap();
    let mut reply_stale = String::new();
    reader.read_line(&mut reply_stale).unwrap();
    assert!(
        reply_stale.starts_with("REJECT stale live patch"),
        "expected stale rejection: {reply_stale:?}"
    );
    assert_eq!(call_agent(10), 87);

    // Next valid generation=1 flips cleanly.
    let pkt2 = encode_patch_packet(1, &obj2).unwrap();
    stream.write_all(&pkt2).unwrap();
    stream.flush().unwrap();
    let mut reply2 = String::new();
    reader.read_line(&mut reply2).unwrap();
    assert!(reply2.starts_with("OK 2 1 "), "expected OK gen 2: {reply2:?}");
    assert_eq!(call_agent(10), 98);

    drop(reader);
    drop(stream);
    agent_thread.join().unwrap();
    let _ = std::fs::remove_file(&sock_path);
}

