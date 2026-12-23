//! Native Apple Silicon (`aarch64-apple-darwin`) end-to-end link and execute
//! integration test: emits a real ARM64 Mach-O `.o` via `wz_obj::write_object`,
//! links it against a C driver with `cc`, executes the native binary, and
//! asserts exit code `0` and exact computed output.

#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::fs;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use wz_obj::{
    CfiOp, DataObject, DebugBaseEncoding, DebugFile, DebugFormat, DebugInfo, DebugLocation,
    DebugType, DebugTypeId, DebugVariable, DefinedFunction, DwarfVersion, LineEntry, Linkage,
    ObjSymbolId, ObjectModule, ObjectOptions, RelocKind, Relocation, SectionKind, SymbolDecl,
    SymbolKind, UNWIND_ARM64_MODE_DWARF, UNWIND_ARM64_MODE_FRAME, UNWIND_ARM64_MODE_FRAMELESS,
    UnwindRecord, Visibility, write_object,
};
use wz_target::TargetSpec;

fn encode_arm64(insns: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(insns.len() * 4);
    for &w in insns {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn sym(id: u32, name: &str, linkage: Linkage, kind: SymbolKind) -> SymbolDecl {
    SymbolDecl {
        id: ObjSymbolId(id),
        name: name.to_owned(),
        linkage,
        visibility: Visibility::Default,
        kind,
        weak_import: false,
        verbatim_name: false,
    }
}

#[test]
fn native_apple_silicon_link_and_execute_macho() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut module = ObjectModule::new(target);

    const LIT_CONST: u64 = 0x0000_0001_0000_002a; // 4_294_967_338

    // 1. Exported function `wz_obj_test_add_and_const(a: u64, b: u64) -> u64`:
    //    returns 2 * (a + b) + LIT_CONST
    let main_fn_bytes = encode_arm64(&[
        0xa9bf_7bfd, // 0x00: stp x29, x30, [sp, #-16]!
        0x9100_03fd, // 0x04: mov x29, sp
        0x8b01_0000, // 0x08: add x0, x0, x1
        0x9400_0000, // 0x0c: bl wz_obj_helper_mul2      (Arm64Call26)
        0x9000_0009, // 0x10: adrp x9, wz_lit_const@PAGE (Arm64Page21)
        0xf940_0129, // 0x14: ldr x9, [x9, @PAGEOFF]     (Arm64PageOff12LdSt8)
        0x8b09_0000, // 0x18: add x0, x0, x9
        0xa8c1_7bfd, // 0x1c: ldp x29, x30, [sp], #16
        0xd65f_03c0, // 0x20: ret
    ]);

    module.functions.push(DefinedFunction {
        symbol: sym(1, "wz_obj_test_add_and_const", Linkage::Global, SymbolKind::Function),
        bytes: main_fn_bytes,
        align: 4,
        relocs: vec![
            Relocation {
                offset: 0x0c,
                symbol: ObjSymbolId(2),
                kind: RelocKind::Arm64Call26,
                addend: 0,
            },
            Relocation {
                offset: 0x10,
                symbol: ObjSymbolId(10),
                kind: RelocKind::Arm64Page21,
                addend: 0,
            },
            Relocation {
                offset: 0x14,
                symbol: ObjSymbolId(10),
                kind: RelocKind::Arm64PageOff12LdSt8,
                addend: 0,
            },
        ],
        unwind: Some(UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_FRAME,
            fallback_cfi: None,
            lsda: None,
            personality: None,
        }),
        cold: false,
        address_significant: true,
        comdat: None,
        section_override: None,
        line_entries: vec![
            LineEntry {
                code_offset: 0x00,
                file_id: 0,
                line: 10,
                column: 1,
                is_stmt: true,
            },
            LineEntry {
                code_offset: 0x0c,
                file_id: 0,
                line: 11,
                column: 5,
                is_stmt: true,
            },
            LineEntry {
                code_offset: 0x18,
                file_id: 0,
                line: 12,
                column: 5,
                is_stmt: true,
            },
        ],
        local_vars: vec![
            DebugVariable {
                name: "a".to_owned(),
                is_param: true,
                type_id: DebugTypeId(1),
                location: DebugLocation::Register(0),
                scope_start: 0,
                scope_end: 0x24,
            },
            DebugVariable {
                name: "b".to_owned(),
                is_param: true,
                type_id: DebugTypeId(1),
                location: DebugLocation::Register(1),
                scope_start: 0,
                scope_end: 0x24,
            },
        ],
    });

    // 2. Local helper `wz_obj_helper_mul2(x: u64) -> u64`: returns 2 * x.
    module.functions.push(DefinedFunction {
        symbol: sym(2, "wz_obj_helper_mul2", Linkage::Local, SymbolKind::Function),
        bytes: encode_arm64(&[
            0x8b00_0000, // add x0, x0, x0
            0xd65f_03c0, // ret
        ]),
        align: 4,
        relocs: Vec::new(),
        unwind: Some(UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_FRAMELESS,
            fallback_cfi: None,
            lsda: None,
            personality: None,
        }),
        cold: false,
        address_significant: false,
        comdat: None,
        section_override: None,
        line_entries: vec![LineEntry {
            code_offset: 0,
            file_id: 0,
            line: 4,
            column: 1,
            is_stmt: true,
        }],
        local_vars: Vec::new(),
    });

    // 3. Cold exported function in `__TEXT,__text_cold` using DWARF `__eh_frame` fallback!
    module.functions.push(DefinedFunction {
        symbol: sym(3, "wz_obj_cold_plus7", Linkage::Global, SymbolKind::Function),
        bytes: encode_arm64(&[
            0x9100_1c00, // add x0, x0, #7
            0xd65f_03c0, // ret
        ]),
        align: 4,
        relocs: Vec::new(),
        unwind: Some(UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_DWARF,
            fallback_cfi: Some(vec![CfiOp::DefCfa { reg: 31, offset: 0 }]),
            lsda: None,
            personality: None,
        }),
        cold: true,
        address_significant: false,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    });

    // 4. 8-byte literal constant in `__TEXT,__literal8`.
    //    Also include an identical duplicate local constant to exercise `fold_rodata` in a live link!
    module.data.push(DataObject {
        symbol: sym(10, "wz_lit_const", Linkage::Local, SymbolKind::Data),
        section: SectionKind::Literal8,
        bytes: LIT_CONST.to_le_bytes().to_vec(),
        zero_fill_len: 0,
        align: 8,
        relocs: Vec::new(),
        address_significant: false,
        comdat: None,
        section_override: None,
    });
    module.data.push(DataObject {
        symbol: sym(11, "wz_lit_const_dup", Linkage::Local, SymbolKind::Data),
        section: SectionKind::Literal8,
        bytes: LIT_CONST.to_le_bytes().to_vec(),
        zero_fill_len: 0,
        align: 8,
        relocs: Vec::new(),
        address_significant: false,
        comdat: None,
        section_override: None,
    });

    module.debug_info = Some(DebugInfo {
        producer: "whizzler-v2-wz-obj-test".to_owned(),
        comp_dir: "/tmp".to_owned(),
        main_file: "native_test.rs".to_owned(),
        files: vec![DebugFile {
            path: "native_test.rs".to_owned(),
            directory: Some("/tmp".to_owned()),
            md5: None,
        }],
        dwarf_version: DwarfVersion::V4,
        emit_codeview: false,
        types: vec![DebugType::Primitive {
            id: DebugTypeId(1),
            name: "u64".to_owned(),
            byte_size: 8,
            encoding: DebugBaseEncoding::Unsigned,
        }],
    });

    let opts = ObjectOptions {
        unwind_info: true,
        fold_identical: true,
        fold_rodata: true,
        cold_section_split: true,
        emit_addrsig: false,
        debug_format: DebugFormat::Dwarf,
        ..ObjectOptions::default()
    };

    let obj_bytes = write_object(&target, &module, &opts).expect("Mach-O ARM64 emission failed");

    // Stage `.o` and `driver.c` in a unique temporary directory, link via `cc`, and execute!
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("wz_obj_native_{}_{}", std::process::id(), stamp));
    fs::create_dir_all(&dir).expect("failed to create temp dir");

    let obj_path = dir.join("test_mod.o");
    let c_path = dir.join("driver.c");
    let bin_path = dir.join("runner");

    fs::write(&obj_path, &obj_bytes).expect("failed to write object file");
    fs::write(
        &c_path,
        r#"#include <stdint.h>
#include <stdio.h>

extern uint64_t wz_obj_test_add_and_const(uint64_t a, uint64_t b);
extern uint64_t wz_obj_cold_plus7(uint64_t x);

int main(void) {
    uint64_t r1 = wz_obj_test_add_and_const(25, 45);
    uint64_t r2 = wz_obj_cold_plus7(42);
    printf("%llu %llu\n", (unsigned long long)r1, (unsigned long long)r2);
    if (r1 != 4294967478ULL || r2 != 49ULL) {
        return 1;
    }
    return 0;
}
"#,
    )
    .expect("failed to write driver.c");

    let link_out = Command::new("cc")
        .arg("-arch")
        .arg("arm64")
        .arg(&c_path)
        .arg(&obj_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("failed to invoke cc");

    if !link_out.status.success() {
        let stderr = String::from_utf8_lossy(&link_out.stderr);
        let stdout = String::from_utf8_lossy(&link_out.stdout);
        let _ = fs::remove_dir_all(&dir);
        panic!("cc link failed (status {:?}):\nstdout: {stdout}\nstderr: {stderr}", link_out.status);
    }

    let run_out = Command::new(&bin_path)
        .output()
        .expect("failed to run linked binary");

    let _ = fs::remove_dir_all(&dir);

    assert!(
        run_out.status.success(),
        "linked binary exited with {:?}, stderr: {}",
        run_out.status,
        String::from_utf8_lossy(&run_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    assert_eq!(stdout.trim(), "4294967478 49");
}

#[test]
fn native_apple_silicon_cross_frame_unwind_compact_and_dwarf() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut module = ObjectModule::new(target);

    // Bridge frame: stp x29, x30, [sp, #-16]!; mov x29, sp; blr x0; ldp x29, x30, [sp], #16; ret
    let bridge_code = encode_arm64(&[
        0xa9bf_7bfd, // 0x00: stp x29, x30, [sp, #-16]!
        0x9100_03fd, // 0x04: mov x29, sp
        0xd63f_0000, // 0x08: blr x0
        0xa8c1_7bfd, // 0x0c: ldp x29, x30, [sp], #16
        0xd65f_03c0, // 0x10: ret
    ]);

    // Frame 1: Apple Compact Unwind (`UNWIND_ARM64_MODE_FRAME`).
    module.functions.push(DefinedFunction {
        symbol: sym(1, "wz_obj_unwind_compact", Linkage::Global, SymbolKind::Function),
        bytes: bridge_code.clone(),
        align: 4,
        relocs: Vec::new(),
        unwind: Some(UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_FRAME,
            fallback_cfi: None,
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

    // Frame 2: DWARF `__TEXT,__eh_frame` fallback (`UNWIND_ARM64_MODE_DWARF`).
    module.functions.push(DefinedFunction {
        symbol: sym(2, "wz_obj_unwind_dwarf", Linkage::Global, SymbolKind::Function),
        bytes: bridge_code,
        align: 4,
        relocs: Vec::new(),
        unwind: Some(UnwindRecord::MachoCompact {
            encoding: UNWIND_ARM64_MODE_DWARF,
            fallback_cfi: Some(vec![
                CfiOp::AdvanceLoc(4),
                CfiOp::DefCfaOffset(16),
                CfiOp::Offset {
                    reg: 29,
                    offset: -16,
                },
                CfiOp::Offset {
                    reg: 30,
                    offset: -8,
                },
                CfiOp::AdvanceLoc(4),
                CfiOp::DefCfaRegister(29),
            ]),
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

    let opts = ObjectOptions {
        unwind_info: true,
        fold_identical: false,
        fold_rodata: false,
        cold_section_split: false,
        emit_addrsig: false,
        debug_format: DebugFormat::None,
        ..ObjectOptions::default()
    };
    let obj_bytes = write_object(&target, &module, &opts).expect("Mach-O unwind emit failed");

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "wz_obj_unwind_{}_{}",
        std::process::id(),
        stamp
    ));
    fs::create_dir_all(&dir).expect("failed to create temp dir");

    let obj_path = dir.join("unwind_mod.o");
    let cpp_path = dir.join("driver.cpp");
    let bin_path = dir.join("unwind_runner");

    fs::write(&obj_path, &obj_bytes).expect("failed to write unwind_mod.o");
    fs::write(
        &cpp_path,
        r#"#include <cstdio>

extern "C" {
    void wz_obj_unwind_compact(void (*cb)(void));
    void wz_obj_unwind_dwarf(void (*cb)(void));
}

static void throw_123() {
    throw 123;
}

static void throw_456() {
    throw 456;
}

int main() {
    int caught1 = 0;
    int caught2 = 0;
    try {
        wz_obj_unwind_compact(throw_123);
    } catch (int v) {
        caught1 = v;
    }
    try {
        wz_obj_unwind_dwarf(throw_456);
    } catch (int v) {
        caught2 = v;
    }
    std::printf("%d %d\n", caught1, caught2);
    return (caught1 == 123 && caught2 == 456) ? 0 : 1;
}
"#,
    )
    .expect("failed to write driver.cpp");

    let link_out = Command::new("c++")
        .arg("-arch")
        .arg("arm64")
        .arg(&cpp_path)
        .arg(&obj_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("failed to invoke c++");

    if !link_out.status.success() {
        let stderr = String::from_utf8_lossy(&link_out.stderr);
        let stdout = String::from_utf8_lossy(&link_out.stdout);
        let _ = fs::remove_dir_all(&dir);
        panic!(
            "c++ link failed (status {:?}):\nstdout: {stdout}\nstderr: {stderr}",
            link_out.status
        );
    }

    let run_out = Command::new(&bin_path)
        .output()
        .expect("failed to execute unwind_runner");

    let _ = fs::remove_dir_all(&dir);

    assert!(
        run_out.status.success(),
        "unwind_runner exited with {:?}, stderr: {}",
        run_out.status,
        String::from_utf8_lossy(&run_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    assert_eq!(stdout.trim(), "123 456");
}
