//! Exercise linked executable layouts using the host linker on each x86-64 CI host.
#![cfg(all(target_arch = "x86_64", any(target_os = "macos", target_os = "linux")))]

use std::fs;
use std::path::Path;
use std::process::Command;

use object::write::{Object, StandardSection, Symbol, SymbolSection};
use object::{Architecture, BinaryFormat, Endianness, SymbolFlags, SymbolKind, SymbolScope};
use wz_patcher::PatchOutcome;
use wz_patcher::x86_64_leaf_functions::patch_clone;

fn delta(path: &Path, format: BinaryFormat, code: &[u8]) {
    let mut obj = Object::new(format, Architecture::X86_64, Endianness::Little);
    let text = obj.section_id(StandardSection::Text);
    let sym = obj.add_symbol(Symbol {
        name: b"answer".to_vec(),
        value: 0,
        size: 0,
        kind: SymbolKind::Text,
        scope: SymbolScope::Dynamic,
        weak: false,
        section: SymbolSection::Undefined,
        flags: SymbolFlags::None,
    });
    obj.add_symbol_data(sym, text, code, 1);
    fs::write(path, obj.write().unwrap()).unwrap();
}

#[test]
fn signed_macho_or_elf_patch_is_bounded_and_all_or_nothing() {
    let dir = std::env::temp_dir().join(format!("wz-x86-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir(&dir).unwrap();
    let src = dir.join("program.c");
    let exe = dir.join("program");
    let obj = dir.join("delta.o");
    fs::write(
        &src,
        concat!(
            "__attribute__((noinline)) int answer(void) { return 41; }\n",
            // A volatile pointer prevents interprocedural constant propagation.
            "int (*volatile call_answer)(void) = answer;\n",
            "int main(void) { return call_answer(); }\n",
        ),
    )
    .unwrap();
    #[cfg(target_os = "linux")]
    let mut cc = Command::new("cc");
    #[cfg(target_os = "macos")]
    let mut cc = {
        let mut cmd = Command::new("xcrun");
        cmd.args([
            "--sdk",
            "macosx",
            "clang",
            "-arch",
            "x86_64",
            "-Wl,-adhoc_codesign",
        ]);
        cmd
    };
    assert!(
        cc.args(["-O2", "-fomit-frame-pointer"])
            .arg(src)
            .arg("-o")
            .arg(&exe)
            .status()
            .unwrap()
            .success()
    );
    let mac = cfg!(target_os = "macos");
    let (native, foreign) = if mac {
        (BinaryFormat::MachO, BinaryFormat::Elf)
    } else {
        (BinaryFormat::Elf, BinaryFormat::MachO)
    };
    let original = fs::read(&exe).unwrap();
    let fits = [0xb8, 42, 0, 0, 0, 0xc3]; // mov eax, 42; ret
    let reject = |roots: &[&str]| {
        assert!(matches!(
            patch_clone(&exe, &[&obj], roots).unwrap(),
            PatchOutcome::Fallback(_)
        ));
        assert_eq!(fs::read(&exe).unwrap(), original);
    };
    delta(&obj, foreign, &fits);
    reject(&["answer"]);
    delta(&obj, native, &[0x90; 1024]);
    reject(&["answer"]);
    delta(&obj, native, &[0x55, 0x5d, 0xc3]);
    reject(&["answer"]);
    delta(&obj, native, &fits);
    reject(&["answer", "missing"]);
    reject(&["answer", "answer"]);
    reject(&[]);
    let result = patch_clone(&exe, &[&obj], &["answer"]).unwrap();
    let PatchOutcome::Patched(report) = result else {
        panic!("{result:?}")
    };
    assert_eq!(report.functions_patched_in_place, 1);
    assert_eq!(report.code_signature_updated, mac);
    assert_eq!(fs::metadata(&exe).unwrap().len(), original.len() as u64);
    #[cfg(target_os = "macos")]
    assert!(
        Command::new("codesign")
            .arg("--verify")
            .arg(&exe)
            .status()
            .unwrap()
            .success()
    );
    assert_eq!(Command::new(&exe).status().unwrap().code(), Some(42));
    // A shorter body leaves the trailing bytes and neighboring functions alone.
    let short = dir.join("short");
    fs::write(&short, &original).unwrap();
    fs::set_permissions(&short, fs::metadata(&exe).unwrap().permissions()).unwrap();
    delta(&obj, native, &[0x31, 0xc0, 0xc3]); // xor eax, eax; ret
    assert!(matches!(
        patch_clone(&short, &[&obj], &["answer"]).unwrap(),
        PatchOutcome::Patched(_)
    ));
    assert_eq!(fs::metadata(&short).unwrap().len(), original.len() as u64);
    assert_eq!(Command::new(&short).status().unwrap().code(), Some(0));
    fs::remove_dir_all(dir).unwrap();
}
