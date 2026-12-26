//! Additional `global_asm` directive validation tests split out of `global_asm.rs`.

use wz_ir::Module;
use wz_target::TargetSpec;

#[test]
fn assembles_data_directive_in_data_section_and_fails_closed_on_invalid_directives() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

    let mut ok_mod = Module::new(target.clone());
    ok_mod.global_asm.push(".data\n.quad 42\n".to_owned());
    let mut next_sym = 0u32;
    let out = super::assemble_global_asm_full(&ok_mod, &[], &[], &mut next_sym)
        .expect(".data + .quad 42 must assemble cleanly");
    assert_eq!(out.data.len(), 1);
    assert_eq!(out.data[0].bytes, 42u64.to_le_bytes().to_vec());

    // `.popsection` with empty stack fails closed.
    let mut bad_pop = Module::new(target.clone());
    bad_pop.global_asm.push(".popsection\n".to_owned());
    assert!(super::assemble_global_asm_full(&bad_pop, &[], &[], &mut 0).is_err());

    // Unknown directive fails closed.
    let mut bad_dir = Module::new(target.clone());
    bad_dir.global_asm.push(".incbin \"foo.bin\"\n".to_owned());
    assert!(super::assemble_global_asm_full(&bad_dir, &[], &[], &mut 0).is_err());

    // Data directive in `.text` fails closed.
    let mut bad_text_data = Module::new(target.clone());
    bad_text_data.global_asm.push(".text\n.quad 42\n".to_owned());
    assert!(super::assemble_global_asm_full(&bad_text_data, &[], &[], &mut 0).is_err());

    // Non-zero fill in `.bss` fails closed.
    let mut bad_bss = Module::new(target);
    bad_bss.global_asm.push(".bss\n.zero 8, 1\n".to_owned());
    assert!(super::assemble_global_asm_full(&bad_bss, &[], &[], &mut 0).is_err());
}
