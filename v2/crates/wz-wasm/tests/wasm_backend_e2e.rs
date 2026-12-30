//! End-to-end tests for the clean-room `wz-wasm` backend:
//! - Iterative CFG structurizer (diamonds, nested loops, switches, irreducible 2-entry loop,
//!   10,000-block deep chain with zero stack overflow),
//! - Relocatable `.o` binary + `linking` v2 + `reloc.CODE`/`reloc.DATA` structure validation,
//! - `-Oz` vs `-O0` bytecode size regression test,
//! - Real `rust-lld -flavor wasm` linking + `node` (`WebAssembly.instantiate` & `node:wasi`)
//!   execution asserting 100% bit-exact parity with `wz_ir::Interpreter`.

use std::path::{Path, PathBuf};
use std::process::Command;

use rustc_hash::FxHashSet;
use wz_ir::{
    CallingConv, CpuFeatures, DataReloc, DataSection, FCmpPred, GlobalRef, ICmpPred, Inst,
    InstFlags, InterpConfig, InterpStatus, InterpValue, Interpreter, Linkage, Module,
    ModuleBuilder, Opcode, Signature, TargetSpec, TypeId, ValueId, WasmFeatures, verify_module,
};
use wz_target::OptLevel;
use wz_wasm::cfg::{CfgOp, structurize_function};
use wz_wasm::encode::{
    SEC_CODE, SEC_CUSTOM, SEC_DATA, SEC_FUNCTION, SEC_IMPORT, SEC_TYPE, SYMTAB_DATA,
    WASM_MAGIC_VERSION, WASM_SEG_FLAG_STRINGS, WASM_SEGMENT_INFO, WASM_SYM_UNDEFINED,
    WASM_SYMBOL_TABLE,
};
use wz_wasm::leb128::read_uleb128_u32;
use wz_wasm::{
    WasmError, compile_module, compile_module_with_extern_data, emit_lazy_stub_object,
};

fn wasm_unknown_target() -> TargetSpec {
    TargetSpec::parse("wasm32-unknown-unknown").unwrap()
}

fn wasm_wasip1_target() -> TargetSpec {
    TargetSpec::parse("wasm32-wasip1").unwrap()
}

/// Parses top-level WebAssembly sections `(id, custom_name, payload_slice)`.
fn parse_wasm_sections(bytes: &[u8]) -> Vec<(u8, Option<String>, &[u8])> {
    assert!(bytes.len() >= 8);
    assert_eq!(&bytes[0..8], &WASM_MAGIC_VERSION);
    let mut pos = 8;
    let mut out = Vec::new();
    while pos < bytes.len() {
        let id = bytes[pos];
        pos += 1;
        let len = read_uleb128_u32(bytes, &mut pos).expect("section length") as usize;
        let payload = &bytes[pos..pos + len];
        pos += len;
        if id == SEC_CUSTOM {
            let mut cpos = 0;
            let nlen = read_uleb128_u32(payload, &mut cpos).expect("custom name len") as usize;
            let name = std::str::from_utf8(&payload[cpos..cpos + nlen])
                .expect("utf8 custom name")
                .to_owned();
            out.push((id, Some(name), &payload[cpos + nlen..]));
        } else {
            out.push((id, None, payload));
        }
    }
    assert_eq!(pos, bytes.len());
    out
}

// ===========================================================================
// 1. Structurizer tests (iterative, reducible, irreducible, 10,000-block chain)
// ===========================================================================

#[test]
fn structurizer_10000_block_deep_chain_no_stack_overflow() {
    let target = wasm_unknown_target();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "chain_10k",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );

    let mut fb = mb.build_function(fid);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    let param = fb.param(0);
    let one = fb.const_int(TypeId::I32, 1);

    let chain_len = 10_000usize;
    let mut bbs = Vec::with_capacity(chain_len);
    bbs.push(entry);
    for _ in 1..chain_len {
        bbs.push(fb.create_block());
    }

    let mut cur = param;
    for i in 0..chain_len - 1 {
        fb.switch_to_block(bbs[i]);
        cur = fb.add(cur, one);
        fb.jump(bbs[i + 1]);
    }
    fb.switch_to_block(bbs[chain_len - 1]);
    fb.ret(&[cur]);
    fb.finish();

    let module = mb.finish();
    let func = &module.functions[0];
    let structured = structurize_function(func, OptLevel::Default).expect("structurize 10k chain");
    assert!(structured.is_reducible);
    assert!(!structured.needs_state_local);
    assert_eq!(structured.reachable_blocks, chain_len);
    // Straight-line chain uses O(1) Wasm label depth (0 nested blocks!).
    assert_eq!(structured.max_label_depth, 0);

    // Must also compile to a valid relocatable Wasm `.o` without stack overflow.
    let obj = compile_module(&module, false, OptLevel::Default).expect("compile 10k chain");
    assert_eq!(&obj[0..8], &WASM_MAGIC_VERSION);
}

#[test]
fn structurizer_2000_sequential_diamonds_constant_label_depth() {
    let target = wasm_unknown_target();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "diamonds_2k",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );

    let mut fb = mb.build_function(fid);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    let x0 = fb.param(0);
    let c1 = fb.const_int(TypeId::I32, 1);
    let c2 = fb.const_int(TypeId::I32, 2);
    let zero = fb.const_int(TypeId::I32, 0);

    let mut cur_val = x0;
    for _ in 0..2000 {
        let then_bb = fb.create_block();
        let else_bb = fb.create_block();
        let merge_bb = fb.create_block();
        let bit = fb.binop(Opcode::And, InstFlags::NONE, cur_val, c1);
        let cond = fb.icmp(ICmpPred::Ne, bit, zero);
        fb.branch(cond, then_bb, else_bb);

        fb.switch_to_block(then_bb);
        let vt = fb.add(cur_val, c1);
        fb.jump(merge_bb);

        fb.switch_to_block(else_bb);
        let ve = fb.add(cur_val, c2);
        fb.jump(merge_bb);

        fb.switch_to_block(merge_bb);
        cur_val = fb.phi(TypeId::I32, &[(then_bb, vt), (else_bb, ve)]).1;
    }
    fb.ret(&[cur_val]);
    fb.finish();

    let module = mb.finish();
    let structured = structurize_function(&module.functions[0], OptLevel::Default).unwrap();
    assert!(structured.is_reducible);
    assert_eq!(structured.reachable_blocks, 2000 * 3 + 1);
    // Tail-continuation emits each merge after closing its block -> O(1) nesting depth!
    assert!(
        structured.max_label_depth <= 3,
        "expected O(1) label depth, got {}",
        structured.max_label_depth
    );
}

#[test]
fn structurizer_dense_vs_sparse_switch_and_oz_threshold() {
    let target = wasm_unknown_target();
    let build_switch = |keys: &[u128]| -> Module {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "sw",
            vec![TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Wasm,
        );
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let scrut = fb.param(0);
        let def_bb = fb.create_block();
        let mut cases = Vec::new();
        for (i, &k) in keys.iter().enumerate() {
            let bb = fb.create_block();
            cases.push((k, bb));
            let saved = fb.current_block();
            fb.switch_to_block(bb);
            let v = fb.const_int(TypeId::I32, (i as u128) + 100);
            fb.ret(&[v]);
            fb.switch_to_block(saved);
        }
        fb.switch(scrut, def_bb, cases);
        fb.switch_to_block(def_bb);
        let dv = fb.const_int(TypeId::I32, 999);
        fb.ret(&[dv]);
        fb.finish();
        mb.finish()
    };

    // Dense: 4 cases, span 4 (0..=3) -> br_table at both -O2 and -Oz
    let dense = build_switch(&[0, 1, 2, 3]);
    let s_dense_o2 = structurize_function(&dense.functions[0], OptLevel::Default).unwrap();
    let s_dense_oz = structurize_function(&dense.functions[0], OptLevel::MinSize).unwrap();
    assert!(
        s_dense_o2
            .ops
            .iter()
            .any(|op| matches!(op, CfgOp::BrTable { .. }))
    );
    assert!(
        s_dense_oz
            .ops
            .iter()
            .any(|op| matches!(op, CfgOp::BrTable { .. }))
    );

    // Medium-sparse: 3 cases, span 8 (0, 3, 7):
    // -O2: span(8) <= max(8, 3*2=6) -> br_table
    // -Oz: span(8) > 3+4=7 -> compare chain!
    let med = build_switch(&[0, 3, 7]);
    let s_med_o2 = structurize_function(&med.functions[0], OptLevel::Default).unwrap();
    let s_med_oz = structurize_function(&med.functions[0], OptLevel::MinSize).unwrap();
    assert!(
        s_med_o2
            .ops
            .iter()
            .any(|op| matches!(op, CfgOp::BrTable { .. }))
    );
    assert!(
        !s_med_oz
            .ops
            .iter()
            .any(|op| matches!(op, CfgOp::BrTable { .. }))
    );

    // Very sparse: 3 cases (1, 1000, 100000) -> compare chain at both -O2 and -Oz
    let sparse = build_switch(&[1, 1000, 100000]);
    let s_sparse_o2 = structurize_function(&sparse.functions[0], OptLevel::Default).unwrap();
    assert!(
        !s_sparse_o2
            .ops
            .iter()
            .any(|op| matches!(op, CfgOp::BrTable { .. }))
    );
}

#[test]
fn structurizer_irreducible_two_entry_loop_uses_state_dispatcher() {
    let target = wasm_unknown_target();
    let module = build_irreducible_loop_module(target);
    verify_module(&module).expect("valid irreducible IR");

    let structured = structurize_function(&module.functions[0], OptLevel::Default).unwrap();
    assert!(!structured.is_reducible);
    assert!(structured.needs_state_local);
    assert!(
        structured
            .ops
            .iter()
            .any(|op| matches!(op, CfgOp::StateDispatch { .. }))
    );
}

// ===========================================================================
// 2. Relocatable .o binary, linking v2, reloc.CODE/DATA, & fail-closed checks
// ===========================================================================

#[test]
fn relocatable_object_sections_linking_v2_and_leaf_sp_elision() {
    let target = wasm_unknown_target();

    // Leaf / slotless function MUST NOT import env.__stack_pointer!
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "leaf_add",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    let mut fb = mb.build_function(fid);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    let sum = fb.add(fb.param(0), fb.param(1));
    fb.ret(&[sum]);
    fb.finish();
    let leaf_mod = mb.finish();
    let leaf_obj = compile_module(&leaf_mod, false, OptLevel::Default).unwrap();
    let leaf_secs = parse_wasm_sections(&leaf_obj);
    let import_sec = leaf_secs.iter().find(|s| s.0 == SEC_IMPORT).unwrap().2;
    assert!(
        !import_sec
            .windows(b"__stack_pointer".len())
            .any(|w| w == b"__stack_pointer"),
        "leaf/slotless function must omit env.__stack_pointer import"
    );
    assert!(
        import_sec
            .windows(b"__linear_memory".len())
            .any(|w| w == b"__linear_memory"),
        "relocatable object must import env.__linear_memory"
    );
    assert!(leaf_secs.iter().any(|s| s.0 == SEC_TYPE));
    assert!(leaf_secs.iter().any(|s| s.0 == SEC_FUNCTION));
    assert!(leaf_secs.iter().any(|s| s.0 == SEC_CODE));
    assert!(leaf_secs.iter().any(|s| s.1.as_deref() == Some("linking")));

    // Full module with slots, extern call, indirect call, data reloc, and duplicate strings.
    let mut mb2 = ModuleBuilder::new(target);
    let ext_fn = mb2.declare_extern(
        "ext_helper",
        Signature::new(vec![TypeId::I32], vec![TypeId::I32], CallingConv::Wasm),
    );
    let str_a = mb2.add_data("str_a", 1, DataSection::Rodata, b"hello wasm\0".to_vec());
    let str_b = mb2.add_data("str_b", 1, DataSection::Rodata, b"hello wasm\0".to_vec());
    let ptr_tbl = mb2.add_data("ptr_tbl", 4, DataSection::Rodata, vec![0u8; 8]);
    let f_main = mb2.declare_function(
        "full_fn",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );

    let mut fb2 = mb2.build_function(f_main);
    let entry2 = fb2.create_block();
    fb2.switch_to_block(entry2);
    let slot = fb2.create_slot(8, 4);
    let sp = fb2.addr_of_slot(slot);
    fb2.store(sp, fb2.param(0), 4);
    let loaded = fb2.load(sp, TypeId::I32, 4);
    let g_str = fb2.addr_of_data(str_a);
    let _g_str2 = fb2.addr_of_data(str_b);
    let b0 = fb2.load(g_str, TypeId::I8, 1);
    let b0_i32 = fb2.cast(Opcode::ZExt, b0, TypeId::I32);
    let fptr = fb2.addr_of_func(ext_fn);
    let r1 = fb2
        .call(ext_fn, &[loaded], TypeId::I32, None, None)
        .unwrap();
    let r2 = fb2
        .indirect_call(
            fptr,
            Signature::new(vec![TypeId::I32], vec![TypeId::I32], CallingConv::Wasm),
            &[b0_i32],
            None,
            None,
        )
        .unwrap();
    let ans = fb2.add(r1, r2);
    fb2.ret(&[ans]);
    fb2.finish();

    let mut full_mod = mb2.finish();
    // Make str_a & str_b internal so content-hashed rodata dedup merges them.
    full_mod.data_objects[str_a.index()].linkage = Linkage::Internal;
    full_mod.data_objects[str_b.index()].linkage = Linkage::Internal;
    full_mod.data_objects[ptr_tbl.index()]
        .relocs
        .push(DataReloc::abs_ptr(0, GlobalRef::Data(str_a), 0));
    full_mod.data_objects[ptr_tbl.index()]
        .relocs
        .push(DataReloc::abs_ptr(4, GlobalRef::Func(f_main), 0));

    let full_obj = compile_module(&full_mod, false, OptLevel::MinSize).unwrap();
    let secs = parse_wasm_sections(&full_obj);

    let imp = secs.iter().find(|s| s.0 == SEC_IMPORT).unwrap().2;
    assert!(
        imp.windows(b"__stack_pointer".len())
            .any(|w| w == b"__stack_pointer")
    );
    assert!(
        imp.windows(b"__indirect_function_table".len())
            .any(|w| w == b"__indirect_function_table")
    );
    assert!(imp.windows(b"ext_helper".len()).any(|w| w == b"ext_helper"));
    assert!(secs.iter().any(|s| s.0 == SEC_DATA));
    assert!(secs.iter().any(|s| s.1.as_deref() == Some("reloc.CODE")));
    assert!(secs.iter().any(|s| s.1.as_deref() == Some("reloc.DATA")));

    // Inspect "linking" v2 subsections: verify version=2, segment info (deduped to 2 segments
    // instead of 3, with STRINGS|MERGEABLE flags on the string segment), and symbol table.
    let linking = secs
        .iter()
        .find(|s| s.1.as_deref() == Some("linking"))
        .unwrap()
        .2;
    let mut pos = 0;
    assert_eq!(read_uleb128_u32(linking, &mut pos), Some(2));
    let mut saw_seg_info = false;
    let mut saw_symtab = false;
    while pos < linking.len() {
        let sub_id = linking[pos];
        pos += 1;
        let sub_len = read_uleb128_u32(linking, &mut pos).unwrap() as usize;
        let sub = &linking[pos..pos + sub_len];
        pos += sub_len;
        if sub_id == WASM_SEGMENT_INFO {
            saw_seg_info = true;
            let mut spos = 0;
            let seg_count = read_uleb128_u32(sub, &mut spos).unwrap();
            // str_a + str_b merged into 1 string segment, plus ptr_tbl = 2 segments total!
            assert_eq!(seg_count, 2, "expected deduplicated rodata segments");
            let name_len = read_uleb128_u32(sub, &mut spos).unwrap() as usize;
            spos += name_len;
            let _align = read_uleb128_u32(sub, &mut spos).unwrap();
            let flags = read_uleb128_u32(sub, &mut spos).unwrap();
            assert_eq!(flags, WASM_SEG_FLAG_STRINGS);
        } else if sub_id == WASM_SYMBOL_TABLE {
            saw_symtab = true;
        }
    }
    assert!(saw_seg_info && saw_symtab);

    // Lazy stub object validation.
    let stub = emit_lazy_stub_object("__wz_deferred_test", b"WZLT\x01\0\0\0payload");
    let stub_secs = parse_wasm_sections(&stub);
    assert!(stub_secs.iter().any(|s| s.1.as_deref() == Some("linking")));
    let wzir = stub_secs
        .iter()
        .find(|s| s.1.as_deref() == Some(".wzir"))
        .expect(".wzir section in lazy stub")
        .2;
    assert_eq!(wzir, b"WZLT\x01\0\0\0payload");
}

#[test]
fn fail_closed_on_unsupported_eh_and_inline_asm() {
    let target = wasm_unknown_target();
    let mut m = Module::new(target);
    let fid = m.define_function(
        "bad_eh",
        Signature::new(vec![], vec![], CallingConv::Wasm),
        None,
    );
    let f = m.defined_func_mut(fid).unwrap();
    let bb0 = f.create_block();
    f.append_inst(
        bb0,
        Inst {
            op: Opcode::Resume,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        },
    );
    let err = compile_module(&m, false, OptLevel::Default).unwrap_err();
    assert!(matches!(err, WasmError::Unsupported(_)), "got {err:?}");
}

// ===========================================================================
// 3. -Oz vs -O0 bytecode size regression test
// ===========================================================================

#[test]
fn oz_produces_strictly_smaller_wasm_than_o0() {
    let target = wasm_unknown_target();
    let mut mb = ModuleBuilder::new(target);

    // Add duplicated internal strings (deduped at -Oz, kept separate at -O0).
    let s1 = mb.add_data(
        "dup_msg_1",
        1,
        DataSection::Rodata,
        b"duplicated rodata message string\0".to_vec(),
    );
    let s2 = mb.add_data(
        "dup_msg_2",
        1,
        DataSection::Rodata,
        b"duplicated rodata message string\0".to_vec(),
    );
    let s3 = mb.add_data(
        "dup_msg_3",
        1,
        DataSection::Rodata,
        b"duplicated rodata message string\0".to_vec(),
    );

    // Build a function with many single-use arithmetic chains, sequential non-overlapping
    // temporaries, and dead intermediates.
    let fid = mb.declare_function(
        "size_bench",
        vec![TypeId::I32, TypeId::I32, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    let mut fb = mb.build_function(fid);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    let a = fb.param(0);
    let b = fb.param(1);
    let c = fb.param(2);

    // Dead computation + long single-use expression tree
    let _dead = fb.add(a, b);
    let mut acc = a;
    for k in 1..=20u128 {
        let ck = fb.const_int(TypeId::I32, k);
        let t1 = fb.mul(b, ck);
        let t2 = fb.binop(Opcode::Xor, InstFlags::NONE, t1, c);
        let t3 = fb.add(t2, ck);
        acc = fb.add(acc, t3);
    }
    let p1 = fb.addr_of_data(s1);
    let p2 = fb.addr_of_data(s2);
    let p3 = fb.addr_of_data(s3);
    let b1 = fb.load(p1, TypeId::I8, 1);
    let b2 = fb.load(p2, TypeId::I8, 1);
    let b3 = fb.load(p3, TypeId::I8, 1);
    let z1 = fb.cast(Opcode::ZExt, b1, TypeId::I32);
    let z2 = fb.cast(Opcode::ZExt, b2, TypeId::I32);
    let z3 = fb.cast(Opcode::ZExt, b3, TypeId::I32);
    let bsum0 = fb.add(z1, z2);
    let bsum = fb.add(bsum0, z3);
    let final_v = fb.add(acc, bsum);
    fb.ret(&[final_v]);
    fb.finish();

    let mut module = mb.finish();
    for d in &mut module.data_objects {
        d.linkage = Linkage::Internal;
    }

    let o0 = compile_module(&module, false, OptLevel::None).unwrap();
    let oz = compile_module(&module, false, OptLevel::MinSize).unwrap();
    eprintln!(
        "wz-wasm size check: -O0={} bytes, -Oz={} bytes (reduction={:.1}%)",
        o0.len(),
        oz.len(),
        (1.0 - (oz.len() as f64 / o0.len() as f64)) * 100.0
    );
    assert!(
        oz.len() < o0.len(),
        "expected -Oz ({} bytes) to be strictly smaller than -O0 ({} bytes)",
        oz.len(),
        o0.len()
    );
}

// ===========================================================================
// 4. Real end-to-end rust-lld + node execution parity vs wz_ir::Interpreter
// ===========================================================================

fn discover_rust_lld() -> Option<PathBuf> {
    if let Ok(out) = Command::new("rustc").args(["--print", "sysroot"]).output()
        && out.status.success()
    {
        let sysroot = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if let Some(found) = find_rust_lld_in_sysroot(Path::new(&sysroot)) {
            return Some(found);
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let toolchains = PathBuf::from(home).join(".rustup").join("toolchains");
        if let Ok(entries) = std::fs::read_dir(&toolchains) {
            let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            dirs.sort();
            for tc in dirs.into_iter().rev() {
                if let Some(found) = find_rust_lld_in_sysroot(&tc) {
                    return Some(found);
                }
            }
        }
    }
    if let Ok(out) = Command::new("rust-lld").arg("--version").output()
        && out.status.success()
    {
        return Some(PathBuf::from("rust-lld"));
    }
    None
}

fn find_rust_lld_in_sysroot(sysroot: &Path) -> Option<PathBuf> {
    let lib_dir = sysroot.join("lib").join("rustlib");
    let entries = std::fs::read_dir(&lib_dir).ok()?;
    for entry in entries.flatten() {
        for name in ["rust-lld", "rust-lld.exe"] {
            let candidate = entry.path().join("bin").join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn discover_node() -> Option<PathBuf> {
    if let Ok(out) = Command::new("node").arg("--version").output()
        && out.status.success()
    {
        return Some(PathBuf::from("node"));
    }
    if let Some(home) = std::env::var_os("HOME") {
        let nvm_dir = PathBuf::from(home).join(".nvm").join("versions").join("node");
        if let Ok(entries) = std::fs::read_dir(&nvm_dir) {
            let mut dirs: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            dirs.sort();
            for ver in dirs.into_iter().rev() {
                let candidate = ver.join("bin").join("node");
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

fn link_and_run_node(
    rust_lld: &Path,
    node: &Path,
    obj_bytes: &[u8],
    tag: &str,
    js_driver: &str,
) -> String {
    let dir = std::env::temp_dir().join(format!("wz_wasm_e2e_{}_{}", std::process::id(), tag));
    let _ = std::fs::create_dir_all(&dir);
    let obj_path = dir.join("mod.o");
    let wasm_path = dir.join("mod.wasm");
    std::fs::write(&obj_path, obj_bytes).expect("write .o");

    let link_out = Command::new(rust_lld)
        .args([
            "-flavor",
            "wasm",
            "--no-entry",
            "--export-all",
            "--allow-undefined",
            "-o",
        ])
        .arg(&wasm_path)
        .arg(&obj_path)
        .output()
        .expect("invoke rust-lld");
    assert!(
        link_out.status.success(),
        "rust-lld failed for {tag}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&link_out.stdout),
        String::from_utf8_lossy(&link_out.stderr)
    );

    let run_out = Command::new(node)
        .arg("-e")
        .arg(js_driver)
        .arg(&wasm_path)
        .output()
        .expect("invoke node");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        run_out.status.success(),
        "node execution failed for {tag}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr)
    );
    String::from_utf8_lossy(&run_out.stdout).trim().to_owned()
}

/// Builds an irreducible 2-entry loop function:
/// entry: if (start_b != 0) goto B else goto A
/// A: acc += 3; n -= 1; if (n > 0) goto B else goto exit
/// B: acc += 5; n -= 1; if (n > 0) goto A else goto exit
/// exit: return acc
fn build_irreducible_loop_module(target: TargetSpec) -> Module {
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "irred_loop",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    let mut fb = mb.build_function(fid);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    let start_b = fb.param(0);
    let n0 = fb.param(1);
    let zero = fb.const_int(TypeId::I32, 0);
    let one = fb.const_int(TypeId::I32, 1);
    let three = fb.const_int(TypeId::I32, 3);
    let five = fb.const_int(TypeId::I32, 5);

    let bb_a = fb.create_block();
    let bb_b = fb.create_block();
    let exit = fb.create_block();

    let s_acc = fb.create_slot(4, 4);
    let s_n = fb.create_slot(4, 4);
    let p_acc = fb.addr_of_slot(s_acc);
    let p_n = fb.addr_of_slot(s_n);
    fb.store(p_acc, zero, 4);
    fb.store(p_n, n0, 4);
    let cond0 = fb.icmp(ICmpPred::Ne, start_b, zero);
    fb.branch(cond0, bb_b, bb_a);

    fb.switch_to_block(bb_a);
    let a_acc = fb.load(p_acc, TypeId::I32, 4);
    let a_acc2 = fb.add(a_acc, three);
    fb.store(p_acc, a_acc2, 4);
    let a_n = fb.load(p_n, TypeId::I32, 4);
    let a_n2 = fb.sub(a_n, one);
    fb.store(p_n, a_n2, 4);
    let a_more = fb.icmp(ICmpPred::Sgt, a_n2, zero);
    fb.branch(a_more, bb_b, exit);

    fb.switch_to_block(bb_b);
    let b_acc = fb.load(p_acc, TypeId::I32, 4);
    let b_acc2 = fb.add(b_acc, five);
    fb.store(p_acc, b_acc2, 4);
    let b_n = fb.load(p_n, TypeId::I32, 4);
    let b_n2 = fb.sub(b_n, one);
    fb.store(p_n, b_n2, 4);
    let b_more = fb.icmp(ICmpPred::Sgt, b_n2, zero);
    fb.branch(b_more, bb_a, exit);

    fb.switch_to_block(exit);
    let final_acc = fb.load(p_acc, TypeId::I32, 4);
    fb.ret(&[final_acc]);
    fb.finish();
    mb.finish()
}

/// Builds a comprehensive multi-feature `wz-ir` test suite module covering:
/// arithmetic, bitops, recursion, phi-swap loop, stack slots + memcpy/memmove/memset,
/// dense & signed `br_table` switch, indirect function calls + `.rodata`
/// function table & data relocs, `i64`/`i128`, and IEEE-754 `f64`.
fn build_full_parity_module(target: TargetSpec) -> Module {
    let mut mb = ModuleBuilder::new(target);

    // Static data: constant string + mutable buffer + function table + pointer with addend.
    let ro_bytes = mb.add_data("ro_bytes", 4, DataSection::Rodata, b"ABCDEFGH\0".to_vec());
    let mut_buf = mb.add_data(
        "mut_buf",
        4,
        DataSection::Data,
        vec![10, 20, 30, 40, 50, 60, 70, 80],
    );
    let fn_tbl = mb.add_data("fn_tbl", 4, DataSection::Rodata, vec![0u8; 8]);
    let ptr_with_addend = mb.add_data("ptr_with_addend", 4, DataSection::Rodata, vec![0u8; 4]);

    // 1. Recursive Fibonacci: fib(n: i32) -> i32
    let f_fib = mb.declare_function(
        "fib",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_fib);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let n = fb.param(0);
        let two = fb.const_int(TypeId::I32, 2);
        let one = fb.const_int(TypeId::I32, 1);
        let base_bb = fb.create_block();
        let rec_bb = fb.create_block();
        let cond = fb.icmp(ICmpPred::Slt, n, two);
        fb.branch(cond, base_bb, rec_bb);

        fb.switch_to_block(base_bb);
        fb.ret(&[n]);

        fb.switch_to_block(rec_bb);
        let n1 = fb.sub(n, one);
        let n2 = fb.sub(n, two);
        let r1 = fb.call(f_fib, &[n1], TypeId::I32, None, None).unwrap();
        let r2 = fb.call(f_fib, &[n2], TypeId::I32, None, None).unwrap();
        let sum = fb.add(r1, r2);
        fb.ret(&[sum]);
        fb.finish();
    }

    // 2. Parallel phi-swap loop (tests cycle-free stack-based phi copy!):
    //    iter_fib(n: i32) -> i64
    let f_iter_fib = mb.declare_function(
        "iter_fib",
        vec![TypeId::I32],
        vec![TypeId::I64],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_iter_fib);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let n = fb.param(0);
        let zero32 = fb.const_int(TypeId::I32, 0);
        let one32 = fb.const_int(TypeId::I32, 1);
        let zero64 = fb.const_int(TypeId::I64, 0);
        let one64 = fb.const_int(TypeId::I64, 1);

        let hdr = fb.create_block();
        let body = fb.create_block();
        let exit = fb.create_block();
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (i_inst, i_phi) = fb.phi(TypeId::I32, &[(entry, zero32)]);
        let (a_inst, a_phi) = fb.phi(TypeId::I64, &[(entry, zero64)]);
        let (b_inst, b_phi) = fb.phi(TypeId::I64, &[(entry, one64)]);
        let cond = fb.icmp(ICmpPred::Slt, i_phi, n);
        fb.branch(cond, body, exit);

        fb.switch_to_block(body);
        let next_i = fb.add(i_phi, one32);
        let next_b = fb.add(a_phi, b_phi);
        fb.jump(hdr);
        fb.add_phi_incoming(i_inst, body, next_i);
        fb.add_phi_incoming(a_inst, body, b_phi);
        fb.add_phi_incoming(b_inst, body, next_b);

        fb.switch_to_block(exit);
        fb.ret(&[a_phi]);
        fb.finish();
    }

    // 3. Bit manipulation + arithmetic: bit_mix(x: i32, y: i32) -> i32
    let f_bit_mix = mb.declare_function(
        "bit_mix",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_bit_mix);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let y = fb.param(1);
        let r1 = fb.binop(Opcode::Rotl, InstFlags::NONE, x, y);
        let r2 = fb.binop(Opcode::Rotr, InstFlags::NONE, y, x);
        let c1 = fb.unop(Opcode::Clz, InstFlags::NONE, r1);
        let c2 = fb.unop(Opcode::Ctz, InstFlags::NONE, r2);
        let rx = fb.binop(Opcode::Xor, InstFlags::NONE, r1, r2);
        let p1 = fb.unop(Opcode::Popcnt, InstFlags::NONE, rx);
        let bs = fb.unop(Opcode::Bswap, InstFlags::NONE, x);
        let br = fb.unop(Opcode::BitRev, InstFlags::NONE, y);
        let c12 = fb.add(c1, c2);
        let s1 = fb.add(c12, p1);
        let s2 = fb.add(bs, br);
        let acc = fb.binop(Opcode::Xor, InstFlags::NONE, s1, s2);
        fb.ret(&[acc]);
        fb.finish();
    }

    // 4. Dense signed br_table switch (-2..=2): switch_test(k: i32) -> i32
    let f_switch = mb.declare_function(
        "switch_test",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_switch);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let k = fb.param(0);
        let bm2 = fb.create_block();
        let bm1 = fb.create_block();
        let b0 = fb.create_block();
        let b1 = fb.create_block();
        let b2 = fb.create_block();
        let bdef = fb.create_block();
        let merge = fb.create_block();
        fb.switch(
            k,
            bdef,
            vec![
                ((-2i32) as u32 as u128, bm2),
                ((-1i32) as u32 as u128, bm1),
                (0, b0),
                (1, b1),
                (2, b2),
            ],
        );

        let mut arms = Vec::new();
        for (bb, val) in [
            (bm2, 11u128),
            (bm1, 22),
            (b0, 33),
            (b1, 44),
            (b2, 55),
            (bdef, 99),
        ] {
            fb.switch_to_block(bb);
            let v = fb.const_int(TypeId::I32, val);
            fb.jump(merge);
            arms.push((bb, v));
        }

        fb.switch_to_block(merge);
        let (_, res) = fb.phi(TypeId::I32, &arms);
        fb.ret(&[res]);
        fb.finish();
    }

    // 5. Indirect call helpers & indirect dispatcher via both AddrOfGlobal(Func) and .rodata table:
    let f_add10 = mb.declare_function(
        "add10",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_add10);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let ten = fb.const_int(TypeId::I32, 10);
        let r = fb.add(fb.param(0), ten);
        fb.ret(&[r]);
        fb.finish();
    }
    let f_mul3 = mb.declare_function(
        "mul3",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_mul3);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let three = fb.const_int(TypeId::I32, 3);
        let r = fb.mul(fb.param(0), three);
        fb.ret(&[r]);
        fb.finish();
    }
    let f_indirect = mb.declare_function(
        "indirect_test",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_indirect);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let which = fb.param(0);
        let x = fb.param(1);
        let sig = Signature::new(vec![TypeId::I32], vec![TypeId::I32], CallingConv::Wasm);
        // Load function pointer from static .rodata table `fn_tbl[which & 1]`
        let one = fb.const_int(TypeId::I32, 1);
        let idx = fb.binop(Opcode::And, InstFlags::NONE, which, one);
        let two = fb.const_int(TypeId::I32, 2);
        let byte_off = fb.binop(Opcode::Shl, InstFlags::NONE, idx, two);
        let tbl_base = fb.addr_of_data(fn_tbl);
        let slot_ptr = fb.ptr_offset(tbl_base, byte_off);
        let fptr = fb.load(slot_ptr, TypeId::PTR, 4);
        let r1 = fb
            .indirect_call(fptr, sig.clone(), &[x], None, None)
            .unwrap();
        let fptr2 = fb.addr_of_func(f_add10);
        let r2 = fb.indirect_call(fptr2, sig, &[r1], None, None).unwrap();
        fb.ret(&[r2]);
        fb.finish();
    }

    // 6. Stack slots, memcpy, memmove (overlapping!), memset, & rodata reloc with addend:
    let f_mem = mb.declare_function(
        "mem_test",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_mem);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let seed = fb.param(0);
        let slot = fb.create_slot(16, 4);
        let p = fb.addr_of_slot(slot);
        let byte_v = fb.cast(Opcode::Trunc, seed, TypeId::I8);
        let len16 = fb.const_int(TypeId::I64, 16);
        fb.memset(p, byte_v, len16, 1, false);

        // Copy 8 bytes from ro_bytes into slot[0..8]
        let ro_p = fb.addr_of_data(ro_bytes);
        let len8 = fb.const_int(TypeId::I64, 8);
        fb.memcpy(p, ro_p, len8, 1, false);

        // Overlapping memmove: slot[2..8] <- slot[0..6]
        let off2 = fb.const_int(TypeId::I32, 2);
        let p2 = fb.ptr_offset(p, off2);
        let len6 = fb.const_int(TypeId::I64, 6);
        fb.memmove(p2, p, len6, 1, false);

        // Read back slot[0..4] as i32, plus byte pointed to by ptr_with_addend (&ro_bytes + 3 = 'D')
        // plus mut_buf[1] (20)
        let w0 = fb.load(p, TypeId::I32, 4);
        let rel_ptr_loc = fb.addr_of_data(ptr_with_addend);
        let rel_ptr = fb.load(rel_ptr_loc, TypeId::PTR, 4);
        let d_b = fb.load(rel_ptr, TypeId::I8, 1);
        let d_ch = fb.cast(Opcode::ZExt, d_b, TypeId::I32);
        let mb_ptr = fb.addr_of_data(mut_buf);
        let off1 = fb.const_int(TypeId::I32, 1);
        let mb1_p = fb.ptr_offset(mb_ptr, off1);
        let mb1_b = fb.load(mb1_p, TypeId::I8, 1);
        let mb1 = fb.cast(Opcode::ZExt, mb1_b, TypeId::I32);
        let wd = fb.add(w0, d_ch);
        let total = fb.add(wd, mb1);
        fb.ret(&[total]);
        fb.finish();
    }

    // 7. i128 arithmetic & division (add, mul, sdiv, urem, lshr, trunc -> folded to i64):
    let f_i128 = mb.declare_function(
        "i128_test",
        vec![TypeId::I64, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_i128);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let a64 = fb.param(0);
        let b64 = fb.param(1);
        let a = fb.cast(Opcode::SExt, a64, TypeId::I128);
        let b = fb.cast(Opcode::ZExt, b64, TypeId::I128);
        let big = fb.const_int(
            TypeId::I128,
            0x0000_0001_0000_0002_0000_0003_0000_0005u128,
        );
        let sum = fb.add(a, big);
        let prod = fb.mul(sum, b);
        let div_by = fb.const_int(TypeId::I128, 97);
        let q = fb.sdiv(prod, div_by);
        let r = fb.urem(prod, div_by);
        let sh = fb.const_int(TypeId::I128, 17);
        let qr = fb.add(q, r);
        let shifted = fb.binop(Opcode::LShr, InstFlags::NONE, qr, sh);
        let hi_shift = fb.const_int(TypeId::I128, 64);
        let hi128 = fb.binop(Opcode::LShr, InstFlags::NONE, shifted, hi_shift);
        let hi = fb.cast(Opcode::Trunc, hi128, TypeId::I64);
        let lo = fb.cast(Opcode::Trunc, shifted, TypeId::I64);
        let folded = fb.binop(Opcode::Xor, InstFlags::NONE, lo, hi);
        fb.ret(&[folded]);
        fb.finish();
    }

    // 8. IEEE-754 f64 arithmetic, fmin/fmax with NaN, fround, fcmp, fptosi_sat:
    let f_float = mb.declare_function(
        "float_test",
        vec![TypeId::F64, TypeId::F64],
        vec![TypeId::I64],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_float);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let y = fb.param(1);
        let nan = fb.const_float_bits(TypeId::F64, f64::NAN.to_bits() as u128);
        let two_f = fb.const_f64(2.0);
        let xy = fb.binop(Opcode::FMul, InstFlags::NONE, x, y);
        let x2 = fb.binop(Opcode::FDiv, InstFlags::NONE, x, two_f);
        let s = fb.binop(Opcode::FAdd, InstFlags::NONE, xy, x2);
        let r = fb.unop(Opcode::FRound, InstFlags::NONE, s);
        let mn = fb.binop(Opcode::FMin, InstFlags::NONE, r, nan); // IEEE minNum -> r!
        let mx = fb.binop(Opcode::FMax, InstFlags::NONE, nan, mn); // IEEE maxNum -> mn!
        let cmp_ord = fb.fcmp(FCmpPred::Ord, mx, y);
        let cmp_uno = fb.fcmp(FCmpPred::Uno, mx, nan);
        let sat = fb.cast(Opcode::FPToSISat, mx, TypeId::I64);
        let bits = fb.cast(Opcode::Bitcast, mx, TypeId::I64);
        let both = fb.binop(Opcode::And, InstFlags::NONE, cmp_ord, cmp_uno);
        let flags = fb.cast(Opcode::ZExt, both, TypeId::I64);
        let sf = fb.add(sat, flags);
        let out = fb.binop(Opcode::Xor, InstFlags::NONE, sf, bits);
        fb.ret(&[out]);
        fb.finish();
    }

    let mut module = mb.finish();
    // Wire DataRelocs into fn_tbl and ptr_with_addend:
    module.data_objects[fn_tbl.index()]
        .relocs
        .push(DataReloc::abs_ptr(0, GlobalRef::Func(f_add10), 0));
    module.data_objects[fn_tbl.index()]
        .relocs
        .push(DataReloc::abs_ptr(4, GlobalRef::Func(f_mul3), 0));
    module.data_objects[ptr_with_addend.index()]
        .relocs
        .push(DataReloc::abs_ptr(0, GlobalRef::Data(ro_bytes), 3));

    module
}

fn eval_interp_i32(module: &Module, name: &str, args: &[InterpValue]) -> i32 {
    let mut interp = Interpreter::new(module, InterpConfig::default());
    let fid = module.find_func_by_name(name).unwrap();
    let outcome = interp.run(fid, args).expect("interp run");
    let InterpStatus::Returned(vals) = outcome.status else {
        panic!("expected Returned for {name}, got {:?}", outcome.status);
    };
    match &vals[0] {
        InterpValue::Int { bits, .. } => (*bits as u32) as i32,
        other => panic!("expected Int for {name}, got {other:?}"),
    }
}

fn eval_interp_i64(module: &Module, name: &str, args: &[InterpValue]) -> i64 {
    let mut interp = Interpreter::new(module, InterpConfig::default());
    let fid = module.find_func_by_name(name).unwrap();
    let outcome = interp.run(fid, args).expect("interp run");
    let InterpStatus::Returned(vals) = outcome.status else {
        panic!("expected Returned for {name}, got {:?}", outcome.status);
    };
    match &vals[0] {
        InterpValue::Int { bits, .. } => (*bits as u64) as i64,
        other => panic!("expected Int for {name}, got {other:?}"),
    }
}

#[test]
fn e2e_rust_lld_node_bit_exact_parity_against_wz_ir_interp() {
    let Some(rust_lld) = discover_rust_lld() else {
        eprintln!("SKIP: rust-lld not found");
        return;
    };
    let Some(node) = discover_node() else {
        eprintln!("SKIP: node not found");
        return;
    };

    // Test both `wasm32-unknown-unknown` (with bulk_memory on AND off) and `wasm32-wasip1`,
    // across `-O0`, `-O2`, and `-Oz`!
    let configs = [
        ("unknown_o0", wasm_unknown_target(), OptLevel::None),
        ("unknown_o2", wasm_unknown_target(), OptLevel::Default),
        ("unknown_oz", wasm_unknown_target(), OptLevel::MinSize),
        (
            "unknown_nobulk_o2",
            wasm_unknown_target()
                .with_features(CpuFeatures::Wasm32(WasmFeatures {
                    bulk_memory: false,
                    sign_ext: false,
                    ..WasmFeatures::baseline()
                }))
                .unwrap(),
            OptLevel::Default,
        ),
        (
            "unknown_reftypes_o2",
            wasm_unknown_target()
                .with_features(CpuFeatures::Wasm32(WasmFeatures {
                    reference_types: true,
                    ..WasmFeatures::baseline()
                }))
                .unwrap(),
            OptLevel::Default,
        ),
        ("wasip1_o2", wasm_wasip1_target(), OptLevel::Default),
    ];

    let ref_module = build_full_parity_module(wasm_unknown_target());
    verify_module(&ref_module).expect("parity module IR valid");

    // Compute authoritative reference values from `wz_ir::Interpreter`.
    let exp_fib = eval_interp_i32(&ref_module, "fib", &[InterpValue::i32(20)]);
    let exp_iter_fib = eval_interp_i64(&ref_module, "iter_fib", &[InterpValue::i32(45)]);
    let exp_bit_mix = eval_interp_i32(
        &ref_module,
        "bit_mix",
        &[
            InterpValue::i32(0x1234_5678u32 as i32),
            InterpValue::i32(-0x55AA_3311i32),
        ],
    );
    let exp_sw: Vec<i32> = [-3, -2, -1, 0, 1, 2, 3]
        .iter()
        .map(|&k| eval_interp_i32(&ref_module, "switch_test", &[InterpValue::i32(k)]))
        .collect();
    let exp_ind0 = eval_interp_i32(
        &ref_module,
        "indirect_test",
        &[InterpValue::i32(0), InterpValue::i32(7)],
    );
    let exp_ind1 = eval_interp_i32(
        &ref_module,
        "indirect_test",
        &[InterpValue::i32(1), InterpValue::i32(7)],
    );
    let exp_mem = eval_interp_i32(&ref_module, "mem_test", &[InterpValue::i32(0x41)]);
    let exp_i128 = eval_interp_i64(
        &ref_module,
        "i128_test",
        &[
            InterpValue::i64(-123_456_789_012i64),
            InterpValue::i64(987_654_321i64),
        ],
    );
    let exp_float = eval_interp_i64(
        &ref_module,
        "float_test",
        &[InterpValue::f64(-3.5), InterpValue::f64(1.25)],
    );

    let expected = format!(
        "{exp_fib},{exp_iter_fib},{exp_bit_mix},{},{exp_ind0},{exp_ind1},{exp_mem},{exp_i128},{exp_float}",
        exp_sw
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(":")
    );

    let js_driver = r#"
const fs = require('fs');
const { WASI } = require('node:wasi');
const wasmPath = process.argv[1];
const bytes = fs.readFileSync(wasmPath);
(async () => {
  const wasi = new WASI({ version: 'preview1' });
  const { instance } = await WebAssembly.instantiate(bytes, {
    wasi_snapshot_preview1: wasi.wasiImport,
  });
  const e = instance.exports;
  const fib = e.fib(20);
  const iterFib = e.iter_fib(45);
  const bitMix = e.bit_mix(0x12345678 | 0, -0x55aa3311 | 0);
  const sw = [-3, -2, -1, 0, 1, 2, 3].map(k => e.switch_test(k)).join(':');
  const ind0 = e.indirect_test(0, 7);
  const ind1 = e.indirect_test(1, 7);
  const mem = e.mem_test(0x41);
  const i128 = e.i128_test(-123456789012n, 987654321n);
  const flt = e.float_test(-3.5, 1.25);
  console.log(`${fib},${iterFib},${bitMix},${sw},${ind0},${ind1},${mem},${i128},${flt}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;

    for (tag, target, opt) in configs {
        let m = build_full_parity_module(target);
        let obj = compile_module(&m, false, opt).expect("compile parity module");
        let actual = link_and_run_node(&rust_lld, &node, &obj, tag, js_driver);
        assert_eq!(
            actual, expected,
            "bit-exact parity mismatch for {tag} ({target}, {opt})"
        );
    }

    // Also run the irreducible 2-entry loop end-to-end in node and check parity!
    let irred_mod = build_irreducible_loop_module(wasm_unknown_target());
    let irred_exp0 = eval_interp_i32(
        &irred_mod,
        "irred_loop",
        &[InterpValue::i32(0), InterpValue::i32(7)],
    );
    let irred_exp1 = eval_interp_i32(
        &irred_mod,
        "irred_loop",
        &[InterpValue::i32(1), InterpValue::i32(7)],
    );
    let irred_obj = compile_module(&irred_mod, false, OptLevel::Default).unwrap();
    let irred_js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  console.log(`${instance.exports.irred_loop(0, 7)},${instance.exports.irred_loop(1, 7)}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;
    let irred_actual = link_and_run_node(&rust_lld, &node, &irred_obj, "irred_loop", irred_js);
    assert_eq!(irred_actual, format!("{irred_exp0},{irred_exp1}"));

    // Also test nested loops with both `continue` and `break` end-to-end in node!
    let nested_mod = build_nested_loop_break_continue_module(wasm_unknown_target());
    verify_module(&nested_mod).expect("nested loop IR valid");
    let n_exp = eval_interp_i32(
        &nested_mod,
        "nested_bc",
        &[InterpValue::i32(10), InterpValue::i32(10)],
    );
    let n_obj = compile_module(&nested_mod, false, OptLevel::Default).unwrap();
    let n_js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  console.log(`${instance.exports.nested_bc(10, 10)}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;
    let n_actual = link_and_run_node(&rust_lld, &node, &n_obj, "nested_bc", n_js);
    assert_eq!(n_actual, n_exp.to_string());
}

/// Nested loop with inner `continue` (when j is even) and inner `break` (when j == 7):
/// ```
/// acc = 0
/// for i in 0..outer {
///     for j in 0..inner {
///         if j == 7 { break; }
///         if (j & 1) == 0 { continue; }
///         acc += i * 10 + j;
///     }
/// }
/// ```
fn build_nested_loop_break_continue_module(target: TargetSpec) -> Module {
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "nested_bc",
        vec![TypeId::I32, TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    let mut fb = mb.build_function(fid);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    let outer_n = fb.param(0);
    let inner_n = fb.param(1);
    let zero = fb.const_int(TypeId::I32, 0);
    let one = fb.const_int(TypeId::I32, 1);
    let seven = fb.const_int(TypeId::I32, 7);
    let ten = fb.const_int(TypeId::I32, 10);

    let outer_hdr = fb.create_block();
    let inner_hdr = fb.create_block();
    let inner_check_even = fb.create_block();
    let inner_body = fb.create_block();
    let inner_latch = fb.create_block();
    let outer_latch = fb.create_block();
    let exit = fb.create_block();
    fb.jump(outer_hdr);

    fb.switch_to_block(outer_hdr);
    let (i_inst, i_phi) = fb.phi(TypeId::I32, &[(entry, zero)]);
    let (acc_o_inst, acc_o) = fb.phi(TypeId::I32, &[(entry, zero)]);
    let c_o = fb.icmp(ICmpPred::Slt, i_phi, outer_n);
    fb.branch(c_o, inner_hdr, exit);

    fb.switch_to_block(inner_hdr);
    let (j_inst, j_phi) = fb.phi(TypeId::I32, &[(outer_hdr, zero)]);
    let (acc_i_inst, acc_i) = fb.phi(TypeId::I32, &[(outer_hdr, acc_o)]);
    let c_i = fb.icmp(ICmpPred::Slt, j_phi, inner_n);
    fb.branch(c_i, inner_check_even, outer_latch);

    fb.switch_to_block(inner_check_even);
    let is_seven = fb.icmp(ICmpPred::Eq, j_phi, seven);
    let not_seven_bb = fb.create_block();
    fb.branch(is_seven, outer_latch, not_seven_bb);

    fb.switch_to_block(not_seven_bb);
    let j_lsb = fb.binop(Opcode::And, InstFlags::NONE, j_phi, one);
    let is_even = fb.icmp(ICmpPred::Eq, j_lsb, zero);
    fb.branch(is_even, inner_latch, inner_body);

    fb.switch_to_block(inner_body);
    let prod = fb.mul(i_phi, ten);
    let term = fb.add(prod, j_phi);
    let acc_next = fb.add(acc_i, term);
    fb.jump(inner_latch);

    fb.switch_to_block(inner_latch);
    let (_, acc_merged) = fb.phi(TypeId::I32, &[(not_seven_bb, acc_i), (inner_body, acc_next)]);
    let j_next = fb.add(j_phi, one);
    fb.jump(inner_hdr);
    fb.add_phi_incoming(j_inst, inner_latch, j_next);
    fb.add_phi_incoming(acc_i_inst, inner_latch, acc_merged);

    fb.switch_to_block(outer_latch);
    let (_, acc_after_inner) = fb.phi(
        TypeId::I32,
        &[(inner_hdr, acc_i), (inner_check_even, acc_i)],
    );
    let i_next = fb.add(i_phi, one);
    fb.jump(outer_hdr);
    fb.add_phi_incoming(i_inst, outer_latch, i_next);
    fb.add_phi_incoming(acc_o_inst, outer_latch, acc_after_inner);

    fb.switch_to_block(exit);
    fb.ret(&[acc_o]);
    fb.finish();
    mb.finish()
}

// ===========================================================================
// 5. Targeted regression tests (transitive load barrier, ZST slot, SW sat
//    FP-to-int without nontrapping_fptoint, undefined extern static linking)
// ===========================================================================

fn build_load_store_barrier_module(target: TargetSpec) -> Module {
    let mut mb = ModuleBuilder::new(target);

    // 1. `let old = *p + 1; *p = 999; old` (and deeper chain `((*p + 1) * 3) ^ 7`)
    let f_add = mb.declare_function(
        "load_add_then_store",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_add);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let slot = fb.create_slot(4, 4);
        let p = fb.addr_of_slot(slot);
        fb.store(p, x, 4);
        let v = fb.load(p, TypeId::I32, 4);
        let one = fb.const_int(TypeId::I32, 1);
        let three = fb.const_int(TypeId::I32, 3);
        let seven = fb.const_int(TypeId::I32, 7);
        let old1 = fb.add(v, one);
        let old2 = fb.mul(old1, three);
        let old = fb.binop(Opcode::Xor, InstFlags::NONE, old2, seven);
        let c999 = fb.const_int(TypeId::I32, 999);
        fb.store(p, c999, 4);
        fb.ret(&[old]);
        fb.finish();
    }

    // 2. `let f = *p == 0; *p = 1; if f { 10 } else { 20 }`
    let f_br = mb.declare_function(
        "load_cmp_then_store_branch",
        vec![TypeId::I32],
        vec![TypeId::I32],
        CallingConv::Wasm,
    );
    {
        let mut fb = mb.build_function(f_br);
        let entry = fb.create_block();
        let then_bb = fb.create_block();
        let else_bb = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let slot = fb.create_slot(4, 4);
        let p = fb.addr_of_slot(slot);
        fb.store(p, x, 4);
        let v = fb.load(p, TypeId::I32, 4);
        let zero = fb.const_int(TypeId::I32, 0);
        let one = fb.const_int(TypeId::I32, 1);
        let f = fb.icmp(ICmpPred::Eq, v, zero);
        fb.store(p, one, 4);
        fb.branch(f, then_bb, else_bb);

        fb.switch_to_block(then_bb);
        let c10 = fb.const_int(TypeId::I32, 10);
        fb.ret(&[c10]);

        fb.switch_to_block(else_bb);
        let c20 = fb.const_int(TypeId::I32, 20);
        fb.ret(&[c20]);
        fb.finish();
    }

    mb.finish()
}

#[test]
fn e2e_transitive_load_across_store_barrier_parity() {
    let Some(rust_lld) = discover_rust_lld() else {
        eprintln!("SKIP: rust-lld not found");
        return;
    };
    let Some(node) = discover_node() else {
        eprintln!("SKIP: node not found");
        return;
    };

    let ref_mod = build_load_store_barrier_module(wasm_unknown_target());
    verify_module(&ref_mod).expect("barrier module IR valid");

    let exp_add_41 = eval_interp_i32(&ref_mod, "load_add_then_store", &[InterpValue::i32(41)]);
    let exp_add_0 = eval_interp_i32(&ref_mod, "load_add_then_store", &[InterpValue::i32(0)]);
    let exp_br_0 = eval_interp_i32(
        &ref_mod,
        "load_cmp_then_store_branch",
        &[InterpValue::i32(0)],
    );
    let exp_br_5 = eval_interp_i32(
        &ref_mod,
        "load_cmp_then_store_branch",
        &[InterpValue::i32(5)],
    );
    assert_eq!(exp_add_41, ((41 + 1) * 3) ^ 7);
    assert_eq!(exp_br_0, 10);
    assert_eq!(exp_br_5, 20);
    let expected = format!("{exp_add_41},{exp_add_0},{exp_br_0},{exp_br_5}");

    let js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  const e = instance.exports;
  console.log(`${e.load_add_then_store(41)},${e.load_add_then_store(0)},${e.load_cmp_then_store_branch(0)},${e.load_cmp_then_store_branch(5)}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;

    for (tag, opt) in [
        ("barrier_o0", OptLevel::None),
        ("barrier_o2", OptLevel::Default),
        ("barrier_oz", OptLevel::MinSize),
    ] {
        let obj = compile_module(&ref_mod, false, opt).expect("compile barrier module");
        let actual = link_and_run_node(&rust_lld, &node, &obj, tag, js);
        assert_eq!(actual, expected, "barrier miscompilation at {tag}");
    }
}

#[test]
fn wasm_imports_and_custom_sections_survive_linking() {
    let mut mb = ModuleBuilder::new(wasm_unknown_target());
    let import = mb.declare_extern(
        "rust_symbol",
        Signature::new(vec![TypeId::I32], vec![TypeId::I32], CallingConv::Wasm),
    );
    let metadata = mb.add_data("meta", 1, DataSection::Rodata, vec![3, 5, 7]);
    let fid = mb.declare_function("observe", vec![TypeId::I32], vec![TypeId::I32], CallingConv::Wasm);
    let mut fb = mb.build_function(fid);
    let entry = fb.create_block();
    fb.switch_to_block(entry);
    let input = fb.param(0);
    let output = fb.call(import, &[input], TypeId::I32, None, None).unwrap();
    fb.ret(&[output]);
    fb.finish();
    let module = mb.finish();
    verify_module(&module).unwrap();
    let functions = [(import, "worker\0notify".to_owned())].into_iter().collect();
    let data = [(metadata, "worker_meta".to_owned())].into_iter().collect();
    let sections = wz_wasm::emit::LinkSections { functions: Some(&functions), data: Some(&data) };
    let obj = wz_wasm::emit::compile_module_impl(&module, &FxHashSet::default(), false, OptLevel::None, sections).unwrap();
    if let (Some(linker), Some(node)) = (discover_rust_lld(), discover_node()) {
        let js = r#"
const bytes = require('fs').readFileSync(process.argv[1]);
const module = new WebAssembly.Module(bytes);
const meta = WebAssembly.Module.customSections(module, "worker_meta");
const { observe } = new WebAssembly.Instance(module, {worker: {notify: x => x + 1}}).exports;
console.log(observe(41), Array.from(new Uint8Array(meta[0])).join(","));
"#;
        assert_eq!(link_and_run_node(&linker, &node, &obj, "wasm_import", js), "42 3,5,7");
    }
}

#[test]
fn i128_to_float_preserves_sign_and_rounds_once() {
    let mut mb = ModuleBuilder::new(wasm_unknown_target());
    for (name, cast, ty) in [
        ("signed", Opcode::SIToFP, TypeId::F64),
        ("unsigned", Opcode::UIToFP, TypeId::F64),
        ("small", Opcode::UIToFP, TypeId::F32),
    ] {
        let fid = mb.declare_function(name, vec![TypeId::I64, TypeId::I64], vec![ty], CallingConv::Wasm);
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let low = fb.param(0);
        let high = fb.param(1);
        let low = fb.cast(Opcode::ZExt, low, TypeId::I128);
        let high = fb.cast(Opcode::ZExt, high, TypeId::I128);
        let shift = fb.const_int(TypeId::I128, 64);
        let upper = fb.binop(Opcode::Shl, InstFlags::NONE, high, shift);
        let value = fb.add(upper, low);
        let result = fb.cast(cast, value, ty);
        fb.ret(&[result]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).unwrap();
    let obj = compile_module(&module, false, OptLevel::None).unwrap();
    if let (Some(linker), Some(node)) = (discover_rust_lld(), discover_node()) {
        let js = r#"
const bytes = require('fs').readFileSync(process.argv[1]);
const { signed, unsigned, small } = new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
for (const n of [0n, -1n, -(1n << 127n), (1n << 128n) - 1n, (1n << 100n) + (1n << 47n) + 1n, (1n << 64n) + 2048n]) {
  const high = n >> 64n;
  const u = BigInt.asUintN(128, n);
  if (signed(n, high) !== Number(BigInt.asIntN(128, n)) || unsigned(n, high) !== Number(u) || small(n, high) !== Math.fround(Number(u))) throw Error(String(n));
}
console.log("ok");
"#;
        assert_eq!(link_and_run_node(&linker, &node, &obj, "signed", js), "ok");
    }
}

#[test]
fn checked_i128_arithmetic_preserves_carries_and_signs() {
    let mut mb = ModuleBuilder::new(wasm_unknown_target());
    let fid = mb.declare_function("checked", vec![TypeId::I64], vec![TypeId::I32], CallingConv::Wasm);
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let arg = fb.param(0);
        let rhs = fb.cast(Opcode::SExt, arg, TypeId::I128);
        let mut flags = fb.const_int(TypeId::I32, 0);
        for (opcode, signed, value) in [
            (Opcode::AddOverflow, false, u128::MAX),
            (Opcode::SubOverflow, false, 0),
            (Opcode::AddOverflow, true, i128::MAX as u128),
            (Opcode::SubOverflow, true, i128::MIN as u128),
            (Opcode::MulOverflow, false, u128::MAX),
            (Opcode::MulOverflow, true, i128::MIN as u128),
        ] {
            let lhs = fb.const_int(TypeId::I128, value);
            let result = fb.int_overflow(opcode, signed, lhs, rhs);
            let overflow = fb.extract_result(result, 1);
            let bit = fb.cast(Opcode::ZExt, overflow, TypeId::I32);
            let doubled = fb.add(flags, flags);
            flags = fb.add(doubled, bit);
        }
        fb.ret(&[flags]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).unwrap();
    let obj = compile_module(&module, false, OptLevel::None).unwrap();
    if let (Some(linker), Some(node)) = (discover_rust_lld(), discover_node()) {
        let js = r#"
const bytes = require('fs').readFileSync(process.argv[1]);
const { checked } = new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
console.log(checked(0n), checked(1n), checked(2n), checked(-1n));
"#;
        assert_eq!(link_and_run_node(&linker, &node, &obj, "checked", js), "0 60 63 51");
    }
}

#[test]
fn e2e_zst_addr_of_slot_frameless() {
    let mut mb = ModuleBuilder::new(wasm_unknown_target());
    let fid = mb.declare_function("zst_ptr", vec![], vec![TypeId::I32], CallingConv::Wasm);
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let zst = fb.create_slot(0, 8);
        let p = fb.addr_of_slot(zst);
        let as_i32 = fb.cast(Opcode::PtrToInt, p, TypeId::I32);
        fb.ret(&[as_i32]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).expect("zst IR valid");

    let obj = compile_module(&module, false, OptLevel::Default).expect("compile ZST slot");
    // Must NOT import `__stack_pointer` for a ZST-only frameless function.
    let obj_str = String::from_utf8_lossy(&obj);
    assert!(
        !obj_str.contains("__stack_pointer"),
        "ZST-only function should stay frameless without importing __stack_pointer"
    );

    if let (Some(rust_lld), Some(node)) = (discover_rust_lld(), discover_node()) {
        let js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  console.log(`${instance.exports.zst_ptr()}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;
        let actual = link_and_run_node(&rust_lld, &node, &obj, "zst_slot", js);
        let ptr_val: i32 = actual.parse().expect("i32 ptr");
        assert!(ptr_val > 0 && ptr_val % 8 == 0, "got ptr_val={ptr_val}");
    }
}

#[test]
fn e2e_sw_saturating_fp_to_int_without_nontrapping_fptoint() {
    let mvp_target = wasm_unknown_target()
        .with_features(CpuFeatures::Wasm32(WasmFeatures {
            nontrapping_fptoint: false,
            ..WasmFeatures::baseline()
        }))
        .unwrap();

    let mut mb = ModuleBuilder::new(mvp_target);
    let specs: &[(&str, TypeId, Opcode, TypeId)] = &[
        ("f32_to_i32", TypeId::F32, Opcode::FPToSISat, TypeId::I32),
        ("f32_to_u32", TypeId::F32, Opcode::FPToUISat, TypeId::I32),
        ("f64_to_i32", TypeId::F64, Opcode::FPToSISat, TypeId::I32),
        ("f64_to_u32", TypeId::F64, Opcode::FPToUISat, TypeId::I32),
        ("f32_to_i64", TypeId::F32, Opcode::FPToSISat, TypeId::I64),
        ("f32_to_u64", TypeId::F32, Opcode::FPToUISat, TypeId::I64),
        ("f64_to_i64", TypeId::F64, Opcode::FPToSISat, TypeId::I64),
        ("f64_to_u64", TypeId::F64, Opcode::FPToUISat, TypeId::I64),
    ];
    for &(name, src_ty, op, dst_ty) in specs {
        let fid = mb.declare_function(name, vec![src_ty], vec![dst_ty], CallingConv::Wasm);
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let r = fb.cast(op, x, dst_ty);
        fb.ret(&[r]);
        fb.finish();
    }
    let module = mb.finish();
    verify_module(&module).expect("sw sat fp->int IR valid");

    let obj = compile_module(&module, false, OptLevel::Default).expect("compile sw sat");

    let Some(rust_lld) = discover_rust_lld() else {
        eprintln!("SKIP: rust-lld not found");
        return;
    };
    let Some(node) = discover_node() else {
        eprintln!("SKIP: node not found");
        return;
    };

    let f32_inputs = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.5,
        0.5,
        42.75,
        -42.75,
        1e30,
        -1e30,
    ];
    let f64_inputs = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.5,
        0.5,
        42.75,
        -42.75,
        2147483647.5,
        4294967295.5,
        1e30,
        -1e30,
    ];

    let mut expected = Vec::new();
    for &x in &f32_inputs {
        expected.push(eval_interp_i32(&module, "f32_to_i32", &[InterpValue::f32(x)]).to_string());
        expected.push(eval_interp_i32(&module, "f32_to_u32", &[InterpValue::f32(x)]).to_string());
        expected.push(eval_interp_i64(&module, "f32_to_i64", &[InterpValue::f32(x)]).to_string());
        expected.push(eval_interp_i64(&module, "f32_to_u64", &[InterpValue::f32(x)]).to_string());
    }
    for &x in &f64_inputs {
        expected.push(eval_interp_i32(&module, "f64_to_i32", &[InterpValue::f64(x)]).to_string());
        expected.push(eval_interp_i32(&module, "f64_to_u32", &[InterpValue::f64(x)]).to_string());
        expected.push(eval_interp_i64(&module, "f64_to_i64", &[InterpValue::f64(x)]).to_string());
        expected.push(eval_interp_i64(&module, "f64_to_u64", &[InterpValue::f64(x)]).to_string());
    }

    let js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  const e = instance.exports;
  const f32s = [NaN, Infinity, -Infinity, -0.5, 0.5, 42.75, -42.75, 1e30, -1e30];
  const f64s = [NaN, Infinity, -Infinity, -0.5, 0.5, 42.75, -42.75, 2147483647.5, 4294967295.5, 1e30, -1e30];
  const out = [];
  for (const x of f32s) {
    out.push(e.f32_to_i32(x), e.f32_to_u32(x), e.f32_to_i64(x), e.f32_to_u64(x));
  }
  for (const x of f64s) {
    out.push(e.f64_to_i32(x), e.f64_to_u32(x), e.f64_to_i64(x), e.f64_to_u64(x));
  }
  console.log(out.join(','));
})().catch(err => { console.error(err); process.exit(1); });
"#;

    let actual = link_and_run_node(&rust_lld, &node, &obj, "sw_sat_fp", js);
    assert_eq!(actual, expected.join(","));
}

#[test]
fn extern_static_and_available_externally_data_symbols_undefined_and_multi_obj_link() {
    // Part A: Verify Linking v2 emits `WASM_SYM_UNDEFINED` and zero 0-byte segments for
    // `extern_data` and `Linkage::AvailableExternally` data objects.
    let mut mb = ModuleBuilder::new(wasm_unknown_target());
    let def_id = mb.add_data("def_static", 4, DataSection::Data, 0x1122_3344u32.to_le_bytes().to_vec());
    let ext_id = mb.add_data("ext_static", 4, DataSection::Data, vec![0; 4]);
    let avail_id = mb.add_data("avail_static", 4, DataSection::Rodata, vec![1, 2, 3, 4]);
    let f = mb.declare_function("read_all", vec![], vec![TypeId::I32], CallingConv::Wasm);
    {
        let mut fb = mb.build_function(f);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let p0 = fb.addr_of_data(def_id);
        let p1 = fb.addr_of_data(ext_id);
        let p2 = fb.addr_of_data(avail_id);
        let v0 = fb.load(p0, TypeId::I32, 4);
        let v1 = fb.load(p1, TypeId::I32, 4);
        let v2 = fb.load(p2, TypeId::I32, 4);
        let s0 = fb.add(v0, v1);
        let s1 = fb.add(s0, v2);
        fb.ret(&[s1]);
        fb.finish();
    }
    let mut module = mb.finish();
    module.data_objects[avail_id.index()].linkage = Linkage::AvailableExternally;

    let mut extern_data = FxHashSet::default();
    extern_data.insert(ext_id);

    let obj = compile_module_with_extern_data(&module, &extern_data, false, OptLevel::Default)
        .expect("compile extern_data module");

    let sections = parse_wasm_sections(&obj);
    let linking_payload = sections
        .iter()
        .find(|(id, name, _)| *id == SEC_CUSTOM && name.as_deref() == Some("linking"))
        .expect("linking section")
        .2;

    let mut p = 0;
    let ver = read_uleb128_u32(linking_payload, &mut p).unwrap();
    assert_eq!(ver, 2);
    let mut data_syms: Vec<(String, u32)> = Vec::new();
    let mut seg_count = 0u32;
    while p < linking_payload.len() {
        let sub_type = linking_payload[p];
        p += 1;
        let sub_len = read_uleb128_u32(linking_payload, &mut p).unwrap() as usize;
        let sub = &linking_payload[p..p + sub_len];
        p += sub_len;
        if sub_type == WASM_SEGMENT_INFO {
            let mut sp = 0;
            seg_count = read_uleb128_u32(sub, &mut sp).unwrap();
        } else if sub_type == WASM_SYMBOL_TABLE {
            let mut sp = 0;
            let count = read_uleb128_u32(sub, &mut sp).unwrap();
            for _ in 0..count {
                let kind = sub[sp];
                sp += 1;
                let flags = read_uleb128_u32(sub, &mut sp).unwrap();
                if kind == SYMTAB_DATA {
                    let nlen = read_uleb128_u32(sub, &mut sp).unwrap() as usize;
                    let name = String::from_utf8(sub[sp..sp + nlen].to_vec()).unwrap();
                    sp += nlen;
                    if (flags & WASM_SYM_UNDEFINED) == 0 {
                        let _seg = read_uleb128_u32(sub, &mut sp).unwrap();
                        let _off = read_uleb128_u32(sub, &mut sp).unwrap();
                        let _sz = read_uleb128_u32(sub, &mut sp).unwrap();
                    }
                    data_syms.push((name, flags));
                } else {
                    // Function / Global / Table symbol: index + optional explicit name
                    let _idx = read_uleb128_u32(sub, &mut sp).unwrap();
                    if (flags & WASM_SYM_UNDEFINED) == 0 || (flags & 0x40) != 0 {
                        let nlen = read_uleb128_u32(sub, &mut sp).unwrap() as usize;
                        sp += nlen;
                    }
                }
            }
        }
    }

    assert_eq!(seg_count, 1, "only def_static should emit a data segment");
    let find_flags = |n: &str| {
        data_syms
            .iter()
            .find(|(name, _)| name == n)
            .unwrap_or_else(|| panic!("missing symbol {n}"))
            .1
    };
    assert_eq!(find_flags("def_static") & WASM_SYM_UNDEFINED, 0);
    assert_ne!(find_flags("ext_static") & WASM_SYM_UNDEFINED, 0);
    assert_ne!(find_flags("avail_static") & WASM_SYM_UNDEFINED, 0);

    // Part B: Real 2-object link (`a.o` defines `shared_val`, `b.o` imports it via `extern_data`),
    // linked WITHOUT `--allow-undefined` and executed in `node`!
    let Some(rust_lld) = discover_rust_lld() else {
        eprintln!("SKIP multi-obj link: rust-lld not found");
        return;
    };
    let Some(node) = discover_node() else {
        eprintln!("SKIP multi-obj link: node not found");
        return;
    };

    // Object A defines `shared_val = 0x1357_2468`.
    let mut mb_a = ModuleBuilder::new(wasm_unknown_target());
    let _shared_a = mb_a.add_data(
        "shared_val",
        4,
        DataSection::Data,
        0x1357_2468u32.to_le_bytes().to_vec(),
    );
    let mod_a = mb_a.finish();
    let obj_a = compile_module(&mod_a, false, OptLevel::Default).expect("compile obj A");

    // Object B declares `shared_val` as undefined (`extern_data`) and exports `read_shared() -> i32`.
    let mut mb_b = ModuleBuilder::new(wasm_unknown_target());
    let shared_b = mb_b.add_data("shared_val", 4, DataSection::Data, Vec::new());
    let f_read = mb_b.declare_function("read_shared", vec![], vec![TypeId::I32], CallingConv::Wasm);
    {
        let mut fb = mb_b.build_function(f_read);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let p = fb.addr_of_data(shared_b);
        let v = fb.load(p, TypeId::I32, 4);
        let ten = fb.const_int(TypeId::I32, 10);
        let res = fb.add(v, ten);
        fb.ret(&[res]);
        fb.finish();
    }
    let mod_b = mb_b.finish();
    let mut ext_b = FxHashSet::default();
    ext_b.insert(shared_b);
    let obj_b = compile_module_with_extern_data(&mod_b, &ext_b, false, OptLevel::Default)
        .expect("compile obj B");

    let dir = std::env::temp_dir().join(format!("wz_wasm_multi_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let pa = dir.join("a.o");
    let pb = dir.join("b.o");
    let pw = dir.join("linked.wasm");
    std::fs::write(&pa, &obj_a).unwrap();
    std::fs::write(&pb, &obj_b).unwrap();

    let link_out = Command::new(&rust_lld)
        .args(["-flavor", "wasm", "--no-entry", "--export-all", "-o"])
        .arg(&pw)
        .arg(&pa)
        .arg(&pb)
        .output()
        .expect("invoke rust-lld");
    assert!(
        link_out.status.success(),
        "2-object rust-lld link failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&link_out.stdout),
        String::from_utf8_lossy(&link_out.stderr)
    );

    let js = r#"
const fs = require('fs');
const bytes = fs.readFileSync(process.argv[1]);
(async () => {
  const { instance } = await WebAssembly.instantiate(bytes);
  console.log(`${instance.exports.read_shared()}`);
})().catch(err => { console.error(err); process.exit(1); });
"#;
    let run_out = Command::new(&node)
        .arg("-e")
        .arg(js)
        .arg(&pw)
        .output()
        .expect("invoke node");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        run_out.status.success(),
        "node failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let actual = String::from_utf8_lossy(&run_out.stdout).trim().to_owned();
    assert_eq!(actual, (0x1357_2468i32 + 10).to_string());
}
