//! Shared helpers for native (macOS/arm64) wz-arm64 integration tests:
//! `wz_ir::Module` -> Mach-O object -> `cc` link -> run.

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

use wz_arm64::enc::SymRef;
use wz_arm64::{ModuleCtx, compile_module_with_opt};
use wz_ir::{DataSection, FuncEntry, GlobalRef, Linkage as IrLinkage, Module};
use wz_obj::{
    DataObject, DefinedFunction, Linkage, ObjSymbolId, ObjectModule, ObjectOptions, RelocKind, Relocation,
    SectionKind, SymbolDecl, SymbolKind, Visibility, write_object,
};
use wz_target::OptLevel;

fn decl(id: u32, name: &str, linkage: Linkage, kind: SymbolKind) -> SymbolDecl {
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

fn defined_linkage(l: IrLinkage) -> Linkage {
    match l {
        IrLinkage::Internal | IrLinkage::Private => Linkage::Local,
        _ => Linkage::Global,
    }
}

/// Compiles `m` with wz-arm64 and serializes a Mach-O object.
pub fn object_bytes(m: &Module) -> Result<Vec<u8>, String> {
    object_bytes_with_opt(m, OptLevel::Default)
}

/// [`object_bytes`] at optimization level `opt`.
pub fn object_bytes_with_opt(m: &Module, opt: OptLevel) -> Result<Vec<u8>, String> {
    let nf = m.func_index.len() as u32;
    let nd = m.data_objects.len() as u32;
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
    let compiled = compile_module_with_opt(m, &ctx, opt).map_err(|e| e.to_string())?;
    let mut obj = ObjectModule::new(m.target);
    obj.options = ObjectOptions::default();
    for (i, e) in m.func_index.iter().enumerate() {
        if let FuncEntry::Extern(ei) = *e {
            let ext = &m.extern_funcs[ei as usize];
            obj.extern_symbols.push(decl(i as u32, &ext.name, Linkage::External, SymbolKind::Function));
        }
    }
    for cf in &compiled.functions {
        let f = m.defined_func(cf.func).expect("defined");
        obj.functions.push(DefinedFunction {
            symbol: decl(cf.func.index() as u32, &f.name, defined_linkage(f.meta.linkage), SymbolKind::Function),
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
    for of in &compiled.outlined_functions {
        obj.functions.push(DefinedFunction {
            symbol: decl(of.sym.0, &of.name, Linkage::Local, SymbolKind::Function),
            bytes: of.bytes.clone(),
            align: of.align,
            relocs: of.relocs.clone(),
            unwind: Some(of.unwind.clone()),
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
    }
    for (i, d) in m.data_objects.iter().enumerate() {
        let id = nf + i as u32;
        let relocs = d
            .relocs
            .iter()
            .map(|r| Relocation {
                offset: r.offset,
                symbol: ObjSymbolId(match r.target {
                    GlobalRef::Func(f) => f.index() as u32,
                    GlobalRef::Data(dd) => nf + dd.index() as u32,
                }),
                kind: RelocKind::Abs64,
                addend: r.addend,
            })
            .collect::<Vec<_>>();
        let section = match d.section {
            DataSection::Rodata if relocs.is_empty() => SectionKind::Rodata,
            DataSection::Rodata => SectionKind::DataRelRo,
            DataSection::Tls => SectionKind::TlsData,
            DataSection::InitArray => SectionKind::InitArray,
            DataSection::PgoCnt => SectionKind::Custom(".wz_pgo_cnt".to_owned()),
            DataSection::PgoMeta => SectionKind::Custom(".wz_pgo_meta".to_owned()),
            _ => SectionKind::Data,
        };
        let kind = if d.section == DataSection::Tls { SymbolKind::Tls } else { SymbolKind::Data };
        let bytes = if d.bytes.is_empty() { vec![0] } else { d.bytes.clone() };
        obj.data.push(DataObject {
            symbol: decl(id, &d.name, defined_linkage(d.linkage), kind),
            section,
            bytes,
            zero_fill_len: 0,
            align: d.align.max(1).next_power_of_two(),
            relocs,
            address_significant: true,
            comdat: None,
            section_override: None,
        });
    }
    for h in &compiled.helper_externs {
        obj.extern_symbols.push(decl(h.sym.0, &h.name, Linkage::External, SymbolKind::Function));
    }
    write_object(&m.target, &obj, &obj.options).map_err(|e| format!("object: {e:?}"))
}

/// A fresh scratch directory under the target dir.
pub fn scratch_dir(tag: &str) -> PathBuf {
    static N: AtomicU32 = AtomicU32::new(0);
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let d = base.join(format!("wz-arm64-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("scratch dir");
    d
}

pub fn sdkroot() -> String {
    if let Ok(s) = std::env::var("SDKROOT")
        && !s.is_empty()
    {
        return s;
    }
    let out = Command::new("xcrun")
        .args(["--sdk", "macosx", "--show-sdk-path"])
        .output()
        .expect("xcrun");
    String::from_utf8_lossy(&out.stdout).trim().to_owned()
}

/// Links `objs` with the C source `c_src` into an executable and runs it.
/// Returns (exit code, stdout, stderr).
pub fn link_and_run(dir: &Path, objs: &[PathBuf], c_src: &str) -> (i32, String, String) {
    let c = dir.join("main.c");
    std::fs::write(&c, c_src).expect("write c");
    let exe = dir.join("prog");
    let mut cmd = Command::new("cc");
    cmd.env("SDKROOT", sdkroot()).arg("-O0").arg("-o").arg(&exe).arg(&c);
    for o in objs {
        cmd.arg(o);
    }
    let out = cmd.output().expect("cc");
    assert!(
        out.status.success(),
        "link failed: {}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let run = Command::new(&exe).output().expect("run");
    (
        run.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&run.stdout).into_owned(),
        String::from_utf8_lossy(&run.stderr).into_owned(),
    )
}
