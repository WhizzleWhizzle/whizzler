//! Verify work products from the replacement compilation, not the separate
//! Cargo check. Holding a descriptor pins the old inode throughout the edit.
use super::*;
use std::collections::BTreeMap;
use std::os::unix::fs::MetadataExt;
use std::path::Path;

type Products = BTreeMap<(u64, u64), (PathBuf, fs::File)>;

fn objects(dir: &Path) -> Products {
    let mut products = Products::new();
    let mut dirs = vec![dir.to_path_buf()];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|ext| ext == "o") {
                let file = fs::File::open(&path).unwrap();
                let meta = file.metadata().unwrap();
                products.insert((meta.dev(), meta.ino()), (path, file));
            }
        }
    }
    assert!(!products.is_empty(), "missing incremental object files");
    products
}

fn write_preserving_time(file: &Path, text: &str) {
    let meta = fs::metadata(file).unwrap();
    assert_eq!(meta.len(), text.len() as u64);
    fs::write(file, text).unwrap();
    fs::File::options()
        .write(true)
        .open(file)
        .unwrap()
        .set_modified(meta.modified().unwrap())
        .unwrap();
}

const ENTRY: &str = r#"
mod steady;
mod adjusted;
fn result() -> u64 {
    if !cfg!(feature="local-install") || !cfg!(from_script) { return 0; }
    steady::unchanged(10) + adjusted::amount(10) + labels::weight(10) + 1
}
fn main() {
    let callback: fn() -> u64 = result;
    let owned = String::from("state");
    for line in std::io::stdin().lines() {
        if line.unwrap() == "path" {
            println!("private {}", env!("CARGO_MANIFEST_DIR"));
        } else {
            println!("frame {} {:p} {}", std::process::id(), owned.as_ptr(), callback());
        }
    }
}
"#;

#[test]
fn reuse_unchanged_objects_and_neighbor_then_invalidate_the_dependent() {
    let p = project();
    let ws = p.0.join("workspace");
    for member in ["app", "weight", "unselected", "other"] {
        fs::create_dir_all(ws.join(member).join("src")).unwrap();
    }
    fs::write(
        ws.join("Cargo.toml"),
        "[workspace]\nmembers=['app','weight','unselected','other']\nresolver='2'\n",
    )
    .unwrap();
    fs::write(
        ws.join("app/Cargo.toml"),
        r#"[package]
name='cards'
version='0.1.0'
edition='2024'
[features]
local-install=[]
[dependencies]
labels={path='../weight', package='weight'}
[build-dependencies]
labels={path='../weight', package='weight', features=['build-mode']}
"#,
    )
    .unwrap();
    fs::write(
        ws.join("app/build.rs"),
        r#"fn main() {
            assert_eq!(labels::weight(1), 100);
            println!("cargo::rustc-check-cfg=cfg(from_script)");
            println!("cargo::rustc-cfg=from_script");
        }"#,
    )
    .unwrap();
    fs::write(
        ws.join("weight/Cargo.toml"),
        r#"[package]
name='weight'
version='0.1.0'
edition='2024'
[features]
build-mode=[]
[dependencies]
unselected={path='../unselected', optional=true}
"#,
    )
    .unwrap();
    // Another member enables this optional package in cargo metadata.
    // Neither its invalid source nor the build-only variant of weight
    // belongs to the active native graph.
    fs::write(
        ws.join("other/Cargo.toml"),
        "[package]\nname='other'\nversion='0.1.0'\nedition='2024'\n[dependencies]\nweight={path='../weight',features=['unselected']}\n",
    ).unwrap();
    fs::write(ws.join("other/src/lib.rs"), "").unwrap();
    fs::write(
        ws.join("unselected/Cargo.toml"),
        "[package]\nname='unselected'\nversion='0.1.0'\nedition='2024'\n",
    )
    .unwrap();
    fs::write(ws.join("unselected/src/lib.rs"), "fn broken(").unwrap();

    let main = ws.join("app/src/main.rs");
    let adjusted = ws.join("app/src/adjusted.rs");
    let neighbor = ws.join("weight/src/lib.rs");
    let lib = r#"pub fn weight(n:u64)->u64 { if cfg!(feature="build-mode") {100} else {n*3} }"#;
    fs::write(&neighbor, lib).unwrap();
    fs::write(
        ws.join("app/src/steady.rs"),
        "#[inline(never)] pub fn unchanged(n:u64)->u64 { n*2 }",
    )
    .unwrap();
    fs::write(
        &adjusted,
        "#[inline(never)] pub fn amount(n:u64)->u64 { n*4 }",
    )
    .unwrap();
    fs::write(&main, ENTRY).unwrap();
    let mut live = Session::start(
        &p,
        &["--offline", "-p", "cards", "--features", "local-install"],
    );
    live.frame("show", "91");
    writeln!(live.child.stdin.as_mut().unwrap(), "path").unwrap();
    let line = live.expect("private /");
    let app = Path::new(line.strip_prefix("private ").unwrap());
    let scratch = app.parent().unwrap().parent().unwrap();
    assert_eq!(app, scratch.join("host/app"));
    write_preserving_time(&main, &ENTRY.replace("+ 1", "+ 2"));
    live.expect("Reloaded native");
    live.frame("show", "92");
    let image = scratch.join("incremental/0-cdylib");
    let dependency = scratch.join("incremental/1-rlib");
    let first = objects(&image);
    let untouched = objects(&dependency);
    let rlib = scratch.join("rlib/libwz_unit_1.rlib");
    let first_lib = fs::File::open(&rlib).unwrap();

    write_preserving_time(
        &adjusted,
        "#[inline(never)] pub fn amount(n:u64)->u64 { n*5 }",
    );
    live.expect("Reloaded native");
    live.frame("show", "102");
    let next = objects(&image);
    // A new session directory must reference an existing object by inode,
    // and at least one object in that very crate must have been rebuilt.
    let reused = next
        .iter()
        .filter(|(id, (path, _))| first.get(id).is_some_and(|(old, _)| old != path))
        .count();
    let rebuilt = next.keys().filter(|id| !first.contains_key(id)).count();
    eprintln!("replacement object files reused={reused} rebuilt={rebuilt}");
    assert!(reused > 0 && rebuilt > 0);
    let same = objects(&dependency);
    assert_eq!(untouched.len(), same.len());
    for (id, (old, _)) in &untouched {
        assert_eq!(*old, same[id].0);
    }
    assert_eq!(
        first_lib.metadata().unwrap().ino(),
        fs::metadata(&rlib).unwrap().ino()
    );

    // A cache hit for the previously patched executable would now be stale.
    write_preserving_time(&neighbor, &lib.replace("n*3", "n*6"));
    live.expect("Reloaded native");
    live.frame("show", "132");
    write_preserving_time(&neighbor, lib);
    live.expect("Reloaded native");
    live.frame("show", "102");
    live.finish();
    assert!(!scratch.exists());
    assert!(!ws.join("target").exists());
    assert!(!ws.join("Cargo.lock").exists());
}

#[test]
fn reuse_stops_if_a_script_changes_cfg_or_an_included_output() {
    let p = project();
    let ws = p.0.join("workspace");
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::write(
        ws.join("Cargo.toml"),
        "[package]\nname='scripted'\nversion='0.1.0'\nedition='2024'\n",
    )
    .unwrap();
    fs::write(
        ws.join("build.rs"),
        r#"fn main() {
            println!("cargo::rerun-if-changed=src/main.rs");
            println!("cargo::rustc-check-cfg=cfg(normal)");
            let text=std::fs::read_to_string("src/main.rs").unwrap();
            assert!(!text.contains("fail_check"));
            if !text.contains("switch_cfg") { println!("cargo::rustc-cfg=normal"); }
            let out=std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
            let value=if text.contains("switch_file") {"new"} else {"old"};
            std::fs::write(out.join("data.txt"), value).unwrap();
        }"#,
    )
    .unwrap();
    let app = r#"
fn count()->u32 { if cfg!(normal) { 1 } else { 0 } }
fn main() {
    let data = include_str!(concat!(env!("OUT_DIR"), "/data.txt"));
    for line in std::io::stdin().lines() {
        line.unwrap();
        println!("frame {} {:p} {} {}", std::process::id(), data.as_ptr(), count(), data);
    }
}"#;
    let file = ws.join("src/main.rs");
    fs::write(&file, app).unwrap();
    let mut live = Session::start(&p, &["--offline"]);
    live.frame("show", "1 old");
    fs::write(&file, app.replace("{ 1 }", "{ 2 }")).unwrap();
    live.expect("Reloaded native");
    live.frame("show", "2 old");
    // Each extracted function can link. Both a failed check and a successful
    // check with different inputs must still block publication.
    for (marker, expected) in [
        ("switch_cfg", "script settings"),
        ("switch_file", "data.txt"),
        ("fail_check", "the edited app did not compile"),
    ] {
        fs::write(
            &file,
            app.replace("{ 1 }", &format!("{{ 3 /*{marker}*/ }}")),
        )
        .unwrap();
        let reason = live.expect("kept the previous");
        assert!(reason.contains(expected), "{reason}");
        live.frame("show", "2 old");
    }
    fs::write(&file, app.replace("{ 1 }", "{ 4 }")).unwrap();
    live.expect("Reloaded native");
    live.frame("show", "4 old");
    live.finish();
}
