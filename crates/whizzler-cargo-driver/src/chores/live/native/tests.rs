use super::{
    Scratch,
    source::Layout,
    tree::{self, Files},
};
use std::{fs, path::PathBuf};

// Compile the same module the guest uses, with a fixed test session size.
#[path = "counters.rs"]
mod counters;

#[test]
fn counter_binding_is_complete_once_and_borrows_the_original_words() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    static FIRST: AtomicUsize = AtomicUsize::new(10);
    static SECOND: AtomicUsize = AtomicUsize::new(80);
    static VIEW: counters::Counter = counters::Counter::new(1);
    let bind = |words: &[*mut usize]| {
        // SAFETY: the slice is live throughout the call and any non-null
        // entry points into static, atomically accessed storage.
        unsafe { counters::bind::<2>(words.as_ptr(), words.len()) }
    };
    assert!(!bind(&[FIRST.as_ptr()]));
    assert!(!bind(&[FIRST.as_ptr(), std::ptr::null_mut()]));
    assert!(bind(&[FIRST.as_ptr(), SECOND.as_ptr()]));
    assert_eq!(VIEW.as_ptr(), SECOND.as_ptr());
    assert_eq!(VIEW.fetch_add(3, SeqCst), 80);
    assert_eq!(SECOND.load(SeqCst), 83);
    assert!(!bind(&[SECOND.as_ptr(), FIRST.as_ptr()]));
    SECOND.store(42, SeqCst);
    assert_eq!(VIEW.load(SeqCst), 42);
    assert_eq!(FIRST.load(SeqCst), 10);
}

#[test]
fn counter_slots_follow_declarations_across_body_edits_and_private_modules() {
    let source = r#"
        use std::sync::atomic::{AtomicUsize, Ordering};
        static TOTAL: AtomicUsize = AtomicUsize::new(3);
        fn show() -> usize { TOTAL.load(Ordering::Relaxed) }
        mod inner {
            pub(crate) static TOTAL: ::core::sync::atomic::AtomicUsize =
                ::core::sync::atomic::AtomicUsize::new(7);
        }
        static mut UNSAFE: AtomicUsize = AtomicUsize::new(5);
        #[cfg(any())] static HIDDEN: AtomicUsize = AtomicUsize::new(0);
        static OTHER: std::sync::Mutex<usize> = std::sync::Mutex::new(8);
        fn main() { println!("{}", show()); }
    "#;
    let path = PathBuf::from("src/main.rs");
    let (mut layout, files, host) = prepare(source);
    assert_eq!(layout.static_count, 3);
    assert!(layout.identify_counters(&[1, 1][..]).is_err());
    assert!(layout.identify_counters(&[1, 1, 2][..]).is_err());
    layout.identify_counters(&[1, 1, 0][..]).unwrap();
    assert_eq!(layout.counters.len(), 2);
    let original = std::str::from_utf8(&host[&path]).unwrap();
    syn::parse_str::<syn::File>(original).unwrap();
    assert!(original.contains("AtomicUsize::new(3)"));
    assert!(original.contains("self::inner::__wz_collect"));
    let next = source.replace(
        "TOTAL.load",
        "inner::TOTAL.fetch_add(4, Ordering::Relaxed) + TOTAL.load",
    );
    let diff = |s: String| {
        layout.diff(
            &files,
            &Files::from([(path.clone(), s.into_bytes())]),
            "test",
        )
    };
    let patch = diff(next.clone()).unwrap();
    let code = std::str::from_utf8(&patch.files[&path]).unwrap();
    syn::parse_str::<syn::File>(code).unwrap();
    assert!(code.contains("Counter::new(0)"));
    assert!(code.contains("pub(crate) static TOTAL"));
    assert!(code.contains("Counter::new(1)"));
    for rejected in ["AtomicUsize::new", "UNSAFE", "HIDDEN", "OTHER"] {
        assert!(!code.contains(rejected));
    }
    assert!(diff(next.replace("new(7)", "new(9)")).is_err());
    assert!(diff(next.replace("AtomicUsize", "AtomicU64")).is_err());
}

fn prepare(body: &str) -> (Layout, Files, Files) {
    let root = PathBuf::from("src/main.rs");
    let files = Files::from([(root.clone(), body.as_bytes().to_vec())]);
    let mut host = files.clone();
    let layout = Layout::prepare(&files, &mut host, &[root]).unwrap();
    (layout, files, host)
}

#[test]
fn unchanged_code_keeps_its_slots_and_host_data_is_not_duplicated() {
    let source = r#"
        // ☀ before the first slot exercises byte offsets.
        struct Session { n: u32 }
        static STATE: u32 = 9;
        fn counter() -> u32 { STATE }
        fn main() { println!("{}", plain(2)); }
        fn plain(n:u64) -> u64 { n+1 }
        mod inner { pub fn plain(n:u64) -> u64 { n*2 } }
    "#;
    let path = PathBuf::from("src/main.rs");
    let (mut layout, files, host) = prepare(source);
    assert_eq!(layout.count, 3);
    assert_eq!(layout.static_count, 1);
    layout.identify_counters(&[0][..]).unwrap();
    assert!(layout.counters.is_empty());
    let app = std::str::from_utf8(&host[&path]).unwrap();
    syn::parse_str::<syn::File>(app).unwrap();
    assert_eq!(
        app.matches("::wz_native_gate::start_with_counters(")
            .count(),
        1
    );
    assert_eq!(app.matches("::wz_native_gate::lookup(").count(), 3);
    assert!(app.contains("static STATE"));
    let diff = |s: String| {
        layout.diff(
            &files,
            &Files::from([(path.clone(), s.into_bytes())]),
            "test",
        )
    };
    let next = source.replace("n*2", "n*3");
    let patch = diff(next.clone()).unwrap();
    assert_eq!(patch.groups[&0].len(), 1);
    let code = std::str::from_utf8(&patch.files[&path]).unwrap();
    syn::parse_str::<syn::File>(code).unwrap();
    assert!(code.contains("n*3"));
    assert!(!code.contains("STATE"));
    assert!(diff(source.into()).unwrap().groups.is_empty());
    for bad in [
        next.replace("n: u32", "n: i32"),
        next.replace("n:u64", "n:i64"),
        next.replace("n*3", "unsafe {n*3}"),
        next.replace("n*3", "{static C:u64=3; C}"),
        next.replace("n*3", r#"{let _=option_env!("HOME"); n*3}"#),
        next.replace("plain(2)", "plain(3)"),
        next.replace("STATE: u32 = 9", "STATE: u32 = 8"),
        next.replace("n*3", "n**"),
        format!("{next}\nfn detached()->u64{{1}}"),
    ] {
        assert!(diff(bad.clone()).is_err(), "accepted {bad}");
    }
}

#[test]
fn unsupported_boundaries_remain_host_only() {
    let source = r#"
        struct State(u64);
        fn main() {}
        fn generic<T>(v:T) -> T {v}
        fn borrow(s:&str) -> &str {s}
        fn increment(n:&mut u32) -> u32 {*n+=1; *n}
        impl State { fn read(&self)->u64 {self.0} }
        #[cfg(any())] fn hidden() -> u32 {9}
        const fn compile_time() -> u32 {3}
        extern "C" fn external() -> u32 {4}
        async fn owned(s: State) -> u64 {s.0}
        fn parse(s:&str) -> std::result::Result<Vec<(u16, String)>,String> {Ok(vec![])}
    "#;
    let (layout, _, host) = prepare(source);
    assert_eq!(layout.count, 1);
    let code = std::str::from_utf8(&host[&PathBuf::from("src/main.rs")]).unwrap();
    assert_eq!(code.matches("::wz_native_gate::scoped").count(), 1);
    assert!(code.contains("fn increment(n:&mut u32) -> u32 {*n+=1; *n}"));
}

#[test]
fn snapshot_observes_replaced_bytes_and_nested_target_modules() {
    use std::os::unix::fs::symlink;
    let path = std::env::temp_dir().join(format!("wz-tree-{}", crate::session::mint_token_hex()));
    fs::create_dir(&path).unwrap();
    let dir = Scratch(path);
    let d = &dir.0;
    fs::create_dir_all(d.join("src/target")).unwrap();
    fs::create_dir(d.join("target")).unwrap();
    fs::write(d.join("target/ignored"), b"skip").unwrap();
    let file = d.join("src/target/mod.rs");
    fs::write(&file, b"old").unwrap();
    let before = tree::snapshot(d).unwrap();
    let mtime = fs::metadata(&file).unwrap().modified().unwrap();
    fs::write(&file, b"new").unwrap();
    fs::File::options()
        .write(true)
        .open(&file)
        .unwrap()
        .set_modified(mtime)
        .unwrap();
    let after = tree::snapshot(d).unwrap();
    assert_ne!(before, after);
    assert_eq!(after.len(), 1);
    assert_eq!(
        after.read(&PathBuf::from("src/target/mod.rs")).unwrap(),
        b"new"
    );
    symlink(d.parent().unwrap(), d.join("alias")).unwrap();
    assert!(tree::snapshot(d).is_err());
    assert!(tree::write_tree(d, &Files::from([(PathBuf::from("../escape"), vec![])])).is_err());
}

// The same origin and request checks are compiled into each generated host.
#[path = "loader.rs"]
mod loader;

#[test]
fn actions_loader_refuses_partial_or_duplicate_groups_before_loading() {
    assert_eq!(
        loader::request("7 3,1 2 \n", 3),
        Some((7, vec![vec![3, 1], vec![2]]))
    );
    assert_eq!(loader::request("8 \n", 3), Some((8, vec![])));
    assert!(
        loader::image_filename("/tmp/wz", 7, 1)
            .ends_with(&format!("v7_1.{}", std::env::consts::DLL_EXTENSION))
    );
    for bad in [
        "7 ",
        "7 1",
        "7 1\n",
        "7  \n",
        "7 1, \n",
        "7 ,1 \n",
        "7 1 2,1 \n",
        "7 0 \n",
        "7 4 \n",
    ] {
        assert!(loader::request(bad, 3).is_none(), "{bad:?}");
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn actions_loader_refuses_dependency_exports_for_bind_and_entry() {
    use std::process::Command;
    let root = Scratch(
        std::env::temp_dir().join(format!("wz-symbols-{}", crate::session::mint_token_hex())),
    );
    fs::create_dir(&root.0).unwrap();
    let dir = root.0.canonicalize().unwrap();
    let library = |name: &str, code: &str, dep: Option<&std::path::Path>| {
        let source = dir.join(format!("{name}.c"));
        let image = dir.join(format!("{name}.{}", std::env::consts::DLL_EXTENSION));
        fs::write(&source, code).unwrap();
        let compile = |sdkroot: Option<&str>| {
            let mut cc = Command::new("cc");
            cc.arg(if cfg!(target_os = "macos") {
                "-dynamiclib"
            } else {
                "-shared"
            })
            .arg("-fPIC")
            .arg(&source)
            .arg("-o")
            .arg(&image);
            if let Some(dep) = dep {
                cc.arg(dep);
            }
            if let Some(sdk) = sdkroot {
                cc.env("SDKROOT", sdk);
            }
            cc.output().expect("invoke cc")
        };
        #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
        let mut out = compile(None);
        #[cfg(target_os = "macos")]
        if !out.status.success() {
            // Some hosts have a CommandLineTools SDK newer than the active
            // Xcode linker understands; retry against the active Xcode SDK.
            if let Some(sdk) = Command::new("xcrun")
                .args(["--sdk", "macosx", "--show-sdk-path"])
                .output()
                .ok()
                .filter(|sdk| sdk.status.success())
                .map(|sdk| String::from_utf8_lossy(&sdk.stdout).trim().to_owned())
                .filter(|sdk| !sdk.is_empty())
            {
                out = compile(Some(&sdk));
            }
        }
        assert!(
            out.status.success(),
            "cc failed for {name}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        image
    };
    let dependency = library(
        "dependency",
        "int wz_origin_bind(void){return 1;} int wz_origin_1(void){return 2;}",
        None,
    );
    let outer = library(
        "outer",
        "int wz_origin_bind(void); int wz_origin_1(void);
         int own(void){return wz_origin_bind()+wz_origin_1();}",
        Some(&dependency),
    );
    let outer = loader::Image::open(outer.to_str().unwrap().to_owned()).unwrap();
    let dependency = loader::Image::open(dependency.to_str().unwrap().to_owned()).unwrap();
    assert!(outer.symbol("own".into()).is_some());
    for name in ["wz_origin_bind", "wz_origin_1"] {
        assert!(dependency.symbol(name.into()).is_some());
        assert!(outer.symbol(name.into()).is_none());
    }
}

#[test]
fn actions_keep_launch_and_service_waits_unpinned_and_reject_unknown_handoffs() {
    let source = r#"
        #![recursion_limit = "384"]
        fn total(values: &[u32]) -> u32 {
            let mut sum = 0;
            for x in values { sum += *x }
            sum
        }
        fn run(app: &App) {
            app.run(|| { total(&[1]); total(&[2]); });
        }
        async fn service(rx: Receiver) {
            while let Some(values) = rx.recv().await {
                total(&values);
                wait().await;
                total(&values);
            }
        }
        fn main() { run(&App); }
    "#;
    let (layout, files, host) = prepare(source);
    assert_eq!(layout.count, 1, "a finite for loop remains reloadable");
    let path = PathBuf::from("src/main.rs");
    let code = std::str::from_utf8(&host[&path]).unwrap();
    assert_eq!(code.matches("recursion_limit").count(), 1);
    assert!(code.contains("fn run(app: &App) {\n            app.run(|| {let __wz_guard"));
    assert!(code.contains("fn main() {::wz_native_gate::start(); run(&App);"));
    assert!(!code.contains("::wz_native_gate::scoped("));
    let next = Files::from([(path, source.replace("+= *x", "+= *x * 2").into_bytes())]);
    let err = layout.diff(&files, &next, "test").err().unwrap();
    assert!(err.to_string().contains("verified action boundary"));
}
