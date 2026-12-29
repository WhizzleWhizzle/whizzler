//! A mutable application, independent of the read-only save-to-use workload.
use super::*;
use std::sync::Mutex;
use std::thread;

const PACKAGE: &str = r#"[package]
name = "live-journal"
version = "0.1.0"
edition = "2024"

[features]
default = []
bright = []
alternate = []
"#;

const APP: &str = r#"fn describe(s: &str) -> String { format!("n{}", s.len()) }

fn main() {
    let mut journal = String::with_capacity(262144);
    let tag = if cfg!(feature = "bright") { "lit" } else { "dim" };
    for (seq, cmd) in std::io::stdin().lines().enumerate() {
        journal.push_str(&cmd.unwrap());
        println!("frame {} {:p} {seq} {tag}|{}|{journal}",
                 std::process::id(), journal.as_ptr(), describe(&journal));
    }
}
"#;

struct Journal {
    session: Session,
    contents: String,
    sequence: usize,
    view: &'static str,
}

impl Journal {
    // Both writers run independently of the file save and the compiler. Take
    // the same lock to write and log one complete command so we can compare
    // every output byte, including the relative order between the two writers.
    fn change(&mut self, save: Save, status: &str, next: &'static str) {
        let input = Mutex::new((self.session.child.stdin.take().unwrap(), Vec::new()));
        let mut frames = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(90);
        let recv = || {
            self.session
                .messages
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap_or_else(|err| panic!("waiting for {status}: {err}"))
        };
        let concurrent = thread::scope(|scope| {
            let (ready, started) = mpsc::channel();
            let mut stops = Vec::new();
            for writer in ["λ", "雪"] {
                let (stop, until) = mpsc::channel::<()>();
                stops.push(stop);
                let (ready, input) = (ready.clone(), &input);
                scope.spawn(move || {
                    for index in 0..512 {
                        let text = format!("{writer}{index},");
                        {
                            let mut guard = input.lock().unwrap();
                            writeln!(guard.0, "{text}").unwrap();
                            guard.1.push(text);
                        }
                        if index == 0 {
                            ready.send(()).unwrap();
                        }
                        if !matches!(
                            until.recv_timeout(Duration::from_millis(3)),
                            Err(mpsc::RecvTimeoutError::Timeout)
                        ) {
                            break;
                        }
                    }
                });
            }
            drop(ready);
            for _ in 0..2 {
                started.recv_timeout(Duration::from_secs(10)).unwrap();
            }
            let before = {
                let guard = input.lock().unwrap();
                save.publish();
                guard.1.len()
            };
            loop {
                let line = recv();
                if line.starts_with("frame ") {
                    frames.push(line);
                } else if line.contains(status) {
                    break;
                } else {
                    assert!(
                        ![
                            "Reloaded native",
                            "Restored native",
                            "kept the previous",
                            "Unchanged"
                        ]
                        .iter()
                        .any(|s| line.contains(s)),
                        "expected {status}, got {line}"
                    );
                }
            }
            let count = input.lock().unwrap().1.len() - before;
            drop(stops);
            count
        });
        let (mut stdin, mut writes) = input.into_inner().unwrap();
        // A command sent after acknowledgement must see the active renderer.
        writeln!(stdin, "!").unwrap();
        writes.push("!".to_owned());
        while frames.len() < writes.len() {
            let line = recv();
            if line.starts_with("frame ") {
                frames.push(line);
            }
        }
        self.session.child.stdin = Some(stdin);
        assert_eq!(frames.len(), writes.len());
        let mut switched = false;
        for (line, text) in frames.iter().zip(&writes) {
            self.contents.push_str(text);
            let output = |view| {
                format!(
                    "{} {} {}{}|{}",
                    self.session.identity,
                    self.sequence,
                    view,
                    self.contents.len(),
                    self.contents
                )
            };
            if *line == output(next) {
                switched = true;
            } else {
                assert!(!switched, "old or mixed frame after activation");
                assert_eq!(*line, output(self.view));
            }
            self.sequence += 1;
        }
        assert!(switched, "the post-ack input did not use {next}");
        self.view = next;
        eprintln!(
            "{status}: {} writes verified, {concurrent} during save, {} total",
            writes.len(),
            self.sequence
        );
        if status == "Reloaded native" {
            assert!(concurrent > 0, "no writes overlapped replacement");
        }
    }
}

#[test]
fn concurrent_input_survives_signature_features_startup_failures_and_undo() {
    let p = project();
    let root = p.0.join("workspace");
    let main = root.join("src/main.rs");
    let manifest = root.join("Cargo.toml");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(&main, APP).unwrap();
    fs::write(&manifest, PACKAGE).unwrap();
    let mut session = Session::start(&p, &["--whole-crate", "--offline", "--debounce=3ms"]);
    session.frame("seed", "0 dim|n4|seed");
    let mut journal = Journal {
        session,
        contents: "seed".into(),
        sequence: 1,
        view: "dim|n",
    };
    let source = |text: &str| p.stage(&[(&main, text)]);
    let features = |text: &str| p.stage(&[(&manifest, text)]);
    let signature = APP.replace(r#"String { format!("n{}", s.len()) }"#, "usize { s.len() }");
    let bright = PACKAGE.replace("default = []", "default = [\"bright\"]");
    let startup = signature
        .replace("\"lit\"", "\"day\"")
        .replace("\"dim\"", "\"night\"");

    journal.change(source(&signature), "Reloaded native", "dim|");
    journal.change(features(&bright), "Reloaded native", "lit|");
    journal.change(source(&startup), "Reloaded native", "day|");
    // Same source, two different non-launch feature sets, then undo the flag.
    journal.change(
        features(&bright.replace("[\"bright\"]", "[\"alternate\"]")),
        "Reloaded native",
        "night|",
    );
    journal.change(features(&bright), "Reloaded native", "day|");
    journal.change(features(PACKAGE), "Reloaded native", "night|");
    journal.change(
        source(&startup.replace("s.len()", "false")),
        "did not compile",
        "night|",
    );
    journal.change(
        source(&startup.replace("262144", "524288")),
        "input owner",
        "night|",
    );
    journal.change(
        source(&startup.replace(
            "let tag =",
            r#"let _write = std::fs::write("side-effect", b"wrong").unwrap(); let tag ="#,
        )),
        "effectful startup",
        "night|",
    );
    journal.change(source(APP), "Restored native", "dim|n");
    journal.change(features(&bright), "Reloaded native", "lit|n");
    journal.change(features(PACKAGE), "Restored native", "dim|n");
    journal.session.finish();
    assert!(!root.join("side-effect").exists());
}

#[test]
fn module_signature_and_panic_do_not_restart_or_replay_input() {
    let p = project();
    let root = p.0.join("workspace");
    let module = root.join("src/details.rs");
    let (describe, app) = APP.split_once('\n').unwrap();
    let launch = format!("pub {describe}\n");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(
        root.join("src/main.rs"),
        format!("// 雪\nmod details;\nuse details::describe;\n{app}"),
    )
    .unwrap();
    fs::write(root.join("Cargo.toml"), PACKAGE).unwrap();
    fs::write(&module, &launch).unwrap();
    let mut session = Session::start(&p, &["--whole-crate", "--offline", "--debounce=3ms"]);
    session.frame("a", "0 dim|n1|a");
    p.save(&[(
        &module,
        r#"pub fn describe(s: &str) -> usize {
        if s.ends_with('!') { panic!("test renderer failure") }
        s.chars().count()
    }"#,
    )]);
    session.expect("Reloaded native renderer");
    session.frame("雪", "1 dim|2|a雪");
    writeln!(session.child.stdin.as_mut().unwrap(), "!").unwrap();
    session.expect("native renderer panicked on input 2");
    session.frame("b", "3 dim|4|a雪!b");
    p.save(&[(&module, &launch)]);
    session.expect("Restored native renderer");
    session.frame("c", "4 dim|n7|a雪!bc");
    session.finish();
}

#[test]
fn one_feature_selection_reaches_both_the_binary_and_its_library() {
    let p = project();
    let root = p.0.join("workspace");
    let manifest = root.join("Cargo.toml");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(&manifest, PACKAGE).unwrap();
    fs::write(
        root.join("src/lib.rs"),
        r#"
        pub fn label() -> &'static str {
            if cfg!(feature = "bright") { "B" } else { "N" }
        }
    "#,
    )
    .unwrap();
    fs::write(
        root.join("src/main.rs"),
        APP.replace("describe(&journal));", "describe(&journal))")
            .replace(
                r#"format!("n{}", s.len())"#,
                r#"format!("{}{}", live_journal::label(), s.len())"#,
            ),
    )
    .unwrap();
    let mut session = Session::start(&p, &["--whole-crate", "--offline", "--debounce=3ms"]);
    session.frame("a", "0 dim|N1|a");
    let bright = PACKAGE.replace("default = []", "default = [\"bright\"]");
    p.save(&[(&manifest, &bright)]);
    session.expect("Reloaded native renderer");
    session.frame("b", "1 lit|B2|ab");
    p.save(&[(&manifest, &PACKAGE.replace("0.1.0", "0.2.0"))]);
    session.expect("only the app's default feature selection");
    session.frame("c", "2 lit|B3|abc");
    p.save(&[(&manifest, PACKAGE)]);
    session.expect("Restored native renderer");
    session.frame("d", "3 dim|N4|abcd");
    session.finish();
}

#[test]
fn cargo_rebuilds_scripts_generated_sources_and_renamed_macros_on_undo() {
    let p = project();
    let root = p.0.join("workspace");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::create_dir_all(root.join("macros/src")).unwrap();
    let manifest = format!(
        "{PACKAGE}\n[workspace]\nmembers=['macros']\n[dependencies]\nlabels={{package='local-macros',path='macros'}}\n"
    );
    fs::write(root.join("Cargo.toml"), &manifest).unwrap();
    fs::write(
        root.join("macros/Cargo.toml"),
        "[package]\nname='local-macros'\nversion='0.1.0'\nedition='2021'\n[lib]\nproc-macro=true\n",
    )
    .unwrap();
    let path = root.join("macros/src/lib.rs");
    let macro_code = r#"use proc_macro::TokenStream;
#[proc_macro]
pub fn label(_:TokenStream)->TokenStream { "17".parse().unwrap() }
#[proc_macro_attribute]
pub fn decorate(_:TokenStream,f:TokenStream)->TokenStream { f }
"#;
    fs::write(&path, macro_code).unwrap();
    let script = root.join("build.rs");
    let code = r#"fn main() {
        println!("cargo:rerun-if-changed=value.txt");
        assert!(std::fs::read_dir("src").unwrap().all(|e| e.unwrap().path().extension().unwrap()!="guest"));
        let n=std::fs::read_to_string("value.txt").unwrap().parse::<u32>().unwrap();
        println!("cargo:rustc-env=LABEL=from_script");
        let path=std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
        std::fs::write(path.join("value.rs"), format!("const N: u32 = {};",n + 1)).unwrap();
    }"#;
    fs::write(&script, code).unwrap();
    let input = root.join("value.txt");
    fs::write(&input, "20").unwrap();
    let app = APP
        .replace(
            "fn describe",
            r#"include!(concat!(env!("OUT_DIR"), "/value.rs"));
#[labels::decorate]
fn describe"#,
        )
        .replace("fn describe(s:", "fn describe(_s:")
        .replace(
            r#"format!("n{}", s.len())"#,
            r#"format!("{}-{}-{}", env!("LABEL"), labels::label!(), N)"#,
        );
    fs::write(root.join("src/main.rs"), app).unwrap();
    let mut live = Session::start(&p, &["--whole-crate", "--offline", "--debounce=3ms"]);
    live.frame("a", "0 dim|from_script-17-21|a");
    p.save(&[(&input, "25")]);
    live.expect("Reloaded native");
    live.frame("b", "1 dim|from_script-17-26|ab");
    p.save(&[(
        &script,
        &code
            .replace("n + 1", "n + 3")
            .replace("from_script", "updated"),
    )]);
    live.expect("Reloaded native");
    live.frame("c", "2 dim|updated-17-28|abc");
    p.save(&[(&path, &macro_code.replace("17", "33"))]);
    live.expect("Reloaded native");
    live.frame("d", "3 dim|updated-33-28|abcd");
    p.save(&[(&path, "compile_error!(\"bad macro\");")]);
    live.expect("did not compile");
    live.frame("e", "4 dim|updated-33-28|abcde");
    p.save(&[(&path, macro_code), (&input, "no")]);
    live.expect("did not compile");
    live.frame("f", "5 dim|updated-33-28|abcdef");
    p.save(&[(&script, code), (&input, "20")]);
    live.expect("Restored native");
    live.frame("g", "6 dim|from_script-17-21|abcdefg");
    p.save(&[(&path, &macro_code.replace("17", "35"))]);
    live.expect("Reloaded native");
    live.frame("h", "7 dim|from_script-35-21|abcdefgh");
    live.finish();
}

#[test]
fn cargo_checks_expanded_action_before_publication() {
    let p = project();
    let root = p.0.join("workspace");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::create_dir_all(root.join("derive/src")).unwrap();
    fs::write(
        root.join("Cargo.toml"),
        format!(
            "{PACKAGE}\n[workspace]\nmembers=['derive']\n[dependencies]\nderive={{path='derive'}}\n"
        ),
    )
    .unwrap();
    fs::write(
        root.join("derive/Cargo.toml"),
        "[package]\nname='derive'\nversion='0.1.0'\nedition='2021'\n[lib]\nproc-macro=true\n",
    )
    .unwrap();
    let path = root.join("derive/src/lib.rs");
    let original = r#"use proc_macro::TokenStream;
#[proc_macro] pub fn number(_:TokenStream)->TokenStream { "1u64".parse().unwrap() }
#[proc_macro] pub fn start(_:TokenStream)->TokenStream { "0u64".parse().unwrap() }
"#;
    fs::write(&path, original).unwrap();
    let app = r#"fn reply(count: u64) -> u64 { count + derive::number!() }
fn main() {
    // Startup stays in the host, even when a macro supplies a value.
    let mut count = derive::start!();
    let _initial = unsafe { std::ptr::read(&count) };
    for line in std::io::stdin().lines() {
        count += line.unwrap().parse::<u64>().unwrap();
        let value = reply(count);
        println!("frame {} {:p} {}",std::process::id(),&count,value);
    }
}"#;
    fs::write(root.join("src/main.rs"), app).unwrap();
    let mut live = Session::start(&p, &["--whole-crate", "--offline", "--debounce=3ms"]);
    live.frame("8", "9");
    p.save(&[(&path, &original.replace("1u64", "7u64"))]);
    live.expect("Reloaded native");
    live.frame("1", "16");
    // A macro can distinguish Cargo check from a codegen invocation. Never
    // load a different expansion even if it has the correct Rust signature.
    let divergent = original.replace(
        r#""1u64".parse()"#,
        r#"(if std::env::var_os("WZ_IMAGE_CFG").is_some() {
            "{ let _ = std::env::current_dir(); 9u64 }"
        } else { "3u64" }).parse()"#,
    );
    p.save(&[(&path, &divergent)]);
    live.expect("image differs from the checked expansion");
    live.frame("0", "16");
    p.save(&[(
        &path,
        &original.replace("1u64", "{ let _ = std::env::current_dir(); 4u64 }"),
    )]);
    let why = live.expect("kept the previous version");
    assert!(why.contains("native action"), "{why}");
    live.frame("2", "18");
    p.save(&[(&path, &original.replace("0u64", "99u64"))]);
    live.expect("generated code changed the retained host");
    live.frame("1", "19");
    p.save(&[(&path, original)]);
    live.expect("Restored native");
    live.frame("2", "15");
    live.finish();
}

#[test]
fn cargo_keeps_a_stateful_dependency_outside_the_action() {
    let p = project();
    let root = p.0.join("workspace");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::create_dir_all(root.join("owner/src")).unwrap();
    fs::write(
        root.join("Cargo.toml"),
        format!(
            "{PACKAGE}\n[workspace]\nmembers=['owner']\n[dependencies]\nowner={{path='owner'}}\n"
        ),
    )
    .unwrap();
    fs::write(
        root.join("build.rs"),
        r#"fn main() { println!("cargo:rustc-env=VIEW=v1"); }"#,
    )
    .unwrap();
    fs::write(
        root.join("owner/Cargo.toml"),
        "[package]\nname='owner'\nversion='0.1.0'\nedition='2021'\n",
    )
    .unwrap();
    let lib = root.join("owner/src/lib.rs");
    let owner = r#"use std::sync::atomic::{AtomicU64,Ordering};
static TOTAL: AtomicU64=AtomicU64::new(0);
pub fn add(delta:u64)->u64 { TOTAL.fetch_add(delta,Ordering::SeqCst)+delta }"#;
    fs::write(&lib, owner).unwrap();
    let main = root.join("src/main.rs");
    let app = r#"fn display(n:u64)->String { format!("{}:{n}",env!("VIEW")) }
fn main() {
    let identity=String::with_capacity(8);
    for cmd in std::io::stdin().lines() {
        let n=owner::add(cmd.unwrap().parse().unwrap());
        let result=display(n);
        println!("frame {} {:p} {}",std::process::id(),identity.as_ptr(),result);
    }
}"#;
    let edited = app.replace("env!(\"VIEW\")", "\"v2\"");
    fs::write(&main, app).unwrap();
    let mut live = Session::start(&p, &["--whole-crate", "--offline", "--debounce=3ms"]);
    live.frame("2", "v1:2");
    p.save(&[(&main, &edited)]);
    live.expect("Reloaded native");
    live.frame("5", "v2:7");
    p.save(&[(
        &main,
        &edited.replace("format!", "let n=owner::add(n); format!"),
    )]);
    live.expect("unverified call owner::add");
    live.frame("3", "v2:10");
    p.save(&[
        (&main, &edited),
        (&lib, &owner.replace("new(0)", "new(999)")),
    ]);
    live.expect("dependency inputs changed");
    live.frame("1", "v2:11");
    p.save(&[(&main, app), (&lib, owner)]);
    live.expect("Restored native");
    live.frame("1", "v1:12");
    live.finish();
}

#[test]
fn cargo_verifies_linked_library_even_when_cargo_reuses_it() {
    let p = project();
    let root = p.0.join("workspace");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::create_dir_all(root.join("rules/src")).unwrap();
    fs::write(
        root.join("Cargo.toml"),
        format!("{PACKAGE}\n[workspace]\nmembers=['rules']\n[dependencies]\npolicy={{package='rules',path='rules'}}\n"),
    ).unwrap();
    fs::write(
        root.join("rules/Cargo.toml"),
        "[package]\nname='rules'\nversion='0.1.0'\nedition='2024'\n",
    )
    .unwrap();
    let script = root.join("rules/build.rs");
    let code = r#"fn main() {
        let dir = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
        std::fs::write(dir.join("bonus.rs"), "2u64").unwrap();
    }"#;
    fs::write(&script, code).unwrap();
    fs::write(
        root.join("rules/src/lib.rs"),
        r#"pub fn bonus(n: u64) -> u64 {
        n + include!(concat!(env!("OUT_DIR"), "/bonus.rs"))
    }"#,
    )
    .unwrap();
    let main = root.join("src/main.rs");
    let app = r#"fn display(n: u64) -> u64 { policy::bonus(n) }
fn main() {
    let mut n = 0u64;
    for line in std::io::stdin().lines() {
        n += line.unwrap().parse::<u64>().unwrap();
        let value = display(n);
        println!("frame {} {:p} {}", std::process::id(), &n, value);
    }
}"#;
    fs::write(&main, app).unwrap();
    let mut live = Session::start(&p, &["--whole-crate", "--offline"]);
    live.frame("1", "3");
    p.save(&[(&script, &code.replace("2u64", "4u64"))]);
    live.expect("Reloaded native");
    live.frame("2", "7");
    p.save(&[(&main, &app.replace("bonus(n)", "bonus(n) + 1"))]);
    live.expect("Reloaded native");
    live.frame("1", "9");
    let divergent = code.replace(
        r#""2u64""#,
        r#"if std::env::var_os("WZ_IMAGE_CFG").is_some() { "9u64" } else { "3u64" }"#,
    );
    p.save(&[(&script, &divergent)]);
    live.expect("image differs from the checked expansion");
    live.frame("1", "10");
    p.save(&[(&script, code), (&main, app)]);
    live.expect("Restored native");
    live.frame("1", "8");
    live.finish();
}
