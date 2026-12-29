//! The running app owns the record, a listener and a saved callback.
//! The callback is ordinary Rust even when an older future invokes it.
use super::{LIB, ROOT, RULES, Session, fs, notebook, project};

const APP: &str = r#"
use std::future::Future;
use std::task::{Context, Poll, Waker};

struct Count { value: u32 }
static COUNT: std::sync::Mutex<Count> = std::sync::Mutex::new(Count { value: 10 });

fn read() -> u64 { COUNT.lock().unwrap().value as u64 }
fn add() -> u64 {
    let mut count = COUNT.lock().unwrap();
    count.value += 1;
    u64::from(count.value)
}

async fn later(write: bool) -> u64 {
    let mut first = true;
    std::future::poll_fn(|_| {
        if std::mem::take(&mut first) { Poll::Pending } else { Poll::Ready(()) }
    }).await;
    if write { add() } else { read() }
}

fn main() {
    let saved: fn() -> u64 = add;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mut task = None;
    let mut cx = Context::from_waker(Waker::noop());
    for line in std::io::stdin().lines() {
        let cmd = line.unwrap();
        let result = match cmd.as_str() {
            "pin-write" | "pin-read" => {
                let mut pending = Box::pin(later(cmd == "pin-write"));
                assert!(pending.as_mut().poll(&mut cx).is_pending());
                task = Some(pending);
                read()
            }
            "resume" => {
                let mut pending = task.take().unwrap();
                let Poll::Ready(n) = pending.as_mut().poll(&mut cx) else { panic!() };
                n
            }
            "add" => saved(),
            "parallel" => {
                std::thread::scope(|scope| {
                    for _ in 0..4 {
                        scope.spawn(|| { for _ in 0..20 { saved(); } });
                    }
                });
                read()
            }
            _ => read(),
        };
        println!("frame {} {} {} {}", std::process::id(), listener.local_addr().unwrap(),
            result, labels::decorate("held"));
    }
}
"#;

#[test]
fn conversion_uses_live_values_on_widening_and_checked_undo() {
    let p = project();
    let (main, lib) = notebook(&p, RULES, ROOT, LIB);
    fs::write(&main, APP).unwrap();
    let mut live = Session::start(&p, &["--offline", "--debounce=120ms"]);
    live.frame("add", "11 (held)");
    live.frame("add", "12 (held)");
    p.save(&[(&main, &APP.replace("+= 1", "+= 2"))]);
    live.expect("Reloaded native");
    live.frame("add", "14 (held)");

    let wide = APP.replace("u32", "u64").replace("+= 1", "+= 7");
    p.save(&[(&main, &wide), (&lib, &LIB.replace("({s})", "[{s}]"))]);
    live.expect("Reloaded native");
    live.frame("read", "14 [held]");
    live.frame("add", "21 [held]");
    live.frame("parallel", "581 [held]");

    // A valid save that introduces another route to the field must leave
    // the existing record and both images of the current revision intact.
    let alias = wide.replace(
        "fn read() -> u64 { COUNT.lock()",
        "fn read() -> u64 { let shared = &COUNT; shared.lock()",
    );
    p.save(&[(&main, &alias), (&lib, LIB)]);
    let why = live.expect("kept the previous");
    assert!(why.contains("exclusive access"), "{why}");
    live.frame("read", "581 [held]");

    p.save(&[(&main, APP)]);
    live.expect("Restored native");
    live.frame("read", "581 (held)");
    live.frame("add", "582 (held)");

    p.save(&[(&main, &wide.replace("+= 7", "+= 4_294_967_296"))]);
    live.expect("Reloaded native");
    live.frame("add", "4294967878 (held)");
    p.save(&[(&main, APP)]);
    let why = live.expect("kept the previous");
    assert!(why.contains("would lose data"), "{why}");
    live.frame("read", "4294967878 (held)");
    live.frame("add", "8589935174 (held)");

    // A real app write can subsequently put the value back in range.
    p.save(&[(&main, &wide.replace("+= 7", "= 19"))]);
    live.expect("Reloaded native");
    live.frame("read", "8589935174 (held)");
    live.frame("add", "19 (held)");
    p.save(&[(&main, APP)]);
    live.expect("Restored native");
    live.frame("add", "20 (held)");
    live.finish();
    assert_eq!(fs::read_to_string(main).unwrap(), APP);
    assert_eq!(fs::read_to_string(lib).unwrap(), LIB);
}

#[test]
fn conversion_refuses_retired_writers_and_pending_readers() {
    let p = project();
    let (main, _) = notebook(&p, RULES, ROOT, LIB);
    fs::write(&main, APP).unwrap();
    let mut live = Session::start(&p, &["--offline"]);
    live.frame("pin-write", "10 (held)");
    // Two code-only reloads must not lose track of the first generation.
    for amount in [2, 3] {
        fs::write(&main, APP.replace("+= 1", &format!("+= {amount}"))).unwrap();
        live.expect("Reloaded native");
    }
    let wide = APP.replace("u32", "u64").replace("+= 1", "+= 7");
    fs::write(&main, &wide).unwrap();
    let why = live.expect("kept the previous");
    assert!(why.contains("state is busy"), "{why}");
    live.frame("resume", "11 (held)");
    live.frame("add", "14 (held)");

    fs::write(&main, wide.replace("+= 7", "+= 8")).unwrap();
    live.expect("Reloaded native");
    live.frame("pin-read", "14 (held)");
    fs::write(&main, APP).unwrap();
    let why = live.expect("kept the previous");
    assert!(why.contains("state is busy"), "{why}");
    live.frame("add", "22 (held)");
    live.frame("resume", "22 (held)");
    fs::write(&main, APP.replace("+= 1", "+= 2")).unwrap();
    live.expect("Reloaded native");
    live.frame("add", "24 (held)");
    live.finish();
}

#[test]
fn versioned_rule_and_rust_converter_refuse_lossy_live_undo() {
    for custom in [false, true] {
        let p = project();
        let (main, _) = notebook(&p, RULES, ROOT, LIB);
        let root = p.0.join("workspace");
        let mut rule =
            String::from("version = 1\nroot = \"COUNT.value\"\nfrom = \"u32\"\nto = \"u64\"\n");
        if custom {
            fs::write(
                root.join("whizzler-convert.rs"),
                r#"
                pub fn forward(n:u32)->Option<u64>{ u64::from(n).checked_mul(10) }
                pub fn reverse(n:u64)->Option<u32>{ u32::try_from(n / 10).ok() }
            "#,
            )
            .unwrap();
            rule.push_str("converter = \"whizzler-convert.rs\"\n");
        } else {
            rule.push_str("scale = 10\n");
        }
        fs::write(root.join("whizzler-live.toml"), &rule).unwrap();
        fs::write(&main, APP).unwrap();
        let mut live = Session::start(&p, &["--offline", "--whole-crate"]);
        live.frame("add", "11 (held)");
        let wide = APP.replace("u32", "u64");
        p.save(&[(&main, &wide)]);
        live.expect("Reloaded native");
        live.frame("read", "110 (held)");
        live.frame("add", "111 (held)");
        p.save(&[(&main, APP)]);
        let why = live.expect("kept the previous");
        assert!(why.contains("would lose data"), "{why}");
        live.frame("read", "111 (held)");
        p.save(&[(&main, &wide.replace("+= 1", "+= 9"))]);
        live.expect("Reloaded native");
        live.frame("add", "120 (held)");
        p.save(&[(&main, APP)]);
        live.expect("Restored native");
        live.frame("read", "12 (held)");
        live.finish();
    }
}
