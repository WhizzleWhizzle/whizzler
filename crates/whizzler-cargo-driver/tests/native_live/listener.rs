//! Exercise actual listener custody. Only the isolated process group launched
//! by this test is signalled, including on assertion failure.
use super::*;

const SERIAL: &str = r#"use std::io::{BufRead, Write};
const LABEL: &str = "first";

fn answer(request: String) -> String {
    format!("{LABEL} {}", request.trim())
}

fn serve(stream: &mut std::net::TcpStream) {
    writeln!(stream, "ready").unwrap();
    let mut request = String::new();
    std::io::BufReader::new(&mut *stream).read_line(&mut request).unwrap();
    writeln!(stream, "{}", answer(request)).unwrap();
}

fn main() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    println!("{}", listener.local_addr().unwrap());
    for client in listener.incoming() {
        serve(&mut client.unwrap());
    }
}
"#;

struct Service(Session);
impl Drop for Service {
    fn drop(&mut self) {
        if self.0.child.try_wait().is_ok_and(|s| s.is_none()) {
            // SAFETY: the unreaped child is the driver launched by this test.
            unsafe {
                libc::kill(self.0.child.id() as i32, libc::SIGINT);
            }
        }
    }
}

#[test]
fn listener_refuses_a_busy_client_then_moves_the_same_address_and_undoes() {
    let rust = Command::new("rustc").arg("-V").output().unwrap();
    let sysroot = Command::new("rustc")
        .args(["--print", "sysroot"])
        .output()
        .unwrap();
    let sysroot = String::from_utf8(sysroot.stdout).unwrap();
    let host = Command::new("rustc").arg("-vV").output().unwrap();
    let verbose = String::from_utf8(host.stdout).unwrap();
    let triple = verbose
        .lines()
        .find_map(|s| s.strip_prefix("host: "))
        .unwrap();
    if !rust.stdout.starts_with(b"rustc 1.101.0 ")
        || !fs::read_dir(
            Path::new(sysroot.trim())
                .join("lib/rustlib")
                .join(triple)
                .join("lib"),
        )
        .unwrap()
        .flatten()
        .any(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with("librustc_middle-")
        })
    {
        eprintln!("listener integration requires Rust 1.101.0 with rustc-dev");
        return;
    }
    let p = project();
    let workspace = p.0.join("workspace");
    fs::create_dir_all(workspace.join("src")).unwrap();
    let main = workspace.join("src/main.rs");
    fs::write(
        workspace.join("Cargo.toml"),
        "[package]\nname=\"serial\"\nversion=\"0.1.0\"\nedition=\"2021\"\n",
    )
    .unwrap();
    fs::write(&main, SERIAL).unwrap();
    let live = Service(Session::start(&p, &["--whole-crate", "--offline"]));
    let addr = live.0.expect("127.0.0.1:");
    let connect = || {
        let s = std::net::TcpStream::connect(addr.trim()).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let mut input = BufReader::new(s);
        let mut line = String::new();
        input.read_line(&mut line).unwrap();
        assert_eq!(line, "ready\n");
        input
    };
    let request = |mut s: BufReader<std::net::TcpStream>, expected: &str| {
        writeln!(s.get_mut(), "abc").unwrap();
        let mut line = String::new();
        s.read_line(&mut line).unwrap();
        assert_eq!(line, format!("{expected} abc\n"));
    };
    let held = connect();
    p.save(&[(&main, &SERIAL.replace("first", "second"))]);
    let why = live.0.expect("kept the previous");
    assert!(why.contains("active connection"), "{why}");
    request(held, "first");
    request(connect(), "first");
    for (body, expected) in [
        (SERIAL.replace("first", "third"), "third"),
        (SERIAL.to_owned(), "first"),
    ] {
        p.save(&[(&main, &body)]);
        live.0.expect("Transferred native listener");
        // The child's stdout can precede the controller's stderr. Reconnect
        // at the original address and verify behaviour instead of relying
        // on the ordering of two unrelated pipes.
        request(connect(), expected);
    }
}
