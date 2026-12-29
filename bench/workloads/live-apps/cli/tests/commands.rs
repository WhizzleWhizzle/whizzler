use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn interactive_and_once_agree() {
    let mut cli = Command::new(env!("CARGO_BIN_EXE_live-cli"));
    cli.stdin(Stdio::piped()).stdout(Stdio::piped());
    let mut child = cli.spawn().unwrap();
    let pid = child.id();
    let mut input = child.stdin.take().unwrap();
    input.write_all(b"2\nbad\n3\nquit\n4\n").unwrap();
    drop(input);
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8(out.stdout).unwrap(),
        format!(
            "ready {pid}\nframe {pid} 1 4703\nerror {pid} 1 expected unsigned units\n\
             frame {pid} 2 5904\n"
        )
    );

    let once = cli.args(["--once", "2"]).spawn().unwrap();
    let expected = format!("frame {} 1 4703\n", once.id());
    let out = once.wait_with_output().unwrap();
    assert!(out.status.success());
    assert_eq!(out.stdout, expected.as_bytes());
}
