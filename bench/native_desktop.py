"""Exercise real Desktop query commands with a small, headless host.

The supplied Desktop checkout is read-only. This covers command and window
scope semantics and deliberately makes no assertion about GUI focus.
"""

import argparse
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path


def prepare(src, work):
    work.mkdir()
    (work / "src").mkdir()
    for p in [
        "whizzle-desktop-host",
        "whizzle-collab-contracts",
        "whizzle-contracts",
        "whizzle-design",
        "whizzle-desktop-macros",
    ]:
        shutil.copytree(
            src / "crates" / p, work / "crates" / p, ignore=shutil.ignore_patterns("target", ".git")
        )
    shutil.copyfile(src / "Cargo.lock", work / "Cargo.lock")
    package = "\n".join(
        line
        for line in (src / "Cargo.toml")
        .read_text()
        .split("[workspace.package]", 1)[1]
        .split("\n[", 1)[0]
        .splitlines()
        if line.startswith(("version =", "edition =", "rust-version =", "license ="))
    )
    deps = (
        "serde",
        "serde_json",
        "sha2",
        "tokio",
        "uuid",
        "thiserror",
        "url",
        "base64",
        "unicode-normalization",
        "yrs",
        "zeroize",
        "tempfile",
    )
    versions = "\n".join(
        line
        for line in (src / "Cargo.toml")
        .read_text()
        .split("[workspace.dependencies]", 1)[1]
        .split("\n[", 1)[0]
        .splitlines()
        if line.startswith(tuple(dep + " = " for dep in deps))
    )
    (work / "Cargo.toml").write_text(
        """[workspace]
members=["crates/*"]
resolver="3"
[workspace.package]
"""
        + package
        + """
[workspace.lints.rust]
dead_code="warn"
[workspace.dependencies]
"""
        + versions
        + """
[profile.dev]
debug=0
[package]
name="query-pilot"
version="0.1.0"
edition="2024"
[dependencies]
commands={path="crates/commands"}
tokio.workspace=true
whizzle-desktop-host={path="crates/whizzle-desktop-host"}
[lints]
workspace = true
"""
    )
    c = work / "crates/commands"
    (c / "src").mkdir(parents=True)
    (c / "Cargo.toml").write_text("""[package]
name="commands"
edition="2024"
version="0.1.0"
[dependencies]
whizzle-desktop-macros={path="../whizzle-desktop-macros"}
whizzle-desktop-host={path="../whizzle-desktop-host"}
serde.workspace=true
sha2.workspace=true
tempfile.workspace=true
tokio.workspace=true
[features]
tauri-host=[]
[lints]
workspace=true
""")
    (c / "src/lib.rs").write_text(
        "#[macro_use]\nextern crate whizzle_desktop_macros;\npub mod database_files;\n"
    )
    shutil.copyfile(
        src / "crates/whizzle-desktop-commands/src/database_files.rs", c / "src/database_files.rs"
    )
    (work / "build.rs").write_text('fn main(){println!("cargo:rustc-env=QUERY_LABEL=sql");}')
    (
        work / "src/main.rs"
    ).write_text(r"""use commands::database_files::{database_read_query_file, database_save_query_file};
use whizzle_desktop_host::window_scope::WindowScope;

fn display(name:String, text:String, draft:String) -> String {
    format!("v1|{}|{name}|{text}|{draft}",env!("QUERY_LABEL"))
}

fn main() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let path = std::env::args().nth(1).unwrap();
    let (started,ready) = tokio::sync::oneshot::channel();
    let (resume,waiting) = tokio::sync::oneshot::channel();
    let mut resume=Some(resume);
    let read_path=path.clone();
    let scope=WindowScope::for_window("editor", None);
    let mut pending = Some(runtime.spawn(whizzle_desktop_host::window_scope::run(scope,async move {
        started.send(()).unwrap();
        waiting.await.unwrap();
        let current=whizzle_desktop_host::window_scope::current().unwrap();
        assert_eq!(current.label.as_deref(),Some("editor"));
        database_read_query_file(current,read_path).await.unwrap().content
    })));
    runtime.block_on(ready).unwrap();
    let window = WindowScope::for_window("editor", None);
    let mut draft = String::with_capacity(128);
    let first=runtime.block_on(database_save_query_file(window.clone(),path.clone(),"select 1".to_string(),None)).unwrap();
    for line in std::io::stdin().lines() {
        let cmd=line.unwrap();
        if cmd == "finish" {
            resume.take().unwrap().send(()).unwrap();
            assert_eq!(runtime.block_on(pending.take().unwrap()).unwrap(),"select 2");
        } else if cmd == "save" {
            runtime.block_on(database_save_query_file(window.clone(),path.clone(),"select 2".to_string(),Some(first.revision.clone()))).unwrap();
        } else {
            draft.push_str(&cmd);
        }
        if let Some(task)=pending.as_ref() { assert!(!task.is_finished()); }
        let query=runtime.block_on(database_read_query_file(window.clone(),path.clone())).unwrap();
        let view=display(query.name,query.content,draft.clone());
        println!("frame {} {:p} {} {} {}",std::process::id(),draft.as_ptr(),window.label.as_deref().unwrap(),pending.is_some(),view);
    }
}
""")


def run(root, exe):
    app = root / "workspace"
    file = app / "src/main.rs"
    source = file.read_text()
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            (
                "CARGO_TARGET",
                "WHIZZLER",
                "CARGO_BUILD_BUILD_DIR",
                "RUSTC_WRAPPER",
                "RUSTC_WORKSPACE_WRAPPER",
            )
        )
    }
    env.update(
        WHIZZLER_HOME=str(root / "home"),
        CARGO_NET_OFFLINE="true",
        NO_COLOR="1",
        CARGO_BUILD_JOBS="4",
        WHIZZLER_TIME="1",
        CARGO_PROFILE_DEV_DEBUG="0",
    )
    proc = subprocess.Popen(
        [exe, "live", "--native", "--whole-crate", "--offline", "--", root / "test.sql"],
        cwd=app,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    msgs = queue.Queue()

    def read():
        for line in proc.stdout:
            print(line, flush=True, end="")
            msgs.put(line.strip())
        msgs.put(None)

    threading.Thread(target=read, daemon=True).start()

    def expect(s):
        while True:
            line = msgs.get(timeout=650)
            if line is None:
                raise RuntimeError("closed while waiting for " + s)
            if s in line:
                return line
            if any(
                x in line for x in ("kept the previous", "Reloaded native", "Restored native", "frame ")
            ):
                raise RuntimeError(line)

    identity = None

    def check(cmd, view, sql, draft, pending="true"):
        nonlocal identity
        print(cmd, file=proc.stdin, flush=True)
        response = expect("frame ")
        if not identity:
            identity = " ".join(response.split()[:3])
        expected = f"{identity} editor {pending} {view}|sql|test.sql|select {sql}|{draft}"
        if response != expected:
            raise RuntimeError(f"Expected {expected}, got {response}")

    def update(content, wait):
        staged = root / "save"
        staged.write_text(content)
        start = time.monotonic()
        staged.replace(file)
        expect(wait)
        return start

    def report(case, start):
        print(f"{case} to first verified use {(time.monotonic() - start) * 1000:.1f} ms", flush=True)

    try:
        expect("Attached native PID")
        check("未", "v1", 1, "未")
        first = update(source.replace("v1|", "v2|"), "Reloaded native")
        check("完", "v2", 1, "未完")
        report("cold edit", first)
        check("save", "v2", 2, "未完")
        warm = update(source.replace("v1|", "v3|"), "Reloaded native")
        check("成", "v3", 2, "未完成")
        report("warm edit", warm)
        broken = update(
            source.replace('env!("QUERY_LABEL")', 'compile_error!("broken")'), "did not compile"
        )
        check("!", "v3", 2, "未完成!")
        report("failed edit", broken)
        undo = update(source, "Restored native")
        check("finish", "v1", 2, "未完成!", "false")
        report("undo", undo)
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
    if proc.returncode:
        raise RuntimeError(f"driver exited with {proc.returncode}")
    print("PASS query file, draft, window scope and suspended read across undo")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--desktop", required=True, type=Path, help="Local Desktop source checkout")
    p.add_argument("--driver", default="whizzler")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        base = Path(scratch)
        prepare(args.desktop.resolve(), base / "workspace")
        run(base, Path(shutil.which(args.driver) or args.driver).resolve())
