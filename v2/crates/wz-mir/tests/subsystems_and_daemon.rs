//! Integration tests for `wz-mir` subsystems and the resident `whizzlerd-v2` daemon:
//! - `PruningFileLoader` verbatim (never rewritten) reads + changed-file bypass + RAM cache
//! - `CachingMetadataLoader` (`RmetaCache` zero-copy `.rlib` extraction & hit counting)
//! - `pre_lto` `WZIR` v1 / `WZLT` v1 round-trip & tamper fail-closed check
//! - `lto` FatLTO multi-module merge + cross-module execution in `wz_ir::Interpreter`
//! - `delta_compile` fail-closed verification via `wz_patcher::BaseBinarySymbols`
//! - Live `whizzlerd-v2` Unix socket (`0600`) `AUTH`, `PING`, real JSON compile with
//!   5-byte BIG-ENDIAN framed stdio (`'O'|'E'|'R'`), and clean `SHUTDOWN`

#![feature(rustc_private)]
#![allow(internal_features)]

extern crate rustc_driver;

use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use wz_ir::builder::ModuleBuilder;
use wz_ir::{
    CallingConv, InterpConfig, InterpOutcome, InterpStatus, InterpValue, Interpreter, Linkage,
    Signature, TypeId, verify_module,
};
use wz_patcher::BaseBinarySymbols;
use wz_runtime::rmeta_cache::RmetaCache;
use wz_target::{Abi, Arch, Os, TargetSpec};

use rustc_codegen_whizzler_v2::delta_compile::{
    DeltaFallbackReason, verify_delta_module_against_base, verify_delta_module_against_symbols,
};
use rustc_codegen_whizzler_v2::lto::{internalize_thin_module, merge_ir_modules};
use rustc_codegen_whizzler_v2::make_pruning_file_loader;
use rustc_codegen_whizzler_v2::pre_lto::{
    WzModuleBuffer, decode_wzlt_module, decode_wzlt_summary, encode_wzlt_bundle,
};
use rustc_codegen_whizzler_v2::rmeta_loader::{CachingMetadataLoader, extract_rlib_metadata_slice};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("wz_mir_subsys_{tag}_{}_{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct ChildGuard(Option<Child>);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn target_arm64_macos() -> TargetSpec {
    TargetSpec::from_parts(Arch::AArch64, Os::MacOs, Abi::Default).unwrap()
}

// ===========================================================================
// 1. PruningFileLoader end-to-end filesystem & caching test
// ===========================================================================
#[test]
fn pruning_file_loader_serves_every_file_verbatim_and_revalidates_cache() {
    let tmp = TempDirGuard(unique_temp_dir("prune"));
    let changed = tmp.0.join("changed.rs");
    let untouched = tmp.0.join("untouched.rs");
    let main_rs = tmp.0.join("main.rs");

    let sample = r#"
pub fn compute(a: i32, b: i32) -> i32 {
    let x = a * 2 + 1;
    let y = b * 3 + 2;
    x + y
}
pub fn generic_id<T>(x: T) -> T { x }
pub fn takes_impl(x: impl Clone) -> usize { let _ = x.clone(); 3 }
"#;
    fs::write(&changed, sample).unwrap();
    fs::write(&untouched, sample).unwrap();
    fs::write(&main_rs, sample).unwrap();

    let loader = make_pruning_file_loader(std::slice::from_ref(&changed));

    // Every file, edited or not, is returned byte-for-byte: the loader never rewrites
    // bodies, so no full compile can produce artifacts from fabricated sources.
    assert_eq!(loader.read_file(&changed).unwrap(), sample);
    assert_eq!(loader.read_file(&main_rs).unwrap(), sample);
    let first = loader.read_file(&untouched).unwrap();
    assert_eq!(first, sample, "untouched file must be served verbatim");
    assert!(!first.contains("loop {}"));
    // Second read hits the RAM cache and is still verbatim.
    assert_eq!(loader.read_file(&untouched).unwrap(), sample);

    // An on-disk change (different length) is never masked by the cache.
    let edited = format!("{sample}pub fn extra() -> u8 {{ 9 }}\n");
    fs::write(&untouched, &edited).unwrap();
    assert_eq!(loader.read_file(&untouched).unwrap(), edited);
}

// ===========================================================================
// 2. CachingMetadataLoader + RmetaCache `.rlib` extraction & LRU cache hits
// ===========================================================================
fn build_ar_archive(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = b"!<arch>\n".to_vec();
    for &(name, data) in members {
        let mut hdr = [b' '; 60];
        let name_bytes = name.as_bytes();
        hdr[..name_bytes.len().min(16)].copy_from_slice(&name_bytes[..name_bytes.len().min(16)]);
        let size_s = format!("{}", data.len());
        hdr[48..48 + size_s.len()].copy_from_slice(size_s.as_bytes());
        hdr[58] = b'`';
        hdr[59] = b'\n';
        out.extend_from_slice(&hdr);
        out.extend_from_slice(data);
        if data.len() % 2 == 1 {
            out.push(b'\n');
        }
    }
    out
}

#[test]
fn caching_metadata_loader_extracts_rlib_and_hits_rmeta_cache() {
    let tmp = TempDirGuard(unique_temp_dir("rmeta"));
    let rlib_path = tmp.0.join("libdemo.rlib");
    let expected_meta = b"rust\x00\x00\x00\x09DEMO_RMETA_PAYLOAD_1234567890";
    let archive = build_ar_archive(&[
        ("demo.o", b"\x00\x01\x02\x03"),
        ("lib.rmeta", expected_meta),
    ]);
    fs::write(&rlib_path, &archive).unwrap();

    let cache = Arc::new(RmetaCache::with_max_bytes(4 * 1024 * 1024));
    let loader = CachingMetadataLoader::new(Arc::clone(&cache));

    // Direct zero-copy extraction via RmetaCache twice -> 1 miss + 1 hit.
    let s1 = cache.get_or_load(&rlib_path).unwrap();
    let extracted1 = extract_rlib_metadata_slice(&rlib_path, &s1).unwrap();
    assert_eq!(extracted1, expected_meta);

    let s2 = cache.get_or_load(&rlib_path).unwrap();
    let extracted2 = extract_rlib_metadata_slice(&rlib_path, &s2).unwrap();
    assert_eq!(extracted2, expected_meta);

    let stats = loader.stats();
    assert_eq!(stats.misses, 1);
    assert_eq!(stats.hits, 1);
}

// ===========================================================================
// 3. `pre_lto` WZIR v1 / WZLT v1 round-trip & tamper fail-closed check
// ===========================================================================
#[test]
fn pre_lto_wzlt_roundtrip_and_tamper_rejection() {
    let target = target_arm64_macos();
    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "double_it",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let sum = fb.add(x, x);
        fb.ret(&[sum]);
        fb.finish();
    }
    let module = mb.finish();
    assert_eq!(verify_module(&module), Ok(()));

    // Encode via WZLT v1 + WzModuleBuffer
    let wzlt_bytes = encode_wzlt_bundle("test_cgu.0", &module, true).expect("encode WZLT");
    assert!(wzlt_bytes.starts_with(b"WZLT"), "expected WZLT magic");

    let summary = decode_wzlt_summary(&wzlt_bytes).expect("decode WZLT summary");
    assert_eq!(summary.module_name, "test_cgu.0");
    assert_eq!(summary.defined_funcs, vec!["double_it".to_string()]);

    let decoded = decode_wzlt_module(&wzlt_bytes).expect("decode WZLT module");
    assert_eq!(verify_module(&decoded), Ok(()));
    assert_eq!(decoded, module);

    // Wire buffer round-trip without live Arc
    let buf = WzModuleBuffer::from_bytes(wzlt_bytes.clone());
    assert!(buf.live_module().is_none());
    assert_eq!(buf.to_ir_module().unwrap(), module);

    // Tamper 1 byte in the payload -> BLAKE3 integrity check MUST fail closed!
    let mut tampered = wzlt_bytes;
    let last = tampered.len() - 1;
    tampered[last] ^= 0xFF;
    assert!(
        decode_wzlt_module(&tampered).is_err(),
        "tampered WZLT envelope must be rejected"
    );
}

// ===========================================================================
// 4. FatLTO multi-module merge + internalization + Interpreter execution
// ===========================================================================
#[test]
fn fat_lto_merges_cross_module_calls_and_executes_in_interpreter() {
    let target = target_arm64_macos();

    // Module A: defines `entry(x)` calling external `helper(x)`
    let mut ma = ModuleBuilder::new(target);
    let helper_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
    let ext_helper = ma.declare_extern("helper", helper_sig);
    let entry_id = ma.declare_function(
        "entry",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = ma.build_function(entry_id);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let h = fb.call(ext_helper, &[x], TypeId::I64, None, None).unwrap();
        let ten = fb.const_int(TypeId::I64, 10);
        let res = fb.add(h, ten);
        fb.ret(&[res]);
        fb.finish();
    }
    let mod_a = ma.finish();

    // Module B: defines `helper(x) = x * 3`
    let mut mb = ModuleBuilder::new(target);
    let helper_id = mb.declare_function(
        "helper",
        vec![TypeId::I64],
        vec![TypeId::I64],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(helper_id);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let x = fb.param(0);
        let three = fb.const_int(TypeId::I64, 3);
        let prod = fb.mul(x, three);
        fb.ret(&[prod]);
        fb.finish();
    }
    let mod_b = mb.finish();

    let exported: HashSet<String> = ["entry".to_string()].into_iter().collect();
    let mut merged = merge_ir_modules(&[mod_a, mod_b], &exported).expect("merge modules");
    assert_eq!(verify_module(&merged), Ok(()));
    assert_eq!(
        merged.extern_funcs.len(),
        0,
        "helper should be resolved internally"
    );

    // Verify `helper` was internalized while `entry` stayed External.
    let entry_fn = merged.functions.iter().find(|f| f.name == "entry").unwrap();
    let entry_fid = entry_fn.id;
    let helper_fn = merged
        .functions
        .iter()
        .find(|f| f.name == "helper")
        .unwrap();
    assert_eq!(entry_fn.meta.linkage, Linkage::External);
    assert_eq!(helper_fn.meta.linkage, Linkage::Internal);

    internalize_thin_module(&mut merged, &exported);

    // Execute merged cross-module call `entry(7) = 7 * 3 + 10 = 31`!
    let mut interp = Interpreter::new(&merged, InterpConfig::default());
    let out = interp
        .run(entry_fid, &[InterpValue::i64(7)])
        .expect("run merged");
    assert_eq!(
        out.status,
        InterpStatus::Returned(vec![InterpValue::i64(31)])
    );
    let _ = InterpOutcome {
        status: out.status,
        steps_executed: out.steps_executed,
        memory_digest: out.memory_digest,
    };
}

// ===========================================================================
// 5. `delta_compile` fail-closed verification via `wz_patcher::BaseBinarySymbols`
// ===========================================================================
#[test]
fn delta_compile_verify_fails_closed_without_slack_or_missing_symbol() {
    let target = target_arm64_macos();

    // Inspect the real linked `whizzlerd-v2` executable (unprepared: no slack segment).
    let exe_path = PathBuf::from(env!("CARGO_BIN_EXE_whizzlerd-v2"));
    let base_syms = BaseBinarySymbols::open(&exe_path).expect("parse linked base binary symbols");

    // Build a delta IR module defining a missing symbol and referencing an unresolved extern.
    let mut mb = ModuleBuilder::new(target);
    let ext_sig = Signature::new(vec![], vec![], CallingConv::C);
    let _ext = mb.declare_extern("wz_nonexistent_extern_sym_9999", ext_sig);
    let fid = mb.declare_function("wz_missing_dirty_fn_9999", vec![], vec![], CallingConv::C);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        fb.ret(&[]);
        fb.finish();
    }
    let delta_mod = mb.finish();
    assert_eq!(verify_module(&delta_mod), Ok(()));

    // Fail-closed check MUST reject: no slack segment, missing dirty fn, and unresolved extern.
    match verify_delta_module_against_symbols(&delta_mod, &base_syms) {
        Err(DeltaFallbackReason::SymbolNotPatchable(report)) => {
            assert!(!report.has_slack_segment);
            assert!(
                report
                    .missing
                    .contains(&"wz_missing_dirty_fn_9999".to_string())
            );
            assert!(
                report
                    .unresolved_externs
                    .contains(&"wz_nonexistent_extern_sym_9999".to_string())
            );
            assert!(!report.is_patchable());
        }
        other => panic!("expected SymbolsNotPatchable fail-closed rejection, got {other:?}"),
    }

    // Nonexistent base binary path also fails closed cleanly.
    let missing_path = Path::new("/nonexistent/path/to/wz_base_bin");
    assert!(matches!(
        verify_delta_module_against_base(&delta_mod, missing_path),
        Err(DeltaFallbackReason::BaseBinaryUnreadable(_))
    ));
}

// ===========================================================================
// 6. Live `whizzlerd-v2` Unix socket integration test (0600, AUTH, PING,
//    big-endian 5B framed compile, SHUTDOWN)
// ===========================================================================
fn read_be_frame<R: Read>(r: &mut R) -> std::io::Result<Option<(u8, Vec<u8>)>> {
    let mut hdr = [0u8; 5];
    match r.read_exact(&mut hdr) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let tag = hdr[0];
    let len = u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
    assert!(len <= 67_108_864, "frame exceeded 64 MiB cap: {len}");
    let mut payload = vec![0u8; len];
    r.read_exact(&mut payload)?;
    Ok(Some((tag, payload)))
}

#[cfg(unix)]
#[test]
fn whizzlerd_v2_unix_socket_auth_ping_compile_and_shutdown() {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::UnixStream;

    let tmp = TempDirGuard(unique_temp_dir("daemon"));
    let sock_path = tmp.0.join("whizzlerd-v2.sock");
    let token = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    let daemon_exe = PathBuf::from(env!("CARGO_BIN_EXE_whizzlerd-v2"));
    let mut cmd = Command::new(&daemon_exe);
    cmd.args([
        "--socket",
        sock_path.to_str().unwrap(),
        "--auth-token",
        token,
        "--idle-secs",
        "30",
    ])
    .stdout(Stdio::null())
    .stderr(Stdio::piped());

    // Ensure macOS dynamic loader finds `librustc_driver.dylib` from the nightly sysroot.
    if let Ok(out) = Command::new("rustup")
        .args(["run", "nightly-2026-11-13", "rustc", "--print", "sysroot"])
        .output()
        && out.status.success()
    {
        let sysroot = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let lib_dir = Path::new(&sysroot).join("lib");
        if lib_dir.is_dir() {
            cmd.env("DYLD_FALLBACK_LIBRARY_PATH", &lib_dir);
            cmd.env("LD_LIBRARY_PATH", &lib_dir);
        }
    }

    let mut daemon = ChildGuard(Some(cmd.spawn().expect("spawn whizzlerd-v2")));

    // Wait for socket file to appear (bounded 5s).
    let deadline = Instant::now() + Duration::from_secs(5);
    while !sock_path.exists() {
        if let Some(status) = daemon.0.as_mut().unwrap().try_wait().unwrap() {
            let mut err_s = String::new();
            if let Some(mut se) = daemon.0.as_mut().unwrap().stderr.take() {
                let _ = se.read_to_string(&mut err_s);
            }
            panic!("whizzlerd-v2 exited prematurely ({status}): {err_s}");
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for whizzlerd-v2 socket"
        );
        std::thread::sleep(Duration::from_millis(15));
    }

    // Verify 0600 permissions on Unix socket.
    let mode = fs::metadata(&sock_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(
        mode, 0o600,
        "socket must have 0600 permissions, got {mode:o}"
    );

    // 1. Unauthenticated PING must be rejected.
    {
        let mut s = UnixStream::connect(&sock_path).unwrap();
        s.write_all(b"PING\n").unwrap();
        let mut line = String::new();
        BufReader::new(s).read_line(&mut line).unwrap();
        assert!(
            line.starts_with("ERROR"),
            "expected ERROR for unauthenticated PING, got `{line}`"
        );
    }

    // 2. Bad AUTH token must be rejected.
    {
        let mut s = UnixStream::connect(&sock_path).unwrap();
        s.write_all(b"AUTH deadbeef\n").unwrap();
        let mut line = String::new();
        BufReader::new(s).read_line(&mut line).unwrap();
        assert!(
            line.starts_with("ERROR"),
            "expected ERROR for bad token, got `{line}`"
        );
    }

    // 3. Valid AUTH + PING -> READY / READY.
    {
        let mut s = UnixStream::connect(&sock_path).unwrap();
        s.write_all(format!("AUTH {token}\n").as_bytes()).unwrap();
        let mut reader = BufReader::new(s);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");

        reader.get_mut().write_all(b"PING\n").unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");
    }

    // 4. Valid AUTH + real JSON compile request -> BIG-ENDIAN framed `'O'|'E'|'R'` response!
    {
        let src_path = tmp.0.join("hello_daemon.rs");
        let rlib_path = tmp.0.join("libhello_daemon.rlib");
        fs::write(
            &src_path,
            "#[unsafe(no_mangle)] pub extern \"C\" fn inc(x: i64) -> i64 { x + 1 }\n",
        )
        .unwrap();

        let sysroot = Command::new("rustup")
            .args(["run", "nightly-2026-11-13", "rustc", "--print", "sysroot"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .expect("resolve nightly-2026-11-13 sysroot");

        let mut s = UnixStream::connect(&sock_path).unwrap();
        s.write_all(format!("AUTH {token}\n").as_bytes()).unwrap();
        let mut reader = BufReader::new(s);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");

        let req = serde_json::json!({
            "args": [
                "rustc",
                "--crate-type=lib",
                "--crate-name=hello_daemon",
                "--edition=2024",
                "--sysroot",
                sysroot,
                src_path.to_str().unwrap(),
                "-o",
                rlib_path.to_str().unwrap(),
            ],
            "cwd": tmp.0.to_str().unwrap(),
            // No machine-code backend exists yet: opt in to the IR-only emitter.
            "env": { "WHIZZLER_V2_EMITTER": "ir-only" },
            "ram_cache_mb": 8,
        });
        reader
            .get_mut()
            .write_all(format!("{req}\n").as_bytes())
            .unwrap();
        reader.get_mut().flush().unwrap();

        let mut saw_r = None;
        let mut stderr_capture = Vec::new();
        while let Some((tag, payload)) = read_be_frame(&mut reader).unwrap() {
            match tag {
                b'O' => {}
                b'E' => stderr_capture.extend_from_slice(&payload),
                b'R' => {
                    let val: serde_json::Value = serde_json::from_slice(&payload).unwrap();
                    saw_r = Some(val);
                    break;
                }
                other => panic!("unexpected frame tag 0x{other:02x}"),
            }
        }
        let r = saw_r.expect("expected terminal 'R' big-endian frame");
        assert_eq!(
            r["ok"].as_bool(),
            Some(true),
            "daemon compile failed: {r}; stderr={}",
            String::from_utf8_lossy(&stderr_capture)
        );
        assert_eq!(r["exit_code"].as_i64(), Some(0));
        assert!(rlib_path.is_file(), "expected compiled rlib from daemon");
    }

    // 5. Valid AUTH + SHUTDOWN -> READY and clean process exit!
    {
        let mut s = UnixStream::connect(&sock_path).unwrap();
        s.write_all(format!("AUTH {token}\n").as_bytes()).unwrap();
        let mut reader = BufReader::new(s);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");

        reader.get_mut().write_all(b"SHUTDOWN\n").unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");
    }

    let status = daemon
        .0
        .take()
        .unwrap()
        .wait()
        .expect("wait for daemon exit");
    assert!(
        status.success(),
        "whizzlerd-v2 should exit 0 on SHUTDOWN, got {status}"
    );
    assert!(
        !sock_path.exists(),
        "socket file should be cleaned up on shutdown"
    );
}

#[cfg(windows)]
#[test]
fn whizzlerd_v2_windows_loopback_auth_ping_compile_captures_stdio_and_shutdown() {
    use std::net::TcpStream;

    let tmp = TempDirGuard(unique_temp_dir("win_daemon"));
    let endpoint_path = tmp.0.join("whizzlerd-v2.endpoint");
    let token = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    let sysroot = Command::new("rustup")
        .args(["run", "nightly-2026-11-13", "rustc", "--print", "sysroot"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .expect("resolve nightly-2026-11-13 sysroot");

    let daemon_exe = PathBuf::from(env!("CARGO_BIN_EXE_whizzlerd-v2"));
    let mut cmd = Command::new(&daemon_exe);
    cmd.args([
        "--socket",
        endpoint_path.to_str().unwrap(),
        "--auth-token",
        token,
        "--idle-secs",
        "30",
    ])
    .stdout(Stdio::null())
    .stderr(Stdio::piped());

    // Ensure the Windows loader locates `rustc_driver-*.dll` from the nightly sysroot.
    let mut path_entries = vec![
        Path::new(&sysroot).join("bin"),
        Path::new(&sysroot).join("lib"),
    ];
    if let Some(existing) = std::env::var_os("PATH") {
        path_entries.extend(std::env::split_paths(&existing));
    }
    if let Ok(joined) = std::env::join_paths(&path_entries) {
        cmd.env("PATH", joined);
    }

    let mut daemon = ChildGuard(Some(cmd.spawn().expect("spawn whizzlerd-v2")));

    let deadline = Instant::now() + Duration::from_secs(10);
    let (port, published_token) = loop {
        if let Some(status) = daemon.0.as_mut().unwrap().try_wait().unwrap() {
            let mut err_s = String::new();
            if let Some(mut se) = daemon.0.as_mut().unwrap().stderr.take() {
                let _ = se.read_to_string(&mut err_s);
            }
            panic!("whizzlerd-v2 exited prematurely ({status}): {err_s}");
        }
        if let Ok(content) = fs::read_to_string(&endpoint_path) {
            let mut parts = content.split_whitespace();
            if let (Some(p), Some(t)) = (parts.next(), parts.next())
                && let Ok(port_num) = p.parse::<u16>()
            {
                break (port_num, t.to_string());
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for whizzlerd-v2 Windows endpoint file"
        );
        std::thread::sleep(Duration::from_millis(15));
    };
    assert_eq!(published_token, token);

    // 1. Unauthenticated PING must be rejected.
    {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(b"PING\n").unwrap();
        let mut line = String::new();
        BufReader::new(s).read_line(&mut line).unwrap();
        assert!(
            line.starts_with("ERROR"),
            "expected ERROR for unauthenticated PING, got `{line}`"
        );
    }

    // 2. Bad AUTH token must be rejected.
    {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(b"AUTH deadbeef\n").unwrap();
        let mut line = String::new();
        BufReader::new(s).read_line(&mut line).unwrap();
        assert!(
            line.starts_with("ERROR"),
            "expected ERROR for bad token, got `{line}`"
        );
    }

    // 3. Valid AUTH + PING -> READY / READY.
    {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(format!("AUTH {token}\n").as_bytes()).unwrap();
        let mut reader = BufReader::new(s);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");

        reader.get_mut().write_all(b"PING\n").unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");
    }

    // 4. Valid AUTH + real JSON compile -> verifies Windows CapturedStdio captures rustc stderr!
    {
        let src_path = tmp.0.join("hello_win_daemon.rs");
        let rlib_path = tmp.0.join("libhello_win_daemon.rlib");
        fs::write(
            &src_path,
            "#[unsafe(no_mangle)] pub extern \"C\" fn inc(x: i64) -> i64 { let unused_win_probe = 1; x + 1 }\n",
        )
        .unwrap();

        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(format!("AUTH {token}\n").as_bytes()).unwrap();
        let mut reader = BufReader::new(s);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");

        let req = serde_json::json!({
            "args": [
                "rustc",
                "--crate-type=lib",
                "--crate-name=hello_win_daemon",
                "--edition=2024",
                "--sysroot",
                sysroot,
                src_path.to_str().unwrap(),
                "-o",
                rlib_path.to_str().unwrap(),
            ],
            "cwd": tmp.0.to_str().unwrap(),
            "env": { "WHIZZLER_V2_EMITTER": "ir-only" },
            "ram_cache_mb": 8,
        });
        reader
            .get_mut()
            .write_all(format!("{req}\n").as_bytes())
            .unwrap();
        reader.get_mut().flush().unwrap();

        let mut saw_r = None;
        let mut stderr_capture = Vec::new();
        while let Some((tag, payload)) = read_be_frame(&mut reader).unwrap() {
            match tag {
                b'O' => {}
                b'E' => stderr_capture.extend_from_slice(&payload),
                b'R' => {
                    let val: serde_json::Value = serde_json::from_slice(&payload).unwrap();
                    saw_r = Some(val);
                    break;
                }
                other => panic!("unexpected frame tag 0x{other:02x}"),
            }
        }
        let stderr_text = String::from_utf8_lossy(&stderr_capture);
        let r = saw_r.expect("expected terminal 'R' big-endian frame");
        assert_eq!(r["ok"].as_bool(), Some(true), "daemon compile failed: {r}; stderr={stderr_text}");
        assert_eq!(r["exit_code"].as_i64(), Some(0));
        assert!(
            stderr_text.contains("unused_win_probe"),
            "Windows CapturedStdio must capture rustc stderr into E frames; got `{stderr_text}`"
        );
        assert!(rlib_path.is_file(), "expected compiled rlib from daemon");
    }

    // 5. Valid AUTH + SHUTDOWN -> READY, clean exit 0, endpoint file removed.
    {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(format!("AUTH {token}\n").as_bytes()).unwrap();
        let mut reader = BufReader::new(s);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");

        reader.get_mut().write_all(b"SHUTDOWN\n").unwrap();
        line.clear();
        reader.read_line(&mut line).unwrap();
        assert_eq!(line, "READY\n");
    }

    let status = daemon.0.take().unwrap().wait().expect("wait for daemon exit");
    assert!(status.success(), "whizzlerd-v2 should exit 0 on SHUTDOWN, got {status}");
    assert!(!endpoint_path.exists(), "endpoint file should be cleaned up on shutdown");
}
