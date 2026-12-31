//! LLVM-only markers (§3.9.4): `<veto area>/<sha(tag, rustc ID, backend ID, hashed args)>`,
//! content `<crate>: <reason>`. Without a depot the marker lives in the session's memo
//! directory, so the retry of the same build still learns it.

use std::path::{Path, PathBuf};

use crate::envplan::knobs::FallbackPolicy;
use crate::keys::veto_name;

/// Veto reasons recorded only when `WHIZZLER_FALLBACK=llvm` (or `1`) is explicitly set.
pub const REASON_UNSUPPORTED_INTRINSIC: &str = "unsupported LLVM intrinsic";
pub const REASON_UNSUPPORTED_CONSTRUCT: &str = "unsupported backend construct";
pub const REASON_BACKEND_ERROR: &str = "whizzler backend error";

/// True when a recorded veto came from opt-in `WHIZZLER_FALLBACK=llvm` rather than a crash.
pub fn is_opt_in_fallback_reason(reason: &str) -> bool {
    matches!(
        reason,
        REASON_UNSUPPORTED_INTRINSIC | REASON_UNSUPPORTED_CONSTRUCT | REASON_BACKEND_ERROR
    )
}

/// Where this unit's marker lives, if anywhere.
pub fn veto_file(area: &Path, rustc_id: &str, engine_id: &str, hashed_args: &[String]) -> PathBuf {
    area.join(veto_name(rustc_id, engine_id, hashed_args).as_str())
}

/// The reason recorded in an existing marker.
pub fn read_veto(file: &Path) -> Option<String> {
    let text = std::fs::read_to_string(file).ok()?;
    let line = text.lines().next().unwrap_or_default();
    Some(line.split_once(": ").map_or(line, |(_, why)| why).to_string())
}

/// Writes the marker (never in strict mode; the caller checks). Errors are ignored.
pub fn write_veto(file: &Path, krate: &str, reason: &str) {
    if let Some(dir) = file.parent()
        && whizzler_depot::mint_owner_dirs(dir).is_err()
    {
        return;
    }
    let reason = reason.replace(['\n', '\r', '\t'], " ");
    let _ = whizzler_depot::swap_in_owner_file(file, format!("{krate}: {reason}\n").as_bytes());
}

fn uncolored(bytes: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    if memchr::memchr(0x1b, bytes).is_none() {
        return std::borrow::Cow::Borrowed(bytes);
    }
    strip_ansi_csi(&String::from_utf8_lossy(bytes)).into_bytes().into()
}

/// Start holding output before enough context exists to decide whether to retry.
pub(super) fn possible_incremental_ice(line: &[u8]) -> bool {
    let line = uncolored(line);
    let mentions = |needle: &[u8]| memchr::memmem::find(&line, needle).is_some();
    mentions(b"internal compiler error:")
        || mentions(b"thread 'rustc' panicked")
        || mentions(b"encountered incremental compilation error")
        || mentions(b"Found unstable fingerprints")
}

/// rustc's incremental consistency checks reject a saved query graph. Switching
/// codegen backends cannot repair it, even if rustc also panics or aborts.
pub(super) fn incremental_ice(stderr: &[u8]) -> bool {
    let stderr = uncolored(stderr);
    let has = |needle: &[u8]| memchr::memmem::find(&stderr, needle).is_some();
    if !has(b"internal compiler error:") {
        return false;
    }
    let verifier = has(b"verify_ich.rs") || has(b"panicked at");
    // An unrelated backend panic can follow a warning quoting the verifier.
    stderr.split(|&b| b == b'\n').any(|line| {
        let mentions = |needle: &[u8]| memchr::memmem::find(line, needle).is_some();
        (mentions(b"encountered incremental compilation error")
            || (verifier && mentions(b"Found unstable fingerprints")))
            && !line.trim_ascii_start().starts_with(b"warning:")
            && !mentions(br#""level":"warning""#)
    })
}

/// Why a failed plugin compile counts as a backend failure under the default policy,
/// or `None` for a user error (or an opt-in-only unsupported construct).
pub fn backend_failure(exit: Option<i32>, signalled: bool, stderr: &[u8]) -> Option<&'static str> {
    backend_failure_with_policy(exit, signalled, stderr, FallbackPolicy::Default)
}

/// Why a failed plugin compile counts as a backend failure under `policy`.
///
/// Under `FallbackPolicy::Default` (and `Forbid`), only crashes, signals, plugin load
/// failures, ICEs, assembler rejections, and explicit `[wz-fallback:...]` markers match.
/// Under `FallbackPolicy::Llvm`, Whizzler backend unsupported-construct and fatal backend
/// diagnostics (`wz-mir:`, `wz-arm64:`, `wz-x86_64:`, `wz-wasm:`, `wz-opt:`, `wz-core:`,
/// `WZIR ...`, `ThinLTO ...`) also match so individual crates can fall back to LLVM.
pub fn backend_failure_with_policy(
    exit: Option<i32>,
    signalled: bool,
    stderr: &[u8],
    policy: FallbackPolicy,
) -> Option<&'static str> {
    if signalled {
        return Some("killed by a signal");
    }
    if incremental_ice(stderr) {
        return None;
    }
    let text = String::from_utf8_lossy(stderr);
    if text.contains("couldn't load codegen backend") {
        return Some("the plugin failed to load");
    }
    if text.contains("internal compiler error") {
        return Some("internal compiler error");
    }
    if exit == Some(101) && text.contains("panicked at") {
        return Some("panicked");
    }
    if text.contains("[wz-fallback:unsupported-intrinsic]") {
        return Some(REASON_UNSUPPORTED_INTRINSIC);
    }
    if text.contains("[wz-fallback:unsupported-construct]") {
        return Some(REASON_UNSUPPORTED_CONSTRUCT);
    }
    let assembler = text.contains("error: unknown directive")
        || text.contains("error: invalid instruction")
        || (text.contains("assembler") && text.contains("error:"));
    if assembler {
        return Some("assembler rejected its output");
    }
    if policy.allows_unsupported() {
        return detect_whizzler_backend_error(&text);
    }
    None
}

/// Detects Whizzler backend fatal/unsupported diagnostics in `stderr` (plain, ANSI-colored,
/// or Cargo `--error-format=json`), without matching ordinary Rust compile errors.
pub fn detect_whizzler_backend_error(text: &str) -> Option<&'static str> {
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('{') {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed)
                && val.get("level").and_then(|v| v.as_str()) == Some("error")
                && val.get("code").is_none_or(serde_json::Value::is_null)
                && !is_compile_error_macro_json(&val)
                && let Some(msg) = val.get("message").and_then(|v| v.as_str())
                && let Some(reason) = classify_whizzler_backend_message(msg)
            {
                return Some(reason);
            }
            continue;
        }
        let clean = strip_ansi_csi(trimmed);
        let clean = clean.trim_start();
        if let Some(rest) = clean.strip_prefix("error:")
            && let Some(reason) = classify_whizzler_backend_message(rest.trim_start())
        {
            return Some(reason);
        }
    }
    None
}

fn is_compile_error_macro_json(val: &serde_json::Value) -> bool {
    val.get("spans")
        .and_then(|s| s.as_array())
        .is_some_and(|spans| {
            spans.iter().any(|span| {
                span.get("expansion")
                    .and_then(|e| e.get("macro_decl_name"))
                    .and_then(|n| n.as_str())
                    .is_some_and(|name| name == "compile_error!" || name.ends_with("::compile_error!"))
            })
        })
}

fn strip_ansi_csi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for next in chars.by_ref() {
                if ('@'..='~').contains(&next) {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn classify_whizzler_backend_message(msg: &str) -> Option<&'static str> {
    // Missing or ABI-mismatched `libwhizzler_core` is a broken installation, not an unsupported construct.
    if msg.starts_with("wz-mir: unable to locate ")
        || msg.starts_with("wz-mir: failed to load ")
        || msg.starts_with("wz-mir: libwhizzler_core")
    {
        return None;
    }
    if msg.starts_with("wz-mir: unsupported LLVM intrinsic ") {
        return Some(REASON_UNSUPPORTED_INTRINSIC);
    }
    let is_backend_prefix = msg.starts_with("wz-mir:")
        || msg.starts_with("wz-mir ")
        || msg.starts_with("wz-arm64:")
        || msg.starts_with("wz-x86_64:")
        || msg.starts_with("wz-wasm:")
        || msg.starts_with("wz-opt:")
        || msg.starts_with("wz-core:")
        || msg.starts_with("wz-obj:")
        || msg.starts_with("wz-asm:")
        || msg.starts_with("wz-ir:")
        || msg.starts_with("wz-regalloc:")
        || msg.starts_with("wz-patcher:")
        || msg.starts_with("WZIR decode failed:")
        || msg.starts_with("WZIR ")
        || msg.starts_with("ThinLTO ")
        || msg.starts_with("FatLTO ");
    if !is_backend_prefix {
        return None;
    }
    let lower = msg.to_ascii_lowercase();
    if lower.contains("unsupported")
        || lower.contains("not supported")
        || lower.contains("not implemented")
    {
        Some(REASON_UNSUPPORTED_CONSTRUCT)
    } else {
        Some(REASON_BACKEND_ERROR)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn veto_names_follow_rustc_backend_and_args_and_round_trip() {
        let dir = std::env::temp_dir().join(format!("wz-veto-{}", std::process::id()));
        let args = vec!["--crate-name".to_string(), "foo".to_string()];
        let a = veto_file(&dir, "r1", "whizzler:aa", &args);
        assert_ne!(a, veto_file(&dir, "r1", "whizzler:bb", &args), "a new plugin retries whizzler");
        assert_ne!(a, veto_file(&dir, "r1", "whizzler:aa", &["--crate-name".into(), "bar".into()]));
        assert_eq!(read_veto(&a), None);
        write_veto(&a, "foo", "panicked\tbadly");
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "foo: panicked badly\n");
        assert_eq!(read_veto(&a).as_deref(), Some("panicked badly"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_backend_failures_count() {
        assert_eq!(backend_failure(Some(1), false, b"error[E0308]: mismatched types"), None);
        assert_eq!(backend_failure(Some(101), false, b"error: internal compiler error: x"), Some("internal compiler error"));
        assert_eq!(backend_failure(Some(101), false, b"thread 'rustc' panicked at src/x.rs"), Some("panicked"));
        assert_eq!(backend_failure(None, true, b""), Some("killed by a signal"));
        assert_eq!(backend_failure(Some(1), false, b"error: couldn't load codegen backend /x.dylib"), Some("the plugin failed to load"));
    }

    #[test]
    fn incremental_ice_requires_rustc_context_and_never_masks_signals() {
        assert!(!incremental_ice(b"warning: encountered incremental compilation error"));
        assert!(!incremental_ice(b"warning: Found unstable fingerprints"));
        assert!(!incremental_ice(b"thread 'rustc' panicked at verify_ich.rs: Found unstable fingerprints"));
        assert!(!incremental_ice(b"internal compiler error: Found unstable fingerprints"));

        let backend = b"warning: Found unstable fingerprints\n\
                        error: internal compiler error: codegen\nthread 'rustc' panicked at backend.rs";
        assert_eq!(backend_failure(Some(101), false, backend), Some("internal compiler error"));
        assert_eq!(backend_failure(None, true, backend), Some("killed by a signal"));

        let colored = b"\x1b[33mwarning\x1b[0m: encountered incremental compilation error\n\
                        error: internal compiler error: codegen";
        assert!(!incremental_ice(colored));
        assert_eq!(backend_failure(Some(101), false, colored), Some("internal compiler error"));

        let json = br#"{"level":"warning","message":"encountered incremental compilation error"}
error: internal compiler error: codegen"#;
        assert_eq!(backend_failure(Some(101), false, json), Some("internal compiler error"));

        let ice = b"internal compiler error: query failed\n\
                    thread 'rustc' panicked at query.rs:12:\nFound unstable fingerprints";
        assert!(incremental_ice(ice));
        assert_eq!(backend_failure(Some(101), false, ice), None);
        assert_eq!(backend_failure(None, true, ice), Some("killed by a signal"));
    }

    #[test]
    fn unsupported_llvm_intrinsic_requires_opt_in_fallback_marker() {
        assert_eq!(
            backend_failure(
                Some(1),
                false,
                b"error: wz-mir: unsupported LLVM intrinsic `llvm.aarch64.neon.foo` for target `aarch64` (set WHIZZLER_FALLBACK=llvm to retry this crate with LLVM)\n",
            ),
            None,
            "default fail-closed diagnostic must not trigger LLVM fallback",
        );
        assert_eq!(
            backend_failure(
                Some(1),
                false,
                b"error: wz-mir: unsupported LLVM intrinsic `llvm.aarch64.neon.foo` for target `aarch64` [wz-fallback:unsupported-intrinsic]\n",
            ),
            Some("unsupported LLVM intrinsic"),
            "explicit opt-in marker must trigger crate-level LLVM fallback",
        );
    }

    #[test]
    fn issue_27_opt_in_fallback_covers_all_backend_errors_while_default_fails_closed() {
        let sdot_plain = b"error: wz-arm64: unsupported inline asm instruction `sdot ${0:v}.4s, ${1:v}.16b, ${2:v}.16b` (planned) (in function `sdot`)\nerror: could not compile `sdot_fallback` due to 1 previous error\n";
        let sdot_ansi = b"\x1b[1;31merror\x1b[0m: wz-arm64: unsupported inline asm instruction `sdot`\n";
        let sdot_json = br#"{"$message_type":"diagnostic","message":"wz-arm64: unsupported inline asm instruction `sdot ${0:v}.4s, ${1:v}.16b, ${2:v}.16b` (planned)","code":null,"level":"error","spans":[]}"#;
        let wzir_json = br#"{"$message_type":"diagnostic","message":"WZIR decode failed: slot out of bounds","code":null,"level":"error","spans":[]}"#;
        let phi_plain = b"error: wz-arm64: phi missing incoming edge\n";
        let coverage_plain = b"error: wz-mir: `-C instrument-coverage` is not implemented by the whizzler_v2 backend\n";
        let intrinsic_plain = b"error: wz-mir: unsupported LLVM intrinsic `llvm.aarch64.neon.foo` for target `aarch64` (set WHIZZLER_FALLBACK=llvm to retry this crate with LLVM)\n";
        let core_missing = b"error: wz-mir: unable to locate libwhizzler_core.dylib\n";
        let user_err = br#"{"$message_type":"diagnostic","message":"mismatched types","code":{"code":"E0308"},"level":"error","spans":[]}"#;
        let user_compile_err = br#"{"$message_type":"diagnostic","message":"wz-arm64: user macro","code":null,"level":"error","spans":[{"is_primary":true,"expansion":{"macro_decl_name":"compile_error!"}}]}"#;

        for diag in [sdot_plain.as_slice(), sdot_ansi, sdot_json, wzir_json, phi_plain, coverage_plain, intrinsic_plain] {
            assert_eq!(
                backend_failure_with_policy(Some(101), false, diag, FallbackPolicy::Default),
                None,
                "default mode must stay fail-closed",
            );
            assert_eq!(
                backend_failure_with_policy(Some(101), false, diag, FallbackPolicy::Forbid),
                None,
                "forbid mode must not trigger opt-in fallback",
            );
        }

        assert_eq!(
            backend_failure_with_policy(Some(101), false, sdot_plain, FallbackPolicy::Llvm),
            Some(REASON_UNSUPPORTED_CONSTRUCT)
        );
        assert_eq!(
            backend_failure_with_policy(Some(101), false, sdot_ansi, FallbackPolicy::Llvm),
            Some(REASON_UNSUPPORTED_CONSTRUCT)
        );
        assert_eq!(
            backend_failure_with_policy(Some(101), false, sdot_json, FallbackPolicy::Llvm),
            Some(REASON_UNSUPPORTED_CONSTRUCT)
        );
        assert_eq!(
            backend_failure_with_policy(Some(101), false, coverage_plain, FallbackPolicy::Llvm),
            Some(REASON_UNSUPPORTED_CONSTRUCT)
        );
        assert_eq!(
            backend_failure_with_policy(Some(101), false, wzir_json, FallbackPolicy::Llvm),
            Some(REASON_BACKEND_ERROR)
        );
        assert_eq!(
            backend_failure_with_policy(Some(101), false, phi_plain, FallbackPolicy::Llvm),
            Some(REASON_BACKEND_ERROR)
        );
        let thin_lto_codegen = b"error: ThinLTO codegen failed for `monstertruck_geometry.cgu.01`: wz-x86_64 regalloc failed\n";
        let fat_lto_failed = b"error: FatLTO failed: wz-ir verification failed\n";
        for lto_diag in [thin_lto_codegen.as_slice(), fat_lto_failed.as_slice()] {
            assert_eq!(
                backend_failure_with_policy(Some(101), false, lto_diag, FallbackPolicy::Default),
                None,
                "default policy must not auto-fallback on LTO backend error",
            );
            assert_eq!(
                backend_failure_with_policy(Some(101), false, lto_diag, FallbackPolicy::Llvm),
                Some(REASON_BACKEND_ERROR),
                "WHIZZLER_FALLBACK=llvm must classify ThinLTO/FatLTO backend errors",
            );
        }
        assert_eq!(
            backend_failure_with_policy(Some(1), false, intrinsic_plain, FallbackPolicy::Llvm),
            Some(REASON_UNSUPPORTED_INTRINSIC)
        );
        assert_eq!(
            backend_failure_with_policy(Some(101), false, core_missing, FallbackPolicy::Llvm),
            None,
            "broken installation missing libwhizzler_core is not an unsupported construct",
        );
        assert_eq!(
            backend_failure_with_policy(Some(1), false, user_err, FallbackPolicy::Llvm),
            None,
            "normal Rust compile errors must never trigger LLVM fallback",
        );
        assert_eq!(
            backend_failure_with_policy(Some(1), false, user_compile_err, FallbackPolicy::Llvm),
            None,
            "user compile_error! macros must not trigger LLVM fallback",
        );
        assert!(is_opt_in_fallback_reason(REASON_UNSUPPORTED_CONSTRUCT));
        assert!(is_opt_in_fallback_reason(REASON_UNSUPPORTED_INTRINSIC));
        assert!(is_opt_in_fallback_reason(REASON_BACKEND_ERROR));
        assert!(!is_opt_in_fallback_reason("panicked"));
    }
}
