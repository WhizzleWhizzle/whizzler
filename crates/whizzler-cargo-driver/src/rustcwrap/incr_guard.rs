//! rustc can reuse a query under a stable dev SVH even when serialized
//! spans changed. Keep the compiler's query cache separate from depot keys.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use crate::keys::Keyer;
use super::{CompileVerdict, DiagRelay, RustcLine, UnitJob, depot_route, veto, wzid};

/// Use the validated content SHA even for libraries keyed by interface.
/// A raw sidecar may justify discarding queries, never a depot hit.
fn fingerprint(job: &UnitJob<'_>) -> Option<whizzler_depot::HexKey> {
    let mut key = Keyer::new("wz-incremental-externs-v1", false);
    let mut any = false;
    for (name, path) in &job.line.externs {
        let Some(path) = path.as_deref().filter(|p| depot_route::is_rlib_or_rmeta(p)) else { continue };
        let abs = job.cwd.join(path);
        let record = depot_route::extern_record(&abs, true);
        let has_iface = record.as_ref().is_some_and(|id| id.iface.is_some())
            || wzid::read_iface_sidecar(&abs).is_some()
            || (abs.extension().is_some_and(|e| e.eq_ignore_ascii_case("rlib"))
                && wzid::read_iface_sidecar(&abs.with_extension("rmeta")).is_some());
        if !has_iface {
            continue;
        }
        // Pipelining can expose the interface before shelving publishes the SHA.
        let Some(sha) = record.map(|id| id.sha).or_else(|| {
            depot_route::digest_file_process_memoized(&abs).ok().map(|(sha, _)| sha)
        }) else {
            continue;
        };
        key.field("sha", sha.as_str());
        key.field("extern", name);
        key.field("path", path.as_os_str().as_encoded_bytes());
        any = true;
    }
    any.then(|| key.finish().0)
}

/// Cargo shares one incremental root across crates and profiles. Give rustc a
/// private child below that root, including any daemon mode subdirectories.
/// Never guess rustc's crate disambiguator or delete a user-supplied path.
struct Session {
    dir: PathBuf,
    _lock: fs::File,
}

impl Session {
    fn open(job: &UnitJob<'_>, root: &Path, stamp: &str) -> Option<Self> {
        let mut key = Keyer::new("wz-incremental-session-v1", false);
        key.field("crate", &job.krate);
        key.field("metadata", job.line.knob("metadata").unwrap_or_default());
        key.field("extra", job.line.extra_filename());
        key.field("target", &job.target);
        key.field("input", job.line.input.as_deref().unwrap_or_default());
        key.field("test", [u8::from(job.line.test_harness)]);
        for kind in &job.line.crate_types {
            key.field("kind", kind);
        }
        let id = key.finish().0;
        let base = job.cwd.join(root).join(format!(".wz-{}", &id.as_str()[..32]));
        whizzler_depot::mint_owner_dirs(&base).ok()?;
        if !base.symlink_metadata().ok()?.is_dir() {
            return None;
        }
        let lock = crate::chores::burrow::kit_lock_handle(&base.join("lock")).ok()?;
        lock.try_lock().ok()?;
        let session = Self { dir: base.join("sessions"), _lock: lock };
        let note = base.join("externs");
        if fs::read(&note).ok().as_deref() != Some(stamp.as_bytes()) {
            session.clear().ok()?;
            whizzler_depot::swap_in_owner_note(&note, stamp.as_bytes()).ok()?;
        }
        Some(session)
    }

    fn clear(&self) -> std::io::Result<()> {
        match fs::remove_dir_all(&self.dir) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            result => result,
        }
    }
}

pub(super) fn run(
    job: &UnitJob<'_>,
    words: &[OsString],
    relay: &mut DiagRelay<'_>,
    mut attempt: impl FnMut(&RustcLine, &[OsString], &mut DiagRelay<'_>) -> (CompileVerdict, bool),
) -> (CompileVerdict, bool) {
    let Some(root) = job.line.knob("incremental").filter(|s| !s.is_empty()) else {
        return attempt(job.line, words, relay);
    };
    let stamp = fingerprint(job);
    if !job.plugin_unit && stamp.is_none() {
        return attempt(job.line, words, relay);
    }

    // Scope even a plugin unit without sidecars so a reactive reset can
    // always target exactly this unit. A busy or unwritable cache is optional.
    let session = Session::open(job, Path::new(root), stamp.as_ref().map_or("-", |s| s.as_str()));
    let mut line = super::strip_incremental_line(job.line);
    let Some((session, dir)) = session.as_ref().and_then(|s| s.dir.to_str().map(|dir| (s, dir))) else {
        let args: Vec<_> = line.words.iter().map(OsString::from).collect();
        return attempt(&line, &args, relay);
    };
    line.codegen.push(("incremental".into(), Some(dir.into())));
    line.words.push(format!("-Cincremental={dir}"));
    let args: Vec<_> = line.words.iter().map(OsString::from).collect();
    relay.keep = true;
    relay.hold_ice = true;
    let (first, pooled) = attempt(&line, &args, relay);
    let retry = !first.succeeded() && !first.signalled && veto::incremental_ice(&first.stderr);
    relay.finish_attempt(&first, retry);
    if !retry {
        return (first, pooled);
    }

    if let Some(path) = super::expected_rmeta_path(&line, &job.cwd) {
        let _ = fs::remove_file(wzid::iface_sidecar_path(&path));
        let _ = fs::remove_file(wzid::wzid_path(&path));
    }
    let (mut result, pooled) = if session.clear().is_ok() {
        attempt(&line, &args, relay)
    } else {
        let clean = super::strip_incremental_line(job.line);
        let args: Vec<_> = clean.words.iter().map(OsString::from).collect();
        attempt(&clean, &args, relay)
    };
    result.millis = result.millis.saturating_add(first.millis);
    (result, pooled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chores::burrow::scratch_den;
    use crate::rustcwrap::{
        ConductorEnv, UnitDress, UnitPlace, inject, publish_metadata, read_handoff,
        read_rustc_line, report_failure,
    };
    use crate::seams::DiagSink;
    use whizzler_depot::hash_of_bytes;

    fn with_job(tag: &str, args: &str, check: impl FnOnce(&UnitJob<'_>, &UnitJob<'_>)) {
        let cwd = scratch_den(tag);
        let env = ConductorEnv::seeded_with([("__WHIZZLER_GEN_ENGINE".into(), "whizzler-v2:ab".into())]);
        let handoff = read_handoff(&env).unwrap();
        let args = format!(
            "--crate-name mid src/lib.rs --crate-type lib --out-dir . --emit=dep-info,metadata,link -Cmetadata=1 {args}"
        );
        let line = read_rustc_line(args.split_whitespace().map(str::to_owned).collect()).unwrap();
        let mut dress = UnitDress::default();
        dress.flags.push(inject::DEV_EARLY_CUTOFF_FLAG.into());
        let cold = super::super::strip_incremental_line(&line);
        let make = |line| UnitJob {
            handoff: &handoff, line, programs: &[], cwd: cwd.clone(), base_env: &env,
            dress: dress.clone(), relocation: Default::default(), krate: "mid".into(),
            engine: handoff.engine_id.clone(), rustc_id: "r1".into(),
            target: "aarch64-apple-darwin".into(), plugin_unit: true,
        };
        check(&make(&line), &make(&cold));
        fs::remove_dir_all(cwd).unwrap();
    }

    fn write_dep(path: &Path, bytes: &[u8], cutoff: bool) {
        fs::write(path, bytes).unwrap();
        let sha = hash_of_bytes(bytes);
        let iface = cutoff.then(|| hash_of_bytes(b"fixed interface"));
        if let Some(id) = iface {
            fs::write(wzid::iface_sidecar_path(path), format!("wz-iface 1\niface {id}\nsvh {}\n", "a".repeat(32))).unwrap();
        }
        wzid::write_wzid_with_iface(path, &sha, Some(&sha), true, iface.as_ref());
    }

    #[test]
    fn mixed_dev_and_optimized_externs_promote_and_preserve_link_identity() {
        let args = "--extern fast=libfast.rlib --extern corelib=libcorelib.rmeta -C incremental=inc";
        with_job("mixed-cutoff", args, |job, cold_job| {
            let fast = job.cwd.join("libfast.rlib");
            let core = job.cwd.join("libcorelib.rmeta");
            fs::write(&fast, b"optimized").unwrap();
            write_dep(&core, b"first", false);
            assert!(!depot_route::can_promote_incremental_to_depot(job));
            let iface = hash_of_bytes(b"fixed interface");
            wzid::write_wzid_with_iface(&core, &hash_of_bytes(b"first"), None, false, Some(&iface));
            let pipelined = depot_route::key_unit(cold_job).unwrap();
            let variant = hash_of_bytes(b"variant");
            let link = |key: &depot_route::UnitKey| depot_route::resolve_link_unit(job, key, &variant);
            assert_eq!(link(&pipelined), (None, false));
            assert!(depot_route::can_promote_incremental_to_depot(job));
            write_dep(&core, b"first", true);
            write_dep(&fast, b"optimized", false);
            let warm = depot_route::key_unit(job).unwrap();
            assert_eq!(pipelined.primary, warm.primary);
            let before = link(&warm);
            assert!(before.1);
            write_dep(&core, b"body edit", true);
            let edited = depot_route::key_unit(job).unwrap();
            assert_eq!(warm.primary, edited.primary);
            assert_ne!(before, link(&edited));
            write_dep(&fast, b"optimized edit", false);
            assert_ne!(edited.primary, depot_route::key_unit(job).unwrap().primary);
        });
    }

    #[test]
    fn early_metadata_is_stamped_without_claiming_a_completed_unit() {
        with_job("pipeline-stamp", "", |job, _| {
            let path = job.cwd.join("libmid.rmeta");
            fs::write(&path, b"ready").unwrap();
            let iface = hash_of_bytes(b"interface");
            fs::write(wzid::iface_sidecar_path(&path), format!("wz-iface 1\niface {iface}\nsvh {}\n", "a".repeat(32))).unwrap();
            publish_metadata(job, br#"{"$message_type":"artifact","emit":"link"}"#);
            assert!(wzid::read_wzid(&path).is_none());
            for event in [
                br#"{"$message_type":"artifact","emit":"metadata","artifact":"libmid.rmeta"}"#.as_slice(),
                br#"{"reason":"emit-artifact","path":"libmid.rmeta"}"#,
            ] {
                publish_metadata(job, event);
                let id = wzid::read_wzid(&path).unwrap();
                assert_eq!(id.sha, hash_of_bytes(b"ready"));
                assert_eq!(id.iface, Some(iface));
                assert!(!id.complete && id.unit.is_none());
                fs::remove_file(wzid::wzid_path(&path)).unwrap();
            }
        });
    }

    #[test]
    fn publishing_wzid_preserves_the_pipelined_session() {
        for dep in ["dep.rmeta", "dep.rlib"] {
            let args = format!("--extern dep={dep} -Cincremental=inc");
            with_job("guard-pipeline", &args, |job, _| {
                let path = job.cwd.join(dep);
                fs::write(&path, b"unchanged").unwrap();
                let iface = hash_of_bytes(b"interface");
                let sidecar = wzid::iface_sidecar_path(&path.with_extension("rmeta"));
                fs::write(sidecar, format!("wz-iface 1\niface {iface}\nsvh {}\n", "a".repeat(32))).unwrap();
                assert!(!wzid::wzid_path(&path).exists());

                let root = Path::new("inc");
                let cold = fingerprint(job).unwrap();
                let dir = Session::open(job, root, cold.as_str()).unwrap().dir;
                fs::create_dir_all(&dir).unwrap();
                fs::write(dir.join("dep-graph.bin"), b"queries").unwrap();

                let sha = hash_of_bytes(b"unchanged");
                wzid::write_wzid_with_iface(&path, &sha, Some(&sha), true, Some(&iface));
                assert_eq!(wzid::read_wzid(&path).unwrap().iface, Some(iface));
                let warm = fingerprint(job).unwrap();
                assert_eq!(warm, cold);
                let session = Session::open(job, root, warm.as_str()).unwrap();
                assert_eq!(fs::read(session.dir.join("dep-graph.bin")).unwrap(), b"queries");
            });
        }
    }

    #[test]
    fn same_svh_changed_bytes_reset_only_this_session() {
        with_job("guard-bytes", "--extern dep=dep.rmeta --codegen=incremental=inc", |job, _| {
            let dep = job.cwd.join("dep.rmeta");
            let sibling = job.cwd.join("inc/other");
            let cargo = job.cwd.join(".fingerprint");
            fs::create_dir_all(&sibling).unwrap();
            fs::write(&cargo, b"keep").unwrap();
            let open = || Session::open(job, Path::new("inc"), fingerprint(job).unwrap().as_str()).unwrap();
            write_dep(&dep, b"body 1", true);
            let dir = open().dir;
            fs::create_dir_all(&dir).unwrap();
            let graph = dir.join("dep-graph.bin");
            fs::write(&graph, b"queries").unwrap();
            write_dep(&dep, b"body 1", true);
            drop(open());
            assert!(graph.exists());
            write_dep(&dep, b"body 2", true);
            drop(open());
            assert!(!graph.exists());
            assert!(sibling.is_dir() && cargo.is_file());
        });
    }

    #[test]
    fn signal_after_incremental_ice_is_not_retried() {
        with_job("guard-signal", "-Cincremental=inc", |job, _| {
            let mut attempts = 0;
            let (outcome, _) = run(job, &[], &mut DiagRelay::new(true), |_, _, _| {
                attempts += 1;
                let result = CompileVerdict {
                    exit: 137,
                    signalled: true,
                    stderr: b"error: internal compiler error: encountered incremental compilation error".to_vec(),
                    ..CompileVerdict::default()
                };
                (result, false)
            });
            assert_eq!(attempts, 1);
            let veto = job.cwd.join("veto");
            let place = UnitPlace { target: &job.target, host_side: false };
            report_failure(job, &outcome, Some(&veto), None, &place);
            assert_eq!(veto::read_veto(&veto).as_deref(), Some("killed by a signal"));
        });
    }

    #[test]
    fn retry_once_without_veto_even_if_verify_ich_fails_again() {
        assert_single_retry(b"error: internal compiler error: encountered incremental compilation error");
        assert_single_retry(b"error: internal compiler error: verify_ich.rs:12: Found unstable fingerprints");
        assert_single_retry(b"error: internal compiler error: query failed\n\
                              thread 'rustc' panicked at verify_ich.rs:12:\n\
                              Found unstable fingerprints\nstack backtrace:\n");
    }

    fn assert_single_retry(diagnostic: &[u8]) {
        with_job("guard-retry", "-Cincremental=inc", |job, _| {
            let veto = job.cwd.join("veto");
            let place = UnitPlace { target: &job.target, host_side: false };
            let mut attempts = 0;
            let mut forwarded = Vec::new();
            let mut tap = |line: &[u8]| forwarded.extend_from_slice(line);
            let mut relay = DiagRelay::new(true);
            relay.on_line = Some(&mut tap);
            let (outcome, _) = run(job, &[], &mut relay, |line, args, relay| {
                attempts += 1;
                let path = Path::new(line.knob("incremental").unwrap());
                assert!(path.starts_with(job.cwd.join("inc")));
                assert_eq!(args.last().unwrap(), &OsString::from(format!("-Cincremental={}", path.display())));
                assert!(!path.join("dep-graph.bin").exists());
                fs::create_dir_all(path).unwrap();
                fs::write(path.join("dep-graph.bin"), b"stale").unwrap();
                if attempts == 1 {
                    for line in diagnostic.split_inclusive(|&b| b == b'\n') {
                        relay.stderr_line(line);
                    }
                } else {
                    relay.stderr.extend_from_slice(diagnostic);
                }
                let result = CompileVerdict {
                    exit: 101, stderr: std::mem::take(&mut relay.stderr), ..CompileVerdict::default()
                };
                report_failure(job, &result, Some(&veto), None, &place);
                assert!(!veto.exists());
                (result, false)
            });
            drop(relay);
            assert!(forwarded.is_empty(), "the discarded ICE reached Cargo");
            assert_eq!(attempts, 2);
            assert_eq!(outcome.exit, 101);
            let crash = CompileVerdict {
                stderr: b"\x1b[33mwarning\x1b[0m: Found unstable fingerprints\n\
                          error: internal compiler error: codegen\nthread 'rustc' panicked at backend.rs".to_vec(),
                ..outcome
            };
            report_failure(job, &crash, Some(&veto), None, &place);
            assert!(veto.exists());
        });
    }
}
