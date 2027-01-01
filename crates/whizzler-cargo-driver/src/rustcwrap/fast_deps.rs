//! Opt-in producer-side fast-deps eligibility gate (`--fast-deps` / `WHIZZLER_FAST_DEPS_SKIP`).
//!
//! Strictly fail-closed: only `-O0`, non-LTO, non-PGO, non-coverage, target-side,
//! pure `lib`/`rlib`, `--cap-lints allow` (without `--force-warn`) crates sourced from
//! immutable Cargo registry or git dependency checkouts are tagged and receive
//! `WHIZZLER_FAST_DEPS_SKIP=1`. Every other unit has the variable stripped so depot
//! keys and compiler behavior remain untouched.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::rustcwrap::backend_choice::UnitPlace;
use crate::rustcwrap::inject::UnitDress;
use crate::rustcwrap::invocation::RustcLine;
use crate::rustcwrap::route::Handoff;

/// Depot key policy tag attached to units eligible for `WHIZZLER_FAST_DEPS_SKIP`.
pub const FAST_DEPS_SKIP_TAG: &str = "fast-deps-skip";

/// RAII guard for a per-build owner-only `--fast-deps` authorization token file under
/// `<home>/run/fast-deps-<nonce>.tok`. Dropping removes the file so authorization ends
/// when the frontdesk build exits.
pub(crate) struct FastDepsAuthGuard {
    path: PathBuf,
}

impl Drop for FastDepsAuthGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn fast_deps_token_path(home: &Path, token: &str) -> PathBuf {
    home.join("run").join(format!("fast-deps-{token}.tok"))
}

fn is_valid_token_hex(token: &str) -> bool {
    token.len() == 32 && token.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Issues a per-build 128-bit random hex authorization token backed by an owner-only file
/// under `<home>/run/fast-deps-<token>.tok` containing `engine_id`.
pub(crate) fn issue_fast_deps_auth(home: &Path, engine_id: &str) -> Option<(String, FastDepsAuthGuard)> {
    let token = format!("{}{}", crate::session::mint_token_hex(), crate::session::mint_token_hex());
    let path = fast_deps_token_path(home, &token);
    if let Some(parent) = path.parent() {
        whizzler_depot::mint_owner_dirs(parent).ok()?;
    }
    whizzler_depot::swap_in_owner_note(&path, engine_id.as_bytes()).ok()?;
    Some((token, FastDepsAuthGuard { path }))
}

/// Verifies that `FAST_DEPS_SKIP_ACTIVE` holds a 32-hex nonce matching an existing
/// regular (non-symlink) token file under `<home>/run/fast-deps-<nonce>.tok` whose
/// contents equal `engine_id`. Prevents `build.rs` `cargo:rustc-env` spoofing.
pub(crate) fn verify_fast_deps_auth(env: &ConductorEnv, engine_id: &str) -> bool {
    let Some(token) = env.text(names::FAST_DEPS_SKIP_ACTIVE) else {
        return false;
    };
    if !is_valid_token_hex(token) {
        return false;
    }
    let home = whizzler_depot::home_base_with(&|name| env.get(name).map(OsString::from));
    let path = fast_deps_token_path(&home, token);
    let Ok(meta) = std::fs::symlink_metadata(&path) else {
        return false;
    };
    if !meta.file_type().is_file() {
        return false;
    }
    std::fs::read_to_string(&path).is_ok_and(|body| body == engine_id)
}

fn pgo_or_coverage_active(line: &RustcLine, base: &ConductorEnv) -> bool {
    let env_pgo = base
        .text(names::PGO)
        .is_some_and(|raw| wz_runtime::WzPgoMode::parse(raw) != Some(wz_runtime::WzPgoMode::Off));
    env_pgo
        || line.has_knob("profile-generate")
        || line.has_knob("profile-use")
        || line.has_knob("profile-sample-use")
        || line.has_knob("instrument-coverage")
}

fn is_registry_or_git_path(path: &Path, cargo_home: Option<&Path>) -> bool {
    if path.as_os_str().is_empty()
        || path.components().any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return false;
    }
    let Some(home) = cargo_home.filter(|h| !h.as_os_str().is_empty()) else {
        return false;
    };
    // Fail closed if the input or directory does not exist on disk or cannot be canonicalized.
    let Ok(canon) = std::fs::canonicalize(path) else {
        return false;
    };
    let norm = canon.to_string_lossy().replace('\\', "/");
    if norm.contains("/rustlib/src/rust/") || norm.ends_with("/rustlib/src/rust") {
        return false;
    }
    let reg = std::fs::canonicalize(home.join("registry").join("src")).ok();
    let git = std::fs::canonicalize(home.join("git").join("checkouts")).ok();
    reg.is_some_and(|r| canon.starts_with(&r) && canon != r)
        || git.is_some_and(|g| canon.starts_with(&g) && canon != g)
}

pub(super) fn is_immutable_dep_checkout(line: &RustcLine, base: &ConductorEnv) -> bool {
    let Some(input_raw) = line.input.as_deref().filter(|s| !s.is_empty() && *s != "-") else {
        return false;
    };
    let cargo_home = crate::frontdesk::aliases::cargo_home_of(base);
    let input_path = Path::new(input_raw);
    // Match rustc/backend resolution: resolve relative inputs against cwd (never manifest_dir).
    let resolved_input = if input_path.is_absolute() {
        input_path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(input_path)
    } else {
        return false;
    };
    if !is_registry_or_git_path(&resolved_input, cargo_home.as_deref()) {
        return false;
    }
    if let Some(manifest) = base.present_value(names::CARGO_MANIFEST_DIR).map(Path::new)
        && !is_registry_or_git_path(manifest, cargo_home.as_deref())
    {
        return false;
    }
    true
}

/// Fail-closed per-unit eligibility predicate for `WHIZZLER_FAST_DEPS_SKIP`.
pub fn fast_deps_skip_eligible_unit(
    handoff: &Handoff,
    line: &RustcLine,
    place: &UnitPlace<'_>,
    plugin_unit: bool,
    base: &ConductorEnv,
) -> bool {
    if !plugin_unit
        || !handoff.fast_deps_skip
        || !base.text(names::FAST_DEPS_SKIP).is_none_or(wz_runtime::keyword_flag_is_on)
    {
        return false;
    }
    if line.opt_level().is_some_and(|o| o != "0")
        || base.text("WHIZZLER_OPT_LEVEL").is_some_and(|v| !matches!(v.trim(), "" | "0"))
    {
        return false;
    }
    if line.wants_whole_lto()
        || handoff.lto_auto
        || crate::frontdesk::plan::user_lto_is_active(base.text(names::LTO))
    {
        return false;
    }
    if pgo_or_coverage_active(line, base) {
        return false;
    }
    if place.host_side
        || line.makes_macro_lib()
        || line.is_setup_script()
        || line.test_harness
        || !line.only_rlib()
        || !line.emits_link()
    {
        return false;
    }
    if line.cap_lints.as_deref() != Some("allow") || line.has_blocking_force_warn() {
        return false;
    }
    is_immutable_dep_checkout(line, base)
}

/// Tags eligible registry/git dependency units with `fast-deps-skip` and sets
/// `WHIZZLER_FAST_DEPS_SKIP=1` on their child compiler environment; strips the
/// variable from every ineligible unit.
pub(crate) fn apply_fast_deps_skip(
    handoff: &Handoff,
    line: &RustcLine,
    place: &UnitPlace<'_>,
    plugin_unit: bool,
    base: &ConductorEnv,
    dress: &mut UnitDress,
) {
    if fast_deps_skip_eligible_unit(handoff, line, place, plugin_unit, base) {
        dress.tags.push(FAST_DEPS_SKIP_TAG);
        dress.env.set(names::FAST_DEPS_SKIP, "1");
    } else {
        dress.env.remove(names::FAST_DEPS_SKIP);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::rustcwrap::UnitJob;
    use crate::rustcwrap::backend_choice::{host_side, unit_target};
    use crate::rustcwrap::depot_route::key_unit;
    use crate::rustcwrap::inject::{DressInputs, dress_unit};
    use crate::rustcwrap::invocation::read_rustc_line;
    use crate::rustcwrap::remap::UnitRelocation;
    use crate::rustcwrap::route::read_handoff;

    struct TestFixture {
        root: PathBuf,
        wz_home: PathBuf,
        cargo_home: PathBuf,
        reg_manifest: PathBuf,
        reg_input: PathBuf,
        git_manifest: PathBuf,
        git_input: PathBuf,
        ws_dir: PathBuf,
        ws_input: PathBuf,
        token: String,
        _auth_guard: FastDepsAuthGuard,
    }

    impl Drop for TestFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    impl TestFixture {
        fn new() -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "wz-fd-unit-{}-{id}-{}",
                std::process::id(),
                crate::session::mint_token_hex()
            ));
            let wz_home = root.join("wz-home");
            let cargo_home = root.join("cargo-home");
            let reg_manifest = cargo_home.join("registry/src/index.crates.io-6f17d22bba15001f/serde-1.0.215");
            let reg_input = reg_manifest.join("src/lib.rs");
            let git_manifest = cargo_home.join("git/checkouts/bar-abc/1234");
            let git_input = git_manifest.join("src/lib.rs");
            let ws_dir = root.join("work/app");
            let ws_input = ws_dir.join("src/lib.rs");
            for file in [&reg_input, &git_input, &ws_input] {
                std::fs::create_dir_all(file.parent().unwrap()).unwrap();
                std::fs::write(file, "pub fn ok() {}\n").unwrap();
            }
            let (token, auth_guard) = issue_fast_deps_auth(&wz_home, "whizzler-v2:aa").unwrap();
            Self {
                root,
                wz_home,
                cargo_home,
                reg_manifest,
                reg_input,
                git_manifest,
                git_input,
                ws_dir,
                ws_input,
                token,
                _auth_guard: auth_guard,
            }
        }

        fn env_of(&self, pairs: &[(&str, &str)]) -> ConductorEnv {
            let mut seeded: Vec<(OsString, OsString)> =
                pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))).collect();
            if !pairs.iter().any(|(k, _)| *k == names::CARGO_HOME || *k == "HOME") {
                seeded.push((OsString::from(names::CARGO_HOME), self.cargo_home.as_os_str().to_os_string()));
            }
            if !pairs.iter().any(|(k, _)| *k == names::HOME) {
                seeded.push((OsString::from(names::HOME), self.wz_home.as_os_str().to_os_string()));
            }
            ConductorEnv::seeded_with(seeded)
        }

        fn make_handoff(&self, fast_deps_on: bool, extra: &[(&str, &str)]) -> Handoff {
            let mut pairs = vec![
                ("__WHIZZLER_GEN_ENGINE", "whizzler-v2:aa"),
                ("__WHIZZLER_GEN_DYLIB", "/p/libplugin.dylib"),
                ("__WHIZZLER_TC_HOST", "aarch64-apple-darwin"),
                ("__WHIZZLER_TC_FINGERPRINT", "rustc-1.101.0"),
                ("__WHIZZLER_GEN_MACRO_EPOCH", "1"),
                ("__WHIZZLER_TC_BOOTSTRAP", "1"),
            ];
            if fast_deps_on {
                pairs.push((names::FAST_DEPS_SKIP_ACTIVE, self.token.as_str()));
            }
            pairs.extend_from_slice(extra);
            read_handoff(&self.env_of(&pairs)).unwrap()
        }

        fn reg_args(&self, extra: &str) -> String {
            format!(
                "--crate-name serde {} --crate-type lib --emit=dep-info,metadata,link --out-dir out --cap-lints allow {extra}",
                self.reg_input.display()
            )
        }
    }

    fn parse_line(args: &str) -> RustcLine {
        read_rustc_line(args.split_whitespace().map(str::to_string).collect()).unwrap()
    }

    fn dress_with(handoff: &Handoff, args: &str, plugin_unit: bool, base: &ConductorEnv) -> UnitDress {
        let line = parse_line(args);
        let place = UnitPlace { target: unit_target(handoff, &line), host_side: host_side(handoff, &line) };
        let relocation = UnitRelocation::default();
        dress_unit(
            &DressInputs { handoff, line: &line, place: &place, plugin_unit, relocation: &relocation, timings_tag: None },
            base,
        )
    }

    fn unit_key_for(handoff: &Handoff, args: &str, base: &ConductorEnv) -> String {
        with_job(handoff, args, base, |job| key_unit(job).unwrap().primary.as_str().to_string())
    }

    fn with_job<T>(handoff: &Handoff, args: &str, base: &ConductorEnv, f: impl FnOnce(&UnitJob<'_>) -> T) -> T {
        let line = parse_line(args);
        let place = UnitPlace { target: unit_target(handoff, &line), host_side: host_side(handoff, &line) };
        let target = place.target.to_string();
        let relocation = UnitRelocation::default();
        let dress = dress_unit(
            &DressInputs { handoff, line: &line, place: &place, plugin_unit: true, relocation: &relocation, timings_tag: None },
            base,
        );
        let programs = [PathBuf::from("/nonexistent-wz/rustc")];
        let job = UnitJob {
            handoff,
            line: &line,
            programs: &programs,
            cwd: PathBuf::from("/work/app"),
            base_env: base,
            dress,
            relocation,
            krate: line.crate_name.clone().unwrap_or_else(|| "dep".into()),
            engine: handoff.engine_id.clone(),
            rustc_id: "rustc-1.101.0".into(),
            target,
            plugin_unit: true,
        };
        f(&job)
    }

    #[test]
    fn cold_frontend_respects_concurrency_and_explicit_controls() {
        use crate::rustcwrap::cold::wide_frontend;

        let fx = TestFixture::new();
        let cache = fx.cargo_home.join("registry/cache").join(fx.reg_manifest.parent().unwrap().file_name().unwrap());
        std::fs::create_dir_all(&cache).unwrap();
        let archive = cache.join("serde-1.0.215.crate");
        let handoff = fx.make_handoff(false, &[(names::CPU_ZTHREADS, "2")]);
        let mut env = fx.env_of(&[
            (names::COLD_DEV_DEPS, "1"), (names::TREE_COLD, "1"), (names::GEN_TIER, "dev"),
            (names::SLOT_COUNT, "8"), (names::SLOT_JOBS, "8"),
        ]);
        env.set(names::CARGO_MANIFEST_DIR, &fx.reg_manifest);
        env.set(names::SESSION, fx.root.join("events.tsv"));
        let probe = |base: &ConductorEnv| with_job(&handoff, &fx.reg_args(""), base, wide_frontend);
        assert!(probe(&env).is_none());
        let file = std::fs::File::create(archive).unwrap();
        file.set_len(300 * 1024).unwrap();
        drop(file);
        let cpus = crate::rustcwrap::host_logical_cpus();
        let lease = probe(&env);
        assert_eq!(lease.is_some(), cpus >= 6);
        assert!(probe(&env).is_none());
        with_job(&handoff, &fx.reg_args(""), &env, |job| {
            let ready = |emit: &str, artifact: &str| {
                let event = serde_json::json!({"$message_type":"artifact","emit":emit,"artifact":artifact});
                crate::rustcwrap::publish_metadata(job, event.to_string().as_bytes())
            };
            assert!(!ready("link", "out/libserde.rlib"));
            assert!(!ready("metadata", "out/libother.rmeta"));
            assert!(ready("metadata", "out/libserde.rmeta"));
        });
        drop(lease);
        assert_eq!(probe(&env).is_some(), cpus >= 6);
        for key in [names::CPU_QOS, names::POOL_COLD, names::POOL_SIZE, names::CPU_FRONTEND,
                    names::SLOT_JOBS, names::SLOT_COUNT, crate::rustcwrap::inject::RUSTC_THREADS_ENV] {
            let mut limited = env.clone();
            limited.set(key, "1");
            assert!(probe(&limited).is_none(), "{key}");
        }
        assert!(with_job(&handoff, &fx.reg_args("-Zthreads=3"), &env, wide_frontend).is_none());
    }

    #[test]
    fn cold_metadata_is_isolated_from_workspace_optimized_and_warm_units() {
        let fx = TestFixture::new();
        let handoff = fx.make_handoff(false, &[]);
        let cold = fx.env_of(&[
            (names::COLD_DEV_DEPS, "1"),
            (names::TREE_COLD, "1"),
            (names::GEN_TIER, "dev"),
        ]);
        let args = fx.reg_args("");
        let tag = "cold-stock-metadata-v1";
        let selected = dress_with(&handoff, &args, true, &cold);
        assert!(selected.tags.contains(&tag));
        assert_eq!(selected.env.text(names::DEV_EARLY_CUTOFF), Some("0"));
        assert!(!selected.flags.iter().any(|v| v.starts_with("-Zcross-crate-inline")));
        assert!(!selected.tags.contains(&FAST_DEPS_SKIP_TAG));
        assert!(!dress_with(&handoff, &args, false, &cold).tags.contains(&tag));
        for key in [names::COLD_DEV_DEPS, names::TREE_COLD, names::GEN_TIER] {
            let mut off = cold.clone();
            off.remove(key);
            assert!(!dress_with(&handoff, &args, true, &off).tags.contains(&tag));
            assert_ne!(unit_key_for(&handoff, &args, &cold), unit_key_for(&handoff, &args, &off));
        }
        let workspace = args.replace(fx.reg_input.to_str().unwrap(), fx.ws_input.to_str().unwrap());
        assert!(!dress_with(&handoff, &workspace, true, &cold).tags.contains(&tag));
        for extra in ["-Copt-level=2", "-Copt-level=3", "-Clto=fat", "-Cprofile-use=p",
                      "-Cincremental=inc", "-Cinstrument-coverage", "--test",
                      "-Zhint-mostly-unused=yes", "-Zmetadata-crate-hash=no"] {
            assert!(!dress_with(&handoff, &fx.reg_args(extra), true, &cold).tags.contains(&tag), "{extra}");
        }
        let mut pinned = cold;
        pinned.set(names::DEV_EARLY_CUTOFF, "1");
        assert!(!dress_with(&handoff, &args, true, &pinned).tags.contains(&tag));
    }

    #[test]
    fn eligible_registry_and_git_deps_are_tagged_and_receive_env() {
        let fx = TestFixture::new();
        let reg_m = fx.reg_manifest.to_string_lossy().into_owned();
        let git_m = fx.git_manifest.to_string_lossy().into_owned();

        let off_h = fx.make_handoff(false, &[]);
        let base_off = fx.env_of(&[(names::CARGO_MANIFEST_DIR, &reg_m)]);
        let d_off = dress_with(&off_h, &fx.reg_args(""), true, &base_off);
        assert!(!d_off.tags.contains(&FAST_DEPS_SKIP_TAG));
        assert_eq!(d_off.env.get(names::FAST_DEPS_SKIP), None);

        let on_h = fx.make_handoff(true, &[]);
        for (input, manifest) in [(&fx.reg_input, &reg_m), (&fx.git_input, &git_m)] {
            let args = format!(
                "--crate-name dep {} --crate-type rlib --emit=dep-info,metadata,link --out-dir out --cap-lints allow",
                input.display()
            );
            let base = fx.env_of(&[(names::FAST_DEPS_SKIP, "1"), (names::CARGO_MANIFEST_DIR, manifest)]);
            let d = dress_with(&on_h, &args, true, &base);
            assert!(d.tags.contains(&FAST_DEPS_SKIP_TAG), "expected tag for {}", input.display());
            assert_eq!(d.env.text(names::FAST_DEPS_SKIP), Some("1"), "expected env for {}", input.display());
        }

        // Spoofed public WHIZZLER_FAST_DEPS_SKIP=1 (e.g. from build.rs cargo:rustc-env) without
        // frontdesk's verified token file MUST be rejected and stripped.
        let spoof_base = fx.env_of(&[(names::FAST_DEPS_SKIP, "1"), (names::CARGO_MANIFEST_DIR, &reg_m)]);
        let d_spoof = dress_with(&off_h, &fx.reg_args(""), true, &spoof_base);
        assert!(!d_spoof.tags.contains(&FAST_DEPS_SKIP_TAG));
        assert_eq!(d_spoof.env.get(names::FAST_DEPS_SKIP), None);
    }

    #[test]
    fn custom_cargo_home_registry_and_git_checkouts_are_eligible() {
        let fx = TestFixture::new();
        let custom_ch = fx.root.join("custom-ch");
        let reg_m = custom_ch.join("registry/src/idx/serde-1.0");
        let reg_f = reg_m.join("src/lib.rs");
        let git_m = custom_ch.join("git/checkouts/foo-1/rev");
        let git_f = git_m.join("src/lib.rs");
        for f in [&reg_f, &git_f] {
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, "pub fn ok() {}\n").unwrap();
        }
        let ch_s = custom_ch.to_string_lossy().into_owned();
        let on_h = fx.make_handoff(true, &[]);
        for (input, manifest) in [(&reg_f, &reg_m), (&git_f, &git_m)] {
            let m_s = manifest.to_string_lossy().into_owned();
            let args = format!(
                "--crate-name serde {} --crate-type lib --emit=dep-info,metadata,link --out-dir out --cap-lints allow",
                input.display()
            );
            let base = fx.env_of(&[
                (names::FAST_DEPS_SKIP, "1"),
                (names::CARGO_HOME, &ch_s),
                (names::CARGO_MANIFEST_DIR, &m_s),
            ]);
            let d = dress_with(&on_h, &args, true, &base);
            assert!(d.tags.contains(&FAST_DEPS_SKIP_TAG), "expected custom CARGO_HOME hit for {}", input.display());
            assert_eq!(d.env.text(names::FAST_DEPS_SKIP), Some("1"));
        }
    }

    #[test]
    fn workspace_path_dep_sysroot_symlink_escape_and_missing_files_are_rejected() {
        let fx = TestFixture::new();
        let on_h = fx.make_handoff(true, &[]);
        let reg_m = fx.reg_manifest.to_string_lossy().into_owned();
        let ws_m = fx.ws_dir.to_string_lossy().into_owned();

        // Spoofed local directories under workspace named `cargo/registry/src` and `.cargo/registry/src`.
        let spoof1_m = fx.ws_dir.join("cargo/registry/src/local");
        let spoof1_f = spoof1_m.join("src/lib.rs");
        let spoof2_m = fx.ws_dir.join(".cargo/registry/src/local");
        let spoof2_f = spoof2_m.join("src/lib.rs");
        let rustlib_m = fx.cargo_home.join("registry/src/rustlib/src/rust/library/core");
        let rustlib_f = rustlib_m.join("src/lib.rs");
        for f in [&spoof1_f, &spoof2_f, &rustlib_f] {
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, "pub fn x() {}\n").unwrap();
        }

        let mut cases: Vec<(String, String)> = vec![
            ("src/lib.rs".into(), ws_m.clone()),
            (fx.ws_input.to_string_lossy().into_owned(), ws_m.clone()),
            (spoof1_f.to_string_lossy().into_owned(), spoof1_m.to_string_lossy().into_owned()),
            (spoof2_f.to_string_lossy().into_owned(), spoof2_m.to_string_lossy().into_owned()),
            (rustlib_f.to_string_lossy().into_owned(), rustlib_m.to_string_lossy().into_owned()),
            ("../escape/src/lib.rs".into(), reg_m.clone()),
            (fx.ws_input.to_string_lossy().into_owned(), reg_m.clone()),
            (fx.reg_input.to_string_lossy().into_owned(), ws_m.clone()),
            // Nonexistent file under registry/src must fail closed (no lexical fallback).
            (fx.reg_manifest.join("src/missing.rs").to_string_lossy().into_owned(), reg_m.clone()),
            // Relative input whose manifest is registry/src must not fall back to manifest_dir.
            ("src/lib.rs".into(), reg_m.clone()),
        ];

        #[cfg(unix)]
        {
            let escape_link = fx.cargo_home.join("registry/src/escape_link");
            std::os::unix::fs::symlink(&fx.ws_dir, &escape_link).unwrap();
            // Both existing target and nonexistent target through an escaping symlink MUST fail closed.
            cases.push((escape_link.join("src/lib.rs").to_string_lossy().into_owned(), reg_m.clone()));
            cases.push((escape_link.join("missing.rs").to_string_lossy().into_owned(), reg_m.clone()));
        }

        for (input, manifest) in cases {
            let args = format!("--crate-name dep {input} --crate-type lib --emit=dep-info,metadata,link --out-dir out --cap-lints allow");
            let base = fx.env_of(&[(names::FAST_DEPS_SKIP, "1"), (names::CARGO_MANIFEST_DIR, &manifest)]);
            let d = dress_with(&on_h, &args, true, &base);
            assert!(!d.tags.contains(&FAST_DEPS_SKIP_TAG), "must reject ({input}, {manifest})");
            assert_eq!(d.env.get(names::FAST_DEPS_SKIP), None, "must strip env for ({input}, {manifest})");
        }
    }

    #[test]
    fn release_opt_lto_pgo_and_coverage_are_rejected() {
        let fx = TestFixture::new();
        let on_h = fx.make_handoff(true, &[]);
        let reg_m = fx.reg_manifest.to_string_lossy().into_owned();
        let base = fx.env_of(&[(names::FAST_DEPS_SKIP, "1"), (names::CARGO_MANIFEST_DIR, &reg_m)]);
        for extra in [
            "-C opt-level=1",
            "-C opt-level=2",
            "-C opt-level=3",
            "-C opt-level=s",
            "-C opt-level=z",
            "-O",
            "-C lto",
            "-C lto=thin",
            "-C linker-plugin-lto",
            "-C profile-generate=/tmp/p",
            "-C profile-use=/tmp/p.prof",
            "-C profile-sample-use=/tmp/p.prof",
            "-C instrument-coverage",
        ] {
            let d = dress_with(&on_h, &fx.reg_args(extra), true, &base);
            assert!(!d.tags.contains(&FAST_DEPS_SKIP_TAG), "must reject flag `{extra}`");
            assert_eq!(d.env.get(names::FAST_DEPS_SKIP), None, "must strip env for `{extra}`");
        }

        for (k, v) in [
            ("WHIZZLER_OPT_LEVEL", "2"),
            (names::LTO, "thin"),
            (names::LTO, "local"),
            (names::PGO, "record"),
            (names::PGO, "use"),
            (names::PGO, "auto"),
        ] {
            let e = fx.env_of(&[(names::FAST_DEPS_SKIP, "1"), (names::CARGO_MANIFEST_DIR, &reg_m), (k, v)]);
            let d = dress_with(&on_h, &fx.reg_args(""), true, &e);
            assert!(!d.tags.contains(&FAST_DEPS_SKIP_TAG), "must reject {k}={v}");
            assert_eq!(d.env.get(names::FAST_DEPS_SKIP), None, "must strip env for {k}={v}");
        }

        let lto_auto_h = fx.make_handoff(true, &[(names::LTO, "auto")]);
        let d_lto = dress_with(&lto_auto_h, &fx.reg_args(""), true, &base);
        assert!(!d_lto.tags.contains(&FAST_DEPS_SKIP_TAG));
        assert_eq!(d_lto.env.get(names::FAST_DEPS_SKIP), None);
    }

    #[test]
    fn lint_caps_force_warn_crate_types_host_and_non_plugin_are_rejected() {
        let fx = TestFixture::new();
        let on_h = fx.make_handoff(true, &[]);
        let reg_m = fx.reg_manifest.to_string_lossy().into_owned();
        let reg_i = fx.reg_input.to_string_lossy().into_owned();
        let base = fx.env_of(&[(names::FAST_DEPS_SKIP, "1"), (names::CARGO_MANIFEST_DIR, &reg_m)]);
        for args in [
            format!("--crate-name serde {reg_i} --crate-type lib --emit=dep-info,metadata,link --out-dir out"),
            format!("--crate-name serde {reg_i} --crate-type lib --emit=dep-info,metadata,link --out-dir out --cap-lints warn"),
            fx.reg_args("--force-warn=warnings"),
            fx.reg_args("--force-warn dead_code"),
            fx.reg_args("--force-warn=unused_crate_dependencies"),
            fx.reg_args("--json=unused-externs-silent --force-warn=warnings"),
            format!("--crate-name serde_derive {reg_i} --crate-type proc-macro --emit=dep-info,link --out-dir out --cap-lints allow"),
            format!("--crate-name app {reg_i} --crate-type bin --emit=dep-info,link --out-dir out --cap-lints allow"),
            format!("--crate-name c {reg_i} --crate-type cdylib --emit=dep-info,link --out-dir out --cap-lints allow"),
            format!("--crate-name s {reg_i} --crate-type staticlib --emit=dep-info,link --out-dir out --cap-lints allow"),
            format!("--crate-name d {reg_i} --crate-type dylib --emit=dep-info,link --out-dir out --cap-lints allow"),
            format!("--crate-name serde {reg_i} --crate-type lib --test --emit=dep-info,link --out-dir out --cap-lints allow"),
            format!("--crate-name build_script_build {reg_i} --crate-type bin --emit=dep-info,link --out-dir out --cap-lints allow"),
            format!("--crate-name serde {reg_i} --crate-type lib --emit=dep-info,metadata --out-dir out --cap-lints allow"),
        ] {
            let d = dress_with(&on_h, &args, true, &base);
            assert!(!d.tags.contains(&FAST_DEPS_SKIP_TAG), "must reject `{args}`");
            assert_eq!(d.env.get(names::FAST_DEPS_SKIP), None, "must strip env for `{args}`");
        }

        // Host-side cross unit and non-plugin (LLVM) unit are rejected.
        let cross_h = fx.make_handoff(true, &[("__WHIZZLER_GEN_FOREIGN", "1")]);
        let d_host = dress_with(&cross_h, &fx.reg_args(""), true, &base);
        assert!(!d_host.tags.contains(&FAST_DEPS_SKIP_TAG));
        assert_eq!(d_host.env.get(names::FAST_DEPS_SKIP), None);

        let d_llvm = dress_with(&on_h, &fx.reg_args(""), false, &base);
        assert!(!d_llvm.tags.contains(&FAST_DEPS_SKIP_TAG));
        assert_eq!(d_llvm.env.get(names::FAST_DEPS_SKIP), None);

        // Cargo 1.101+'s silent unused_crate_dependencies tracking pair stays eligible.
        let cargo_1101 = fx.reg_args(
            "--json=diagnostic-rendered-ansi,artifacts,future-incompat,unused-externs-silent --force-warn=unused_crate_dependencies",
        );
        let d_silent = dress_with(&on_h, &cargo_1101, true, &base);
        assert!(d_silent.tags.contains(&FAST_DEPS_SKIP_TAG));
        assert_eq!(d_silent.env.text(names::FAST_DEPS_SKIP), Some("1"));
    }

    #[test]
    fn depot_key_isolates_eligible_registry_dep_and_preserves_workspace_key() {
        let fx = TestFixture::new();
        let reg_m = fx.reg_manifest.to_string_lossy().into_owned();
        let reg_i = fx.reg_input.to_string_lossy().into_owned();
        let ws_m = fx.ws_dir.to_string_lossy().into_owned();
        let ws_i = fx.ws_input.to_string_lossy().into_owned();
        let off_h = fx.make_handoff(false, &[]);
        let on_h = fx.make_handoff(true, &[]);

        // Eligible registry dep gets a distinct depot key via the `fast-deps-skip` tag.
        let reg_line = fx.reg_args("");
        let reg_off = unit_key_for(&off_h, &reg_line, &fx.env_of(&[(names::CARGO_MANIFEST_DIR, &reg_m)]));
        let reg_on = unit_key_for(
            &on_h,
            &reg_line,
            &fx.env_of(&[(names::FAST_DEPS_SKIP, "1"), (names::CARGO_MANIFEST_DIR, &reg_m)]),
        );
        assert_ne!(reg_off, reg_on, "eligible registry dep must isolate depot key");

        // Ineligible workspace crate keeps the exact same depot key regardless of the flag.
        let ws_line = format!("--crate-name app {ws_i} --crate-type lib --emit=dep-info,metadata,link --out-dir out");
        let ws_off = unit_key_for(&off_h, &ws_line, &fx.env_of(&[(names::CARGO_MANIFEST_DIR, &ws_m)]));
        let ws_on = unit_key_for(
            &on_h,
            &ws_line,
            &fx.env_of(&[(names::FAST_DEPS_SKIP, "1"), (names::CARGO_MANIFEST_DIR, &ws_m)]),
        );
        assert_eq!(ws_off, ws_on, "workspace crate depot key must stay unchanged");

        // Ineligible proc-macro in registry also keeps the exact same depot key.
        let pm_line = format!("--crate-name serde_derive {reg_i} --crate-type proc-macro --emit=dep-info,link --out-dir out --cap-lints allow");
        let pm_off = unit_key_for(&off_h, &pm_line, &fx.env_of(&[(names::CARGO_MANIFEST_DIR, &reg_m)]));
        let pm_on = unit_key_for(
            &on_h,
            &pm_line,
            &fx.env_of(&[(names::FAST_DEPS_SKIP, "1"), (names::CARGO_MANIFEST_DIR, &reg_m)]),
        );
        assert_eq!(pm_off, pm_on, "proc-macro depot key must stay unchanged");
    }
}
