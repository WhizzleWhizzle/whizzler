use super::*;

#[test]
fn cold_builds_drop_incremental_unless_kept_or_chosen() {
    let none = ConductorEnv::seeded_with([]);
    assert!(cold_drops_incremental(true, false, &none, false));
    assert!(!cold_drops_incremental(false, false, &none, false), "warm builds keep Cargo's choice");
    assert!(!cold_drops_incremental(true, true, &none, false), "WHIZZLER_COLD_INCREMENTAL keeps it");
    assert!(!cold_drops_incremental(true, false, &none, true), "build.incremental in a config is honoured");
    for name in [names::CARGO_INCREMENTAL, names::CARGO_BUILD_INCREMENTAL] {
        let chosen = ConductorEnv::seeded_with([(OsString::from(name), OsString::from("1"))]);
        assert!(!cold_drops_incremental(true, false, &chosen, false), "{name} is honoured");
    }
}

#[test]
fn git_optional_locks_defaults_to_zero_without_overriding_user() {
    let mut unset = ConductorEnv::seeded_with([]);
    ensure_git_optional_locks(&mut unset);
    assert_eq!(unset.text("GIT_OPTIONAL_LOCKS"), Some("0"));

    let mut user_one = ConductorEnv::seeded_with([(OsString::from("GIT_OPTIONAL_LOCKS"), OsString::from("1"))]);
    ensure_git_optional_locks(&mut user_one);
    assert_eq!(user_one.text("GIT_OPTIONAL_LOCKS"), Some("1"));

    let mut user_empty = ConductorEnv::seeded_with([(OsString::from("GIT_OPTIONAL_LOCKS"), OsString::from(""))]);
    ensure_git_optional_locks(&mut user_empty);
    assert_eq!(user_empty.get("GIT_OPTIONAL_LOCKS"), Some(std::ffi::OsStr::new("")));
}

#[test]
fn listing_stderr_excerpt_prioritizes_errors_over_warnings() {
    assert_eq!(whizzler_depot::listing_stderr_excerpt(b"\n   \n\t"), None);
    let warnings_then_error = format!(
        "{}\n[wz error] second line\n",
        "warning: package.homepage is redundant with package.repository\n".repeat(10),
    );
    assert_eq!(
        whizzler_depot::listing_stderr_excerpt(warnings_then_error.as_bytes()),
        Some("[wz error] second line".to_string())
    );
    assert_eq!(
        whizzler_depot::listing_stderr_excerpt(b"warning: one\nerror: boom\n"),
        Some("error: boom".to_string())
    );
    assert_eq!(
        whizzler_depot::listing_stderr_excerpt(b"warning: one\nerror[E0001]: bad\n"),
        Some("error[E0001]: bad".to_string())
    );
    let long = "x".repeat(400);
    let excerpt = whizzler_depot::listing_stderr_excerpt(long.as_bytes()).expect("non-empty excerpt");
    assert_eq!(excerpt.chars().count(), 240);
}

#[test]
fn shelf_is_cold_distinguishes_cast_restores_from_warm_cargo_state() {
    let root = std::env::temp_dir().join(format!("wz-shelf-cold-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);

    let cases: &[(&str, &[&str], &[&str], bool)] = &[
        ("missing", &[], &[], true),
        ("empty", &[""], &[], true),
        ("cast", &["debug/build/ripgrep/hash/out"], &["debug/build/ripgrep/hash/out/rg-hash", "debug/.whizzler-cast-head"], true),
        ("dot-fingerprint", &["debug/.fingerprint"], &[], false),
        ("incremental", &["debug/incremental"], &[], false),
        ("per-unit-fingerprint", &["debug/build/ripgrep/hash/fingerprint"], &[], false),
    ];

    for &(label, dirs, files, expect_cold) in cases {
        let yard = root.join(label);
        for rel in dirs {
            let target = if rel.is_empty() { yard.clone() } else { yard.join(rel) };
            std::fs::create_dir_all(&target).expect(label);
        }
        for rel in files {
            std::fs::write(yard.join(rel), b"x").expect(label);
        }
        assert_eq!(shelf_is_cold(&yard, &yard.join("debug")), expect_cold, "case {label}");
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn macro_opt_for_profile_isolates_debug_and_release_setup_prints() {
    assert_eq!(macro_opt_for_profile(false), "0");
    assert_eq!(macro_opt_for_profile(true), "1");
    let env = ConductorEnv::default();
    let dev = setup_print(&SetupFacts {
        engine_id: "whizzler-v2:aa",
        landing_pads: false,
        landing_pads_msvc: false,
        foreign: false,
        macro_epoch: Some(MACRO_EPOCH),
        macro_opt: Some(macro_opt_for_profile(false)),
        tier: Some("dev"),
        relocate: true,
        env: &env,
    });
    let rel = setup_print(&SetupFacts {
        engine_id: "whizzler-v2:aa",
        landing_pads: false,
        landing_pads_msvc: false,
        foreign: false,
        macro_epoch: Some(MACRO_EPOCH),
        macro_opt: Some(macro_opt_for_profile(true)),
        tier: Some("dev"),
        relocate: true,
        env: &env,
    });
    assert_ne!(dev, rel, "setup_print must isolate macro_opt=0 from macro_opt=1");
}

#[cfg(unix)]
#[test]
fn apply_native_alias_path_prepends_and_dedups_without_touching_disk() {
    let base = crate::chores::burrow::scratch_den("early-alias-path");
    let home = base.join("home");
    let self_exe = base.join("whizzler");
    std::fs::write(&self_exe, b"").unwrap();
    let depot = Depot::at(base.join("depot"));
    let ctx = Ctx {
        cwd: base.clone(),
        home: home.clone(),
        self_exe: self_exe.clone(),
        toolchain_arg: None,
        knobs: crate::envplan::knobs::Knobs::default(),
        voice: crate::voice::Voice::for_stderr(),
    };
    let expected = crate::nativecc::alias::shim_den_path(&home, &self_exe);
    let initial = std::env::join_paths([PathBuf::from("/usr/bin"), expected.clone(), PathBuf::from("/bin")]).unwrap();
    let mut env = ConductorEnv::seeded_with([(OsString::from(names::PATH), initial)]);
    apply_native_alias_path(&mut env, &ctx, Some(&depot), None);
    let dirs: Vec<PathBuf> = std::env::split_paths(env.get(names::PATH).unwrap()).collect();
    assert_eq!(dirs, vec![expected.clone(), PathBuf::from("/usr/bin"), PathBuf::from("/bin")]);
    assert!(!expected.exists(), "early alias PATH shaping must not create alias dirs on disk");

    // No-op without a depot or when cc_off is enabled.
    let mut no_depot = ConductorEnv::seeded_with([(OsString::from(names::PATH), OsString::from("/usr/bin"))]);
    apply_native_alias_path(&mut no_depot, &ctx, None, None);
    assert_eq!(no_depot.text(names::PATH), Some("/usr/bin"));
    let off_ctx = Ctx { knobs: crate::envplan::knobs::Knobs { cc_off: true, ..crate::envplan::knobs::Knobs::default() }, ..ctx };
    apply_native_alias_path(&mut no_depot, &off_ctx, Some(&depot), None);
    assert_eq!(no_depot.text(names::PATH), Some("/usr/bin"));

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn resolve_subcommand_fast_paths_builtins_and_shorthands() {
    let env = ConductorEnv::seeded_with([]);
    let cwd = Path::new("/nonexistent-wz-alias-dir");
    for (input, want) in [
        ("build", "build"),
        ("b", "build"),
        ("check", "check"),
        ("c", "check"),
        ("test", "test"),
        ("t", "test"),
        ("run", "run"),
        ("r", "run"),
        ("bench", "bench"),
        ("clippy", "clippy"),
        ("doc", "doc"),
        ("d", "doc"),
        ("rustc", "rustc"),
        ("rustdoc", "rustdoc"),
        ("install", "install"),
        ("fix", "fix"),
        ("package", "package"),
        ("publish", "publish"),
        ("remove", "remove"),
        ("rm", "remove"),
    ] {
        let got = resolve_subcommand(OsStr::new(input), &[OsString::from("--release")], cwd, &env);
        assert_eq!(got.subcommand, want, "input={input}");
        assert_eq!(got.args, [OsString::from("--release")]);
    }

    // Custom alias still delegates to `untangle_alias` and reads `CARGO_ALIAS_*`.
    let alias_env = ConductorEnv::seeded_with([(OsString::from("CARGO_ALIAS_FASTBUILD"), OsString::from("build --release"))]);
    let got = resolve_subcommand(OsStr::new("fastbuild"), &[OsString::from("-p"), OsString::from("app")], cwd, &alias_env);
    assert_eq!(got.subcommand, "build");
    assert_eq!(got.args, [OsString::from("--release"), OsString::from("-p"), OsString::from("app")]);
}

#[test]
fn hot_state_top_level_shape_handles_nesting_duplicates_and_escapes() {
    let sample = br#"{"cargo_words":["build"],"env_seen":[["FAKE","\"shape\":\"wrong\""]],"nested":{"shape":"inner"},"shape":"abc123","sources":[]}"#;
    assert_eq!(hot_state_top_level_shape(sample), Some("abc123"));
    let dup = br#"{"shape":"first","other":[1,2,{"x":"a}b"}],"shape":"second"}"#;
    assert_eq!(hot_state_top_level_shape(dup), Some("second"));
    assert_eq!(hot_state_top_level_shape(br#"{"shape":"a\"b"}"#), None);
    assert_eq!(hot_state_top_level_shape(br#"{"other":1}"#), None);
    assert_eq!(hot_state_top_level_shape(br#"{"shape":"#), None);

    // `maybe_adopt_restored_hot_shape` skips calling `shape_fn` when `hot-state.json` is absent
    // and skips rewriting when `"shape"` already matches.
    let base = crate::chores::burrow::scratch_den("adopt-hot-shape");
    let shelf = base.join("debug");
    let delta_dir = shelf.join(wz_runtime::conductor::driver_contract::DELTA_DIR_NAME);
    let mut called = false;
    maybe_adopt_restored_hot_shape(&shelf, None, || {
        called = true;
        Some("abc123".into())
    });
    assert!(!called, "shape_fn must not run when hot-state.json is absent");

    // When `restored_shape` is supplied by `CastTry::Restored`, matching shape skips disk reads.
    maybe_adopt_restored_hot_shape(&shelf, Some("abc123"), || Some("abc123".into()));
    assert!(!delta_dir.exists(), "matching restored_shape must not touch disk");

    let state = crate::hotedit::state::HotState {
        shape: "abc123".into(),
        cwd: base.clone(),
        cargo_words: vec!["build".into()],
        sources: Vec::new(),
        pinned: Vec::new(),
        gears: Vec::new(),
        open_packages: Vec::new(),
        open_scripts: Vec::new(),
        env_seen: Vec::new(),
    };
    std::fs::create_dir_all(&delta_dir).unwrap();
    state.write(&delta_dir).unwrap();
    let state_path = crate::hotedit::state::hot_state_file(&delta_dir);
    let before = std::fs::read(&state_path).unwrap();
    maybe_adopt_restored_hot_shape(&shelf, None, || Some("abc123".into()));
    assert_eq!(std::fs::read(&state_path).unwrap(), before);
    maybe_adopt_restored_hot_shape(&shelf, Some("abc123"), || Some("abc123".into()));
    assert_eq!(std::fs::read(&state_path).unwrap(), before);
    maybe_adopt_restored_hot_shape(&shelf, Some("abc123"), || Some("def456".into()));
    assert_eq!(crate::hotedit::state::HotState::read(&delta_dir).unwrap().shape, "def456");
    maybe_adopt_restored_hot_shape(&shelf, None, || Some("ghi789".into()));
    assert_eq!(crate::hotedit::state::HotState::read(&delta_dir).unwrap().shape, "ghi789");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn profile_chooses_incremental_with_manifest_reuses_parsed_document() {
    let base = crate::chores::burrow::scratch_den("reuse-manifest-inc");
    let manifest_path = base.join("Cargo.toml");
    std::fs::write(&manifest_path, "[package]\nname = \"p\"\n[profile.release]\nlto = true\n").unwrap();
    let mut parsed = load_root_manifest(Some(&base));
    let mut loaded = true;
    // Mutate Cargo.toml after initial parse: reusing `parsed` must not re-read disk.
    std::fs::write(&manifest_path, "[package]\nname = \"p\"\n[profile.dev]\nincremental = true\n").unwrap();
    let env = ConductorEnv::default();
    let layers = ConfigLayers::gather(&base.join("nonexistent-dir"), None, &[]);
    assert!(!profile_chooses_incremental_with_manifest(
        &env,
        Some(&base),
        &mut parsed,
        &mut loaded,
        &layers,
        "dev",
    ));

    // When the pre-parsed manifest itself specifies `[profile.dev].incremental`, return true directly.
    let mut parsed_inc = "[package]\nname = \"p\"\n[profile.dev]\nincremental = true\n"
        .parse::<toml_edit::DocumentMut>()
        .ok();
    assert!(profile_chooses_incremental_with_manifest(
        &env,
        Some(&base),
        &mut parsed_inc,
        &mut loaded,
        &layers,
        "test",
    ));
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn cached_cargo_facts_memoizes_queries_within_one_build() {
    let base = crate::chores::burrow::scratch_den("cached-facts");
    let project = base.join("p");
    std::fs::create_dir_all(project.join(".cargo")).unwrap();
    std::fs::write(project.join("Cargo.toml"), "[package]\nname = \"p\"\n").unwrap();
    let env = ConductorEnv::seeded_with([(OsString::from("CARGO_HOME"), base.join("home").into_os_string())]);
    let raw = cargo_facts::ProjectFacts::new(&env, Some(project.clone()));
    let cached = CachedCargoFacts::new(&raw);
    use whizzler_depot::CargoFacts;
    assert!(!cached.config_moves_yard(&project));
    // Mutate config on disk after caching: cached wrapper returns the memoized answer.
    std::fs::write(project.join(".cargo/config.toml"), "[build]\ntarget-dir = \"other\"\n").unwrap();
    assert!(!cached.config_moves_yard(&project));
    let canon = std::fs::canonicalize(&project).unwrap();
    assert_eq!(cached.tree_top(&project), Some(canon.clone()));
    assert_eq!(cached.tree_top(&project), Some(canon));
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn cast_request_config_overrides_guards_lexical_cwd_and_windows_verbatim_paths() {
    let base = crate::chores::burrow::scratch_den("cast-req-overrides");
    let dot_cargo = base.join(".cargo");
    std::fs::create_dir_all(&dot_cargo).unwrap();
    let cfg_path = dot_cargo.join("config.toml");
    let raw_cfg = b"[build]\njobs = 2\r\n";
    std::fs::write(&cfg_path, raw_cfg).unwrap();
    let canon = crate::toolfacts::cargo_layout::canonical_clean(&base);
    let discovered = crate::toolfacts::cargo_layout::DiscoveredConfigs::gather(&canon, None);

    // Before `parsed_docs()` populates the OnceCell, `raw_config_contents()` returns `None` (no extra IO).
    let (cast_cfg_unloaded, cast_contents_unloaded, _) =
        cast_request_config_overrides(&canon, Some(&discovered));
    assert!(cast_contents_unloaded.is_none());
    if !cfg!(windows) {
        assert!(cast_cfg_unloaded.is_some());
    }

    // Once loaded, matching canonical cwd reuses exact raw bytes off Windows.
    // Ancestor dirs above `temp_dir()` (e.g. `%USERPROFILE%\.cargo\config.toml`) may also exist.
    assert!(!discovered.parsed_docs().is_empty());
    let (cast_cfg, cast_contents, cast_cwd) = cast_request_config_overrides(&canon, Some(&discovered));
    if cfg!(windows) {
        assert!(cast_cfg.is_none(), "Windows must not pass stripped paths into CastRequest::cargo_config_paths");
        assert!(cast_contents.is_none(), "Windows must not pass stripped paths into CastRequest::cargo_config_contents");
        assert!(cast_cwd.is_none(), "Windows must not pass stripped paths into CastRequest::canonical_cwd");
    } else {
        assert!(cast_cfg.is_some());
        let expected_cfg = canon.join(".cargo").join("config.toml");
        let contents = cast_contents.expect("loaded Parsed config provides raw bytes");
        assert_eq!(contents.first(), Some(&(expected_cfg, raw_cfg.to_vec())));
        assert_eq!(cast_cwd.as_deref(), Some(canon.as_path()));
    }

    // Invalid TOML forces fallback (`raw_config_contents() == None`).
    std::fs::write(&cfg_path, b"not valid toml {{{").unwrap();
    let bad_discovered = crate::toolfacts::cargo_layout::DiscoveredConfigs::gather(&canon, None);
    let _ = bad_discovered.parsed_docs();
    assert!(bad_discovered.raw_config_contents().is_none());

    // Lexical cwd differing from canonical cwd must not reuse `discovered.all_files` or raw bytes.
    let non_canon = base.join("other");
    let (cast_cfg2, cast_contents2, _) = cast_request_config_overrides(&non_canon, Some(&discovered));
    assert!(cast_cfg2.is_none());
    assert!(cast_contents2.is_none());
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn cast_env_unchanged_ignores_internal_handoff_markers_only() {
    let pairs = |items: &[(&str, &str)]| -> Vec<(OsString, OsString)> {
        items.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))).collect()
    };
    let base = pairs(&[("PATH", "/wz:/usr/bin"), ("CC", "cc"), ("RUSTFLAGS", "-Copt-level=3")]);
    let with_internal = pairs(&[
        ("RUSTFLAGS", "-Copt-level=3"),
        (names::TREE_FRESH, "1"),
        (names::CPU_ZTHREADS, "1"),
        (names::SESSION, "/tmp/session/events"),
        (names::SLOT_COUNT, "10"),
        (names::NATIVE_WRAPPERS, "/wz"),
        (names::ROLE_CC, "1"),
        (names::CC_OBJDIR, "/depot"),
        ("PATH", "/wz:/usr/bin"),
        ("CC", "cc"),
    ]);
    assert!(cast_env_unchanged(&base, &with_internal));

    for changed in [
        pairs(&[("PATH", "/usr/bin"), ("CC", "cc"), ("RUSTFLAGS", "-Copt-level=3")]),
        pairs(&[("PATH", "/wz:/usr/bin"), ("CC", "clang"), ("RUSTFLAGS", "-Copt-level=3")]),
        pairs(&[
            ("PATH", "/wz:/usr/bin"),
            ("CC", "cc"),
            ("RUSTFLAGS", "-Copt-level=3"),
            ("CCACHE_NODIRECT", "1"),
        ]),
        pairs(&[
            ("PATH", "/wz:/usr/bin"),
            ("CC", "cc"),
            ("RUSTFLAGS", "-Copt-level=3"),
            (names::TIMINGS_LOG, "/tmp/clock.tsv"),
        ]),
        pairs(&[
            ("PATH", "/wz:/usr/bin"),
            ("CC", "cc"),
            ("RUSTFLAGS", "-Copt-level=3"),
            (names::CARGO_INCREMENTAL, "0"),
        ]),
    ] {
        assert!(!cast_env_unchanged(&base, &changed), "expected change detected for {changed:?}");
    }
}

#[test]
fn has_git_ancestor_detects_git_dir_and_gitfile_and_skips_non_git() {
    let base = crate::chores::burrow::scratch_den("git-ancestor");
    let plain = base.join("plain/sub");
    std::fs::create_dir_all(&plain).unwrap();
    assert!(!has_git_ancestor(&plain), "scratch dir under /tmp must not have .git");

    let repo = base.join("repo/nested/pkg");
    std::fs::create_dir_all(base.join("repo/.git")).unwrap();
    std::fs::create_dir_all(&repo).unwrap();
    assert!(has_git_ancestor(&repo));

    let wt = base.join("wt/sub");
    std::fs::create_dir_all(&wt).unwrap();
    std::fs::write(base.join("wt/.git"), b"gitdir: ../repo/.git/worktrees/wt\n").unwrap();
    assert!(has_git_ancestor(&wt));

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn plugin_blake3_hex_reuses_x86_engine_id_or_engine_memo() {
    let base = crate::chores::burrow::scratch_den("plugin-b3");
    let home = base.join("home");
    let plugin = base.join("libplugin.dylib");
    std::fs::write(&plugin, b"fake plugin binary").unwrap();
    let expected = wz_runtime::hash::blake3_hex(b"fake plugin binary");

    // Fast path: x86-64 `whizzler-v2:blake3-<hex>` extracts directly without reading disk.
    let fake_hex = "a".repeat(64);
    assert_eq!(
        plugin_blake3_hex(Path::new("/nonexistent"), &format!("whizzler-v2:blake3-{fake_hex}"), &home),
        Some(fake_hex),
    );

    // Fallback when memo is absent hashes once and matches BLAKE3 of file bytes.
    assert_eq!(plugin_blake3_hex(&plugin, "whizzler-v2:0000", &home), Some(expected));

    // Settled memo v3 hit returns the memoized BLAKE3 without re-hashing the file.
    let canonical = std::fs::canonicalize(&plugin).unwrap();
    let meta = std::fs::metadata(&canonical).unwrap();
    #[cfg(unix)]
    let (dev, ino, mod_ns, chg_ns) = {
        use std::os::unix::fs::MetadataExt;
        (
            meta.dev(),
            meta.ino(),
            i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec()),
            i128::from(meta.ctime()) * 1_000_000_000 + i128::from(meta.ctime_nsec()),
        )
    };
    #[cfg(not(unix))]
    let (dev, ino, mod_ns, chg_ns) = (0u64, 0u64, 0i128, 0i128);
    let sentinel = "b".repeat(64);
    let mut sha = wz_runtime::conductor::sha256::Sha256::new();
    sha.update(canonical.as_os_str().as_encoded_bytes());
    let slot = home.join("cache/engine-memo").join(format!("{}.memo", &sha.hex()[..32]));
    let algo = if cfg!(target_arch = "x86_64") { "blake3" } else { "sha256" };
    let esc_path = memo_escape_path(&canonical);
    let body = format!(
        "wz-engine-memo 3\nalgo {algo}\npath {esc_path}\ndev {dev}\nino {ino}\nlen {}\nmod_ns {mod_ns}\nchg_ns {chg_ns}\ndigest {}\nblake3 {sentinel}\ndriver -\n",
        meta.len(),
        "0".repeat(64),
    );
    whizzler_depot::swap_in_owner_note(&slot, body.as_bytes()).unwrap();
    #[cfg(unix)]
    {
        assert_eq!(plugin_blake3_hex(&plugin, "whizzler-v2:0000", &home), Some(sentinel));
        // Mismatched path or algo must reject the memo and fall back to hashing the file.
        let bad_path = body.replace(&format!("path {esc_path}\n"), "path /wrong/plugin.dylib\n");
        whizzler_depot::swap_in_owner_note(&slot, bad_path.as_bytes()).unwrap();
        assert_eq!(
            plugin_blake3_hex(&plugin, "whizzler-v2:0000", &home),
            Some(wz_runtime::hash::blake3_hex(b"fake plugin binary")),
        );
        let bad_algo = body.replace(&format!("algo {algo}\n"), "algo md5\n");
        whizzler_depot::swap_in_owner_note(&slot, bad_algo.as_bytes()).unwrap();
        assert_eq!(
            plugin_blake3_hex(&plugin, "whizzler-v2:0000", &home),
            Some(wz_runtime::hash::blake3_hex(b"fake plugin binary")),
        );
    }

    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(target_os = "macos")]
#[test]
fn macos_linker_cache_reuses_valid_entry_and_respects_custom_cc() {
    use std::os::unix::fs::PermissionsExt;

    let base = crate::chores::burrow::scratch_den("macos-linker-cache");
    let home = base.join("home");
    let fake_bin = base.join("bin");
    std::fs::create_dir_all(&fake_bin).unwrap();
    let fake_clang = base.join("clang");
    std::fs::write(&fake_clang, b"#!/bin/sh\nexit 0\n").unwrap();
    std::fs::set_permissions(&fake_clang, std::fs::Permissions::from_mode(0o755)).unwrap();

    // Custom `cc` ahead of `/usr/bin/cc` on PATH must not be bypassed.
    let custom_cc = fake_bin.join("cc");
    std::fs::write(&custom_cc, b"#!/bin/sh\nexit 0\n").unwrap();
    std::fs::set_permissions(&custom_cc, std::fs::Permissions::from_mode(0o755)).unwrap();
    let custom_env = ConductorEnv::seeded_with([(
        OsString::from(names::PATH),
        OsString::from(format!("{}:/usr/bin:/bin", fake_bin.display())),
    )]);
    assert_eq!(resolve_macos_linker_cached(&home, &custom_env, Path::new("/nonexistent/whizzler")), None);

    // Pre-populated `xcode-clang.v1` with matching key returns cached clang without spawning xcrun.
    let std_env = ConductorEnv::seeded_with([
        (OsString::from(names::PATH), OsString::from("/usr/bin:/bin")),
        (OsString::from(names::DEVELOPER_DIR), OsString::from("/fake/dev/dir")),
    ]);
    let key = xcode_clang_cache_key(
        &std_env,
        Path::new("/var/db/xcode_select_link"),
        Path::new("/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang"),
    )
    .unwrap();
    let cache_path = home.join("cache/xcode-clang.v1");
    whizzler_depot::mint_owner_dirs(cache_path.parent().unwrap()).unwrap();
    whizzler_depot::swap_in_owner_note(&cache_path, format!("{key}\n{}\n", fake_clang.display()).as_bytes()).unwrap();
    assert_eq!(
        resolve_macos_linker_cached(&home, &std_env, Path::new("/nonexistent/whizzler")),
        Some(fake_clang),
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[cfg(target_os = "macos")]
#[test]
fn macos_ld_cache_reuses_valid_entry_and_respects_guards() {
    use std::os::unix::fs::PermissionsExt;

    let base = crate::chores::burrow::scratch_den("macos-ld-cache");
    let home = base.join("home");
    let fake_bin = base.join("bin");
    std::fs::create_dir_all(&fake_bin).unwrap();
    let fake_ld = base.join("ld");
    std::fs::write(&fake_ld, b"#!/bin/sh\nexit 0\n").unwrap();
    std::fs::set_permissions(&fake_ld, std::fs::Permissions::from_mode(0o755)).unwrap();

    // Custom `cc` ahead of `/usr/bin/cc` on PATH must not be bypassed.
    let custom_cc = fake_bin.join("cc");
    std::fs::write(&custom_cc, b"#!/bin/sh\nexit 0\n").unwrap();
    std::fs::set_permissions(&custom_cc, std::fs::Permissions::from_mode(0o755)).unwrap();
    let custom_env = ConductorEnv::seeded_with([(
        OsString::from(names::PATH),
        OsString::from(format!("{}:/usr/bin:/bin", fake_bin.display())),
    )]);
    assert_eq!(resolve_macos_ld_cached(&home, &custom_env, Path::new("/nonexistent/whizzler")), None);

    // TOOLCHAINS set disables cached ld resolution.
    let tc_env = ConductorEnv::seeded_with([
        (OsString::from(names::PATH), OsString::from("/usr/bin:/bin")),
        (OsString::from("TOOLCHAINS"), OsString::from("swift")),
    ]);
    assert_eq!(xcode_ld_cache_key(&tc_env, Path::new("/var/db/xcode_select_link"), &fake_ld), None);
    assert_eq!(resolve_macos_ld_cached(&home, &tc_env, Path::new("/nonexistent/whizzler")), None);

    // Pre-populated `xcode-ld.v1` with matching key returns cached ld without spawning xcrun.
    let std_env = ConductorEnv::seeded_with([
        (OsString::from(names::PATH), OsString::from("/usr/bin:/bin")),
        (OsString::from(names::DEVELOPER_DIR), OsString::from("/fake/dev/dir")),
    ]);
    let ld_key = xcode_ld_cache_key(
        &std_env,
        Path::new("/var/db/xcode_select_link"),
        Path::new("/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/ld"),
    )
    .unwrap();
    let ld_cache = home.join("cache/xcode-ld.v1");
    whizzler_depot::mint_owner_dirs(ld_cache.parent().unwrap()).unwrap();
    whizzler_depot::swap_in_owner_note(&ld_cache, format!("{ld_key}\n{}\n", fake_ld.display()).as_bytes()).unwrap();
    assert_eq!(
        resolve_macos_ld_cached(&home, &std_env, Path::new("/nonexistent/whizzler")),
        Some(fake_ld.clone()),
    );

    // Real host resolution populates `xcode-ld.v1` when `WHIZZLER_REPROBE=1`.
    let host_home = base.join("host-home");
    let host_env = ConductorEnv::seeded_with([
        (OsString::from(names::PATH), OsString::from("/usr/bin:/bin")),
        (OsString::from(names::REPROBE), OsString::from("1")),
    ]);
    if let Some(host_ld) = resolve_macos_ld_cached(&host_home, &host_env, Path::new("/nonexistent/whizzler")) {
        assert!(is_executable_file(&host_ld));
        assert!(host_home.join("cache/xcode-ld.v1").is_file());
    }

    let _ = std::fs::remove_dir_all(&base);
}
