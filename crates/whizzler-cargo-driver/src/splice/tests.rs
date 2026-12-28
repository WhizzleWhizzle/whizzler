//! The patch-linker's snapshot, warm-copy and fail-closed paths, with a stand-in
//! real linker (a shell script that writes the output and counts its runs).

use super::*;

#[cfg(unix)]
mod linked {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    struct Bench {
        root: PathBuf,
        linker: PathBuf,
        object: PathBuf,
        rlib: PathBuf,
        output: PathBuf,
    }

    impl Bench {
        fn new(tag: &str) -> Bench {
            let root = std::env::temp_dir().join(format!("wzsplice-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            let deps = root.join("debug").join("deps");
            std::fs::create_dir_all(&deps).unwrap();
            let linker = root.join("fake-cc");
            let script = format!(
                "#!/bin/sh\nwhile [ $# -gt 0 ]; do if [ \"$1\" = -o ]; then shift; out=\"$1\"; fi; shift; done\n\
                 echo linked >> '{runs}'\nprintf 'image-%s' \"$(wc -l < '{runs}' | tr -d ' ')\" > \"$out\"\n",
                runs = root.join("runs").display()
            );
            std::fs::write(&linker, script).unwrap();
            std::fs::set_permissions(&linker, std::fs::Permissions::from_mode(0o755)).unwrap();
            let object = deps.join("app-1.app.0001.rcgu.o");
            std::fs::write(&object, b"object v1").unwrap();
            let rlib = deps.join("libgear-1.rlib");
            std::fs::write(&rlib, b"rlib v1").unwrap();
            Bench { output: deps.join("app-1"), root, linker, object, rlib }
        }

        fn words(&self) -> Vec<String> {
            vec!["-o".into(), self.output.display().to_string(), self.object.display().to_string(), self.rlib.display().to_string()]
        }

        fn link(&self) -> RunCode {
            let words = self.words();
            let raw: Vec<OsString> = words.iter().map(OsString::from).collect();
            let line = read_link_line(words, false);
            splice_link(&Voice::for_stderr(), &self.linker, &raw, &line, &self.output)
        }

        fn runs(&self) -> usize {
            std::fs::read_to_string(self.root.join("runs")).map(|t| t.lines().count()).unwrap_or(0)
        }
    }

    impl Drop for Bench {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn splice_cold_link_keeps_a_snapshot_and_unchanged_inputs_copy_it() {
        let bench = Bench::new("warm");
        assert_eq!(bench.link(), RunCode::OK);
        assert_eq!(bench.runs(), 1);
        let dir = ImageDir::of(&bench.output);
        assert_eq!(std::fs::read(&dir.snap).unwrap(), b"image-1");
        let links = ImageLinks::read(&dir).expect("manifest kept with the snapshot");
        assert_eq!(links.rlibs.len(), 1);
        assert!(image::SpliceTicket::read_all(&shelf_of(&bench.output).join(".whizzler-delta")).iter().any(|b| b.output == bench.output));

        std::fs::write(&bench.output, b"damaged by someone").unwrap();
        assert_eq!(bench.link(), RunCode::OK);
        assert_eq!(bench.runs(), 1, "nothing changed: the snapshot is published, the linker does not run");
        assert_eq!(std::fs::read(&bench.output).unwrap(), b"image-1");

        std::fs::write(&bench.object, b"object v2").unwrap();
        assert_eq!(bench.link(), RunCode::OK);
        assert_eq!(bench.runs(), 2, "a changed object with no live delta is a real link");
        assert_eq!(std::fs::read(&dir.snap).unwrap(), b"image-2");
        assert!(!dir.has_strayed(), "the snapshot is the executable as linked");
    }

    #[test]
    fn splice_fails_closed_when_a_stale_rlib_would_be_linked() {
        let bench = Bench::new("closed");
        assert_eq!(bench.link(), RunCode::OK);
        let delta = image::delta_sidecars(&bench.rlib);
        std::fs::create_dir_all(delta.object.parent().unwrap()).unwrap();
        std::fs::write(&delta.object, b"delta").unwrap();
        std::fs::write(&delta.roots, "_gear_main\n").unwrap();
        std::fs::write(image::sidecar(&bench.rlib, "whizzler-abi"), b"abi").unwrap();
        // The executable's own code changed too and the patcher cannot take it (not an
        // object file here), so only a real link would do.
        std::fs::write(&bench.object, b"object v2").unwrap();
        assert_eq!(bench.link(), RunCode::DELTA_FAIL_CLOSED);
        assert_eq!(bench.runs(), 1, "the real linker never sees the stale rlib");
        assert!(!bench.rlib.exists(), "the stale rlib is deleted so Cargo rebuilds it");
        assert!(!delta.object.exists() && !image::sidecar(&bench.rlib, "whizzler-abi").exists());
    }

    #[test]
    fn splice_fail_closed_lists_the_dropped_rlibs_for_the_front_end() {
        let bench = Bench::new("dropped");
        let layout = RunDirLayout::under(&bench.root.join("session"));
        std::fs::create_dir_all(&layout.dir).unwrap();
        let stale = vec![(bench.rlib.clone(), PathBuf::new(), vec![])];
        let code = refuse_patch_link_into(&Voice::for_stderr(), &bench.output, &stale, "test", Some(&layout));
        assert_eq!(code, RunCode::DELTA_FAIL_CLOSED);
        assert_eq!(code.0, 86);
        assert_eq!(std::fs::read_to_string(&layout.delta_dropped).unwrap(), format!("{}\n", bench.rlib.display()));
        assert!(!bench.rlib.exists());
    }
}

#[test]
fn splice_patches_reworked_objects_only_when_the_object_set_is_the_same() {
    let pairs = |list: &[(&str, &str)]| list.iter().map(|(k, s)| (k.to_string(), s.to_string())).collect::<Vec<_>>();
    let now = InputsNow {
        statics: String::new(),
        objects: pairs(&[("a.o", "1"), ("b.o", "2b"), ("c.o", "3")]),
        object_paths: [("a.o", "/t/a.o"), ("b.o", "/t/b.o"), ("c.o", "/t/c.o")].iter().map(|(k, p)| (k.to_string(), PathBuf::from(p))).collect(),
        rlibs: Vec::new(),
        deltas: Vec::new(),
    };
    // After a fast patch, Cargo recompiles the executable: its own changed objects are
    // patch input (§2.5 step 3), so the stale rlib with a live delta is never linked.
    assert_eq!(now.reworked_objects(&pairs(&[("a.o", "1"), ("b.o", "2"), ("c.o", "3")])), Some(vec![PathBuf::from("/t/b.o")]));
    assert_eq!(now.reworked_objects(&pairs(&[("a.o", "1"), ("b.o", "2b"), ("c.o", "3")])), Some(Vec::new()));
    assert_eq!(now.reworked_objects(&pairs(&[("a.o", "1"), ("b.o", "2")])), None, "an added object is a real link");
    assert_eq!(now.reworked_objects(&pairs(&[("a.o", "1"), ("b.o", "2"), ("d.o", "3")])), None, "a renamed object is a real link");
}

#[test]
fn splice_redirect_covers_only_plain_dev_executables_on_splice_hosts() {
    let base = || UnitShape { target: "aarch64-apple-darwin", host: "aarch64-apple-darwin", dev_exe: true, user_linker: false, opt: false, stripped: false };
    let refused = |shape: UnitShape<'_>| redirect_for(&shape).is_none();
    assert!(refused(UnitShape { dev_exe: false, ..base() }));
    assert!(refused(UnitShape { user_linker: true, ..base() }));
    assert!(refused(UnitShape { opt: true, ..base() }));
    assert!(refused(UnitShape { stripped: true, ..base() }));
    assert!(refused(UnitShape { target: "x86_64-apple-darwin", ..base() }));
    assert!(refused(UnitShape { target: "x86_64-apple-darwin", host: "x86_64-apple-darwin", ..base() }));
    assert!(refused(UnitShape { target: "x86_64-pc-windows-gnu", host: "x86_64-pc-windows-gnu", ..base() }));
    for host in [
        "aarch64-apple-darwin",
        "x86_64-pc-windows-msvc",
        "aarch64-pc-windows-msvc",
        "x86_64-unknown-linux-gnu",
        "x86_64-unknown-linux-musl",
        "aarch64-unknown-linux-gnu",
        "aarch64-unknown-linux-musl",
    ] {
        assert!(splices_on(host), "expected splices_on({host})");
    }
    for host in [
        "x86_64-pc-windows-gnu",
        "x86_64-apple-darwin",
        "riscv64gc-unknown-linux-gnu",
    ] {
        assert!(!splices_on(host), "expected !splices_on({host})");
    }
}

#[test]
fn linux_x86_64_splice_redirect_uses_cc_without_msvc_or_apple_flags() {
    use crate::envplan::child::ConductorEnv;

    let dir = crate::chores::burrow::scratch_den("splice-linux-x86-64");
    let cc_leaf = if cfg!(windows) { "cc.exe" } else { "cc" };
    let fake_cc = dir.join(cc_leaf);
    std::fs::write(&fake_cc, b"stub").unwrap();
    #[cfg(unix)]
    crate::chores::burrow::chmod(&fake_cc, 0o755);

    let env = ConductorEnv::seeded_with([
        (OsString::from(names::PATH), dir.clone().into_os_string()),
        (OsString::from(names::PATHEXT), OsString::from(".EXE")),
        (OsString::from(names::SPLICE_OFF), OsString::from("0")),
    ]);
    for host in [
        "x86_64-unknown-linux-gnu",
        "x86_64-unknown-linux-musl",
        "aarch64-unknown-linux-gnu",
        "aarch64-unknown-linux-musl",
    ] {
        let shape = UnitShape {
            target: host,
            host,
            dev_exe: true,
            user_linker: false,
            opt: false,
            stripped: false,
        };
        let redirect = redirect_for_with_ld64(&shape, &env, None).expect("linux splice redirect");
        assert!(redirect.rustc_args.iter().any(|a| a.starts_with("-Clinker=")));
        assert!(!redirect.rustc_args.iter().any(|a| a.contains("msvc")), "{:?}", redirect.rustc_args);
        assert!(!redirect.rustc_args.iter().any(|a| a.contains("headerpad")), "{:?}", redirect.rustc_args);
        assert!(redirect.env.contains(&(OsString::from(names::ROLE_LINK), OsString::from("1"))));
        assert!(redirect.env.contains(&(OsString::from(names::REAL_LINKER), fake_cc.clone().into_os_string())));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn windows_arm64_splice_redirect_uses_msvc_flavor_and_hostarm64_linker() {
    use crate::envplan::child::ConductorEnv;

    let dir = crate::chores::burrow::scratch_den("splice-win-arm64");
    let arm_link = dir.join("bin").join("Hostarm64").join("arm64").join("link.exe");
    let x64_link = dir.join("bin").join("Hostx64").join("x64").join("link.exe");
    for p in [&arm_link, &x64_link] {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b"stub").unwrap();
    }

    let shape = UnitShape {
        target: "aarch64-pc-windows-msvc",
        host: "aarch64-pc-windows-msvc",
        dev_exe: true,
        user_linker: false,
        opt: false,
        stripped: false,
    };
    let env = ConductorEnv::seeded_with([
        (OsString::from("VCToolsInstallDir"), dir.clone().into_os_string()),
        (OsString::from(names::SPLICE_OFF), OsString::from("0")),
    ]);
    let redirect = redirect_for_with_ld64(&shape, &env, None).expect("windows arm64 splice redirect");
    assert!(redirect.rustc_args.iter().any(|a| a.starts_with("-Clinker=")));
    assert!(redirect.rustc_args.contains(&"-Clinker-flavor=msvc".to_string()));
    assert!(!redirect.rustc_args.iter().any(|a| a.contains("headerpad")), "{:?}", redirect.rustc_args);
    assert!(redirect.env.contains(&(OsString::from(names::ROLE_LINK), OsString::from("1"))));
    assert!(redirect.env.contains(&(OsString::from(names::REAL_LINKER), arm_link.into_os_string())));

    let _ = std::fs::remove_dir_all(&dir);
}

mod msvc_linker_discovery {
    use super::*;
    use crate::envplan::child::ConductorEnv;

    #[test]
    fn skips_git_usr_bin_link_and_finds_vs_install() {
        let mut base = std::env::temp_dir();
        base.push(format!("wz-msvc-probe-{}", std::process::id()));
        if base.exists() {
            std::fs::remove_dir_all(&base).unwrap();
        }

        let [git_link, vs_link, _vs_lib, vc_link, me] = [
            "Git/usr/bin/link.exe",
            "PF/Microsoft Visual Studio/2022/Enterprise/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/link.exe",
            "PF/Microsoft Visual Studio/2022/Enterprise/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/lib.exe",
            "ActiveVC/bin/Hostx64/x64/link.exe",
            "whizzler.exe",
        ]
        .map(|rel| {
            let target = base.join(rel);
            std::fs::create_dir_all(target.parent().unwrap()).unwrap();
            std::fs::write(&target, b"stub").unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755)).unwrap();
            }
            target
        });
        let git_bin = git_link.parent().unwrap().to_path_buf();
        let vs_bin = vs_link.parent().unwrap().to_path_buf();
        let combined = PathBuf::from(std::env::join_paths([&git_bin, &vs_bin]).unwrap());

        type Case<'a> = (&'a [(&'a str, PathBuf)], Option<&'a PathBuf>);
        let cases: [Case<'_>; 4] = [
            (&[("PATH", git_bin.clone()), ("ProgramFiles", base.join("PF"))], Some(&vs_link)),
            (&[("PATH", git_bin.clone())], None),
            (
                &[("PATH", git_bin.clone()), ("ProgramFiles", base.join("PF")), ("VCToolsInstallDir", base.join("ActiveVC"))],
                Some(&vc_link),
            ),
            (&[("PATH", combined)], Some(&vs_link)),
        ];
        for (pairs, expected) in cases {
            let env = ConductorEnv::seeded_with(pairs.iter().map(|(k, v)| (OsString::from(k), v.clone().into_os_string())));
            assert_eq!(locate_windows_msvc_linker(&env, &me).as_ref(), expected);
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn auto_lld_link_preserves_windows_msvc_splice_while_explicit_lld_disables_it() {
        let dir = crate::chores::burrow::scratch_den("splice-auto-lld-link");
        let link_exe = dir.join("bin").join("Hostx64").join("x64").join("link.exe");
        std::fs::create_dir_all(link_exe.parent().unwrap()).unwrap();
        std::fs::write(&link_exe, b"stub").unwrap();

        let shape = UnitShape {
            target: "x86_64-pc-windows-msvc",
            host: "x86_64-pc-windows-msvc",
            dev_exe: true,
            user_linker: false,
            opt: false,
            stripped: false,
        };
        let make_env = |extra: &[(&str, &str)]| {
            let mut pairs: Vec<(OsString, OsString)> = vec![
                (OsString::from("VCToolsInstallDir"), dir.clone().into_os_string()),
                (OsString::from(names::SPLICE_OFF), OsString::from("0")),
            ];
            for (k, v) in extra {
                pairs.push((OsString::from(k), OsString::from(v)));
            }
            ConductorEnv::seeded_with(pairs)
        };

        // `auto:lld-link` keeps PE64 splice enabled using MSVC `link.exe`.
        let auto_env = make_env(&[(names::FAST_LINKER, names::FAST_LINKER_AUTO_LLD_LINK)]);
        let redirect = redirect_for_with_ld64(&shape, &auto_env, None).expect("auto:lld-link keeps splice");
        assert!(redirect.rustc_args.contains(&"-Clinker-flavor=msvc".to_string()));
        assert!(redirect.env.contains(&(OsString::from(names::REAL_LINKER), link_exe.into_os_string())));

        // Explicit `lld-link` or `WHIZZLER_LINKER=lld|lld-link` disables PE64 splice.
        for extra in [
            &[(names::FAST_LINKER, "lld-link")][..],
            &[(names::LINKER, "lld")][..],
            &[(names::LINKER, "lld-link")][..],
            &[(names::FAST_LINKER, names::FAST_LINKER_AUTO_LLD_LINK), (names::LINKER, "lld-link")][..],
        ] {
            let env = make_env(extra);
            assert!(redirect_for_with_ld64(&shape, &env, None).is_none(), "expected splice disabled for {extra:?}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn windows_arm64_msvc_discovery_prefers_hostarm64_and_falls_back_to_hostx64() {
        let base = crate::chores::burrow::scratch_den("msvc-arm64-probe");
        let [arm_vc, x64_vc, arm_vs, x64_vs, me] = [
            "VCBoth/bin/Hostarm64/arm64/link.exe",
            "VCBoth/bin/Hostx64/x64/link.exe",
            "PF/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207/bin/Hostarm64/arm64/link.exe",
            "PF/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64/link.exe",
            "whizzler.exe",
        ]
        .map(|rel| {
            let p = base.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, b"stub").unwrap();
            p
        });

        let vc_env = ConductorEnv::seeded_with([(
            OsString::from("VCToolsInstallDir"),
            base.join("VCBoth").into_os_string(),
        )]);
        assert_eq!(locate_windows_msvc_linker_for(&vc_env, &me, true).as_ref(), Some(&arm_vc));
        assert_eq!(locate_windows_msvc_linker_for(&vc_env, &me, false).as_ref(), Some(&x64_vc));

        // Without Hostarm64, ARM64 host falls back cleanly to Hostx64\x64.
        std::fs::remove_file(&arm_vc).unwrap();
        assert_eq!(locate_windows_msvc_linker_for(&vc_env, &me, true).as_ref(), Some(&x64_vc));

        // Same precedence inside a Visual Studio installation tree.
        let vs_env = ConductorEnv::seeded_with([(
            OsString::from("ProgramFiles"),
            base.join("PF").into_os_string(),
        )]);
        assert_eq!(locate_windows_msvc_linker_for(&vs_env, &me, true).as_ref(), Some(&arm_vs));
        assert_eq!(locate_windows_msvc_linker_for(&vs_env, &me, false).as_ref(), Some(&x64_vs));
        std::fs::remove_file(&arm_vs).unwrap();
        assert_eq!(locate_windows_msvc_linker_for(&vs_env, &me, true).as_ref(), Some(&x64_vs));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn splice_artifact_stamps_survive_cargo_hard_link_uplift() {
        let base = crate::chores::burrow::scratch_den("splice-hardlink-uplift");
        let deps = base.join("debug").join("deps");
        std::fs::create_dir_all(&deps).unwrap();

        let rlib = deps.join("libgatelib-1111.rlib");
        let exe = deps.join("gate_app_cli-2222.exe");
        let imp = deps.join("helper.lib");
        let linker = base.join("link.exe");
        std::fs::write(&rlib, b"rlib-bytes").unwrap();
        std::fs::write(&exe, b"exe-bytes").unwrap();
        std::fs::write(&imp, b"lib-bytes").unwrap();
        std::fs::write(&linker, b"linker").unwrap();

        let rlib_before = image::rlib_identity(&rlib);
        let exe_before = crate::pool::berth::artifact_stamp(&exe);
        let line = args::read_link_line(
            vec![imp.to_string_lossy().into_owned(), format!("/OUT:{}", exe.display())],
            true,
        );
        let statics_before = line.static_print(&linker);

        // Sleep past an NTFS/POSIX timestamp tick so Cargo's hard-link uplift
        // visibly bumps `ctime` / `ChangeTime` on the source artifacts.
        std::thread::sleep(std::time::Duration::from_millis(35));
        std::fs::hard_link(&rlib, base.join("debug").join("libgatelib.rlib")).unwrap();
        std::fs::hard_link(&exe, base.join("debug").join("gate-app_cli.exe")).unwrap();
        std::fs::hard_link(&imp, base.join("debug").join("helper.lib")).unwrap();

        assert_eq!(image::rlib_identity(&rlib), rlib_before, "rlib_identity must survive Cargo hard-link uplift");
        assert_eq!(
            crate::pool::berth::artifact_stamp(&exe),
            exe_before,
            "SpliceTicket output stamp must survive Cargo hard-link uplift"
        );
        assert_eq!(line.static_print(&linker), statics_before, "static_print must survive hard-link uplift of other_files");

        let _ = std::fs::remove_dir_all(&base);
    }
}
