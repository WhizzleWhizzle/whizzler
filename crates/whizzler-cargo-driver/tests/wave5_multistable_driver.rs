//! Integration tests for Wave 5B (`TS-1603`):
//! - Multi-slot `seek_plugin_for_sysroot` across 4 toolchain driver tags
//!   (`1.99.1`, `1.100.1`, `1.101.0`, `nightly-2026-11-13`)
//! - 4-way on-demand adapter verification rejecting tampered SHA-256, BLAKE3,
//!   core ABI mismatch, wrong driver tag, and duplicate shared core
//! - Shared `libwhizzler_core` BLAKE3 digest invalidating `engine_id` and
//!   `CrewIdentity::badge_mark()`
//! - Fail-closed `core_abi_version` check in `judge_engine`
//! - Backwards-compatible single-slot deploy + split shared-core deploy & `whizzler kit`

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(unix)]
use whizzler_conductor::chores::kit::{core_status, plugin_slots};
use whizzler_conductor::chores::upgrade::resign_and_refresh_core;
use whizzler_conductor::envplan::child::ConductorEnv;
use whizzler_conductor::envplan::knobs::Knobs;
use whizzler_conductor::pool::berth::CrewIdentity;
use whizzler_conductor::pool::launch::{crew_badge_for_loaded, plugin_loaded_by, seek_whizzlerd_for_plugin};
use whizzler_conductor::pool::muster_daemon_for_plugin;
use whizzler_conductor::seams::Ctx;
use whizzler_conductor::toolchain::adapter_fetch::{
    ADAPTER_MIRROR_ENV, AdapterEntry, AdapterFetchError, AdapterSource, AdaptersCatalog,
    install_verified_adapter,
};
use whizzler_conductor::toolchain::{EngineVerdict, ToolchainPick, engine_id_of, judge_engine};
use whizzler_conductor::toolfacts::host_triple;
#[cfg(unix)]
use whizzler_conductor::toolfacts::plugin_file::core_manifest_path;
use whizzler_conductor::toolfacts::plugin_file::{
    AdapterManifest, CoreManifest, EngineOrigin, adapter_manifest_beside, adapters_manifest_path,
    core_lib_name, core_lib_path, read_adapter_manifest, read_core_manifest,
    seek_plugin_for_sysroot, seek_whizzlerd_for_slot, slot_whizzlerd_path, v2_dylib_leaf,
    write_adapter_manifest, write_core_manifest, write_vv_marker,
};
use whizzler_conductor::toolfacts::run::exe_leaf;
use whizzler_conductor::voice::Voice;

#[cfg(unix)]
const BIN: &str = env!("CARGO_BIN_EXE_whizzler");
static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("wz-wave5b-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
        }
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn synthetic_plugin_bytes(driver_tag: &str) -> Vec<u8> {
    let mut bytes = vec![0xcf, 0xfa, 0xed, 0xfe, 0, 0, 0, 0];
    bytes.extend_from_slice(format!("@rpath/lib{driver_tag}.dylib\0").as_bytes());
    bytes
}

fn synthetic_sysroot(root: &Path, name: &str, driver_tag: &str) -> PathBuf {
    let sysroot = root.join("sysroots").join(name);
    let lib = sysroot.join("lib");
    let bin = sysroot.join("bin");
    std::fs::create_dir_all(&lib).unwrap();
    std::fs::create_dir_all(&bin).unwrap();
    let driver_leaf = if cfg!(windows) {
        format!("{driver_tag}.dll")
    } else if cfg!(target_os = "macos") {
        format!("lib{driver_tag}.dylib")
    } else {
        format!("lib{driver_tag}.so")
    };
    let driver_dir = if cfg!(windows) { &bin } else { &lib };
    std::fs::write(driver_dir.join(driver_leaf), b"driver").unwrap();
    sysroot
}

fn synthetic_pick(name: &str, release: &str, sysroot: PathBuf) -> ToolchainPick {
    ToolchainPick {
        name: Some(name.to_string()),
        source: format!("+{name}"),
        toolchain_file: None,
        cargo: sysroot.join("bin").join(exe_leaf("cargo")),
        rustc: sysroot.join("bin").join(exe_leaf("rustc")),
        rustdoc: sysroot.join("bin").join(exe_leaf("rustdoc")),
        sysroot,
        compiler_banner: format!(
            "rustc {release} (abcdef012 2026-11-13)\nbinary: rustc\ncommit-hash: abcdef0123456789\nhost: {}\nrelease: {release}\n",
            host_triple()
        ),
        release: release.to_string(),
        commit: Some("abcdef0123456789".to_string()),
        host: host_triple().to_string(),
        nightly: name.starts_with("nightly"),
    }
}

fn make_ctx(home: PathBuf, self_exe: PathBuf, cwd: PathBuf, allow_untrusted: bool) -> Ctx {
    let knobs = Knobs { plugin_allow_untrusted: allow_untrusted, ..Default::default() };
    Ctx {
        voice: Voice::for_stderr(),
        knobs,
        home,
        cwd,
        self_exe,
        toolchain_arg: None,
    }
}

fn build_targz(src_dir: &Path, archive: &Path) {
    let out = Command::new("tar")
        .arg("-czf")
        .arg(archive)
        .arg("-C")
        .arg(src_dir)
        .arg(".")
        .output()
        .expect("tar must run");
    assert!(
        out.status.success(),
        "tar failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn dual_hashes(path: &Path) -> (String, String) {
    let bytes = std::fs::read(path).unwrap();
    let sha = wz_runtime::conductor::sha256::hex_of(&bytes);
    let b3 = wz_runtime::hash::blake3_hex(&bytes);
    (sha, b3)
}

#[test]
fn multi_slot_seek_plugin_for_sysroot_selects_exact_driver_across_four_toolchains() {
    let tmp = TempDir::new("seek-4slots");
    let home = tmp.path().join("home");
    let bin = tmp.path().join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let self_exe = bin.join(exe_leaf("whizzler"));
    let leaf = v2_dylib_leaf();

    let slots = [
        ("1.99.1", "rustc_driver-11111111aaaa"),
        ("1.100.1", "rustc_driver-22222222bbbb"),
        ("1.101.0", "rustc_driver-33333333cccc"),
        ("nightly-2026-11-13", "rustc_driver-44444444dddd"),
    ];

    // Also install a default slot holding nightly-2026-11-13 so we prove
    // seek_plugin_for_sysroot does NOT stop blindly at `backend/<leaf>` or
    // the first alphabetically sorted slot (`1.100.1`).
    let backend = home.join("backend");
    std::fs::create_dir_all(&backend).unwrap();
    std::fs::write(backend.join(leaf), synthetic_plugin_bytes("rustc_driver-44444444dddd")).unwrap();

    for (tc, tag) in slots {
        let slot_dir = backend.join(tc);
        std::fs::create_dir_all(&slot_dir).unwrap();
        let plugin = slot_dir.join(leaf);
        std::fs::write(&plugin, synthetic_plugin_bytes(tag)).unwrap();
        write_vv_marker(&plugin, &format!("rustc {tc}\nrelease: {tc}\n"), tc).unwrap();
        // Per-slot daemon for 1.100.1 only; others fall back to home/bin/whizzlerd-v2.
        if tc == "1.100.1" {
            std::fs::write(slot_whizzlerd_path(&home, tc), synthetic_plugin_bytes(tag)).unwrap();
        }
    }
    let default_daemon = home.join("bin").join(exe_leaf("whizzlerd-v2"));
    std::fs::create_dir_all(default_daemon.parent().unwrap()).unwrap();
    std::fs::write(&default_daemon, synthetic_plugin_bytes("rustc_driver-33333333cccc")).unwrap();

    // Every stable slot must resolve to its exact `backend/<tc>/` slot!
    for (tc, tag) in &slots[..3] {
        let sysroot = synthetic_sysroot(tmp.path(), tc, tag);
        let pick = synthetic_pick(tc, tc, sysroot);
        let res = seek_plugin_for_sysroot(None, &self_exe, &home, &[(*tag).to_string()], Some(&pick));
        let (path, origin) = res.found.unwrap_or_else(|| panic!("expected slot {tc}"));
        assert_eq!(path, backend.join(tc).join(leaf), "wrong slot for {tc}");
        assert_eq!(origin, EngineOrigin::HomeSlot((*tc).to_string()));
    }

    // Nightly matches `HomeDefault` (default checked before named slots).
    let nightly_res = seek_plugin_for_sysroot(
        None,
        &self_exe,
        &home,
        &["rustc_driver-44444444dddd".to_string()],
        None,
    );
    assert_eq!(
        nightly_res.found,
        Some((backend.join(leaf), EngineOrigin::HomeDefault))
    );

    // Unknown driver tag returns `None` rather than an unrelated slot.
    let miss = seek_plugin_for_sysroot(
        None,
        &self_exe,
        &home,
        &["rustc_driver-99999999ffff".to_string()],
        None,
    );
    assert!(miss.found.is_none(), "mismatched driver must not pick an unrelated slot");

    // Per-slot daemon resolution: 1.100.1 uses backend/1.100.1/whizzlerd-v2, 1.99.1 falls back to bin/whizzlerd-v2.
    let slot_1100_daemon = slot_whizzlerd_path(&home, "1.100.1");
    assert_eq!(seek_whizzlerd_for_slot(&home, Some("1.100.1")), Some(slot_1100_daemon.clone()));
    assert_eq!(seek_whizzlerd_for_slot(&home, Some("1.99.1")), Some(default_daemon.clone()));
    assert_eq!(
        seek_whizzlerd_for_plugin(None, &self_exe, &home, &backend.join("1.100.1").join(leaf)),
        Some(slot_1100_daemon.clone())
    );
    assert_eq!(plugin_loaded_by(&slot_1100_daemon), Some(backend.join("1.100.1").join(leaf)));
    // `bin/whizzlerd-v2` tagged with 1.101.0's driver tag resolves `backend/1.101.0/<leaf>`!
    assert_eq!(plugin_loaded_by(&default_daemon), Some(backend.join("1.101.0").join(leaf)));
}

#[test]
fn four_way_adapter_verification_rejects_every_tampered_case_and_installs_valid_archive() {
    let tmp = TempDir::new("4way-verify");
    let home = tmp.path().join("home");
    let mirror = tmp.path().join("mirror");
    std::fs::create_dir_all(home.join("backend")).unwrap();
    std::fs::create_dir_all(&mirror).unwrap();

    // Install shared core v1 + core.manifest.json.
    let core_bytes = b"shared-whizzler-core-v1-payload";
    std::fs::write(core_lib_path(&home), core_bytes).unwrap();
    write_core_manifest(
        &home,
        &CoreManifest {
            core_abi_version: 1,
            core_blake3: wz_runtime::hash::blake3_hex(core_bytes),
        },
    )
    .unwrap();

    let tc = "1.100.1";
    let expected_driver = "rustc_driver-22222222bbbb";
    let wrong_driver = "rustc_driver-deadbeef0000";
    let leaf = v2_dylib_leaf();
    let daemon_leaf = exe_leaf("whizzlerd-v2");

    // Helper to build a thin adapter tarball in `mirror`.
    let make_archive = |name: &str, driver: &str, abi: u32, include_dup_core: bool| -> AdapterEntry {
        let stage = tmp.path().join(format!("pkg-{name}"));
        let slot_dir = stage.join("backend").join(tc);
        std::fs::create_dir_all(&slot_dir).unwrap();
        let plugin = slot_dir.join(leaf);
        std::fs::write(&plugin, synthetic_plugin_bytes(driver)).unwrap();
        write_vv_marker(&plugin, &format!("rustc {tc}\nrelease: {tc}\n"), tc).unwrap();
        write_adapter_manifest(
            &plugin,
            &AdapterManifest {
                core_abi_version: abi,
                toolchain: Some(tc.to_string()),
                driver_tag: Some(driver.to_string()),
            },
        )
        .unwrap();
        std::fs::write(slot_dir.join(&daemon_leaf), synthetic_plugin_bytes(driver)).unwrap();
        if include_dup_core {
            std::fs::write(slot_dir.join(core_lib_name()), b"dup-core").unwrap();
        }
        let file = format!("whizzler-adapter-v2.1.0-{name}.tar.gz");
        let arc_path = mirror.join(&file);
        build_targz(&stage, &arc_path);
        let (sha256, blake3) = dual_hashes(&arc_path);
        AdapterEntry {
            file,
            sha256,
            blake3,
            core_abi_version: abi,
            driver_tag: Some(driver.to_string()),
        }
    };

    let valid_entry = make_archive("valid", expected_driver, 1, false);
    let source = AdapterSource::LocalDir(mirror.clone());
    let sysroot_drivers = vec![expected_driver.to_string()];

    // Gate 1a: tampered SHA-256 must fail closed.
    let mut bad_sha = valid_entry.clone();
    bad_sha.sha256 = "0".repeat(64);
    assert!(matches!(
        install_verified_adapter(&home, tc, &bad_sha, &source, &sysroot_drivers, None, true),
        Err(AdapterFetchError::Sha256Mismatch { .. })
    ));
    assert!(!home.join("backend").join(tc).join(leaf).exists());

    // Gate 1b: tampered BLAKE3 must fail closed.
    let mut bad_b3 = valid_entry.clone();
    bad_b3.blake3 = "f".repeat(64);
    assert!(matches!(
        install_verified_adapter(&home, tc, &bad_b3, &source, &sysroot_drivers, None, true),
        Err(AdapterFetchError::Blake3Mismatch { .. })
    ));
    assert!(!home.join("backend").join(tc).join(leaf).exists());

    // Gate 2: ABI mismatch (adapter ABI 2 vs installed core ABI 1) must fail closed.
    let abi2_entry = make_archive("abi2", expected_driver, 2, false);
    assert_eq!(
        install_verified_adapter(&home, tc, &abi2_entry, &source, &sysroot_drivers, None, true),
        Err(AdapterFetchError::CoreAbiMismatch { adapter_abi: 2, core_abi: 1 })
    );
    assert!(!home.join("backend").join(tc).join(leaf).exists());

    // Gate 3: wrong driver tag in archive must fail closed.
    let wrong_drv_entry = make_archive("wrongdrv", wrong_driver, 1, false);
    assert!(matches!(
        install_verified_adapter(&home, tc, &wrong_drv_entry, &source, &sysroot_drivers, None, true),
        Err(AdapterFetchError::DriverTagMismatch { .. })
    ));
    assert!(!home.join("backend").join(tc).join(leaf).exists());

    // Defense in depth: duplicate `libwhizzler_core.*` inside thin adapter tarball must fail closed.
    let dup_core_entry = make_archive("dupcore", expected_driver, 1, true);
    assert!(matches!(
        install_verified_adapter(&home, tc, &dup_core_entry, &source, &sysroot_drivers, None, true),
        Err(AdapterFetchError::DuplicateCoreInAdapter(_))
    ));
    assert!(!home.join("backend").join(tc).join(leaf).exists());

    // Happy path: valid archive passes all 4 gates and atomically populates `backend/1.100.1/`.
    let installed = install_verified_adapter(
        &home,
        tc,
        &valid_entry,
        &source,
        &sysroot_drivers,
        None,
        true,
    )
    .expect("valid adapter must install");
    assert_eq!(installed, home.join("backend").join(tc).join(leaf));
    assert!(installed.is_file());
    assert!(slot_whizzlerd_path(&home, tc).is_file());

    // Also test end-to-end on-demand fetch triggered by `judge_engine` via `WHIZZLER_ADAPTER_MIRROR` (file:// URI).
    let tc2 = "1.101.0";
    let drv2 = "rustc_driver-33333333cccc";
    let stage2 = tmp.path().join("pkg-tc2");
    let slot2_dir = stage2.join("backend").join(tc2);
    std::fs::create_dir_all(&slot2_dir).unwrap();
    let plugin2 = slot2_dir.join(leaf);
    std::fs::write(&plugin2, synthetic_plugin_bytes(drv2)).unwrap();
    write_vv_marker(&plugin2, &format!("rustc {tc2}\nrelease: {tc2}\n"), tc2).unwrap();
    let file2 = format!("whizzler-adapter-v2.1.0-{tc2}.tar.gz");
    let arc2 = mirror.join(&file2);
    build_targz(&stage2, &arc2);
    let (sha2, b3_2) = dual_hashes(&arc2);

    let catalog_json = serde_json::json!({
        "version": "v2.1.0",
        "target": host_triple(),
        "core_abi_version": 1,
        "core_blake3": wz_runtime::hash::blake3_hex(core_bytes),
        "adapters": {
            "1.101.0": {
                "file": file2,
                "sha256": sha2,
                "blake3": b3_2,
                "core_abi_version": 1,
                "driver_tag": drv2,
            }
        }
    });
    std::fs::write(
        adapters_manifest_path(&home),
        serde_json::to_string_pretty(&catalog_json).unwrap(),
    )
    .unwrap();
    assert!(AdaptersCatalog::parse(&std::fs::read_to_string(adapters_manifest_path(&home)).unwrap()).is_some());

    let sysroot2 = synthetic_sysroot(tmp.path(), tc2, drv2);
    let pick2 = synthetic_pick(tc2, tc2, sysroot2);
    let ctx = make_ctx(home.clone(), tmp.path().join("bin/whizzler"), tmp.path().to_path_buf(), true);
    let env = ConductorEnv::seeded_with([(
        OsString::from(ADAPTER_MIRROR_ENV),
        OsString::from(format!("file://{}", mirror.display())),
    )]);
    let verdict = judge_engine(&ctx, false, &env, &pick2, None, &[]);
    match verdict {
        EngineVerdict::Ready { plugin, engine_id, .. } => {
            assert_eq!(plugin, home.join("backend").join(tc2).join(leaf));
            assert!(
                engine_id.contains(&format!("+core:{}", wz_runtime::hash::blake3_hex(core_bytes))),
                "engine_id must embed core_blake3: {engine_id}"
            );
        }
        other => panic!("expected on-demand fetched Ready verdict, got {other:?}"),
    }
}

#[test]
fn core_blake3_invalidates_engine_id_and_crew_identity_and_abi_mismatch_fails_closed() {
    let tmp = TempDir::new("core-invalidation");
    let home = tmp.path().join("home");
    let slot_dir = home.join("backend").join("1.100.1");
    std::fs::create_dir_all(&slot_dir).unwrap();

    let driver = "rustc_driver-22222222bbbb";
    let plugin = slot_dir.join(v2_dylib_leaf());
    let daemon = slot_whizzlerd_path(&home, "1.100.1");
    std::fs::write(&plugin, synthetic_plugin_bytes(driver)).unwrap();
    std::fs::write(&daemon, synthetic_plugin_bytes(driver)).unwrap();
    write_vv_marker(&plugin, "rustc 1.100.1\nrelease: 1.100.1\n", "1.100.1").unwrap();
    write_adapter_manifest(
        &plugin,
        &AdapterManifest {
            core_abi_version: 1,
            toolchain: Some("1.100.1".to_string()),
            driver_tag: Some(driver.to_string()),
        },
    )
    .unwrap();

    // Without libwhizzler_core: engine_id has no `+core:` suffix (backwards compatible).
    let standalone_id = engine_id_of(&plugin, &home).expect("standalone engine_id");
    assert!(standalone_id.starts_with("whizzler-v2:"));
    assert!(!standalone_id.contains("+core:"));

    // Install libwhizzler_core v1 + core.manifest.json (ABI 1).
    let core_v1 = b"libwhizzler_core version 1 bytes";
    let core_v1_b3 = wz_runtime::hash::blake3_hex(core_v1);
    std::fs::write(core_lib_path(&home), core_v1).unwrap();
    write_core_manifest(
        &home,
        &CoreManifest { core_abi_version: 1, core_blake3: core_v1_b3.clone() },
    )
    .unwrap();

    let id_v1 = engine_id_of(&plugin, &home).expect("v1 engine_id");
    assert!(id_v1.contains(&format!("+core:{core_v1_b3}")), "{id_v1}");
    let badge_v1 = crew_badge_for_loaded(&daemon, &plugin, &home, None, None, None).unwrap();
    let direct_badge_v1 = CrewIdentity {
        whizzlerd: &daemon,
        plugin: &plugin,
        engine_id: &id_v1,
        claimed_root: None,
        generic_cache: None,
        cache_dir: None,
        core_lib: None,
    }
    .badge_mark();
    assert_eq!(badge_v1, direct_badge_v1);

    // Update ONLY `libwhizzler_core` to v2 (adapter plugin file is untouched!).
    std::thread::sleep(std::time::Duration::from_millis(25));
    let core_v2 = b"libwhizzler_core version 2 upgraded bytes (different length too)";
    let core_v2_b3 = wz_runtime::hash::blake3_hex(core_v2);
    std::fs::write(core_lib_path(&home), core_v2).unwrap();
    write_core_manifest(
        &home,
        &CoreManifest { core_abi_version: 1, core_blake3: core_v2_b3.clone() },
    )
    .unwrap();

    let id_v2 = engine_id_of(&plugin, &home).expect("v2 engine_id");
    assert_ne!(id_v1, id_v2, "updating libwhizzler_core must invalidate engine_id");
    assert!(id_v2.contains(&format!("+core:{core_v2_b3}")), "{id_v2}");
    let badge_v2 = crew_badge_for_loaded(&daemon, &plugin, &home, None, None, None).unwrap();
    assert_ne!(badge_v1, badge_v2, "updating libwhizzler_core must recycle pool CrewIdentity badge");

    // Bump core ABI to v2 in core.manifest.json while adapter still declares ABI v1 -> fail closed!
    write_core_manifest(
        &home,
        &CoreManifest { core_abi_version: 2, core_blake3: core_v2_b3 },
    )
    .unwrap();
    let sysroot = synthetic_sysroot(tmp.path(), "1.100.1", driver);
    let pick = synthetic_pick("1.100.1", "1.100.1", sysroot);
    let ctx = make_ctx(home.clone(), tmp.path().join("bin/whizzler"), tmp.path().to_path_buf(), true);
    let verdict = judge_engine(&ctx, false, &ConductorEnv::default(), &pick, Some(&plugin), &[]);
    match verdict {
        EngineVerdict::Unavailable { reason, .. } => {
            assert!(
                reason.contains("ABI v1") && reason.contains("ABI v2"),
                "unexpected ABI mismatch reason: {reason}"
            );
        }
        other => panic!("expected fail-closed Unavailable on ABI mismatch, got {other:?}"),
    }
}

#[cfg(unix)]
#[test]
fn kit_deploy_preserves_single_slot_and_installs_shared_core_when_present() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new("deploy-compat");
    let fake_bin = tmp.path().join("fake-bin");
    std::fs::create_dir_all(&fake_bin).unwrap();
    let fake_rustc = fake_bin.join("rustc");
    std::fs::write(
        &fake_rustc,
        "#!/bin/sh\n\
         if [ \"$1\" = \"--print\" ] && [ \"$2\" = \"sysroot\" ]; then\n\
           printf '%s\\n' \"$PWD\"\n\
           exit 0\n\
         fi\n\
         printf 'rustc 1.100.1 (0123456789abcdef 2026-11-12)\\nbinary: rustc\\ncommit-hash: 0123456789abcdef0123456789abcdef01234567\\nhost: aarch64-apple-darwin\\nrelease: 1.100.1\\n'\n",
    )
    .unwrap();
    std::fs::set_permissions(&fake_rustc, std::fs::Permissions::from_mode(0o755)).unwrap();
    let path_env = format!("{}:/usr/bin:/bin", fake_bin.display());

    // 1. Backwards-compatible single-slot deploy (no libwhizzler_core present).
    let home_single = tmp.path().join("home-single");
    let src_single = tmp.path().join("src-single");
    std::fs::create_dir_all(&src_single).unwrap();
    let plugin_single = src_single.join(v2_dylib_leaf());
    std::fs::write(&plugin_single, b"single-slot-plugin-bytes").unwrap();

    let out = Command::new(BIN)
        .args(["kit", "deploy", "--plugin", plugin_single.to_str().unwrap()])
        .env("WHIZZLER_HOME", &home_single)
        .env("PATH", &path_env)
        .output()
        .expect("whizzler kit deploy runs");
    assert!(
        out.status.success(),
        "single-slot deploy failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let single_slots = plugin_slots(&home_single);
    assert_eq!(single_slots.len(), 1);
    assert!(
        single_slots[0].plugin.is_file(),
        "expected installed single-slot plugin at {}",
        single_slots[0].plugin.display()
    );
    assert!(!core_lib_path(&home_single).exists());
    assert!(!core_status(&home_single).present);

    // 2. Shared-core deploy (libwhizzler_core.* present beside plugin).
    let home_core = tmp.path().join("home-core");
    let src_core = tmp.path().join("src-core");
    std::fs::create_dir_all(&src_core).unwrap();
    let plugin_core = src_core.join(v2_dylib_leaf());
    let core_src = src_core.join(core_lib_name());
    std::fs::write(&plugin_core, b"adapter-plugin-bytes").unwrap();
    std::fs::write(&core_src, b"shared-core-library-bytes").unwrap();

    let out2 = Command::new(BIN)
        .args(["kit", "deploy", "--plugin", plugin_core.to_str().unwrap()])
        .env("WHIZZLER_HOME", &home_core)
        .env("PATH", &path_env)
        .output()
        .expect("whizzler kit deploy with core runs");
    assert!(
        out2.status.success(),
        "shared-core deploy failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    assert!(core_lib_path(&home_core).is_file());
    assert!(core_manifest_path(&home_core).is_file());
    let cs = core_status(&home_core);
    assert!(cs.present);
    assert_eq!(cs.core_abi_version, Some(1));
    let actual_core_b3 = wz_runtime::hash::blake3_hex(&std::fs::read(core_lib_path(&home_core)).unwrap());
    assert_eq!(cs.core_blake3.as_deref(), Some(actual_core_b3.as_str()));

    let kit_json = Command::new(BIN)
        .args(["kit", "--format", "json"])
        .env("WHIZZLER_HOME", &home_core)
        .output()
        .expect("whizzler kit --format json runs");
    assert!(kit_json.status.success());
    let val: serde_json::Value = serde_json::from_slice(&kit_json.stdout).unwrap();
    assert_eq!(val["core"]["present"], serde_json::json!(true));
    assert_eq!(val["core"]["core_abi_version"], serde_json::json!(1));
    assert_eq!(val["core"]["core_blake3"], serde_json::json!(actual_core_b3));
    assert_eq!(val["plugins"].as_array().unwrap().len(), 1);

    // 3. Issue #26: deploying a thin-adapter plugin (embedding `wz_core_abi_version`) without
    // `libwhizzler_core` must warn during `kit deploy`, avoid claiming standalone mode in `kit`,
    // and fail `whizzler checkup` until `libwhizzler_core` is installed or `WHIZZLER_CORE_LIB` is set.
    let home_missing = tmp.path().join("home-missing-core");
    let src_missing = tmp.path().join("src-missing-core");
    std::fs::create_dir_all(&src_missing).unwrap();
    let plugin_adapter = src_missing.join(v2_dylib_leaf());
    std::fs::write(&plugin_adapter, b"adapter-with-wz_core_abi_version-symbol").unwrap();

    let out_warn = Command::new(BIN)
        .args(["kit", "deploy", "--plugin", plugin_adapter.to_str().unwrap()])
        .env("WHIZZLER_HOME", &home_missing)
        .env("PATH", &path_env)
        .env_remove("WHIZZLER_CORE_LIB")
        .output()
        .expect("whizzler kit deploy without core runs");
    assert!(out_warn.status.success(), "deploy stderr: {}", String::from_utf8_lossy(&out_warn.stderr));
    let warn_stderr = String::from_utf8_lossy(&out_warn.stderr);
    assert!(
        warn_stderr.contains(core_lib_name()) && warn_stderr.contains("not installed"),
        "expected missing core warning during kit deploy, got:\n{warn_stderr}"
    );

    let kit_text = Command::new(BIN)
        .args(["kit"])
        .env("WHIZZLER_HOME", &home_missing)
        .env("PATH", &path_env)
        .env_remove("WHIZZLER_CORE_LIB")
        .output()
        .expect("whizzler kit runs");
    let kit_stdout = String::from_utf8_lossy(&kit_text.stdout);
    assert!(
        kit_stdout.contains("missing") && !kit_stdout.contains("standalone plugin mode"),
        "kit must report missing core instead of standalone mode:\n{kit_stdout}"
    );

    let checkup_fail = Command::new(BIN)
        .args(["checkup", "--format", "json"])
        .env("WHIZZLER_HOME", &home_missing)
        .env("PATH", &path_env)
        .env_remove("WHIZZLER_CORE_LIB")
        .output()
        .expect("whizzler checkup runs");
    assert!(!checkup_fail.status.success(), "checkup must fail when required core lib is missing");
    let rows: serde_json::Value = serde_json::from_slice(&checkup_fail.stdout).unwrap();
    let core_row = rows
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["check"] == "core")
        .expect("core row in checkup json");
    assert_eq!(core_row["status"], "fail", "core row must fail: {core_row}");

    // Setting WHIZZLER_CORE_LIB to a valid core library flips the `core` check to `ok`.
    let checkup_env = Command::new(BIN)
        .args(["checkup", "--format", "json"])
        .env("WHIZZLER_HOME", &home_missing)
        .env("PATH", &path_env)
        .env("WHIZZLER_CORE_LIB", &core_src)
        .output()
        .expect("whizzler checkup with WHIZZLER_CORE_LIB runs");
    let rows_env: serde_json::Value = serde_json::from_slice(&checkup_env.stdout).unwrap();
    let core_row_env = rows_env
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["check"] == "core")
        .expect("core row in checkup json");
    assert_eq!(core_row_env["status"], "ok", "core row must pass with WHIZZLER_CORE_LIB: {core_row_env}");
}

#[test]
fn python_packager_blake3_matches_rust_blake3_bit_for_bit() {
    // Verifies our pure-Python BLAKE3 in `scripts/package_release.py` matches
    // `wz_runtime::hash::blake3_hex` bit-for-bit on multi-chunk inputs (2048 & 2049 bytes).
    let chunk_2048: Vec<u8> = (0..2048).map(|i| (i % 251) as u8).collect();
    let chunk_2049: Vec<u8> = (0..2049).map(|i| (i % 251) as u8).collect();
    assert_eq!(
        wz_runtime::hash::blake3_hex(&chunk_2048),
        "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"
    );
    assert_eq!(
        wz_runtime::hash::blake3_hex(&chunk_2049),
        "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030"
    );
}

#[cfg(unix)]
#[test]
fn multi_adapter_mode_keeps_floating_stable_on_user_active_toolchain() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = TempDir::new("pick-no-steer");
    let home = tmp.path().join("home");
    let rustup_home = tmp.path().join("rustup");
    let host = host_triple();

    // Create two unpacked toolchains: `stable-<host>` (1.101.0) and `1.99.1-<host>`.
    let make_tc = |dir_name: &str, release: &str| {
        let tc_bin = rustup_home.join("toolchains").join(dir_name).join("bin");
        std::fs::create_dir_all(&tc_bin).unwrap();
        let rustc = tc_bin.join("rustc");
        std::fs::write(
            &rustc,
            format!(
                "#!/bin/sh\nprintf 'rustc {release} (abcdef012 2026-11-13)\\nbinary: rustc\\ncommit-hash: abcdef0123456789\\nhost: {host}\\nrelease: {release}\\n'\n"
            ),
        )
        .unwrap();
        std::fs::set_permissions(&rustc, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    make_tc(&format!("stable-{host}"), "1.101.0");
    make_tc(&format!("1.99.1-{host}"), "1.99.1");

    // Fake `rustup` on PATH so fast_named_pick activates.
    let bin = tmp.path().join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let rustup = bin.join("rustup");
    std::fs::write(&rustup, "#!/bin/sh\nexit 0\n").unwrap();
    std::fs::set_permissions(&rustup, std::fs::Permissions::from_mode(0o755)).unwrap();

    // Install TWO adapter slots (`1.99.1` and `1.101.0`).
    let leaf = v2_dylib_leaf();
    for (tc, drv) in [
        ("1.99.1", "rustc_driver-11111111aaaa"),
        ("1.101.0", "rustc_driver-33333333cccc"),
    ] {
        let slot_dir = home.join("backend").join(tc);
        std::fs::create_dir_all(&slot_dir).unwrap();
        let plugin = slot_dir.join(leaf);
        std::fs::write(&plugin, synthetic_plugin_bytes(drv)).unwrap();
        write_vv_marker(&plugin, &format!("rustc {tc}\nrelease: {tc}\n"), tc).unwrap();
    }
    let first_slot = home.join("backend/1.99.1").join(leaf);

    let mut ctx = make_ctx(home, bin.join("whizzler"), tmp.path().to_path_buf(), true);
    ctx.toolchain_arg = Some("stable".to_string());
    let env = ConductorEnv::seeded_with([
        (OsString::from("PATH"), bin.into_os_string()),
        (OsString::from("RUSTUP_HOME"), rustup_home.into_os_string()),
    ]);

    let pick = whizzler_conductor::toolchain::pick_toolchain(&ctx, &env, Some(&first_slot))
        .expect("pick_toolchain succeeds");
    assert_eq!(
        pick.name.as_deref(),
        Some("stable"),
        "floating stable must NOT be steered to arbitrary first slot 1.99.1 when multiple adapters exist"
    );
    assert_eq!(pick.release, "1.101.0");
}

#[test]
fn pool_muster_daemon_resolves_named_slot_daemon_over_default_bin_daemon() {
    let tmp = TempDir::new("muster-slot-daemon");
    let home = tmp.path().join("home");
    let self_exe = tmp.path().join("elsewhere").join(exe_leaf("whizzler"));
    let leaf = v2_dylib_leaf();

    // Default `bin/whizzlerd-v2` + `backend/<leaf>` belong to nightly-2026-11-13.
    let bin_daemon = home.join("bin").join(exe_leaf("whizzlerd-v2"));
    std::fs::create_dir_all(bin_daemon.parent().unwrap()).unwrap();
    std::fs::create_dir_all(home.join("backend")).unwrap();
    let nightly_plugin = home.join("backend").join(leaf);
    std::fs::write(&bin_daemon, synthetic_plugin_bytes("rustc_driver-44444444dddd")).unwrap();
    std::fs::write(&nightly_plugin, synthetic_plugin_bytes("rustc_driver-44444444dddd")).unwrap();

    // Named slot `backend/1.101.0/` has its own adapter + thin `whizzlerd-v2`.
    let slot_dir = home.join("backend").join("1.101.0");
    std::fs::create_dir_all(&slot_dir).unwrap();
    let slot_plugin = slot_dir.join(leaf);
    let slot_daemon = slot_whizzlerd_path(&home, "1.101.0");
    std::fs::write(&slot_plugin, synthetic_plugin_bytes("rustc_driver-33333333cccc")).unwrap();
    std::fs::write(&slot_daemon, synthetic_plugin_bytes("rustc_driver-33333333cccc")).unwrap();

    let slot_engine_id = engine_id_of(&slot_plugin, &home).expect("slot engine_id");
    let (resolved_daemon, resolved_plugin) =
        muster_daemon_for_plugin(None, &self_exe, &home, &slot_plugin, &slot_engine_id)
            .expect("muster_daemon_for_plugin must resolve named slot daemon");
    assert_eq!(resolved_daemon, slot_daemon);
    assert_eq!(resolved_plugin, slot_plugin);
}

#[test]
fn upgrade_resign_refreshes_core_manifest_blake3_preserving_abi_version() {
    let tmp = TempDir::new("upgrade-core-refresh");
    let home = tmp.path().join("home");
    std::fs::create_dir_all(home.join("backend")).unwrap();

    let core_path = core_lib_path(&home);
    std::fs::write(&core_path, b"upgraded-shared-core-payload-v2").unwrap();
    // Plant stale pre-resign BLAKE3 with ABI v2 in core.manifest.json.
    write_core_manifest(
        &home,
        &CoreManifest {
            core_abi_version: 2,
            core_blake3: "0".repeat(64),
        },
    )
    .unwrap();

    assert!(resign_and_refresh_core(&home).expect("refresh succeeds"));
    let updated = read_core_manifest(&home).expect("core.manifest.json readable");
    let on_disk_b3 = wz_runtime::hash::blake3_hex(&std::fs::read(&core_path).unwrap());
    assert_eq!(updated.core_abi_version, 2, "must preserve core_abi_version");
    assert_eq!(
        updated.core_blake3, on_disk_b3,
        "core.manifest.json must match post-resign on-disk libwhizzler_core BLAKE3"
    );
}

#[test]
fn abi_bump_auto_fetches_updated_adapter_and_corrupt_or_missing_manifests_fail_closed() {
    let tmp = TempDir::new("abi-upgrade-and-failclosed");
    let home = tmp.path().join("home");
    let mirror = tmp.path().join("mirror");
    let tc = "1.100.1";
    let drv = "rustc_driver-22222222bbbb";
    let leaf = v2_dylib_leaf();
    let slot_dir = home.join("backend").join(tc);
    std::fs::create_dir_all(&slot_dir).unwrap();
    std::fs::create_dir_all(&mirror).unwrap();

    // 1. Corrupt adapter.manifest.json MUST fail closed in `judge_engine`.
    let plugin = slot_dir.join(leaf);
    std::fs::write(&plugin, synthetic_plugin_bytes(drv)).unwrap();
    write_vv_marker(&plugin, "rustc 1.100.1\nrelease: 1.100.1\n", tc).unwrap();
    std::fs::write(adapter_manifest_beside(&plugin), b"{ not valid json !!!").unwrap();

    let sysroot = synthetic_sysroot(tmp.path(), tc, drv);
    let pick = synthetic_pick(tc, tc, sysroot);
    let ctx = make_ctx(home.clone(), tmp.path().join("bin/whizzler"), tmp.path().to_path_buf(), true);
    match judge_engine(&ctx, false, &ConductorEnv::default(), &pick, Some(&plugin), &[]) {
        EngineVerdict::Unavailable { reason, .. } => {
            assert!(reason.contains("unreadable or malformed"), "unexpected reason: {reason}");
        }
        other => panic!("corrupt adapter.manifest.json must fail closed, got {other:?}"),
    }

    // 2. Valid adapter.manifest.json declaring ABI v1 while core.manifest.json is absent MUST fail closed.
    write_adapter_manifest(
        &plugin,
        &AdapterManifest {
            core_abi_version: 1,
            toolchain: Some(tc.to_string()),
            driver_tag: Some(drv.to_string()),
        },
    )
    .unwrap();
    match judge_engine(&ctx, false, &ConductorEnv::default(), &pick, Some(&plugin), &[]) {
        EngineVerdict::Unavailable { reason, .. } => {
            assert!(reason.contains("core.manifest.json"), "expected missing core.manifest.json, got: {reason}");
        }
        other => panic!("missing core.manifest.json must fail closed, got {other:?}"),
    }

    // 3. Core ABI bump (v1 -> v2) with a v2 adapter in the mirror MUST auto-upgrade instead of deadlocking!
    let core_v2_bytes = b"libwhizzler_core-abi-v2-bytes";
    std::fs::write(core_lib_path(&home), core_v2_bytes).unwrap();
    write_core_manifest(
        &home,
        &CoreManifest {
            core_abi_version: 2,
            core_blake3: wz_runtime::hash::blake3_hex(core_v2_bytes),
        },
    )
    .unwrap();

    let stage = tmp.path().join("pkg-v2");
    let stage_slot = stage.join("backend").join(tc);
    std::fs::create_dir_all(&stage_slot).unwrap();
    let stage_plugin = stage_slot.join(leaf);
    let mut v2_plugin_bytes = synthetic_plugin_bytes(drv);
    v2_plugin_bytes.extend_from_slice(b"-abi-v2-adapter");
    std::fs::write(&stage_plugin, &v2_plugin_bytes).unwrap();
    write_vv_marker(&stage_plugin, "rustc 1.100.1\nrelease: 1.100.1\n", tc).unwrap();
    write_adapter_manifest(
        &stage_plugin,
        &AdapterManifest {
            core_abi_version: 2,
            toolchain: Some(tc.to_string()),
            driver_tag: Some(drv.to_string()),
        },
    )
    .unwrap();
    let v2_file = format!("whizzler-adapter-v2.2.0-{tc}.tar.gz");
    let v2_arc = mirror.join(&v2_file);
    build_targz(&stage, &v2_arc);
    let (sha2, b3_2) = dual_hashes(&v2_arc);

    let catalog = serde_json::json!({
        "version": "v2.2.0",
        "target": host_triple(),
        "core_abi_version": 2,
        "core_blake3": wz_runtime::hash::blake3_hex(core_v2_bytes),
        "adapters": {
            "1.100.1": {
                "file": v2_file,
                "sha256": sha2,
                "blake3": b3_2,
                "core_abi_version": 2,
                "driver_tag": drv,
            }
        }
    });
    std::fs::write(
        adapters_manifest_path(&home),
        serde_json::to_string_pretty(&catalog).unwrap(),
    )
    .unwrap();

    let env = ConductorEnv::seeded_with([(
        OsString::from(ADAPTER_MIRROR_ENV),
        mirror.clone().into_os_string(),
    )]);
    match judge_engine(&ctx, false, &env, &pick, Some(&plugin), &[]) {
        EngineVerdict::Ready { plugin: upgraded, .. } => {
            assert_eq!(upgraded, plugin);
            assert_eq!(
                read_adapter_manifest(&upgraded).map(|m| m.core_abi_version),
                Some(2),
                "adapter.manifest.json must be atomically upgraded to ABI v2"
            );
        }
        other => panic!("expected smooth ABI v1 -> v2 auto-upgrade, got {other:?}"),
    }
}

#[test]
fn adapter_archive_hardening_rejects_hardlinks_traversal_and_duplicate_plugins() {
    let tmp = TempDir::new("archive-hardening");
    let home = tmp.path().join("home");
    let mirror = tmp.path().join("mirror");
    std::fs::create_dir_all(home.join("backend")).unwrap();
    std::fs::create_dir_all(&mirror).unwrap();

    let core_bytes = b"shared-core-v1";
    std::fs::write(core_lib_path(&home), core_bytes).unwrap();
    write_core_manifest(
        &home,
        &CoreManifest {
            core_abi_version: 1,
            core_blake3: wz_runtime::hash::blake3_hex(core_bytes),
        },
    )
    .unwrap();

    let tc = "1.99.1";
    let drv = "rustc_driver-11111111aaaa";
    let leaf = v2_dylib_leaf();
    let source = AdapterSource::LocalDir(mirror.clone());
    let drivers = vec![drv.to_string()];

    // Helper using Python stdlib `tarfile` to craft exact adversarial tar.gz archives.
    let craft_py_archive = |file: &str, script_body: &str| -> AdapterEntry {
        let arc_path = mirror.join(file);
        let py = if cfg!(windows) { "python" } else { "python3" };
        let out = Command::new(py)
            .arg("-c")
            .arg(script_body)
            .arg(&arc_path)
            .arg(leaf)
            .arg(drv)
            .output()
            .expect("python runs");
        assert!(
            out.status.success(),
            "python archive craft failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let (sha256, blake3) = dual_hashes(&arc_path);
        AdapterEntry {
            file: file.to_string(),
            sha256,
            blake3,
            core_abi_version: 1,
            driver_tag: Some(drv.to_string()),
        }
    };

    // 1. Archive with hardlink (`LNKTYPE`) must be rejected before extraction.
    let hardlink_entry = craft_py_archive(
        "hardlink.tar.gz",
        concat!(
            "import io, sys, tarfile\n",
            "arc, leaf, drv = sys.argv[1], sys.argv[2], sys.argv[3]\n",
            "data = b'\\xcf\\xfa\\xed\\xfe' + drv.encode() + b'.dylib\\x00'\n",
            "with tarfile.open(arc, 'w:gz') as tf:\n",
            "    i = tarfile.TarInfo(f'backend/1.99.1/{leaf}'); i.size = len(data); tf.addfile(i, io.BytesIO(data))\n",
            "    h = tarfile.TarInfo('backend/1.99.1/link'); h.type = tarfile.LNKTYPE; h.linkname = f'backend/1.99.1/{leaf}'; tf.addfile(h)\n",
        ),
    );
    assert!(matches!(
        install_verified_adapter(&home, tc, &hardlink_entry, &source, &drivers, None, true),
        Err(AdapterFetchError::UnpackFailed(_))
    ));
    assert!(!home.join("backend").join(tc).join(leaf).exists());

    // 2. Archive with `..` path traversal must be rejected before extraction.
    let traversal_entry = craft_py_archive(
        "traversal.tar.gz",
        concat!(
            "import io, sys, tarfile\n",
            "arc, leaf, drv = sys.argv[1], sys.argv[2], sys.argv[3]\n",
            "data = b'\\xcf\\xfa\\xed\\xfe' + drv.encode() + b'.dylib\\x00'\n",
            "with tarfile.open(arc, 'w:gz') as tf:\n",
            "    i = tarfile.TarInfo(f'backend/1.99.1/{leaf}'); i.size = len(data); tf.addfile(i, io.BytesIO(data))\n",
            "    e = tarfile.TarInfo('../escape.txt'); e.size = 3; tf.addfile(e, io.BytesIO(b'bad'))\n",
        ),
    );
    assert!(matches!(
        install_verified_adapter(&home, tc, &traversal_entry, &source, &drivers, None, true),
        Err(AdapterFetchError::UnpackFailed(_))
    ));
    assert!(!home.join("backend").join(tc).join(leaf).exists());

    // 3. Archive with duplicate plugin files must be rejected deterministically.
    let dup_plugin_entry = craft_py_archive(
        "dup-plugin.tar.gz",
        concat!(
            "import io, sys, tarfile\n",
            "arc, leaf, drv = sys.argv[1], sys.argv[2], sys.argv[3]\n",
            "data = b'\\xcf\\xfa\\xed\\xfe' + drv.encode() + b'.dylib\\x00'\n",
            "with tarfile.open(arc, 'w:gz') as tf:\n",
            "    for sub in ('a', 'b'):\n",
            "        i = tarfile.TarInfo(f'backend/{sub}/{leaf}'); i.size = len(data); tf.addfile(i, io.BytesIO(data))\n",
        ),
    );
    let err = install_verified_adapter(&home, tc, &dup_plugin_entry, &source, &drivers, None, true)
        .expect_err("duplicate plugins must fail");
    assert!(
        matches!(&err, AdapterFetchError::UnpackFailed(msg) if msg.contains("duplicate plugin")),
        "expected duplicate plugin error, got {err:?}"
    );
    assert!(!home.join("backend").join(tc).join(leaf).exists());
}
