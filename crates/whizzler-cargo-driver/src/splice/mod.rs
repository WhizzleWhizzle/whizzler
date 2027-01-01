//! The patch-linker (§2.5): the linker Cargo's rustc is pointed at for dev executables.
//!
//! A cold link runs the real linker and keeps a snapshot plus its manifest. A warm link
//! (same static inputs and rlibs; only object code changed, either the executable's own
//! objects or delta sidecars) patches a private copy of the prepared base and publishes it. A stale rlib (one with a live delta) is never handed to the real
//! linker: the link fails closed with exit 86 and the front end refreshes.

pub(crate) mod archive_pull;
pub mod args;
pub mod image;
#[cfg(unix)]
mod unlinked;

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use whizzler_depot::digest_file;

use crate::envplan::names;
use crate::seams::{JournalEntry, LinkerRedirect, RunCode, RunDirLayout, RunJournal, UnitShape};
use crate::voice::{Voice, cargo_style_row, lines};
use args::{LinkLine, object_key, read_link_line, unfold_link_words};
use image::{SpliceTicket, GraftVerdict, ImageDir, ImageLinks, LinkedRlib, defer_snapshot_if_non_cow, graft_with_rlibs, live_delta, shelf_of};

/// More changed objects than this always means a real link.
pub const PATCH_OBJECT_LIMIT_COUNT: usize = 32;

/// Hosts (= targets) where the patch-linker runs.
pub fn splices_on(host: &str) -> bool {
    matches!(
        host,
        "aarch64-apple-darwin"
            | "x86_64-pc-windows-msvc"
            | "aarch64-pc-windows-msvc"
            | "x86_64-unknown-linux-gnu"
            | "x86_64-unknown-linux-musl"
            | "aarch64-unknown-linux-gnu"
            | "aarch64-unknown-linux-musl"
    )
}

/// The redirect for a dev executable unit; `None` means "link normally".
pub fn redirect_for(shape: &UnitShape<'_>) -> Option<LinkerRedirect> {
    let env = crate::envplan::child::ConductorEnv::inherit();
    redirect_for_with_ld64(shape, &env, None)
}

/// Like [`redirect_for`], coordinating direct macOS `ld64` linking when `direct_ld64`
/// carries a validated `ld` path from `direct_macos_ld64_eligible`.
pub fn redirect_for_with_ld64(
    shape: &UnitShape<'_>,
    env: &crate::envplan::child::ConductorEnv,
    direct_ld64: Option<&Path>,
) -> Option<LinkerRedirect> {
    if !shape.dev_exe || shape.user_linker || shape.opt || shape.stripped || shape.target != shape.host || !splices_on(shape.host) {
        return None;
    }
    let splice_off = match env.get(names::SPLICE_OFF) {
        Some(v) => wz_runtime::conductor::env_registry::flag_is_on(Some(v)),
        None => wz_runtime::conductor::env_registry::flag_is_on(std::env::var_os(names::SPLICE_OFF).as_deref()),
    };
    if splice_off {
        return None;
    }
    // Explicit fast-linker overrides (`--linker lld|wild|mold`) disable the patch-linker,
    // while auto-detected fast linkers (`auto:wild|auto:mold|auto:lld` on Linux and
    // `auto:lld-link` on Windows MSVC) keep splice enabled for dev executables.
    if env.text(names::FAST_LINKER).is_some_and(|v| matches!(v, "lld" | "lld-link" | "wild" | "mold"))
        || env
            .text(names::LINKER)
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "lld" | "lld-link" | "wild" | "mold"))
    {
        return None;
    }
    let self_exe = std::env::current_exe().and_then(std::fs::canonicalize).ok()?;
    if shape.host.contains("-apple-")
        && let Some(ld) = direct_ld64
    {
        let rustc_args = vec![
            format!("-Clinker={}", self_exe.to_str()?),
            "-Clinker-flavor=ld".to_string(),
            "-Clink-arg=-headerpad".to_string(),
            "-Clink-arg=0x200".to_string(),
        ];
        return Some(LinkerRedirect {
            rustc_args,
            env: vec![
                (OsString::from(names::ROLE_LINK), OsString::from("1")),
                (OsString::from(names::REAL_LINKER), ld.to_path_buf().into_os_string()),
            ],
        });
    }
    let inherited;
    let search_env = if env.get(names::PATH).is_some()
        || env.present_value("VCToolsInstallDir").is_some()
        || env.present_value("ProgramFiles").is_some()
        || env.present_value("ProgramFiles(x86)").is_some()
    {
        env
    } else {
        inherited = crate::envplan::child::ConductorEnv::inherit();
        &inherited
    };
    let real = locate_real_linker(shape.host, search_env, &self_exe)?;
    let mut rustc_args = vec![format!("-Clinker={}", self_exe.to_str()?)];
    if shape.host.contains("-apple-") {
        rustc_args.push("-Clink-arg=-Wl,-headerpad,0x200".to_string());
    } else if shape.host.contains("-windows-") {
        rustc_args.push("-Clinker-flavor=msvc".to_string());
    } else if shape.host.contains("-linux-") {
        match env.text(names::FAST_LINKER) {
            Some(names::FAST_LINKER_AUTO_WILD) => rustc_args.push("-Clink-arg=-fuse-ld=wild".to_string()),
            Some(names::FAST_LINKER_AUTO_MOLD) => rustc_args.push("-Clink-arg=-fuse-ld=mold".to_string()),
            Some(names::FAST_LINKER_AUTO_LLD) => rustc_args.push("-Clink-arg=-fuse-ld=lld".to_string()),
            _ => {}
        }
    }
    Some(LinkerRedirect {
        rustc_args,
        env: vec![(OsString::from(names::ROLE_LINK), OsString::from("1")), (OsString::from(names::REAL_LINKER), real.into_os_string())],
    })
}

/// The linker rustc would have run: `cc` on Apple and Linux (whizzler's aliases skipped),
/// MSVC `link.exe` on Windows (never GNU/MSYS coreutils `/usr/bin/link.exe`).
fn locate_real_linker(host: &str, env: &crate::envplan::child::ConductorEnv, self_exe: &Path) -> Option<PathBuf> {
    if host.contains("-apple-") || host.contains("-linux-") {
        return crate::nativecc::alias::seek_real_tool("cc", env, self_exe);
    }
    locate_windows_msvc_linker_for(env, self_exe, host.starts_with("aarch64-"))
}

/// Preferred `(host_dir, target_dir)` subdirectories under `<VCTools>/bin` for MSVC `link.exe`.
/// On Windows ARM64, check native `Hostarm64\arm64` first and fall back to `Hostx64\x64`.
fn msvc_bin_subdirs(arm64_host: bool) -> &'static [(&'static str, &'static str)] {
    if arm64_host {
        &[("Hostarm64", "arm64"), ("Hostx64", "x64")]
    } else {
        &[("Hostx64", "x64")]
    }
}

fn find_msvc_link_in_tools_dir(tools_dir: &Path, arm64_host: bool) -> Option<PathBuf> {
    let bin = tools_dir.join("bin");
    for &(host_dir, target_dir) in msvc_bin_subdirs(arm64_host) {
        let candidate = bin.join(host_dir).join(target_dir).join("link.exe");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Discovers MSVC `link.exe` on Windows in priority order:
/// 1. `VCToolsInstallDir` (`bin/Hostarm64/arm64/link.exe` on ARM64, else `bin/Hostx64/x64/link.exe`),
/// 2. `PATH` entry sitting beside MSVC tools (`lib.exe`, `cl.exe`, or `mspdbcore.dll`),
/// 3. Visual Studio installation (`vswhere.exe`, then `Program Files*/Microsoft Visual Studio`),
/// 4. non-POSIX `link.exe` on `PATH` (skipping Git/MSYS/Cygwin `usr/bin/link.exe`).
#[cfg(test)]
fn locate_windows_msvc_linker(env: &crate::envplan::child::ConductorEnv, self_exe: &Path) -> Option<PathBuf> {
    locate_windows_msvc_linker_for(env, self_exe, cfg!(target_arch = "aarch64"))
}

fn locate_windows_msvc_linker_for(
    env: &crate::envplan::child::ConductorEnv,
    self_exe: &Path,
    arm64_host: bool,
) -> Option<PathBuf> {
    if let Some(tools) = env.present_value("VCToolsInstallDir")
        && let Some(candidate) = find_msvc_link_in_tools_dir(Path::new(tools), arm64_host)
    {
        return Some(candidate);
    }

    let mut fallback_on_path: Option<PathBuf> = None;
    if let Some(path_var) = env.get(names::PATH) {
        let me = std::fs::canonicalize(self_exe).unwrap_or_else(|_| self_exe.to_path_buf());
        for dir in std::env::split_paths(path_var) {
            if dir.as_os_str().is_empty() || crate::nativecc::alias::is_shim_den(&dir, env) {
                continue;
            }
            let Ok(one) = std::env::join_paths([&dir]) else { continue };
            let Some(found) = crate::toolfacts::run::find_on_path("link.exe", Some(&one), env.get(names::PATHEXT)) else {
                continue;
            };
            if std::fs::canonicalize(&found).is_ok_and(|c| c == me) {
                continue;
            }
            if is_msvc_linker_dir(found.parent()) {
                return Some(found);
            }
            if fallback_on_path.is_none() && !looks_like_posix_coreutils_link(&found) {
                fallback_on_path = Some(found);
            }
        }
    }

    if let Some(vs_link) = find_msvc_link_via_visual_studio_cached(env, arm64_host) {
        return Some(vs_link);
    }

    fallback_on_path
}

fn msvc_linker_cache_key(env: &crate::envplan::child::ConductorEnv, arm64_host: bool) -> String {
    let mut h = wz_runtime::conductor::sha256::Sha256::new();
    h.field(b"whizzler-msvc-linker/v1");
    h.field(if arm64_host { b"arm64".as_slice() } else { b"x64".as_slice() });
    for var in ["ProgramFiles", "ProgramFiles(x86)"] {
        let val = env.present_value(var).unwrap_or_default();
        h.field(val.as_encoded_bytes());
    }
    h.hex()
}

fn msvc_linker_cache_path(home: &Path, arm64_host: bool) -> PathBuf {
    let leaf = if arm64_host { "msvc-linker-arm64.v1" } else { "msvc-linker-x64.v1" };
    home.join("cache").join(leaf)
}

fn find_msvc_link_via_visual_studio_cached(
    env: &crate::envplan::child::ConductorEnv,
    arm64_host: bool,
) -> Option<PathBuf> {
    let use_cache = !cfg!(test) && !wz_runtime::conductor::env_registry::flag_is_on(env.get(names::REPROBE));
    if !use_cache {
        return find_msvc_link_via_visual_studio(env, arm64_host);
    }
    let home = env
        .present_value(names::HOME)
        .map(PathBuf::from)
        .unwrap_or_else(whizzler_depot::home_base);
    let cache_path = msvc_linker_cache_path(&home, arm64_host);
    let expected_key = msvc_linker_cache_key(env, arm64_host);
    if let Some(hit) = read_msvc_linker_cache(&cache_path, &expected_key) {
        return Some(hit);
    }
    let found = find_msvc_link_via_visual_studio(env, arm64_host)?;
    write_msvc_linker_cache(&cache_path, &expected_key, &found);
    Some(found)
}

fn read_msvc_linker_cache(cache_path: &Path, expected_key: &str) -> Option<PathBuf> {
    let text = std::fs::read_to_string(cache_path).ok()?;
    let (cached_key, cached_path) = text.split_once('\n')?;
    if cached_key.trim() != expected_key {
        return None;
    }
    let candidate = PathBuf::from(cached_path.trim());
    candidate.is_file().then_some(candidate)
}

fn write_msvc_linker_cache(cache_path: &Path, key: &str, linker: &Path) {
    if let Some(parent) = cache_path.parent() {
        let _ = whizzler_depot::mint_owner_dirs(parent);
    }
    let payload = format!("{key}\n{}\n", linker.display());
    let _ = whizzler_depot::swap_in_owner_note(cache_path, payload.as_bytes());
}

fn is_msvc_linker_dir(dir: Option<&Path>) -> bool {
    let Some(dir) = dir else { return false };
    ["lib.exe", "cl.exe", "mspdbcore.dll"].iter().any(|peer| dir.join(peer).is_file())
}

fn looks_like_posix_coreutils_link(path: &Path) -> bool {
    let comps: Vec<String> = path
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(str::to_ascii_lowercase))
        .collect();
    let has_usr_bin = comps.windows(2).any(|w| w[0] == "usr" && w[1] == "bin");
    let has_posix_root = comps.iter().any(|c| {
        matches!(
            c.as_str(),
            "git" | "msys" | "msys32" | "msys64" | "cygwin" | "cygwin64" | "mingw" | "mingw32" | "mingw64"
        )
    });
    has_usr_bin || has_posix_root
}

fn find_msvc_link_via_visual_studio(env: &crate::envplan::child::ConductorEnv, arm64_host: bool) -> Option<PathBuf> {
    let pf_x86 = env.present_value("ProgramFiles(x86)").map(PathBuf::from);
    let pf_64 = env.present_value("ProgramFiles").map(PathBuf::from);

    if let Some(root) = &pf_x86 {
        let vswhere = root.join("Microsoft Visual Studio").join("Installer").join("vswhere.exe");
        if vswhere.is_file() {
            let components: &[&str] = if arm64_host {
                &[
                    "Microsoft.VisualStudio.Component.VC.Tools.ARM64",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                ]
            } else {
                &["Microsoft.VisualStudio.Component.VC.Tools.x86.x64"]
            };
            for &component in components {
                let mut cmd = Command::new(&vswhere);
                cmd.args([
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    component,
                    "-property",
                    "installationPath",
                ]);
                if let Ok(out) = crate::toolfacts::run::run_bounded(&mut cmd, std::time::Duration::from_secs(5))
                    && out.status.success()
                {
                    let text = String::from_utf8_lossy(&out.stdout);
                    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
                        if let Some(found) = find_msvc_link_in_vs_install(Path::new(line), arm64_host) {
                            return Some(found);
                        }
                    }
                }
            }
        }
    }

    for pf in [pf_64, pf_x86].into_iter().flatten() {
        let vs_root = pf.join("Microsoft Visual Studio");
        let Ok(years) = std::fs::read_dir(&vs_root) else { continue };
        let mut year_dirs: Vec<PathBuf> = years.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
        year_dirs.sort_by(|a, b| b.file_name().cmp(&a.file_name()));
        for year in year_dirs {
            let Ok(editions) = std::fs::read_dir(&year) else { continue };
            let mut ed_dirs: Vec<PathBuf> = editions.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            ed_dirs.sort();
            for ed in ed_dirs {
                if let Some(found) = find_msvc_link_in_vs_install(&ed, arm64_host) {
                    return Some(found);
                }
            }
        }
    }
    None
}

fn find_msvc_link_in_vs_install(install_root: &Path, arm64_host: bool) -> Option<PathBuf> {
    let default_ver = install_root
        .join("VC")
        .join("Auxiliary")
        .join("Build")
        .join("Microsoft.VCToolsVersion.default.txt");
    if let Ok(ver) = std::fs::read_to_string(&default_ver) {
        let ver = ver.trim();
        if !ver.is_empty() {
            let ver_dir = install_root.join("VC").join("Tools").join("MSVC").join(ver);
            if let Some(candidate) = find_msvc_link_in_tools_dir(&ver_dir, arm64_host) {
                return Some(candidate);
            }
        }
    }
    let msvc_dir = install_root.join("VC").join("Tools").join("MSVC");
    let entries = std::fs::read_dir(&msvc_dir).ok()?;
    let mut versions: Vec<(Vec<u64>, PathBuf)> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .map(|p| {
            let key = p
                .file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.split('.').map(|part| part.parse::<u64>().unwrap_or(0)).collect())
                .unwrap_or_default();
            (key, p)
        })
        .collect();
    versions.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, ver_dir) in versions {
        if let Some(candidate) = find_msvc_link_in_tools_dir(&ver_dir, arm64_host) {
            return Some(candidate);
        }
    }
    None
}

/// Runs as the linker Cargo's rustc was pointed at.
pub fn run(args: Vec<OsString>) -> RunCode {
    let voice = Voice::for_stderr();
    let Some(real) = std::env::var_os(names::REAL_LINKER).filter(|v| !v.is_empty()).map(PathBuf::from) else {
        return voice.failure(&lines::real_tool_missing(if cfg!(windows) { "link.exe" } else { "cc" }));
    };
    let msvc = cfg!(windows);
    let Some(words) = unfold_link_words(&args, msvc) else {
        return link_for_real(&real, &args, None);
    };
    let line = read_link_line(words, msvc);
    let Some(output) = line.output.clone().map(|o| image::absolute(&o)) else {
        return link_for_real(&real, &args, None);
    };
    // Build scripts run once per change; a snapshot of them is never patched.
    if output.file_name().is_some_and(|n| n.to_string_lossy().starts_with("build_script_")) {
        return link_for_real(&real, &args, None);
    }
    splice_link(&voice, &real, &args, &line, &output)
}

/// What the current inputs look like against the manifest.
struct InputsNow {
    statics: String,
    objects: Vec<(String, String)>,
    /// The path of each object key on this link line.
    object_paths: std::collections::BTreeMap<String, PathBuf>,
    rlibs: Vec<LinkedRlib>,
    deltas: Vec<(PathBuf, PathBuf, Vec<String>)>,
}

impl InputsNow {
    /// The objects whose bytes differ from the snapshot's link, against the recorded
    /// `(key, sha)` pairs; `None` when an object was added or removed.
    fn reworked_objects(&self, recorded: &[(String, String)]) -> Option<Vec<PathBuf>> {
        let before: std::collections::BTreeMap<&str, &str> = recorded.iter().map(|(k, s)| (k.as_str(), s.as_str())).collect();
        if before.len() != self.objects.len() {
            return None;
        }
        let mut reworked = Vec::new();
        for (key, sha) in &self.objects {
            let was = before.get(key.as_str())?;
            if *was != sha.as_str() {
                reworked.push(self.object_paths.get(key)?.clone());
            }
        }
        Some(reworked)
    }
}

type SurveyedObjects = (Vec<(String, String)>, std::collections::BTreeMap<String, PathBuf>);
type LiveDelta = (PathBuf, PathBuf, Vec<String>);

fn survey_objects(line: &LinkLine) -> Option<SurveyedObjects> {
    let mut objects = Vec::with_capacity(line.objects.len());
    let mut object_paths = std::collections::BTreeMap::new();
    for obj in &line.objects {
        let (sha, _) = digest_file(obj).ok()?;
        let key = object_key(obj);
        object_paths.insert(key.clone(), obj.clone());
        objects.push((key, sha.as_str().to_string()));
    }
    if object_paths.len() != objects.len() {
        // Two objects share a key: compare by full path (no snapshot will line up).
        object_paths = line.objects.iter().map(|o| (o.to_string_lossy().into_owned(), o.clone())).collect();
        for ((key, _), obj) in objects.iter_mut().zip(&line.objects) {
            *key = obj.to_string_lossy().into_owned();
        }
    }
    objects.sort();
    Some((objects, object_paths))
}

fn survey_rlibs_and_deltas(line: &LinkLine) -> (Vec<LinkedRlib>, Vec<LiveDelta>) {
    let mut rlibs: Vec<LinkedRlib> =
        line.rlibs.iter().map(|r| LinkedRlib::capture(image::absolute(r))).collect();
    rlibs.sort_by(|a, b| a.path.cmp(&b.path));
    let deltas = line.rlibs.iter().filter_map(|r| live_delta(r).map(|(obj, roots)| (image::absolute(r), obj, roots))).collect();
    (rlibs, deltas)
}

fn splice_link(voice: &Voice, real: &Path, raw: &[OsString], line: &LinkLine, output: &Path) -> RunCode {
    let started = Instant::now();
    // The executable's own crate was just compiled in full: its own delta is obsolete.
    let own = image::delta_sidecars(output);
    let _ = std::fs::remove_file(&own.object);
    let _ = std::fs::remove_file(&own.roots);
    let dir = ImageDir::of(output);
    let statics = line.static_print(real);
    #[cfg(unix)]
    let statics = if cfg!(any(
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "linux", any(target_arch = "aarch64", target_arch = "x86_64")),
    )) {
        unlinked::link_stamp(statics, &line.words)
    } else {
        statics
    };
    let (rlibs, deltas) = survey_rlibs_and_deltas(line);
    // Check whether a matching prior snapshot exists BEFORE SHA-256 hashing every `.rcgu.o`.
    // On cold links (or when statics/rlibs changed), we overlap object hashing with `link_for_real`
    // so hashing never blocks the critical path.
    let prior = ImageLinks::read(&dir)
        .filter(|m| m.output == output && m.statics == statics && m.rlibs.len() == rlibs.len()
            && sorted(m.rlibs.clone()).iter().zip(&rlibs).all(|(old, new)| old.matches(new)));
    let Some(prior) = prior else {
        return link_cold(voice, real, raw, line, output, &dir, statics, rlibs, None, deltas, "the link inputs changed");
    };
    let Some((objects, object_paths)) = survey_objects(line) else {
        return link_cold(voice, real, raw, line, output, &dir, statics, rlibs, None, deltas, "an input could not be read");
    };
    let now = InputsNow { statics, objects, object_paths, rlibs, deltas };
    // Same static inputs and rlibs as the snapshot: only object code may differ. Deltas
    // patch the snapshot; the executable's own changed objects join them only when a
    // delta is live (a real link would take a stale rlib), and the image then strays
    // from the snapshot until the next real link (see `ImageDir::strayed`).
    let Some(reworked) = now.reworked_objects(&prior.objects) else {
        return link_cold(voice, real, raw, line, output, &dir, now.statics, now.rlibs, Some(now.objects), now.deltas, "the link inputs changed");
    };
    if now.deltas.is_empty() && !reworked.is_empty() {
        // Nothing stale: a real link keeps the snapshot equal to the executable's baseline.
        return link_cold(voice, real, raw, line, output, &dir, now.statics, now.rlibs, Some(now.objects), Vec::new(), "the executable's own code changed");
    }
    if now.deltas.iter().any(|(_, _, roots)| roots.is_empty()) {
        return refuse_patch_link(voice, output, &now.deltas, "a delta names no roots");
    }
    // Preserve the complete stale list for refusal even if this image omits a library.
    let (mut objects, roots) = image::library_inputs(output, now.deltas.clone(), &reworked);
    let strays = !reworked.is_empty();
    objects.extend(reworked);
    if objects.len() > PATCH_OBJECT_LIMIT_COUNT {
        let too_many = format!("more than {PATCH_OBJECT_LIMIT_COUNT} changed objects");
        return refuse_patch_link(voice, output, &now.deltas, &too_many);
    }
    let require_unwind = knob_on(names::GEN_EH) || knob_on(crate::hotedit::SPLICE_HARNESS_ENV)
        || links_rust_test_crate(line);
    let rlib_paths: Vec<PathBuf> = now.rlibs.iter().map(|r| r.path.clone()).collect();
    match graft_with_rlibs(&dir, output, &objects, &roots, &rlib_paths, require_unwind) {
        GraftVerdict::Patched { image, roots } => {
            if let Err(e) = crate::chores::deploy::swap_into_place(&image, output) {
                let _ = std::fs::remove_file(&image);
                return refuse_patch_link(voice, output, &now.deltas, &format!("cannot publish the patched executable ({e})"));
            }
            dir.note_strayed(strays);
            refresh_fast_bin_stamp(output);
            if knob_on(names::SPLICE_REPORT) {
                let (verb, rest) =
                    lines::status_patch_linked(&shown_bin(output), objects.len(), roots, started.elapsed().as_millis() as u64);
                report_line(voice, verb, &rest);
            }
            RunCode::OK
        }
        GraftVerdict::Refused(why) if now.deltas.is_empty() => {
            link_cold(voice, real, raw, line, output, &dir, now.statics, now.rlibs, Some(now.objects), Vec::new(), &why)
        }
        GraftVerdict::Refused(why) => refuse_patch_link(voice, output, &now.deltas, &why),
    }
}

fn sorted(mut rlibs: Vec<LinkedRlib>) -> Vec<LinkedRlib> {
    rlibs.sort_by(|a, b| a.path.cmp(&b.path));
    rlibs
}

/// A real link, unless a stale rlib would go into it (then exit 86).
#[allow(clippy::too_many_arguments)]
fn link_cold(
    voice: &Voice,
    real: &Path,
    raw: &[OsString],
    line: &LinkLine,
    output: &Path,
    dir: &ImageDir,
    statics: String,
    rlibs: Vec<LinkedRlib>,
    hashed_objects: Option<Vec<(String, String)>>,
    deltas: Vec<(PathBuf, PathBuf, Vec<String>)>,
    why: &str,
) -> RunCode {
    if !deltas.is_empty() {
        return refuse_patch_link(voice, output, &deltas, why);
    }
    dir.forget();
    let (code, objects) = if let Some(objects) = hashed_objects {
        (link_for_real(real, raw, cfg!(windows).then_some(dir.map.as_path())), Some(objects))
    } else {
        // Overlap `.rcgu.o` SHA-256 hashing with the real linker so cold-link snapshot
        // recording adds zero wall-clock latency while remaining 100% synchronous before exit.
        std::thread::scope(|s| {
            let hash_handle = s.spawn(|| survey_objects(line).map(|(objs, _)| objs));
            let code = link_for_real(real, raw, cfg!(windows).then_some(dir.map.as_path()));
            let objects = hash_handle.join().ok().flatten();
            (code, objects)
        })
    };
    if code != RunCode::OK {
        return code;
    }
    let Some(objects) = objects else {
        if knob_on(names::SPLICE_REPORT) || knob_on("WHIZZLER_DELTA_TRACE") {
            voice.note(&format!("splice snapshot skipped for {}: could not hash link objects", shown_bin(output)));
        }
        return code;
    };
    let links = ImageLinks {
        output: output.to_path_buf(),
        statics,
        objects,
        rlibs: rlibs.clone(),
        cold_compile: knob_on(names::SPLICE_COLD),
        snap_stamp: String::new(),
    };
    if let Err(e) = defer_snapshot_if_non_cow(dir, output, links) {
        if knob_on(names::SPLICE_REPORT) || knob_on("WHIZZLER_DELTA_TRACE") {
            voice.note(&format!("splice snapshot failed for {}: {e}", shown_bin(output)));
        }
        return code;
    }
    let shelf = shelf_of(output);
    let shelf_canon = std::fs::canonicalize(&shelf).unwrap_or_else(|_| shelf.clone());
    let under_shelf = |p: &Path| {
        p.starts_with(&shelf)
            || std::fs::canonicalize(p).is_ok_and(|c| c.starts_with(&shelf_canon))
    };
    let record = SpliceTicket {
        output: output.to_path_buf(),
        rlibs: rlibs.iter().map(|r| r.path.clone()).filter(|p| under_shelf(p)).collect(),
        prev_bin: dir.snap.clone(),
        prep_bin: Some(dir.prepared.clone()),
        target: resolve_ticket_target(line, output),
        setup: std::env::var(names::SETUP_PRINT_ID).unwrap_or_default(),
        stamp: crate::pool::berth::artifact_stamp(output),
    };
    if let Err(e) = record.write()
        && (knob_on(names::SPLICE_REPORT) || knob_on("WHIZZLER_DELTA_TRACE"))
    {
        voice.note(&format!("splice ticket write failed for {}: {e}", shown_bin(output)));
    }
    spawn_stager(&dir.snap, &dir.prepared);
    code
}

/// Resolves `SpliceTicket.target` from Cargo's environment and harness metadata.
/// Regular `bin`/`example` targets keep `CARGO_BIN_NAME`; `--test` harnesses (flagged
/// via `__WHIZZLER_SPLICE_HARNESS=1` or linking sysroot `libtest-*.rlib` without
/// `CARGO_BIN_NAME`) are tagged with `"test:<name>"` using `CARGO_BIN_NAME`,
/// `CARGO_CRATE_NAME`, or the output binary stem so `hotedit` patches them in place.
fn resolve_ticket_target(line: &LinkLine, output: &Path) -> Option<String> {
    let bin_name = std::env::var("CARGO_BIN_NAME").ok().filter(|n| !n.is_empty());
    let crate_name = std::env::var(names::CARGO_CRATE_NAME).ok().filter(|n| !n.is_empty());
    let is_harness = knob_on(crate::hotedit::SPLICE_HARNESS_ENV) || (bin_name.is_none() && links_rust_test_crate(line));
    ticket_target_for(is_harness, bin_name.as_deref(), crate_name.as_deref(), output)
}

fn links_rust_test_crate(line: &LinkLine) -> bool {
    line.rlibs.iter().any(|r| {
        r.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("libtest-") && n.ends_with(".rlib"))
    })
}

fn ticket_target_for(is_harness: bool, bin_name: Option<&str>, crate_name: Option<&str>, output: &Path) -> Option<String> {
    if !is_harness {
        return bin_name.map(str::to_string);
    }
    let name = bin_name
        .or(crate_name)
        .map(str::to_string)
        .or_else(|| output.file_stem().map(|s| s.to_string_lossy().into_owned()).filter(|s| !s.is_empty()))?;
    Some(format!("{}{name}", crate::hotedit::HARNESS_TARGET_PREFIX))
}

/// Runs the real linker with the marker variables removed; returns its exit code.
fn link_for_real(real: &Path, raw: &[OsString], map: Option<&Path>) -> RunCode {
    let mut cmd = Command::new(real);
    cmd.args(raw);
    if let Some(map) = map {
        let _ = std::fs::create_dir_all(map.parent().unwrap_or(Path::new(".")));
        cmd.arg(format!("/MAP:{}", map.display()));
    }
    cmd.env_remove(names::ROLE_LINK)
        .env_remove(names::REAL_LINKER)
        .env_remove(names::SPLICE_COLD)
        .env_remove(crate::hotedit::SPLICE_HARNESS_ENV);
    match cmd.status() {
        Ok(status) => RunCode::from_child_exit(status),
        Err(e) => {
            Voice::for_stderr().say_error(&lines::spawn_failed(real, &e.to_string()));
            RunCode::TOOL_MISSING
        }
    }
}

/// §2.5 step 4: delete the stale rlibs and their sidecars, record them, exit 86.
fn refuse_patch_link(voice: &Voice, output: &Path, stale: &[(PathBuf, PathBuf, Vec<String>)], why: &str) -> RunCode {
    refuse_patch_link_into(voice, output, stale, why, RunDirLayout::read_from_env().as_ref())
}

fn refuse_patch_link_into(
    voice: &Voice,
    output: &Path,
    stale: &[(PathBuf, PathBuf, Vec<String>)],
    why: &str,
    layout: Option<&RunDirLayout>,
) -> RunCode {
    let mut listed = String::new();
    for (rlib, _, _) in stale {
        image::drop_sidecars(rlib);
        let _ = std::fs::remove_file(rlib);
        listed.push_str(&format!("{}\n", rlib.display()));
    }
    if let Some(layout) = layout {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&layout.delta_dropped) {
            let _ = f.write_all(listed.as_bytes());
        }
    }
    voice.say_note(&lines::delta_failed_closed(&shown_bin(output), why, stale.len()));
    RunCode::DELTA_FAIL_CLOSED
}

/// The Cargo name of the executable when known, else its file name.
fn shown_bin(output: &Path) -> String {
    std::env::var("CARGO_BIN_NAME")
        .ok()
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| output.file_name().map(|l| l.to_string_lossy().into_owned()).unwrap_or_default())
}

/// Rustc hides a linker's stderr on success, so the line also goes to the session log
/// and the front end echoes it after the build.
fn report_line(voice: &Voice, verb: &str, rest: &str) {
    match RunJournal::read_from_env() {
        Some(log) => log.append(&JournalEntry::Echo { line: &cargo_style_row(verb, rest, false) }),
        None => voice.status(verb, rest),
    }
}

fn knob_on(name: &str) -> bool {
    wz_runtime::conductor::env_registry::flag_is_on(std::env::var_os(name).as_deref())
}

fn refresh_fast_bin_stamp(output: &Path) {
    let path = image::fast_bin_path(output);
    if let Some(mut record) = std::fs::read_to_string(&path).ok().and_then(|t| SpliceTicket::parse(&t)) {
        record.stamp = crate::pool::berth::artifact_stamp(output);
        let _ = record.write();
    }
}

/// Starts `whizzler __stage-base <snap> <prepared>` detached, with no inherited stdio.
pub fn spawn_stager(snap: &Path, prepared: &Path) {
    // A unit-test process is not the whizzler binary and cannot stage anything.
    if cfg!(test) {
        return;
    }
    let Ok(me) = std::env::current_exe() else { return };
    let mut cmd = Command::new(me);
    cmd.arg(crate::routing::MODE_STAGE_BASE).arg(snap).arg(prepared);
    cmd.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
    for marker in [names::ROLE_LINK, names::REAL_LINKER, names::ROLE_WRAPPER, names::ROLE_RUSTDOC, names::ROLE_CC] {
        cmd.env_remove(marker);
    }
    let _ = crate::pool::launch::spawn_detached_best_effort(&mut cmd);
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod harness_ticket_tests {
    use super::*;

    #[test]
    fn harness_ticket_target_falls_back_to_crate_or_stem_and_marks_harnesses() {
        let out = Path::new("/t/debug/deps/gear-1a2b");
        assert_eq!(ticket_target_for(false, Some("app"), Some("app"), out).as_deref(), Some("app"));
        assert_eq!(ticket_target_for(false, None, Some("gear"), out), None);
        assert_eq!(ticket_target_for(true, None, Some("gear"), out).as_deref(), Some("test:gear"));
        assert_eq!(ticket_target_for(true, Some("rg"), Some("rg"), out).as_deref(), Some("test:rg"));
        assert_eq!(ticket_target_for(true, None, None, out).as_deref(), Some("test:gear-1a2b"));

        let line_with_test = LinkLine {
            rlibs: vec![PathBuf::from("/sysroot/lib/libtest-0123456789abcdef.rlib")],
            ..LinkLine::default()
        };
        assert!(links_rust_test_crate(&line_with_test));
        let line_without_test = LinkLine {
            rlibs: vec![PathBuf::from("/t/debug/deps/libgear-1.rlib")],
            ..LinkLine::default()
        };
        assert!(!links_rust_test_crate(&line_without_test));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn splice_redirect_with_direct_ld64_sets_real_linker_and_raw_headerpad() {
        use crate::envplan::child::ConductorEnv;

        let shape = UnitShape {
            target: "aarch64-apple-darwin",
            host: "aarch64-apple-darwin",
            dev_exe: true,
            user_linker: false,
            opt: false,
            stripped: false,
        };
        let ld = Path::new("/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/ld");
        let env = ConductorEnv::default();

        let redirect = redirect_for_with_ld64(&shape, &env, Some(ld)).expect("direct ld64 splice redirect");
        assert!(redirect.rustc_args.iter().any(|a| a.starts_with("-Clinker=")));
        assert!(redirect.rustc_args.contains(&"-Clinker-flavor=ld".to_string()));
        assert!(!redirect.rustc_args.iter().any(|a| a.contains("-syslibroot") || a.contains("-lSystem")), "{:?}", redirect.rustc_args);
        let hp_idx = redirect
            .rustc_args
            .iter()
            .position(|a| a == "-Clink-arg=-headerpad")
            .expect("raw -headerpad");
        assert_eq!(redirect.rustc_args.get(hp_idx + 1).map(String::as_str), Some("-Clink-arg=0x200"));
        assert!(!redirect.rustc_args.iter().any(|a| a.contains("-Wl,")), "{:?}", redirect.rustc_args);
        assert!(redirect.env.contains(&(OsString::from(names::ROLE_LINK), OsString::from("1"))));
        assert!(redirect.env.contains(&(OsString::from(names::REAL_LINKER), ld.as_os_str().to_os_string())));

        // When `direct_ld64` is `None`, falls back to `cc` + `-Wl,-headerpad,0x200`.
        let fallback = redirect_for_with_ld64(&shape, &env, None).expect("fallback cc splice redirect");
        assert!(fallback.rustc_args.contains(&"-Clink-arg=-Wl,-headerpad,0x200".to_string()));
        assert!(!fallback.rustc_args.contains(&"-Clinker-flavor=ld".to_string()));

        // `WHIZZLER_SPLICE_OFF=1` disables splice redirect even when direct ld64 is eligible.
        let off_env = ConductorEnv::from_text_pairs(&[(names::SPLICE_OFF, "1")]);
        assert!(redirect_for_with_ld64(&shape, &off_env, Some(ld)).is_none());
    }

    #[test]
    fn msvc_linker_cache_roundtrips_and_invalidates_on_missing_binary_or_key() {
        let base = crate::chores::burrow::scratch_den("msvc-link-cache");
        let cache_path = msvc_linker_cache_path(&base, false);
        let fake_link = base.join("link.exe");
        std::fs::write(&fake_link, b"mz").unwrap();
        let env_a = crate::envplan::child::ConductorEnv::from_text_pairs(&[("ProgramFiles", r"C:\PF")]);
        let env_b = crate::envplan::child::ConductorEnv::from_text_pairs(&[("ProgramFiles", r"D:\PF")]);
        let key_a = msvc_linker_cache_key(&env_a, false);
        let key_b = msvc_linker_cache_key(&env_b, false);
        assert_ne!(key_a, key_b);
        write_msvc_linker_cache(&cache_path, &key_a, &fake_link);
        assert_eq!(read_msvc_linker_cache(&cache_path, &key_a), Some(fake_link.clone()));
        assert_eq!(read_msvc_linker_cache(&cache_path, &key_b), None);
        std::fs::remove_file(&fake_link).unwrap();
        assert_eq!(read_msvc_linker_cache(&cache_path, &key_a), None);
        let _ = std::fs::remove_dir_all(&base);
    }
}
