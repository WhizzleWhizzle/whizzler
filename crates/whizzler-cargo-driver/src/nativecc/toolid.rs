//! The compiler identity (§2.2 key rows 1-4): the resolved binary and its stat, the
//! `-v` banner under `LC_ALL=C` with every config file it names, the stat of `cc1`,
//! `cc1plus` and `as` off macOS, and the SDK for Apple shims and `.xctoolchain`
//! compilers. The same text is what `whizzler-cc-id` prints for ccache.
//!
//! Working the identity out costs a `-v` spawn (and more off macOS), so the answer is
//! memoized in `$WHIZZLER_HOME/cache/cc-answers/` ([`sight_tool_print`]): keyed by the
//! compiler path and stat, the probe-relevant environment and the command-line
//! sysroot, and voided when any file the identity was read from changes.

use std::ffi::OsStr;
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use whizzler_depot::digest_file;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::keys::Keyer;
use crate::nativecc::answerbook::{answer_shelf_of, file_answer_sheet, fold_heard_env, recall_answer_sheet, reprobe_wanted, AnswerSheet, PeekGrain};
use crate::toolfacts::run::find_on_path;

/// Bound on every identity probe spawn.
const PROBE_WAIT: Duration = Duration::from_secs(60);
/// Version tag of the identity memo key.
const TOOLPRINT_MEMO_TAG: &str = "whizzler-cc-toolprint-memo/k2";
/// File kind of an identity answer.
const TOOLPRINT_SHEET_KIND: &str = "tool";
/// Where `xcode-select` keeps the active developer directory (the `/usr/bin` shims follow it).
const XCODE_SELECT_SPOTS: [&str; 2] = ["/var/db/xcode_select_link", "/usr/share/xcode-select/xcode_dir_path"];

/// Runs a probe to the end, killing it after `limit`. Unlike a polling wait, the
/// answer is taken the moment the probe closes its pipes and exits.
pub fn tethered_output(cmd: &mut Command, limit: Duration) -> std::io::Result<Output> {
    let mut child = cmd.stderr(Stdio::piped()).stdout(Stdio::piped()).stdin(Stdio::null()).spawn()?;
    let pid = child.id();
    // `true` once the child is reaped: the watchdog never signals a recycled pid.
    let reaped = Arc::new(Mutex::new(false));
    let (cancel, cancelled) = std::sync::mpsc::channel::<()>();
    let watchdog = {
        let reaped = Arc::clone(&reaped);
        std::thread::spawn(move || {
            if cancelled.recv_timeout(limit) != Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
                return false;
            }
            let guard = reaped.lock().unwrap_or_else(|p| p.into_inner());
            if !*guard && let Ok(pid) = libc::pid_t::try_from(pid) {
                // SAFETY: the child has not been reaped, so `pid` is still ours.
                unsafe { libc::kill(pid, libc::SIGKILL) };
            }
            true
        })
    };
    let (stdout, stderr) = drain_pipes(&mut child);
    let status = loop {
        let mut guard = reaped.lock().unwrap_or_else(|p| p.into_inner());
        match child.try_wait() {
            Ok(Some(status)) => {
                *guard = true;
                break Ok(status);
            }
            Ok(None) => {}
            Err(e) => {
                *guard = true;
                break Err(e);
            }
        }
        drop(guard);
        std::thread::sleep(Duration::from_micros(200));
    };
    drop(cancel);
    let fired = watchdog.join().unwrap_or(false);
    let status = status?;
    if fired {
        return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, format!("it did not finish within {} s", limit.as_secs())));
    }
    Ok(Output { status, stdout, stderr })
}

/// Reads a child's stdout and stderr to the end together (stdout on a scoped thread),
/// so neither pipe can fill up and stall it. A read error keeps what had arrived.
pub(crate) fn drain_pipes(child: &mut Child) -> (Vec<u8>, Vec<u8>) {
    fn soak(pipe: Option<impl Read>) -> Vec<u8> {
        let mut bytes = Vec::new();
        if let Some(mut pipe) = pipe {
            pipe.read_to_end(&mut bytes).ok();
        }
        bytes
    }
    let (out, err) = (child.stdout.take(), child.stderr.take());
    std::thread::scope(|scope| {
        let side = scope.spawn(move || soak(out));
        let err_bytes = soak(err);
        (side.join().unwrap_or_default(), err_bytes)
    })
}

/// What identifies one compiler.
#[derive(Clone, Debug)]
pub struct ToolPrint {
    /// Deterministic text: one fact per line.
    pub text: String,
    /// The SDK roots covered by `text` (headers under them are not hashed).
    pub sdk_roots: Vec<PathBuf>,
    /// GCC (looks for `<header>.gch` next to every include).
    pub gnu: bool,
}

impl ToolPrint {
    /// True when the recorded `-v` banner identifies Clang (Apple Clang or LLVM Clang).
    pub fn is_clang(&self) -> bool {
        !self.gnu
            && self.banner_text().is_some_and(|banner| {
                let lower = banner.to_ascii_lowercase();
                lower.contains("clang version") || lower.contains("apple clang")
            })
    }

    /// True when the recorded `-v` banner identifies GCC or Clang (both support
    /// `-fdebug-prefix-map=old=new`).
    pub fn is_gcc_or_clang(&self) -> bool {
        self.gnu || self.is_clang()
    }

    fn banner_text(&self) -> Option<&str> {
        let (_, rest) = self.text.split_once("\nbanner\n")?;
        let mut offset = 0usize;
        for line in rest.lines() {
            if line.starts_with("config ")
                || line.starts_with("installed ")
                || line.starts_with("part ")
                || line.starts_with("sdk ")
                || line.starts_with("resource-include ")
            {
                return Some(&rest[..offset]);
            }
            offset += line.len() + 1;
        }
        Some(rest)
    }
}

/// `stat` line fields of a file, following symlinks.
fn stat_line(path: &Path) -> Result<String, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
    Ok(format!(
        "{} {} {} {}.{} {}.{}",
        meta.dev(),
        meta.ino(),
        meta.size(),
        meta.mtime(),
        meta.mtime_nsec(),
        meta.ctime(),
        meta.ctime_nsec()
    ))
}

fn probe_raw(real: &Path, words: &[&str], env: &ConductorEnv) -> Result<Output, String> {
    let mut cmd = Command::new(real);
    cmd.args(words);
    env.apply(&mut cmd);
    cmd.env("LC_ALL", "C");
    let out = tethered_output(&mut cmd, PROBE_WAIT).map_err(|e| format!("`{} {}` failed: {e}", real.display(), words.join(" ")))?;
    if !out.status.success() {
        return Err(format!("`{} {}` exited with {}", real.display(), words.join(" "), out.status));
    }
    Ok(out)
}

fn probe_output(real: &Path, words: &[&str], env: &ConductorEnv) -> Result<String, String> {
    let out = probe_raw(real, words, env)?;
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    Ok(text)
}

fn probe_stdout(real: &Path, words: &[&str], env: &ConductorEnv) -> Result<String, String> {
    let out = probe_raw(real, words, env)?;
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Non-root toolchain prefix of a compiler binary (e.g. `.../usr/bin/clang` -> `.../usr`).
fn toolchain_prefix_of_bin(bin: &Path) -> Option<PathBuf> {
    let prefix = bin.parent()?.parent()?;
    // Never treat `/` as a compiler toolchain prefix.
    prefix.parent()?;
    Some(prefix.to_path_buf())
}

/// True when `real_inc` sits under `<prefix>/lib*/.../clang/.../include`.
fn is_clang_resource_include_under(real_inc: &Path, prefix: &Path) -> bool {
    let Ok(rel) = real_inc.strip_prefix(prefix) else {
        return false;
    };
    let mut comps = rel.components();
    let Some(Component::Normal(first)) = comps.next() else {
        return false;
    };
    let Some(first_str) = first.to_str() else {
        return false;
    };
    if !matches!(first_str, "lib" | "lib32" | "lib64" | "libx32" | "libexec") {
        return false;
    }
    let mut saw_clang = false;
    let mut last: Option<&OsStr> = None;
    for comp in comps {
        let Component::Normal(part) = comp else {
            return false;
        };
        if part == "clang" {
            saw_clang = true;
        }
        last = Some(part);
    }
    saw_clang && last == Some(OsStr::new("include"))
}

/// Resolves Clang's builtin resource include directory (`<resource-dir>/include`), returning
/// `(raw_include, canonical_include)` only when it exists on disk and belongs to the
/// fingerprinted compiler binary's toolchain tree.
fn clang_builtin_include_dir(
    resource_dir: &Path,
    canonical_compiler: &Path,
    installed_dir: Option<&Path>,
    installed_clang_fingerprinted: bool,
) -> Option<(PathBuf, PathBuf)> {
    let raw_text = resource_dir.to_str()?;
    if raw_text.is_empty() || raw_text.contains(['\n', '\r']) || !resource_dir.is_absolute() {
        return None;
    }
    let raw_inc = resource_dir.join("include");
    if !raw_inc.is_dir() {
        return None;
    }
    let real_inc = std::fs::canonicalize(&raw_inc).ok()?;
    if !real_inc.is_dir() {
        return None;
    }
    let mut prefixes = Vec::new();
    if let Some(p) = toolchain_prefix_of_bin(canonical_compiler) {
        prefixes.push(p);
    }
    if installed_clang_fingerprinted
        && let Some(dir) = installed_dir
        && dir.is_absolute()
    {
        let installed_clang = dir.join("clang");
        if let Some(p) = toolchain_prefix_of_bin(&installed_clang) {
            prefixes.push(p);
        }
        if let Ok(real_clang) = std::fs::canonicalize(&installed_clang)
            && let Some(p) = toolchain_prefix_of_bin(&real_clang)
        {
            prefixes.push(p);
        }
        if let Ok(real_dir) = std::fs::canonicalize(dir)
            && let Some(p) = real_dir.parent().filter(|p| p.parent().is_some())
        {
            prefixes.push(p.to_path_buf());
        }
    }
    prefixes
        .iter()
        .any(|prefix| is_clang_resource_include_under(&real_inc, prefix))
        .then_some((raw_inc, real_inc))
}

/// Config files named by a `-v` banner (clang `Configuration file:`, GCC `Reading specs from`).
pub fn banner_config_files(banner: &str) -> Vec<String> {
    const LEADS: [&str; 2] = ["Configuration file: ", "Reading specs from "];
    let mut named = Vec::new();
    for line in banner.lines() {
        if let Some(rest) = LEADS.iter().find_map(|lead| line.strip_prefix(lead)) {
            named.push(rest.trim().to_owned());
        }
    }
    named
}

/// The `programs: =` directories of `-print-search-dirs`.
pub fn program_dirs(listing: &str) -> Vec<PathBuf> {
    listing
        .lines()
        .find_map(|l| l.strip_prefix("programs: ="))
        .map(|dirs| std::env::split_paths(dirs).filter(|d| !d.as_os_str().is_empty()).collect())
        .unwrap_or_default()
}

/// True for the compilers whose SDK goes into the identity (macOS).
fn apple_shim_like(invoked: &Path, canonical: &Path) -> bool {
    cfg!(target_os = "macos")
        && (invoked.parent() == Some(Path::new("/usr/bin"))
            || canonical.parent() == Some(Path::new("/usr/bin"))
            || canonical.to_string_lossy().contains(".xctoolchain")
            || canonical.starts_with("/Library/Developer/CommandLineTools/"))
}

/// Returns the inherited `__WHIZZLER_CC_SDK` pin only when `TOOLCHAINS` is unset
/// and `DEVELOPER_DIR` still matches `__WHIZZLER_CC_DEVDIR`.
fn pinned_sdk_for_env(env: &ConductorEnv) -> Option<PathBuf> {
    if env.present_value("TOOLCHAINS").is_some() {
        return None;
    }
    let devdir_now = env.get(names::DEVELOPER_DIR).unwrap_or_default();
    let devdir_pinned = env.get(names::CC_DEVDIR).unwrap_or_default();
    (devdir_now == devdir_pinned)
        .then(|| env.present_value(names::CC_SDK).map(PathBuf::from))
        .flatten()
}

/// The SDK the compile uses: the command line, `SDKROOT`, the front end's pin (while
/// `TOOLCHAINS` is unset and `DEVELOPER_DIR` still matches it), then `xcrun --show-sdk-path`.
fn pick_sdk(env: &ConductorEnv, sysroot_word: Option<&str>, cwd: &Path, seen: &mut Vec<PathBuf>) -> Result<PathBuf, String> {
    if let Some(word) = sysroot_word {
        return Ok(cwd.join(word));
    }
    if let Some(sdk) = env.present_value(names::SDKROOT) {
        return Ok(cwd.join(sdk));
    }
    if let Some(pin) = pinned_sdk_for_env(env) {
        return Ok(pin);
    }
    let mut cmd = Command::new("xcrun");
    cmd.arg("--show-sdk-path");
    env.apply(&mut cmd);
    let out = tethered_output(&mut cmd, PROBE_WAIT).map_err(|e| format!("xcrun failed: {e}"))?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if !out.status.success() || text.is_empty() {
        return Err("xcrun --show-sdk-path found no SDK".into());
    }
    // xcrun's choice follows the SDK directory listing (a new SDK may win).
    if let Some(parent) = Path::new(&text).parent() {
        seen.push(parent.to_path_buf());
    }
    Ok(PathBuf::from(text))
}

/// The SDK lines of the identity. At least one `SDKSettings` file must exist.
fn sdk_lines(sdk: &Path, seen: &mut Vec<PathBuf>) -> Result<String, String> {
    let mut text = format!("sdk {}\n", sdk.display());
    let mut settings = false;
    seen.push(sdk.to_path_buf());
    for rel in ["SDKSettings.json", "SDKSettings.plist", "System/Library/CoreServices/SystemVersion.plist"] {
        seen.push(sdk.join(rel));
        match digest_file(&sdk.join(rel)) {
            Ok((sha, _)) => {
                settings |= rel.starts_with("SDKSettings");
                text.push_str(&format!("sdk-file {rel} {sha}\n"));
            }
            Err(_) => text.push_str(&format!("sdk-file {rel} absent\n")),
        }
    }
    if !settings {
        return Err(format!("the SDK {} has no SDKSettings file", sdk.display()));
    }
    Ok(text)
}

/// Builds the identity of the compiler at `invoked` (as found on `PATH`, or as given
/// to the probe), plus every path it was read from (the memo's witnesses).
fn sketch_with_witnesses(
    invoked: &Path,
    canonical: &Path,
    stat: &str,
    env: &ConductorEnv,
    sysroot_word: Option<&str>,
    cwd: &Path,
) -> Result<(ToolPrint, Vec<PathBuf>), String> {
    let mut seen: Vec<PathBuf> = vec![canonical.to_path_buf()];
    if invoked != canonical {
        seen.push(invoked.to_path_buf());
        seen.extend(invoked.parent().map(Path::to_path_buf));
    }
    // A config file dropped next to the driver changes its banner.
    seen.extend(canonical.parent().map(Path::to_path_buf));
    let mut text = format!("invoked {}\nresolved {}\nstat {stat}\n", invoked.display(), canonical.display());
    let invoked = invoked.to_path_buf();
    let apple = apple_shim_like(&invoked, canonical);
    if apple {
        seen.extend(XCODE_SELECT_SPOTS.iter().map(PathBuf::from));
    }
    let (banner, listing) = if cfg!(target_os = "macos") {
        (probe_output(&invoked, &["-v"], env)?, None)
    } else {
        let (banner, listing) = std::thread::scope(|s| {
            let listing = s.spawn(|| probe_output(&invoked, &["-print-search-dirs"], env));
            let banner = probe_output(&invoked, &["-v"], env);
            (banner, listing.join().unwrap_or_else(|_| Err("the search-dirs probe panicked".into())))
        });
        (banner?, Some(listing?))
    };
    text.push_str("banner\n");
    text.push_str(&banner);
    text.push('\n');
    for file in banner_config_files(&banner) {
        let spot = cwd.join(&file);
        let (sha, _) = digest_file(&spot).map_err(|e| format!("cannot read config file {file}: {e}"))?;
        text.push_str(&format!("config {file} {sha}\n"));
        seen.push(spot);
    }
    let mut installed_dir: Option<PathBuf> = None;
    let mut installed_clang_fingerprinted = false;
    if let Some(dir) = banner.lines().find_map(|l| l.strip_prefix("InstalledDir: ")) {
        let dir_path = PathBuf::from(dir.trim());
        let clang = dir_path.join("clang");
        seen.push(dir_path.clone());
        seen.push(clang.clone());
        if clang.is_file() {
            text.push_str(&format!("installed {} {}\n", clang.display(), stat_line(&clang)?));
            installed_clang_fingerprinted = true;
        }
        installed_dir = Some(dir_path);
    }
    if let Some(listing) = listing {
        let dirs = program_dirs(&listing);
        seen.extend(dirs.iter().cloned());
        if let Some(install) = listing.lines().find_map(|l| l.strip_prefix("install: ")) {
            seen.push(PathBuf::from(install.trim()));
        }
        for part in ["cc1", "cc1plus", "as"] {
            seen.extend(dirs.iter().map(|d| d.join(part)));
            let mut found = dirs.iter().map(|d| d.join(part)).find(|p| p.is_file());
            if found.is_none() && part == "as" {
                // Which `as` is first depends on every directory of PATH.
                if let Some(path) = env.get(names::PATH) {
                    seen.extend(std::env::split_paths(path).filter(|d| !d.as_os_str().is_empty()).map(|d| cwd.join(d)));
                }
                found = find_on_path("as", env.get(names::PATH), None);
            }
            match found {
                Some(p) => {
                    text.push_str(&format!("part {part} {} {}\n", p.display(), stat_line(&p)?));
                    seen.push(cwd.join(p));
                }
                None => text.push_str(&format!("part {part} absent\n")),
            }
        }
    }
    let mut sdk_roots = Vec::new();
    let mut push_root = |root: PathBuf| {
        if !sdk_roots.contains(&root) {
            sdk_roots.push(root);
        }
    };
    if apple {
        let sdk = pick_sdk(env, sysroot_word, cwd, &mut seen)?;
        text.push_str(&sdk_lines(&sdk, &mut seen)?);
        let real_sdk = std::fs::canonicalize(&sdk).ok();
        push_root(sdk);
        if let Some(real_sdk) = real_sdk {
            push_root(real_sdk);
        }
    }
    let gnu = banner.contains("gcc version") && !banner.contains("clang version");
    let is_clang = !gnu && banner.to_ascii_lowercase().contains("clang");
    if is_clang
        && let Ok(raw_res) = probe_stdout(&invoked, &["-print-resource-dir"], env)
        && let Some((raw_inc, real_inc)) = clang_builtin_include_dir(
            Path::new(&raw_res),
            canonical,
            installed_dir.as_deref(),
            installed_clang_fingerprinted,
        )
        && let Ok(inc_stat) = stat_line(&real_inc)
    {
        text.push_str(&format!("resource-include {} {inc_stat}\n", real_inc.display()));
        if !raw_inc.components().any(|c| matches!(c, Component::ParentDir)) {
            seen.push(raw_inc.clone());
            push_root(raw_inc);
        }
        if !seen.contains(&real_inc) {
            seen.push(real_inc.clone());
        }
        push_root(real_inc);
    }
    Ok((ToolPrint { text, sdk_roots, gnu }, seen))
}

/// An identity and what it cost.
#[derive(Clone, Debug)]
pub struct ToolSighting {
    pub print: ToolPrint,
    /// Microseconds spent on the identity (recalled or probed).
    pub spent_us: u64,
    /// True when it came from the memo.
    pub recalled: bool,
}

/// The memo key of an identity: everything known before the probe runs.
fn toolprint_memo_key(invoked: &Path, canonical: &Path, stat: &str, env: &ConductorEnv, sysroot_word: Option<&str>, cwd: &Path) -> String {
    let mut keyer = Keyer::new(TOOLPRINT_MEMO_TAG, false);
    keyer.field("invoked", invoked.as_os_str().as_encoded_bytes());
    keyer.field("canonical", canonical.as_os_str().as_encoded_bytes());
    keyer.field("stat", stat);
    keyer.field("host", std::env::consts::OS);
    match sysroot_word {
        Some(word) => keyer.field("sysroot", word),
        None => keyer.field("no-sysroot", b""),
    }
    // Relative sysroots and SDK roots are read from the working directory.
    let relative_sdk = env.present_value(names::SDKROOT).is_some_and(|v| !Path::new(v).is_absolute());
    if sysroot_word.is_some_and(|w| !Path::new(w).is_absolute()) || relative_sdk {
        keyer.field("cwd", cwd.as_os_str().as_encoded_bytes());
    }
    fold_heard_env(&mut keyer, env);
    keyer.finish().0.as_str().to_string()
}

fn print_from_sheet(sheet: &AnswerSheet) -> Option<ToolPrint> {
    let gnu = match sheet.noted("gnu").next()? {
        "1" => true,
        "0" => false,
        _ => return None,
    };
    let sdk_roots = sheet.noted("sdk-root").map(PathBuf::from).collect();
    Some(ToolPrint { text: sheet.body.clone(), sdk_roots, gnu })
}

/// The memo sheet of a fresh identity; `None` when it cannot be memoized safely.
fn sheet_from_print(print: &ToolPrint, seen: &[PathBuf], probe_started: SystemTime) -> Option<AnswerSheet> {
    let mut sheet = AnswerSheet::with_body(print.text.clone());
    sheet.note("gnu", if print.gnu { "1" } else { "0" }).ok()?;
    for root in &print.sdk_roots {
        sheet.note("sdk-root", root.to_str()?).ok()?;
    }
    for path in seen {
        // Relative names (a config file, an `InstalledDir`) depend on the directory.
        if !path.is_absolute() {
            return None;
        }
        sheet.witness(path, PeekGrain::Full, probe_started).ok()?;
    }
    Some(sheet)
}

/// The identity of `real`, from the memo when it still holds, else probed and filed.
pub fn sight_tool_print(real: &Path, env: &ConductorEnv, sysroot_word: Option<&str>, cwd: &Path) -> Result<ToolSighting, String> {
    let started = Instant::now();
    let probe_started = SystemTime::now();
    let spent = |started: Instant| u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    let invoked = if real.is_absolute() { real.to_path_buf() } else { cwd.join(real) };
    let canonical = std::fs::canonicalize(&invoked).map_err(|e| format!("cannot resolve {}: {e}", invoked.display()))?;
    let stat = stat_line(&canonical)?;
    let key = toolprint_memo_key(&invoked, &canonical, &stat, env, sysroot_word, cwd);
    let shelf = answer_shelf_of(env);
    if !reprobe_wanted(env)
        && let Some(print) = recall_answer_sheet(&shelf, &key, TOOLPRINT_SHEET_KIND).as_ref().and_then(print_from_sheet)
    {
        return Ok(ToolSighting { print, spent_us: spent(started), recalled: true });
    }
    let (print, seen) = sketch_with_witnesses(&invoked, &canonical, &stat, env, sysroot_word, cwd)?;
    if let Some(sheet) = sheet_from_print(&print, &seen, probe_started) {
        file_answer_sheet(&shelf, &key, TOOLPRINT_SHEET_KIND, &sheet);
    }
    Ok(ToolSighting { print, spent_us: spent(started), recalled: false })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nativecc_banner_names_config_files_and_programs() {
        let banner = "clang version 17\nConfiguration file: /etc/clang/x.cfg\nReading specs from /usr/lib/gcc/specs\n";
        assert_eq!(banner_config_files(banner), vec!["/etc/clang/x.cfg".to_string(), "/usr/lib/gcc/specs".to_string()]);
        let listing = "install: /usr/lib/gcc/x/12/\nprograms: =/usr/libexec/gcc/x/12/:/usr/bin/\nlibraries: =/lib\n";
        assert_eq!(program_dirs(listing), vec![PathBuf::from("/usr/libexec/gcc/x/12/"), PathBuf::from("/usr/bin/")]);
    }

    #[test]
    fn nativecc_sdk_lines_need_a_settings_file() {
        let mut dir = std::env::temp_dir();
        dir.push(format!("wz-cc-sdk-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::DirBuilder::new().recursive(true).create(&dir).expect("sdk scratch dir");
        assert!(sdk_lines(&dir, &mut Vec::new()).is_err());
        std::fs::write(dir.join("SDKSettings.json"), b"{\"Version\":\"1\"}").unwrap();
        let mut seen = Vec::new();
        let first = sdk_lines(&dir, &mut seen).unwrap();
        assert!(seen.contains(&dir.join("SDKSettings.json")), "SDK files witness the memo");
        std::fs::write(dir.join("SDKSettings.json"), b"{\"Version\":\"2\"}").unwrap();
        assert_ne!(first, sdk_lines(&dir, &mut Vec::new()).unwrap(), "an in-place SDK upgrade changes the identity");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nativecc_clang_builtin_include_dir_validates_toolchain_ownership() {
        let tmp = std::env::temp_dir().canonicalize().expect("canonical temp dir");
        let root = tmp.join(format!("wz-cc-resdir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let toolchain = root.join("toolchain");
        let bin_dir = toolchain.join("bin");
        let res_dir = toolchain.join("lib/clang/17");
        let res_inc = res_dir.join("include");
        let project_inc = root.join("project/lib/clang/17/include");
        let sys_inc = toolchain.join("include");
        for dir in [&bin_dir, &res_inc, &project_inc, &sys_inc] {
            std::fs::create_dir_all(dir).unwrap();
        }
        let clang_bin = bin_dir.join("clang");
        std::fs::write(&clang_bin, b"#!/bin/sh\n").unwrap();

        // Resource dir tied to canonical compiler is accepted.
        let found = clang_builtin_include_dir(&res_dir, &clang_bin, None, false).expect("valid resource dir");
        assert_eq!(found, (res_inc.clone(), res_inc.clone()));

        // Symlinked shim compiler works when InstalledDir/clang is fingerprinted, rejected otherwise.
        let shim_dir = root.join("shim/bin");
        std::fs::create_dir_all(&shim_dir).unwrap();
        let shim_bin = shim_dir.join("cc");
        std::fs::write(&shim_bin, b"#!/bin/sh\n").unwrap();
        assert_eq!(clang_builtin_include_dir(&res_dir, &shim_bin, Some(&bin_dir), false), None);
        assert_eq!(clang_builtin_include_dir(&res_dir, &shim_bin, Some(&bin_dir), true), Some((res_inc.clone(), res_inc.clone())));

        // Unrelated user/project dirs, non-standard lib dirs, nonexistent dirs, and relative paths are rejected.
        let library_inc = toolchain.join("library/clang/17/include");
        std::fs::create_dir_all(&library_inc).unwrap();
        assert_eq!(clang_builtin_include_dir(&toolchain.join("library/clang/17"), &clang_bin, None, false), None);
        assert_eq!(clang_builtin_include_dir(&res_dir, &shim_bin, Some(Path::new("relative/bin")), true), None);
        assert_eq!(clang_builtin_include_dir(&root.join("project/lib/clang/17"), &clang_bin, None, false), None);
        assert_eq!(clang_builtin_include_dir(&toolchain, &clang_bin, None, false), None);
        assert_eq!(clang_builtin_include_dir(&toolchain.join("lib/clang/99"), &clang_bin, None, false), None);
        assert_eq!(clang_builtin_include_dir(Path::new("relative/lib/clang/17"), &clang_bin, None, false), None);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn nativecc_sight_tool_print_caches_clang_builtin_include_in_sdk_roots() {
        use std::os::unix::fs::PermissionsExt;

        let tmp = std::env::temp_dir().canonicalize().expect("canonical temp dir");
        let root = tmp.join(format!("wz-cc-toolprint-res-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let bin_dir = root.join("toolchain/bin");
        let res_dir = root.join("toolchain/lib/clang/17");
        let res_inc = res_dir.join("include");
        let home = root.join("home");
        for dir in [&bin_dir, &res_inc, &home] {
            std::fs::create_dir_all(dir).unwrap();
        }
        let cc = bin_dir.join("clang");
        let script = format!(
            "#!/bin/sh\n\
if [ \"$*\" = \"-v\" ]; then printf 'clang version 17.0.0\\nInstalledDir: {}\\n' >&2; exit 0; fi\n\
if [ \"$*\" = \"-print-resource-dir\" ]; then printf '{}\\n'; exit 0; fi\n\
if [ \"$*\" = \"-print-search-dirs\" ]; then printf 'install: {}/\\nprograms: ={}\\n'; exit 0; fi\n\
exit 1\n",
            bin_dir.display(),
            res_dir.display(),
            res_dir.display(),
            bin_dir.display(),
        );
        std::fs::write(&cc, script).unwrap();
        std::fs::set_permissions(&cc, std::fs::Permissions::from_mode(0o755)).unwrap();
        // Wait for quiescence so the memo is filed and recalled cleanly.
        std::thread::sleep(Duration::from_millis(1100));

        let env = ConductorEnv::seeded_with([
            (std::ffi::OsString::from("PATH"), std::ffi::OsString::from("/usr/bin:/bin")),
            (std::ffi::OsString::from(names::HOME), home.into_os_string()),
        ]);
        let fresh = sight_tool_print(&cc, &env, None, &root).expect("fresh clang tool print");
        assert!(!fresh.recalled);
        assert!(!fresh.print.gnu);
        assert!(fresh.print.sdk_roots.contains(&res_inc), "sdk_roots={:?}", fresh.print.sdk_roots);
        assert!(fresh.print.text.contains(&format!("resource-include {}", res_inc.display())), "{}", fresh.print.text);

        let memo = sight_tool_print(&cc, &env, None, &root).expect("recalled clang tool print");
        assert!(memo.recalled);
        assert!(memo.print.sdk_roots.contains(&res_inc), "recalled sdk_roots={:?}", memo.print.sdk_roots);
        assert_eq!(memo.print.text, fresh.print.text);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn nativecc_tool_print_detects_gcc_and_clang_only_from_banner() {
        let print = |invoked: &str, banner: &str, gnu: bool| ToolPrint {
            text: format!("invoked {invoked}\nresolved {invoked}\nstat 0\nbanner\n{banner}\npart as absent\n"),
            sdk_roots: Vec::new(),
            gnu,
        };
        let apple = print("/usr/bin/clang", "Apple clang version 17.0.0 (clang-1700.6.4.2)\nTarget: arm64-apple-darwin", false);
        assert!(apple.is_clang());
        assert!(apple.is_gcc_or_clang());

        let llvm = print("/usr/bin/clang", "Ubuntu clang version 18.1.3\nTarget: x86_64-pc-linux-gnu", false);
        assert!(llvm.is_clang());
        assert!(llvm.is_gcc_or_clang());

        let gcc = print("/usr/bin/gcc", "gcc version 13.2.0 (Ubuntu 13.2.0)\nTarget: x86_64-linux-gnu", true);
        assert!(!gcc.is_clang());
        assert!(gcc.is_gcc_or_clang());

        // Fake or MSVC banners must never be misclassified, even if the binary path mentions `clang`.
        let fake = print("/tmp/clang-dir/bin/cc", "fake cc version 1.0\nTarget: wz-fake", false);
        assert!(!fake.is_clang());
        assert!(!fake.is_gcc_or_clang());

        let msvc = print("/tools/clang/cl.exe", "Microsoft (R) C/C++ Optimizing Compiler Version 19.38", false);
        assert!(!msvc.is_clang());
        assert!(!msvc.is_gcc_or_clang());
    }

    #[test]
    fn nativecc_pick_sdk_ignores_inherited_cc_sdk_when_toolchains_is_set() {
        let root = std::env::temp_dir().join(format!("wz-pick-sdk-tc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let mut env = ConductorEnv::seeded_with([
            (std::ffi::OsString::from("PATH"), std::ffi::OsString::from("/usr/bin:/bin")),
            (std::ffi::OsString::from(names::CC_SDK), std::ffi::OsString::from("/parent/default/sdk")),
            (std::ffi::OsString::from(names::CC_DEVDIR), std::ffi::OsString::from("")),
        ]);
        // Without `TOOLCHAINS`, the inherited pin is reused directly (no `xcrun` spawn).
        assert_eq!(pinned_sdk_for_env(&env), Some(PathBuf::from("/parent/default/sdk")));
        assert_eq!(
            pick_sdk(&env, None, &root, &mut Vec::new()),
            Ok(PathBuf::from("/parent/default/sdk"))
        );

        // With `TOOLCHAINS` set, the inherited `CC_SDK` pin is ignored and `pick_sdk`
        // must query `xcrun --show-sdk-path` live instead of returning `/parent/default/sdk`.
        env.set("TOOLCHAINS", "wz.nonexistent.toolchain");
        assert_eq!(pinned_sdk_for_env(&env), None);
        assert_ne!(
            pick_sdk(&env, None, &root, &mut Vec::new()),
            Ok(PathBuf::from("/parent/default/sdk"))
        );

        // Mismatched `DEVELOPER_DIR` also invalidates the inherited pin.
        env.remove("TOOLCHAINS");
        env.set(names::DEVELOPER_DIR, "/other/developer/dir");
        assert_eq!(pinned_sdk_for_env(&env), None);

        let _ = std::fs::remove_dir_all(&root);
    }
}
