//! The pin book `depot-pins.json` (D3.11): lenient and strict loading with trust
//! checks (§11.2.4), saving with re-check (§11.2.6), and the path rules of §11.2.2.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::fault::PinFault;
use crate::fsguard::{lexical_normalise, mint_owner_dirs, mint_owner_file, open_unfollowed, scratch_twin};

pub const PIN_BOOK_FILE: &str = "depot-pins.json";
pub const PIN_BOOK_LIMIT_BYTES: u64 = 1 << 20;

const KEY_FORMAT: &str = "pins_format";
const KEY_EVERYWHERE: &str = "everywhere";
const KEY_BY_PROJECT: &str = "by_project";
const KEY_MAX_SIZE: &str = "max_size";

/// The pins: an optional global depot path, project → depot paths, and optional auto-cap spec.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PinBook {
    pub everywhere: Option<String>, // global depot path
    pub by_project: BTreeMap<String, String>,
    pub max_size: Option<String>,   // persistent depot cap spec (`<SIZE>`, `auto`, or `off`)
}

pub fn pin_book_path(home: &Path) -> PathBuf {
    home.join(PIN_BOOK_FILE)
}

/// Strict loader (checkup, pin/unpin): returns the fault instead of falling back.
pub fn load_pins_strict(home: &Path) -> Result<Option<PinBook>, PinFault> {
    let file = pin_book_path(home);
    if !home.is_absolute() {
        return match std::fs::symlink_metadata(&file) {
            Ok(_) => Err(PinFault::HomeNotAbsolute { home: home.to_path_buf() }),
            Err(_) => Ok(None),
        };
    }
    let Some(text) = read_trusted(&file, home)? else { return Ok(None) };
    parse_book(&text).map(Some).map_err(|detail| PinFault::Invalid { file, detail })
}

/// Lenient loader: never prints; a fault means "use the default root".
pub fn load_pins_lenient(home: &Path) -> (Option<PinBook>, Option<PinFault>) {
    match load_pins_strict(home) {
        Ok(book) => (book, None),
        Err(fault) => (None, Some(fault)),
    }
}

fn untrusted(file: &Path, reason: String, fix: Option<String>) -> PinFault {
    PinFault::Untrusted { file: file.to_path_buf(), reason, fix }
}

/// Opens with the trust checks of §11.2.4 and returns the text; `Ok(None)` if missing.
fn read_trusted(file: &Path, home: &Path) -> Result<Option<String>, PinFault> {
    #[cfg(not(unix))]
    {
        match std::fs::symlink_metadata(file) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(untrusted(file, "it is a symbolic link".into(), None));
            }
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(PinFault::Unreadable { file: file.to_path_buf(), error: e.to_string() }),
        }
    }
    let handle = match open_unfollowed(file) {
        Ok(handle) => handle,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        #[cfg(unix)]
        Err(e) if e.raw_os_error() == Some(libc::ELOOP) => {
            return Err(untrusted(file, "it is a symbolic link".into(), None));
        }
        Err(e) => return Err(PinFault::Unreadable { file: file.to_path_buf(), error: e.to_string() }),
    };
    let meta = handle
        .metadata()
        .map_err(|e| PinFault::Unreadable { file: file.to_path_buf(), error: e.to_string() })?;
    if !meta.is_file() {
        return Err(untrusted(file, "it is not a regular file".into(), None));
    }
    #[cfg(unix)]
    check_owner_and_mode(file, home, &meta)?;
    #[cfg(not(unix))]
    let _ = home;
    if meta.len() > PIN_BOOK_LIMIT_BYTES {
        return Err(PinFault::TooLarge { file: file.to_path_buf() });
    }
    let mut bytes = Vec::new();
    handle
        .take(PIN_BOOK_LIMIT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| PinFault::Unreadable { file: file.to_path_buf(), error: e.to_string() })?;
    if bytes.len() as u64 > PIN_BOOK_LIMIT_BYTES {
        return Err(PinFault::TooLarge { file: file.to_path_buf() });
    }
    String::from_utf8(bytes).map(Some).map_err(|_| PinFault::NotUtf8 { file: file.to_path_buf() })
}

/// The effective user's login name for `chown` hints.
#[cfg(unix)]
fn user_label() -> String {
    std::env::var("USER").ok().filter(|u| !u.is_empty()).unwrap_or_else(|| {
        // SAFETY: geteuid has no preconditions.
        unsafe { libc::geteuid() }.to_string()
    })
}

#[cfg(unix)]
fn check_owner_and_mode(file: &Path, home: &Path, meta: &std::fs::Metadata) -> Result<(), PinFault> {
    use std::os::unix::fs::MetadataExt;
    // SAFETY: geteuid has no preconditions.
    let me = unsafe { libc::geteuid() };
    if meta.uid() != me {
        return Err(untrusted(
            file,
            format!("it is owned by uid {}, not by you", meta.uid()),
            Some(format!("chown {} {}", user_label(), file.display())),
        ));
    }
    if meta.nlink() != 1 {
        return Err(untrusted(file, format!("it has {} hard links", meta.nlink()), None));
    }
    let mode = meta.mode() & 0o7777;
    if mode & 0o022 != 0 {
        return Err(untrusted(
            file,
            format!("its mode is {mode:04o}, which lets others write it"),
            Some(format!("chmod 600 {}", file.display())),
        ));
    }
    let dir = file.parent().unwrap_or(home);
    let dir_meta = std::fs::metadata(dir)
        .map_err(|e| PinFault::Unreadable { file: file.to_path_buf(), error: e.to_string() })?;
    if dir_meta.uid() != me {
        return Err(untrusted(file, format!("its directory {} is owned by uid {}", dir.display(), dir_meta.uid()), None));
    }
    let dir_mode = dir_meta.mode() & 0o7777;
    if dir_mode & 0o022 != 0 {
        return Err(untrusted(
            file,
            format!("its directory {} has mode {dir_mode:04o}", dir.display()),
            Some(format!("chmod 700 {}", dir.display())),
        ));
    }
    Ok(())
}

fn parse_book(text: &str) -> Result<PinBook, String> {
    let value: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let Value::Object(map) = value else { return Err("the top level is not a JSON object".to_string()) };
    if let Some(format) = map.get(KEY_FORMAT)
        && format.as_u64() != Some(1)
    {
        return Err(format!("{KEY_FORMAT} must be 1"));
    }
    let everywhere = match map.get(KEY_EVERYWHERE) {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()).filter(|s| !s.trim().is_empty()),
        Some(_) => return Err(format!("{KEY_EVERYWHERE} is not a string")),
    };
    let mut by_project = BTreeMap::new();
    match map.get(KEY_BY_PROJECT) {
        None | Some(Value::Null) => {}
        Some(Value::Object(pins)) => {
            for (project, depot) in pins {
                let Value::String(depot) = depot else {
                    return Err(format!("{KEY_BY_PROJECT} value for {project:?} is not a string"));
                };
                if project.trim().is_empty() || depot.trim().is_empty() {
                    continue;
                }
                by_project.insert(project.clone(), depot.clone());
            }
        }
        Some(_) => return Err(format!("{KEY_BY_PROJECT} is not an object")),
    }
    let max_size = match map.get(KEY_MAX_SIZE) {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        }
        Some(_) => return Err(format!("{KEY_MAX_SIZE} is not a string")),
    };
    Ok(PinBook { everywhere, by_project, max_size })
}

/// The exact text `save_pins` writes: pretty JSON, keys sorted, trailing newline.
pub(crate) fn render_book(book: &PinBook) -> String {
    let mut pins = Map::new();
    for (project, depot) in &book.by_project {
        pins.insert(project.clone(), Value::String(depot.clone()));
    }
    let mut top = Map::new();
    top.insert(KEY_BY_PROJECT.to_string(), Value::Object(pins));
    if let Some(global) = &book.everywhere {
        top.insert(KEY_EVERYWHERE.to_string(), Value::String(global.clone()));
    }
    if let Some(cap) = &book.max_size {
        top.insert(KEY_MAX_SIZE.to_string(), Value::String(cap.clone()));
    }
    top.insert(KEY_FORMAT.to_string(), Value::from(1));
    let mut text = serde_json::to_string_pretty(&Value::Object(top)).unwrap_or_default();
    text.push('\n');
    text
}

/// §11.2.6 including the strict re-check.
pub fn save_pins(home: &Path, book: &PinBook) -> Result<(), PinFault> {
    let file = pin_book_path(home);
    if !home.is_absolute() {
        return Err(PinFault::HomeNotAbsolute { home: home.to_path_buf() });
    }
    mint_owner_dirs(home).map_err(|e| PinFault::Write { file: file.clone(), error: e.to_string() })?;
    #[cfg(unix)]
    tighten_home(home)?;
    let twin = scratch_twin(&file);
    let written = (|| {
        use std::io::Write;
        let mut out = mint_owner_file(&twin)?;
        out.write_all(render_book(book).as_bytes())?;
        out.sync_all()?;
        drop(out);
        std::fs::rename(&twin, &file)
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&twin);
        return Err(PinFault::Write { file, error: e.to_string() });
    }
    load_pins_strict(home).map(|_| ())
}

/// Home must be owned by the effective user (a symlinked home: its target) and is
/// tightened to 0700 when group- or world-writable.
#[cfg(unix)]
fn tighten_home(home: &Path) -> Result<(), PinFault> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let meta = std::fs::metadata(home).map_err(|e| PinFault::HomeNotPrivate {
        home: home.to_path_buf(),
        error: e.to_string(),
        fix: format!("mkdir -p {}", home.display()),
    })?;
    // SAFETY: geteuid has no preconditions.
    let me = unsafe { libc::geteuid() };
    if meta.uid() != me {
        return Err(PinFault::HomeNotPrivate {
            home: home.to_path_buf(),
            error: format!("it is owned by uid {}", meta.uid()),
            fix: format!("chown {} {}", user_label(), home.display()),
        });
    }
    if meta.mode() & 0o022 != 0 {
        std::fs::set_permissions(home, std::fs::Permissions::from_mode(0o700)).map_err(|e| {
            PinFault::HomeNotPrivate {
                home: home.to_path_buf(),
                error: e.to_string(),
                fix: format!("chmod 700 {}", home.display()),
            }
        })?;
    }
    Ok(())
}

/// Expands a leading `~` (and `~/` off Windows) to the user's home directory.
fn home_relative(input: &OsStr) -> PathBuf {
    let Some(text) = input.to_str() else { return PathBuf::from(input) };
    let user_home = || crate::whereabouts::user_home_with(&|name| std::env::var_os(name));
    if text == "~" {
        if let Some(home) = user_home() {
            return home;
        }
    } else if !cfg!(windows)
        && let Some(rest) = text.strip_prefix("~/")
        && let Some(home) = user_home()
    {
        return home.join(rest);
    }
    PathBuf::from(input)
}

/// Pinned value rule: tilde, anchor to home, lexical normalise (never canonicalised).
pub fn expand_pin_value(value: &str, home: &Path) -> PathBuf {
    let expanded = home_relative(OsStr::new(value));
    let anchored = if expanded.is_absolute() { expanded } else { home.join(expanded) };
    lexical_normalise(&anchored)
}

/// CLI rule: tilde, anchor to cwd, canonicalise longest prefix.
pub fn absolutise_cli_path(input: &OsStr, cwd: &Path) -> PathBuf {
    let expanded = home_relative(input);
    let anchored = if expanded.is_absolute() { expanded } else { cwd.join(expanded) };
    canonicalise_longest_prefix(&lexical_normalise(&anchored))
}

/// Same, anchored to home (project keys).
pub fn absolutise_under_home(input: &OsStr, home: &Path) -> PathBuf {
    absolutise_cli_path(input, home)
}

/// Canonicalises the longest existing prefix of an absolute path and appends the rest.
pub(crate) fn canonicalise_longest_prefix(path: &Path) -> PathBuf {
    let mut existing = path.to_path_buf();
    let mut rest: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if let Ok(real) = std::fs::canonicalize(&existing) {
            let mut out = real;
            for part in rest.iter().rev() {
                out.push(part);
            }
            return out;
        }
        match (existing.file_name().map(|n| n.to_os_string()), existing.parent()) {
            (Some(name), Some(parent)) => {
                rest.push(name);
                existing = parent.to_path_buf();
            }
            _ => return path.to_path_buf(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::scratch_dir;

    fn home_with(tag: &str, text: &[u8]) -> PathBuf {
        let home = scratch_dir(tag).join("home");
        mint_owner_dirs(&home).unwrap();
        let mut file = mint_owner_file(&pin_book_path(&home)).unwrap();
        std::io::Write::write_all(&mut file, text).unwrap();
        home
    }

    #[test]
    fn pinbook_schema_types_and_unrelated_keys() {
        let ok = home_with(
            "pins-ok",
            br#"{"pins_format":1,"everywhere":"/g","by_project":{"/p":"/d"," ":"/x","/q":"  "},"other":[1,2]}"#,
        );
        let book = load_pins_strict(&ok).unwrap().unwrap();
        assert_eq!(book.everywhere.as_deref(), Some("/g"));
        assert_eq!(book.by_project.len(), 1, "empty keys and values are ignored");
        assert_eq!(book.by_project["/p"], "/d");
        for bad in [
            &br#"{"everywhere": 3}"#[..],
            br#"{"by_project": []}"#,
            br#"{"by_project": {"/p": 1}}"#,
            br#"{"pins_format": 2}"#,
            br#"{"pins_format": "1"}"#,
            br#"[]"#,
            br#"{"#,
        ] {
            let home = home_with("pins-bad", bad);
            assert!(matches!(load_pins_strict(&home), Err(PinFault::Invalid { .. })), "{}", String::from_utf8_lossy(bad));
        }
        let blank = home_with("pins-blank", br#"{"everywhere": "  "}"#);
        assert_eq!(load_pins_strict(&blank).unwrap().unwrap(), PinBook::default());
    }

    #[test]
    fn pinbook_missing_file_is_silent() {
        let home = scratch_dir("pins-missing").join("home");
        assert_eq!(load_pins_strict(&home).unwrap(), None);
        assert_eq!(load_pins_lenient(&home), (None, None));
    }

    #[test]
    fn pinbook_limits_and_utf8() {
        let mut big = b"{\"everywhere\":\"".to_vec();
        big.extend(std::iter::repeat_n(b'a', PIN_BOOK_LIMIT_BYTES as usize));
        big.extend(b"\"}");
        assert!(matches!(load_pins_strict(&home_with("pins-big", &big)), Err(PinFault::TooLarge { .. })));
        assert!(matches!(load_pins_strict(&home_with("pins-utf8", b"{\"a\":\"\xff\"}")), Err(PinFault::NotUtf8 { .. })));
    }

    #[cfg(unix)]
    #[test]
    fn pinbook_rejects_untrusted_files_with_reasons_and_fixes() {
        use std::os::unix::fs::PermissionsExt;
        // Symlink.
        let home = scratch_dir("pins-link").join("home");
        mint_owner_dirs(&home).unwrap();
        std::fs::write(home.join("real.json"), b"{}").unwrap();
        std::os::unix::fs::symlink(home.join("real.json"), pin_book_path(&home)).unwrap();
        match load_pins_strict(&home) {
            Err(PinFault::Untrusted { reason, .. }) => assert_eq!(reason, "it is a symbolic link"),
            other => panic!("{other:?}"),
        }
        // FIFO never hangs.
        let fifo_home = scratch_dir("pins-fifo").join("home");
        mint_owner_dirs(&fifo_home).unwrap();
        let c_path = std::ffi::CString::new(pin_book_path(&fifo_home).to_str().unwrap()).unwrap();
        // SAFETY: valid C string.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        match load_pins_strict(&fifo_home) {
            Err(PinFault::Untrusted { reason, .. }) => assert_eq!(reason, "it is not a regular file"),
            other => panic!("{other:?}"),
        }
        // Hard link.
        let linked = home_with("pins-hard", b"{}");
        std::fs::hard_link(pin_book_path(&linked), linked.join("other")).unwrap();
        match load_pins_strict(&linked) {
            Err(PinFault::Untrusted { reason, .. }) => assert_eq!(reason, "it has 2 hard links"),
            other => panic!("{other:?}"),
        }
        // Group-writable file.
        let writable = home_with("pins-mode", b"{}");
        let file = pin_book_path(&writable);
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o620)).unwrap();
        match load_pins_strict(&writable) {
            Err(PinFault::Untrusted { reason, fix, .. }) => {
                assert_eq!(reason, "its mode is 0620, which lets others write it");
                assert_eq!(fix, Some(format!("chmod 600 {}", file.display())));
            }
            other => panic!("{other:?}"),
        }
        // Group-writable directory.
        let open_dir = home_with("pins-dir", b"{}");
        std::fs::set_permissions(&open_dir, std::fs::Permissions::from_mode(0o770)).unwrap();
        match load_pins_strict(&open_dir) {
            Err(PinFault::Untrusted { reason, fix, .. }) => {
                assert_eq!(reason, format!("its directory {} has mode 0770", open_dir.display()));
                assert_eq!(fix, Some(format!("chmod 700 {}", open_dir.display())));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn pinbook_relative_home_rule() {
        let rel = Path::new("relative-home-that-does-not-exist");
        assert_eq!(load_pins_strict(rel).unwrap(), None);
        assert!(matches!(save_pins(rel, &PinBook::default()), Err(PinFault::HomeNotAbsolute { .. })));
    }

    #[test]
    fn pinbook_save_then_strict_reload_round_trips() {
        let home = scratch_dir("pins-save").join("new/home");
        let mut book = PinBook {
            everywhere: Some("/fast/depot".into()),
            max_size: Some("20G".into()),
            ..PinBook::default()
        };
        book.by_project.insert("/src/b".into(), "/d/b".into());
        book.by_project.insert("/src/a".into(), "/d/a".into());
        save_pins(&home, &book).unwrap();
        assert_eq!(load_pins_strict(&home).unwrap(), Some(book.clone()));
        let text = std::fs::read_to_string(pin_book_path(&home)).unwrap();
        assert!(text.ends_with("}\n"));
        assert!(text.contains("\"max_size\": \"20G\""));
        assert!(text.find("by_project").unwrap() < text.find("everywhere").unwrap());
        assert!(text.find("\"/src/a\"").unwrap() < text.find("\"/src/b\"").unwrap());
        let leftovers: Vec<_> = std::fs::read_dir(&home)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.starts_with(".wz~"))
            .collect();
        assert!(leftovers.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn pinbook_save_tightens_home() {
        use std::os::unix::fs::PermissionsExt;
        let home = scratch_dir("pins-tighten").join("home");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::set_permissions(&home, std::fs::Permissions::from_mode(0o777)).unwrap();
        save_pins(&home, &PinBook::default()).unwrap();
        assert_eq!(std::fs::metadata(&home).unwrap().permissions().mode() & 0o777, 0o700);
    }

    #[test]
    fn pinbook_path_rules() {
        let home = Path::new("/wz/home");
        assert_eq!(expand_pin_value("depots/../x/./y", home), PathBuf::from("/wz/home/x/y"));
        assert_eq!(expand_pin_value("/abs/../p", home), PathBuf::from("/p"));
        if let Some(user) = crate::whereabouts::user_home_with(&|n| std::env::var_os(n)) {
            assert_eq!(expand_pin_value("~", home), lexical_normalise(&user));
            #[cfg(not(windows))]
            assert_eq!(expand_pin_value("~/d", home), lexical_normalise(&user.join("d")));
        }
        let dir = scratch_dir("pins-cli");
        std::fs::create_dir_all(dir.join("exists")).unwrap();
        assert_eq!(absolutise_cli_path(OsStr::new("exists/new/../more"), &dir), dir.join("exists/more"));
        assert_eq!(absolutise_under_home(OsStr::new("p"), &dir), dir.join("p"));
    }
}
