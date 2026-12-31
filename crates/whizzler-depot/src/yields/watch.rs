//! Where a build script runs (the scene), its placeholders, its Cargo directives,
//! target-directory inference and the rerun fingerprints (§11.9.4–§11.9.6).

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use memchr::memmem;

use super::codec::Watch;
use super::Refusal;
use crate::cast::inputs::{fingerprint_tree, TreeCap};
use crate::fsguard::lexical_normalise;
use crate::hexkey::{digest_file, HexKey};

/// Placeholder for `OUT_DIR` (not a contract, §12.1).
pub(super) const OUT_TOKEN: &str = "@@wz.out-dir@@";
/// Placeholder for `CARGO_MANIFEST_DIR` (not a contract, §12.1).
pub(super) const MANIFEST_TOKEN: &str = "@@wz.manifest-dir@@";
/// Text that would collide with the placeholders on the way back.
pub(super) const TOKEN_MARK: &str = "@@wz.";
const WATCH_TREE_CAP: TreeCap = TreeCap { entries: 2_000, bytes: 512 << 20, files_only: true };
const WATCH_FILE_LIMIT_BYTES: u64 = 512 << 20;
const MANIFEST_TREE_CAP: TreeCap = TreeCap { entries: 500, bytes: 50 << 20, files_only: true };
const SKIPPED_NAMES: [&str; 2] = ["target", ".git"];
const DIRECTIVE_PREFIXES: [&str; 2] = ["cargo::", "cargo:"];
const RERUN_IF_CHANGED: &str = "rerun-if-changed";
const RERUN_IF_ENV_CHANGED: &str = "rerun-if-env-changed";
const LINK_SEARCH: &str = "rustc-link-search";
const LINK_KINDS: [&str; 5] = ["native", "dependency", "crate", "framework", "all"];

/// The directives of one build-script run that matter to the cache.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Directives {
    pub changed: Vec<String>,
    pub env_changed: Vec<String>,
    pub link_search: Vec<String>,
}

/// Both directive forms (`cargo:` and `cargo::`), one per line.
pub(super) fn parse_directives(stdout: &str) -> Directives {
    let mut found = Directives::default();
    for line in stdout.lines() {
        let Some(rest) = DIRECTIVE_PREFIXES.iter().find_map(|prefix| line.strip_prefix(prefix)) else { continue };
        let Some((name, value)) = rest.split_once('=') else { continue };
        match name {
            RERUN_IF_CHANGED => found.changed.push(value.to_string()),
            RERUN_IF_ENV_CHANGED => found.env_changed.push(value.to_string()),
            LINK_SEARCH => {
                let path = match value.split_once('=') {
                    Some((kind, path)) if LINK_KINDS.contains(&kind) => path,
                    _ => value,
                };
                found.link_search.push(path.to_string());
            }
            _ => {}
        }
    }
    found
}

fn trim_trailing_sep(given: &str) -> &str {
    #[cfg(windows)]
    {
        let mut cur = given;
        while cur.len() > 1 && (cur.ends_with('/') || cur.ends_with('\\')) {
            let b = cur.as_bytes();
            if (b.len() == 3 && b[1] == b':') || (b.len() == 7 && cur.starts_with(r"\\?\") && b[5] == b':') {
                break;
            }
            cur = &cur[..cur.len() - 1];
        }
        cur
    }
    #[cfg(not(windows))]
    {
        if given.len() > 1 { given.trim_end_matches('/') } else { given }
    }
}

/// The spellings of a directory: as given and canonical (plus non-verbatim on Windows), longer first.
fn spellings(given: &str) -> Vec<String> {
    let trimmed = trim_trailing_sep(given);
    let mut forms = vec![trimmed.to_string()];
    if let Some(canon) = std::fs::canonicalize(trimmed).ok().and_then(|p| p.to_str().map(str::to_string)) {
        if !forms.contains(&canon) {
            forms.push(canon.clone());
        }
        #[cfg(windows)]
        if !canon.starts_with(r"\\?\UNC\")
            && let Some(plain) = canon.strip_prefix(r"\\?\")
            && !forms.iter().any(|f| f == plain)
        {
            forms.push(plain.to_string());
        }
    }
    forms.sort_by_key(|form| std::cmp::Reverse(form.len()));
    forms
}

fn replace_bytes(hay: &[u8], needle: &[u8], with: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(hay.len());
    let mut last = 0;
    for at in memmem::find_iter(hay, needle) {
        if at < last {
            continue;
        }
        out.extend_from_slice(&hay[last..at]);
        out.extend_from_slice(with);
        last = at + needle.len();
    }
    out.extend_from_slice(&hay[last..]);
    out
}

/// A byte that can continue a path word.
fn is_path_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b'/' | b'\\' | b'+' | b'~' | b'@')
}

/// True when `text` mentions `root` (or a path below it) as a whole path word.
pub(super) fn mentions_path(text: &str, root: &str) -> bool {
    let (hay, needle) = (text.as_bytes(), root.as_bytes());
    if needle.is_empty() {
        return false;
    }
    memmem::find_iter(hay, needle).any(|at| {
        let before_ok = at == 0 || !is_path_byte(hay[at - 1]);
        let after = hay.get(at + needle.len()).copied();
        let after_ok = match after {
            None => true,
            Some(b'/') | Some(b'\\') => true,
            Some(byte) => !is_path_byte(byte),
        };
        before_ok && after_ok
    })
}

/// Where the script runs: `OUT_DIR`, the manifest directory and the target
/// directories (§11.9.5).
#[derive(Debug)]
pub(super) struct Scene {
    pub out_dir: PathBuf,
    pub manifest_dir: PathBuf,
    out_forms: Vec<String>,
    manifest_forms: Vec<String>,
    target_roots: Vec<String>,
}

impl Scene {
    /// `None` when a directory is not UTF-8 or not absolute. `target_envs` are the
    /// values of `CARGO_TARGET_DIR` and `CARGO_BUILD_TARGET_DIR`.
    pub(super) fn new(out_dir: &OsStr, manifest_dir: &OsStr, target_envs: &[Option<&OsStr>], cwd: &Path) -> Option<Scene> {
        let (out_text, manifest_text) = (out_dir.to_str()?, manifest_dir.to_str()?);
        let (out_path, manifest_path) = (Path::new(out_text), Path::new(manifest_text));
        if !out_path.is_absolute() || !manifest_path.is_absolute() {
            return None;
        }
        let out_forms = spellings(out_text);
        let manifest_forms = spellings(manifest_text);
        let mut candidates: Vec<PathBuf> = Vec::new();
        for form in &out_forms {
            let mut probe = Path::new(form);
            for _ in 0..4 {
                let Some(parent) = probe.parent() else { break };
                if parent.file_name() == Some(OsStr::new("build"))
                    && let Some(profile) = parent.parent()
                {
                    candidates.extend(profile.parent().map(Path::to_path_buf));
                    candidates.extend(profile.parent().and_then(Path::parent).map(Path::to_path_buf));
                }
                probe = parent;
            }
        }
        for value in target_envs.iter().flatten() {
            let path = Path::new(value);
            candidates.push(if path.is_absolute() { path.to_path_buf() } else { cwd.join(path) });
        }
        let mut target_roots: Vec<String> = Vec::new();
        for candidate in candidates {
            let Some(text) = lexical_normalise(&candidate).to_str().map(str::to_string) else { continue };
            for form in spellings(&text) {
                let holds_manifest = manifest_forms.iter().any(|m| Path::new(m).starts_with(&form));
                if !holds_manifest && !target_roots.contains(&form) {
                    target_roots.push(form);
                }
            }
        }
        Some(Scene {
            out_dir: out_path.to_path_buf(),
            manifest_dir: manifest_path.to_path_buf(),
            out_forms,
            manifest_forms,
            target_roots,
        })
    }

    /// `OUT_DIR` (both forms, longer first), then the manifest directory, as placeholders.
    pub(super) fn to_tokens(&self, text: &str) -> String {
        String::from_utf8(self.to_tokens_bytes(text.as_bytes())).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
    }

    pub(super) fn to_tokens_bytes(&self, bytes: &[u8]) -> Vec<u8> {
        let mut out = bytes.to_vec();
        for form in &self.out_forms {
            out = replace_bytes(&out, form.as_bytes(), OUT_TOKEN.as_bytes());
        }
        for form in &self.manifest_forms {
            out = replace_bytes(&out, form.as_bytes(), MANIFEST_TOKEN.as_bytes());
        }
        out
    }

    /// The placeholders back to this scene's paths (as given).
    pub(super) fn expand_tokens(&self, text: &str) -> String {
        String::from_utf8(self.expand_tokens_bytes(text.as_bytes())).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
    }

    pub(super) fn expand_tokens_bytes(&self, bytes: &[u8]) -> Vec<u8> {
        let out = replace_bytes(bytes, OUT_TOKEN.as_bytes(), self.out_given().as_bytes());
        replace_bytes(&out, MANIFEST_TOKEN.as_bytes(), self.manifest_given().as_bytes())
    }

    fn out_given(&self) -> &str {
        self.out_dir.to_str().unwrap_or_default()
    }

    fn manifest_given(&self) -> &str {
        self.manifest_dir.to_str().unwrap_or_default()
    }

    /// Scan for every spelling that the generated-file tokenizer can rewrite.
    pub(super) fn out_needles(&self) -> Vec<&[u8]> {
        self.out_forms.iter().chain(&self.manifest_forms).map(String::as_bytes).collect()
    }

    /// True when `path` (lexically) is `OUT_DIR` or below it.
    pub(super) fn inside_out_dir(&self, path: &Path) -> bool {
        let path = lexical_normalise(path);
        self.out_forms.iter().any(|form| path.starts_with(form))
    }

    /// True when `path` lies in an inferred target directory.
    pub(super) fn inside_target(&self, path: &Path) -> bool {
        let path = lexical_normalise(path);
        self.target_roots.iter().any(|root| path.starts_with(root))
    }

    /// True when `text`, with `OUT_DIR` replaced (and nothing else, so a target
    /// directory inside the manifest directory still shows), names a path inside a
    /// target directory.
    pub(super) fn mentions_target(&self, text: &str) -> bool {
        let mut rest = text.as_bytes().to_vec();
        for form in &self.out_forms {
            rest = replace_bytes(&rest, form.as_bytes(), OUT_TOKEN.as_bytes());
        }
        let rest = String::from_utf8_lossy(&rest);
        self.target_roots.iter().any(|root| mentions_path(&rest, root))
    }

    /// A declared (or recorded, tokenised) path made absolute against this scene.
    pub(super) fn resolve(&self, declared: &str) -> PathBuf {
        let path = PathBuf::from(self.expand_tokens(declared));
        lexical_normalise(&if path.is_absolute() { path } else { self.manifest_dir.join(path) })
    }

    fn manifest_out_rels(&self) -> Vec<String> {
        self.out_forms
            .iter()
            .flat_map(|out| self.manifest_forms.iter().filter_map(move |m| Path::new(out).strip_prefix(m).ok()))
            .filter_map(|rel| {
                let s = rel.to_str()?;
                #[cfg(windows)]
                let s = s.replace('\\', "/");
                #[cfg(not(windows))]
                let s = s.to_string();
                Some(s)
            })
            .filter(|rel| !rel.is_empty())
            .collect()
    }

    fn should_skip_manifest_entry(out_rels: &[String], rel: &str, name: &OsStr) -> bool {
        SKIPPED_NAMES.iter().any(|s| name == OsStr::new(s))
            || out_rels.iter().any(|out| rel == out || rel.strip_prefix(out.as_str()).is_some_and(|r| r.starts_with('/')))
    }

    /// Returns `true` as soon as the manifest tree (excluding `target`, `.git`, and
    /// `OUT_DIR` when nested inside the manifest) exceeds `max_files` regular files or
    /// `max_bytes` total file bytes. Returns `false` on any I/O error so callers fall
    /// back to `manifest_print()`'s normal refusal handling.
    pub(super) fn manifest_exceeds_small_cap(&self, max_files: u64, max_bytes: u64) -> bool {
        let out_rels = self.manifest_out_rels();
        let mut files = 0u64;
        let mut bytes = 0u64;
        let mut stack: Vec<(PathBuf, String)> = vec![(self.manifest_dir.clone(), String::new())];
        while let Some((dir, rel_dir)) = stack.pop() {
            let Ok(listing) = std::fs::read_dir(&dir) else { return false };
            for entry in listing {
                let Ok(entry) = entry else { return false };
                let name = entry.file_name();
                let name_text = name.to_string_lossy();
                let rel = if rel_dir.is_empty() { name_text.to_string() } else { format!("{rel_dir}/{name_text}") };
                if Self::should_skip_manifest_entry(&out_rels, &rel, &name) {
                    continue;
                }
                let path = entry.path();
                let Ok(meta) = std::fs::symlink_metadata(&path) else { return false };
                let file_type = meta.file_type();
                if file_type.is_symlink() {
                    continue;
                }
                if file_type.is_dir() {
                    stack.push((path, rel));
                } else if file_type.is_file() {
                    files = files.saturating_add(1);
                    bytes = bytes.saturating_add(meta.len());
                    if files > max_files || bytes > max_bytes {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// The manifest-directory fingerprint used when nothing was declared.
    pub(super) fn manifest_print(&self) -> Result<HexKey, Refusal> {
        let out_rels = self.manifest_out_rels();
        let skip = |rel: &str, name: &OsStr| Self::should_skip_manifest_entry(&out_rels, rel, name);
        fingerprint_tree(&self.manifest_dir, &skip, MANIFEST_TREE_CAP).map_err(|_| Refusal::Fingerprint)
    }

    /// Every cached link-search directory outside `OUT_DIR` exists as a directory
    /// and does not point into a target directory (§11.9.6).
    pub(super) fn link_dirs_hold(&self, stdout: &str) -> bool {
        parse_directives(stdout).link_search.iter().all(|declared| {
            let path = self.resolve(declared);
            if self.inside_out_dir(&path) {
                return true;
            }
            if !std::fs::metadata(&path).is_ok_and(|m| m.is_dir()) || self.inside_target(&path) {
                return false;
            }
            std::fs::canonicalize(&path).is_ok_and(|real| !self.inside_target(&real))
        })
    }
}

/// The fingerprint of one rerun-if-changed path; `recorded` is what the card keeps.
pub(super) fn observe(path: &Path, recorded: String) -> Result<Watch, Refusal> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Watch::Gone { path: recorded }),
        Err(_) => return Err(Refusal::Fingerprint),
    };
    let kind = meta.file_type();
    if kind.is_symlink() {
        let target = std::fs::read_link(path).map_err(|_| Refusal::Fingerprint)?;
        let target = target.to_str().ok_or(Refusal::Unrepresentable)?.to_string();
        Ok(Watch::Link { path: recorded, target })
    } else if kind.is_dir() {
        let skip = |_: &str, name: &OsStr| SKIPPED_NAMES.iter().any(|s| name == OsStr::new(s));
        let sha = fingerprint_tree(path, &skip, WATCH_TREE_CAP).map_err(|_| Refusal::Fingerprint)?;
        Ok(Watch::Dir { path: recorded, sha })
    } else if kind.is_file() && meta.len() <= WATCH_FILE_LIMIT_BYTES {
        let (sha, _) = digest_file(path).map_err(|_| Refusal::Fingerprint)?;
        Ok(Watch::File { path: recorded, sha })
    } else {
        Err(Refusal::Fingerprint)
    }
}

/// True when a recorded fingerprint still matches in `scene`.
pub(super) fn watch_holds(scene: &Scene, watch: &Watch) -> bool {
    let recorded = match watch {
        Watch::File { path, .. } | Watch::Link { path, .. } | Watch::Gone { path } | Watch::Dir { path, .. } => path,
    };
    observe(&scene.resolve(recorded), recorded.clone()).is_ok_and(|now| &now == watch)
}

/// The rerun-if-changed fingerprints of a successful run: paths inside `OUT_DIR`
/// are ignored; with nothing declared, the manifest directory is fingerprinted.
pub(super) fn fingerprint_watches(scene: &Scene, found: &Directives) -> Result<(Vec<Watch>, Option<HexKey>), Refusal> {
    if found.changed.is_empty() {
        return Ok((Vec::new(), Some(scene.manifest_print()?)));
    }
    let mut watches: Vec<Watch> = Vec::new();
    for declared in &found.changed {
        let path = scene.resolve(declared);
        if scene.inside_out_dir(&path) {
            continue;
        }
        let watch = observe(&path, scene.to_tokens(declared))?;
        if !watches.contains(&watch) {
            watches.push(watch);
        }
    }
    Ok((watches, None))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::scratch_dir;

    fn scene_at(dir: &Path, pkg: &str, hash: &str) -> Scene {
        let manifest = dir.join(pkg);
        let out = manifest.join(format!("target/debug/build/{pkg}-{hash}/out"));
        std::fs::create_dir_all(&out).unwrap();
        Scene::new(out.as_os_str(), manifest.as_os_str(), &[], dir).unwrap()
    }

    #[test]
    fn yields_directives_accept_both_forms() {
        let text = "cargo:rerun-if-changed=build.rs\ncargo::rerun-if-changed=src/a.c\ncargo:rerun-if-env-changed=CC\n\
                    cargo::rustc-link-search=native=/opt/lib\ncargo:rustc-link-search=/usr/lib\nwarning: x\ncargo:rustc-cfg=foo\n";
        let found = parse_directives(text);
        assert_eq!(found.changed, vec!["build.rs", "src/a.c"]);
        assert_eq!(found.env_changed, vec!["CC"]);
        assert_eq!(found.link_search, vec!["/opt/lib", "/usr/lib"]);
    }

    #[cfg(unix)]
    #[test]
    fn yields_placeholders_round_trip() {
        let base = scratch_dir("yields-tokens");
        let real = base.join("real");
        std::fs::create_dir_all(&real).unwrap();
        std::os::unix::fs::symlink(&real, base.join("alias")).unwrap();
        let given = base.join("alias");
        let one = scene_at(&given, "demo", "aaa");
        let out_given = one.out_dir.to_str().unwrap().to_string();
        let out_canon = std::fs::canonicalize(&one.out_dir).unwrap().to_str().unwrap().to_string();
        assert_ne!(out_given, out_canon);
        let manifest = one.manifest_dir.to_str().unwrap().to_string();
        let text = format!("a={out_given}/x.rs\nb={out_canon}/y.rs\nc={manifest}/src\n");
        let tokens = one.to_tokens(&text);
        assert_eq!(tokens, format!("a={OUT_TOKEN}/x.rs\nb={OUT_TOKEN}/y.rs\nc={MANIFEST_TOKEN}/src\n"));
        assert_eq!(one.expand_tokens(&tokens), format!("a={out_given}/x.rs\nb={out_given}/y.rs\nc={manifest}/src\n"));
        let two = scene_at(&base.join("elsewhere"), "demo", "bbb");
        let moved = two.expand_tokens(&tokens);
        assert!(moved.contains(&format!("a={}/x.rs", two.out_dir.display())), "{moved}");
        assert!(moved.contains(&format!("c={}/src", two.manifest_dir.display())), "{moved}");
    }

    #[test]
    fn generated_manifest_only_paths_move_and_binary_paths_are_refused() {
        use super::super::snapshot::{capture, restore};

        let base = scratch_dir("yields-manifest-only");
        let one = scene_at(&base, "first", "a");
        let two = scene_at(&base, "second", "b");
        let stored = base.join("snapshot");
        let path = one.out_dir.join("generated.rs");
        std::fs::write(&path, format!("{}/src", one.manifest_dir.display())).unwrap();
        let items = capture(&one, &stored).unwrap();
        assert_eq!(std::fs::read_to_string(stored.join("generated.rs")).unwrap(), format!("{MANIFEST_TOKEN}/src"));
        restore(&two, &stored, &items, true).unwrap();
        assert_eq!(std::fs::read_to_string(two.out_dir.join("generated.rs")).unwrap(), format!("{}/src", two.manifest_dir.display()));

        std::fs::write(path, format!("bin\0{}", one.manifest_dir.display())).unwrap();
        assert!(matches!(capture(&one, &base.join("binary")), Err(Refusal::BinaryOutDir)));
    }

    #[test]
    fn yields_target_inference_and_word_boundaries() {
        let base = scratch_dir("yields-targets");
        let scene = scene_at(&base, "demo", "abc");
        let target = base.join("demo/target");
        assert!(scene.inside_target(&target.join("debug/deps")));
        // The grandparent holds the manifest directory, so it is not a target root.
        assert!(!scene.inside_target(&base.join("demo/src")));
        let t = target.to_str().unwrap();
        assert!(scene.mentions_target(&format!("cargo:rustc-link-search=native={t}/debug/deps")));
        assert!(scene.mentions_target(&format!("x \"{t}\"")));
        assert!(!scene.mentions_target(&format!("{t}-other/lib")));
        assert!(!scene.mentions_target(&format!("/prefix{t}/lib")));
        let triple_out = base.join("tri/target/x86_64-unknown-linux-gnu/release/build/tri-1/out");
        let other = scratch_dir("yields-targets-env");
        std::fs::create_dir_all(&triple_out).unwrap();
        let manifest = scratch_dir("yields-targets-manifest");
        let envs = [Some(other.as_os_str()), None];
        let scene = Scene::new(triple_out.as_os_str(), manifest.as_os_str(), &envs, &base).unwrap();
        assert!(scene.inside_target(&base.join("tri/target/x86_64-unknown-linux-gnu/release/deps")));
        assert!(scene.inside_target(&base.join("tri/target/release")));
        assert!(scene.inside_target(&other.join("debug")));
    }

    #[test]
    fn yields_watches_fingerprint_and_hold() {
        let base = scratch_dir("yields-watch");
        let scene = scene_at(&base, "demo", "abc");
        std::fs::write(scene.manifest_dir.join("build.rs"), b"fn main() {}").unwrap();
        std::fs::create_dir_all(scene.manifest_dir.join("vendor/.git")).unwrap();
        std::fs::write(scene.manifest_dir.join("vendor/a.c"), b"int a;").unwrap();
        let out_file = scene.out_dir.join("gen.rs");
        let found = parse_directives(&format!(
            "cargo:rerun-if-changed=build.rs\ncargo:rerun-if-changed=vendor\ncargo:rerun-if-changed=gone.txt\ncargo:rerun-if-changed={}\n",
            out_file.display()
        ));
        let (watches, all) = fingerprint_watches(&scene, &found).unwrap();
        assert!(all.is_none());
        assert_eq!(watches.len(), 3, "{watches:?}");
        assert!(matches!(&watches[2], Watch::Gone { path } if path == "gone.txt"));
        assert!(watches.iter().all(|w| watch_holds(&scene, w)));
        std::fs::write(scene.manifest_dir.join("vendor/.git/HEAD"), b"ignored").unwrap();
        assert!(watch_holds(&scene, &watches[1]));
        std::fs::write(scene.manifest_dir.join("vendor/a.c"), b"int b;").unwrap();
        assert!(!watch_holds(&scene, &watches[1]));
        let none = fingerprint_watches(&scene, &Directives::default()).unwrap();
        assert!(none.0.is_empty() && none.1.is_some());
    }

    #[test]
    fn yields_link_dirs_must_exist_outside_targets() {
        let base = scratch_dir("yields-links");
        let scene = scene_at(&base, "demo", "abc");
        let lib = scratch_dir("yields-links-lib");
        let out = scene.out_dir.display();
        assert!(scene.link_dirs_hold(&format!("cargo:rustc-link-search=native={}\n", lib.display())));
        assert!(scene.link_dirs_hold(&format!("cargo:rustc-link-search=native={out}/lib\n")));
        assert!(!scene.link_dirs_hold("cargo:rustc-link-search=native=/no/such/dir/at/all\n"));
        let deps = base.join("demo/target/debug/deps");
        std::fs::create_dir_all(&deps).unwrap();
        assert!(!scene.link_dirs_hold(&format!("cargo::rustc-link-search={}\n", deps.display())));
    }
}
