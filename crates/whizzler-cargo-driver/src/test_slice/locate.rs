//! Module-tree discovery and parallel `#[test]` locator for isolated test slicing.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use syn::{Attribute, Item};

/// One source file module inside a crate's module hierarchy.
#[derive(Clone, Debug)]
pub struct ModNode {
    pub mod_path: Vec<String>,
    pub file: PathBuf,
    pub children: BTreeMap<String, PathBuf>,
    /// Ancestor `#[cfg(...)]` predicate strings traversed along the `mod` chain to reach this file.
    pub cfg_gates: Vec<String>,
}

/// One `#[test]` (or `#[tokio::test]`, etc.) function matched by the user's filter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchedTest {
    /// Module path within the crate, including any inline `mod tests` segments.
    pub mod_path: Vec<String>,
    pub file: PathBuf,
    pub fn_name: String,
    pub full_name: String,
    pub is_async: bool,
}

/// Discovered module layout of a crate starting from its `src/lib.rs`.
#[derive(Clone, Debug)]
pub struct CrateLayout {
    pub lib_root: PathBuf,
    pub src_file_count: usize,
    pub modules: BTreeMap<Vec<String>, ModNode>,
    pub file_to_mod: BTreeMap<PathBuf, Vec<String>>,
}

/// Walks `Item::Mod` declarations starting from `lib_root` to build the crate's
/// module tree (`mod_path <-> file`), honoring both `foo.rs` / `foo/mod.rs` and `#[path = "..."]`.
pub fn discover_crate_layout(lib_root: &Path) -> Result<CrateLayout, String> {
    let root = std::fs::canonicalize(lib_root).unwrap_or_else(|_| lib_root.to_path_buf());
    if !root.is_file() {
        return Err(format!("crate root not found: {}", root.display()));
    }
    let mut modules = BTreeMap::new();
    let mut file_to_mod = BTreeMap::new();
    let mut work: Vec<(Vec<String>, PathBuf, Vec<String>, bool)> = vec![(Vec::new(), root.clone(), Vec::new(), true)];

    while !work.is_empty() {
        // Parse the current BFS frontier in parallel for fast discovery on 400+ file monoliths.
        let batch = std::mem::take(&mut work);
        let parsed: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = batch
                .into_iter()
                .map(|(mod_path, file, cfg_gates, is_root_or_mod_rs)| {
                    scope.spawn(move || {
                        let submods = extract_out_of_line_submods(&file, &mod_path, &cfg_gates, is_root_or_mod_rs);
                        (mod_path, file, cfg_gates, submods)
                    })
                })
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });

        for (mod_path, file, cfg_gates, submods) in parsed {
            let mut children = BTreeMap::new();
            for (child_mod_path, child_file, child_cfgs, child_is_mod_rs) in submods {
                if let Some(child_name) = child_mod_path.last() {
                    children.insert(child_name.clone(), child_file.clone());
                }
                if !modules.contains_key(&child_mod_path) && !file_to_mod.contains_key(&child_file) {
                    work.push((child_mod_path, child_file, child_cfgs, child_is_mod_rs));
                }
            }
            file_to_mod.insert(file.clone(), mod_path.clone());
            modules.insert(
                mod_path.clone(),
                ModNode {
                    mod_path,
                    file,
                    children,
                    cfg_gates,
                },
            );
        }
    }

    let src_file_count = modules.len();
    Ok(CrateLayout {
        lib_root: root,
        src_file_count,
        modules,
        file_to_mod,
    })
}

fn extract_out_of_line_submods(
    file: &Path,
    parent_mod_path: &[String],
    parent_cfgs: &[String],
    is_root_or_mod_rs: bool,
) -> Vec<(Vec<String>, PathBuf, Vec<String>, bool)> {
    let Ok(text) = std::fs::read_to_string(file) else {
        return Vec::new();
    };
    // Fast prefilter: skip `syn::parse_file` on leaf files containing no `mod ` keyword.
    if memchr::memmem::find(text.as_bytes(), b"mod ").is_none() {
        return Vec::new();
    }
    let Ok(parsed) = syn::parse_file(&text) else {
        return Vec::new();
    };
    let search_dir = module_child_dir(file, is_root_or_mod_rs);
    let mut out = Vec::new();
    collect_mod_items(&parsed.items, parent_mod_path, parent_cfgs, &search_dir, &mut out);
    out
}

fn collect_mod_items(
    items: &[Item],
    parent_mod_path: &[String],
    parent_cfgs: &[String],
    search_dir: &Path,
    out: &mut Vec<(Vec<String>, PathBuf, Vec<String>, bool)>,
) {
    for item in items {
        let Item::Mod(m) = item else { continue };
        let name = m.ident.to_string();
        let clean_name = name.trim_start_matches("r#").to_string();
        let mut child_path = parent_mod_path.to_vec();
        child_path.push(clean_name.clone());
        let mut child_cfgs = parent_cfgs.to_vec();
        child_cfgs.extend(extract_cfg_strings(&m.attrs));

        if let Some((_, inline_items)) = &m.content {
            let inline_dir = search_dir.join(&clean_name);
            collect_mod_items(inline_items, &child_path, &child_cfgs, &inline_dir, out);
            continue;
        }
        if let Some((resolved, is_mod_rs)) = resolve_submod_file(search_dir, &clean_name, &m.attrs) {
            let canon = std::fs::canonicalize(&resolved).unwrap_or(resolved);
            out.push((child_path, canon, child_cfgs, is_mod_rs));
        }
    }
}

fn module_child_dir(file: &Path, is_root_or_mod_rs: bool) -> PathBuf {
    let parent = file.parent().unwrap_or_else(|| Path::new("."));
    if is_root_or_mod_rs {
        parent.to_path_buf()
    } else {
        let stem = file.file_stem().and_then(|s| s.to_str()).unwrap_or_default();
        parent.join(stem)
    }
}

fn resolve_submod_file(search_dir: &Path, mod_name: &str, attrs: &[Attribute]) -> Option<(PathBuf, bool)> {
    for attr in attrs {
        if attr.path().is_ident("path")
            && let Ok(nv) = attr.meta.require_name_value()
            && let syn::Expr::Lit(syn::ExprLit { lit: syn::Lit::Str(s), .. }) = &nv.value
        {
            let p = search_dir.join(s.value());
            if p.is_file() {
                let is_mod = p.file_name().and_then(|n| n.to_str()) == Some("mod.rs");
                return Some((p, is_mod));
            }
        }
    }
    let file_style = search_dir.join(format!("{mod_name}.rs"));
    if file_style.is_file() {
        return Some((file_style, false));
    }
    let dir_style = search_dir.join(mod_name).join("mod.rs");
    if dir_style.is_file() {
        return Some((dir_style, true));
    }
    None
}

fn extract_cfg_strings(attrs: &[Attribute]) -> Vec<String> {
    let mut out = Vec::new();
    for attr in attrs {
        if attr.path().is_ident("cfg")
            && let Ok(list) = attr.meta.require_list()
        {
            out.push(list.tokens.to_string());
        }
    }
    out
}

/// Locates all `#[test]` / `#[*::test]` functions in `layout` whose full Rust module-qualified
/// name matches `filter` (substring match unless `exact == true`).
pub fn locate_matching_tests(layout: &CrateLayout, filter: &str, exact: bool) -> Result<Vec<MatchedTest>, String> {
    let nodes: Vec<&ModNode> = layout.modules.values().collect();
    let finder = memchr::memmem::Finder::new(b"test]");
    let finder_paren = memchr::memmem::Finder::new(b"test(");

    let matched: Vec<MatchedTest> = std::thread::scope(|scope| {
        let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
        let chunk_size = nodes.len().div_ceil(workers).max(1);
        let handles: Vec<_> = nodes
            .chunks(chunk_size)
            .map(|chunk| {
                let finder_bytes = finder.needle();
                let finder_paren_bytes = finder_paren.needle();
                scope.spawn(move || {
                    let f1 = memchr::memmem::Finder::new(finder_bytes);
                    let f2 = memchr::memmem::Finder::new(finder_paren_bytes);
                    let mut local = Vec::new();
                    for node in chunk {
                        let Ok(text) = std::fs::read_to_string(&node.file) else {
                            continue;
                        };
                        let bytes = text.as_bytes();
                        if f1.find(bytes).is_none() && f2.find(bytes).is_none() {
                            continue;
                        }
                        let Ok(parsed) = syn::parse_file(&text) else {
                            continue;
                        };
                        scan_items_for_tests(&parsed.items, &node.mod_path, &node.file, filter, exact, &mut local);
                    }
                    local
                })
            })
            .collect();
        let mut all = Vec::new();
        for h in handles {
            if let Ok(part) = h.join() {
                all.extend(part);
            }
        }
        all
    });

    Ok(matched)
}

fn scan_items_for_tests(
    items: &[Item],
    mod_path: &[String],
    file: &Path,
    filter: &str,
    exact: bool,
    out: &mut Vec<MatchedTest>,
) {
    for item in items {
        match item {
            Item::Fn(func) if has_test_attr(&func.attrs) => {
                let fn_name = func.sig.ident.to_string();
                let mut parts = mod_path.to_vec();
                parts.push(fn_name.clone());
                let full_name = parts.join("::");
                let matches = if filter.is_empty() {
                    true
                } else if exact {
                    full_name == filter
                } else {
                    full_name.contains(filter)
                };
                if matches {
                    out.push(MatchedTest {
                        mod_path: mod_path.to_vec(),
                        file: file.to_path_buf(),
                        fn_name,
                        full_name,
                        is_async: func.sig.asyncness.is_some(),
                    });
                }
            }
            Item::Mod(m) => {
                if let Some((_, inner)) = &m.content {
                    let mut child = mod_path.to_vec();
                    child.push(m.ident.to_string().trim_start_matches("r#").to_string());
                    scan_items_for_tests(inner, &child, file, filter, exact, out);
                }
            }
            _ => {}
        }
    }
}

/// True for `#[test]`, `#[core::prelude::v1::test]`, `#[tokio::test]`, `#[tokio::test(...)]`, etc.
pub fn has_test_attr(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|attr| {
        let segs: Vec<String> = attr.path().segments.iter().map(|s| s.ident.to_string()).collect();
        matches!(segs.last().map(String::as_str), Some("test"))
            && !matches!(segs.first().map(String::as_str), Some("cfg" | "cfg_attr"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_nested_modules_and_locates_filtered_tests() {
        let dir = std::env::temp_dir().join(format!("wz-slice-loc-{}-{}", std::process::id(), crate::session::epoch_micros()));
        std::fs::create_dir_all(dir.join("src/nested")).unwrap();
        std::fs::write(dir.join("src/lib.rs"), "#[cfg(custom_gate)]\nmod nested;\n").unwrap();
        std::fs::write(dir.join("src/nested.rs"), "pub mod leaf;\n").unwrap();
        std::fs::write(
            dir.join("src/nested/leaf.rs"),
            "pub fn add(a: i32, b: i32) -> i32 { a + b }\n\
             #[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn adds_numbers() { assert_eq!(add(1, 2), 3); }\n    #[test]\n    fn other_case() {}\n}\n",
        )
        .unwrap();

        let layout = discover_crate_layout(&dir.join("src/lib.rs")).unwrap();
        assert_eq!(layout.src_file_count, 3);
        let leaf = layout.modules.get(&vec!["nested".into(), "leaf".into()]).unwrap();
        assert_eq!(leaf.cfg_gates, vec!["custom_gate"]);

        let found = locate_matching_tests(&layout, "leaf", false).unwrap();
        assert_eq!(found.len(), 2);
        assert!(found.iter().any(|t| t.full_name == "nested::leaf::tests::adds_numbers"));

        let exact = locate_matching_tests(&layout, "nested::leaf::tests::adds_numbers", true).unwrap();
        assert_eq!(exact.len(), 1);
        assert_eq!(exact[0].fn_name, "adds_numbers");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
