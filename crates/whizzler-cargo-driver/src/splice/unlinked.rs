//! A missing driver root is optional only for an unlinked library definition.
//! Never infer absence from the patcher's filtered text slots or symbol cache.

use std::collections::HashSet;
use std::path::Path;

use object::read::{ReadCache, archive::ArchiveFile};
use object::{Architecture, BinaryFormat, Object, ObjectKind, ObjectSection, ObjectSymbol, SymbolKind};

use super::LiveDelta;
use super::image::{ImageDir, ImageLinks, rlib_identity};
use crate::hotedit::recipe::{Recipe, recipe_path};
use crate::rustcwrap::invocation::read_rustc_line;

// Keep the check on expanded linker arguments bound to this snapshot's static
// signature. Legacy manifests and links with filters have no such evidence.
const UNFILTERED: &str = "unfiltered-v1:";

pub(super) fn link_stamp(stamp: String, words: &[String]) -> String {
    if unfiltered(words) { format!("{UNFILTERED}{stamp}") } else { stamp }
}

// Accept rustc's split and joined codegen options as well as link-arg,
// link-args, -Xlinker and comma-separated -Wl arguments. An unexpanded
// response file can conceal a filter. -dead_strip itself is safe.
fn unfiltered(words: &[String]) -> bool {
    !words.is_empty() && !words.iter().any(|arg| {
        arg.split(|c: char| c.is_ascii_whitespace() || c == ',').any(|word| {
            let option = word.strip_prefix("-C").or_else(|| word.strip_prefix("--codegen=")).unwrap_or(word);
            if let Some(mode) = option.strip_prefix("strip=") {
                return mode != "none";
            }
            option.split('=').any(|flag| {
                matches!(flag, "-s" | "-S" | "-x" | "-X" | "--discard-all" | "--discard-locals"
                    | "-no_exported_symbols" | "-exported_symbol" | "-unexported_symbol"
                    | "-exported_symbols_list" | "-unexported_symbols_list"
                    | "-non_global_symbols_strip_list" | "-non_global_symbols_no_strip_list"
                    | "--version-script" | "--retain-symbols-file")
                    || flag.starts_with("--strip") || flag.starts_with("-strip")
                    || (flag.starts_with('@') && !matches!(flag.split('/').next(),
                        Some("@rpath" | "@loader_path" | "@executable_path")))
            })
        })
    })
}

/// Read just the archive index and matching member headers. A bad or missing
/// index leaves the original roots mandatory.
fn indexed(rlib: &Path, wanted: &HashSet<&[u8]>) -> Option<HashSet<Vec<u8>>> {
    let cache = ReadCache::new(std::fs::File::open(rlib).ok()?);
    let archive = ArchiveFile::parse(&cache).ok()?;
    let mut found = HashSet::new();
    for symbol in archive.symbols().ok()?? {
        let symbol = symbol.ok()?;
        let name = symbol.name();
        for spelling in [Some(name), name.strip_prefix(b"_")].into_iter().flatten() {
            if wanted.contains(spelling) {
                archive.member(symbol.offset()).ok()?;
                found.insert(spelling.to_vec());
            }
        }
    }
    Some(found)
}

/// A surviving local symbol cannot rule out a partially stripped ELF image.
/// Only consider the ordinary symbol table of an unfiltered arm64 Mach-O.
fn absent(bytes: &[u8], deltas: &[LiveDelta]) -> Option<HashSet<String>> {
    let file = object::File::parse(bytes).ok()?;
    if file.format() != BinaryFormat::MachO || file.architecture() != Architecture::Aarch64
        || file.kind() != ObjectKind::Executable
    {
        return None;
    }
    let text = file.section_by_name("__text")?;
    if text.segment_name().ok()?? != "__TEXT" {
        return None;
    }

    let roots = || deltas.iter().flat_map(|(_, _, names)| names.iter());
    let mut names: HashSet<&[u8]> = roots().map(String::as_bytes).collect();
    names.extend(roots().filter_map(|r| r.as_bytes().strip_prefix(b"_")));
    if !file.symbols().any(|s| {
        s.is_local() && s.kind() == SymbolKind::Text && s.section_index() == Some(text.index())
            && s.address().wrapping_sub(text.address()) < text.size()
            && s.name_bytes().is_ok_and(|n| !n.is_empty())
    }) {
        return None;
    }
    for symbol in file.symbols().chain(file.dynamic_symbols()) {
        let name = symbol.name_bytes().ok()?;
        // Any occurrence vetoes omission, including data, undefined symbols
        // and names that occur at several addresses.
        names.remove(name);
        if let Some(raw) = name.strip_prefix(b"_") {
            names.remove(raw);
        }
    }
    let mut absent = HashSet::new();
    for root in roots() {
        if names.contains(root.as_bytes())
            && root.as_bytes().strip_prefix(b"_").is_none_or(|raw| names.contains(raw))
        {
            absent.insert(root.clone());
        }
    }
    Some(absent)
}

pub(super) fn active(output: &Path, mut deltas: Vec<LiveDelta>) -> Vec<LiveDelta> {
    if deltas.is_empty() {
        return deltas;
    }
    let dir = ImageDir::of(output);
    let Some(links) = ImageLinks::read(&dir).filter(|m| m.output == output && m.statics.starts_with(UNFILTERED)) else {
        return deltas;
    };
    // The published file can already be patched, or temporarily unlinked by Cargo.
    // Look up the recipe by the exact output named in the snapshot manifest.
    let Some(recipe) = Recipe::read(&recipe_path(output)) else { return deltas };
    if !recipe.exe || recipe.rlib != output || !unfiltered(&recipe.argv) {
        return deltas;
    }
    let Some(line) = read_rustc_line(recipe.argv) else { return deltas };
    if !line.yields_exe() || line.opt_level().is_some_and(|v| v != "0")
        || line.target.as_deref().is_some_and(|t| t != "aarch64-apple-darwin")
    {
        return deltas;
    }
    let Some(missing) = std::fs::read(&dir.snap).ok().and_then(|b| absent(&b, &deltas)) else {
        return deltas;
    };
    deltas.retain_mut(|(rlib, _, roots)| {
        let wanted: HashSet<_> = roots.iter().filter(|r| missing.contains(*r)).map(String::as_bytes).collect();
        if wanted.is_empty() {
            return true;
        }
        let Some(link) = links.rlibs.iter().find(|r| r.path == *rlib) else { return true };
        if link.stamp == "missing" || rlib_identity(rlib) != link.stamp {
            return true;
        }
        let Some(dead) = indexed(rlib, &wanted) else { return true };
        roots.retain(|r| !dead.contains(r.as_bytes()));
        !roots.is_empty()
    });
    deltas
}
