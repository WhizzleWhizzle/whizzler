//! On-demand archive member pulling for splice patching.
//!
//! When a delta edit introduces a new call to a function from an unchanged linked
//! `.rlib` that was dead-stripped during the cold executable link, this module
//! pre-checks undefined symbols against the prepared base's O(log N) symbol index
//! (`WZSYMIDX` / `WZELFSY1`), locates every missing `.rcgu.o` member in a single
//! parallel pass across the executable's recorded `.rlib` archive indices, and
//! passes only those member bytes as [`wz_patcher::DemandObject`]s (pruned to
//! the minimal reachable read-only/text subgraph). Any secondary transitive
//! missing symbols discovered inside pulled members are resolved by a bounded
//! retry loop, and resolved locations are cached in `demand.hints`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use object::read::ReadCache;
use object::read::archive::{ArchiveFile, ArchiveOffset};
use object::{Object as _, ObjectSymbol as _};
use wz_patcher::{BaseBinarySymbols, DemandObject};

use super::image::{GraftVerdict, ImageDir, ImageLinks, LinkedRlib, live_delta};

/// Maximum number of demand-pull symbols/rounds per splice attempt.
const MAX_DEMAND_PULLS: usize = 16;
/// Maximum number of distinct `.rcgu.o` members pulled into a single splice.
const MAX_DEMAND_MEMBERS: usize = 8;
/// Maximum size (16 MiB) of any single pulled archive member.
const MAX_MEMBER_BYTES: usize = 16 * 1024 * 1024;
const DEMAND_HINTS_LEAF: &str = "demand.hints";

/// Unresolved-symbol markers emitted by `wz-patcher` across Mach-O ARM64,
/// Linux ELF64 AArch64, and Linux ELF64 x86-64.
const UNRESOLVED_MARKERS: &[&str] = &[
    "unresolved GOT symbol `",
    "unresolved AArch64 call/jump symbol `",
    "unresolved PLT/call symbol `",
    "unresolved call/jump symbol `",
    "unresolved local text symbol `",
    "unresolved local .text function `",
    ".eh_frame unresolved symbol `",
    ".eh_frame unresolved function `",
    "unresolved symbol `",
];

/// Extracts the backtick-quoted symbol name from a `wz-patcher` unresolved-symbol
/// fallback diagnostic, or `None` for any other refusal reason.
pub(crate) fn extract_unresolved_symbol(reason: &str) -> Option<String> {
    for marker in UNRESOLVED_MARKERS {
        if let Some(pos) = reason.find(marker) {
            let rest = &reason[pos + marker.len()..];
            if let Some(end) = rest.find('`') {
                let sym = &rest[..end];
                if !sym.is_empty() {
                    return Some(sym.to_string());
                }
            }
        }
    }
    None
}

fn strip_leading_underscore(name: &str) -> &str {
    name.strip_prefix('_').unwrap_or(name)
}

/// Collects all defined symbols (exact + `_`-stripped) and unique undefined
/// symbol spellings across primary delta objects in a single pass.
fn collect_primary_symbols(objects: &[PathBuf]) -> (HashSet<String>, Vec<String>) {
    let mut defined = HashSet::new();
    let mut undef_seen = HashSet::new();
    let mut undefined = Vec::new();
    for path in objects {
        let Ok(bytes) = std::fs::read(path) else {
            continue;
        };
        let Ok(file) = object::File::parse(bytes.as_slice()) else {
            continue;
        };
        for sym in file.symbols() {
            let Ok(name) = sym.name() else { continue };
            if name.is_empty() {
                continue;
            }
            if sym.is_definition() {
                defined.insert(name.to_string());
                if let Some(stripped) = name.strip_prefix('_') {
                    defined.insert(stripped.to_string());
                }
            } else if sym.is_undefined() {
                let raw = strip_leading_underscore(name).to_string();
                if undef_seen.insert(raw) {
                    undefined.push(name.to_string());
                }
            }
        }
    }
    (defined, undefined)
}

/// Collects every currently live delta root across the candidate `.rlib`s so we
/// never pull an edited function's stale baseline copy from its archive.
fn collect_live_delta_roots(rlibs: &[PathBuf]) -> HashSet<String> {
    let mut blocked = HashSet::new();
    for rlib in rlibs {
        if let Some((_, roots)) = live_delta(rlib) {
            for r in roots {
                if let Some(stripped) = r.strip_prefix('_') {
                    blocked.insert(stripped.to_string());
                }
                blocked.insert(r);
            }
        }
    }
    blocked
}

/// Resolves the ordered list of fresh, linked `.rlib` archives eligible for
/// on-demand member pulling along with the snapshot stamp (when available).
/// Prefers `ImageLinks::read(dir)` (which includes both workspace/dependency
/// rlibs AND sysroot rlibs with identity verification), ordering local shelf
/// rlibs first.
fn resolve_eligible_rlibs(
    dir: &ImageDir,
    publish_next_to: &Path,
    fallback_rlibs: &[PathBuf],
) -> (Vec<PathBuf>, Option<String>) {
    let shelf = super::image::shelf_of(publish_next_to);
    let (mut candidates, snap_stamp) = if let Some(links) = ImageLinks::read(dir) {
        let stamp = links.snap_stamp;
        let paths: Vec<PathBuf> = links
            .rlibs
            .into_iter()
            .filter(|r: &LinkedRlib| r.stamp != "missing" && r.path.is_file() && r.is_current())
            .map(|r| r.path)
            .collect();
        (paths, Some(stamp))
    } else {
        (fallback_rlibs.iter().filter(|p| p.is_file()).cloned().collect(), None)
    };
    candidates.sort_by(|a, b| {
        let a_local = a.starts_with(&shelf);
        let b_local = b.starts_with(&shelf);
        b_local.cmp(&a_local).then_with(|| a.cmp(b))
    });
    candidates.dedup();
    (candidates, snap_stamp)
}

/// Zero-allocation batch lookup of `wanted` (`spelling_bytes -> target_idx`)
/// across a single `.rlib` archive's symbol index.
fn find_symbols_in_one_archive(
    path: &Path,
    wanted: &HashMap<Vec<u8>, usize>,
    target_count: usize,
) -> Vec<(usize, ArchiveOffset)> {
    let Ok(file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let cache = ReadCache::new(file);
    let Ok(archive) = ArchiveFile::parse(&cache) else {
        return Vec::new();
    };
    let Ok(Some(sym_iter)) = archive.symbols() else {
        return Vec::new();
    };
    let mut found = Vec::new();
    let mut seen_idx = vec![false; target_count];
    let mut remaining = target_count;
    for entry in sym_iter {
        let Ok(entry) = entry else { continue };
        if let Some(&tidx) = wanted.get(entry.name())
            && !seen_idx[tidx]
        {
            seen_idx[tidx] = true;
            found.push((tidx, entry.offset()));
            remaining -= 1;
            if remaining == 0 {
                break;
            }
        }
    }
    found
}

/// Scans `eligible` `.rlib` archive indices in a SINGLE parallel pass with zero
/// per-entry heap allocations, returning for each target index every
/// `(rlib_path, member_offset)` that defines it.
fn find_symbols_in_rlibs<'a>(
    eligible: &'a [PathBuf],
    targets: &[String],
) -> Vec<Vec<(&'a Path, ArchiveOffset)>> {
    let mut out: Vec<Vec<(&'a Path, ArchiveOffset)>> = vec![Vec::new(); targets.len()];
    if eligible.is_empty() || targets.is_empty() {
        return out;
    }
    let mut wanted: HashMap<Vec<u8>, usize> = HashMap::with_capacity(targets.len() * 3);
    for (idx, sym) in targets.iter().enumerate() {
        let b = sym.as_bytes();
        let raw = b.strip_prefix(b"_").unwrap_or(b);
        wanted.entry(b.to_vec()).or_insert(idx);
        wanted.entry(raw.to_vec()).or_insert(idx);
        let mut pref = Vec::with_capacity(raw.len() + 1);
        pref.push(b'_');
        pref.extend_from_slice(raw);
        wanted.entry(pref).or_insert(idx);
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4)
        .min(eligible.len().max(1));
    if workers <= 1 || eligible.len() <= 4 {
        for p in eligible {
            for (tidx, off) in find_symbols_in_one_archive(p, &wanted, targets.len()) {
                out[tidx].push((p.as_path(), off));
            }
        }
        return out;
    }

    let chunk_size = eligible.len().div_ceil(workers);
    std::thread::scope(|s| {
        let wanted_ref = &wanted;
        let tcount = targets.len();
        let handles: Vec<_> = eligible
            .chunks(chunk_size)
            .map(|chunk| {
                s.spawn(move || {
                    let mut local: Vec<(usize, &'a Path, ArchiveOffset)> = Vec::new();
                    for p in chunk {
                        for (tidx, off) in find_symbols_in_one_archive(p, wanted_ref, tcount) {
                            local.push((tidx, p.as_path(), off));
                        }
                    }
                    local
                })
            })
            .collect();
        for h in handles {
            if let Ok(part) = h.join() {
                for (tidx, path, off) in part {
                    out[tidx].push((path, off));
                }
            }
        }
    });
    out
}

struct PulledMember {
    rlib_path: PathBuf,
    member_offset: ArchiveOffset,
    label: String,
    bytes: Vec<u8>,
    requested_syms: Vec<String>,
}

fn read_archive_member(rlib: &Path, offset: ArchiveOffset) -> Option<(String, Vec<u8>)> {
    let file = std::fs::File::open(rlib).ok()?;
    let cache = ReadCache::new(file);
    let archive = ArchiveFile::parse(&cache).ok()?;
    let member = archive.member(offset).ok()?;
    let data = member.data(&cache).ok()?;
    if data.is_empty() || data.len() > MAX_MEMBER_BYTES {
        return None;
    }
    let name = String::from_utf8_lossy(member.name()).into_owned();
    let rlib_leaf = rlib
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    Some((format!("{rlib_leaf}({name})"), data.to_vec()))
}

fn member_defines_symbol_weak(bytes: &[u8], sym: &str) -> Option<bool> {
    let file = object::File::parse(bytes).ok()?;
    let raw = strip_leading_underscore(sym);
    for s in file.symbols() {
        if !s.is_definition() {
            continue;
        }
        let Ok(name) = s.name() else { continue };
        if name == sym || strip_leading_underscore(name) == raw {
            return Some(s.is_weak());
        }
    }
    None
}

fn hints_path(dir: &ImageDir) -> PathBuf {
    dir.dir.join(DEMAND_HINTS_LEAF)
}

/// Reads cached `(sym, rlib_path, member_offset)` hints bound to `snap_stamp`.
fn read_demand_hints(dir: &ImageDir, snap_stamp: &str) -> Vec<(String, PathBuf, ArchiveOffset)> {
    let Ok(text) = std::fs::read_to_string(hints_path(dir)) else {
        return Vec::new();
    };
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some(snap_stamp) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for line in lines {
        let mut parts = line.splitn(3, '\t');
        let (Some(sym), Some(off_str), Some(path_str)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        if let Ok(off) = off_str.parse::<u64>()
            && !sym.is_empty()
            && !path_str.is_empty()
        {
            out.push((sym.to_string(), PathBuf::from(path_str), ArchiveOffset(off)));
        }
    }
    out
}

/// Persists resolved demand hints bound to `snap_stamp` so follow-up edits
/// pre-load the exact `.rcgu.o` members on attempt #1 without scanning archives.
fn write_demand_hints(dir: &ImageDir, snap_stamp: &str, pulled: &[PulledMember]) {
    let mut payload = String::with_capacity(256);
    payload.push_str(snap_stamp);
    payload.push('\n');
    for m in pulled {
        for sym in &m.requested_syms {
            payload.push_str(sym);
            payload.push('\t');
            payload.push_str(&m.member_offset.0.to_string());
            payload.push('\t');
            payload.push_str(&m.rlib_path.to_string_lossy());
            payload.push('\n');
        }
    }
    let _ = whizzler_depot::swap_in_owner_note(&hints_path(dir), payload.as_bytes());
}

fn push_pulled_member(
    pulled: &mut Vec<PulledMember>,
    rlib: &Path,
    offset: ArchiveOffset,
    sym: String,
) -> bool {
    if let Some(existing) = pulled
        .iter_mut()
        .find(|m| m.rlib_path == rlib && m.member_offset.0 == offset.0)
    {
        if !existing.requested_syms.iter().any(|s| s == &sym) {
            existing.requested_syms.push(sym);
        }
        return true;
    }
    if pulled.len() >= MAX_DEMAND_MEMBERS {
        return false;
    }
    let Some((label, bytes)) = read_archive_member(rlib, offset) else {
        return false;
    };
    pulled.push(PulledMember {
        rlib_path: rlib.to_path_buf(),
        member_offset: offset,
        label,
        bytes,
        requested_syms: vec![sym],
    });
    true
}

fn choose_hit<'a>(
    pulled: &[PulledMember],
    hits: &[(&'a Path, ArchiveOffset)],
    sym: &str,
) -> Option<(&'a Path, ArchiveOffset)> {
    if hits.is_empty() {
        return None;
    }
    if hits.len() == 1 {
        return Some(hits[0]);
    }
    // Allow multiple archive hits ONLY if the chosen candidate is a weak
    // (ODR-identical generic/comdat) definition; otherwise fail closed on ambiguity.
    let prefer_pulled = hits
        .iter()
        .copied()
        .find(|(p, _)| pulled.iter().any(|m| m.rlib_path == *p))
        .unwrap_or(hits[0]);
    let (_, bytes) = read_archive_member(prefer_pulled.0, prefer_pulled.1)?;
    (member_defines_symbol_weak(&bytes, sym) == Some(true)).then_some(prefer_pulled)
}

fn run_graft_with_pulled(
    dir: &ImageDir,
    publish_next_to: &Path,
    objects: &[PathBuf],
    pulled: &[PulledMember],
    roots: &[String],
    require_unwind: bool,
) -> GraftVerdict {
    let requested_slices: Vec<Vec<&str>> = pulled
        .iter()
        .map(|m| m.requested_syms.iter().map(String::as_str).collect())
        .collect();
    let demand_refs: Vec<DemandObject<'_>> = pulled
        .iter()
        .zip(requested_slices.iter())
        .map(|(m, syms)| DemandObject {
            label: &m.label,
            bytes: &m.bytes,
            requested_syms: syms.as_slice(),
        })
        .collect();
    super::image::graft_with_demand(dir, publish_next_to, objects, &demand_refs, roots, require_unwind)
}

/// Patches a private copy of the prepared base, automatically pulling minimal
/// reachable subgraphs from unchanged linked `.rlib` members when a delta
/// introduces calls to dead-stripped library functions.
pub fn graft_with_rlibs(
    dir: &ImageDir,
    publish_next_to: &Path,
    objects: &[PathBuf],
    roots: &[String],
    rlibs: &[PathBuf],
    require_unwind: bool,
) -> GraftVerdict {
    if objects.is_empty() {
        return super::image::graft(dir, publish_next_to, objects, roots, require_unwind);
    }

    let mut preloaded: Vec<PulledMember> = Vec::new();
    let mut cached_eligible: Option<(Vec<PathBuf>, Option<String>)> = None;
    let mut cached_primary: Option<(HashSet<String>, Vec<String>)> = None;
    let mut cached_live_roots: Option<HashSet<String>> = None;

    // Fast pre-flight: when the prepared base + O(log N) symidx sidecar exist,
    // check all undefined symbols of `objects` up front (~2–3 ms) so multi-symbol
    // new-call edits (like `main_new_call`) pull ALL missing `.rcgu.o` members
    // in a SINGLE parallel archive scan and succeed on patcher attempt #1.
    let symidx = dir.symidx();
    if dir.prepared.is_file()
        && symidx.is_file()
        && let Ok(base_syms) = BaseBinarySymbols::open_with_symidx(&dir.prepared, Some(&symidx))
    {
        let (primary_defined, primary_undefs) = collect_primary_symbols(objects);
        let missing: Vec<String> = primary_undefs
            .iter()
            .filter(|u| {
                let raw = strip_leading_underscore(u);
                !primary_defined.contains(u.as_str())
                    && !primary_defined.contains(raw)
                    && !base_syms.contains_extern(u)
                    && !base_syms.contains_extern(raw)
            })
            .cloned()
            .collect();
        if !missing.is_empty() && missing.len() <= MAX_DEMAND_PULLS {
            let (eligible, snap_stamp) = resolve_eligible_rlibs(dir, publish_next_to, rlibs);
            let live_roots = collect_live_delta_roots(&eligible);
            let eligible_set: HashSet<&Path> = eligible.iter().map(PathBuf::as_path).collect();
            let hints = snap_stamp
                .as_deref()
                .map(|st| read_demand_hints(dir, st))
                .unwrap_or_default();

            let mut still_missing = Vec::new();
            for sym in missing {
                let raw = strip_leading_underscore(&sym);
                if live_roots.contains(&sym) || live_roots.contains(raw) {
                    continue;
                }
                if let Some((_, rlib_path, offset)) = hints.iter().find(|(hs, rp, _)| {
                    (hs == &sym || strip_leading_underscore(hs) == raw)
                        && eligible_set.contains(rp.as_path())
                }) && push_pulled_member(&mut preloaded, rlib_path, *offset, sym.clone())
                {
                    continue;
                }
                still_missing.push(sym);
            }

            if !still_missing.is_empty() && !eligible.is_empty() {
                let batch_hits = find_symbols_in_rlibs(&eligible, &still_missing);
                for (sym, hits) in still_missing.into_iter().zip(batch_hits) {
                    if let Some(existing) = preloaded
                        .iter_mut()
                        .find(|m| member_defines_symbol_weak(&m.bytes, &sym).is_some())
                    {
                        if !existing.requested_syms.iter().any(|s| s == &sym) {
                            existing.requested_syms.push(sym);
                        }
                        continue;
                    }
                    if let Some((rlib, off)) = choose_hit(&preloaded, &hits, &sym) {
                        push_pulled_member(&mut preloaded, rlib, off, sym);
                    }
                }
            }
            cached_eligible = Some((eligible, snap_stamp));
            cached_live_roots = Some(live_roots);
        }
        cached_primary = Some((primary_defined, primary_undefs));
    } else if hints_path(dir).is_file() {
        let (eligible, snap_stamp) = resolve_eligible_rlibs(dir, publish_next_to, rlibs);
        if let Some(ref stamp) = snap_stamp {
            let hints = read_demand_hints(dir, stamp);
            if !hints.is_empty() {
                let (primary_defined, primary_undefs) = collect_primary_symbols(objects);
                let undef_raw: HashSet<&str> = primary_undefs
                    .iter()
                    .map(|u| strip_leading_underscore(u))
                    .collect();
                let live_roots = collect_live_delta_roots(&eligible);
                let eligible_set: HashSet<&Path> = eligible.iter().map(PathBuf::as_path).collect();
                for (sym, rlib_path, offset) in hints {
                    let raw = strip_leading_underscore(&sym);
                    if undef_raw.contains(raw)
                        && !primary_defined.contains(&sym)
                        && !primary_defined.contains(raw)
                        && !live_roots.contains(&sym)
                        && !live_roots.contains(raw)
                        && eligible_set.contains(rlib_path.as_path())
                    {
                        push_pulled_member(&mut preloaded, &rlib_path, offset, sym);
                    }
                }
                cached_primary = Some((primary_defined, primary_undefs));
                cached_live_roots = Some(live_roots);
            }
        }
        cached_eligible = Some((eligible, snap_stamp));
    }

    let first = if !preloaded.is_empty() {
        match run_graft_with_pulled(dir, publish_next_to, objects, &preloaded, roots, require_unwind) {
            verdict @ GraftVerdict::Patched { .. } => {
                if let Some((_, Some(ref stamp))) = cached_eligible {
                    write_demand_hints(dir, stamp, &preloaded);
                }
                return verdict;
            }
            GraftVerdict::Refused(why) if extract_unresolved_symbol(&why).is_some() => {
                GraftVerdict::Refused(why)
            }
            GraftVerdict::Refused(_) => {
                preloaded.clear();
                super::image::graft_with_demand(dir, publish_next_to, objects, &[], roots, require_unwind)
            }
        }
    } else {
        super::image::graft_with_demand(dir, publish_next_to, objects, &[], roots, require_unwind)
    };

    let GraftVerdict::Refused(mut last_why) = first else {
        return first;
    };
    if extract_unresolved_symbol(&last_why).is_none() {
        return GraftVerdict::Refused(last_why);
    }

    let (eligible, snap_stamp) = cached_eligible
        .unwrap_or_else(|| resolve_eligible_rlibs(dir, publish_next_to, rlibs));
    if eligible.is_empty() {
        return GraftVerdict::Refused(last_why);
    }
    let (primary_defined, _) = cached_primary.unwrap_or_else(|| collect_primary_symbols(objects));
    let live_roots = cached_live_roots.unwrap_or_else(|| collect_live_delta_roots(&eligible));

    let mut pulled = preloaded;
    let mut requested_seen: HashSet<String> = pulled
        .iter()
        .flat_map(|m| m.requested_syms.iter().map(|s| strip_leading_underscore(s).to_string()))
        .collect();

    for _ in 0..MAX_DEMAND_PULLS {
        let Some(sym) = extract_unresolved_symbol(&last_why) else {
            break;
        };
        let raw = strip_leading_underscore(&sym).to_string();
        if !requested_seen.insert(raw.clone())
            || primary_defined.contains(&sym)
            || primary_defined.contains(&raw)
            || live_roots.contains(&sym)
            || live_roots.contains(&raw)
        {
            break;
        }

        // First check if an already-pulled member defines this symbol.
        if let Some(existing) = pulled
            .iter_mut()
            .find(|m| member_defines_symbol_weak(&m.bytes, &sym).is_some())
        {
            if !existing.requested_syms.iter().any(|s| s == &sym) {
                existing.requested_syms.push(sym);
            }
        } else {
            let batch = find_symbols_in_rlibs(&eligible, std::slice::from_ref(&sym));
            let Some((rlib, off)) = choose_hit(&pulled, &batch[0], &sym) else {
                break;
            };
            if !push_pulled_member(&mut pulled, rlib, off, sym) {
                break;
            }
        }

        match run_graft_with_pulled(dir, publish_next_to, objects, &pulled, roots, require_unwind) {
            verdict @ GraftVerdict::Patched { .. } => {
                if let Some(ref stamp) = snap_stamp {
                    write_demand_hints(dir, stamp, &pulled);
                }
                return verdict;
            }
            GraftVerdict::Refused(next_why) => last_why = next_why,
        }
    }

    GraftVerdict::Refused(last_why)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_unresolved_symbol_matches_macho_and_elf_diagnostics() {
        assert_eq!(
            extract_unresolved_symbol(
                "_RNvCs1_3nsh4main: unresolved GOT symbol `_RNvXs_8nsh_core8ByteSize7Display3fmt`"
            )
            .as_deref(),
            Some("_RNvXs_8nsh_core8ByteSize7Display3fmt"),
        );
        assert_eq!(
            extract_unresolved_symbol("unresolved AArch64 call/jump symbol `foo_bar`").as_deref(),
            Some("foo_bar"),
        );
        assert_eq!(
            extract_unresolved_symbol("unresolved PLT/call symbol `baz`").as_deref(),
            Some("baz"),
        );
        assert_eq!(
            extract_unresolved_symbol("__DATA,__const: unresolved symbol `__RNv_display`").as_deref(),
            Some("__RNv_display"),
        );
        assert_eq!(
            extract_unresolved_symbol(".eh_frame unresolved function `my_fn`").as_deref(),
            Some("my_fn"),
        );
        assert_eq!(
            extract_unresolved_symbol("required delta root `foo` not found in ELF64 .text"),
            None,
        );
    }
}
