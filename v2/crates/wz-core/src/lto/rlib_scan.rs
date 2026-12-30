//! Pure `.rlib` (`ar`) scanning, reachability selection, and native-only archive rewriting.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{DataId, Linkage as IrLinkage};
use wz_target::{ObjectFormat, TargetSpec};

use crate::lto::{LtoInputModule, is_object_member_name};
use crate::pre_lto::{
    WzSymbolSummary, decode_wzlt_bundle_full, decode_wzlt_reach_summary, unpack_owner_prio,
};

/// Returns the path for a generated LTO artifact by substituting `__WZ_PART__` in `template`.
pub fn format_temp_artifact_path(template: &str, part_name: &str) -> PathBuf {
    PathBuf::from(template.replace("__WZ_PART__", part_name))
}

/// and non-object members (`lib.rmeta`, etc.) without reading their payloads, and invokes
/// `pred` on each `.o`/`.obj` member until one matches.
///
/// Handles SVR4/GNU/MSVC `//` long-name tables and BSD `#1/<len>` extended filenames with
/// strict bounds checks. Returns `false` on I/O errors or malformed archives.
pub fn rlib_any_object_member(path: &std::path::Path, mut pred: impl FnMut(&[u8]) -> bool) -> bool {
    use std::io::{BufReader, Read, Seek, SeekFrom};

    let Ok(file) = fs::File::open(path) else {
        return false;
    };
    let Ok(meta) = file.metadata() else {
        return false;
    };
    let file_len = meta.len();
    const AR_MAGIC: &[u8; 8] = b"!<arch>\n";
    if file_len < AR_MAGIC.len() as u64 {
        return false;
    }

    let mut reader = BufReader::new(file);
    let mut magic = [0u8; 8];
    if reader.read_exact(&mut magic).is_err() || &magic != AR_MAGIC {
        return false;
    }

    let mut pos: u64 = AR_MAGIC.len() as u64;
    let mut long_names: Vec<u8> = Vec::new();
    let mut member_buf: Vec<u8> = Vec::new();
    let mut hdr = [0u8; 60];

    while pos < file_len {
        let Some(hdr_end) = pos.checked_add(60).filter(|&e| e <= file_len) else {
            return false;
        };
        if reader.read_exact(&mut hdr).is_err() || &hdr[58..60] != b"`\n" {
            return false;
        }
        let Ok(raw_name) = std::str::from_utf8(&hdr[0..16]) else {
            return false;
        };
        let Ok(size_str) = std::str::from_utf8(&hdr[48..58]) else {
            return false;
        };
        let Ok(size) = size_str.trim().parse::<u64>() else {
            return false;
        };
        let Some(body_end) = hdr_end.checked_add(size).filter(|&e| e <= file_len) else {
            return false;
        };
        let Some(next_pos) = body_end.checked_add(size & 1).map(|e| e.min(file_len)) else {
            return false;
        };
        let pad = next_pos - body_end;
        let trimmed = raw_name.trim_end();

        if trimmed == "/" || trimmed == "/SYM64/" {
            let Ok(delta) = i64::try_from(size.saturating_add(pad)) else {
                return false;
            };
            if reader.seek(SeekFrom::Current(delta)).is_err() {
                return false;
            }
            pos = next_pos;
            continue;
        }
        if trimmed == "//" {
            let Ok(table_len) = usize::try_from(size) else {
                return false;
            };
            long_names.clear();
            if reader.by_ref().take(size).read_to_end(&mut long_names).is_err()
                || long_names.len() != table_len
            {
                return false;
            }
            if pad > 0 && reader.seek(SeekFrom::Current(pad as i64)).is_err() {
                return false;
            }
            pos = next_pos;
            continue;
        }

        let (name, payload_size) = if let Some(len_str) = trimmed.strip_prefix("#1/") {
            let Ok(name_len) = len_str.trim().parse::<usize>() else {
                return false;
            };
            let name_len_u64 = name_len as u64;
            if name_len_u64 > size {
                return false;
            }
            let mut name_bytes = vec![0u8; name_len];
            if reader.read_exact(&mut name_bytes).is_err() {
                return false;
            }
            let end = name_bytes
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_bytes.len());
            let Ok(name) = std::str::from_utf8(&name_bytes[..end]) else {
                return false;
            };
            (name.to_owned(), size - name_len_u64)
        } else if let Some(off_str) = trimmed.strip_prefix('/') {
            let Ok(off) = off_str.trim().parse::<usize>() else {
                return false;
            };
            let Some(tail) = long_names.get(off..) else {
                return false;
            };
            let end = tail
                .iter()
                .position(|&b| b == 0 || b == b'\n')
                .unwrap_or(tail.len());
            let slice = tail[..end].strip_suffix(b"/").unwrap_or(&tail[..end]);
            (String::from_utf8_lossy(slice).into_owned(), size)
        } else {
            (trimmed.trim_end_matches('/').to_owned(), size)
        };

        if !name.starts_with("__.SYMDEF") && is_object_member_name(&name) {
            let Ok(plen) = usize::try_from(payload_size) else {
                return false;
            };
            member_buf.clear();
            if reader
                .by_ref()
                .take(payload_size)
                .read_to_end(&mut member_buf)
                .is_err()
                || member_buf.len() != plen
            {
                return false;
            }
            if pred(&member_buf) {
                return true;
            }
            if pad > 0 && reader.seek(SeekFrom::Current(pad as i64)).is_err() {
                return false;
            }
        } else {
            let Ok(delta) = i64::try_from(payload_size.saturating_add(pad)) else {
                return false;
            };
            if reader.seek(SeekFrom::Current(delta)).is_err() {
                return false;
            }
        }
        pos = next_pos;
    }
    false
}

/// Returns `true` if `rlib_path` is a static archive containing at least one object
/// member with an embedded non-alloc `.wzir` (`__WZIR,__wzir`) section.
pub fn rlib_contains_wzir(rlib_path: &std::path::Path) -> bool {
    rlib_any_object_member(rlib_path, |bytes| {
        wz_obj::inspect_wzir_member_borrowed(bytes).is_ok_and(|info| info.wzir.is_some())
    })
}

pub fn rlib_contains_lazy_stub(path: &std::path::Path) -> bool {
    rlib_any_object_member(path, |bytes| {
        wz_obj::inspect_wzir_member_borrowed(bytes)
            .is_ok_and(|info| info.wzir.is_some() && info.is_deferred)
    })
}

/// Backing storage for a pending `.wzir` member payload.
///
/// `ArchiveRange` defers materializing `.wzir` bytes until a member survives
/// `WZRS` reachability selection; `Owned` supports in-memory fixtures and tests.
#[derive(Clone, Debug)]
pub enum PendingWzirPayload {
    Owned(Vec<u8>),
    ArchiveRange {
        path: Arc<PathBuf>,
        offset: u64,
        len: usize,
    },
}

impl PendingWzirPayload {
    pub fn load_bytes(&self) -> Result<Cow<'_, [u8]>, String> {
        match self {
            Self::Owned(bytes) => Ok(Cow::Borrowed(bytes.as_slice())),
            Self::ArchiveRange { path, offset, len } => {
                use std::io::{Read, Seek, SeekFrom};
                let mut file = fs::File::open(path.as_ref())
                    .map_err(|e| format!("failed to open rlib `{}`: {e}", path.display()))?;
                file.seek(SeekFrom::Start(*offset)).map_err(|e| {
                    format!("failed to seek rlib `{}` to {offset}: {e}", path.display())
                })?;
                let mut buf = vec![0u8; *len];
                file.read_exact(&mut buf).map_err(|e| {
                    format!(
                        "failed to read {len} .wzir bytes from `{}`: {e}",
                        path.display()
                    )
                })?;
                Ok(Cow::Owned(buf))
            }
        }
    }
}

pub struct PendingWzirMember {
    pub member_name: String,
    pub payload: PendingWzirPayload,
    pub summary: Option<WzSymbolSummary>,
}

impl PendingWzirMember {
    /// Returns the materialized `.wzir` payload bytes for this member.
    pub fn load_bytes(&self) -> Result<Cow<'_, [u8]>, String> {
        self.payload.load_bytes()
    }
}

pub struct ScannedLazyArchive {
    pub cnum: u32,
    pub crate_name: String,
    pub has_wzir: bool,
    pub all_wzir_lazy: bool,
    pub pending_wzir: Vec<PendingWzirMember>,
    pub native_members: Vec<(String, Vec<u8>)>,
    pub native_undefs: Vec<String>,
}

pub struct ScannedArchive {
    pub has_wzir: bool,
    pub wzir_modules: Vec<LtoInputModule>,
    pub native_undefs: Vec<String>,
}

pub fn scan_rlib_archive_lazy(
    cnum: u32,
    crate_name: String,
    rlib_path: PathBuf,
    parse_wzir: bool,
) -> Result<ScannedLazyArchive, String> {
    use std::io::{BufReader, Read, Seek, SeekFrom};

    let empty = || ScannedLazyArchive {
        cnum,
        crate_name: crate_name.clone(),
        has_wzir: false,
        all_wzir_lazy: false,
        pending_wzir: Vec::new(),
        native_members: Vec::new(),
        native_undefs: Vec::new(),
    };

    let file = fs::File::open(&rlib_path)
        .map_err(|e| format!("failed to read rlib `{}`: {e}", rlib_path.display()))?;
    let Ok(meta) = file.metadata() else {
        return Ok(empty());
    };
    let file_len = meta.len();
    const AR_MAGIC: &[u8; 8] = b"!<arch>\n";
    if file_len < AR_MAGIC.len() as u64 {
        return Ok(empty());
    }

    let mut reader = BufReader::new(file);
    let mut magic = [0u8; 8];
    if reader.read_exact(&mut magic).is_err() || &magic != AR_MAGIC {
        return Ok(empty());
    }

    let mut pos: u64 = AR_MAGIC.len() as u64;
    let mut long_names: Vec<u8> = Vec::new();
    let mut member_buf: Vec<u8> = Vec::new();
    let mut hdr = [0u8; 60];

    let mut has_wzir = false;
    let mut all_wzir_lazy = true;
    let shared_rlib_path = Arc::new(rlib_path.clone());
    let mut pending_wzir_members: Vec<PendingWzirMember> = Vec::new();
    let mut native_spans: Vec<(String, u64, u64)> = Vec::new();
    let mut native_undefs = Vec::new();

    while pos < file_len {
        let Some(hdr_end) = pos.checked_add(60).filter(|&e| e <= file_len) else {
            return Ok(empty());
        };
        if reader.read_exact(&mut hdr).is_err() || &hdr[58..60] != b"`\n" {
            return Ok(empty());
        }
        let Ok(raw_name) = std::str::from_utf8(&hdr[0..16]) else {
            return Ok(empty());
        };
        let Ok(size_str) = std::str::from_utf8(&hdr[48..58]) else {
            return Ok(empty());
        };
        let Ok(size) = size_str.trim().parse::<u64>() else {
            return Ok(empty());
        };
        let Some(body_end) = hdr_end.checked_add(size).filter(|&e| e <= file_len) else {
            return Ok(empty());
        };
        let Some(next_pos) = body_end.checked_add(size & 1).map(|e| e.min(file_len)) else {
            return Ok(empty());
        };
        let pad = next_pos - body_end;
        let trimmed = raw_name.trim_end();

        if trimmed == "/" || trimmed == "/SYM64/" {
            let Ok(delta) = i64::try_from(size.saturating_add(pad)) else {
                return Ok(empty());
            };
            if reader.seek(SeekFrom::Current(delta)).is_err() {
                return Ok(empty());
            }
            pos = next_pos;
            continue;
        }
        if trimmed == "//" {
            let Ok(table_len) = usize::try_from(size) else {
                return Ok(empty());
            };
            long_names.clear();
            if reader.by_ref().take(size).read_to_end(&mut long_names).is_err()
                || long_names.len() != table_len
            {
                return Ok(empty());
            }
            if pad > 0 && reader.seek(SeekFrom::Current(pad as i64)).is_err() {
                return Ok(empty());
            }
            pos = next_pos;
            continue;
        }

        let (name, payload_off, payload_size) = if let Some(len_str) = trimmed.strip_prefix("#1/") {
            let Ok(name_len) = len_str.trim().parse::<usize>() else {
                return Ok(empty());
            };
            let name_len_u64 = name_len as u64;
            if name_len_u64 > size {
                return Ok(empty());
            }
            let mut name_bytes = vec![0u8; name_len];
            if reader.read_exact(&mut name_bytes).is_err() {
                return Ok(empty());
            }
            let end = name_bytes
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_bytes.len());
            let Ok(name) = std::str::from_utf8(&name_bytes[..end]) else {
                return Ok(empty());
            };
            (name.to_owned(), hdr_end + name_len_u64, size - name_len_u64)
        } else if let Some(off_str) = trimmed.strip_prefix('/') {
            let Ok(off) = off_str.trim().parse::<usize>() else {
                return Ok(empty());
            };
            let Some(tail) = long_names.get(off..) else {
                return Ok(empty());
            };
            let end = tail
                .iter()
                .position(|&b| b == 0 || b == b'\n')
                .unwrap_or(tail.len());
            let slice = tail[..end].strip_suffix(b"/").unwrap_or(&tail[..end]);
            (String::from_utf8_lossy(slice).into_owned(), hdr_end, size)
        } else {
            (trimmed.trim_end_matches('/').to_owned(), hdr_end, size)
        };

        // Skip symbol tables and `.rmeta` metadata blobs without reading payloads into RAM;
        // preserve all non-`.wzir` archive members (including Windows COFF short-import
        // `*.dll` entries and bundled native libs/objects) when rebuilding eager `.rlib`s.
        let lower_name = name.to_ascii_lowercase();
        if name.starts_with("__.SYMDEF")
            || lower_name == "lib.rmeta"
            || lower_name.ends_with(".rmeta")
        {
            let Ok(delta) = i64::try_from(payload_size.saturating_add(pad)) else {
                return Ok(empty());
            };
            if reader.seek(SeekFrom::Current(delta)).is_err() {
                return Ok(empty());
            }
            pos = next_pos;
            continue;
        }

        if is_object_member_name(&name) {
            let Ok(plen) = usize::try_from(payload_size) else {
                return Ok(empty());
            };
            member_buf.clear();
            if reader
                .by_ref()
                .take(payload_size)
                .read_to_end(&mut member_buf)
                .is_err()
                || member_buf.len() != plen
            {
                return Ok(empty());
            }
            if pad > 0 && reader.seek(SeekFrom::Current(pad as i64)).is_err() {
                return Ok(empty());
            }
            match wz_obj::inspect_wzir_member_borrowed(&member_buf) {
                Ok(info) => {
                    if let Some(wzir_slice) = info.wzir {
                        has_wzir = true;
                        let is_lazy = info.is_deferred;
                        if !is_lazy {
                            all_wzir_lazy = false;
                            if !parse_wzir {
                                // Mixed `[lazy, eager, ...]` archive under lazy-only mode: discard
                                // earlier lazy descriptors immediately since this archive will not be absorbed.
                                pending_wzir_members.clear();
                            }
                        }
                        if parse_wzir || all_wzir_lazy {
                            let summary = decode_wzlt_reach_summary(wzir_slice);
                            let base = member_buf.as_ptr() as usize;
                            let ptr = wzir_slice.as_ptr() as usize;
                            let end = ptr.checked_add(wzir_slice.len());
                            let payload =
                                if ptr >= base && end.is_some_and(|e| e <= base + member_buf.len())
                                {
                                    PendingWzirPayload::ArchiveRange {
                                        path: Arc::clone(&shared_rlib_path),
                                        offset: payload_off + (ptr - base) as u64,
                                        len: wzir_slice.len(),
                                    }
                                } else {
                                    PendingWzirPayload::Owned(wzir_slice.to_vec())
                                };
                            pending_wzir_members.push(PendingWzirMember {
                                member_name: name,
                                payload,
                                summary,
                            });
                        }
                    } else {
                        native_undefs.extend(info.undefined_symbols);
                        if parse_wzir {
                            native_spans.push((name, payload_off, payload_size));
                        }
                    }
                }
                Err(_) => {
                    if parse_wzir {
                        native_spans.push((name, payload_off, payload_size));
                    }
                }
            }
        } else {
            if parse_wzir {
                native_spans.push((name, payload_off, payload_size));
            }
            let Ok(delta) = i64::try_from(payload_size.saturating_add(pad)) else {
                return Ok(empty());
            };
            if reader.seek(SeekFrom::Current(delta)).is_err() {
                return Ok(empty());
            }
        }
        pos = next_pos;
    }

    if !has_wzir {
        all_wzir_lazy = false;
    }
    // Only read back non-`.wzir` archive members when this `.rlib` will actually be
    // rebuilt into a native-only archive (eager `.rlib` absorbed by cross-crate LTO).
    let native_members = if has_wzir && !all_wzir_lazy && parse_wzir {
        let mut out = Vec::with_capacity(native_spans.len());
        for (name, offset, size) in native_spans {
            let Ok(plen) = usize::try_from(size) else {
                return Ok(empty());
            };
            if reader.seek(SeekFrom::Start(offset)).is_err() {
                return Ok(empty());
            }
            let mut buf = vec![0u8; plen];
            if reader.read_exact(&mut buf).is_err() {
                return Ok(empty());
            }
            out.push((name, buf));
        }
        out
    } else {
        Vec::new()
    };
    let pending_wzir = if parse_wzir || all_wzir_lazy {
        pending_wzir_members
    } else {
        Vec::new()
    };
    Ok(ScannedLazyArchive {
        cnum,
        crate_name,
        has_wzir,
        all_wzir_lazy,
        pending_wzir,
        native_members,
        native_undefs,
    })
}

pub fn scan_rlib_archive(
    cnum: u32,
    crate_name: String,
    rlib_path: PathBuf,
    parse_wzir: bool,
) -> Result<ScannedArchive, String> {
    let lazy = scan_rlib_archive_lazy(cnum, crate_name, rlib_path.clone(), parse_wzir)?;
    let mut wzir_modules = Vec::with_capacity(lazy.pending_wzir.len());
    for pending in lazy.pending_wzir {
        let wzir_bytes = pending.load_bytes()?;
        let (ir, mut meta) = decode_wzlt_bundle_full(&wzir_bytes).map_err(|e| {
            format!(
                "failed to decode WZLT in `{}` member `{}`: {e}",
                rlib_path.display(),
                pending.member_name
            )
        })?;
        if meta.module_name.is_empty() {
            meta.module_name = format!("{}.{}", lazy.crate_name, pending.member_name);
        }
        wzir_modules.push(LtoInputModule {
            crate_name: lazy.crate_name.clone(),
            is_local: false,
            ir,
            meta,
        });
    }
    Ok(ScannedArchive {
        has_wzir: lazy.has_wzir,
        wzir_modules,
        native_undefs: lazy.native_undefs,
    })
}

fn symbol_name_variants(name: &str) -> impl Iterator<Item = &str> {
    let stripped_v = name.strip_prefix('\x01');
    let base = stripped_v.unwrap_or(name);
    let stripped_u = base.strip_prefix('_');
    let stripped_imp = base.strip_prefix("__imp_");
    [Some(name), stripped_v, stripped_u, stripped_imp]
        .into_iter()
        .flatten()
}

/// Fast conservative BFS reachability filter over compact [`WzSymbolSummary`] records.
///
/// `local_summaries` holds already-decoded modules (local lazy CGUs and any legacy `.rlib`
/// members lacking `ReachSummary`). Returns a `Vec<bool>` aligned with `pending_summaries`
/// marking every `.rlib` member that must be fully decoded for cross-crate LTO.
pub fn select_reachable_rlib_members<'a>(
    local_summaries: &'a [WzSymbolSummary],
    pending_summaries: &[&'a WzSymbolSummary],
    external_roots: &HashSet<String>,
) -> Vec<bool> {
    let seeds: Vec<(&'a WzSymbolSummary, bool, usize)> = local_summaries
        .iter()
        .enumerate()
        .map(|(i, s)| (s, true, i))
        .collect();
    let base = seeds.len();
    let pending: Vec<(&'a WzSymbolSummary, bool, usize)> = pending_summaries
        .iter()
        .enumerate()
        .map(|(i, &s)| (s, false, base + i))
        .collect();
    select_rlib_definitions(&seeds, &pending, external_roots, false).0
}

/// WZRS v1 numbers internal/private functions first in local_nodes. Its global
/// function list is also in WZIR order, followed by global aliases. Keep the two
/// ordinals separate from FuncId, which can include interleaved declarations.
#[derive(Default)]
pub(super) struct BodySelection {
    globals: Vec<bool>,
    locals: Vec<bool>,
}

impl BodySelection {
    pub(super) fn decode(
        &self,
        member: &PendingWzirMember,
    ) -> Result<(wz_ir::Module, crate::pre_lto::WzModuleMeta, Vec<bool>), String> {
        let bytes = member.load_bytes()?;
        let Some(summary) = member.summary.as_ref().filter(|_| {
            !self.globals.is_empty() || !self.locals.is_empty()
        }) else {
            let (ir, meta) = decode_wzlt_bundle_full(&bytes)?;
            return Ok((ir, meta, Vec::new()));
        };
        let (mut global, mut local) = (0, 0);
        let mut skipped = Vec::new();
        let (ir, meta) = crate::pre_lto::decode_wzlt_bundle_selective(
            &bytes,
            &mut |name, linkage| {
                let keep = match linkage {
                    IrLinkage::AvailableExternally => true,
                    IrLinkage::Internal | IrLinkage::Private => {
                        let keep = self.locals.get(local).copied().unwrap_or(true);
                        local += 1;
                        keep
                    }
                    _ => {
                        let keep = summary.defined_funcs.get(global).is_none_or(|s| s != name)
                            || self.globals.get(global).copied().unwrap_or(true);
                        global += 1;
                        keep
                    }
                };
                skipped.push(!keep);
                keep
            },
        )?;
        Ok((ir, meta, skipped))
    }
}

#[derive(Clone, Copy)]
struct OwnerCand {
    m: usize,
    is_local: bool,
    order: usize,
    prio: Option<u8>,
}

fn dedup_owner_mods(cands: &[OwnerCand]) -> Vec<usize> {
    let mut out = Vec::with_capacity(cands.len());
    for c in cands {
        if !out.contains(&c.m) {
            out.push(c.m);
        }
    }
    out
}

/// Resolves the canonical owner matching `merge.rs:866-906` (`(is_local, is_external, non_empty)`
/// with deterministic smallest-`order` tie-break) when every candidate carries priority bits
/// and none is an alias; otherwise falls back to the conservative union of all candidates.
fn resolve_canonical_owners(cands: &[OwnerCand], force_union: bool) -> Vec<usize> {
    if cands.len() <= 1 {
        return cands.iter().map(|c| c.m).collect();
    }
    if force_union {
        return dedup_owner_mods(cands);
    }
    let mut best: Option<(usize, (bool, bool, bool), usize)> = None;
    for &c in cands {
        let Some(bits) = c.prio else {
            return dedup_owner_mods(cands);
        };
        let (is_ext, non_empty, is_alias) = unpack_owner_prio(bits);
        if is_alias {
            return dedup_owner_mods(cands);
        }
        let key = (c.is_local, is_ext, non_empty);
        match best {
            None => best = Some((c.m, key, c.order)),
            Some((_, prev_key, prev_order))
                if key > prev_key || (key == prev_key && c.order < prev_order) =>
            {
                best = Some((c.m, key, c.order));
            }
            _ => {}
        }
    }
    best.map(|(m, _, _)| vec![m]).unwrap_or_default()
}

/// Reuse the same traversal for member selection and optional per-definition
/// decoding. Each entry carries `(summary, is_local, order)` matching `merge.rs`.
/// When all candidate owners for a non-alias symbol have `WZRS` priority bits,
/// only the canonical winner `(is_local, is_external, non_empty)` + deterministic
/// `order` is marked live and traversed; otherwise falls back to the union.
pub(super) fn select_rlib_definitions<'a>(
    seed_summaries: &[(&'a WzSymbolSummary, bool, usize)],
    pending_summaries: &[(&'a WzSymbolSummary, bool, usize)],
    external_roots: &HashSet<String>,
    select_bodies: bool,
) -> (Vec<bool>, Vec<BodySelection>) {
    let n_seed = seed_summaries.len();
    let total = n_seed + pending_summaries.len();
    if pending_summaries.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let all_entries: Vec<(&'a WzSymbolSummary, bool, usize)> = seed_summaries
        .iter()
        .chain(pending_summaries.iter())
        .copied()
        .collect();

    let mut fn_cands: FxHashMap<&'a str, Vec<OwnerCand>> = FxHashMap::default();
    let mut data_cands: FxHashMap<&'a str, Vec<OwnerCand>> = FxHashMap::default();
    let mut alias_mods: FxHashMap<&'a str, Vec<usize>> = FxHashMap::default();
    let mut sym_g_edges: FxHashMap<&'a str, Vec<(usize, &'a [String])>> = FxHashMap::default();
    let mut sym_l_edges: FxHashMap<&'a str, Vec<(usize, &'a [u32])>> = FxHashMap::default();

    for (m, &(s, is_local, order)) in all_entries.iter().enumerate() {
        for (i, name) in s.defined_funcs.iter().enumerate() {
            fn_cands.entry(name.as_str()).or_default().push(OwnerCand {
                m,
                is_local,
                order,
                prio: s.func_prio(i),
            });
        }
        for (i, name) in s.defined_data.iter().enumerate() {
            data_cands
                .entry(name.as_str())
                .or_default()
                .push(OwnerCand {
                    m,
                    is_local,
                    order,
                    prio: s.data_prio(i),
                });
        }
        for (alias_name, _) in &s.aliases {
            let list = alias_mods.entry(alias_name.as_str()).or_default();
            if !list.contains(&m) {
                list.push(m);
            }
        }
        for (def_name, refs) in &s.def_refs {
            sym_g_edges
                .entry(def_name.as_str())
                .or_default()
                .push((m, refs.as_slice()));
        }
        for (def_name, lrefs) in &s.def_local_refs {
            sym_l_edges
                .entry(def_name.as_str())
                .or_default()
                .push((m, lrefs.as_slice()));
        }
    }

    let mut fn_active_owners: FxHashMap<&'a str, Vec<usize>> =
        FxHashMap::with_capacity_and_hasher(fn_cands.len(), Default::default());
    let mut sym_owners: FxHashMap<&'a str, Vec<usize>> = FxHashMap::with_capacity_and_hasher(
        fn_cands.len() + data_cands.len(),
        Default::default(),
    );
    for (name, cands) in &fn_cands {
        let has_alias = alias_mods.contains_key(name);
        let winners = resolve_canonical_owners(cands, has_alias);
        let entry = sym_owners.entry(*name).or_default();
        for &m in &winners {
            if !entry.contains(&m) {
                entry.push(m);
            }
        }
        fn_active_owners.insert(*name, winners);
    }
    for (name, cands) in &data_cands {
        let has_alias = alias_mods.contains_key(name);
        let winners = resolve_canonical_owners(cands, has_alias);
        let entry = sym_owners.entry(*name).or_default();
        for &m in &winners {
            if !entry.contains(&m) {
                entry.push(m);
            }
        }
    }
    for (name, mods) in &alias_mods {
        let entry = sym_owners.entry(*name).or_default();
        for &m in mods {
            if !entry.contains(&m) {
                entry.push(m);
            }
        }
    }

    let mut live = vec![false; total];
    let mut visited_g: FxHashSet<&'a str> = FxHashSet::default();
    // Local node IDs are dense WZRS ordinals. Mark them in place and pass the
    // same masks to the decoder, avoiding a hash table and a second local scan.
    let mut visited_l: Vec<Vec<bool>> = all_entries
        .iter()
        .map(|&(s, _, _)| vec![false; s.local_nodes.len()])
        .collect();
    let mut global_q: VecDeque<&'a str> = VecDeque::new();
    let mut local_q: VecDeque<(usize, u32)> = VecDeque::new();

    let enqueue_global =
        |name: &str, visited_g: &mut FxHashSet<&'a str>, global_q: &mut VecDeque<&'a str>| {
            for cand in symbol_name_variants(name) {
                if let Some((&k, _)) = sym_owners.get_key_value(cand)
                    && visited_g.insert(k)
                {
                    global_q.push_back(k);
                }
            }
        };
    let enqueue_local = |m: usize,
                         lid: u32,
                         visited_l: &mut [Vec<bool>],
                         local_q: &mut VecDeque<(usize, u32)>| {
        if let Some(seen) = visited_l[m].get_mut(lid as usize)
            && !*seen
        {
            *seen = true;
            local_q.push_back((m, lid));
        }
    };

    for root in external_roots {
        enqueue_global(root.as_str(), &mut visited_g, &mut global_q);
    }
    for (m, &(s, _, _)) in all_entries.iter().enumerate() {
        if s.has_global_asm {
            live[m] = true;
        }
        for u in &s.used_symbols {
            live[m] = true;
            enqueue_global(u.as_str(), &mut visited_g, &mut global_q);
        }
        for r in &s.root_link_section_syms {
            live[m] = true;
            enqueue_global(r.as_str(), &mut visited_g, &mut global_q);
        }
        for &lid in &s.root_local_nodes {
            live[m] = true;
            enqueue_local(m, lid, &mut visited_l, &mut local_q);
        }
    }

    while !global_q.is_empty() || !local_q.is_empty() {
        while let Some(sym) = global_q.pop_front() {
            if let Some(owners) = sym_owners.get(sym) {
                for &m in owners {
                    live[m] = true;
                }
                if let Some(g_lists) = sym_g_edges.get(sym) {
                    for &(m, gs) in g_lists {
                        if owners.contains(&m) {
                            for g in gs {
                                enqueue_global(g.as_str(), &mut visited_g, &mut global_q);
                            }
                        }
                    }
                }
                if let Some(l_lists) = sym_l_edges.get(sym) {
                    for &(m, ls) in l_lists {
                        if owners.contains(&m) {
                            live[m] = true;
                            for &lid in ls {
                                enqueue_local(m, lid, &mut visited_l, &mut local_q);
                            }
                        }
                    }
                }
            }
        }
        while let Some((m, lid)) = local_q.pop_front() {
            live[m] = true;
            if let Some((gs, ls)) = all_entries[m].0.local_nodes.get(lid as usize) {
                for g in gs {
                    enqueue_global(g.as_str(), &mut visited_g, &mut global_q);
                }
                for &nl in ls {
                    enqueue_local(m, nl, &mut visited_l, &mut local_q);
                }
            }
        }
    }

    let members = live.split_off(n_seed);
    let bodies = if select_bodies {
        pending_summaries
            .iter()
            .enumerate()
            .map(|(i, &(s, _, _))| {
                if !members[i] || s.has_global_asm {
                    return BodySelection::default();
                }
                let mod_idx = n_seed + i;
                BodySelection {
                    globals: s
                        .defined_funcs
                        .iter()
                        .map(|name| {
                            visited_g.contains(name.as_str())
                                && fn_active_owners
                                    .get(name.as_str())
                                    .is_some_and(|owners| owners.contains(&mod_idx))
                        })
                        .collect(),
                    locals: std::mem::take(&mut visited_l[mod_idx]),
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    (members, bodies)
}

pub fn is_rust_mangled_symbol(name: &str) -> bool {
    let s = name.strip_prefix('\x01').unwrap_or(name);
    let s = s.strip_prefix("__").or_else(|| s.strip_prefix('_')).unwrap_or("");
    s.starts_with("ZN")
        || (s.starts_with('R')
            && matches!(
                s.as_bytes().get(1),
                Some(b'C' | b'M' | b'X' | b'Y' | b'N' | b'I' | b'B' | b'0'..=b'9')
            ))
}

pub fn collect_pure_exe_public_exports(
    exported_symbols_for_lto: &[String],
    exported_symbols: &[String],
    lto_inputs: &[LtoInputModule],
) -> HashSet<String> {
    let mut pub_exp = HashSet::new();
    add_standard_runtime_roots(&mut pub_exp);
    for name in exported_symbols_for_lto {
        if !is_rust_mangled_symbol(name) {
            pub_exp.insert(name.clone());
        }
    }
    for sym in exported_symbols {
        if !is_rust_mangled_symbol(sym) {
            pub_exp.insert(sym.clone());
        }
    }
    for im in lto_inputs {
        if !im.is_local {
            continue;
        }
        for f in &im.ir.functions {
            if f.meta.linkage == IrLinkage::External && !is_rust_mangled_symbol(&f.name) {
                pub_exp.insert(f.name.clone());
            }
        }
        for a in &im.ir.aliases {
            if a.linkage == IrLinkage::External && !is_rust_mangled_symbol(&a.name) {
                pub_exp.insert(a.name.clone());
            }
        }
        for (di, d) in im.ir.data_objects.iter().enumerate() {
            let did = DataId::from_usize(di);
            if !im.meta.extern_data.contains(&did)
                && d.linkage == IrLinkage::External
                && !is_rust_mangled_symbol(&d.name)
            {
                pub_exp.insert(d.name.clone());
            }
        }
        for &fid in &im.meta.dllexport_funcs {
            if let Some(f) = im.ir.defined_func(fid) {
                pub_exp.insert(f.name.clone());
            }
        }
        for alias_name in &im.meta.dllexport_func_aliases {
            pub_exp.insert(alias_name.clone());
        }
        for &did in &im.meta.dllexport_data {
            if let Some(d) = im.ir.data_objects.get(did.index()) {
                pub_exp.insert(d.name.clone());
            }
        }
    }
    crate::lto::expand_root_name_variants(&mut pub_exp);
    pub_exp
}

pub fn add_standard_runtime_roots(roots: &mut HashSet<String>) {
    let mut keep = |name: &str| {
        roots.insert(name.to_owned());
    };
    keep("main");
    keep("wmain");
    keep("WinMain");
    keep("wWinMain");
    keep("DllMain");
    keep("_DllMainCRTStartup");
    keep("_start");
    keep("mainCRTStartup");
    keep("wmainCRTStartup");
    keep("_tls_used");
    keep("__CxxFrameHandler3");
    keep("rust_eh_personality");
    keep("rust_begin_unwind");
    keep("rust_panic");
    keep("__rust_start_panic");
    keep("__rust_panic_cleanup");
    keep("__rust_drop_panic");
    keep("__rust_foreign_exception");
    keep("__rust_probestack");
    keep("__rg_oom");
    keep("__rdl_oom");
    keep("__rust_alloc_error_handler");
    keep("__rust_alloc_error_handler_should_panic");
    keep("__rust_alloc_error_handler_should_panic_v2");
    keep("__rust_no_alloc_shim_is_unstable_v2");
    for prefix in ["__rust_", "__rg_", "__rdl_"] {
        for op in ["alloc", "dealloc", "realloc", "alloc_zeroed"] {
            roots.insert(format!("{prefix}{op}"));
        }
    }
}

fn push_ar_header(ar: &mut Vec<u8>, name: &str, mode: &str, size: usize) {
    let start = ar.len();
    ar.extend_from_slice(
        format!("{name:<16}{:<12}{:<6}{:<6}{mode:<8}{size:<10}`\n", 0, 0, 0).as_bytes(),
    );
    debug_assert_eq!(ar.len() - start, 60);
}

fn extract_archive_member_symbols(payload: &[u8]) -> (Vec<Vec<u8>>, bool) {
    use object::{BinaryFormat, Object, ObjectSymbol, SymbolKind, SymbolSection};

    let Ok(obj) = object::File::parse(payload) else {
        return (Vec::new(), false);
    };
    let is_coff = obj.format() == BinaryFormat::Coff;
    let mut syms: Vec<Vec<u8>> = Vec::new();
    let mut seen: FxHashSet<&[u8]> = FxHashSet::default();
    for sym in obj.symbols() {
        if !sym.is_global() {
            continue;
        }
        let is_defined = matches!(
            sym.section(),
            SymbolSection::Section(_) | SymbolSection::Common | SymbolSection::Absolute
        ) || (is_coff && sym.is_weak() && !sym.is_undefined());
        if !is_defined {
            continue;
        }
        if matches!(sym.kind(), SymbolKind::Section | SymbolKind::File) {
            continue;
        }
        let Ok(name_bytes) = sym.name_bytes() else {
            continue;
        };
        if name_bytes.is_empty() || name_bytes.contains(&0) {
            continue;
        }
        if seen.insert(name_bytes) {
            syms.push(name_bytes.to_vec());
        }
    }
    (syms, is_coff)
}

/// Writes a native-only `.rlib` archive containing only `native_members` together with a
/// complete linker symbol index (GNU/SysV `/` 1st linker member, COFF 2nd linker member `/`
/// on Windows/COFF archives, and BSD `__.SYMDEF SORTED` on Mach-O) or returns `None` when
/// all members were `.wzir` Rust CGUs.
pub fn write_native_only_rlib_archive(
    target: &TargetSpec,
    rlib_path_template: &str,
    crate_name: &str,
    native_members: &[(String, Vec<u8>)],
    temp_archives: &mut Vec<PathBuf>,
) -> Result<Option<PathBuf>, String> {
    if native_members.is_empty() {
        return Ok(None);
    }
    let gnu_ld_wants_no_members = target.object_format() == ObjectFormat::Elf
        && native_members.iter().all(|(name, _)| name.ends_with(".rmeta-link"));
    let native_members = if gnu_ld_wants_no_members { &[] } else { native_members };
    let out_path = format_temp_artifact_path(rlib_path_template, &format!("{crate_name}.wz_native"));
    let use_bsd = target.object_format() == ObjectFormat::MachO;

    let mut any_coff_member = false;
    let mut member_syms: Vec<Vec<Vec<u8>>> = Vec::with_capacity(native_members.len());
    for (_, payload) in native_members {
        let (syms, member_is_coff) = extract_archive_member_symbols(payload);
        any_coff_member |= member_is_coff;
        member_syms.push(syms);
    }
    let is_coff = !use_bsd && (target.object_format() == ObjectFormat::Coff || any_coff_member);

    let mut all_syms: Vec<(usize, &[u8])> = Vec::new();
    for (m_idx, syms) in member_syms.iter().enumerate() {
        for sym in syms {
            all_syms.push((m_idx, sym.as_slice()));
        }
    }
    let sym_strtab_len: usize = all_syms.iter().map(|(_, s)| s.len() + 1).sum();

    let mut ar = Vec::new();
    ar.extend_from_slice(b"!<arch>\n");

    if use_bsd {
        const BSD_SYMTAB_NAME: &[u8; 20] = b"__.SYMDEF SORTED\0\0\0\0";
        let mut sorted_syms: Vec<(usize, &[u8])> = Vec::new();
        let mut bsd_strtab: Vec<u8> = Vec::new();
        let mut bsd_str_offsets: Vec<u32> = Vec::new();
        let mut bsd_symtab_member_size = 0usize;
        let mut bsd_symtab_total = 0usize;
        if !all_syms.is_empty() {
            sorted_syms = all_syms.clone();
            sorted_syms.sort_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(&b.0)));
            bsd_str_offsets.reserve(sorted_syms.len());
            for &(_, name) in &sorted_syms {
                bsd_str_offsets.push(bsd_strtab.len() as u32);
                bsd_strtab.extend_from_slice(name);
                bsd_strtab.push(0);
            }
            while !bsd_strtab.len().is_multiple_of(4) {
                bsd_strtab.push(0);
            }
            let payload_len = 4 + 8 * sorted_syms.len() + 4 + bsd_strtab.len();
            bsd_symtab_member_size = BSD_SYMTAB_NAME.len() + payload_len;
            bsd_symtab_total = 60 + bsd_symtab_member_size + (bsd_symtab_member_size & 1);
        }

        let mut member_offsets: Vec<usize> = Vec::with_capacity(native_members.len());
        let mut cur = 8 + bsd_symtab_total;
        for (name, payload) in native_members {
            member_offsets.push(cur);
            let needs_bsd_ext =
                name.len() > 16 || name.contains(' ') || !(cur + 60).is_multiple_of(8);
            let total_size = if needs_bsd_ext {
                let mut name_len = if name.ends_with('\0') {
                    name.len()
                } else {
                    name.len() + 1
                };
                while !(cur + 60 + name_len).is_multiple_of(8) {
                    name_len += 1;
                }
                name_len + payload.len()
            } else {
                payload.len()
            };
            cur += 60 + total_size + (total_size & 1);
        }

        let emit_bsd_symtab = !sorted_syms.is_empty()
            && member_offsets.last().is_none_or(|&off| u32::try_from(off).is_ok())
            && u32::try_from(bsd_strtab.len()).is_ok()
            && sorted_syms
                .len()
                .checked_mul(8)
                .and_then(|n| u32::try_from(n).ok())
                .is_some();

        if emit_bsd_symtab {
            push_ar_header(&mut ar, "#1/20", "0", bsd_symtab_member_size);
            ar.extend_from_slice(BSD_SYMTAB_NAME);
            ar.extend_from_slice(&((sorted_syms.len() * 8) as u32).to_le_bytes());
            for (&(m_idx, _), &str_off) in sorted_syms.iter().zip(bsd_str_offsets.iter()) {
                ar.extend_from_slice(&str_off.to_le_bytes());
                ar.extend_from_slice(&(member_offsets[m_idx] as u32).to_le_bytes());
            }
            ar.extend_from_slice(&(bsd_strtab.len() as u32).to_le_bytes());
            ar.extend_from_slice(&bsd_strtab);
            if bsd_symtab_member_size & 1 != 0 {
                ar.push(b'\n');
            }
        }

        for (i, (name, payload)) in native_members.iter().enumerate() {
            if emit_bsd_symtab {
                debug_assert_eq!(ar.len(), member_offsets[i]);
            }
            // Apple `ld64` requires 64-bit Mach-O archive member payloads to start at 8-byte
            // aligned file offsets; BSD `#1/<N>` NUL-padded extended names guarantee alignment.
            let needs_bsd_ext =
                name.len() > 16 || name.contains(' ') || !(ar.len() + 60).is_multiple_of(8);
            if needs_bsd_ext {
                let mut name_bytes = name.as_bytes().to_vec();
                if !name_bytes.ends_with(&[0]) {
                    name_bytes.push(0);
                }
                while !(ar.len() + 60 + name_bytes.len()).is_multiple_of(8) {
                    name_bytes.push(0);
                }
                let total_size = name_bytes.len() + payload.len();
                let hdr_name = format!("#1/{}", name_bytes.len());
                push_ar_header(&mut ar, &hdr_name, "100644", total_size);
                ar.extend_from_slice(&name_bytes);
                ar.extend_from_slice(payload);
                if total_size & 1 != 0 {
                    ar.push(b'\n');
                }
            } else {
                push_ar_header(&mut ar, name, "100644", payload.len());
                ar.extend_from_slice(payload);
                if payload.len() & 1 != 0 {
                    ar.push(b'\n');
                }
            }
        }
    } else {
        let mut long_names = Vec::new();
        let mut long_map: HashMap<usize, usize> = HashMap::new();
        for (i, (name, _)) in native_members.iter().enumerate() {
            if name.len() > 15 {
                let off = long_names.len();
                long_names.extend_from_slice(name.as_bytes());
                if is_coff {
                    long_names.push(0);
                } else {
                    long_names.extend_from_slice(b"/\n");
                }
                long_map.insert(i, off);
            }
        }
        let long_names_total = if long_names.is_empty() {
            0
        } else {
            60 + long_names.len() + (long_names.len() & 1)
        };

        let emit_coff_second =
            is_coff && !all_syms.is_empty() && native_members.len() <= u16::MAX as usize;
        let symtab1_payload_len = if all_syms.is_empty() {
            0
        } else {
            4 + 4 * all_syms.len() + sym_strtab_len
        };
        let symtab1_total = if all_syms.is_empty() {
            0
        } else {
            60 + symtab1_payload_len + (symtab1_payload_len & 1)
        };
        let symtab2_payload_len = if emit_coff_second {
            4 + 4 * native_members.len() + 4 + 2 * all_syms.len() + sym_strtab_len
        } else {
            0
        };
        let symtab2_total = if emit_coff_second {
            60 + symtab2_payload_len + (symtab2_payload_len & 1)
        } else {
            0
        };

        let mut member_offsets: Vec<usize> = Vec::with_capacity(native_members.len());
        let mut cur = 8 + symtab1_total + symtab2_total + long_names_total;
        for (_, payload) in native_members {
            member_offsets.push(cur);
            cur += 60 + payload.len() + (payload.len() & 1);
        }

        let emit_symtab = !all_syms.is_empty()
            && member_offsets.last().is_none_or(|&off| u32::try_from(off).is_ok())
            && u32::try_from(all_syms.len()).is_ok();

        if emit_symtab {
            // 1st linker member `/` (big-endian SysV/GNU & COFF 1st linker member).
            push_ar_header(&mut ar, "/", "0", symtab1_payload_len);
            ar.extend_from_slice(&(all_syms.len() as u32).to_be_bytes());
            for &(m_idx, _) in &all_syms {
                ar.extend_from_slice(&(member_offsets[m_idx] as u32).to_be_bytes());
            }
            for &(_, name) in &all_syms {
                ar.extend_from_slice(name);
                ar.push(0);
            }
            if symtab1_payload_len & 1 != 0 {
                ar.push(b'\n');
            }

            // COFF 2nd linker member `/` (little-endian sorted index for MSVC `link.exe`).
            if emit_coff_second {
                let mut sorted_syms = all_syms.clone();
                sorted_syms.sort_by(|a, b| a.1.cmp(b.1).then_with(|| a.0.cmp(&b.0)));
                push_ar_header(&mut ar, "/", "0", symtab2_payload_len);
                ar.extend_from_slice(&(native_members.len() as u32).to_le_bytes());
                for &off in &member_offsets {
                    ar.extend_from_slice(&(off as u32).to_le_bytes());
                }
                ar.extend_from_slice(&(sorted_syms.len() as u32).to_le_bytes());
                for &(m_idx, _) in &sorted_syms {
                    ar.extend_from_slice(&((m_idx + 1) as u16).to_le_bytes());
                }
                for &(_, name) in &sorted_syms {
                    ar.extend_from_slice(name);
                    ar.push(0);
                }
                if symtab2_payload_len & 1 != 0 {
                    ar.push(b'\n');
                }
            }
        }

        if !long_names.is_empty() {
            push_ar_header(&mut ar, "//", "0", long_names.len());
            ar.extend_from_slice(&long_names);
            if long_names.len() & 1 != 0 {
                ar.push(b'\n');
            }
        }

        for (i, (name, payload)) in native_members.iter().enumerate() {
            if emit_symtab {
                debug_assert_eq!(ar.len(), member_offsets[i]);
            }
            let hdr_name = if let Some(&off) = long_map.get(&i) {
                format!("/{off}")
            } else {
                format!("{name}/")
            };
            push_ar_header(&mut ar, &hdr_name, "100644", payload.len());
            ar.extend_from_slice(payload);
            if payload.len() & 1 != 0 {
                ar.push(b'\n');
            }
        }
    }

    fs::write(&out_path, &ar)
        .map_err(|e| format!("failed to write native-only archive `{}`: {e}", out_path.display()))?;
    temp_archives.push(out_path.clone());
    Ok(Some(out_path))
}

#[cfg(test)]
mod tests;
