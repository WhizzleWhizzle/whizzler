//! Unit entries (§11.5, D3.5): the [`UnitRecord`] codec, writing under a latch, lazy
//! listing (local → upstream), marking used, payloads, and the writability probe.

use std::collections::VecDeque;
use std::io::Write;
use std::path::PathBuf;

use wz_runtime::conductor::sha256::Sha256;

use crate::edition::{inspect_root, RootState};
use crate::fault::{DepotError, DepotResult};
use crate::fsguard::{dock_leaf, mint_owner_file, next_seq, open_unfollowed, read_capped, refresh_mtime};
use crate::hexkey::HexKey;
use crate::latch::LatchKind;
use crate::layout::{ledger_file, Depot, AREA_DOCK, AREA_LEDGER};
use crate::relay::{routes, Fetched, Upstream, ENTRY_FETCH_CAP_BYTES, LISTING_FETCH_CAP_BYTES};
use crate::squeeze::{pack_inline, unpack_inline};

pub const INLINE_RAW_LIMIT_BYTES: usize = 256 * 1024;
pub const INLINE_PACKED_LIMIT_BYTES: usize = 16 * 1024;
pub const UNIT_RECORD_LIMIT_BYTES: u64 = 64 << 20;

const UNIT_MAGIC: &[u8; 4] = b"WZUE";
const UNIT_EDITION: u8 = 1;
const KIND_LABEL: u8 = 0x01;
const KIND_TIMES: u8 = 0x02;
const KIND_INPUT: u8 = 0x03;
const KIND_ENV: u8 = 0x04;
const KIND_OUTPUT: u8 = 0x05;
const KIND_DEPINFO: u8 = 0x06;
const KIND_STDERR: u8 = 0x07;
const KIND_STDOUT: u8 = 0x08;
const KIND_SEAL: u8 = 0xFF;
const FORM_EMPTY: u8 = 0;
const FORM_OBJECT: u8 = 1;
const FORM_INLINE: u8 = 2;

/// A replay payload: nothing, embedded (packed) bytes, or an object reference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Payload {
    Empty,
    Inline { raw_len: u32, sha: HexKey, packed: Vec<u8> },
    Object { key: HexKey, len: u64 },
}

/// One output of a unit, relative to the compiler's output directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitOutput {
    pub rel_path: String,
    pub key: HexKey,
    pub size: u64,
    pub executable: bool,
}

/// One cached compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitRecord {
    pub label: String,
    pub created_secs: u64,
    pub compile_ms: u64,
    pub inputs: Vec<(String, String)>,      // (path, hash) opaque to the library
    pub env: Vec<(String, Option<String>)>, // None = unset
    pub outputs: Vec<UnitOutput>,
    pub depinfo: Option<(String, Payload)>, // (file name, payload)
    pub stderr: Payload,
    pub stdout: Payload,
}

/// Where a listed entry came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnitSource {
    Local,
    PathUpstream,
    HttpUpstream,
}

/// The location of a listed entry.
#[derive(Clone, Debug)]
pub struct UnitSpot {
    pub source: UnitSource,
    pub primary: HexKey,
    pub variant: HexKey,
    pub file: Option<PathBuf>,
}

/// A listed, decoded entry.
pub struct FoundUnit {
    pub spot: UnitSpot,
    pub record: UnitRecord,
}

/// Lazy listing of the entries of one primary key: local first, then the upstream.
pub struct UnitScan<'a> {
    depot: &'a Depot,
    primary: HexKey,
    stage: ScanStage,
    queue: VecDeque<(UnitSource, HexKey, Option<PathBuf>)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScanStage {
    Local,
    Upstream,
    Done,
}

/// Outcome of `write_unit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteOutcome {
    Written,
    SkippedBusy,
}

// ----- codec ---------------------------------------------------------------------------

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    put_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn put_payload(out: &mut Vec<u8>, p: &Payload) {
    match p {
        Payload::Empty => out.push(FORM_EMPTY),
        Payload::Object { key, len } => {
            out.push(FORM_OBJECT);
            out.extend_from_slice(&key.digest());
            put_u64(out, *len);
        }
        Payload::Inline { raw_len, sha, packed } => {
            out.push(FORM_INLINE);
            put_u32(out, *raw_len);
            out.extend_from_slice(&sha.digest());
            put_u32(out, packed.len() as u32);
            out.extend_from_slice(packed);
        }
    }
}

fn put_record(out: &mut Vec<u8>, kind: u8, body: &[u8]) {
    out.push(kind);
    put_u32(out, body.len() as u32);
    out.extend_from_slice(body);
}

/// A strict little-endian reader over one record body.
struct Cursor<'b> {
    /// What is still unread.
    rest: &'b [u8],
}

impl<'b> Cursor<'b> {
    fn new(bytes: &'b [u8]) -> Cursor<'b> {
        Cursor { rest: bytes }
    }

    fn take(&mut self, n: usize) -> Option<&'b [u8]> {
        let (head, tail) = self.rest.split_at_checked(n)?;
        self.rest = tail;
        Some(head)
    }

    /// The next `N` bytes as an array.
    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (head, tail) = self.rest.split_first_chunk::<N>()?;
        self.rest = tail;
        Some(*head)
    }

    fn u8(&mut self) -> Option<u8> {
        let [byte] = self.array::<1>()?;
        Some(byte)
    }

    fn u32(&mut self) -> Option<u32> {
        self.array().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.array().map(u64::from_le_bytes)
    }

    fn digest(&mut self) -> Option<HexKey> {
        self.array::<32>().map(|raw| HexKey::from_digest(&raw))
    }

    fn string(&mut self) -> Option<String> {
        let len = self.u32()? as usize;
        String::from_utf8(self.take(len)?.to_vec()).ok()
    }

    fn flag(&mut self) -> Option<bool> {
        match self.u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    fn payload(&mut self) -> Option<Payload> {
        match self.u8()? {
            FORM_EMPTY => Some(Payload::Empty),
            FORM_OBJECT => Some(Payload::Object { key: self.digest()?, len: self.u64()? }),
            FORM_INLINE => {
                let raw_len = self.u32()?;
                let sha = self.digest()?;
                let packed_len = self.u32()? as usize;
                if raw_len as usize > INLINE_RAW_LIMIT_BYTES || packed_len > INLINE_PACKED_LIMIT_BYTES {
                    return None;
                }
                Some(Payload::Inline { raw_len, sha, packed: self.take(packed_len)?.to_vec() })
            }
            _ => None,
        }
    }

    fn done(&self) -> bool {
        self.rest.is_empty()
    }
}

/// `rel_path` rule of D3.5: non-empty, relative, `/`-separated, no `.`/`..`/empty
/// component, no NUL, `\` or `:`.
pub(crate) fn rel_path_is_safe(rel: &str) -> bool {
    !rel.is_empty()
        && !rel.starts_with('/')
        && !rel.contains(['\\', ':', '\0'])
        && rel.split('/').all(|part| !part.is_empty() && part != "." && part != "..")
}

fn rank_of(kind: u8) -> Option<u8> {
    match kind {
        KIND_LABEL..=KIND_STDOUT => Some(kind - 1),
        KIND_SEAL => Some(8),
        _ => None,
    }
}

impl UnitRecord {
    fn payload_is_valid(payload: &Payload) -> bool {
        match payload {
            Payload::Empty | Payload::Object { .. } => true,
            Payload::Inline { raw_len, packed, .. } => {
                (*raw_len as usize) <= INLINE_RAW_LIMIT_BYTES && packed.len() <= INLINE_PACKED_LIMIT_BYTES
            }
        }
    }

    /// Validates the invariants [`Self::decode`] enforces beyond wire framing/seal,
    /// avoiding a redundant full decode and second SHA-256 on every [`Depot::write_unit`].
    fn is_valid_for_write(&self) -> bool {
        self.outputs.iter().all(|o| rel_path_is_safe(&o.rel_path))
            && self.depinfo.as_ref().is_none_or(|(_, p)| Self::payload_is_valid(p))
            && Self::payload_is_valid(&self.stderr)
            && Self::payload_is_valid(&self.stdout)
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(UNIT_MAGIC);
        out.extend_from_slice(&[UNIT_EDITION, 0, 0, 0]);
        put_record(&mut out, KIND_LABEL, self.label.as_bytes());
        let mut body = Vec::new();
        put_u64(&mut body, self.created_secs);
        put_u64(&mut body, self.compile_ms);
        put_record(&mut out, KIND_TIMES, &body);
        for (path, hash) in &self.inputs {
            body.clear();
            put_str(&mut body, path);
            put_str(&mut body, hash);
            put_record(&mut out, KIND_INPUT, &body);
        }
        for (name, value) in &self.env {
            body.clear();
            put_str(&mut body, name);
            body.push(value.is_some() as u8);
            if let Some(value) = value {
                put_str(&mut body, value);
            }
            put_record(&mut out, KIND_ENV, &body);
        }
        for output in &self.outputs {
            body.clear();
            put_str(&mut body, &output.rel_path);
            body.extend_from_slice(&output.key.digest());
            put_u64(&mut body, output.size);
            body.push(output.executable as u8);
            put_record(&mut out, KIND_OUTPUT, &body);
        }
        if let Some((name, payload)) = &self.depinfo {
            body.clear();
            put_str(&mut body, name);
            put_payload(&mut body, payload);
            put_record(&mut out, KIND_DEPINFO, &body);
        }
        for (kind, payload) in [(KIND_STDERR, &self.stderr), (KIND_STDOUT, &self.stdout)] {
            body.clear();
            put_payload(&mut body, payload);
            put_record(&mut out, kind, &body);
        }
        let mut hasher = Sha256::new();
        hasher.update(&out);
        let seal = hasher.finish();
        put_record(&mut out, KIND_SEAL, &seal);
        out
    }

    /// Strict; None = treat as absent.
    pub fn decode(bytes: &[u8]) -> Option<UnitRecord> {
        if bytes.len() as u64 > UNIT_RECORD_LIMIT_BYTES || bytes.len() < 8 {
            return None;
        }
        if &bytes[..4] != UNIT_MAGIC || bytes[4..8] != [UNIT_EDITION, 0, 0, 0] {
            return None;
        }
        let mut at = 8usize;
        let mut last_rank: Option<u8> = None;
        let mut label = None;
        let mut times = None;
        let (mut inputs, mut env, mut outputs) = (Vec::new(), Vec::new(), Vec::new());
        let mut depinfo = None;
        let (mut stderr, mut stdout) = (None, None);
        loop {
            let record_start = at;
            let kind = *bytes.get(at)?;
            let len_bytes = bytes.get(at + 1..at + 5)?;
            let len = u32::from_le_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]]) as usize;
            let body = bytes.get(at + 5..(at + 5).checked_add(len)?)?;
            at += 5 + len;
            let rank = rank_of(kind)?;
            let repeatable = matches!(kind, KIND_INPUT | KIND_ENV | KIND_OUTPUT);
            match last_rank {
                Some(prev) if rank < prev || (rank == prev && !repeatable) => return None,
                _ => {}
            }
            // Mandatory predecessors: everything of lower rank that must appear exactly once.
            for (required, present) in [
                (KIND_LABEL, label.is_some()),
                (KIND_TIMES, times.is_some()),
                (KIND_STDERR, stderr.is_some()),
                (KIND_STDOUT, stdout.is_some()),
            ] {
                if rank_of(required)? < rank && !present {
                    return None;
                }
            }
            last_rank = Some(rank);
            let mut c = Cursor::new(body);
            match kind {
                KIND_LABEL => label = Some(String::from_utf8(body.to_vec()).ok()?),
                KIND_TIMES => {
                    times = Some((c.u64()?, c.u64()?));
                    if !c.done() {
                        return None;
                    }
                }
                KIND_INPUT => {
                    inputs.push((c.string()?, c.string()?));
                    if !c.done() {
                        return None;
                    }
                }
                KIND_ENV => {
                    let name = c.string()?;
                    let value = if c.flag()? { Some(c.string()?) } else { None };
                    if !c.done() {
                        return None;
                    }
                    env.push((name, value));
                }
                KIND_OUTPUT => {
                    let rel_path = c.string()?;
                    let key = c.digest()?;
                    let size = c.u64()?;
                    let executable = c.flag()?;
                    if !c.done() || !rel_path_is_safe(&rel_path) {
                        return None;
                    }
                    outputs.push(UnitOutput { rel_path, key, size, executable });
                }
                KIND_DEPINFO => {
                    let name = c.string()?;
                    let payload = c.payload()?;
                    if !c.done() {
                        return None;
                    }
                    depinfo = Some((name, payload));
                }
                KIND_STDERR | KIND_STDOUT => {
                    let payload = c.payload()?;
                    if !c.done() {
                        return None;
                    }
                    if kind == KIND_STDERR {
                        stderr = Some(payload);
                    } else {
                        stdout = Some(payload);
                    }
                }
                _ => {
                    // Seal: 32 bytes over everything before it, then EOF.
                    if len != 32 || at != bytes.len() {
                        return None;
                    }
                    let mut hasher = Sha256::new();
                    hasher.update(&bytes[..record_start]);
                    if hasher.finish()[..] != *body {
                        return None;
                    }
                    let (created_secs, compile_ms) = times?;
                    return Some(UnitRecord {
                        label: label?,
                        created_secs,
                        compile_ms,
                        inputs,
                        env,
                        outputs,
                        depinfo,
                        stderr: stderr?,
                        stdout: stdout?,
                    });
                }
            }
        }
    }

    /// Every object key this entry references (outputs and object payloads).
    pub(crate) fn object_refs(&self) -> Vec<(HexKey, u64)> {
        let mut refs: Vec<(HexKey, u64)> = self.outputs.iter().map(|o| (o.key, o.size)).collect();
        let payloads = self.depinfo.iter().map(|(_, p)| p).chain([&self.stderr, &self.stdout]);
        for payload in payloads {
            if let Payload::Object { key, len } = payload {
                refs.push((*key, *len));
            }
        }
        refs
    }
}

// ----- depot operations ---------------------------------------------------------------

impl Depot {
    /// Inline when it fits, else object.
    pub fn payload_from(&self, bytes: &[u8]) -> DepotResult<Payload> {
        if bytes.is_empty() {
            return Ok(Payload::Empty);
        }
        if bytes.len() <= INLINE_RAW_LIMIT_BYTES {
            let packed = pack_inline(bytes);
            if packed.len() <= INLINE_PACKED_LIMIT_BYTES {
                return Ok(Payload::Inline {
                    raw_len: bytes.len() as u32,
                    sha: crate::hexkey::hash_of_bytes(bytes),
                    packed,
                });
            }
        }
        let key = self.put_bytes(bytes)?;
        Ok(Payload::Object { key, len: bytes.len() as u64 })
    }

    pub fn read_payload(&self, p: &Payload) -> DepotResult<Vec<u8>> {
        match p {
            Payload::Empty => Ok(Vec::new()),
            Payload::Inline { raw_len, sha, packed } => unpack_inline(packed, *raw_len, sha)
                .map_err(|fault| DepotError::Integrity { path: PathBuf::from(format!("inline payload {sha}")), fault }),
            Payload::Object { key, len } => self.read_object(key, Some(*len)),
        }
    }

    pub fn write_unit(&self, primary: &HexKey, variant: &HexKey, rec: &UnitRecord) -> DepotResult<WriteOutcome> {
        self.write_unit_flushed(primary, variant, rec, true)
    }

    /// `write_unit` without the device flush (`F_FULLFSYNC` costs milliseconds on
    /// macOS), for entries cheap to make again such as a C/C++ object's. The rename is
    /// still atomic; an entry torn by a crash fails its seal and reads as absent, and
    /// the objects it names are hash-checked on every read.
    pub fn write_unit_unsynced(&self, primary: &HexKey, variant: &HexKey, rec: &UnitRecord) -> DepotResult<WriteOutcome> {
        self.write_unit_flushed(primary, variant, rec, false)
    }

    fn write_unit_flushed(&self, primary: &HexKey, variant: &HexKey, rec: &UnitRecord, flush: bool) -> DepotResult<WriteOutcome> {
        if !rec.is_valid_for_write() {
            return Err(DepotError::BadName(format!("unit entry {}: an output path is unsafe", rec.label)));
        }
        let bytes = rec.encode();
        if bytes.len() as u64 > UNIT_RECORD_LIMIT_BYTES {
            return Err(DepotError::TooLarge { what: "unit entry", limit: UNIT_RECORD_LIMIT_BYTES });
        }
        let _latch = match self.try_latch(LatchKind::Unit, &format!("{primary}-{variant}")) {
            Ok(latch) => latch,
            Err(DepotError::Busy) => return Ok(WriteOutcome::SkippedBusy),
            Err(e) => return Err(e),
        };
        let dir = self.ready_dir(&[AREA_LEDGER, primary.shard(), primary.as_str()])?;
        let staging = self.dock_path("ledger")?;
        let written = (|| {
            let mut file = mint_owner_file(&staging)?;
            file.write_all(&bytes)?;
            if flush {
                file.sync_all()?;
            }
            drop(file);
            std::fs::rename(&staging, dir.join(variant.as_str()))
        })();
        if let Err(e) = written {
            let _ = std::fs::remove_file(&staging);
            return Err(DepotError::io("write the unit entry", &ledger_file(&self.base(), primary, variant), e));
        }
        Ok(WriteOutcome::Written)
    }

    /// Local, then path upstream, then HTTP.
    pub fn scan_units(&self, primary: &HexKey) -> UnitScan<'_> {
        UnitScan { depot: self, primary: *primary, stage: ScanStage::Local, queue: VecDeque::new() }
    }

    /// No-op for upstream spots.
    pub fn mark_unit_used(&self, spot: &UnitSpot) {
        if spot.source != UnitSource::Local {
            return;
        }
        let Some(file) = &spot.file else { return };
        if file != &ledger_file(&self.base(), &spot.primary, &spot.variant) {
            return;
        }
        let _ = refresh_mtime(file);
    }

    /// Create+delete one probe file (D3.6).
    pub fn probe_writable(&self) -> DepotResult<()> {
        match inspect_root(self.root()) {
            RootState::Ready => {}
            RootState::Foreign { why } => return Err(DepotError::NotADepot { root: self.root().to_path_buf(), why }),
            RootState::Missing | RootState::Empty => {
                return Err(DepotError::NotADepot { root: self.root().to_path_buf(), why: "it has no edition marker yet".into() });
            }
        }
        let probe = match self.seek_dir(&[AREA_DOCK])? {
            Some(dock) => dock.join(dock_leaf("probe")),
            None => self.real_root().join(format!(".wz~probe.{}.{}", std::process::id(), next_seq())),
        };
        let created = mint_owner_file(&probe).map_err(|e| DepotError::io("create a probe file in", &probe, e));
        let _ = std::fs::remove_file(&probe);
        created.map(|_| ())
    }

    /// Reads and decodes one local (or path-upstream) entry file.
    pub(crate) fn load_unit_file(path: &std::path::Path) -> Option<UnitRecord> {
        Depot::weigh_unit_file(path).ok().flatten()
    }

    /// Like [`Depot::load_unit_file`], but tells a load error (`Err`: the entry could
    /// not be opened or read, e.g. EACCES or EMFILE) apart from a damaged entry
    /// (`Ok(None)`: a symlink or non-regular file, oversized, or not decodable).
    pub(crate) fn weigh_unit_file(path: &std::path::Path) -> std::io::Result<Option<UnitRecord>> {
        if !std::fs::symlink_metadata(path)?.is_file() {
            return Ok(None);
        }
        let mut file = match open_unfollowed(path) {
            Ok(file) => file,
            #[cfg(unix)]
            Err(e) if e.raw_os_error() == Some(libc::ELOOP) => return Ok(None),
            Err(e) => return Err(e),
        };
        let meta = file.metadata()?;
        if !meta.is_file() || meta.len() > UNIT_RECORD_LIMIT_BYTES {
            return Ok(None);
        }
        let bytes = read_capped(&mut file, UNIT_RECORD_LIMIT_BYTES)?;
        Ok(UnitRecord::decode(&bytes))
    }

    /// Variant keys present under `<pk>/` of this instance (valid names, sorted).
    fn local_variants(&self, primary: &HexKey) -> Vec<(HexKey, PathBuf)> {
        let Ok(Some(dir)) = self.seek_dir(&[AREA_LEDGER, primary.shard(), primary.as_str()]) else {
            return Vec::new();
        };
        let Ok(entries) = std::fs::read_dir(&dir) else { return Vec::new() };
        let mut found: Vec<(HexKey, PathBuf)> = entries
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().to_str().and_then(HexKey::parse).map(|k| (k, e.path())))
            .collect();
        found.sort();
        found
    }
}

/// Parses a listing body: one 64-hex key per line; anything else is skipped.
fn parse_listing(body: &[u8]) -> Vec<HexKey> {
    let mut keys: Vec<HexKey> = body
        .split(|b| *b == b'\n')
        .filter_map(|line| std::str::from_utf8(line).ok())
        .filter_map(|line| HexKey::parse(line.trim_end_matches('\r')))
        .collect();
    keys.sort();
    keys.dedup();
    keys
}

impl UnitScan<'_> {
    fn fill_upstream(&mut self) {
        match self.depot.upstream() {
            None => {}
            Some(Upstream::Depot(other)) => {
                for (variant, path) in other.local_variants(&self.primary) {
                    self.queue.push_back((UnitSource::PathUpstream, variant, Some(path)));
                }
            }
            Some(Upstream::Http(mirror)) => {
                let body = match mirror.get(&routes::listing_route(&self.primary), LISTING_FETCH_CAP_BYTES) {
                    Ok(Fetched::Body(body)) => Some(body),
                    _ => match mirror.get(&routes::roster_route(&self.primary), LISTING_FETCH_CAP_BYTES) {
                        Ok(Fetched::Body(body)) => Some(body),
                        _ => None,
                    },
                };
                for variant in body.map(|b| parse_listing(&b)).unwrap_or_default() {
                    self.queue.push_back((UnitSource::HttpUpstream, variant, None));
                }
            }
        }
    }

    fn load(&self, source: UnitSource, variant: &HexKey, file: &Option<PathBuf>) -> Option<UnitRecord> {
        match (source, file) {
            (UnitSource::HttpUpstream, _) => {
                let Some(Upstream::Http(mirror)) = self.depot.upstream() else { return None };
                match mirror.get(&routes::entry_route(&self.primary, variant), ENTRY_FETCH_CAP_BYTES) {
                    Ok(Fetched::Body(body)) => UnitRecord::decode(&body),
                    _ => None,
                }
            }
            (_, Some(path)) => Depot::load_unit_file(path),
            (_, None) => None,
        }
    }
}

impl Iterator for UnitScan<'_> {
    type Item = FoundUnit;

    fn next(&mut self) -> Option<FoundUnit> {
        loop {
            if let Some((source, variant, file)) = self.queue.pop_front() {
                if let Some(record) = self.load(source, &variant, &file) {
                    let spot = UnitSpot { source, primary: self.primary, variant, file };
                    return Some(FoundUnit { spot, record });
                }
                continue;
            }
            match self.stage {
                ScanStage::Local => {
                    for (variant, path) in self.depot.local_variants(&self.primary) {
                        self.queue.push_back((UnitSource::Local, variant, Some(path)));
                    }
                    self.stage = ScanStage::Upstream;
                }
                ScanStage::Upstream => {
                    self.fill_upstream();
                    self.stage = ScanStage::Done;
                }
                ScanStage::Done => return None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hexkey::hash_of_bytes;
    use crate::testkit::{scratch_depot, EnvGuard};

    fn rich_record() -> UnitRecord {
        UnitRecord {
            label: "crate\twith\nodd\r\\chars ✓".into(),
            created_secs: 1_734_430_000,
            compile_ms: 1234,
            inputs: vec![("src/lib.rs".into(), "h1".into()), ("dir\\x\n".into(), "h\t2".into())],
            env: vec![("CC".into(), Some("clang\n-O2\t\\".into())), ("UNSET".into(), None), ("EMPTY".into(), Some(String::new()))],
            outputs: vec![
                UnitOutput { rel_path: "deps/libfoo-1.rlib".into(), key: hash_of_bytes(b"a"), size: 1, executable: false },
                UnitOutput { rel_path: "app".into(), key: hash_of_bytes(b"b"), size: 2, executable: true },
            ],
            depinfo: Some(("foo.d".into(), Payload::Object { key: hash_of_bytes(b"d"), len: 7 })),
            stderr: Payload::Inline { raw_len: 3, sha: hash_of_bytes(b"err"), packed: pack_inline(b"err") },
            stdout: Payload::Empty,
        }
    }

    #[test]
    fn ledger_round_trip_preserves_every_character() {
        let rec = rich_record();
        assert_eq!(UnitRecord::decode(&rec.encode()), Some(rec));
        let minimal = UnitRecord {
            label: String::new(),
            created_secs: 0,
            compile_ms: 0,
            inputs: vec![],
            env: vec![],
            outputs: vec![],
            depinfo: None,
            stderr: Payload::Empty,
            stdout: Payload::Empty,
        };
        assert_eq!(UnitRecord::decode(&minimal.encode()), Some(minimal));
    }

    #[test]
    fn ledger_rejects_truncated_entry() {
        let bytes = rich_record().encode();
        for n in 0..bytes.len() {
            assert!(UnitRecord::decode(&bytes[..n]).is_none(), "truncated to {n}");
        }
    }

    #[test]
    fn ledger_rejects_order_kind_trailing_and_seal_faults() {
        let good = rich_record().encode();
        let mut trailing = good.clone();
        trailing.push(0);
        assert!(UnitRecord::decode(&trailing).is_none());
        let mut seal = good.clone();
        let last = seal.len() - 1;
        seal[last] ^= 1;
        assert!(UnitRecord::decode(&seal).is_none());
        let mut tampered = good.clone();
        tampered[14] ^= 0x20; // inside the label
        assert!(UnitRecord::decode(&tampered).is_none());

        // Hand-built entries with a valid seal but a bad structure.
        let build = |records: &[(u8, Vec<u8>)]| {
            let mut out = b"WZUE\x01\0\0\0".to_vec();
            for (kind, body) in records {
                put_record(&mut out, *kind, body);
            }
            let mut h = Sha256::new();
            h.update(&out);
            let seal = h.finish();
            put_record(&mut out, KIND_SEAL, &seal);
            out
        };
        let times = [0u8; 16].to_vec();
        let empty_payload = vec![FORM_EMPTY];
        let ok = build(&[(1, b"x".to_vec()), (2, times.clone()), (7, empty_payload.clone()), (8, empty_payload.clone())]);
        assert!(UnitRecord::decode(&ok).is_some());
        let swapped = build(&[(2, times.clone()), (1, b"x".to_vec()), (7, empty_payload.clone()), (8, empty_payload.clone())]);
        assert!(UnitRecord::decode(&swapped).is_none());
        let unknown = build(&[(1, b"x".to_vec()), (2, times.clone()), (9, vec![]), (7, empty_payload.clone()), (8, empty_payload.clone())]);
        assert!(UnitRecord::decode(&unknown).is_none());
        let missing_stdout = build(&[(1, b"x".to_vec()), (2, times.clone()), (7, empty_payload.clone())]);
        assert!(UnitRecord::decode(&missing_stdout).is_none());
        let twice = build(&[(1, b"x".to_vec()), (1, b"y".to_vec()), (2, times.clone()), (7, empty_payload.clone()), (8, empty_payload.clone())]);
        assert!(UnitRecord::decode(&twice).is_none());
        let mut long_times = times.clone();
        long_times.push(0);
        let unconsumed = build(&[(1, b"x".to_vec()), (2, long_times), (7, empty_payload.clone()), (8, empty_payload.clone())]);
        assert!(UnitRecord::decode(&unconsumed).is_none());
        let mut out_body = Vec::new();
        put_str(&mut out_body, "../escape");
        out_body.extend_from_slice(&[0u8; 32]);
        put_u64(&mut out_body, 1);
        out_body.push(0);
        let unsafe_out = build(&[(1, b"x".to_vec()), (2, times), (5, out_body), (7, empty_payload.clone()), (8, empty_payload)]);
        assert!(UnitRecord::decode(&unsafe_out).is_none());
    }

    #[test]
    fn ledger_rel_path_rules() {
        for ok in ["a", "deps/libx.rlib", "examples/e"] {
            assert!(rel_path_is_safe(ok), "{ok}");
        }
        for bad in ["", "/abs", "a/../b", "./a", "a//b", "a\\b", "c:x", "a\0b", "a/"] {
            assert!(!rel_path_is_safe(bad), "{bad:?}");
        }
    }

    #[test]
    fn ledger_inline_vs_object_payload_threshold() {
        let (_root, depot) = scratch_depot("ledger-payload");
        assert_eq!(depot.payload_from(b"").unwrap(), Payload::Empty);
        let small = depot.payload_from(b"warning: unused").unwrap();
        assert!(matches!(small, Payload::Inline { .. }));
        assert_eq!(depot.read_payload(&small).unwrap(), b"warning: unused");
        // Compressible but over the raw limit: object.
        let big = vec![b'a'; INLINE_RAW_LIMIT_BYTES + 1];
        assert!(matches!(depot.payload_from(&big).unwrap(), Payload::Object { .. }));
        // Within the raw limit but incompressible: object.
        let noisy: Vec<u8> = (0..700u32).flat_map(|i| hash_of_bytes(&i.to_le_bytes()).digest()).collect();
        let p = depot.payload_from(&noisy).unwrap();
        assert!(matches!(p, Payload::Object { .. }));
        assert_eq!(depot.read_payload(&p).unwrap(), noisy);
        let bad = Payload::Inline { raw_len: 3, sha: hash_of_bytes(b"xyz"), packed: pack_inline(b"abc") };
        assert!(matches!(depot.read_payload(&bad), Err(DepotError::Integrity { .. })));
    }

    #[test]
    fn ledger_write_skips_when_latch_busy_and_lists_local_entries() {
        let _env = EnvGuard::set(crate::relay::ENV_UPSTREAM_STORE, None);
        let (_root, depot) = scratch_depot("ledger-write");
        let pk = hash_of_bytes(b"pk");
        let (v1, v2) = (hash_of_bytes(b"v1"), hash_of_bytes(b"v2"));
        assert_eq!(depot.write_unit(&pk, &v1, &rich_record()).unwrap(), WriteOutcome::Written);
        let held = depot.try_latch(LatchKind::Unit, &format!("{pk}-{v2}")).unwrap();
        assert_eq!(depot.write_unit(&pk, &v2, &rich_record()).unwrap(), WriteOutcome::SkippedBusy);
        drop(held);
        assert_eq!(depot.write_unit(&pk, &v2, &rich_record()).unwrap(), WriteOutcome::Written);
        // Junk next to the entries is skipped silently.
        let dir = depot.base().join("ledger").join(pk.shard()).join(pk.as_str());
        std::fs::write(dir.join("not-a-key"), b"x").unwrap();
        std::fs::write(dir.join(hash_of_bytes(b"junk").as_str()), b"WZUE garbage").unwrap();
        let found: Vec<_> = depot.scan_units(&pk).collect();
        assert_eq!(found.len(), 2);
        assert!(found.iter().all(|f| f.spot.source == UnitSource::Local && f.record == rich_record()));
        let mut expected = vec![v1, v2];
        expected.sort();
        assert_eq!(found.iter().map(|f| f.spot.variant).collect::<Vec<_>>(), expected);
        assert_eq!(depot.scan_units(&hash_of_bytes(b"none")).count(), 0);
    }

    #[test]
    fn ledger_unsynced_entries_read_back_and_torn_ones_read_as_absent() {
        let _env = EnvGuard::set(crate::relay::ENV_UPSTREAM_STORE, None);
        let (_root, depot) = scratch_depot("ledger-unsynced");
        let pk = hash_of_bytes(b"pk");
        let (v1, v2) = (hash_of_bytes(b"v1"), hash_of_bytes(b"v2"));
        assert_eq!(depot.write_unit_unsynced(&pk, &v1, &rich_record()).unwrap(), WriteOutcome::Written);
        let held = depot.try_latch(LatchKind::Unit, &format!("{pk}-{v2}")).unwrap();
        assert_eq!(depot.write_unit_unsynced(&pk, &v2, &rich_record()).unwrap(), WriteOutcome::SkippedBusy);
        drop(held);
        let found: Vec<_> = depot.scan_units(&pk).collect();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].record, rich_record());
        // What a crash before the flush can leave: a short entry. It is never served.
        let file = depot.base().join("ledger").join(pk.shard()).join(pk.as_str()).join(v1.as_str());
        let bytes = std::fs::read(&file).unwrap();
        std::fs::write(&file, &bytes[..bytes.len() / 2]).unwrap();
        assert_eq!(depot.scan_units(&pk).count(), 0);
        std::fs::write(&file, b"").unwrap();
        assert_eq!(depot.scan_units(&pk).count(), 0);
    }

    #[test]
    fn ledger_listing_order_local_then_upstream() {
        let (up_root, upstream) = scratch_depot("ledger-up");
        let pk = hash_of_bytes(b"pk-upstream");
        upstream.write_unit(&pk, &hash_of_bytes(b"far"), &rich_record()).unwrap();
        let _env = EnvGuard::set(crate::relay::ENV_UPSTREAM_STORE, Some(up_root.to_str().unwrap()));
        let (_root, local) = scratch_depot("ledger-local");
        local.write_unit(&pk, &hash_of_bytes(b"near"), &rich_record()).unwrap();
        let sources: Vec<_> = local.scan_units(&pk).map(|f| f.spot.source).collect();
        assert_eq!(sources, vec![UnitSource::Local, UnitSource::PathUpstream]);
        let up_spot = local.scan_units(&pk).nth(1).unwrap().spot;
        let before = std::fs::metadata(up_spot.file.as_ref().unwrap()).unwrap().modified().unwrap();
        local.mark_unit_used(&up_spot);
        assert_eq!(std::fs::metadata(up_spot.file.as_ref().unwrap()).unwrap().modified().unwrap(), before);
    }

    #[cfg(unix)]
    #[test]
    fn ledger_mark_used_refreshes_and_ignores_fifos() {
        use std::time::{Duration, SystemTime};
        let _env = EnvGuard::set(crate::relay::ENV_UPSTREAM_STORE, None);
        let (_root, depot) = scratch_depot("ledger-mark");
        let pk = hash_of_bytes(b"pk");
        let vk = hash_of_bytes(b"vk");
        depot.write_unit(&pk, &vk, &rich_record()).unwrap();
        let spot = depot.scan_units(&pk).next().unwrap().spot;
        let file = spot.file.clone().unwrap();
        let old = SystemTime::now() - Duration::from_secs(86_400);
        crate::fsguard::set_mtime_unfollowed(&file, old).unwrap();
        depot.mark_unit_used(&spot);
        assert!(std::fs::metadata(&file).unwrap().modified().unwrap() > old + Duration::from_secs(3600));
        // A FIFO in an entry slot: listing skips it, marking it never blocks.
        let fifo_key = hash_of_bytes(b"fifo");
        let fifo = file.parent().unwrap().join(fifo_key.as_str());
        let c_path = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        // SAFETY: valid C string.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
        assert_eq!(depot.scan_units(&pk).count(), 1);
        depot.mark_unit_used(&UnitSpot { source: UnitSource::Local, primary: pk, variant: fifo_key, file: Some(fifo) });
    }

    #[test]
    fn ledger_probe_writable_leaves_nothing() {
        let (root, depot) = scratch_depot("ledger-probe");
        depot.probe_writable().unwrap();
        let names: Vec<_> = std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(names.len(), 1, "only the marker: {names:?}");
        depot.ready_dir(&["dock"]).unwrap();
        depot.probe_writable().unwrap();
        assert_eq!(std::fs::read_dir(depot.base().join("dock")).unwrap().count(), 0);
        let missing = Depot::at(root.join("nope"));
        assert!(missing.probe_writable().is_err());
        assert!(!root.join("nope").exists());
    }
}
