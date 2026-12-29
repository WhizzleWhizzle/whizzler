//! Plugin files: names per OS, discovery order, the `rustc_driver-<hash>` scan
//! (ELF `DT_NEEDED`, byte scan for Mach-O / PE) and the `.rustc-version` markers (§3.4).

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use memchr::memmem;

/// The installer's marker extension next to a plugin (§3.4, contract).
pub const VV_MARKER_SUFFIX: &str = "rustc-version";
/// The prefix of the toolchain library every plugin links against.
const DRIVER_PREFIX: &[u8] = b"rustc_driver-";
/// A driver tag needs at least this many hex digits after the prefix.
const DRIVER_HASH_MIN_DIGITS: usize = 8;
/// Byte scans read the plugin in chunks of this size after the header fast path.
const SCAN_CHUNK_BYTES: usize = 1 << 20;
/// First read size for standalone scans: Mach-O `LC_LOAD_DYLIB` load commands sit in the
/// opening header (~2 KB), avoiding a full 1 MB read when only extracting the driver tag.
const HEADER_SCAN_BYTES: usize = 64 << 10;
/// Overlap kept across chunk boundaries so a `rustc_driver-<hex>` tag split across reads
/// is still matched completely.
const DRIVER_OVERLAP_BYTES: usize = 128;
/// The home sub-directory holding plugin slots (§3.5, contract).
pub const BACKEND_DIR: &str = "backend";
/// The label of the default slot `backend/<PLUGIN>`.
pub const DEFAULT_SLOT: &str = "default";
/// Shared core manifest filename under `backend/`.
pub const CORE_MANIFEST_LEAF: &str = "core.manifest.json";
/// Per-slot adapter ABI metadata filename alongside an adapter plugin.
pub const ADAPTER_MANIFEST_LEAF: &str = "adapter.manifest.json";
/// Multi-toolchain adapter catalog filename under `backend/`.
pub const ADAPTERS_MANIFEST_LEAF: &str = "adapters.json";
/// Default shared core ABI version when not overridden by a manifest.
pub const DEFAULT_CORE_ABI_VERSION: u32 = 1;

/// `librustc_codegen_whizzler_v2.{dylib,so}` / `rustc_codegen_whizzler_v2.dll`.
pub fn v2_dylib_leaf() -> &'static str {
    if cfg!(target_os = "macos") {
        "librustc_codegen_whizzler_v2.dylib"
    } else if cfg!(windows) {
        "rustc_codegen_whizzler_v2.dll"
    } else {
        "librustc_codegen_whizzler_v2.so"
    }
}

/// Canonical shared core library filename: `libwhizzler_core.{dylib,so}` / `whizzler_core.dll`.
pub fn core_lib_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "libwhizzler_core.dylib"
    } else if cfg!(windows) {
        "whizzler_core.dll"
    } else {
        "libwhizzler_core.so"
    }
}

/// Canonical shared core library path: `<home>/backend/libwhizzler_core.{dylib,so}` or
/// `<home>/backend/whizzler_core.dll`.
pub fn core_lib_path(home: &Path) -> PathBuf {
    home.join(BACKEND_DIR).join(core_lib_name())
}

/// Canonical shared core manifest path: `<home>/backend/core.manifest.json`.
pub fn core_manifest_path(home: &Path) -> PathBuf {
    home.join(BACKEND_DIR).join(CORE_MANIFEST_LEAF)
}

/// Canonical adapters catalog path: `<home>/backend/adapters.json`.
pub fn adapters_manifest_path(home: &Path) -> PathBuf {
    home.join(BACKEND_DIR).join(ADAPTERS_MANIFEST_LEAF)
}

/// Per-adapter ABI manifest beside `plugin`: `<plugin_dir>/adapter.manifest.json`.
pub fn adapter_manifest_beside(plugin: &Path) -> PathBuf {
    plugin.parent().unwrap_or_else(|| Path::new(".")).join(ADAPTER_MANIFEST_LEAF)
}

/// Finds the shared `libwhizzler_core` library paired with `plugin`, honoring an explicit
/// `WHIZZLER_CORE_LIB` override first, then checking `<plugin_dir>/<core>`,
/// `<plugin_dir>/../<core>`, and (when `plugin` lives under `home`) `<home>/backend/<core>`.
/// Returns `None` when no shared core library is installed (or when `WHIZZLER_CORE_LIB` is set
/// to an empty or nonexistent path).
pub fn core_lib_for_plugin(plugin: &Path, home: &Path) -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os(crate::envplan::names::CORE_LIB) {
        if explicit.is_empty() {
            return None;
        }
        let path = PathBuf::from(explicit);
        return path.is_file().then_some(path);
    }
    core_lib_beside_or_in_home(plugin, home)
}

/// Finds the shared `libwhizzler_core` library installed beside/above `plugin` or in `home`
/// (ignoring `WHIZZLER_CORE_LIB`).
pub fn core_lib_beside_or_in_home(plugin: &Path, home: &Path) -> Option<PathBuf> {
    let leaf = core_lib_name();
    if let Some(dir) = plugin.parent() {
        let beside = dir.join(leaf);
        if beside.is_file() {
            return Some(beside);
        }
        if let Some(parent) = dir.parent() {
            let up = parent.join(leaf);
            if up.is_file() {
                return Some(up);
            }
        }
    }
    if plugin.starts_with(home) {
        let in_home = core_lib_path(home);
        if in_home.is_file() {
            return Some(in_home);
        }
    }
    None
}

/// Returns `true` when `plugin` is a thin adapter that requires `libwhizzler_core` at runtime:
/// either an `adapter.manifest.json` beside it declares a `core_abi_version`, or the plugin
/// binary embeds the `wz_core_abi_version` FFI loader symbol name.
pub fn plugin_requires_core_lib(plugin: &Path) -> bool {
    if read_adapter_manifest(plugin).is_some() {
        return true;
    }
    let Ok(mut file) = File::open(plugin) else {
        return false;
    };
    const NEEDLE: &[u8] = b"wz_core_abi_version";
    const CHUNK: usize = 64 * 1024;
    let overlap = NEEDLE.len() - 1;
    let mut buf = vec![0u8; overlap + CHUNK];
    let mut carry = 0usize;
    loop {
        let Ok(n) = file.read(&mut buf[carry..carry + CHUNK]) else {
            return false;
        };
        if n == 0 {
            return false;
        }
        let filled = carry + n;
        if buf[..filled].windows(NEEDLE.len()).any(|w| w == NEEDLE) {
            return true;
        }
        if filled >= overlap {
            buf.copy_within(filled - overlap..filled, 0);
            carry = overlap;
        } else {
            carry = filled;
        }
    }
}

/// Metadata written to `<home>/backend/core.manifest.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreManifest {
    pub core_abi_version: u32,
    pub core_blake3: String,
}

impl CoreManifest {
    pub fn parse(text: &str) -> Option<CoreManifest> {
        let value: serde_json::Value = serde_json::from_str(text).ok()?;
        let core_abi_version = u32::try_from(value.get("core_abi_version")?.as_u64()?).ok()?;
        let core_blake3 = value.get("core_blake3")?.as_str()?.trim().to_ascii_lowercase();
        if !is_hex_64(&core_blake3) {
            return None;
        }
        Some(CoreManifest { core_abi_version, core_blake3 })
    }

    pub fn render(&self) -> String {
        let value = serde_json::json!({
            "core_abi_version": self.core_abi_version,
            "core_blake3": self.core_blake3,
        });
        format!("{}\n", serde_json::to_string_pretty(&value).unwrap_or_else(|_| "{}".to_string()))
    }
}

/// Reads `<home>/backend/core.manifest.json`.
pub fn read_core_manifest(home: &Path) -> Option<CoreManifest> {
    let text = std::fs::read_to_string(core_manifest_path(home)).ok()?;
    CoreManifest::parse(&text)
}

/// Atomically writes `<home>/backend/core.manifest.json`.
pub fn write_core_manifest(home: &Path, manifest: &CoreManifest) -> io::Result<()> {
    whizzler_depot::swap_in_owner_file(&core_manifest_path(home), manifest.render().as_bytes())
}

/// Per-adapter ABI metadata stored beside an adapter plugin (`adapter.manifest.json`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterManifest {
    pub core_abi_version: u32,
    pub toolchain: Option<String>,
    pub driver_tag: Option<String>,
}

impl AdapterManifest {
    pub fn parse(text: &str) -> Option<AdapterManifest> {
        let value: serde_json::Value = serde_json::from_str(text).ok()?;
        let core_abi_version = u32::try_from(value.get("core_abi_version")?.as_u64()?).ok()?;
        let toolchain = value
            .get("toolchain")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let driver_tag = value
            .get("driver_tag")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        Some(AdapterManifest { core_abi_version, toolchain, driver_tag })
    }

    pub fn render(&self) -> String {
        let mut map = serde_json::Map::new();
        map.insert("core_abi_version".into(), serde_json::json!(self.core_abi_version));
        if let Some(tc) = &self.toolchain {
            map.insert("toolchain".into(), serde_json::json!(tc));
        }
        if let Some(tag) = &self.driver_tag {
            map.insert("driver_tag".into(), serde_json::json!(tag));
        }
        format!("{}\n", serde_json::to_string_pretty(&serde_json::Value::Object(map)).unwrap_or_else(|_| "{}".to_string()))
    }
}

/// Reads `<plugin_dir>/adapter.manifest.json`.
pub fn read_adapter_manifest(plugin: &Path) -> Option<AdapterManifest> {
    let text = std::fs::read_to_string(adapter_manifest_beside(plugin)).ok()?;
    AdapterManifest::parse(&text)
}

/// Atomically writes `<plugin_dir>/adapter.manifest.json`.
pub fn write_adapter_manifest(plugin: &Path, manifest: &AdapterManifest) -> io::Result<()> {
    whizzler_depot::swap_in_owner_file(&adapter_manifest_beside(plugin), manifest.render().as_bytes())
}

fn is_hex_64(word: &str) -> bool {
    word.len() == 64 && word.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Canonical per-slot daemon path: `<home>/backend/<slot>/whizzlerd-v2[.exe]` for named
/// slots, or `<home>/bin/whizzlerd-v2[.exe]` for [`DEFAULT_SLOT`].
pub fn slot_whizzlerd_path(home: &Path, slot: &str) -> PathBuf {
    let leaf = crate::toolfacts::run::exe_leaf("whizzlerd-v2");
    if slot == DEFAULT_SLOT {
        home.join("bin").join(leaf)
    } else {
        home.join(BACKEND_DIR).join(slot).join(leaf)
    }
}

/// Resolves the daemon binary for `slot`: `<home>/backend/<slot>/whizzlerd-v2[.exe]`
/// first (when `slot` is a named slot), falling back to `<home>/bin/whizzlerd-v2[.exe]`.
pub fn seek_whizzlerd_for_slot(home: &Path, slot: Option<&str>) -> Option<PathBuf> {
    if let Some(name) = slot
        && name != DEFAULT_SLOT
    {
        let per_slot = slot_whizzlerd_path(home, name);
        if per_slot.is_file() {
            return Some(per_slot);
        }
    }
    let fallback = home.join("bin").join(crate::toolfacts::run::exe_leaf("whizzlerd-v2"));
    fallback.is_file().then_some(fallback)
}

/// Resolves the daemon binary matching a discovered `plugin`: checks `<plugin_dir>/whizzlerd-v2[.exe]`
/// first (covering `backend/<toolchain-tag>/whizzlerd-v2`), then falls back to `<home>/bin/whizzlerd-v2[.exe]`.
pub fn seek_whizzlerd_for_plugin(home: &Path, plugin: &Path) -> Option<PathBuf> {
    let leaf = crate::toolfacts::run::exe_leaf("whizzlerd-v2");
    if let Some(dir) = plugin.parent() {
        let beside = dir.join(&leaf);
        if beside.is_file() {
            return Some(beside);
        }
    }
    let fallback = home.join("bin").join(leaf);
    fallback.is_file().then_some(fallback)
}

/// `<plugin with its extension replaced by .rustc-version>`.
pub fn vv_marker_beside(plugin: &Path) -> PathBuf {
    plugin.with_extension(VV_MARKER_SUFFIX)
}

/// `rustc_driver-<hash>` the plugin links against, or None when it names none.
pub fn driver_tag_of(plugin: &Path) -> Option<String> {
    let mut file = File::open(plugin).ok()?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).ok()?;
    if magic == *b"\x7fELF"
        && let Some(tag) = elf_driver_tag_from_open_file(&mut file)
    {
        return tag;
    }
    if magic[..2] == *b"MZ"
        && let Some(tag) = pe_driver_tag_from_open_file(&mut file)
    {
        return Some(tag);
    }
    file.seek(SeekFrom::Start(0)).ok()?;
    scan_for_driver_tag(&mut file)
}

/// Extracts `rustc_driver-<hash>` from an already-open Windows PE32/PE32+ file's
/// `IMAGE_DIRECTORY_ENTRY_IMPORT` table in O(1) seeks, avoiding a full multi-MB byte scan.
/// Returns `None` when headers do not parse cleanly or no static import matches (so callers
/// can fall back cleanly to a streaming byte scan).
pub(crate) fn pe_driver_tag_from_open_file(file: &mut File) -> Option<String> {
    let dos = read_at(file, 0, 64)?;
    if &dos[0..2] != b"MZ" {
        return None;
    }
    let pe_off = u64::from(u32::from_le_bytes(dos[0x3C..0x40].try_into().ok()?));
    if !(64..=(1 << 20)).contains(&pe_off) {
        return None;
    }
    let coff = read_at(file, pe_off, 24)?;
    if &coff[0..4] != b"PE\0\0" {
        return None;
    }
    let num_sections = usize::from(u16::from_le_bytes(coff[6..8].try_into().ok()?));
    let opt_size = usize::from(u16::from_le_bytes(coff[20..22].try_into().ok()?));
    if num_sections == 0 || num_sections > 256 || !(112..=4096).contains(&opt_size) {
        return None;
    }
    let opt_off = pe_off.checked_add(24)?;
    let opt = read_at(file, opt_off, opt_size as u64)?;
    let opt_magic = u16::from_le_bytes(opt[0..2].try_into().ok()?);
    let dd_off = match opt_magic {
        0x10B => 96usize,  // PE32
        0x20B => 112usize, // PE32+
        _ => return None,
    };
    if opt.len() < dd_off + 16 {
        return None;
    }
    let num_rva_and_sizes = u32::from_le_bytes(opt[dd_off - 4..dd_off].try_into().ok()?);
    if num_rva_and_sizes < 2 {
        return None;
    }
    // DataDirectory[1] = IMAGE_DIRECTORY_ENTRY_IMPORT (RVA, Size)
    let imp_rva = u32::from_le_bytes(opt[dd_off + 8..dd_off + 12].try_into().ok()?);
    let imp_size = u32::from_le_bytes(opt[dd_off + 12..dd_off + 16].try_into().ok()?);
    if imp_rva == 0 || imp_size < 20 {
        return None;
    }
    let sec_off = opt_off.checked_add(opt_size as u64)?;
    let sec_bytes = read_at(file, sec_off, (num_sections as u64).checked_mul(40)?)?;
    let mut sections: Vec<(u32, u32, u32)> = Vec::with_capacity(num_sections);
    for chunk in sec_bytes.as_chunks::<40>().0 {
        let va = u32::from_le_bytes(chunk[12..16].try_into().ok()?);
        let raw_size = u32::from_le_bytes(chunk[16..20].try_into().ok()?);
        let raw_ptr = u32::from_le_bytes(chunk[20..24].try_into().ok()?);
        if raw_size > 0 {
            sections.push((va, raw_size, raw_ptr));
        }
    }
    let rva_to_off = |rva: u32| -> Option<u64> {
        sections.iter().find_map(|&(va, raw_size, raw_ptr)| {
            let delta = rva.checked_sub(va)?;
            (delta < raw_size).then(|| u64::from(raw_ptr) + u64::from(delta))
        })
    };
    let imp_off = rva_to_off(imp_rva)?;
    let desc_bytes = read_at(file, imp_off, u64::from(imp_size).min(64 * 1024))?;
    for entry in desc_bytes.as_chunks::<20>().0 {
        let orig_ft = u32::from_le_bytes(entry[0..4].try_into().ok()?);
        let name_rva = u32::from_le_bytes(entry[12..16].try_into().ok()?);
        let first_thunk = u32::from_le_bytes(entry[16..20].try_into().ok()?);
        if orig_ft == 0 && name_rva == 0 && first_thunk == 0 {
            break;
        }
        let Some(name_off) = rva_to_off(name_rva) else { continue };
        let Some(name_buf) = read_prefix_at(file, name_off, 128) else { continue };
        let end = memchr::memchr(0, &name_buf).unwrap_or(name_buf.len());
        if let Some(tag) = driver_tag_in_bytes(&name_buf[..end]) {
            return Some(tag);
        }
    }
    None
}

fn read_prefix_at(file: &mut File, offset: u64, max_len: u64) -> Option<Vec<u8>> {
    file.seek(SeekFrom::Start(offset)).ok()?;
    let mut bytes = Vec::new();
    file.take(max_len).read_to_end(&mut bytes).ok()?;
    (!bytes.is_empty()).then_some(bytes)
}

/// Extracts `rustc_driver-<hash>` from an already-open ELF file's `DT_NEEDED` entries.
/// Returns `Some(tag)` when ELF headers parsed cleanly (even if `DT_NEEDED` lists no
/// `rustc_driver-*`), or `None` when ELF parsing failed so callers can fall back to a byte scan.
pub(crate) fn elf_driver_tag_from_open_file(file: &mut File) -> Option<Option<String>> {
    let needed = elf_needed_libraries(file)?;
    Some(needed.iter().find_map(|lib| driver_tag_in_bytes(lib.as_bytes())))
}

/// Streaming scanner for the first `rustc_driver-<≥8 hex>` tag across chunks.
/// Once a complete tag is found, subsequent `feed` calls are O(1) no-ops.
pub(crate) struct DriverTagScanner {
    finder: memmem::Finder<'static>,
    tail: Vec<u8>,
    found: Option<String>,
}

impl DriverTagScanner {
    pub(crate) fn new() -> Self {
        Self { finder: memmem::Finder::new(DRIVER_PREFIX), tail: Vec::new(), found: None }
    }

    pub(crate) fn is_found(&self) -> bool {
        self.found.is_some()
    }

    fn find_complete(&self, bytes: &[u8]) -> Option<String> {
        for at in self.finder.find_iter(bytes) {
            if let Some((tag, true)) = tag_at(&bytes[at..]) {
                return Some(tag);
            }
        }
        None
    }

    pub(crate) fn feed(&mut self, chunk: &[u8]) {
        if self.found.is_some() || chunk.is_empty() {
            return;
        }
        if !self.tail.is_empty() {
            let seam_take = chunk.len().min(DRIVER_OVERLAP_BYTES);
            self.tail.extend_from_slice(&chunk[..seam_take]);
            if let Some(tag) = self.find_complete(&self.tail) {
                self.found = Some(tag);
                self.tail.clear();
                return;
            }
            if chunk.len() < DRIVER_OVERLAP_BYTES {
                let drop_to = self.tail.len().saturating_sub(DRIVER_OVERLAP_BYTES);
                self.tail.drain(..drop_to);
                return;
            }
        }
        if let Some(tag) = self.find_complete(chunk) {
            self.found = Some(tag);
            self.tail.clear();
            return;
        }
        let keep_from = chunk.len().saturating_sub(DRIVER_OVERLAP_BYTES);
        self.tail.clear();
        self.tail.extend_from_slice(&chunk[keep_from..]);
    }

    pub(crate) fn finish(self) -> Option<String> {
        if self.found.is_some() {
            return self.found;
        }
        self.finder.find_iter(&self.tail).find_map(|at| tag_at(&self.tail[at..]).map(|(tag, _)| tag))
    }
}

/// The first `rustc_driver-<≥8 hex>` in a byte slice.
pub fn driver_tag_in_bytes(bytes: &[u8]) -> Option<String> {
    memmem::find_iter(bytes, DRIVER_PREFIX).find_map(|at| tag_at(&bytes[at..]).map(|(tag, _)| tag))
}

/// `Some((tag, complete))` when `bytes` starts with the prefix and enough hex digits;
/// `complete` is false when the digits run to the end of the slice.
fn tag_at(bytes: &[u8]) -> Option<(String, bool)> {
    let digits = bytes[DRIVER_PREFIX.len()..].iter().take_while(|b| b.is_ascii_hexdigit()).count();
    if digits < DRIVER_HASH_MIN_DIGITS {
        return None;
    }
    let end = DRIVER_PREFIX.len() + digits;
    let complete = end < bytes.len();
    Some((String::from_utf8_lossy(&bytes[..end]).into_owned(), complete))
}

pub(crate) fn scan_for_driver_tag(reader: &mut impl Read) -> Option<String> {
    let mut scanner = DriverTagScanner::new();
    let mut chunk = vec![0u8; HEADER_SCAN_BYTES];
    loop {
        let n = reader.read(&mut chunk).ok()?;
        if n == 0 {
            return scanner.finish();
        }
        scanner.feed(&chunk[..n]);
        if scanner.is_found() {
            return scanner.finish();
        }
        if chunk.len() < SCAN_CHUNK_BYTES {
            chunk.resize(SCAN_CHUNK_BYTES, 0);
        }
    }
}

/// `DT_NEEDED` names of an ELF file, or None when it does not parse.
fn elf_needed_libraries(file: &mut File) -> Option<Vec<String>> {
    let ident = read_at(file, 0, 64)?;
    let wide = match ident[4] {
        1 => false,
        2 => true,
        _ => return None,
    };
    let big = match ident[5] {
        1 => false,
        2 => true,
        _ => return None,
    };
    let num = |bytes: &[u8]| -> u64 {
        let mut value = 0u64;
        if big {
            for b in bytes {
                value = (value << 8) | u64::from(*b);
            }
        } else {
            for b in bytes.iter().rev() {
                value = (value << 8) | u64::from(*b);
            }
        }
        value
    };
    let (phoff, phentsize, phnum) = if wide {
        (num(&ident[0x20..0x28]), num(&ident[0x36..0x38]), num(&ident[0x38..0x3A]))
    } else {
        (num(&ident[0x1C..0x20]), num(&ident[0x2A..0x2C]), num(&ident[0x2C..0x2E]))
    };
    if phnum == 0 || phentsize < if wide { 56 } else { 32 } || phnum > 4096 {
        return None;
    }
    let table = read_at(file, phoff, phentsize.checked_mul(phnum)?)?;
    let mut loads = Vec::new();
    let mut dynamic = None;
    for entry in table.chunks(phentsize as usize) {
        let kind = num(&entry[0..4]);
        let (offset, vaddr, filesz) = if wide {
            (num(&entry[8..16]), num(&entry[16..24]), num(&entry[32..40]))
        } else {
            (num(&entry[4..8]), num(&entry[8..12]), num(&entry[16..20]))
        };
        match kind {
            1 => loads.push((offset, vaddr, filesz)),
            2 => dynamic = Some((offset, filesz)),
            _ => {}
        }
    }
    let (dyn_off, dyn_size) = dynamic?;
    let dyn_bytes = read_at(file, dyn_off, dyn_size.min(1 << 20))?;
    let entry_size = if wide { 16 } else { 8 };
    let half = entry_size / 2;
    let mut needed = Vec::new();
    let mut strtab = None;
    let mut strsz = None;
    for entry in dyn_bytes.chunks_exact(entry_size) {
        let tag = num(&entry[..half]);
        let value = num(&entry[half..]);
        match tag {
            0 => break,
            1 => needed.push(value),
            5 => strtab = Some(value),
            10 => strsz = Some(value),
            _ => {}
        }
    }
    let strtab_vaddr = strtab?;
    let strtab_off = loads
        .iter()
        .find(|(_, vaddr, filesz)| {
            vaddr.checked_add(*filesz).is_some_and(|end| *vaddr <= strtab_vaddr && strtab_vaddr < end)
        })
        .and_then(|(offset, vaddr, _)| offset.checked_add(strtab_vaddr - vaddr))?;
    let table = read_at(file, strtab_off, strsz.unwrap_or(1 << 16).min(1 << 22))?;
    Some(
        needed
            .into_iter()
            .filter_map(|at| {
                let start = usize::try_from(at).ok()?;
                let rest = table.get(start..)?;
                let end = memchr::memchr(0, rest)?;
                Some(String::from_utf8_lossy(&rest[..end]).into_owned())
            })
            .collect(),
    )
}

fn read_at(file: &mut File, offset: u64, len: u64) -> Option<Vec<u8>> {
    file.seek(SeekFrom::Start(offset)).ok()?;
    let mut bytes = Vec::new();
    file.take(len).read_to_end(&mut bytes).ok()?;
    (bytes.len() as u64 == len).then_some(bytes)
}

/// The driver tags a toolchain sysroot provides (`<sysroot>/lib/librustc_driver-<hash>.*`,
/// and `<sysroot>/bin/rustc_driver-<hash>.dll` on Windows).
pub fn sysroot_driver_tags(sysroot: &Path) -> Vec<String> {
    let mut tags = Vec::new();
    for sub in ["lib", "bin"] {
        let Ok(entries) = std::fs::read_dir(sysroot.join(sub)) else { continue };
        for entry in entries.flatten() {
            let name = entry.file_name();
            if let Some(tag) = driver_tag_in_bytes(name.as_encoded_bytes())
                && !tags.contains(&tag)
            {
                tags.push(tag);
            }
        }
    }
    tags
}

/// The installer's `.rustc-version` marker: `rustc -vV` output, then `toolchain: <name>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VersionMarker {
    pub banner: String,              // the verbatim `rustc -vV` block (every line before `toolchain:`)
    pub release: Option<String>,     // value of its `release:` line
    pub commit_hash: Option<String>, // value of its `commit-hash:` line
    pub host: Option<String>,        // value of its `host:` line
    pub toolchain: String,           // value of the `toolchain:` line (pinned toolchain name)
}

impl VersionMarker {
    pub fn parse(text: &str) -> Option<VersionMarker> {
        let lines: Vec<&str> = text.lines().collect();
        let at = lines.iter().position(|line| line.starts_with("toolchain:"))?;
        let toolchain = lines[at]["toolchain:".len()..].trim().to_string();
        if toolchain.is_empty() {
            return None;
        }
        let banner_lines = &lines[..at];
        let field = |name: &str| {
            banner_lines
                .iter()
                .find_map(|line| line.strip_prefix(name))
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
        };
        Some(VersionMarker {
            banner: banner_lines.join("\n"),
            release: field("release:"),
            commit_hash: field("commit-hash:"),
            host: field("host:"),
            toolchain,
        })
    }

    pub fn render(&self) -> String {
        if self.banner.is_empty() {
            format!("toolchain: {}\n", self.toolchain)
        } else {
            format!("{}\ntoolchain: {}\n", self.banner.trim_end(), self.toolchain)
        }
    }
}

/// Reads the marker next to `plugin`.
pub fn read_vv_marker(plugin: &Path) -> Option<VersionMarker> {
    let text = std::fs::read_to_string(vv_marker_beside(plugin)).ok()?;
    VersionMarker::parse(&text)
}

/// The marker text for a `rustc -vV` banner and a toolchain name.
pub fn vv_marker_text(vv: &str, toolchain: &str) -> io::Result<String> {
    VersionMarker::parse(&format!("{}\ntoolchain: {toolchain}\n", vv.trim_end()))
        .map(|marker| marker.render())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "empty toolchain name"))
}

/// Writes the marker next to `plugin` atomically (temp sibling + rename).
pub fn write_vv_marker(plugin: &Path, vv: &str, toolchain: &str) -> io::Result<()> {
    whizzler_depot::swap_in_owner_file(&vv_marker_beside(plugin), vv_marker_text(vv, toolchain)?.as_bytes())
}

/// Where a plugin was found (§3.4 discovery order).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineOrigin {
    /// `WHIZZLER_PLUGIN`.
    Explicit,
    /// Next to the canonical executable.
    BesideBinary,
    /// In the lib directory alongside the executable directory (v2).
    SiblingLib,
    /// `$WHIZZLER_HOME/backend/<PLUGIN>`.
    HomeDefault,
    /// `$WHIZZLER_HOME/backend/<slot>/<PLUGIN>`.
    HomeSlot(String),
}

/// The result of plugin discovery.
#[derive(Clone, Debug)]
pub struct PluginSearch {
    pub found: Option<(PathBuf, EngineOrigin)>,
    /// Every place looked at, in order (for the "searched …" messages).
    pub searched: Vec<PathBuf>,
}

/// §3.4 order: `WHIZZLER_PLUGIN` (must be a file), next to the canonical executable,
/// `$WHIZZLER_HOME/backend/<PLUGIN>`, then `$WHIZZLER_HOME/backend/*/<PLUGIN>` (sorted).
pub fn seek_plugin(explicit: Option<&Path>, self_exe: &Path, home: &Path) -> PluginSearch {
    search_paths(explicit, self_exe, home, true)
}

pub(crate) fn search_paths(explicit: Option<&Path>, self_exe: &Path, home: &Path, _v2: bool) -> PluginSearch {
    let mut searched = Vec::new();
    if let Some(path) = explicit {
        searched.push(path.to_path_buf());
        let found = path.is_file().then(|| (path.to_path_buf(), EngineOrigin::Explicit));
        return PluginSearch { found, searched };
    }
    let leaf = v2_dylib_leaf();
    if let Some(dir) = self_exe.parent() {
        let beside = dir.join(leaf);
        searched.push(beside.clone());
        if beside.is_file() {
            return PluginSearch { found: Some((beside, EngineOrigin::BesideBinary)), searched };
        }
        if let Some(prefix) = dir.parent() {
            let sibling_lib = prefix.join("lib").join(leaf);
            searched.push(sibling_lib.clone());
            if sibling_lib.is_file() {
                return PluginSearch { found: Some((sibling_lib, EngineOrigin::SiblingLib)), searched };
            }
        }
    }
    let home_default = home.join(BACKEND_DIR).join(leaf);
    searched.push(home_default.clone());
    if home_default.is_file() {
        return PluginSearch { found: Some((home_default, EngineOrigin::HomeDefault)), searched };
    }
    for (slot, path) in named_slots_for(home, leaf) {
        searched.push(path.clone());
        if path.is_file() {
            return PluginSearch { found: Some((path, EngineOrigin::HomeSlot(slot))), searched };
        }
    }
    // No named slot was found: say that every slot directory was looked at too.
    if !searched.iter().any(|p| p.parent().and_then(Path::parent) == Some(home.join(BACKEND_DIR).as_path())) {
        searched.push(home.join(BACKEND_DIR).join("*").join(leaf));
    }
    PluginSearch { found: None, searched }
}

/// Multi-slot plugin discovery: inspects ALL candidates (explicit override, beside-binary,
/// sibling-lib, default `backend/`, and every `backend/<toolchain-tag>/` slot) and selects
/// the slot whose `driver_tag_of(plugin)` matches `sysroot_drivers`, rather than stopping at
/// the first alphabetically sorted slot.
pub fn seek_plugin_for_sysroot(
    explicit: Option<&Path>,
    self_exe: &Path,
    home: &Path,
    sysroot_drivers: &[String],
    pick: Option<&crate::toolchain::ToolchainPick>,
) -> PluginSearch {
    let mut searched = Vec::new();
    if let Some(path) = explicit {
        searched.push(path.to_path_buf());
        let found = path.is_file().then(|| (path.to_path_buf(), EngineOrigin::Explicit));
        return PluginSearch { found, searched };
    }
    let leaf = v2_dylib_leaf();
    let mut candidates: Vec<(PathBuf, EngineOrigin)> = Vec::new();
    if let Some(dir) = self_exe.parent() {
        let beside = dir.join(leaf);
        searched.push(beside.clone());
        if beside.is_file() {
            candidates.push((beside, EngineOrigin::BesideBinary));
        }
        if let Some(prefix) = dir.parent() {
            let sibling_lib = prefix.join("lib").join(leaf);
            searched.push(sibling_lib.clone());
            if sibling_lib.is_file() {
                candidates.push((sibling_lib, EngineOrigin::SiblingLib));
            }
        }
    }
    let home_default = home.join(BACKEND_DIR).join(leaf);
    searched.push(home_default.clone());
    if home_default.is_file() {
        candidates.push((home_default, EngineOrigin::HomeDefault));
    }
    let named = named_slots_for(home, leaf);
    if named.is_empty() {
        searched.push(home.join(BACKEND_DIR).join("*").join(leaf));
    } else {
        for (slot, path) in named {
            searched.push(path.clone());
            if path.is_file() {
                candidates.push((path, EngineOrigin::HomeSlot(slot)));
            }
        }
    }
    if candidates.is_empty() {
        return PluginSearch { found: None, searched };
    }

    if !sysroot_drivers.is_empty() {
        // Primary match: exact `rustc_driver-<hash>` match across all slots.
        let mut untagged: Vec<(PathBuf, EngineOrigin)> = Vec::new();
        for (path, origin) in candidates {
            match driver_tag_of(&path) {
                Some(tag) => {
                    if sysroot_drivers.iter().any(|d| d == &tag) {
                        return PluginSearch { found: Some((path, origin)), searched };
                    }
                }
                None => untagged.push((path, origin)),
            }
        }
        // Secondary fallback: synthetic/untagged plugins whose marker (if any) agrees with `pick`.
        for (path, origin) in untagged {
            let agrees = match (read_vv_marker(&path), pick) {
                (Some(marker), Some(p)) => marker_agrees_with_pick(&marker, p),
                (None, _) => true,
                (Some(_), None) => true,
            };
            if agrees {
                return PluginSearch { found: Some((path, origin)), searched };
            }
        }
        return PluginSearch { found: None, searched };
    }

    // Empty `sysroot_drivers`: match by toolchain name/marker when `pick` is provided,
    // otherwise keep §3.4 order.
    if let Some(p) = pick
        && let Some(hit) = candidates.iter().find(|(path, origin)| candidate_matches_pick(path, origin, p))
    {
        return PluginSearch { found: Some(hit.clone()), searched };
    }
    PluginSearch { found: candidates.into_iter().next(), searched }
}

fn marker_agrees_with_pick(marker: &VersionMarker, pick: &crate::toolchain::ToolchainPick) -> bool {
    match (&marker.commit_hash, &pick.commit) {
        (Some(theirs), Some(ours)) => theirs == ours,
        _ => marker.release.as_deref().is_none_or(|release| release == pick.release),
    }
}

fn candidate_matches_pick(path: &Path, origin: &EngineOrigin, pick: &crate::toolchain::ToolchainPick) -> bool {
    if let EngineOrigin::HomeSlot(slot) = origin
        && (pick.name.as_deref().is_some_and(|n| n == slot || n.starts_with(&format!("{slot}-")))
            || pick.release == *slot)
    {
        return true;
    }
    if let Some(marker) = read_vv_marker(path)
        && (pick.name.as_deref().is_some_and(|n| n == marker.toolchain || n.starts_with(&format!("{}-", marker.toolchain)))
            || marker_agrees_with_pick(&marker, pick))
    {
        return true;
    }
    false
}

/// Every installed plugin slot: `("default", backend/<PLUGIN>)` then `(<slot>, backend/<slot>/<PLUGIN>)`,
/// checking `rustc_codegen_whizzler_v2.*`.
pub fn home_plugin_slots(home: &Path) -> Vec<(String, PathBuf)> {
    slots_for(home, v2_dylib_leaf())
}

fn named_slots_for(home: &Path, leaf: &str) -> Vec<(String, PathBuf)> {
    let backend = home.join(BACKEND_DIR);
    let mut named: Vec<(String, PathBuf)> = std::fs::read_dir(&backend)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|t| t.is_dir()))
        .filter_map(|entry| {
            let plugin = entry.path().join(leaf);
            plugin.is_file().then(|| (entry.file_name().to_string_lossy().into_owned(), plugin))
        })
        .collect();
    named.sort();
    named
}

fn slots_for(home: &Path, leaf: &str) -> Vec<(String, PathBuf)> {
    let backend = home.join(BACKEND_DIR);
    let mut slots = Vec::new();
    if backend.join(leaf).is_file() {
        slots.push((DEFAULT_SLOT.to_string(), backend.join(leaf)));
    }
    slots.extend(named_slots_for(home, leaf));
    slots
}

#[cfg(test)]
mod tests {
    use super::*;

    fn elf64_with_needed(needed: &[&str]) -> Vec<u8> {
        // Layout: ELF header (64) | one PT_LOAD + one PT_DYNAMIC (2 × 56) | dynamic | strtab.
        let mut strtab = vec![0u8];
        let mut offsets = Vec::new();
        for name in needed {
            offsets.push(strtab.len() as u64);
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
        }
        let phoff = 64u64;
        let dyn_off = phoff + 2 * 56;
        let dyn_entries = needed.len() as u64 + 3;
        let str_off = dyn_off + dyn_entries * 16;
        let vaddr_base = 0x1000u64;
        let total = str_off + strtab.len() as u64;
        let mut out = vec![0u8; 64];
        out[..4].copy_from_slice(b"\x7fELF");
        out[4] = 2;
        out[5] = 1;
        out[0x20..0x28].copy_from_slice(&phoff.to_le_bytes());
        out[0x36..0x38].copy_from_slice(&56u16.to_le_bytes());
        out[0x38..0x3A].copy_from_slice(&2u16.to_le_bytes());
        let mut ph = |kind: u32, offset: u64, vaddr: u64, size: u64| {
            let mut entry = vec![0u8; 56];
            entry[0..4].copy_from_slice(&kind.to_le_bytes());
            entry[8..16].copy_from_slice(&offset.to_le_bytes());
            entry[16..24].copy_from_slice(&vaddr.to_le_bytes());
            entry[32..40].copy_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&entry);
        };
        ph(1, 0, vaddr_base, total);
        ph(2, dyn_off, vaddr_base + dyn_off, dyn_entries * 16);
        let mut push_dyn = |tag: u64, value: u64| {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        };
        for offset in &offsets {
            push_dyn(1, *offset);
        }
        push_dyn(5, vaddr_base + str_off);
        push_dyn(10, strtab.len() as u64);
        push_dyn(0, 0);
        out.extend_from_slice(&strtab);
        out
    }

    fn scratch(tag: &str) -> PathBuf {
        crate::chores::burrow::scratch_den(&format!("plugin-file-{tag}"))
    }

    #[test]
    fn plugin_file_driver_tag_from_elf_dt_needed() {
        let dir = scratch("elf");
        let path = dir.join("plugin.so");
        std::fs::write(&path, elf64_with_needed(&["libc.so.6", "librustc_driver-0123abcd89ef.so"])).unwrap();
        assert_eq!(driver_tag_of(&path).as_deref(), Some("rustc_driver-0123abcd89ef"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plugin_file_driver_tag_by_byte_scan_for_macho_and_pe() {
        let dir = scratch("scan");
        let mut macho = vec![0xcf, 0xfa, 0xed, 0xfe];
        macho.extend(std::iter::repeat_n(0u8, SCAN_CHUNK_BYTES - 19));
        macho.extend_from_slice(b"@rpath/librustc_driver-deadbeef0001.dylib\0");
        std::fs::write(dir.join("p.dylib"), &macho).unwrap();
        assert_eq!(driver_tag_of(&dir.join("p.dylib")).as_deref(), Some("rustc_driver-deadbeef0001"), "across a chunk edge");
        let mut pe = b"MZ\x90\0".to_vec();
        pe.extend_from_slice(b"....rustc_driver-1234567.dll....rustc_driver-89abcdef12.dll");
        std::fs::write(dir.join("p.dll"), &pe).unwrap();
        assert_eq!(driver_tag_of(&dir.join("p.dll")).as_deref(), Some("rustc_driver-89abcdef12"), "7 digits are too few");
        std::fs::write(dir.join("none.dylib"), b"\xcf\xfa\xed\xfe nothing here").unwrap();
        assert_eq!(driver_tag_of(&dir.join("none.dylib")), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plugin_file_version_marker_round_trip() {
        let text = "rustc 1.99.0-nightly (abc 2026-11-13)\nbinary: rustc\ncommit-hash: abc123\nhost: aarch64-apple-darwin\nrelease: 1.99.0-nightly\ntoolchain: nightly-2026-11-13\n";
        let marker = VersionMarker::parse(text).unwrap();
        assert_eq!(marker.toolchain, "nightly-2026-11-13");
        assert_eq!(marker.release.as_deref(), Some("1.99.0-nightly"));
        assert_eq!(marker.commit_hash.as_deref(), Some("abc123"));
        assert_eq!(marker.host.as_deref(), Some("aarch64-apple-darwin"));
        assert_eq!(marker.render(), text);
        assert_eq!(VersionMarker::parse("rustc 1\n"), None, "no toolchain line");
        assert_eq!(VersionMarker::parse("toolchain: \n"), None, "empty toolchain");
        let dir = scratch("marker");
        let plugin = dir.join(v2_dylib_leaf());
        write_vv_marker(&plugin, "rustc 1.0\nhost: x\n", "stable").unwrap();
        assert_eq!(vv_marker_beside(&plugin).extension().unwrap(), "rustc-version");
        assert_eq!(read_vv_marker(&plugin).unwrap().toolchain, "stable");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v2_search_uses_its_own_filename_and_respects_overrides() {
        let dir = scratch("seek-v2");
        let [home, bin, lib] = ["home", "bin", "lib"].map(|name| dir.join(name));
        let exe = bin.join("whizzler");
        let slot = home.join("backend/nightly");
        for folder in [&bin, &lib, &slot] {
            std::fs::create_dir_all(folder).unwrap();
        }
        let legacy_leaf = if cfg!(target_os = "macos") {
            "librustc_codegen_whizzler.dylib"
        } else if cfg!(windows) {
            "rustc_codegen_whizzler.dll"
        } else {
            "librustc_codegen_whizzler.so"
        };
        for folder in [&bin, &lib, &home.join("backend"), &slot] {
            std::fs::write(folder.join(legacy_leaf), b"v1").unwrap();
        }
        assert!(seek_plugin(None, &exe, &home).found.is_none());
        assert!(home_plugin_slots(&home).is_empty());
        let search = || search_paths(None, &exe, &home, true);
        let missing = search();
        assert!(missing.found.is_none());
        let leaf = v2_dylib_leaf();
        assert_eq!(missing.searched[0], bin.join(leaf));
        assert_eq!(missing.searched[1], lib.join(leaf));
        for folder in [&slot, &home.join("backend"), &lib, &bin] {
            let candidate = folder.join(leaf);
            std::fs::write(&candidate, b"v2").unwrap();
            assert_eq!(search().found.unwrap().0, candidate);
        }
        assert!(search_paths(Some(&dir.join("missing")), &exe, &home, true).found.is_none());
        assert_eq!(seek_plugin(None, &exe, &home).found.unwrap().0, bin.join(leaf));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn plugin_file_discovery_order() {
        let dir = scratch("seek");
        let home = dir.join("home");
        let bin = dir.join("bin");
        std::fs::create_dir_all(home.join("backend/nightly-x")).unwrap();
        std::fs::create_dir_all(&bin).unwrap();
        let exe = bin.join("whizzler");
        let leaf = v2_dylib_leaf();
        std::fs::write(home.join("backend/nightly-x").join(leaf), b"p").unwrap();
        let search = seek_plugin(None, &exe, &home);
        assert_eq!(search.found.as_ref().map(|f| f.1.clone()), Some(EngineOrigin::HomeSlot("nightly-x".into())));
        std::fs::write(home.join("backend").join(leaf), b"p").unwrap();
        assert_eq!(seek_plugin(None, &exe, &home).found.unwrap().1, EngineOrigin::HomeDefault);
        std::fs::write(bin.join(leaf), b"p").unwrap();
        assert_eq!(seek_plugin(None, &exe, &home).found.unwrap().1, EngineOrigin::BesideBinary);
        let explicit = dir.join("missing.so");
        let search = seek_plugin(Some(&explicit), &exe, &home);
        assert!(search.found.is_none(), "an explicit path must be a file");
        assert_eq!(search.searched, vec![explicit]);
        assert_eq!(home_plugin_slots(&home).len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plugin_file_fast_paths_skip_slot_enumeration_when_direct_candidate_exists() {
        let dir = scratch("seek-fast");
        let home = dir.join("home");
        let bin = dir.join("bin");
        let lib = dir.join("lib");
        let backend = home.join(BACKEND_DIR);
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::create_dir_all(&lib).unwrap();
        std::fs::create_dir_all(backend.join("slot-a")).unwrap();
        let exe = bin.join("whizzler");
        let leaf = v2_dylib_leaf();

        // Direct `home/backend/<leaf>` succeeds even if `home/backend` is non-listable (mode 0o111 on Unix).
        let home_default = backend.join(leaf);
        std::fs::write(&home_default, b"d").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&backend, std::fs::Permissions::from_mode(0o111));
        }
        let search = seek_plugin(None, &exe, &home);
        assert_eq!(search.found.as_ref().map(|f| (&f.0, &f.1)), Some((&home_default, &EngineOrigin::HomeDefault)));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&backend, std::fs::Permissions::from_mode(0o700));
        }

        // Direct `lib/<leaf>` stops before touching `home/backend`.
        let lib_plugin = lib.join(leaf);
        std::fs::write(&lib_plugin, b"l").unwrap();
        let search = seek_plugin(None, &exe, &home);
        assert_eq!(search.found.as_ref().map(|f| (&f.0, &f.1)), Some((&lib_plugin, &EngineOrigin::SiblingLib)));
        assert_eq!(search.searched, vec![bin.join(leaf), lib_plugin.clone()]);

        // Direct `bin/<leaf>` stops immediately on the very first probe.
        let bin_plugin = bin.join(leaf);
        std::fs::write(&bin_plugin, b"b").unwrap();
        let search = seek_plugin(None, &exe, &home);
        assert_eq!(search.found.as_ref().map(|f| (&f.0, &f.1)), Some((&bin_plugin, &EngineOrigin::BesideBinary)));
        assert_eq!(search.searched, vec![bin_plugin]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn elf_needed_rejects_overflowing_pt_load_without_panicking() {
        let dir = scratch("elf-ovf");
        let path = dir.join("crafted.so");
        let mut img = vec![0u8; 512];
        // ELF64 little-endian header: phoff=64, phentsize=56, phnum=2
        img[0..4].copy_from_slice(b"\x7fELF");
        img[4] = 2;
        img[5] = 1;
        img[32..40].copy_from_slice(&64u64.to_le_bytes());
        img[54..56].copy_from_slice(&56u16.to_le_bytes());
        img[56..58].copy_from_slice(&2u16.to_le_bytes());
        // PHDR 0: PT_LOAD (1) with overflowing vaddr + filesz
        let p0 = 64;
        img[p0..p0 + 4].copy_from_slice(&1u32.to_le_bytes());
        img[p0 + 8..p0 + 16].copy_from_slice(&0u64.to_le_bytes());
        img[p0 + 16..p0 + 24].copy_from_slice(&(u64::MAX - 8).to_le_bytes());
        img[p0 + 32..p0 + 40].copy_from_slice(&64u64.to_le_bytes());
        // PHDR 1: PT_DYNAMIC (2) at offset 256, size 32
        let p1 = 64 + 56;
        img[p1..p1 + 4].copy_from_slice(&2u32.to_le_bytes());
        img[p1 + 8..p1 + 16].copy_from_slice(&256u64.to_le_bytes());
        img[p1 + 32..p1 + 40].copy_from_slice(&32u64.to_le_bytes());
        // Dynamic entry: DT_STRTAB (5) = u64::MAX - 4, then DT_NULL (0)
        img[256..264].copy_from_slice(&5u64.to_le_bytes());
        img[264..272].copy_from_slice(&(u64::MAX - 4).to_le_bytes());
        std::fs::write(&path, &img).unwrap();
        let mut f = File::open(&path).unwrap();
        assert_eq!(elf_needed_libraries(&mut f), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn driver_tag_scanner_handles_header_chunk_edges_and_eof() {
        // Mach-O header hit stops immediately on chunk 0.
        let mut s = DriverTagScanner::new();
        let mut header = vec![0u8; 4096];
        header[..4].copy_from_slice(&[0xcf, 0xfa, 0xed, 0xfe]);
        header[1930..1930 + 35].copy_from_slice(b"rustc_driver-9eec348edaee32e8.dylib");
        s.feed(&header);
        assert!(s.is_found());
        s.feed(b"rustc_driver-ffffffffffffffff.dylib");
        assert_eq!(s.finish().as_deref(), Some("rustc_driver-9eec348edaee32e8"));

        // Match split across tiny chunks and terminating right at EOF (no trailing byte).
        let payload = b"xxxrustc_driver-0123456789abcdef";
        for step in [1usize, 3, 7, 13, 64, 200] {
            let mut sc = DriverTagScanner::new();
            for piece in payload.chunks(step) {
                sc.feed(piece);
            }
            assert_eq!(sc.finish().as_deref(), Some("rustc_driver-0123456789abcdef"), "step={step}");
        }

        // Match spanning the 64 KB header fast-path edge.
        let mut buf = vec![0u8; HEADER_SCAN_BYTES - 10];
        buf.extend_from_slice(b"rustc_driver-abcdef0123456789.dylib\0");
        let mut cursor = std::io::Cursor::new(buf);
        assert_eq!(scan_for_driver_tag(&mut cursor).as_deref(), Some("rustc_driver-abcdef0123456789"));
    }

    #[test]
    fn pe_import_table_extracts_driver_tag_in_o1_seeks() {
        let dir = scratch("pe-imp");
        let path = dir.join("plugin.dll");
        let mut img = vec![0u8; 2048];
        // DOS header with e_lfanew = 0x80
        img[0..2].copy_from_slice(b"MZ");
        img[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        // PE signature + COFF header (1 section, opt_size = 240 for PE32+)
        img[0x80..0x84].copy_from_slice(b"PE\0\0");
        img[0x86..0x88].copy_from_slice(&1u16.to_le_bytes());
        img[0x94..0x96].copy_from_slice(&240u16.to_le_bytes());
        // PE32+ optional header at 0x98
        let opt = 0x98;
        img[opt..opt + 2].copy_from_slice(&0x20Bu16.to_le_bytes());
        img[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
        // DataDirectory[1] (Import): RVA 0x2000, size 60
        img[opt + 120..opt + 124].copy_from_slice(&0x2000u32.to_le_bytes());
        img[opt + 124..opt + 128].copy_from_slice(&60u32.to_le_bytes());
        // Section header 0 at opt + 240 = 0x188: VA 0x2000, RawSize 0x400, RawPtr 0x400
        let sec = opt + 240;
        img[sec..sec + 6].copy_from_slice(b".rdata");
        img[sec + 12..sec + 16].copy_from_slice(&0x2000u32.to_le_bytes());
        img[sec + 16..sec + 20].copy_from_slice(&0x400u32.to_le_bytes());
        img[sec + 20..sec + 24].copy_from_slice(&0x400u32.to_le_bytes());
        // Import descriptor 0: KERNEL32.dll (name RVA 0x2100)
        img[0x400 + 12..0x400 + 16].copy_from_slice(&0x2100u32.to_le_bytes());
        img[0x400 + 16..0x400 + 20].copy_from_slice(&0x2200u32.to_le_bytes());
        // Import descriptor 1: rustc_driver-b695d68a1764dd57.dll (name RVA 0x2120)
        img[0x414 + 12..0x414 + 16].copy_from_slice(&0x2120u32.to_le_bytes());
        img[0x414 + 16..0x414 + 20].copy_from_slice(&0x2210u32.to_le_bytes());
        // Strings at file offsets 0x500 and 0x520
        img[0x500..0x50D].copy_from_slice(b"KERNEL32.dll\0");
        img[0x520..0x542].copy_from_slice(b"rustc_driver-b695d68a1764dd57.dll\0");
        std::fs::write(&path, &img).unwrap();
        let mut f = File::open(&path).unwrap();
        assert_eq!(pe_driver_tag_from_open_file(&mut f).as_deref(), Some("rustc_driver-b695d68a1764dd57"));
        assert_eq!(driver_tag_of(&path).as_deref(), Some("rustc_driver-b695d68a1764dd57"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
