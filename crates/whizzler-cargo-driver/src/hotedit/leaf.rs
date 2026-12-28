//! The x86-64 leaf path (§3.10): on x86-64 macOS there is no patch-linker,
//! so the last full link of the one executable is kept as `<leaf>.x64base` (with a
//! stamp and content digest beside it) and relocation-free leaf functions are
//! replaced in a private copy of it. Anything the leaf patcher cannot do falls back.

use std::path::{Path, PathBuf};

use wz_runtime::conductor::driver_contract::delta_dir_for;

use crate::pool::berth::artifact_stamp;
use crate::rustcwrap::invocation::RustcLine;
use crate::seams::UnitFacts;
use crate::splice::image::{SpliceTicket, GraftVerdict, fast_bin_path};

/// Extension of the kept snapshot of an executable.
pub const SNAPSHOT_EXT: &str = "x64base";

/// Hosts whose fast edit takes the leaf path.
pub fn leaf_host() -> bool {
    cfg!(all(target_arch = "x86_64", target_os = "macos"))
}

/// `<delta dir>/<leaf>.x64base`.
pub fn snapshot_of(exe: &Path) -> PathBuf {
    let leaf = exe.file_name().map(|l| l.to_string_lossy().into_owned()).unwrap_or_default();
    delta_dir_for(exe).join(format!("{leaf}.{SNAPSHOT_EXT}"))
}

/// `<snapshot>.stamp`: the snapshot's file stamp and content digest.
fn seal_of(snapshot: &Path) -> PathBuf {
    let mut name = snapshot.as_os_str().to_owned();
    name.push(".stamp");
    PathBuf::from(name)
}

fn digest_of(path: &Path) -> Option<String> {
    whizzler_depot::digest_file(path).ok().map(|(key, _)| key.to_string())
}

/// Removes the snapshot and record of an executable.
pub fn forget_snapshot(exe: &Path) {
    let snapshot = snapshot_of(exe);
    let _ = std::fs::remove_file(seal_of(&snapshot));
    let _ = std::fs::remove_file(&snapshot);
    let _ = std::fs::remove_file(fast_bin_path(exe));
}

/// Keeps a pristine copy of a freshly linked executable and records what it links.
pub fn keep_snapshot(exe: &Path, line: &RustcLine, facts: &UnitFacts<'_>) {
    if keep_snapshot_inner(exe, line, facts).is_none() {
        forget_snapshot(exe);
    }
}

fn keep_snapshot_inner(exe: &Path, line: &RustcLine, facts: &UnitFacts<'_>) -> Option<()> {
    let snapshot = snapshot_of(exe);
    whizzler_depot::mint_owner_dirs(snapshot.parent()?).ok()?;
    let twin = whizzler_depot::scratch_twin(&snapshot);
    if whizzler_depot::duplicate_into(exe, &twin).is_err() {
        let _ = std::fs::remove_file(&twin);
        return None;
    }
    let digest = digest_of(&twin);
    let renamed = digest.is_some() && std::fs::rename(&twin, &snapshot).is_ok();
    if !renamed {
        let _ = std::fs::remove_file(&twin);
        return None;
    }
    let seal = format!("{}\n{}\n", artifact_stamp(&snapshot), digest?);
    whizzler_depot::swap_in_owner_note(&seal_of(&snapshot), seal.as_bytes()).ok()?;
    let shelf = crate::splice::image::shelf_of(exe);
    let rlibs = line
        .externs
        .iter()
        .filter_map(|(_, p)| p.as_ref())
        .map(|p| facts.cwd.join(p))
        .filter(|p| p.starts_with(&shelf) && p.extension().is_some_and(|e| e == "rlib"))
        .collect();
    let target = if line.test_harness {
        let name = facts
            .env
            .text("CARGO_BIN_NAME")
            .or_else(|| facts.env.text(crate::envplan::names::CARGO_CRATE_NAME))
            .filter(|n| !n.is_empty())
            .map(str::to_string)
            .or_else(|| (!facts.crate_name.is_empty()).then(|| facts.crate_name.to_string()))
            .or_else(|| exe.file_stem().map(|s| s.to_string_lossy().into_owned()));
        name.map(|n| format!("{}{n}", crate::hotedit::HARNESS_TARGET_PREFIX))
    } else {
        facts.env.text("CARGO_BIN_NAME").filter(|n| !n.is_empty()).map(str::to_string)
    };
    SpliceTicket {
        output: exe.to_path_buf(),
        rlibs,
        prev_bin: snapshot,
        prep_bin: None,
        target,
        setup: facts.setup_print.to_string(),
        stamp: artifact_stamp(exe),
    }
    .write()
    .ok()
}

/// The recorded executables of a delta directory that have a leaf snapshot.
pub fn recorded_bins(delta_dir: &Path) -> Vec<SpliceTicket> {
    SpliceTicket::read_all(delta_dir).into_iter().filter(|b| b.prev_bin.extension().is_some_and(|e| e == SNAPSHOT_EXT)).collect()
}

/// The published executable is the one recorded, and the snapshot is byte-for-byte
/// the one kept (a damaged snapshot must never be copied out, even unpatched).
pub fn snapshot_is_intact(bin: &SpliceTicket) -> bool {
    if artifact_stamp(&bin.output) != bin.stamp {
        return false;
    }
    let Ok(seal) = std::fs::read_to_string(seal_of(&bin.prev_bin)) else { return false };
    let mut parts = seal.lines();
    let (Some(stamp), Some(digest)) = (parts.next(), parts.next()) else { return false };
    stamp == artifact_stamp(&bin.prev_bin) && digest_of(&bin.prev_bin).as_deref() == Some(digest)
}

/// Rewrites the record after a patch was published.
pub fn rewrite_record(bin: &SpliceTicket) {
    let _ = bin.write();
}

/// Patches a private copy of the snapshot with every pending delta.
pub fn graft_leaf(bin: &SpliceTicket, objects: &[PathBuf], roots: &[String]) -> GraftVerdict {
    let twin = whizzler_depot::scratch_twin(&bin.output);
    if let Err(e) = whizzler_depot::duplicate_into(&bin.prev_bin, &twin) {
        let _ = std::fs::remove_file(&twin);
        return GraftVerdict::Refused(format!("cannot copy the snapshot ({e})"));
    }
    if objects.is_empty() {
        return GraftVerdict::Patched { image: twin, roots: 0 };
    }
    match patch_twin(&twin, objects, roots) {
        Ok(()) => GraftVerdict::Patched { image: twin, roots: roots.len() },
        Err(why) => {
            let _ = std::fs::remove_file(&twin);
            GraftVerdict::Refused(why)
        }
    }
}

#[cfg(unix)]
fn patch_twin(twin: &Path, objects: &[PathBuf], roots: &[String]) -> Result<(), String> {
    use wz_patcher::{x86_64_leaf_functions::patch_clone, PatchOutcome};
    let root_refs = Vec::from_iter(roots.iter().map(String::as_str));
    let object_refs = Vec::from_iter(objects.iter().map(PathBuf::as_path));
    match patch_clone(twin, &object_refs, &root_refs).map_err(|e| e.to_string())? {
        PatchOutcome::Fallback(why) => Err(why),
        PatchOutcome::Patched(_) => Ok(()),
    }
}

/// Leaf patching edits the image in place through Unix file APIs only.
#[cfg(not(unix))]
fn patch_twin(_: &Path, _: &[PathBuf], _: &[String]) -> Result<(), String> {
    Err(String::from("leaf patching needs a Unix host"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_sits_in_the_delta_dir_with_its_own_extension() {
        let exe = Path::new("/w/target/debug/deps/app-1a2b");
        assert_eq!(snapshot_of(exe), PathBuf::from("/w/target/debug/.whizzler-delta/app-1a2b.x64base"));
        assert_eq!(seal_of(&snapshot_of(exe)), PathBuf::from("/w/target/debug/.whizzler-delta/app-1a2b.x64base.stamp"));
    }

    #[test]
    fn damaged_snapshot_is_not_intact() {
        let dir = std::env::temp_dir().join(format!("wz-leaf-{}", std::process::id()));
        let shelf = dir.join("debug");
        std::fs::create_dir_all(shelf.join("deps")).unwrap();
        let exe = shelf.join("deps/app-1");
        std::fs::write(&exe, b"linked").unwrap();
        let snapshot = snapshot_of(&exe);
        std::fs::create_dir_all(snapshot.parent().unwrap()).unwrap();
        std::fs::write(&snapshot, b"linked").unwrap();
        let seal = format!("{}\n{}\n", artifact_stamp(&snapshot), digest_of(&snapshot).unwrap());
        std::fs::write(seal_of(&snapshot), seal).unwrap();
        let bin = SpliceTicket {
            output: exe.clone(),
            rlibs: vec![],
            prev_bin: snapshot.clone(),
            prep_bin: None,
            target: Some("app".into()),
            setup: String::new(),
            stamp: artifact_stamp(&exe),
        };
        assert!(snapshot_is_intact(&bin));
        std::fs::write(&snapshot, b"invalid executable").unwrap();
        assert!(!snapshot_is_intact(&bin));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
