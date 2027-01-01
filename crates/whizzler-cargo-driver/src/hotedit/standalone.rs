//! Publish a complete dev rlib for an isolated change to a concrete function.
//! Only the compiler can accept the delta. The extra source check protects the
//! metadata in the archive, and the object check protects intra-object callers.
mod elf;
mod macho;

use super::{
    CompileAsk, ConductorEnv, Recipe, ShapedRequest, analysis, artifact_stamp, drop_incremental,
    forget_baseline, image, listing_bridge, live_dispatch_active, names, recipe_path,
    shape_request, sidecar, tracked_unit,
};
use crate::rustcwrap::wzid::{self, FileStamp};
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const SOURCES: &str = "whizzler-source-pack";
const LIMIT: u64 = 32 * 1024 * 1024;

fn sources(recipe: &Recipe) -> impl Iterator<Item = (&PathBuf, &super::recipe::SourceStamp)> {
    recipe.base_stamps.iter().filter(|(p, _)| {
        p.extension().is_some_and(|v| v == "rs")
            && recipe
                .pkg_home
                .as_ref()
                .is_some_and(|dir| p.starts_with(dir))
    })
}

/// Keep the original module text locally. The recipe already contains each
/// length and SHA-256 in sorted path order. Never accept bytes on position alone.
pub(super) fn capture(recipe: &Recipe, env: &ConductorEnv) {
    if recipe.exe
        || env.get("CARGO_PRIMARY_PACKAGE").is_none()
        || !recipe
            .argv
            .iter()
            .any(|arg| arg == "-Zmetadata-crate-hash=no")
    {
        return;
    }
    let dest = sidecar(&recipe.rlib, SOURCES);
    let _ = fs::remove_file(&dest);
    let rmeta = recipe.rlib.with_extension("rmeta");
    if wzid::read_iface_sidecar(&rmeta).is_none() {
        return;
    }
    let iface_src = wzid::iface_sidecar_path(&rmeta);
    let iface_dst = sidecar(&recipe.rlib, "whizzler-base-iface");
    let _ = fs::copy(&iface_src, &iface_dst);
    let mut bytes = Vec::new();
    for (p, stamp) in sources(recipe) {
        if stamp.len > LIMIT.saturating_sub(bytes.len() as u64) {
            return;
        }
        let Ok(mut f) = fs::File::open(p) else { return };
        if f.by_ref().take(stamp.len + 1).read_to_end(&mut bytes).ok() != Some(stamp.len as usize) {
            return;
        }
    }
    let _ = whizzler_depot::swap_in_owner_note(&dest, &bytes);
}

fn original(recipe: &Recipe, path: &Path) -> Option<String> {
    let mut offset = 0u64;
    for (p, stamp) in sources(recipe) {
        if offset.checked_add(stamp.len)? > LIMIT {
            return None;
        }
        if p == path {
            let mut input = fs::File::open(sidecar(&recipe.rlib, SOURCES)).ok()?;
            input.seek(SeekFrom::Start(offset)).ok()?;
            let mut bytes = vec![0; stamp.len as usize];
            input.read_exact(&mut bytes).ok()?;
            if whizzler_depot::hash_of_bytes(&bytes).digest() != stamp.content_hash? {
                return None;
            }
            return String::from_utf8(bytes).ok();
        }
        offset += stamp.len;
    }
    None
}

enum ArchiveFormat {
    MachO,
    Elf,
}

fn archive_format_for_host(host: &str) -> Option<ArchiveFormat> {
    match host {
        "aarch64-apple-darwin" => Some(ArchiveFormat::MachO),
        "x86_64-unknown-linux-gnu"
        | "aarch64-unknown-linux-gnu"
        | "x86_64-unknown-linux-musl"
        | "aarch64-unknown-linux-musl" => Some(ArchiveFormat::Elf),
        _ => None,
    }
}

pub(crate) struct Candidate {
    format: ArchiveFormat,
    recipe: Recipe,
    changed: PathBuf,
    source: FileStamp,
    base: FileStamp,
}

pub(crate) fn shape(ask: &CompileAsk<'_>) -> (ShapedRequest, Option<Candidate>) {
    if let Some((shaped, candidate)) = prepare(ask) {
        return (shaped, Some(candidate));
    }
    (shape_request(ask), None)
}

fn prepare(ask: &CompileAsk<'_>) -> Option<(ShapedRequest, Candidate)> {
    let format = archive_format_for_host(ask.env.text(names::TC_HOST)?)?;
    if ask.env.get("CARGO_PRIMARY_PACKAGE").is_none()
        || !ask.changed_files.is_empty()
        || !ask.prune_untouched
        || matches!(ask.env.text(names::DELTA), Some("0" | "refresh"))
        || live_dispatch_active(ask.env)
    {
        return None;
    }
    let unit = tracked_unit(ask.args, ask.cwd, ask.env)?;
    let rlib = &unit.artifact;
    // When Cargo removes the output, the daemon validates the private copy
    // against the ABI's original BLAKE3. No previous publication is a base.
    if unit.exe
        || !unit.line.incremental()
        || !unit.line.only_rlib()
        || unit.line.test_harness
        || unit.line.has_response_file
        || unit.line.out_file.is_some()
        || unit.line.wants_whole_lto()
        || unit.line.pulls_native_static()
        || [
            "save-temps",
            "instrument-coverage",
            "profile-generate",
            "profile-use",
            "prefer-dynamic",
        ]
        .iter()
        .any(|name| unit.line.has_knob(name))
        || [
            "always-encode-mir",
            "inline-mir",
            "mir-opt-level",
            "sanitizer",
            "self-profile",
            "dump-mir",
            "time-passes",
        ]
        .iter()
        .any(|name| unit.line.has_unstable(name))
        || rlib.try_exists().ok()?
        || unit.line.emits.len() != 3
        || !["dep-info", "metadata", "link"]
            .iter()
            .all(|kind| unit.line.emits.iter().any(|e| e == kind))
        || ![
            "cross-crate-inline-threshold=never",
            "metadata-crate-hash=no",
        ]
        .iter()
        .all(|expected| {
            let key = expected.split_once('=').unwrap().0;
            unit.line
                .unstable
                .iter()
                .rev()
                .find(|arg| arg.split('=').next() == Some(key))
                .is_some_and(|arg| arg == expected)
        })
        || !sidecar(rlib, SOURCES).is_file()
    {
        return None;
    }
    let recipe = Recipe::read(&recipe_path(rlib))?;
    if recipe.rustc != ask.rustc
        || recipe.cwd != ask.cwd
        || recipe.rlib != *rlib
        || recipe.setup_print.is_empty()
        || ask.env.text(names::SETUP_PRINT_ID) != Some(recipe.setup_print.as_str())
        || recipe.engine_id().as_deref() != Some(ask.engine_id)
        || recipe.plugin().as_deref() != Some(ask.plugin)
        || recipe.depinfo != unit.line.depinfo_path().map(|p| ask.cwd.join(p))
        || recipe.metadata_copy.is_none()
        || normalized(&recipe.argv) != normalized(ask.args)
    {
        return None;
    }
    let mut shaped = ShapedRequest {
        args: ask.args.to_vec(),
        env: ask.env.clone(),
        delta_rlib: Some(rlib.clone()),
        rlib_changes: None,
    };
    shaped.rlib_changes = listing_bridge::check_rlib_inputs(&unit, &shaped).ok()?;
    let changes = listing_bridge::rlib_changed_files_for_prune(ask, &shaped);
    let [path] = changes.as_slice() else {
        return None;
    };
    let source = FileStamp::at(path).ok()?;
    if !analysis::isolated_literal(&original(&recipe, path)?, &fs::read_to_string(path).ok()?) {
        return None;
    }
    let base = FileStamp::at(&sidecar(rlib, "whizzler-base-rlib")).ok()?;
    // A failed or empty delta must never consume a pair from a prior build.
    image::drop_delta(rlib);
    let pair = image::delta_sidecars(rlib);
    if pair.object.try_exists().ok()? || pair.roots.try_exists().ok()? {
        return None;
    }
    Some((
        shaped,
        Candidate {
            format,
            recipe,
            changed: path.clone(),
            source,
            base,
        },
    ))
}

fn normalized(args: &[String]) -> Vec<String> {
    drop_incremental(args)
        .into_iter()
        .filter(|s| !s.starts_with("-Zthreads="))
        .collect()
}

impl Candidate {
    pub(crate) fn publish(self) -> bool {
        let rlib = &self.recipe.rlib;
        let twin = whizzler_depot::scratch_twin(rlib);
        let result = self.stage(&twin);
        image::drop_delta(rlib);
        if result.is_some() && fs::rename(&twin, rlib).is_ok() {
            return true;
        }
        let _ = fs::remove_file(twin);
        forget_baseline(rlib, false);
        false
    }

    fn stage(&self, twin: &Path) -> Option<()> {
        let rlib = &self.recipe.rlib;
        let base = sidecar(rlib, "whizzler-base-rlib");
        let rmeta = rlib.with_extension("rmeta");
        let meta_copy = sidecar(rlib, "whizzler-base-rmeta");
        let (original_stamp, copy_stamp) = self.recipe.metadata_copy.as_ref()?;
        let pair = image::delta_sidecars(rlib);
        let delta = fs::read(pair.object).ok()?;
        let roots = fs::read_to_string(pair.roots).ok()?;
        let mut lines = roots.lines();
        if lines.next()?.strip_prefix("# wz-obj-blake3=")? != blake3::hash(&delta).to_hex().as_str()
        {
            return None;
        }
        let root = lines.next()?;
        if lines.next().is_some() || !root.starts_with("_R") {
            return None;
        }
        whizzler_depot::duplicate_into(&base, twin).ok()?;
        if FileStamp::at(&base).ok()? != self.base
            || artifact_stamp(&sidecar(rlib, "whizzler-abi")) != self.recipe.abi_stamp
        {
            return None;
        }
        match self.format {
            ArchiveFormat::MachO => macho::replace(twin, &format!("_{root}"), &delta)?,
            ArchiveFormat::Elf => elf::replace(twin, root, &delta)?,
        };
        if FileStamp::at(&self.changed).ok()? != self.source
            || artifact_stamp(&meta_copy) != *copy_stamp
        {
            return None;
        }
        if image::rlib_identity(&rmeta) != *original_stamp {
            image::publish_copy(&meta_copy, &rmeta).ok()?;
            image::note_restored(&rmeta, original_stamp);
        }
        let iface_copy = sidecar(rlib, "whizzler-base-iface");
        if iface_copy.is_file() {
            let _ = fs::copy(&iface_copy, wzid::iface_sidecar_path(&rmeta));
        }
        // A pruned compiler invocation may not have visited every dependency.
        // Restore the complete input list only after matching it to the recipe.
        let depinfo = self.recipe.depinfo.as_ref()?;
        let text = fs::read_to_string(sidecar(rlib, "whizzler-base-d")).ok()?;
        let (inputs, env) = super::read_depinfo(&text);
        let paths: std::collections::BTreeSet<_> =
            inputs.iter().map(|p| self.recipe.cwd.join(p)).collect();
        if env != self.recipe.env_deps || !paths.iter().eq(self.recipe.base_stamps.keys()) {
            return None;
        }
        whizzler_depot::swap_in_owner_note(depinfo, text.as_bytes()).ok()?;
        Some(())
    }
}
