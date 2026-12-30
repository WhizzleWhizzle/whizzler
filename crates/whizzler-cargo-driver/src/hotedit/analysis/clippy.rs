//! Dirty-crate `whizzler clippy` fast path: invokes external `clippy-driver` ONLY for
//! the dirty crate's target(s) using recorded rustc/clippy args, skipping Cargo and all
//! downstream crates. Fails closed if `clippy-driver` is missing, any `--extern` is
//! stale, or dep-info inputs/env-deps shift.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use crate::rustcwrap::{depinfo, invocation::read_rustc_line};
use crate::seams::BuildPlan;
use crate::toolfacts::cargo_layout::canonical_clean;

use super::daemon::{AnalysisDiagSink, CheckOutcome, RecordedUnit};
use super::{Scratch, queries, tool_bin_name};

/// Rewrites `--out-dir` to `temp` and (if present) `-C incremental=` to `private_inc`.
fn rewrite_out_dir_and_incremental(
    args: &[String],
    temp: &Path,
    private_inc: &Path,
) -> Option<(Vec<String>, Option<PathBuf>)> {
    let temp_str = temp.to_str()?;
    let inc_str = private_inc.to_str()?;
    let mut out = args.to_vec();
    let mut replaced_out = false;
    let mut old_inc: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < out.len() {
        if out[i] == "--out-dir" {
            *out.get_mut(i + 1)? = temp_str.to_owned();
            replaced_out = true;
            i += 2;
            continue;
        }
        if out[i].starts_with("--out-dir=") {
            out[i] = format!("--out-dir={temp_str}");
            replaced_out = true;
            i += 1;
            continue;
        }
        if out[i] == "-C"
            && let Some(next) = out.get_mut(i + 1)
            && let Some(orig) = next.strip_prefix("incremental=")
        {
            old_inc = Some(PathBuf::from(orig));
            *next = format!("incremental={inc_str}");
            i += 2;
            continue;
        }
        if let Some(orig) = out[i].strip_prefix("-Cincremental=") {
            old_inc = Some(PathBuf::from(orig));
            out[i] = format!("-Cincremental={inc_str}");
        }
        i += 1;
    }
    replaced_out.then_some((out, old_inc))
}

/// Runs external `clippy-driver` on a single dirty target unit into a disposable scratch
/// directory without mutating Cargo's fingerprints, `.rmeta`, or incremental cache.
pub(super) fn run_dirty_clippy(
    plan: &BuildPlan,
    analysis_dir: &Path,
    rmeta: &Path,
    unit_key: &str,
    extra_env: &[(String, String)],
    tree_top: &Path,
    seed_trace: &mut bool,
) -> CheckOutcome {
    if plan.subcommand != "clippy" {
        return CheckOutcome::Fallback("not a clippy invocation".to_owned());
    }
    let clippy_bin = plan.rustc.with_file_name(tool_bin_name("clippy-driver"));
    if !clippy_bin.is_file() {
        return CheckOutcome::Fallback("clippy-driver binary missing".to_owned());
    }
    let Some(unit) = RecordedUnit::load(rmeta) else {
        return CheckOutcome::Fallback("missing or unreadable .wz-analysis record".to_owned());
    };
    if unit.tools.as_slice() != [clippy_bin, plan.rustc.clone()] {
        return CheckOutcome::Fallback("recorded clippy tools mismatch".to_owned());
    }
    if canonical_clean(&unit.cwd) != canonical_clean(&plan.ctx_cwd) {
        return CheckOutcome::Fallback("unit cwd mismatch".to_owned());
    }
    let Ok((digest, _)) = whizzler_depot::digest_file(rmeta) else {
        return CheckOutcome::Fallback("baseline .rmeta missing".to_owned());
    };
    if digest.as_str() != unit.meta_sha {
        return CheckOutcome::Fallback("baseline .rmeta digest changed".to_owned());
    }
    if !unit.externs_intact() {
        return CheckOutcome::Fallback("extern .rmeta dependency missing or stale".to_owned());
    }
    if !plan.nightly_ok && unit.has_unstable_z_flag() {
        return CheckOutcome::Fallback("unstable -Z flag disallowed on stable clippy".to_owned());
    }
    let Some(orig_line) = read_rustc_line(unit.args.clone()) else {
        return CheckOutcome::Fallback("unparseable recorded clippy args".to_owned());
    };
    let Some(old_dep_path) = orig_line.depinfo_path() else {
        return CheckOutcome::Fallback("recorded clippy args lack dep-info".to_owned());
    };
    let old_dep_abs = if old_dep_path.is_absolute() {
        old_dep_path
    } else {
        plan.ctx_cwd.join(old_dep_path)
    };
    let Ok(old_dep) = fs::read_to_string(&old_dep_abs) else {
        return CheckOutcome::Fallback("baseline dep-info unreadable".to_owned());
    };
    let Some(env) = unit.build_env(plan, extra_env) else {
        return CheckOutcome::Fallback("environment incompatible with stable clippy".to_owned());
    };

    let temp = analysis_dir.join(crate::session::mint_token_hex());
    if fs::create_dir_all(&temp).is_err() {
        return CheckOutcome::Fallback("cannot create scratch directory".to_owned());
    }
    let _guard = Scratch(temp.clone());
    let Some(stem) = rmeta.file_stem() else {
        return CheckOutcome::Fallback("invalid rmeta path".to_owned());
    };
    let private_inc = analysis_dir.join("queries").join(stem);
    let Some((adjusted_args, old_inc)) =
        rewrite_out_dir_and_incremental(&unit.args, &temp, &private_inc)
    else {
        return CheckOutcome::Fallback("cannot rewrite clippy --out-dir".to_owned());
    };
    let Some(adjusted_line) = read_rustc_line(adjusted_args.clone()) else {
        return CheckOutcome::Fallback("adjusted clippy args invalid".to_owned());
    };

    // Opportunistically seed private compiler queries from Cargo's incremental session
    // without mutating or locking Cargo's own incremental files.
    if !private_inc.exists()
        && let (Some(root), Some(name)) = (old_inc.as_deref(), orig_line.crate_name.as_deref())
        && canonical_clean(root) == canonical_clean(&plan.shelf.join("incremental"))
        && queries::seed(root, name, rmeta, &temp, &private_inc).is_some()
    {
        *seed_trace = true;
    }

    let started = Instant::now();
    let mut cmd = Command::new(&unit.tools[0]);
    env.apply(&mut cmd);
    cmd.args(&unit.tools[1..])
        .args(&adjusted_args)
        .args(&unit.flags)
        .current_dir(&plan.ctx_cwd);
    let Ok(out) = cmd.output() else {
        return CheckOutcome::Fallback("failed to spawn clippy-driver".to_owned());
    };
    let compile_ms = started.elapsed().as_secs_f64() * 1000.0;
    if !out.stdout.is_empty() {
        return CheckOutcome::Fallback("unexpected clippy-driver stdout".to_owned());
    }

    let mut sink = AnalysisDiagSink::new(unit_key.to_owned(), tree_top.to_path_buf());
    sink.feed_bytes(&out.stderr);

    if out.status.success() {
        let Some(fresh_dep_path) = adjusted_line.depinfo_path() else {
            return CheckOutcome::Fallback("adjusted clippy dep-info missing".to_owned());
        };
        let fresh_dep_abs = if fresh_dep_path.is_absolute() {
            fresh_dep_path
        } else {
            plan.ctx_cwd.join(fresh_dep_path)
        };
        let Ok(fresh) = fs::read_to_string(&fresh_dep_abs) else {
            return CheckOutcome::Fallback("fresh clippy dep-info unreadable".to_owned());
        };
        let old_info = depinfo::read_depinfo(&old_dep);
        let settled = depinfo::unremap_workspace(&depinfo::add_env_deps(&fresh, &unit.extra), Some(tree_top));
        let new_info = depinfo::read_depinfo(&settled);
        if old_info.inputs != new_info.inputs || old_info.env_deps != new_info.env_deps {
            return CheckOutcome::Fallback("clippy dep-info inputs or env-deps changed".to_owned());
        }
        CheckOutcome::Passed {
            warnings: sink.warnings,
            compile_ms,
        }
    } else if sink.rendered_all.is_empty() {
        CheckOutcome::Fallback("clippy-driver exited non-zero without diagnostics".to_owned())
    } else {
        CheckOutcome::Failed {
            exit_code: out.status.code().unwrap_or(1).max(1),
            rendered: sink.rendered_all,
            compile_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_out_dir_and_incremental_in_both_spellings() {
        let args: Vec<String> = [
            "--crate-name", "core", "src/lib.rs", "--out-dir", "/ws/target/deps",
            "-C", "incremental=/ws/target/incremental",
        ]
        .map(String::from)
        .to_vec();
        let (rewritten, old_inc) =
            rewrite_out_dir_and_incremental(&args, Path::new("/tmp/s"), Path::new("/tmp/q")).unwrap();
        assert_eq!(old_inc, Some(PathBuf::from("/ws/target/incremental")));
        assert_eq!(rewritten[4], "/tmp/s");
        assert_eq!(rewritten[6], "incremental=/tmp/q");
    }
}
