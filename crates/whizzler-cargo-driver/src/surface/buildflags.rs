//! Whizzler-only build flags (Appendix A §2), stripped before Cargo sees them.
//!
//! They are recognised anywhere before `--`; every other argument (including
//! non-UTF-8 ones) is forwarded unchanged, in order. `--` and everything after it
//! is forwarded untouched.

use std::ffi::OsString;

use super::values::{parse_backend, budget_from_text, BudgetFault, EXPECT_BACKEND, EXPECT_BUDGET};
use crate::envplan::names;
use crate::seams::{Backend, BuildFlags, CpuBudget, LinkerChoice};
use crate::voice::lines::{self, Said};

pub const FLAG_CODEGEN: &str = "--codegen";
pub const FLAG_MACROS: &str = "--macros";
pub const FLAG_LANDING_PADS: &str = "--landing-pads";
pub const FLAG_UNCACHED: &str = "--uncached";
pub const FLAG_ON_DEMAND: &str = "--on-demand";
pub const FLAG_CPU: &str = "--cpu";
pub const FLAG_LINKER: &str = "--linker";
pub const FLAG_NO_DEV_DYLIB: &str = "--no-dev-dylib";
pub const FLAG_JOBS_FRONTEND: &str = "--jobs-frontend";
pub const FLAG_EXPLAIN_MISSES: &str = "--explain-misses";
pub const FLAG_ALL_TESTS: &str = "--all-tests";
pub const FLAG_FAST_DEPS: &str = "--fast-deps";
pub const FLAG_FULL_THROTTLE: &str = "--full-throttle";

const EXPECT_LINKER: &str = "auto, ld64, wild, mold, lld or system";
const EXPECT_FRONTEND_JOBS: &str = "a positive number of frontend threads";

/// The words Cargo will see and the whizzler flags taken out of them.
pub fn strip_build_flags(args: &[OsString]) -> Result<(Vec<OsString>, BuildFlags), Said> {
    let mut kept = Vec::with_capacity(args.len());
    let mut flags = BuildFlags::default();
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--" {
            kept.extend(args[i..].iter().cloned());
            break;
        }
        let Some(text) = arg.to_str() else {
            kept.push(arg.clone());
            i += 1;
            continue;
        };
        let (name, inline) = match text.split_once('=') {
            Some((name, value)) if name.starts_with("--") => (name, Some(value)),
            _ => (text, None),
        };
        match name {
            FLAG_LANDING_PADS | FLAG_UNCACHED | FLAG_ON_DEMAND | FLAG_NO_DEV_DYLIB | FLAG_EXPLAIN_MISSES | FLAG_ALL_TESTS | FLAG_FAST_DEPS | FLAG_FULL_THROTTLE => {
                if let Some(value) = inline {
                    return Err(lines::bad_value(value, name, super::values::EXPECT_NO_VALUE));
                }
                match name {
                    FLAG_LANDING_PADS => flags.landing_pads = true,
                    FLAG_UNCACHED => flags.uncached = true,
                    FLAG_ON_DEMAND => flags.on_demand = true,
                    FLAG_NO_DEV_DYLIB => flags.no_dev_dylib = true,
                    FLAG_EXPLAIN_MISSES => flags.explain_misses = true,
                    FLAG_ALL_TESTS => flags.all_tests = true,
                    FLAG_FAST_DEPS => flags.fast_deps = true,
                    _ => flags.full_throttle = true,
                }
            }
            FLAG_CODEGEN | FLAG_MACROS | FLAG_CPU | FLAG_LINKER | FLAG_JOBS_FRONTEND => {
                let value = match inline {
                    Some(value) => value.to_string(),
                    None => {
                        let next = args.get(i + 1).and_then(|v| v.to_str()).filter(|v| !v.starts_with('-'));
                        let Some(next) = next else {
                            let placeholder = match name {
                                FLAG_CPU => "BUDGET",
                                FLAG_LINKER => "LINKER",
                                FLAG_JOBS_FRONTEND => "N",
                                _ => "BACKEND",
                            };
                            return Err(lines::flag_value_absent(name, placeholder));
                        };
                        i += 1;
                        next.to_string()
                    }
                };
                match name {
                    FLAG_CPU => flags.cpu = Some(budget_from(&value, FLAG_CPU)?),
                    FLAG_LINKER => {
                        flags.linker = Some(
                            LinkerChoice::parse(&value).ok_or_else(|| lines::bad_value(&value, name, EXPECT_LINKER))?,
                        );
                    }
                    FLAG_JOBS_FRONTEND => {
                        let parsed = value
                            .parse::<u32>()
                            .ok()
                            .filter(|n| *n > 0)
                            .ok_or_else(|| lines::bad_value(&value, name, EXPECT_FRONTEND_JOBS))?;
                        flags.jobs_frontend = Some(parsed);
                    }
                    FLAG_CODEGEN => {
                        flags.codegen = Some(match value.as_str() {
                            "whizzler-v2" => Backend::WhizzlerV2,
                            _ => parse_backend(&value).ok_or_else(|| lines::bad_value(&value, name, "whizzler, whizzler-v2 or llvm"))?,
                        })
                    }
                    _ => {
                        flags.macros = Some(parse_backend(&value).ok_or_else(|| lines::bad_value(&value, name, EXPECT_BACKEND))?)
                    }
                }
            }
            _ => kept.push(arg.clone()),
        }
        i += 1;
    }
    Ok((kept, flags))
}

/// A budget from `--cpu` or `WHIZZLER_CPU_BUDGET`; `source` names it in the message.
pub fn budget_from(value: &str, source: &str) -> Result<CpuBudget, Said> {
    budget_from_text(value).map_err(|fault| match fault {
        BudgetFault::Zero => lines::cpu_budget_zero(source),
        BudgetFault::Unknown => lines::bad_value(value, source, EXPECT_BUDGET),
    })
}

/// Checks `WHIZZLER_CPU_BUDGET` when no `--cpu` was given (Appendix A §6).
pub fn check_env_budget(flags: &BuildFlags, env_budget: Option<&str>) -> Result<(), Said> {
    match (flags.cpu, env_budget) {
        (None, Some(value)) => budget_from(value, names::CPU_BUDGET).map(|_| ()),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU32;

    fn words(parts: &[&str]) -> Vec<OsString> {
        parts.iter().copied().map(OsString::from).collect()
    }

    #[test]
    fn buildflags_are_stripped_anywhere_before_the_double_dash() {
        let (kept, flags) = strip_build_flags(&words(&[
            "--release",
            "--codegen",
            "llvm",
            "--bin",
            "app",
            "--macros=whizzler",
            "--landing-pads",
            "--uncached",
            "--on-demand",
            "--cpu=4",
            "--",
            "--codegen",
            "llvm",
        ]))
        .unwrap();
        assert_eq!(kept, words(&["--release", "--bin", "app", "--", "--codegen", "llvm"]));
        assert_eq!(flags.codegen, Some(Backend::Llvm));
        assert_eq!(flags.macros, Some(Backend::Whizzler));
        assert!(flags.landing_pads && flags.uncached && flags.on_demand);
        assert_eq!(flags.cpu, Some(CpuBudget::Cores(NonZeroU32::new(4).unwrap())));
    }

    #[test]
    fn buildflags_report_missing_bad_and_zero_values() {
        let err = strip_build_flags(&words(&["--codegen"])).unwrap_err();
        assert_eq!(err.text, "`--codegen` needs a value");
        let err = strip_build_flags(&words(&["--codegen", "gcc"])).unwrap_err();
        assert_eq!(err.text, "invalid value `gcc` for `--codegen`");
        assert_eq!(err.hint.as_deref(), Some("expected whizzler, whizzler-v2 or llvm"));
        let err = strip_build_flags(&words(&["--cpu", "0"])).unwrap_err();
        assert_eq!(err.text, "--cpu needs at least 1 core, got 0");
        let err = strip_build_flags(&words(&["--cpu=lots"])).unwrap_err();
        assert_eq!(err.hint.as_deref(), Some("expected adaptive, quiet, full or a number of cores"));
        let err = check_env_budget(&BuildFlags::default(), Some("0")).unwrap_err();
        assert_eq!(err.text, "WHIZZLER_CPU_BUDGET needs at least 1 core, got 0");
        let with_flag = BuildFlags { cpu: Some(CpuBudget::Full), ..BuildFlags::default() };
        assert!(check_env_budget(&with_flag, Some("0")).is_ok(), "the flag wins");
    }

    #[cfg(unix)]
    #[test]
    fn buildflags_forward_non_utf8_words_unchanged() {
        use std::os::unix::ffi::OsStringExt;
        let odd = OsString::from_vec(vec![b'-', b'-', 0xfe]);
        let (kept, _) = strip_build_flags(&[odd.clone(), OsString::from("--uncached")]).unwrap();
        assert_eq!(kept, vec![odd]);
    }

    #[test]
    fn buildflags_parse_linker_dev_dylib_jobs_frontend_and_explain_misses() {
        let (kept, flags) = strip_build_flags(&words(&[
            "--linker=mold",
            "--no-dev-dylib",
            "--jobs-frontend",
            "3",
            "--explain-misses",
            "--release",
        ]))
        .unwrap();
        assert_eq!(kept, words(&["--release"]));
        assert_eq!(flags.linker, Some(LinkerChoice::Mold));
        assert!(flags.no_dev_dylib);
        assert_eq!(flags.jobs_frontend, Some(3));
        assert!(flags.explain_misses);

        let bad_linker = strip_build_flags(&words(&["--linker", "gold"])).unwrap_err();
        assert!(bad_linker.text.contains("--linker"), "{bad_linker:?}");
        let zero_fe = strip_build_flags(&words(&["--jobs-frontend", "0"])).unwrap_err();
        assert!(zero_fe.text.contains("--jobs-frontend"), "{zero_fe:?}");
    }

    #[test]
    fn buildflags_strip_fast_deps_and_full_throttle_and_reject_inline_value() {
        let (kept, flags) = strip_build_flags(&words(&["--fast-deps", "--full-throttle", "--lib", "--", "--fast-deps", "--full-throttle"])).unwrap();
        assert_eq!(kept, words(&["--lib", "--", "--fast-deps", "--full-throttle"]));
        assert!(flags.fast_deps);
        assert!(flags.full_throttle);

        let (kept_default, default_flags) = strip_build_flags(&words(&["--lib"])).unwrap();
        assert_eq!(kept_default, words(&["--lib"]));
        assert!(!default_flags.fast_deps);
        assert!(!default_flags.full_throttle);

        let err = strip_build_flags(&words(&["--fast-deps=1"])).unwrap_err();
        assert!(err.text.contains("--fast-deps"), "{err:?}");
        let err_ft = strip_build_flags(&words(&["--full-throttle=1"])).unwrap_err();
        assert!(err_ft.text.contains("--full-throttle"), "{err_ft:?}");
    }
}
