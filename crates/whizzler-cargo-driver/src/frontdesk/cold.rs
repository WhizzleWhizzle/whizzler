//! Overlap compiler identification with dev build setup. Never synthesize a compiler ID or defer its
//! verification until after cache access. The parent consumes the exact same
//! fingerprint at the same point as usual, even if the worker could not start.
use super::{Backend, BuildErrand, BuildFlags, ConductorEnv, Ctx, RunCode, profile_of};

pub(super) fn eligible(flags: &BuildFlags, sub: &str, profile: &str) -> bool {
    sub == "build"
        && profile == "dev"
        && !flags.on_demand
        && flags.codegen != Some(Backend::Llvm)
}

pub(super) fn drive(errand: BuildErrand<'_>, ctx: &Ctx, env: ConductorEnv) -> RunCode {
    if !eligible(
        errand.flags,
        &errand.subcommand,
        &profile_of(&errand.subcommand, &errand.words),
    ) {
        return errand.carry_out(ctx, env, None);
    }
    // Engine inspection and layout discovery need no toolchain content hash.
    // Scope the read to this command even on early plugin or layout errors.
    std::thread::scope(|scope| {
        let pick = errand.pick.clone();
        let home = &ctx.home;
        let fingerprint = std::thread::Builder::new()
            .name("compiler-id".into())
            .spawn_scoped(scope, move || pick.tc_print_for_cold(home))
            .ok();
        errand.carry_out(ctx, env, fingerprint)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_dev_build_uses_cold_defaults() {
        let mut flags = BuildFlags::default();
        assert!(eligible(&flags, "build", "dev"));
        for sub in ["check", "test", "run", "bench", "rustc", "install"] {
            assert!(!eligible(&flags, sub, "dev"));
        }
        for profile in ["release", "test", "bench", "custom"] {
            assert!(!eligible(&flags, "build", profile));
        }
        flags.codegen = Some(Backend::Llvm);
        assert!(!eligible(&flags, "build", "dev"));
        flags.codegen = None;
        flags.on_demand = true;
        assert!(!eligible(&flags, "build", "dev"));
    }
}
