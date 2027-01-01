//! Overlap cold-start hashing and probes with dev build setup and Cargo startup.
//! Never synthesize a compiler ID or defer its verification until after cache access:
//! when Cargo launches before `compiler-id` completes, `rustcwrap` waits on an atomic
//! session file written as soon as the real SHA-256 finishes (typically before Cargo
//! invokes its first `rustc` unit).
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread::ScopedJoinHandle;

use crate::envplan::names;
use crate::seams::LinkerChoice;

use super::{Backend, BuildErrand, BuildFlags, ConductorEnv, Ctx, RunCode, profile_of, targets_of};

enum TcFpState {
    Pending { target: Option<PathBuf> },
    Ready(String),
}

/// Scoped background preparation handles for cold dev builds.
pub(super) struct ColdPrep<'scope> {
    state: Arc<Mutex<TcFpState>>,
    fingerprint: Option<ScopedJoinHandle<'scope, String>>,
    attached: bool,
}

impl<'scope> ColdPrep<'scope> {
    /// Sets `TC_FINGERPRINT` immediately when the background thread already completed
    /// (warm-home disk memo hit); leaves `attached = false` when still hashing.
    pub(super) fn try_set_ready_identity(&mut self, env: &mut ConductorEnv) {
        let ready = match self.state.lock() {
            Ok(guard) => match &*guard {
                TcFpState::Ready(id) => Some(id.clone()),
                TcFpState::Pending { .. } => None,
            },
            Err(_) => None,
        };
        if let Some(id) = ready {
            env.set(names::TC_FINGERPRINT, id);
            self.attached = true;
        }
    }

    /// Hands the compiler fingerprint to Cargo: directly via `TC_FINGERPRINT` if ready,
    /// or via an atomic session file `TC_FINGERPRINT_FILE` when still hashing in parallel
    /// with Cargo's startup. Falls back to synchronous join if no session path exists.
    pub(super) fn attach_for_cargo(
        &mut self,
        env: &mut ConductorEnv,
        session_file: Option<&Path>,
        fallback: impl FnOnce() -> String,
    ) {
        if self.attached {
            return;
        }
        if let Some(path) = session_file
            && self.fingerprint.is_some()
        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            match &mut *guard {
                TcFpState::Ready(id) => {
                    env.set(names::TC_FINGERPRINT, id.as_str());
                    self.attached = true;
                    return;
                }
                TcFpState::Pending { target } => {
                    *target = Some(path.to_path_buf());
                    env.set(names::TC_FINGERPRINT_FILE, path);
                    self.attached = true;
                    return;
                }
            }
        }
        self.finish_into_env(env, fallback);
    }

    /// Ensures `TC_FINGERPRINT` is populated in `env` and clears any session-file handoff
    /// before post-build hooks or detached helpers run.
    pub(super) fn finish_into_env(
        &mut self,
        env: &mut ConductorEnv,
        fallback: impl FnOnce() -> String,
    ) {
        let id = self
            .fingerprint
            .take()
            .and_then(|job| job.join().ok())
            .or_else(|| match self.state.lock() {
                Ok(guard) => match &*guard {
                    TcFpState::Ready(id) => Some(id.clone()),
                    TcFpState::Pending { .. } => None,
                },
                Err(_) => None,
            })
            .unwrap_or_else(fallback);
        env.set(names::TC_FINGERPRINT, id);
        env.remove(names::TC_FINGERPRINT_FILE);
        self.attached = true;
    }
}

pub(super) fn attach_for_cargo(
    prep: &mut Option<ColdPrep<'_>>,
    env: &mut ConductorEnv,
    session_file: Option<&Path>,
    fallback: impl FnOnce() -> String,
) {
    if let Some(p) = prep.as_mut() {
        p.attach_for_cargo(env, session_file, fallback);
    }
}

pub(super) fn finish_into_env(
    prep: &mut Option<ColdPrep<'_>>,
    env: &mut ConductorEnv,
    fallback: impl FnOnce() -> String,
) {
    if let Some(p) = prep.as_mut() {
        p.finish_into_env(env, fallback);
    }
}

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
    // Overlap compiler-id, executable self-digest, and Linux auto-linker probe
    // with engine inspection (and keep compiler-id running across Cargo startup).
    std::thread::scope(|scope| {
        let state = Arc::new(Mutex::new(TcFpState::Pending { target: None }));
        let worker_state = Arc::clone(&state);
        let pick = errand.pick.clone();
        let home = &ctx.home;
        let fingerprint = std::thread::Builder::new()
            .name("compiler-id".into())
            .spawn_scoped(scope, move || {
                let id = pick.tc_print_for_cold(home);
                let mut guard = worker_state.lock().unwrap_or_else(|e| e.into_inner());
                if let TcFpState::Pending { target: Some(path) } = &*guard {
                    let _ = whizzler_depot::swap_in_owner_note(path, id.as_bytes());
                }
                *guard = TcFpState::Ready(id.clone());
                id
            })
            .ok();

        let _exe_prewarm = std::thread::Builder::new()
            .name("exe-id".into())
            .spawn_scoped(scope, move || whizzler_depot::prewarm_exe_identity(home))
            .ok();

        let linker_choice = errand
            .flags
            .linker
            .or_else(|| ctx.knobs.linker.as_deref().and_then(LinkerChoice::parse))
            .unwrap_or(LinkerChoice::Auto);
        let host = errand.pick.host.clone();
        let targets = targets_of(&errand.words);
        let _linker_prewarm = if linker_choice == LinkerChoice::Auto
            && host.contains("-linux-")
            && targets.iter().all(|t| t == &host)
        {
            let cc_env = env.get("CC").map(std::ffi::OsStr::to_os_string);
            let path_var = env.get(names::PATH).map(std::ffi::OsStr::to_os_string);
            let pathext = env.get(names::PATHEXT).map(std::ffi::OsStr::to_os_string);
            std::thread::Builder::new()
                .name("linker-probe".into())
                .spawn_scoped(scope, move || {
                    let _ = crate::toolfacts::linker_probe::resolve_fast_linker_cached(
                        home,
                        linker_choice,
                        &host,
                        &targets,
                        cc_env.as_deref(),
                        path_var.as_deref(),
                        pathext.as_deref(),
                    );
                })
                .ok()
        } else {
            None
        };

        let prep = ColdPrep { state, fingerprint, attached: false };
        errand.carry_out(ctx, env, Some(prep))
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

    #[test]
    fn deferred_tc_fingerprint_publishes_atomically_to_session_file() {
        let dir = crate::chores::burrow::scratch_den("cold-tc-fp");
        std::fs::create_dir_all(&dir).unwrap();
        let target_path = dir.join("tc-fingerprint");
        let state = Arc::new(Mutex::new(TcFpState::Pending { target: None }));
        let worker_state = Arc::clone(&state);

        std::thread::scope(|scope| {
            let handle = scope.spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(20));
                let id = "abcdef0123456789".to_string();
                let mut guard = worker_state.lock().unwrap();
                if let TcFpState::Pending { target: Some(path) } = &*guard {
                    whizzler_depot::swap_in_owner_note(path, id.as_bytes()).unwrap();
                }
                *guard = TcFpState::Ready(id.clone());
                id
            });
            let mut prep = ColdPrep { state, fingerprint: Some(handle), attached: false };
            let mut env = ConductorEnv::default();
            prep.attach_for_cargo(&mut env, Some(&target_path), || panic!("must not fallback"));
            assert_eq!(env.present_value(names::TC_FINGERPRINT_FILE), Some(target_path.as_os_str()));

            let handoff = crate::rustcwrap::route::Handoff {
                engine_id: "whizzler-v2:test".into(),
                plugin: None,
                rustc_id: None,
                host: None,
                release: None,
                commit: None,
                nightly: crate::rustcwrap::route::NightlyGate::Closed,
                landing_pads: false,
                landing_pads_msvc: false,
                foreign: false,
                macro_epoch: None,
                macro_opt: None,
                remap: false,
                tree_top: None,
                yard: None,
                zthreads: None,
                config_id: None,
                bypass: false,
                cache_root: None,
                strict: false,
                fallback: crate::envplan::knobs::FallbackPolicy::Default,
                explain: false,
                keylog: None,
                lazy_libs_off: false,
                lto_auto: false,
                dev_early_cutoff: false,
                fast_deps_skip: false,
                pool_off: false,
                prune_off: false,
                compile_std: false,
            };
            assert_eq!(
                crate::rustcwrap::route::resolve_rustc_id(&handoff, &env, true).as_deref(),
                Some("abcdef0123456789"),
            );
            assert_eq!(crate::rustcwrap::route::resolve_rustc_id(&handoff, &env, false), None);

            prep.finish_into_env(&mut env, || panic!("must not fallback"));
            assert_eq!(env.text(names::TC_FINGERPRINT), Some("abcdef0123456789"));
            assert!(env.get(names::TC_FINGERPRINT_FILE).is_none());
        });

        let _ = std::fs::remove_dir_all(&dir);
    }
}
