//! The environment: names, the public knobs, and the explicit child environment.

pub mod child;
pub mod knobs;
pub mod names;

use child::ConductorEnv;

/// The environment a user command hands to its children: the process environment
/// with every inherited `__WHIZZLER_*` name removed (Appendix A §5b).
pub fn user_child_env() -> ConductorEnv {
    let mut env = ConductorEnv::inherit();
    env.drop_family(names::HANDOFF_FAMILY);
    env
}
