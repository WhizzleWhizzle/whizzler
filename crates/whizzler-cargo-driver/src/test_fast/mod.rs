//! Zero-Cargo fast-patch and direct execution for `whizzler test <filter>`.
//!
//! Splits `cargo test` arguments into compile-affecting vs execution-only parts so:
//! - Changing a test filter (`whizzler test foo` -> `whizzler test bar`) or `--`
//!   runner args reuses the exact same `HotState` and runs the already-built test
//!   harness binary directly without spawning Cargo or waiting on `.cargo-lock`.
//! - Editing function bodies in 1–4 workspace crates compiles only the delta,
//!   patches the test harness binary in place, and runs it directly without Cargo.
//! - Any ineligible flag (`--doc`, `--message-format=json`, `-v`, custom target
//!   runner, `harness = false`, doctests without target selector, or ABI/signature
//!   changes) fails closed to Cargo transparently.

pub mod parse;
pub mod runner;

pub use parse::{hot_compile_words, parse_test_invocation, test_listing_words, TestInvocation};
pub use runner::{
    build_hot_harnesses, can_direct_run_tests, direct_test_blocked, execute_harnesses, execute_standalone_harness,
    fast_test_disabled, finish_hot_hit, is_harness_runtime_env,
};
