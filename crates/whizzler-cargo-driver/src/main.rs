//! The `whizzler` executable: every role lives in the `whizzler_conductor` library.

fn main() {
    std::process::exit(whizzler_conductor::launch(std::env::args_os().collect()))
}
