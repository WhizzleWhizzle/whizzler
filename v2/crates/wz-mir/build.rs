//! Embeds portable runtime search paths into `whizzlerd-v2` so the resident daemon
//! locates `librustc_codegen_whizzler_v2.{dylib,so}` both inside Cargo's
//! `target/{debug,release}` directory and when deployed under `$WHIZZLER_HOME/bin`
//! alongside `$WHIZZLER_HOME/backend` (including across macOS SIP boundaries that
//! strip `DYLD_LIBRARY_PATH`).

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    match target_os.as_str() {
        "macos" => {
            println!("cargo:rustc-link-arg-bin=whizzlerd-v2=-Wl,-rpath,@loader_path");
            println!("cargo:rustc-link-arg-bin=whizzlerd-v2=-Wl,-rpath,@loader_path/../backend");
        }
        "linux" => {
            println!("cargo:rustc-link-arg-bin=whizzlerd-v2=-Wl,-rpath,$ORIGIN");
            println!("cargo:rustc-link-arg-bin=whizzlerd-v2=-Wl,-rpath,$ORIGIN/../backend");
        }
        _ => {}
    }
}
