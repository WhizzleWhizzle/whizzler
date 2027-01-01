//! Inspection shared by the utilities and the build path: plugin files and
//! markers, the trust walk, rustup facts, bounded spawning and the Cargo layout.

pub mod cargo_layout;
pub mod linker_probe;
pub mod plugin_file;
pub mod run;
pub mod rustup;
pub mod trust;

pub use cargo_layout::{cargo_layout, CargoLayout};
pub use plugin_file::{driver_tag_of, read_vv_marker, write_vv_marker, VersionMarker};
pub use run::run_bounded;
pub use trust::{trust_verdict, Trust};

/// Hosts whose rustc can load the plugin (§4.1).
pub const ENGINE_CAPABLE_HOSTS: [&str; 11] = [
    "aarch64-apple-darwin",
    "x86_64-apple-darwin",
    "aarch64-unknown-linux-gnu",
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-musl",
    "x86_64-unknown-linux-musl",
    "aarch64-pc-windows-msvc",
    "x86_64-pc-windows-msvc",
    "x86_64-pc-windows-gnu",
    "x86_64-pc-windows-gnullvm",
    "aarch64-pc-windows-gnullvm",
];

/// The target triple this binary was built for.
pub fn host_triple() -> &'static str {
    env!("WZ_CONDUCTOR_HOST")
}

/// True when the plugin can be loaded on `triple`.
pub fn host_loads_plugin(triple: &str) -> bool {
    ENGINE_CAPABLE_HOSTS.contains(&triple)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_capable_hosts_include_linux_musl_and_windows_arm64() {
        for host in [
            "aarch64-apple-darwin",
            "x86_64-apple-darwin",
            "aarch64-unknown-linux-gnu",
            "x86_64-unknown-linux-gnu",
            "aarch64-unknown-linux-musl",
            "x86_64-unknown-linux-musl",
            "aarch64-pc-windows-msvc",
            "x86_64-pc-windows-msvc",
            "x86_64-pc-windows-gnu",
            "x86_64-pc-windows-gnullvm",
            "aarch64-pc-windows-gnullvm",
        ] {
            assert!(ENGINE_CAPABLE_HOSTS.contains(&host), "missing host {host}");
            assert!(host_loads_plugin(host), "host_loads_plugin({host}) must be true");
        }
        assert!(!host_loads_plugin("riscv64gc-unknown-linux-gnu"));
        assert!(!host_loads_plugin("wasm32-unknown-unknown"));
    }
}
