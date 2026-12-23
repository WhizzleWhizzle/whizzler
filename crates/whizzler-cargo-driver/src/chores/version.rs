//! `whizzler --version` and `whizzler -vV` (Appendix A §3).

use std::path::Path;

use crate::seams::{Ctx, RunCode};

/// The facts the version lines print.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildStamp {
    pub version: String,
    pub sha: Option<String>,
    pub built_at: String,
    pub channel: String,
    pub toolchains: Vec<String>,
    pub host: String,
}

const SHORT_SHA_LEN: usize = 9;

impl BuildStamp {
    /// Compile-time values; `manifest.json` (installed builds) fills what they leave open.
    pub fn of_this_build(self_exe: &Path) -> BuildStamp {
        let manifest = installed_manifest(self_exe);
        let from_manifest = |key: &str| {
            manifest.as_ref().and_then(|m| m.get(key)).and_then(serde_json::Value::as_str).map(str::to_string)
        };
        let baked = |value: Option<&'static str>| value.map(str::trim).filter(|v| !v.is_empty()).map(str::to_string);
        let version = baked(option_env!("WHIZZLER_BUILD_TAG"))
            .or_else(|| from_manifest("version"))
            .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string());
        let sha = baked(option_env!("WHIZZLER_BUILD_SHA")).or_else(|| from_manifest("git_sha"));
        let channel = baked(option_env!("WHIZZLER_BUILD_CHANNEL"))
            .or_else(|| from_manifest("channel"))
            .unwrap_or_else(|| "dev".to_string());
        let mut toolchains: Vec<String> = baked(option_env!("WHIZZLER_NIGHTLY_TOOLCHAIN")).into_iter().collect();
        let listed = manifest.as_ref().and_then(|m| m.get("rustc_toolchains")).and_then(serde_json::Value::as_array);
        for name in listed.into_iter().flatten().filter_map(serde_json::Value::as_str) {
            if !toolchains.iter().any(|t| t == name) {
                toolchains.push(name.to_string());
            }
        }
        if toolchains.is_empty()
            && let Some(single) = from_manifest("rustc_toolchain")
        {
            toolchains.push(single);
        }
        BuildStamp {
            version,
            sha,
            built_at: env!("WZ_CONDUCTOR_BUILT_AT").to_string(),
            channel,
            toolchains,
            host: crate::toolfacts::host_triple().to_string(),
        }
    }

    /// `whizzler {version} ({short_sha} {build_date})`.
    pub fn headline(&self) -> String {
        let short = self.sha.as_deref().map_or("unknown", |s| &s[..s.len().min(SHORT_SHA_LEN)]);
        format!("whizzler {} ({short} {})", self.version, self.built_at)
    }

    /// The `-vV` block.
    pub fn detail(&self) -> String {
        let toolchains = if self.toolchains.is_empty() { "none".to_string() } else { self.toolchains.join(", ") };
        format!(
            "{}\ncommit-hash: {}\nchannel: {}\ntoolchains: {toolchains}\nhost: {}\n",
            self.headline(),
            self.sha.as_deref().unwrap_or("unknown"),
            self.channel,
            self.host
        )
    }
}

/// `<install>/manifest.json` next to `bin/` (installed and unpacked releases).
fn installed_manifest(self_exe: &Path) -> Option<serde_json::Value> {
    let install = self_exe.parent()?.parent()?;
    let text = std::fs::read_to_string(install.join("manifest.json")).ok()?;
    serde_json::from_str(&text).ok()
}

pub fn print_version(ctx: &Ctx, detail: bool) -> RunCode {
    let stamp = BuildStamp::of_this_build(&ctx.self_exe);
    if detail {
        crate::voice::put_out(&stamp.detail());
    } else {
        crate::voice::put_line(&stamp.headline());
    }
    RunCode::OK
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> BuildStamp {
        BuildStamp {
            version: "v0.3.0".into(),
            sha: Some("0123456789abcdef".into()),
            built_at: "2026-12-17".into(),
            channel: "nightly".into(),
            toolchains: vec!["nightly-2026-11-01".into(), "1.99.0".into()],
            host: "aarch64-apple-darwin".into(),
        }
    }

    #[test]
    fn version_lines_follow_the_template() {
        let stamp = sample();
        assert_eq!(stamp.headline(), "whizzler v0.3.0 (012345678 2026-12-17)");
        assert_eq!(
            stamp.detail(),
            "whizzler v0.3.0 (012345678 2026-12-17)\ncommit-hash: 0123456789abcdef\nchannel: nightly\n\
             toolchains: nightly-2026-11-01, 1.99.0\nhost: aarch64-apple-darwin\n"
        );
        let bare = BuildStamp { sha: None, toolchains: vec![], ..sample() };
        assert_eq!(bare.headline(), "whizzler v0.3.0 (unknown 2026-12-17)");
        assert!(bare.detail().contains("commit-hash: unknown\n"));
        assert!(bare.detail().contains("toolchains: none\n"));
    }

    #[test]
    fn version_reads_an_installed_manifest() {
        let dir = std::env::temp_dir().join(format!("wz-ver-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("bin")).unwrap();
        std::fs::write(
            dir.join("manifest.json"),
            r#"{"version":"v9.9.9","git_sha":"feedface","channel":"stable","rustc_toolchains":["a","b"]}"#,
        )
        .unwrap();
        let stamp = BuildStamp::of_this_build(&dir.join("bin/whizzler"));
        if option_env!("WHIZZLER_BUILD_TAG").is_none() {
            assert_eq!(stamp.version, "v9.9.9");
        }
        if option_env!("WHIZZLER_NIGHTLY_TOOLCHAIN").is_none() {
            assert_eq!(stamp.toolchains, ["a", "b"]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
