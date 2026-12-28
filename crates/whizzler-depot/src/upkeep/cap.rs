//! Automatic depot size capping (`WHIZZLER_STORE_MAX_SIZE`, `depot cap`, and detached
//! cooldown-gated `__auto-trim` under `LatchKind::Trim`).

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use super::doctor::probe_disk_budget;
use super::tally::{age_of, area_dir, gate};
use super::{Survey, TrimPlan, TrimReport};
use crate::fault::{DepotError, DepotResult};
use crate::fsguard::{iec_size, swap_in_owner_note};
use crate::latch::LatchKind;
use crate::layout::{Depot, AREA_WZ};
use crate::pinbook::load_pins_lenient;

/// `WHIZZLER_STORE_MAX_SIZE`: automatic depot size cap override (`<SIZE>`, `auto`, or `off`).
pub const ENV_STORE_MAX_SIZE: &str = "WHIZZLER_STORE_MAX_SIZE";

/// Minimum automatic depot cap when sizing at 5% of volume capacity (5 GiB).
pub const AUTO_CAP_MIN_BYTES: u64 = 5 * (1 << 30);
/// Maximum automatic depot cap when sizing at 5% of volume capacity (50 GiB).
pub const AUTO_CAP_MAX_BYTES: u64 = 50 * (1 << 30);
/// Fallback automatic cap when volume total capacity cannot be probed (20 GiB).
pub const AUTO_CAP_FALLBACK_BYTES: u64 = 20 * (1 << 30);
/// Minimum interval between detached automatic depot trims (15 minutes).
pub const AUTO_TRIM_COOLDOWN: Duration = Duration::from_secs(900);

const AUTO_TRIM_STAMP_LEAF: &str = "auto-trim.stamp";
const AUTO_TRIM_LATCH_NAME: &str = "0";

/// Configured depot size cap policy before volume sizing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepotCapPolicy {
    /// 5% of the depot volume's total capacity, clamped to `[5 GiB, 50 GiB]`.
    Auto,
    /// Fixed byte ceiling.
    Bytes(u64),
    /// Automatic depot capping disabled (manual `whizzler depot trim` still works).
    Off,
}

/// Where the active depot cap came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapOrigin {
    Env,
    PinBook,
    Default,
}

/// Fully resolved depot cap for a given depot root and `$WHIZZLER_HOME`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedCap {
    pub policy: DepotCapPolicy,
    /// Effective byte limit (`None` when `policy == DepotCapPolicy::Off`).
    pub limit_bytes: Option<u64>,
    pub origin: CapOrigin,
}

/// Parses a depot cap specification: `auto`, `off`/`0`/`unlimited`/`none`, or a binary
/// size string such as `20G`, `500M`, `1T`, `20GiB`, or raw bytes.
pub fn parse_cap_spec(raw: &str) -> Option<DepotCapPolicy> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.eq_ignore_ascii_case("auto") {
        return Some(DepotCapPolicy::Auto);
    }
    if trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("unlimited")
        || trimmed.eq_ignore_ascii_case("none")
        || trimmed == "0"
    {
        return Some(DepotCapPolicy::Off);
    }
    let bytes = parse_binary_size(trimmed)?;
    if bytes == 0 {
        return Some(DepotCapPolicy::Off);
    }
    Some(DepotCapPolicy::Bytes(bytes))
}

fn parse_binary_size(text: &str) -> Option<u64> {
    let lower = text.to_ascii_lowercase();
    let (digits, shift) = if let Some(d) = lower.strip_suffix("tib").or_else(|| lower.strip_suffix("tb")).or_else(|| lower.strip_suffix('t')) {
        (d, 40u32)
    } else if let Some(d) = lower.strip_suffix("gib").or_else(|| lower.strip_suffix("gb")).or_else(|| lower.strip_suffix('g')) {
        (d, 30u32)
    } else if let Some(d) = lower.strip_suffix("mib").or_else(|| lower.strip_suffix("mb")).or_else(|| lower.strip_suffix('m')) {
        (d, 20u32)
    } else if let Some(d) = lower.strip_suffix("kib").or_else(|| lower.strip_suffix("kb")).or_else(|| lower.strip_suffix('k')) {
        (d, 10u32)
    } else if let Some(d) = lower.strip_suffix('b') {
        (d, 0u32)
    } else {
        (lower.as_str(), 0u32)
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: u64 = digits.parse().ok()?;
    n.checked_mul(1u64 << shift)
}

/// Canonical string form written to `depot-pins.json` or displayed to users.
pub fn format_cap_policy(policy: DepotCapPolicy) -> String {
    match policy {
        DepotCapPolicy::Auto => "auto".to_string(),
        DepotCapPolicy::Off => "off".to_string(),
        DepotCapPolicy::Bytes(bytes) => iec_size(bytes),
    }
}

/// Canonical compact spec stored in `depot-pins.json` (`auto`, `off`, or exact `<N>K/M/G/T`/`<N>`).
pub fn serialize_cap_policy(policy: DepotCapPolicy) -> String {
    match policy {
        DepotCapPolicy::Auto => "auto".to_string(),
        DepotCapPolicy::Off => "off".to_string(),
        DepotCapPolicy::Bytes(bytes) => {
            for (unit, shift) in [('T', 40u32), ('G', 30u32), ('M', 20u32), ('K', 10u32)] {
                let unit_bytes = 1u64 << shift;
                if bytes >= unit_bytes && bytes % unit_bytes == 0 {
                    return format!("{}{unit}", bytes / unit_bytes);
                }
            }
            bytes.to_string()
        }
    }
}

/// Computes the automatic depot byte budget: 5% of volume total capacity clamped to
/// `[5 GiB, 50 GiB]`, falling back to `20 GiB` when the filesystem capacity is unavailable.
pub fn auto_cap_bytes_for_volume(volume_total_bytes: Option<u64>) -> u64 {
    match volume_total_bytes.filter(|&total| total > 0) {
        Some(total) => (total / 20).clamp(AUTO_CAP_MIN_BYTES, AUTO_CAP_MAX_BYTES),
        None => AUTO_CAP_FALLBACK_BYTES,
    }
}

/// Resolves the effective depot cap with precedence:
/// `WHIZZLER_STORE_MAX_SIZE` > `depot-pins.json` (`max_size`) > `Auto`.
pub fn resolve_depot_cap(depot_root: &Path, home: &Path, env_val: Option<&OsStr>) -> ResolvedCap {
    let env_policy = env_val
        .and_then(OsStr::to_str)
        .filter(|s| !s.trim().is_empty())
        .and_then(parse_cap_spec);
    let (policy, origin) = if let Some(policy) = env_policy {
        (policy, CapOrigin::Env)
    } else if let (Some(book), _) = load_pins_lenient(home)
        && let Some(raw) = book.max_size.as_deref()
        && let Some(policy) = parse_cap_spec(raw)
    {
        (policy, CapOrigin::PinBook)
    } else {
        (DepotCapPolicy::Auto, CapOrigin::Default)
    };
    let limit_bytes = match policy {
        DepotCapPolicy::Off => None,
        DepotCapPolicy::Bytes(b) => Some(b),
        DepotCapPolicy::Auto => {
            let probe_path = nearest_existing_dir(depot_root).unwrap_or(home);
            let disk = probe_disk_budget(probe_path, 0);
            Some(auto_cap_bytes_for_volume(disk.volume_total_bytes))
        }
    };
    ResolvedCap { policy, limit_bytes, origin }
}

fn nearest_existing_dir(path: &Path) -> Option<&Path> {
    let mut cur = Some(path);
    while let Some(p) = cur {
        if p.exists() {
            return Some(p);
        }
        cur = p.parent();
    }
    None
}

fn auto_trim_stamp_path(depot: &Depot) -> Option<PathBuf> {
    area_dir(depot, &[AREA_WZ]).map(|dir| dir.join(AUTO_TRIM_STAMP_LEAF))
}

/// Returns `true` when the depot is ready and the cooldown stamp is absent or older than
/// `cooldown`. Purely read-only (one `stat` on the stamp file); never creates a depot.
pub fn auto_trim_due(depot: &Depot, cooldown: Duration) -> bool {
    let Ok(true) = gate(depot) else { return false };
    let Some(stamp) = auto_trim_stamp_path(depot) else {
        return true;
    };
    let Ok(meta) = std::fs::symlink_metadata(&stamp) else {
        return true;
    };
    if !meta.is_file() {
        return false;
    }
    age_of(&meta, SystemTime::now()) >= cooldown
}

/// Updates `<depot>/ed1/wz/auto-trim.stamp` atomically so concurrent or subsequent builds
/// skip spawning another auto-trim until `AUTO_TRIM_COOLDOWN` elapses.
pub fn mark_auto_trim_ran(depot: &Depot) {
    if let Ok(dir) = depot.ready_dir(&[AREA_WZ]) {
        let stamp = dir.join(AUTO_TRIM_STAMP_LEAF);
        let body = format!("{}\n", crate::fsguard::unix_now());
        let _ = swap_in_owner_note(&stamp, body.as_bytes());
    }
}

impl Depot {
    /// Enforces `limit_bytes` under an exclusive non-blocking `LatchKind::Trim` lock.
    /// Returns `Survey::NoDepot` if uninitialized, `Survey::Found(None)` if another trim
    /// already holds the latch, or `Survey::Found(Some(report))` after trimming.
    pub fn auto_trim_if_needed(&self, limit_bytes: u64, grace: Duration) -> DepotResult<Survey<Option<TrimReport>>> {
        if !gate(self)? {
            return Ok(Survey::NoDepot);
        }
        let _latch = match self.try_latch(LatchKind::Trim, AUTO_TRIM_LATCH_NAME) {
            Ok(latch) => latch,
            Err(DepotError::Busy) => return Ok(Survey::Found(None)),
            Err(e) => return Err(e),
        };
        mark_auto_trim_ran(self);
        let plan = TrimPlan {
            unused_for: None,
            shrink_to: Some(limit_bytes),
            everything: false,
            grace,
            dry_run: false,
        };
        match self.trim(&plan)? {
            Survey::NoDepot => Ok(Survey::NoDepot),
            Survey::Found(report) => Ok(Survey::Found(Some(report))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pinbook::{save_pins, PinBook};
    use crate::testkit::{scratch_depot, scratch_dir};

    #[test]
    fn cap_spec_parser_handles_auto_off_and_binary_sizes() {
        assert_eq!(parse_cap_spec("auto"), Some(DepotCapPolicy::Auto));
        assert_eq!(parse_cap_spec(" AUTO "), Some(DepotCapPolicy::Auto));
        for off in ["off", "OFF", "0", "unlimited", "none"] {
            assert_eq!(parse_cap_spec(off), Some(DepotCapPolicy::Off), "{off}");
        }
        assert_eq!(parse_cap_spec("20G"), Some(DepotCapPolicy::Bytes(20 * (1 << 30))));
        assert_eq!(parse_cap_spec("20GiB"), Some(DepotCapPolicy::Bytes(20 * (1 << 30))));
        assert_eq!(parse_cap_spec("512m"), Some(DepotCapPolicy::Bytes(512 * (1 << 20))));
        assert_eq!(parse_cap_spec("4K"), Some(DepotCapPolicy::Bytes(4096)));
        assert_eq!(parse_cap_spec("1T"), Some(DepotCapPolicy::Bytes(1 << 40)));
        assert_eq!(parse_cap_spec("1024"), Some(DepotCapPolicy::Bytes(1024)));
        assert_eq!(serialize_cap_policy(DepotCapPolicy::Bytes(20 * (1 << 30))), "20G");
        assert_eq!(serialize_cap_policy(DepotCapPolicy::Auto), "auto");
        assert_eq!(serialize_cap_policy(DepotCapPolicy::Off), "off");
        for bad in ["", "   ", "-5G", "20X", "abc", "1.5G"] {
            assert_eq!(parse_cap_spec(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn auto_cap_volume_sizing_clamps_to_five_to_fifty_gib() {
        assert_eq!(auto_cap_bytes_for_volume(None), AUTO_CAP_FALLBACK_BYTES);
        assert_eq!(auto_cap_bytes_for_volume(Some(0)), AUTO_CAP_FALLBACK_BYTES);
        // 50 GiB disk -> 5% = 2.5 GiB -> clamped up to 5 GiB
        assert_eq!(auto_cap_bytes_for_volume(Some(50 * (1 << 30))), AUTO_CAP_MIN_BYTES);
        // 400 GiB disk -> 5% = 20 GiB
        assert_eq!(auto_cap_bytes_for_volume(Some(400 * (1 << 30))), 20 * (1 << 30));
        // 4 TiB disk -> 5% = 204.8 GiB -> clamped down to 50 GiB
        assert_eq!(auto_cap_bytes_for_volume(Some(4 * (1 << 40))), AUTO_CAP_MAX_BYTES);
    }

    #[test]
    fn cap_resolution_follows_env_over_pinbook_over_default() {
        let dir = scratch_dir("cap-precedence");
        let home = dir.join("home");
        let depot_root = dir.join("depot");
        std::fs::create_dir_all(&depot_root).unwrap();

        // Default -> Auto
        let def = resolve_depot_cap(&depot_root, &home, None);
        assert_eq!(def.policy, DepotCapPolicy::Auto);
        assert_eq!(def.origin, CapOrigin::Default);
        let lim = def.limit_bytes.expect("auto produces a byte cap");
        assert!((AUTO_CAP_MIN_BYTES..=AUTO_CAP_MAX_BYTES).contains(&lim));

        // PinBook sets 12G -> wins over Default
        let book = PinBook { max_size: Some("12G".into()), ..PinBook::default() };
        save_pins(&home, &book).unwrap();
        let pinned = resolve_depot_cap(&depot_root, &home, None);
        assert_eq!(pinned.policy, DepotCapPolicy::Bytes(12 * (1 << 30)));
        assert_eq!(pinned.limit_bytes, Some(12 * (1 << 30)));
        assert_eq!(pinned.origin, CapOrigin::PinBook);

        // Env overrides PinBook
        let env_off = resolve_depot_cap(&depot_root, &home, Some(OsStr::new("off")));
        assert_eq!(env_off.policy, DepotCapPolicy::Off);
        assert_eq!(env_off.limit_bytes, None);
        assert_eq!(env_off.origin, CapOrigin::Env);

        let env_cap = resolve_depot_cap(&depot_root, &home, Some(OsStr::new("8G")));
        assert_eq!(env_cap.policy, DepotCapPolicy::Bytes(8 * (1 << 30)));
        assert_eq!(env_cap.origin, CapOrigin::Env);

        // Invalid env value falls through safely to PinBook
        let env_bad = resolve_depot_cap(&depot_root, &home, Some(OsStr::new("not-a-size")));
        assert_eq!(env_bad.origin, CapOrigin::PinBook);
    }

    #[test]
    fn auto_trim_respects_cooldown_and_exclusive_latch() {
        let (_root, depot) = scratch_depot("cap-auto-trim");
        assert!(auto_trim_due(&depot, AUTO_TRIM_COOLDOWN));

        // Holding LatchKind::Trim("auto") causes concurrent auto_trim_if_needed to skip cleanly.
        let held = depot.try_latch(LatchKind::Trim, AUTO_TRIM_LATCH_NAME).unwrap();
        let skipped = depot.auto_trim_if_needed(1, Duration::ZERO).unwrap();
        assert!(matches!(skipped, Survey::Found(None)));
        drop(held);

        // Releasing latch lets auto_trim_if_needed run and stamps cooldown.
        let ran = depot.auto_trim_if_needed(1 << 30, Duration::from_secs(3600)).unwrap();
        assert!(matches!(ran, Survey::Found(Some(_))));
        assert!(!auto_trim_due(&depot, AUTO_TRIM_COOLDOWN));
        assert!(auto_trim_due(&depot, Duration::ZERO));
    }
}
