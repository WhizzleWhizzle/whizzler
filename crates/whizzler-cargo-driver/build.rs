//! Build script of `whizzler-conductor` (design D1.2).
//!
//! - declares and sets the `whizzler_fast_edit` cfg on the hosts where the fast-edit
//!   gate runs;
//! - re-runs when the release metadata variables change;
//! - bakes the build date and the target triple into the binary for the version output.

const FAST_EDIT_TARGETS: [&str; 4] = [
    "aarch64-apple-darwin",
    "x86_64-pc-windows-msvc",
    "x86_64-unknown-linux-gnu",
    "x86_64-apple-darwin",
];

const RELEASE_VARS: [&str; 5] =
    ["WHIZZLER_BUILD_TAG", "WHIZZLER_BUILD_SHA", "WHIZZLER_BUILD_CHANNEL", "WHIZZLER_NIGHTLY_TOOLCHAIN", "SOURCE_DATE_EPOCH"];

fn main() {
    let host = std::env::var("TARGET").unwrap_or_default();
    let fast_edit_host = FAST_EDIT_TARGETS.iter().any(|t| *t == host);
    println!("cargo::rustc-check-cfg=cfg(whizzler_fast_edit)");
    if fast_edit_host {
        println!("cargo::rustc-cfg=whizzler_fast_edit");
    }
    RELEASE_VARS.iter().for_each(|var| println!("cargo::rerun-if-env-changed={var}"));
    println!("cargo::rerun-if-changed=build.rs");
    let built_on = utc_date_of(release_stamp_secs());
    println!("cargo::rustc-env=WZ_CONDUCTOR_BUILT_AT={built_on}");
    println!("cargo::rustc-env=WZ_CONDUCTOR_HOST={host}");
}

/// `SOURCE_DATE_EPOCH` when it holds a whole number of seconds, else the current time.
fn release_stamp_secs() -> u64 {
    let pinned = std::env::var("SOURCE_DATE_EPOCH").ok();
    if let Some(secs) = pinned.as_deref().map(str::trim).and_then(|raw| raw.parse().ok()) {
        return secs;
    }
    match std::time::UNIX_EPOCH.elapsed() {
        Ok(since) => since.as_secs(),
        Err(_) => 0,
    }
}

/// Days in each month of a common year, January first.
const MONTH_DAYS: [u64; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];

/// `YYYY-MM-DD` (UTC) for seconds since the Unix epoch: skip whole 400-year
/// Gregorian cycles, then walk years and months.
fn utc_date_of(epoch_secs: u64) -> String {
    let leap = |y: u64| y.is_multiple_of(400) || (y.is_multiple_of(4) && !y.is_multiple_of(100));
    let mut left = epoch_secs / 86_400;
    let mut year = 1970 + 400 * (left / 146_097);
    left %= 146_097;
    loop {
        let span = if leap(year) { 366 } else { 365 };
        if left < span {
            break;
        }
        left -= span;
        year += 1;
    }
    let mut month = 1;
    for (slot, base) in MONTH_DAYS.iter().enumerate() {
        let span = base + u64::from(slot == 1 && leap(year));
        if left < span {
            break;
        }
        left -= span;
        month += 1;
    }
    format!("{year:04}-{month:02}-{:02}", left + 1)
}
