//! Value spellings (Appendix A): AGE, SIZE, DURATION, BUDGET, FORMAT, backends and counts.

use std::num::NonZeroU32;
use std::time::Duration;

use crate::seams::{Backend, CpuBudget};

// Each spelling's "expected …" text (Appendix A) sits beside its parser below.
pub const EXPECT_NO_VALUE: &str = "no value";
pub const EXPECT_TEXT: &str = "valid UTF-8 text";

/// Output formats a report can take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReportFormat {
    Text,
    Json,
    Html,
}

pub const EXPECT_AGE: &str = "an age such as 30d";

/// AGE = `<n>s|m|h|d|w`, for example `30d`.
pub fn age_from_text(text: &str) -> Option<Duration> {
    // Char-aware: the unit is the last character, whatever its width.
    let unit = text.chars().next_back()?;
    let digits = &text[..text.len() - unit.len_utf8()];
    let n = parse_digits(digits)?;
    let secs_per_unit: u64 = match unit {
        's' => 1,
        'm' => 60,
        'h' => 3_600,
        'd' => 86_400,
        'w' => 604_800,
        _ => return None,
    };
    n.checked_mul(secs_per_unit).map(Duration::from_secs)
}

pub const EXPECT_SIZE: &str = "a size such as 20G";

/// SIZE = `<n>[K|M|G|T]`, binary units, bytes without a suffix (for example `20G`).
pub fn size_from_text(text: &str) -> Option<u64> {
    let last = text.chars().next_back()?;
    let shift = match last.to_ascii_uppercase() {
        'K' => 10,
        'M' => 20,
        'G' => 30,
        'T' => 40,
        _ => 0,
    };
    let digits = if shift == 0 { text } else { &text[..text.len() - last.len_utf8()] };
    parse_digits(digits)?.checked_mul(1u64 << shift)
}

pub const EXPECT_DURATION: &str = "a duration such as 150ms";

/// DURATION = `<n>ms|s`, for example `150ms`.
pub fn spell_from_text(text: &str) -> Option<Duration> {
    if let Some(digits) = text.strip_suffix("ms") {
        return parse_digits(digits).map(Duration::from_millis);
    }
    text.strip_suffix('s').and_then(parse_digits).map(Duration::from_secs)
}

pub const EXPECT_ADDRESS: &str = "an address such as 127.0.0.1:7171";

/// ADDR:PORT: an IP socket address, or `host:port` with a plain host name.
pub fn listen_spot_from_text(text: &str) -> Option<(String, u16)> {
    if let Ok(addr) = text.parse::<std::net::SocketAddr>() {
        return Some((addr.ip().to_string(), addr.port()));
    }
    let (host, port) = text.rsplit_once(':')?;
    let port: u16 = port.parse().ok()?;
    let plain = !host.is_empty() && host.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '.');
    plain.then(|| (host.to_string(), port))
}

pub const EXPECT_RELEASE: &str = "stable, nightly or a release tag such as v2.0.0";

/// A `kit upgrade` RELEASE: `stable`, `nightly`, or a version with an optional `v`
/// (it starts with a digit; only `[0-9A-Za-z.+-]`; no `..`, so never a path).
pub fn release_word_fits(text: &str) -> bool {
    if matches!(text, "stable" | "nightly") {
        return true;
    }
    let version = text.strip_prefix('v').unwrap_or(text);
    version.starts_with(|c: char| c.is_ascii_digit())
        && version.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '+' | '-'))
        && !version.contains("..")
}

pub const EXPECT_COUNT: &str = "a number such as 20";

/// A non-negative whole number (`--limit`).
pub fn parse_count(text: &str) -> Option<u64> {
    parse_digits(text)
}

pub const EXPECT_BUDGET: &str = "adaptive, quiet, full or a number of cores";

/// Why a budget value was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetFault {
    /// `0` cores: its own usage message (Appendix A §6).
    Zero,
    /// Anything else that is not a budget.
    Unknown,
}

/// BUDGET = `adaptive` | `quiet` | `full` | `<N>` with N ≥ 1.
pub fn budget_from_text(text: &str) -> Result<CpuBudget, BudgetFault> {
    match text {
        "adaptive" => Ok(CpuBudget::Adaptive),
        "quiet" => Ok(CpuBudget::Quiet),
        "full" => Ok(CpuBudget::Full),
        _ => {
            let n = parse_digits(text).ok_or(BudgetFault::Unknown)?;
            let n = u32::try_from(n).map_err(|_| BudgetFault::Unknown)?;
            NonZeroU32::new(n).map(CpuBudget::Cores).ok_or(BudgetFault::Zero)
        }
    }
}

pub const EXPECT_BACKEND: &str = "whizzler or llvm";

/// `whizzler` | `llvm` (`--codegen`, `--macros`).
pub fn parse_backend(text: &str) -> Option<Backend> {
    match text {
        "whizzler" => Some(Backend::Whizzler),
        "llvm" => Some(Backend::Llvm),
        _ => None,
    }
}

/// FORMAT, limited to the spellings a command accepts.
pub fn parse_format(text: &str, accepted: &[&str]) -> Option<ReportFormat> {
    if !accepted.contains(&text) {
        return None;
    }
    match text {
        "text" => Some(ReportFormat::Text),
        "json" => Some(ReportFormat::Json),
        "html" => Some(ReportFormat::Html),
        _ => None,
    }
}

/// The "expected …" text for a list of format spellings: `text or json`, `text, json or html`.
pub fn expected_formats(accepted: &[&str]) -> String {
    match accepted {
        [] => String::new(),
        [only] => (*only).to_string(),
        [init @ .., last] => format!("{} or {last}", init.join(", ")),
    }
}

fn parse_digits(text: &str) -> Option<u64> {
    let all_digits = !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    all_digits.then(|| text.parse().ok()).flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_age_accepts_every_unit_and_rejects_the_rest() {
        let accepted = [("30d", 30 * 86_400), ("2w", 2 * 604_800), ("90s", 90), ("5m", 300), ("1h", 3_600), ("0d", 0)];
        for (text, secs) in accepted {
            assert_eq!(age_from_text(text), Some(Duration::from_secs(secs)), "{text}");
        }
        for bad in ["", "d", "30", "30x", "-1d", "1.5d", "30D", " 3d"] {
            assert_eq!(age_from_text(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn values_multibyte_endings_are_rejected_not_panics() {
        for bad in ["30é", "é", "2Gé", "5msé", "😀"] {
            assert_eq!(age_from_text(bad), None, "{bad}");
            assert_eq!(size_from_text(bad), None, "{bad}");
            assert_eq!(spell_from_text(bad), None, "{bad}");
        }
    }

    #[test]
    fn values_listen_addresses() {
        assert_eq!(listen_spot_from_text("127.0.0.1:7171"), Some(("127.0.0.1".into(), 7171)));
        assert_eq!(listen_spot_from_text("[::1]:80"), Some(("::1".into(), 80)));
        assert_eq!(listen_spot_from_text("localhost:9000"), Some(("localhost".into(), 9000)));
        for bad in ["notanaddr", "1.2.3.4", ":80", "host:99999", "a b:1"] {
            assert_eq!(listen_spot_from_text(bad), None, "{bad}");
        }
    }

    #[test]
    fn values_size_uses_binary_units() {
        let accepted = [("512", 512), ("4K", 4096), ("3M", 3 << 20), ("20G", 20 << 30), ("1T", 1 << 40), ("2g", 2 << 30)];
        for (text, bytes) in accepted {
            assert_eq!(size_from_text(text), Some(bytes), "{text}");
        }
        for bad in ["", "G", "1.5G", "20GB", "-3K", "99999999999999999999"] {
            assert_eq!(size_from_text(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn values_duration_takes_ms_or_s() {
        assert_eq!(spell_from_text("150ms"), Some(Duration::from_millis(150)));
        assert_eq!(spell_from_text("2s"), Some(Duration::from_secs(2)));
        for bad in ["", "150", "ms", "1m", "1.5s"] {
            assert_eq!(spell_from_text(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn values_budget_rules_including_zero() {
        assert_eq!(budget_from_text("adaptive"), Ok(CpuBudget::Adaptive));
        assert_eq!(budget_from_text("quiet"), Ok(CpuBudget::Quiet));
        assert_eq!(budget_from_text("full"), Ok(CpuBudget::Full));
        assert_eq!(budget_from_text("6"), Ok(CpuBudget::Cores(NonZeroU32::new(6).unwrap())));
        assert_eq!(budget_from_text("0"), Err(BudgetFault::Zero));
        assert_eq!(budget_from_text("many"), Err(BudgetFault::Unknown));
        assert_eq!(budget_from_text("-2"), Err(BudgetFault::Unknown));
    }

    #[test]
    fn values_formats_and_backends() {
        assert_eq!(parse_format("json", &["text", "json"]), Some(ReportFormat::Json));
        assert_eq!(parse_format("html", &["text", "json"]), None);
        assert_eq!(parse_format("html", &["text", "json", "html"]), Some(ReportFormat::Html));
        assert_eq!(expected_formats(&["text", "json"]), "text or json");
        assert_eq!(expected_formats(&["text", "json", "html"]), "text, json or html");
        assert_eq!(parse_backend("llvm"), Some(Backend::Llvm));
        assert_eq!(parse_backend("LLVM"), None);
        assert_eq!(parse_count("0"), Some(0));
        assert_eq!(parse_count("x"), None);
    }
}
