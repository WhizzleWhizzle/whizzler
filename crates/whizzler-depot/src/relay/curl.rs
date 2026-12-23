//! `https://` mirrors through the system `curl`, with the real HTTP status taken
//! from curl's `--write-out`, never from its error text (§12.14).

use std::path::Path;
use std::process::{Command, Stdio};

use super::Fetched;
use crate::fsguard::{mint_owner_file, read_capped};

const CURL_PROGRAM: &str = "curl";
const CONNECT_TIMEOUT_SECS: &str = "2";
const TOTAL_TIMEOUT_SECS: &str = "15";

/// GET `url` into `spool` (a fresh dock file) and return the body by status.
pub(crate) fn fetch(url: &str, cap: u64, spool: &Path) -> Result<Fetched, String> {
    mint_owner_file(spool).map_err(|e| format!("cannot create {}: {e}", spool.display()))?;
    let result = run(url, cap, spool);
    let _ = std::fs::remove_file(spool);
    result
}

fn run(url: &str, cap: u64, spool: &Path) -> Result<Fetched, String> {
    let output = Command::new(CURL_PROGRAM)
        .args(["--fail", "--silent", "--show-error", "--location"])
        .args(["--connect-timeout", CONNECT_TIMEOUT_SECS, "--max-time", TOTAL_TIMEOUT_SECS])
        .arg("--max-filesize")
        .arg(cap.to_string())
        .arg("--output")
        .arg(spool)
        .args(["--write-out", "%{http_code}"])
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .map_err(|e| format!("cannot run curl: {e}"))?;
    let status = decode_status(&output.stdout)?;
    match status {
        200 => {
            let mut file = std::fs::File::open(spool).map_err(|e| e.to_string())?;
            read_capped(&mut file, cap).map(Fetched::Body).map_err(|e| e.to_string())
        }
        404 => Ok(Fetched::NotFound),
        other => Err(format!("HTTP status {other}")),
    }
}

/// curl prints exactly three digits (`000` when there was no response).
pub(crate) fn decode_status(stdout: &[u8]) -> Result<u16, String> {
    let text = std::str::from_utf8(stdout).map_err(|_| "unreadable curl status".to_string())?.trim();
    if text.len() != 3 || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("unreadable curl status {text:?}"));
    }
    match text.parse::<u16>() {
        Ok(0) => Err("no HTTP response".to_string()),
        Ok(code) => Ok(code),
        Err(_) => Err(format!("unreadable curl status {text:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curl_status_comes_from_write_out_only() {
        assert_eq!(decode_status(b"200"), Ok(200));
        assert_eq!(decode_status(b"404\n"), Ok(404));
        assert!(decode_status(b"000").is_err());
        assert!(decode_status(b"curl: (22) The requested URL returned error: 404").is_err());
        assert!(decode_status(b"").is_err());
    }
}
