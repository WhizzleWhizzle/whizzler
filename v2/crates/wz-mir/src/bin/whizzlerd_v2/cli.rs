//! Command-line argument parsing for standalone `whizzlerd-v2` daemon invocations.

use std::path::PathBuf;
use std::time::Duration;

use super::DEFAULT_IDLE_TIMEOUT_SECS;

pub(super) struct CliConfig {
    pub(super) socket_path: PathBuf,
    pub(super) auth_token: Option<String>,
    pub(super) idle_timeout: Duration,
    pub(super) parent_pid: Option<u32>,
}

pub(super) fn parse_cli() -> Result<CliConfig, String> {
    parse_cli_from(std::env::args().skip(1))
}

pub(super) fn parse_cli_from<I, S>(args: I) -> Result<CliConfig, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut args = args.into_iter();
    let mut socket_path: Option<PathBuf> = None;
    let mut auth_token: Option<String> = None;
    let mut idle_secs = DEFAULT_IDLE_TIMEOUT_SECS;
    let mut parent_pid: Option<u32> = None;

    while let Some(arg) = args.next() {
        match arg.as_ref() {
            "--socket" | "--sock" | "-s" => {
                let p = args
                    .next()
                    .ok_or_else(|| "--socket requires a path argument".to_string())?;
                socket_path = Some(PathBuf::from(p.as_ref()));
            }
            "--auth-token" => {
                let t = args
                    .next()
                    .ok_or_else(|| "--auth-token requires a hex token argument".to_string())?;
                auth_token = Some(t.as_ref().to_string());
            }
            "--idle-secs" => {
                let s = args
                    .next()
                    .ok_or_else(|| "--idle-secs requires an integer".to_string())?;
                let raw = s.as_ref();
                idle_secs = raw
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --idle-secs `{raw}`: {e}"))?;
            }
            "--parent-pid" => {
                let s = args
                    .next()
                    .ok_or_else(|| "--parent-pid requires a PID".to_string())?;
                let raw = s.as_ref();
                let pid = raw
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --parent-pid `{raw}`: {e}"))?;
                if pid == 0 {
                    return Err("invalid --parent-pid `0`: PID must be non-zero".to_string());
                }
                #[cfg(unix)]
                if libc::pid_t::try_from(pid).is_err() {
                    return Err(format!(
                        "invalid --parent-pid `{pid}`: PID exceeds maximum Unix pid_t ({})",
                        libc::pid_t::MAX
                    ));
                }
                parent_pid = Some(pid);
            }
            "--version" | "-V" => {
                println!("whizzlerd-v2 {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            other => {
                return Err(format!("unknown argument `{other}`"));
            }
        }
    }

    let socket_path = socket_path
        .or_else(|| std::env::var_os("WHIZZLER_DAEMON_SOCKET").map(PathBuf::from))
        .ok_or_else(|| "missing --socket <path> (or WHIZZLER_DAEMON_SOCKET)".to_string())?;

    Ok(CliConfig {
        socket_path,
        auth_token,
        idle_timeout: Duration::from_secs(idle_secs),
        parent_pid,
    })
}
