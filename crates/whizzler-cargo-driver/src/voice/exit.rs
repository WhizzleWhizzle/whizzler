//! Exit codes (Appendix A §7).

use crate::seams::RunCode;

impl RunCode {
    /// 0: success.
    pub const OK: RunCode = RunCode(0);
    /// 1: the command failed (also checkup failures, corrupt audits, refused fallback, not implemented).
    pub const FAILED: RunCode = RunCode(1);
    /// 2: usage error (bad command, flag, value or combination).
    pub const USAGE: RunCode = RunCode(2);
    /// 127: a required tool (compiler, cargo, rustc) was not found.
    pub const TOOL_MISSING: RunCode = RunCode(127);
    /// 101 (wrapper → front end): eager libraries needed; retried with `WHIZZLER_LAZY_LIBS=0`.
    pub const EAGER_LIBS_AGAIN: RunCode = RunCode(101);
    /// 86 (linker → front end): delta patch failed closed; retried with `WHIZZLER_DELTA=refresh`.
    pub const DELTA_FAIL_CLOSED: RunCode = RunCode(86);

    /// The code a child process ended with: its exit code, or 128 + the signal on Unix.
    pub fn from_child_exit(status: std::process::ExitStatus) -> RunCode {
        if let Some(code) = status.code() {
            return RunCode(code);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            if let Some(signal) = status.signal() {
                return RunCode(128 + signal);
            }
        }
        RunCode::FAILED
    }

    /// Failed when `failed` is set, OK otherwise.
    pub fn failed_if(failed: bool) -> RunCode {
        if failed { RunCode::FAILED } else { RunCode::OK }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_codes_match_the_surface_table() {
        assert_eq!(RunCode::OK.0, 0);
        assert_eq!(RunCode::FAILED.0, 1);
        assert_eq!(RunCode::USAGE.0, 2);
        assert_eq!(RunCode::TOOL_MISSING.0, 127);
        assert_eq!(RunCode::EAGER_LIBS_AGAIN.0, 101);
        assert_eq!(RunCode::DELTA_FAIL_CLOSED.0, 86);
        assert_eq!(RunCode::failed_if(true), RunCode::FAILED);
        assert_eq!(RunCode::failed_if(false), RunCode::OK);
    }
}
