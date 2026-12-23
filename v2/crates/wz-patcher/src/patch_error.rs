//! Structured diagnostic error type and symbol-prefix helper for the binary patcher.

use std::fmt;
use std::io;

/// Leading ASCII SOH byte prefix used to denote verbatim (already-mangled)
/// symbol names that should not receive an additional platform prefix.
const VERBATIM_SYMBOL_MARKER: u8 = 0x01;

/// Failure returned while preparing, verifying, or applying an in-place binary patch.
#[derive(Debug)]
pub enum PatchError {
    /// Filesystem or OS I/O error with contextual description.
    Io { context: String, source: io::Error },
    /// Malformed, unsupported, or out-of-range executable container or bundle structure.
    Format(String),
    /// Relocation resolution or instruction-encoding failure.
    Relocation(String),
    /// Code signature parsing or incremental page-hash update failure.
    Signature(String),
    /// Available slack segment capacity is insufficient for the patch payload.
    InsufficientSlack { needed: usize, available: usize },
    /// Binary container format or target architecture is unsupported.
    UnsupportedTarget(String),
    /// Uncategorized binary patcher failure.
    Other(String),
}

impl PatchError {
    /// Constructs a generic binary patcher error.
    pub fn new(message: impl Into<String>) -> Self {
        Self::Other(message.into())
    }

    /// Constructs a contextual I/O error wrapping an underlying [`io::Error`].
    pub fn io(context: impl Into<String>, source: io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }

    /// Constructs a binary container or bundle format error.
    pub fn format(message: impl Into<String>) -> Self {
        Self::Format(message.into())
    }

    /// Constructs a relocation resolution or encoding error.
    pub fn relocation(message: impl Into<String>) -> Self {
        Self::Relocation(message.into())
    }

    /// Constructs a code-signature verification or update error.
    pub fn signature(message: impl Into<String>) -> Self {
        Self::Signature(message.into())
    }

    /// Constructs an insufficient slack capacity error.
    pub fn insufficient_slack(needed: usize, available: usize) -> Self {
        Self::InsufficientSlack { needed, available }
    }

    /// Constructs an unsupported target error.
    pub fn unsupported_target(target: impl Into<String>) -> Self {
        Self::UnsupportedTarget(target.into())
    }
}

impl fmt::Display for PatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { context, source } if context.is_empty() => {
                write!(f, "binary patcher I/O error: {source}")
            }
            Self::Io { context, source } => {
                write!(f, "binary patcher: {context}: {source}")
            }
            Self::Format(msg) => write!(f, "binary patcher format error: {msg}"),
            Self::Relocation(msg) => write!(f, "binary patcher relocation error: {msg}"),
            Self::Signature(msg) => write!(f, "binary patcher code-signature error: {msg}"),
            Self::InsufficientSlack { needed, available } => {
                write!(
                    f,
                    "binary patcher insufficient slack: needed {needed} bytes, available {available} bytes"
                )
            }
            Self::UnsupportedTarget(target) => {
                write!(f, "binary patcher unsupported target: {target}")
            }
            Self::Other(msg) => write!(f, "binary patcher: {msg}"),
        }
    }
}

impl std::error::Error for PatchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Format(_)
            | Self::Relocation(_)
            | Self::Signature(_)
            | Self::InsufficientSlack { .. }
            | Self::UnsupportedTarget(_)
            | Self::Other(_) => None,
        }
    }
}

impl From<io::Error> for PatchError {
    fn from(source: io::Error) -> Self {
        Self::Io {
            context: String::new(),
            source,
        }
    }
}

/// Strips a leading verbatim-symbol marker (`\x01`) from `raw_name` if present.
///
/// Returns `(stripped_name, is_verbatim)`.
pub(crate) fn strip_verbatim_prefix(raw_name: &str) -> (&str, bool) {
    if raw_name.as_bytes().first() == Some(&VERBATIM_SYMBOL_MARKER) {
        (&raw_name[1..], true)
    } else {
        (raw_name, false)
    }
}

/// Crate-internal alias retained for callers splitting verbatim symbol names.
#[inline]
pub(crate) fn parse_symbol_name(raw_name: &str) -> (&str, bool) {
    strip_verbatim_prefix(raw_name)
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use super::*;

    #[test]
    fn display_and_source_behave_as_expected() {
        let io_err = PatchError::io(
            "open app",
            io::Error::new(io::ErrorKind::NotFound, "missing"),
        );
        assert_eq!(io_err.to_string(), "binary patcher: open app: missing");
        assert!(io_err.source().is_some());

        let bare_io: PatchError = io::Error::new(io::ErrorKind::PermissionDenied, "denied").into();
        assert_eq!(bare_io.to_string(), "binary patcher I/O error: denied");
        assert!(bare_io.source().is_some());

        let fmt_err = PatchError::format("truncated header");
        assert_eq!(
            fmt_err.to_string(),
            "binary patcher format error: truncated header"
        );
        assert!(fmt_err.source().is_none());

        let reloc_err = PatchError::relocation("branch out of range");
        assert_eq!(
            reloc_err.to_string(),
            "binary patcher relocation error: branch out of range"
        );
        assert!(reloc_err.source().is_none());

        let sig_err = PatchError::signature("non-ad-hoc directory");
        assert_eq!(
            sig_err.to_string(),
            "binary patcher code-signature error: non-ad-hoc directory"
        );
        assert!(sig_err.source().is_none());

        let slack_err = PatchError::insufficient_slack(8192, 4096);
        assert_eq!(
            slack_err.to_string(),
            "binary patcher insufficient slack: needed 8192 bytes, available 4096 bytes"
        );
        assert!(slack_err.source().is_none());

        let target_err = PatchError::unsupported_target("wasm32");
        assert_eq!(
            target_err.to_string(),
            "binary patcher unsupported target: wasm32"
        );
        assert!(target_err.source().is_none());

        let other_err = PatchError::new("unexpected state");
        assert_eq!(other_err.to_string(), "binary patcher: unexpected state");
        assert!(other_err.source().is_none());
    }

    #[test]
    fn strip_verbatim_prefix_handles_marked_and_unmarked_names() {
        assert_eq!(strip_verbatim_prefix("regular_sym"), ("regular_sym", false));
        assert_eq!(
            strip_verbatim_prefix("\x01_verbatim_sym"),
            ("_verbatim_sym", true)
        );
        assert_eq!(strip_verbatim_prefix("\x01"), ("", true));
        assert_eq!(strip_verbatim_prefix(""), ("", false));
        assert_eq!(parse_symbol_name("\x01foo"), ("foo", true));
        assert_eq!(parse_symbol_name("foo"), ("foo", false));
    }
}
