//! Error types of the depot: [`DepotError`], [`IntegrityFault`] and [`PinFault`].

use std::fmt;
use std::path::{Path, PathBuf};

/// Result alias used by every fallible depot operation.
pub type DepotResult<T> = Result<T, DepotError>;

/// The `op` of the I/O error for a root symlink whose target does not exist.
pub(crate) const DANGLING_ROOT_OP: &str = "follow the depot root symlink";

/// Why a depot operation failed. Every variant becomes a miss, a pass-through or a
/// skipped store in the binary; none of them fails a build (§11.14).
#[derive(Debug)]
pub enum DepotError {
    /// Nothing under that name in any source (local plain, local squeezed, upstream).
    Absent,
    /// A name or key from outside is not 64 lowercase hex, or a relative path is unsafe.
    BadName(String),
    Io { op: &'static str, path: PathBuf, source: std::io::Error },
    Integrity { path: PathBuf, fault: IntegrityFault },
    /// The entry latch is held by another writer: the caller skips caching silently (§12.26).
    Busy,
    /// The root is non-empty and has no valid edition marker (§12.27).
    NotADepot { root: PathBuf, why: String },
    /// A component below the resolved root is a symlink or not a directory.
    UnsafePath(PathBuf),
    Upstream(String),
    TooLarge { what: &'static str, limit: u64 },
}

/// What was wrong with an object, payload or staged file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IntegrityFault {
    WrongSize { expected: u64, found: u64 },
    WrongHash,
    NotRegular,        // symlink, FIFO, socket, device, directory
    Undecodable(&'static str),
    ChangedUnderneath, // staged file identity moved between verify and publish
}

/// Why the pin book cannot be used or saved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PinFault {
    HomeNotAbsolute { home: PathBuf },
    Untrusted { file: PathBuf, reason: String, fix: Option<String> },
    Unreadable { file: PathBuf, error: String },
    TooLarge { file: PathBuf },
    NotUtf8 { file: PathBuf },
    Invalid { file: PathBuf, detail: String },
    HomeNotPrivate { home: PathBuf, error: String, fix: String },
    Write { file: PathBuf, error: String },
}

impl DepotError {
    /// Wraps an I/O error with the operation and the path it concerned.
    pub(crate) fn io(op: &'static str, path: &Path, source: std::io::Error) -> DepotError {
        DepotError::Io { op, path: path.to_path_buf(), source }
    }

    /// An integrity failure at `path`.
    pub(crate) fn integrity(path: &Path, fault: IntegrityFault) -> DepotError {
        DepotError::Integrity { path: path.to_path_buf(), fault }
    }

    /// True for "not found anywhere".
    pub fn is_absent(&self) -> bool {
        matches!(self, DepotError::Absent)
    }

    /// True when claiming failed because the root is a symlink to a missing target
    /// (nothing was created; D6.1 has its own warning for it).
    pub fn is_dangling_root(&self) -> bool {
        matches!(self, DepotError::Io { op, .. } if *op == DANGLING_ROOT_OP)
    }
}

impl fmt::Display for IntegrityFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IntegrityFault::WrongSize { expected, found } => {
                write!(f, "size is {found} bytes, expected {expected}")
            }
            IntegrityFault::WrongHash => f.write_str("content does not match its name"),
            IntegrityFault::NotRegular => f.write_str("not a regular file"),
            IntegrityFault::Undecodable(why) => write!(f, "does not decode ({why})"),
            IntegrityFault::ChangedUnderneath => f.write_str("changed while it was being verified"),
        }
    }
}

impl fmt::Display for DepotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DepotError::Absent => f.write_str("not in the depot"),
            DepotError::BadName(name) => write!(f, "invalid name {name:?}"),
            DepotError::Io { op, path, source } => write!(f, "cannot {op} {}: {source}", path.display()),
            DepotError::Integrity { path, fault } => write!(f, "{}: {fault}", path.display()),
            DepotError::Busy => f.write_str("another writer holds this entry"),
            DepotError::NotADepot { root, why } => {
                write!(f, "{} is not a whizzler depot ({why})", root.display())
            }
            DepotError::UnsafePath(path) => {
                write!(f, "{} is a symlink or not a directory", path.display())
            }
            DepotError::Upstream(why) => write!(f, "upstream failed: {why}"),
            DepotError::TooLarge { what, limit } => write!(f, "{what} is larger than {limit} bytes"),
        }
    }
}

impl std::error::Error for DepotError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DepotError::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl PinFault {
    /// The file (or home directory) the fault concerns.
    pub fn file(&self) -> &Path {
        match self {
            PinFault::HomeNotAbsolute { home } | PinFault::HomeNotPrivate { home, .. } => home,
            PinFault::Untrusted { file, .. }
            | PinFault::Unreadable { file, .. }
            | PinFault::TooLarge { file }
            | PinFault::NotUtf8 { file }
            | PinFault::Invalid { file, .. }
            | PinFault::Write { file, .. } => file,
        }
    }

    /// The command that would fix the fault, when there is one (`[wz hint]` text).
    pub fn fix(&self) -> Option<&str> {
        match self {
            PinFault::Untrusted { fix, .. } => fix.as_deref(),
            PinFault::HomeNotPrivate { fix, .. } => Some(fix),
            _ => None,
        }
    }
}

impl fmt::Display for PinFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PinFault::HomeNotAbsolute { home } => write!(
                f,
                "WHIZZLER_HOME is relative ({}); it must be an absolute path",
                home.display()
            ),
            PinFault::Untrusted { reason, .. } => write!(f, "it is not trusted ({reason})"),
            PinFault::Unreadable { error, .. } => write!(f, "it cannot be read ({error})"),
            PinFault::TooLarge { .. } => f.write_str("it is larger than 1 MiB"),
            PinFault::NotUtf8 { .. } => f.write_str("it is not valid UTF-8"),
            PinFault::Invalid { detail, .. } => write!(f, "it is not valid ({detail})"),
            PinFault::HomeNotPrivate { home, error, .. } => {
                write!(f, "the whizzler home {} cannot be made private ({error})", home.display())
            }
            PinFault::Write { error, .. } => write!(f, "it cannot be written ({error})"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fault_texts_are_lowercase_without_period() {
        let samples = [
            DepotError::Absent.to_string(),
            DepotError::Busy.to_string(),
            DepotError::NotADepot { root: "/x".into(), why: "no marker".into() }.to_string(),
            PinFault::TooLarge { file: "/f".into() }.to_string(),
            PinFault::NotUtf8 { file: "/f".into() }.to_string(),
        ];
        for text in samples {
            assert!(!text.ends_with('.'), "{text}");
            assert!(text.chars().next().is_some_and(|c| !c.is_uppercase()), "{text}");
        }
        assert_eq!(
            PinFault::Untrusted { file: "/f".into(), reason: "it is a symbolic link".into(), fix: None }.to_string(),
            "it is not trusted (it is a symbolic link)"
        );
    }
}
