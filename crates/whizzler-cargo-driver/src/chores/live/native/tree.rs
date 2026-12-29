//! Exact input snapshots. Large assets live on disk and are verified again
//! when copied. Only source text used by the layout needs to outlive an edit.
mod scan;
#[cfg(test)]
mod tests;

pub(super) use scan::Workspace;

// Use the runtime's native CommonCrypto implementation on macOS, including
// when the driver itself was built without Rust optimizations.
use wz_runtime::hash::Digest;
#[cfg(not(target_os = "macos"))]
use wz_runtime::hash::{blake3_bytes as hash_bytes, blake3_reader as hash_reader};
#[cfg(target_os = "macos")]
use wz_runtime::hash::{sha256_bytes as hash_bytes, sha256_reader as hash_reader};

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{self, Read},
    os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt, symlink},
    path::{Component, Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
};

#[derive(Clone, Debug, PartialEq, Eq)]
enum Contents {
    Disk { len: u64, hash: Digest },
    Inline(Vec<u8>),
    // Keep the original spelling in the identity, but only reproduce a
    // validated relative link inside the private build.
    Link { raw: PathBuf, target: PathBuf },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Input {
    mode: u32,
    contents: Contents,
}

#[derive(Clone, Debug, Default)]
pub(super) struct Files {
    root: PathBuf,
    entries: Arc<BTreeMap<PathBuf, Input>>,
    dirs: Arc<BTreeSet<PathBuf>>,
    // The host and the baseline share the source cache, never mutable edits.
    sources: Arc<Mutex<BTreeMap<PathBuf, Vec<u8>>>>,
}

impl PartialEq for Files {
    fn eq(&self, other: &Self) -> bool {
        self.dirs == other.dirs && self.entries == other.entries
    }
}
impl Eq for Files {}

impl Files {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = &PathBuf> {
        self.entries.keys()
    }

    pub(super) fn matches_except(&self, other: &Self, allowed: impl Fn(&Path) -> bool) -> bool {
        self.dirs == other.dirs
            && self.len() == other.len()
            && self
                .entries
                .iter()
                .zip(other.entries.iter())
                .all(|((a, x), (b, y))| {
                    a == b
                        && x.mode == y.mode
                        && (x.contents == y.contents
                            || (!matches!(x.contents, Contents::Link { .. })
                                && !matches!(y.contents, Contents::Link { .. })
                                && allowed(a)))
                })
    }

    // Links point at canonical paths. A directory alias can occur halfway
    // through a module path, e.g. generated/src/foo.rs.
    fn resolve<'a>(&self, path: &'a Path) -> std::borrow::Cow<'a, Path> {
        let mut path = std::borrow::Cow::Borrowed(path);
        loop {
            if let Some(input) = self.entries.get(path.as_ref()) {
                if let Contents::Link { target, .. } = &input.contents {
                    return std::borrow::Cow::Owned(target.clone());
                }
                return path;
            }
            let Some((dir, target)) =
                path.ancestors()
                    .skip(1)
                    .find_map(|dir| match &self.entries.get(dir)?.contents {
                        Contents::Link { target, .. } => Some((dir, target)),
                        _ => None,
                    })
            else {
                return path;
            };
            path = std::borrow::Cow::Owned(target.join(path.strip_prefix(dir).unwrap()));
        }
    }

    pub(super) fn regular(&self, path: &Path) -> bool {
        self.entries
            .get(path)
            .is_some_and(|i| !matches!(i.contents, Contents::Link { .. }))
    }

    pub(super) fn contains_key(&self, path: &Path) -> bool {
        self.entries.contains_key(self.resolve(path).as_ref())
    }

    pub(super) fn read(&self, path: &Path) -> io::Result<Vec<u8>> {
        let path = self.resolve(path);
        let input = self
            .entries
            .get(path.as_ref())
            .ok_or_else(|| io::Error::other(format!("missing {}", path.display())))?;
        match &input.contents {
            Contents::Inline(bytes) => Ok(bytes.clone()),
            Contents::Disk { len, hash } => {
                if let Some(bytes) = lock(&self.sources)?.get(path.as_ref()) {
                    return Ok(bytes.clone());
                }
                let mut bytes = Vec::new();
                open(&self.root, &path, input.mode, *len)?
                    .take(*len + 1)
                    .read_to_end(&mut bytes)?;
                if bytes.len() as u64 != *len || hash_bytes(&bytes) != *hash {
                    return Err(changed(&path));
                }
                lock(&self.sources)?.insert(path.into_owned(), bytes.clone());
                Ok(bytes)
            }
            Contents::Link { .. } => Err(io::Error::other("unresolved workspace link")),
        }
    }

    pub(super) fn insert(&mut self, path: PathBuf, bytes: Vec<u8>) {
        let path = self.resolve(&path).into_owned();
        let mode = self.entries.get(&path).map_or(0o644, |entry| entry.mode);
        Arc::make_mut(&mut self.entries).insert(
            path,
            Input {
                mode,
                contents: Contents::Inline(bytes),
            },
        );
    }

    pub(super) fn edit(&mut self, path: &Path) -> io::Result<&mut Vec<u8>> {
        let path = self.resolve(path).into_owned();
        if !matches!(
            self.entries.get(&path).map(|e| &e.contents),
            Some(Contents::Inline(_))
        ) {
            self.insert(path.clone(), self.read(&path)?);
        }
        let Contents::Inline(bytes) = &mut Arc::make_mut(&mut self.entries)
            .get_mut(&path)
            .unwrap()
            .contents
        else {
            unreachable!()
        };
        Ok(bytes)
    }
}

#[cfg(test)]
impl<const N: usize> From<[(PathBuf, Vec<u8>); N]> for Files {
    fn from(entries: [(PathBuf, Vec<u8>); N]) -> Self {
        let mut files = Files::new();
        for (path, bytes) in entries {
            files.insert(path, bytes);
        }
        files
    }
}

#[cfg(test)]
impl std::ops::Index<&PathBuf> for Files {
    type Output = Vec<u8>;
    fn index(&self, path: &PathBuf) -> &Self::Output {
        match &self.entries[path].contents {
            Contents::Inline(bytes) => bytes,
            _ => panic!("use read() for disk inputs"),
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> io::Result<MutexGuard<'_, T>> {
    mutex
        .lock()
        .map_err(|_| io::Error::other("native input cache poisoned"))
}

#[derive(Debug)]
struct SnapshotChanged(PathBuf);

impl std::fmt::Display for SnapshotChanged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0.as_os_str().is_empty() {
            return f.write_str("workspace changed during snapshot");
        }
        write!(f, "{} changed during snapshot", self.0.display())
    }
}

impl std::error::Error for SnapshotChanged {}

fn changed(path: &Path) -> io::Error {
    io::Error::other(SnapshotChanged(path.to_owned()))
}

#[derive(Default)]
pub(super) enum ScanErrors {
    #[default]
    Clear,
    Retrying,
    Reported,
}

impl ScanErrors {
    // A single save can race a long scan. Give it one fresh snapshot
    // before warning. Link, permission and other I/O failures are immediate.
    pub(super) fn should_report(&mut self, error: &io::Error) -> bool {
        match self {
            Self::Reported => false,
            Self::Clear if error.get_ref().is_some_and(|e| e.is::<SnapshotChanged>()) => {
                *self = Self::Retrying;
                false
            }
            _ => {
                *self = Self::Reported;
                true
            }
        }
    }
}

fn open(root: &Path, path: &Path, mode: u32, len: u64) -> io::Result<fs::File> {
    let file = open_beneath(root, path)?;
    let meta = file.metadata()?;
    if !meta.is_file() || meta.len() != len || meta.mode() & 0o777 != mode {
        return Err(changed(path));
    }
    Ok(file)
}

#[cfg(target_os = "macos")]
fn open_beneath(root: &Path, path: &Path) -> io::Result<fs::File> {
    fs::File::options()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW_ANY | libc::O_NONBLOCK)
        .open(root.join(path))
}

#[cfg(not(target_os = "macos"))]
fn open_beneath(root: &Path, path: &Path) -> io::Result<fs::File> {
    use std::os::{
        fd::{AsRawFd, FromRawFd},
        unix::ffi::OsStrExt,
    };
    let mut current = fs::File::options()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_DIRECTORY)
        .open(root)?;
    for component in path.components() {
        let Component::Normal(name) = component else {
            return Err(io::Error::other("invalid workspace path"));
        };
        let name = std::ffi::CString::new(name.as_bytes())?;
        let flags = libc::O_RDONLY | libc::O_NONBLOCK | libc::O_NOFOLLOW | libc::O_CLOEXEC;
        // SAFETY: the directory and the terminated name are live for this call.
        let fd = unsafe { libc::openat(current.as_raw_fd(), name.as_ptr(), flags) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: this successful openat returned a new descriptor.
        current = unsafe { fs::File::from_raw_fd(fd) };
    }
    Ok(current)
}

fn digest(file: impl Read, len: u64, path: &Path) -> io::Result<Digest> {
    let mut input = file.take(len + 1);
    let hash = hash_reader(&mut input)?;
    if input.limit() != 1 {
        return Err(changed(path));
    }
    Ok(hash)
}

fn check_cancel(cancel: &AtomicBool) -> io::Result<()> {
    if cancel.load(Ordering::Acquire) {
        return Err(io::Error::other("native build cancelled"));
    }
    Ok(())
}

// Even when the filesystem can clone an asset instantly, verifying a
// multi-gigabyte copy still has to read every byte.
struct Verification<'a> {
    file: &'a fs::File,
    cancel: &'a AtomicBool,
}

impl Read for Verification<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        check_cancel(self.cancel)?;
        self.file.read(buf)
    }
}

const COPY_CHUNK: usize = 8 * 1024 * 1024;

#[cfg(target_os = "linux")]
fn try_ficlone_fd(source: &fs::File, dest: &fs::File, len: u64) -> bool {
    use std::collections::HashMap;
    use std::os::fd::AsRawFd;
    use std::sync::OnceLock;

    if len == 0 || whizzler_depot::clones_switched_off() {
        return false;
    }
    let (Ok(src_meta), Ok(dst_meta)) = (source.metadata(), dest.metadata()) else {
        return false;
    };
    let dev = src_meta.dev();
    if dev != dst_meta.dev() {
        return false;
    }
    static MEMO: OnceLock<Mutex<HashMap<u64, bool>>> = OnceLock::new();
    let memo = MEMO.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(map) = memo.lock()
        && map.get(&dev) == Some(&false)
    {
        return false;
    }
    // SAFETY: `source` and `dest` are valid open regular-file descriptors on the same device.
    let rc = unsafe { libc::ioctl(dest.as_raw_fd(), libc::FICLONE as _, source.as_raw_fd()) };
    if rc == 0 {
        if let Ok(mut map) = memo.lock() {
            map.insert(dev, true);
        }
        return true;
    }
    let err = io::Error::last_os_error();
    if matches!(
        err.raw_os_error(),
        Some(libc::EOPNOTSUPP | libc::EINVAL | libc::ENOSYS | libc::EXDEV | libc::EPERM)
    ) && let Ok(mut map) = memo.lock()
    {
        map.insert(dev, false);
    }
    false
}

fn copy_bounded(
    source: &fs::File,
    dest: &mut fs::File,
    path: &Path,
    mode: u32,
    len: u64,
    cancel: &AtomicBool,
) -> io::Result<()> {
    // Bound each copy while keeping the kernel's file-to-file fast
    // path. Probe one extra byte so a growing source still fails.
    let mut left = len + 1;
    while left != 0 {
        check_cancel(cancel)?;
        let limit = left.min(COPY_CHUNK as u64);
        let copied = io::copy(&mut source.take(limit), dest)?;
        left -= copied;
        if copied < limit {
            break;
        }
    }
    if left != 1 {
        return Err(changed(path));
    }
    dest.set_permissions(fs::Permissions::from_mode(mode))
}

fn copy_checked(
    src: &Path,
    dst: &Path,
    path: &Path,
    mode: u32,
    len: u64,
    expected: Digest,
    cancel: &AtomicBool,
) -> io::Result<()> {
    let source = open(src, path, mode, len)?;
    let output = dst.join(path);
    // Clone from the already-open descriptor where possible (APFS `fclonefileat` on macOS,
    // `FICLONE` with per-device capability memoization on Linux Btrfs/XFS). Neither a hard
    // link nor a symlink to the checkout is safe for writable build inputs.
    #[cfg(target_os = "macos")]
    {
        let cloned = !whizzler_depot::clones_switched_off() && {
            use std::os::{fd::AsRawFd, unix::ffi::OsStrExt};
            let name = std::ffi::CString::new(output.as_os_str().as_bytes())?;
            // SAFETY: source and the terminated destination name remain live.
            unsafe { libc::fclonefileat(source.as_raw_fd(), libc::AT_FDCWD, name.as_ptr(), 0) == 0 }
        };
        if !cloned {
            let mut dest = fs::File::create_new(&output)?;
            copy_bounded(&source, &mut dest, path, mode, len, cancel)?;
        }
    }
    #[cfg(target_os = "linux")]
    {
        let mut dest = fs::File::create_new(&output)?;
        if try_ficlone_fd(&source, &dest, len) {
            dest.set_permissions(fs::Permissions::from_mode(mode))?;
        } else {
            copy_bounded(&source, &mut dest, path, mode, len, cancel)?;
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let mut dest = fs::File::create_new(&output)?;
        copy_bounded(&source, &mut dest, path, mode, len, cancel)?;
    }
    let copy = open(dst, path, mode, len)?;
    if digest(
        Verification {
            file: &copy,
            cancel,
        },
        len,
        path,
    )? != expected
    {
        return Err(changed(path));
    }
    Ok(())
}

pub(super) fn write_tree(root: &Path, files: &Files) -> io::Result<()> {
    write_tree_cancellable(root, files, &AtomicBool::new(false))
}

pub(super) fn write_tree_cancellable(
    root: &Path,
    files: &Files,
    cancel: &AtomicBool,
) -> io::Result<()> {
    check_cancel(cancel)?;
    fs::create_dir_all(root)?;
    // Root may be /tmp/... on Darwin. Canonicalize the trusted scratch once.
    let root = root.canonicalize()?;
    for dir in files.dirs.iter() {
        check_cancel(cancel)?;
        fs::create_dir(root.join(dir))?;
    }
    for (path, input) in files.entries.iter() {
        check_cancel(cancel)?;
        if path.as_os_str().is_empty()
            || path
                .components()
                .any(|p| !matches!(p, Component::Normal(_)))
        {
            return Err(io::Error::other("invalid workspace path"));
        }
        let dest = root.join(path);
        match &input.contents {
            Contents::Disk { len, hash } => {
                copy_checked(&files.root, &root, path, input.mode, *len, *hash, cancel)?;
            }
            Contents::Inline(data) => {
                // Patch trees are rewritten between generations.
                fs::create_dir_all(dest.parent().unwrap())?;
                let mut file = fs::File::options()
                    .write(true)
                    .create(true)
                    .truncate(true)
                    .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                    .open(&dest)?;
                for chunk in data.chunks(COPY_CHUNK) {
                    check_cancel(cancel)?;
                    io::Write::write_all(&mut file, chunk)?;
                }
                file.set_permissions(fs::Permissions::from_mode(input.mode))?;
            }
            Contents::Link { target, .. } => {
                let mut rel = PathBuf::new();
                for _ in path.parent().unwrap().components() {
                    rel.push("..");
                }
                symlink(rel.join(target), dest)?;
            }
        }
    }
    check_cancel(cancel)
}

#[cfg(test)]
pub(super) fn snapshot(root: &Path) -> io::Result<Files> {
    Workspace::new(root, None, &serde_json::Value::Null)?.snapshot()
}
