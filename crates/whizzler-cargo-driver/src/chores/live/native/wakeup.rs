//! Best-effort edit hints. Polling remains authoritative, including after renames.
use std::path::{Path, PathBuf};
use std::time::Duration;

#[cfg(any(target_os = "macos", target_os = "linux"))]
use std::{
    fs::File,
    os::fd::{AsRawFd, FromRawFd},
    os::unix::fs::OpenOptionsExt,
    path::Component,
    time::Instant,
};

pub(super) struct Wakeup {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    queue: Option<File>,
    #[cfg(target_os = "macos")]
    files: Vec<File>,
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
impl Wakeup {
    const LIMIT: usize = 128;

    pub(super) fn new<'a>(root: &Path, paths: impl Iterator<Item = &'a PathBuf>) -> Option<Self> {
        // SAFETY: each successful call returns a fresh descriptor.
        #[cfg(target_os = "macos")]
        let fd = unsafe { libc::kqueue() };
        #[cfg(target_os = "linux")]
        let fd = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
        if fd < 0 {
            return None;
        }
        // SAFETY: take sole ownership immediately, including on setup failure.
        let queue = unsafe { File::from_raw_fd(fd) };
        #[cfg(target_os = "macos")]
        if unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) } < 0 {
            return None;
        }
        let mut this = Self {
            queue: Some(queue),
            #[cfg(target_os = "macos")]
            files: Vec::new(),
        };
        let mut armed = false;
        for path in paths.take(Self::LIMIT) {
            if !path.as_os_str().is_empty()
                && path.components().all(|c| matches!(c, Component::Normal(_)))
            {
                armed |= this.add(fd, root, path).is_some();
            }
        }
        armed.then_some(this)
    }

    #[cfg(target_os = "macos")]
    fn add(&mut self, fd: i32, root: &Path, path: &Path) -> Option<()> {
        let file = File::options()
            .read(true)
            .custom_flags(libc::O_EVTONLY | libc::O_NOFOLLOW_ANY | libc::O_NONBLOCK)
            .open(root.join(path))
            .ok()?;
        if !file.metadata().ok()?.is_file() {
            return None;
        }
        let change = libc::kevent {
            ident: file.as_raw_fd() as _,
            filter: libc::EVFILT_VNODE,
            flags: libc::EV_ADD | libc::EV_CLEAR,
            fflags: libc::NOTE_WRITE | libc::NOTE_ATTRIB | libc::NOTE_RENAME | libc::NOTE_DELETE,
            data: 0,
            udata: std::ptr::null_mut(),
        };
        // SAFETY: one live change, no output buffer. Keep the vnode open.
        if unsafe { libc::kevent(fd, &change, 1, std::ptr::null_mut(), 0, std::ptr::null()) } < 0 {
            return None;
        }
        self.files.push(file);
        Some(())
    }

    #[cfg(target_os = "linux")]
    fn add(&mut self, fd: i32, root: &Path, path: &Path) -> Option<()> {
        use std::{ffi::CString, os::unix::ffi::OsStrExt};
        let mut file = File::options()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
            .open(root)
            .ok()?;
        for part in path.components() {
            let name = CString::new(part.as_os_str().as_bytes()).ok()?;
            let flags = libc::O_PATH | libc::O_NOFOLLOW | libc::O_CLOEXEC;
            // SAFETY: a single validated component relative to a pinned descriptor.
            let next = unsafe { libc::openat(file.as_raw_fd(), name.as_ptr(), flags) };
            if next < 0 {
                return None;
            }
            // SAFETY: successful openat returned a fresh descriptor.
            file = unsafe { File::from_raw_fd(next) };
        }
        if !file.metadata().ok()?.is_file() {
            return None;
        }
        let pinned = CString::new(format!("/proc/self/fd/{}", file.as_raw_fd())).ok()?;
        let mask = libc::IN_MODIFY | libc::IN_ATTRIB | libc::IN_MOVE_SELF | libc::IN_DELETE_SELF;
        // SAFETY: the path and pinned file remain live throughout registration.
        (unsafe { libc::inotify_add_watch(fd, pinned.as_ptr(), mask) } >= 0).then_some(())
    }

    pub(super) fn wait(&mut self, timeout: Duration) {
        let start = Instant::now();
        if self
            .queue
            .as_mut()
            .is_some_and(|q| Self::listen(q, timeout))
        {
            return;
        }
        self.queue = None;
        #[cfg(target_os = "macos")]
        self.files.clear();
        std::thread::sleep(timeout.saturating_sub(start.elapsed()));
    }

    #[cfg(target_os = "macos")]
    fn listen(queue: &mut File, timeout: Duration) -> bool {
        let ts = libc::timespec {
            tv_sec: timeout.as_secs().min(i64::MAX as u64) as _,
            tv_nsec: timeout.subsec_nanos() as _,
        };
        let mut events = [std::mem::MaybeUninit::<libc::kevent>::uninit(); Self::LIMIT];
        // SAFETY: room for every registered vnode. EV_CLEAR consumes pending hints.
        let n = unsafe {
            libc::kevent(
                queue.as_raw_fd(),
                std::ptr::null(),
                0,
                events.as_mut_ptr().cast(),
                events.len() as _,
                &ts,
            )
        };
        n >= 0
            && events[..n as usize].iter().all(|e| {
                // SAFETY: kevent initialized the first n entries.
                unsafe { e.assume_init_ref().flags & (libc::EV_ERROR | libc::EV_EOF) == 0 }
            })
    }

    #[cfg(target_os = "linux")]
    fn listen(queue: &mut File, timeout: Duration) -> bool {
        use std::io::{ErrorKind, Read};
        let mut p = libc::pollfd {
            fd: queue.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let ms = timeout.as_nanos().div_ceil(1_000_000).min(i32::MAX as u128);
        // SAFETY: one valid pollfd, with a bounded nonnegative timeout.
        match unsafe { libc::poll(&mut p, 1, ms as _) } {
            0 => return true,
            1 if p.revents == libc::POLLIN => {}
            _ => return false,
        }
        let mut buf = [0u8; 8192];
        for _ in 0..32 {
            match queue.read(&mut buf) {
                Ok(0) => return false,
                Ok(_) => {}
                Err(e) => return e.kind() == ErrorKind::WouldBlock,
            }
        }
        false // Fall back to polling under sustained event floods.
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
impl Wakeup {
    pub(super) fn new<'a>(_: &Path, _: impl Iterator<Item = &'a PathBuf>) -> Option<Self> {
        None
    }
    pub(super) fn wait(&mut self, timeout: Duration) {
        std::thread::sleep(timeout);
    }
}
