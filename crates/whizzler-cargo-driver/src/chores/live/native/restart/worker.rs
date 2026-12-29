//! Only the inactive build tree is writable here. The application and all
//! live compilation continue to use the other tree until an approved swap.
use super::super::{Build, Ctx, Files, Options, watch};
use std::{
    fs,
    io::{self, Read, Seek},
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender, TryRecvError},
    },
    thread,
    time::Duration,
};

pub(in super::super) struct Commands<'a> {
    pub root: &'a Path,
    pub cancel: &'a AtomicBool,
    pub pool_exe: Option<&'a Path>,
}

impl Commands<'_> {
    // A slow build script must neither stall the watcher nor outlive a
    // cancelled build. Capture Cargo's JSON in an unlinked file so the
    // driver can poll the owned child without ever waiting on a full pipe.
    pub(in super::super) fn run(&self, cmd: &mut Command) -> io::Result<Output> {
        let cancelled = || io::Error::other("native build cancelled");
        if self.cancel.load(Ordering::Acquire) {
            return Err(cancelled());
        }
        let path = self.root.join("cargo-output");
        let mut file = fs::File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        fs::remove_file(path)?;
        let mut child = cmd
            .stdin(Stdio::null())
            .stdout(file.try_clone()?)
            .process_group(0)
            .spawn()?;
        let status = loop {
            if let Some(status) = child.try_wait()? {
                break status;
            }
            if self.cancel.load(Ordering::Acquire) {
                watch::end_group(child);
                return Err(cancelled());
            }
            thread::sleep(Duration::from_millis(10));
        };
        let mut stdout = Vec::new();
        file.rewind()?;
        file.read_to_end(&mut stdout)?;
        Ok(Output {
            status,
            stdout,
            stderr: Vec::new(),
        })
    }
}

// Discard source copies, scripts, recipes, loader images and the control
// socket together. Only Cargo's host target stays warm. Build::prepare
// refreshes its local packages before relinking.
pub(super) fn reset(root: &Path) -> io::Result<()> {
    fs::create_dir_all(root)?;
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let dir = entry.file_type()?.is_dir();
        if dir && entry.file_name() == "host.target" {
            continue;
        }
        if dir {
            fs::remove_dir_all(entry.path())?;
        } else {
            fs::remove_file(entry.path())?;
        }
    }
    Ok(())
}

pub(super) struct Ready {
    pub build: Build,
    pub exe: PathBuf,
    pub files: Files,
    pub revision: usize,
}

struct Job {
    root: PathBuf,
    files: Files,
    revision: usize,
    cancel: Arc<AtomicBool>,
}

// One running job and at most one pending request. The pending request
// references the watcher's latest snapshot, never a backlog of old copies.
pub(super) struct Worker {
    send: Sender<Job>,
    recv: Receiver<io::Result<Ready>>,
    running: Option<Arc<AtomicBool>>,
    pub pending: Option<usize>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.cancel();
    }
}

impl Worker {
    pub(in super::super) fn start<'scope, 'env>(
        scope: &'scope thread::Scope<'scope, 'env>,
        ctx: &'env Ctx,
        cwd: &'env Path,
        opts: &'env Options,
    ) -> io::Result<Self> {
        let (send, jobs) = mpsc::channel::<Job>();
        let (done, recv) = mpsc::channel();
        thread::Builder::new()
            .name("native-restart".into())
            .spawn_scoped(scope, move || {
                for job in jobs {
                    let result = reset(&job.root)
                        .and_then(|()| {
                            Build::prepare(ctx, &job.root, &job.files, cwd, opts, &job.cancel)
                        })
                        .map(|(build, exe)| Ready {
                            build,
                            exe,
                            files: job.files,
                            revision: job.revision,
                        });
                    if done.send(result).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            send,
            recv,
            running: None,
            pending: None,
        })
    }

    pub(super) fn cancel(&mut self) {
        if let Some(cancel) = &self.running {
            cancel.store(true, Ordering::Release);
        }
        self.pending = None;
    }

    pub(super) fn preparing(&self) -> bool {
        self.pending.is_some()
            || self
                .running
                .as_ref()
                .is_some_and(|cancel| !cancel.load(Ordering::Acquire))
    }

    pub(super) fn poll(&mut self, root: &Path, files: &Files) -> io::Result<Option<Ready>> {
        let disconnected = || io::Error::other("native restart worker stopped");
        if self.running.is_some() {
            let result = match self.recv.try_recv() {
                Ok(result) => result,
                Err(TryRecvError::Empty) => return Ok(None),
                Err(TryRecvError::Disconnected) => {
                    self.running = None;
                    return Err(disconnected());
                }
            };
            if !self.running.take().unwrap().load(Ordering::Acquire) {
                return result.map(Some);
            }
        }
        if let Some(revision) = self.pending.take() {
            let cancel = Arc::new(AtomicBool::new(false));
            self.send
                .send(Job {
                    root: root.to_owned(),
                    files: files.clone(),
                    revision,
                    cancel: cancel.clone(),
                })
                .map_err(|_| disconnected())?;
            self.running = Some(cancel);
        }
        Ok(None)
    }
}
