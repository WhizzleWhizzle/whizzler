//! Prepare a new host without writing the running host's trees. The watcher
//! remains the only owner of the current revision, ticket and application.
mod channel;
mod control;
#[cfg(unix)]
mod worker;

#[cfg(unix)]
use super::{Build, Ctx, Files, Options, Session, watch};
#[cfg(unix)]
use crate::chores::live::ipc::LiveStream;
#[cfg(unix)]
use channel::Channel;
#[cfg(unix)]
use control::Ticket;
pub(super) use control::approve;
#[cfg(unix)]
use std::{
    ffi::OsString,
    io::{self, Write},
    os::unix::{net::UnixListener, process::CommandExt},
    path::{Path, PathBuf},
    process::{Child, Command},
    thread,
};
#[cfg(unix)]
pub(super) use worker::Commands;
#[cfg(unix)]
use worker::{Ready, Worker};

#[cfg(unix)]
pub(super) fn spawn(
    ctx: &Ctx,
    exe: &Path,
    args: &[OsString],
    socket: Option<&std::net::TcpListener>,
) -> io::Result<Child> {
    let mut command = Command::new(exe);
    if let Some(socket) = socket {
        use std::os::fd::OwnedFd;
        command.stdin(OwnedFd::from(socket.try_clone()?));
    }
    command
        .current_dir(&ctx.cwd)
        .args(args)
        .process_group(0)
        .spawn()
}

#[cfg(unix)]
pub(super) struct Restarts<'a> {
    worker: Worker,
    active: PathBuf,
    idle: PathBuf,
    args: &'a [OsString],
    id: String,
    offer: Option<(Ticket, Ready)>,
    relative: PathBuf,
    opts: Options,
}

#[cfg(unix)]
impl<'a> Restarts<'a> {
    pub(super) fn new<'scope, 'env>(
        scope: &'scope thread::Scope<'scope, 'env>,
        ctx: &'env Ctx,
        relative: &'env Path,
        opts: &'env Options,
        temp: &Path,
        args: &'a [OsString],
    ) -> io::Result<Self> {
        Ok(Self {
            worker: Worker::start(scope, ctx, relative, opts)?,
            active: temp.join("a"),
            idle: temp.join("b"),
            args,
            id: crate::session::mint_token_hex(),
            offer: None,
            relative: relative.to_owned(),
            opts: opts.clone(),
        })
    }

    // The active owner continues accepting throughout preparation. There is
    // no implicit checkpoint: require an empty application state on both
    // sides and the same kernel-owned listener. No connected fd is copied.
    pub(super) fn handoff(
        &mut self,
        session: &Session<'_>,
        app: &mut Child,
        seen: &Files,
        channel: &mut Channel,
        timing: &mut super::timing::Timing,
    ) -> io::Result<(Build, Channel)> {
        let socket = session
            .socket
            .as_ref()
            .ok_or_else(|| io::Error::other("no listener"))?;
        worker::reset(&self.idle)?;
        let (mut build, exe) = Build::prepare(
            session.ctx,
            &self.idle,
            seen,
            &self.relative,
            &self.opts,
            session.stop,
        )?;
        if !session.build.listener() || !build.listener() {
            return Err(io::Error::other("listener or state owner changed"));
        }
        let listener = UnixListener::bind(self.idle.join("control"))?;
        listener.set_nonblocking(true)?;
        let mut child = spawn(session.ctx, &exe, self.args, Some(socket))?;
        let result = (|| {
            let mut next = build.attach(listener, &mut child, session.stop)?;
            build.validate_fixed()?;
            session.build.validate_fixed()?;
            if !session.current(seen)
                || watch::ctrl_c_seen(session.stop)
                || app.try_wait()?.is_some()
                || child.try_wait()?.is_some()
            {
                return Err(io::Error::other(
                    "listener handoff superseded or interrupted",
                ));
            }
            timing.enter("pause");
            // The old owner holds a lease for the lifetime of every client.
            // A busy lease is a refusal, never a reason to kill that owner.
            channel.admission(true)?;
            if let Err(error) = next.release() {
                channel.admission(false)?;
                return Err(error);
            }
            Ok(next)
        })();
        let next = match result {
            Ok(next) => next,
            Err(error) => {
                if matches!(child.try_wait(), Ok(None)) {
                    watch::end_group(child);
                }
                return Err(error);
            }
        };
        timing.enter("retire");
        watch::end_group(std::mem::replace(app, child));
        std::mem::swap(&mut self.active, &mut self.idle);
        Ok((build, next))
    }

    pub(super) fn pending(&self) -> bool {
        self.offer.is_some() || self.worker.preparing()
    }

    pub(super) fn discard(&mut self) {
        self.worker.cancel();
        self.offer = None;
    }

    pub(super) fn prepare(&mut self, session: &Session<'_>, revision: usize) {
        // Serial socket owners use the guarded handoff path exclusively.
        // Never offer them a restart that would drop an established client.
        if session.socket.is_some() {
            return;
        }
        self.discard();
        session.ctx.voice.status(
            "Preparing",
            &format!("fresh native revision {revision} in the background"),
        );
        self.worker.pending = Some(revision);
    }

    pub(super) fn poll(
        &mut self,
        session: &Session<'_>,
        app: &mut Child,
        seen: &Files,
        revision: usize,
    ) -> io::Result<Option<Replacement>> {
        let ready = if self.offer.as_ref().is_some_and(|(t, _)| t.expired()) {
            // Renew only a still-current executable. Dropping the old socket
            // also closes any late approvals waiting in its accept queue.
            self.offer.take().map(|(_, ready)| ready)
        } else {
            self.worker.poll(&self.idle, seen)?
        };
        if let Some(ready) = ready {
            ready.verify(session, app, revision)?;
            self.offer = Some((
                Ticket::issue(&self.id, revision, &session.ctx.voice)?,
                ready,
            ));
        }
        let Some((ticket, _)) = &self.offer else {
            return Ok(None);
        };
        let Some(client) = ticket.request()? else {
            return Ok(None);
        };

        // Consume the ticket before attempting a launch. Never reuse it,
        // including on failure. Only the worker can supply an executable.
        let (ticket, mut ready) = self.offer.take().unwrap();
        ready.verify(session, app, revision)?;
        let listener = UnixListener::bind(self.idle.join("control"))?;
        listener.set_nonblocking(true)?;
        if ready.build.listener() {
            return Err(io::Error::other(
                "cannot introduce a listener owner by restart",
            ));
        }
        let mut child = spawn(session.ctx, &ready.exe, self.args, None)?;
        let attached = ready
            .build
            .attach(listener, &mut child, session.stop)
            .and_then(|channel| {
                ready.verify(session, app, revision)?;
                if ticket.expired() || child.try_wait()?.is_some() {
                    return Err(io::Error::other("restart expired or replacement exited"));
                }
                Ok(channel)
            });
        let channel = match attached {
            Ok(channel) => channel,
            Err(e) => {
                if matches!(child.try_wait(), Ok(None)) {
                    watch::end_group(child);
                }
                return Err(e);
            }
        };
        std::mem::swap(&mut self.active, &mut self.idle);
        Ok(Some(Replacement {
            build: ready.build,
            child,
            channel,
            client,
        }))
    }
}

#[cfg(unix)]
impl Ready {
    fn verify(&self, session: &Session<'_>, app: &mut Child, revision: usize) -> io::Result<()> {
        if self.revision != revision || !session.current(&self.files) {
            return Err(io::Error::other(
                "revision changed or inputs are unreadable",
            ));
        }
        self.build.validate_fixed()?;
        if watch::ctrl_c_seen(session.stop) || app.try_wait()?.is_some() {
            return Err(io::Error::other("native session interrupted or app exited"));
        }
        Ok(())
    }
}

#[cfg(unix)]
pub(super) struct Replacement {
    build: Build,
    child: Child,
    channel: Channel,
    client: LiveStream,
}

#[cfg(unix)]
impl Replacement {
    pub(super) fn install(mut self, app: &mut Child) -> io::Result<(Build, Channel)> {
        // Both exact children are alive. Release the old app's resources
        // before the new app is allowed to run its main or read stdin.
        watch::end_group(std::mem::replace(app, self.child));
        self.channel.release()?;
        let _ = self.client.write_all(b".");
        Ok((self.build, self.channel))
    }
}
