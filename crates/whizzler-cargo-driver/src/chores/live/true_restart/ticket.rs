//! Owner-private approval tickets for `whizzler live --ask-restart`.
//!
//! Each ticket binds one session token, revision number, and random grant nonce
//! over a mode-`0700` private Unix socket (or authenticated loopback TCP endpoint
//! on Windows). Tickets expire after 5 minutes or automatically when a newer
//! workspace save supersedes the staged revision.

use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, MetadataExt};

use crate::chores::live::ipc::{LiveListener, LiveStream};
use crate::seams::{Ctx, RunCode};
use crate::session::mint_token_hex;
use crate::voice::Voice;

const TICKET_LIFETIME: Duration = Duration::from_secs(5 * 60);

struct TicketDir(PathBuf);

impl Drop for TicketDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn read_byte(stream: &mut impl Read) -> io::Result<u8> {
    let mut b = [0u8; 1];
    stream.read_exact(&mut b)?;
    Ok(b[0])
}

fn directory(session: &str) -> PathBuf {
    #[cfg(unix)]
    {
        Path::new("/tmp").join(format!("wz-tr-approve-{session}"))
    }
    #[cfg(not(unix))]
    {
        std::env::temp_dir().join(format!("wz-tr-approve-{session}"))
    }
}

fn parse_destination(ticket: &str) -> Option<PathBuf> {
    let mut parts = ticket.split('.');
    let session = parts.next()?;
    let revision = parts.next()?;
    let nonce = parts.next()?;
    let is_hex16 = |s: &str| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit());
    if !is_hex16(session)
        || !is_hex16(nonce)
        || revision.parse::<usize>().ok()?.to_string() != revision
        || parts.next().is_some()
    {
        return None;
    }
    Some(directory(session))
}

/// CLI handler for `whizzler live --approve <TICKET>`.
pub(crate) fn approve(ctx: &Ctx, ticket: &str) -> RunCode {
    let Some(dir) = parse_destination(ticket) else {
        ctx.voice.error(
            "invalid live restart ticket",
            Some("use the `whizzler live --approve <TICKET>` command printed by the running session"),
        );
        return RunCode::USAGE;
    };
    match submit(&dir, ticket) {
        Ok(()) => {
            ctx.voice.status("Approved", "live restart revision");
            RunCode::OK
        }
        Err(err) => {
            ctx.voice.error(
                &format!("live restart ticket unavailable, expired or rejected ({err})"),
                Some("check the running `whizzler live` session for the latest ticket"),
            );
            RunCode::FAILED
        }
    }
}

fn submit(dir: &Path, ticket: &str) -> io::Result<()> {
    let meta = fs::symlink_metadata(dir)?;
    #[cfg(unix)]
    {
        // SAFETY: `geteuid()` reads the caller's effective UID and has no preconditions.
        if !meta.is_dir() || meta.uid() != unsafe { libc::geteuid() } || meta.mode() & 0o077 != 0 {
            return Err(io::Error::other("untrusted restart approval directory"));
        }
    }
    #[cfg(not(unix))]
    {
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(io::Error::other("untrusted restart approval directory"));
        }
    }
    let mut stream = LiveStream::connect(dir.join("approve"))?;
    stream.set_read_timeout(Some(Duration::from_secs(120)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;
    writeln!(stream, "{ticket}")?;
    stream.flush()?;
    if read_byte(&mut stream)? == b'?' {
        stream.write_all(b"+")?;
        stream.flush()?;
        if read_byte(&mut stream)? == b'.' {
            return Ok(());
        }
    }
    Err(io::Error::other("restart declined"))
}

/// Active approval ticket listening for one matching `--approve` request.
pub(super) struct RestartTicket {
    listener: LiveListener,
    _dir: TicketDir,
    pub(super) value: String,
    pub(super) revision: usize,
    expires: Instant,
}

impl RestartTicket {
    pub(super) fn issue(
        session: &str,
        revision: usize,
        label: &str,
        voice: &Voice,
    ) -> io::Result<Self> {
        let dir = directory(session);
        let _ = fs::remove_dir_all(&dir);
        #[cfg(unix)]
        fs::DirBuilder::new().mode(0o700).create(&dir)?;
        #[cfg(not(unix))]
        fs::create_dir(&dir)?;
        let dir = TicketDir(dir);
        let listener = LiveListener::bind(dir.0.join("approve"))?;
        listener.set_nonblocking(true)?;
        let value = format!("{session}.{revision}.{}", mint_token_hex());
        voice.status(
            "Ready",
            &format!("{label} revision {revision} staged; waiting for approval"),
        );
        voice.note(&format!("Run `whizzler live --approve {value}` within 5 minutes"));
        Ok(Self {
            listener,
            _dir: dir,
            value,
            revision,
            expires: Instant::now() + TICKET_LIFETIME,
        })
    }

    pub(super) fn expired(&self) -> bool {
        Instant::now() >= self.expires
    }

    /// Non-blocking check for a validated approval client.
    pub(super) fn poll_approved(&self) -> io::Result<Option<LiveStream>> {
        if self.expired() {
            return Ok(None);
        }
        match self.listener.accept() {
            Ok(mut stream) => {
                let valid = self.challenge(&mut stream).unwrap_or(false);
                Ok(valid.then_some(stream))
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::PermissionDenied
                ) =>
            {
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    fn challenge(&self, stream: &mut LiveStream) -> io::Result<bool> {
        stream.set_nonblocking(false)?;
        stream.set_read_timeout(Some(Duration::from_millis(300)))?;
        stream.set_write_timeout(Some(Duration::from_millis(300)))?;
        let expected = format!("{}\n", self.value);
        let mut buf = vec![0u8; expected.len()];
        stream.read_exact(&mut buf)?;
        if buf != expected.as_bytes() || self.expired() {
            return Ok(false);
        }
        stream.write_all(b"?")?;
        stream.flush()?;
        Ok(read_byte(stream)? == b'+' && !self.expired())
    }
}

/// Completes the approval client handshake after cutover succeeds (`ok = true`) or fails (`ok = false`).
pub(super) fn finish_approval(mut client: LiveStream, ok: bool) {
    let byte = if ok { b'.' } else { b'!' };
    let _ = client.write_all(&[byte]);
    let _ = client.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn true_restart_ticket_roundtrip_and_expiry() {
        let session = mint_token_hex();
        let dir = directory(&session);
        let ticket = RestartTicket::issue(&session, 4, "srv", &Voice::new(false)).unwrap();
        let value = ticket.value.clone();
        std::thread::scope(|scope| {
            let client = scope.spawn(|| submit(&dir, &value));
            let approved = loop {
                if let Some(stream) = ticket.poll_approved().unwrap() {
                    break stream;
                }
                std::thread::sleep(Duration::from_millis(5));
            };
            finish_approval(approved, true);
            client.join().unwrap().unwrap();
        });
        drop(ticket);
        assert!(!dir.exists());

        // Expired ticket refuses approval.
        let mut expired = RestartTicket::issue(&session, 5, "srv", &Voice::new(false)).unwrap();
        expired.expires = Instant::now();
        assert!(expired.poll_approved().unwrap().is_none());
    }
}
