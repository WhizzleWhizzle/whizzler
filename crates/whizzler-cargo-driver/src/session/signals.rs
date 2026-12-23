//! Interrupt bookkeeping for the front end (§3.5: an interrupted build still cleans up).
//!
//! While armed, SIGINT, SIGTERM and SIGHUP only set a flag instead of killing the front end,
//! so it outlives Cargo (which gets the terminal's signal itself) and can still clean up.
//! Dropping the guard restores the previous dispositions.

use std::sync::atomic::{AtomicBool, Ordering};

static INTERRUPT_SEEN: AtomicBool = AtomicBool::new(false);

/// Keeps the interrupt handlers installed while alive.
pub struct InterruptGuard {
    #[cfg(unix)]
    previous: Vec<(libc::c_int, libc::sigaction)>,
}

#[cfg(unix)]
const WATCHED_SIGNALS: [libc::c_int; 3] = [libc::SIGINT, libc::SIGTERM, libc::SIGHUP];

#[cfg(unix)]
extern "C" fn note_interrupt(_signal: libc::c_int) {
    // Only an atomic write: async-signal-safe.
    INTERRUPT_SEEN.store(true, Ordering::SeqCst);
}

impl InterruptGuard {
    /// Installs the handlers (Unix); elsewhere a no-op guard.
    pub fn arm() -> InterruptGuard {
        #[cfg(unix)]
        {
            let mut previous = Vec::with_capacity(WATCHED_SIGNALS.len());
            for signal in WATCHED_SIGNALS {
                // SAFETY: zeroed `sigaction` is a valid "default" value; we fill the handler,
                // an empty mask and flags before passing it, and `old` is a valid out-pointer.
                // The handler only performs an atomic write.
                unsafe {
                    let mut action: libc::sigaction = std::mem::zeroed();
                    action.sa_sigaction = note_interrupt as extern "C" fn(libc::c_int) as libc::sighandler_t;
                    libc::sigemptyset(&mut action.sa_mask);
                    action.sa_flags = libc::SA_RESTART;
                    let mut old: libc::sigaction = std::mem::zeroed();
                    if libc::sigaction(signal, &action, &mut old) == 0 {
                        previous.push((signal, old));
                    }
                }
            }
            InterruptGuard { previous }
        }
        #[cfg(not(unix))]
        {
            InterruptGuard {}
        }
    }

    /// True once an interrupt arrived while a guard was armed (always false off Unix).
    pub fn was_broken_off() -> bool {
        INTERRUPT_SEEN.load(Ordering::SeqCst)
    }
}

impl Drop for InterruptGuard {
    fn drop(&mut self) {
        #[cfg(unix)]
        for (signal, old) in self.previous.drain(..).rev() {
            // SAFETY: `old` was filled by a successful `sigaction` call for this signal.
            unsafe {
                libc::sigaction(signal, &old, std::ptr::null_mut());
            }
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn current_handler(signal: libc::c_int) -> libc::sighandler_t {
        // SAFETY: a null new action only queries; `now` is a valid out-pointer.
        unsafe {
            let mut now: libc::sigaction = std::mem::zeroed();
            libc::sigaction(signal, std::ptr::null(), &mut now);
            now.sa_sigaction
        }
    }

    #[test]
    fn interrupt_guard_notes_a_signal_and_restores_the_previous_handler() {
        // SIGHUP is the one the test harness never relies on.
        let before = current_handler(libc::SIGHUP);
        let guard = InterruptGuard::arm();
        assert_ne!(current_handler(libc::SIGHUP), before);
        // SAFETY: raising a signal whose handler only writes an atomic.
        unsafe {
            libc::raise(libc::SIGHUP);
        }
        assert!(InterruptGuard::was_broken_off());
        drop(guard);
        assert_eq!(current_handler(libc::SIGHUP), before);
    }
}
