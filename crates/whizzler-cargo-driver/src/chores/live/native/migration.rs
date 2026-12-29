//! Compiled into the private host. Only integers cross the image boundary.
//! The original record, its mutex and all ownership stay in the application.

use super::{Entry, Generation, Value, slot};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

const BUSY: u8 = b'B';
const LOSSY: u8 = b'L';

struct Record<T: 'static> {
    original: &'static Mutex<T>,
    field: fn(&mut T) -> &mut u32,
    widened: Mutex<u64>,
    forward: fn(u32) -> Option<u64>,
    reverse: fn(u64) -> Option<u32>,
}

trait Storage: Send + Sync {
    fn convert(&self, wide: bool) -> Result<(), u8>;
    fn access(&self, wide: bool, entry: Entry) -> u64;
}

fn edit(entry: Entry, old: u64) -> (u64, u64) {
    let mut bytes = Vec::new();
    old.put(&mut bytes);
    entry.call(bytes)
}

impl<T: Send> Storage for Record<T> {
    fn convert(&self, wide: bool) -> Result<(), u8> {
        let mut original = self.original.try_lock().map_err(|_| BUSY)?;
        let mut widened = self.widened.try_lock().map_err(|_| BUSY)?;
        let value = (self.field)(&mut original);
        // Check both directions against the *current* value before
        // committing either representation. A stale launch snapshot would
        // silently discard writes made while the replacement was active.
        let (forward, reverse) = (self.forward, self.reverse);
        let (narrow, larger) = std::panic::catch_unwind(|| {
            if wide {
                let next = forward(*value)?;
                (reverse(next) == Some(*value)).then_some((*value, next))
            } else {
                let next = reverse(*widened)?;
                (forward(next) == Some(*widened)).then_some((next, *widened))
            }
        })
        .ok()
        .flatten()
        .ok_or(LOSSY)?;
        if wide {
            *widened = larger;
        } else {
            *value = narrow;
        }
        Ok(())
    }

    fn access(&self, wide: bool, entry: Entry) -> u64 {
        // Keep the same mutex throughout a read/modify/write. The generated
        // guest can only run the proven scalar operation and return the pair.
        if wide {
            let mut value = self.widened.lock().unwrap();
            let (next, output) = edit(entry, *value);
            *value = next;
            output
        } else {
            let mut original = self.original.lock().unwrap();
            let value = (self.field)(&mut original);
            let (next, output) = edit(entry, u64::from(*value));
            *value = u32::try_from(next).expect("invalid native field update");
            output
        }
    }
}

struct Binding {
    storage: Box<dyn Storage>,
    entries: &'static [usize],
    wide: AtomicBool,
}

static RECORD: OnceLock<Binding> = OnceLock::new();

pub fn register<T: Send + 'static>(
    original: &'static Mutex<T>,
    field: fn(&mut T) -> &mut u32,
    entries: &'static [usize],
) {
    register_with(
        original,
        field,
        entries,
        |n| Some(n.into()),
        |n| u32::try_from(n).ok(),
    );
}

pub fn register_with<T: Send + 'static>(
    original: &'static Mutex<T>,
    field: fn(&mut T) -> &mut u32,
    entries: &'static [usize],
    forward: fn(u32) -> Option<u64>,
    reverse: fn(u64) -> Option<u32>,
) {
    let binding = Binding {
        storage: Box::new(Record {
            original,
            field,
            widened: Mutex::new(0),
            forward,
            reverse,
        }),
        entries,
        wide: AtomicBool::new(false),
    };
    assert!(RECORD.set(binding).is_ok());
}

pub fn access(entry: Entry) -> u64 {
    let record = RECORD.get().expect("native record missing");
    record
        .storage
        .access(record.wide.load(Ordering::Acquire), entry)
}

// A staged image owns only code. A superseded or disconnected request
// drops it without touching the record or waiting for any callers.
pub(super) struct Staged {
    table: Arc<Generation>,
    wide: bool,
}

pub(super) fn stage(
    message: &str,
    load: impl FnOnce(&str) -> Option<Generation>,
) -> Option<Staged> {
    let wide = message.starts_with('W');
    let table = load(message.strip_prefix('W').unwrap_or(message))?;
    if wide
        && !RECORD
            .get()?
            .entries
            .iter()
            .all(|id| table.contains_key(id))
    {
        return None;
    }
    Some(Staged {
        table: Arc::new(table),
        wide,
    })
}

// A task may have survived several code-only publishes. Remember every
// displaced generation that can still reach the record, without pinning it.
#[derive(Default)]
pub(super) struct Publication {
    retired: Vec<Weak<Generation>>,
}

impl Publication {
    // Called only by the listener, after the final commit request. No
    // socket I/O, loading, user work or waiting on app mutexes under slot().
    pub(super) fn publish(&mut self, staged: Staged) -> Result<(), u8> {
        let Staged { table, wide } = staged;
        let Some(record) = RECORD.get() else {
            *slot().write().unwrap() = table;
            return Ok(());
        };
        self.retired.retain(|pin| pin.upgrade().is_some());
        let changing = record.wide.load(Ordering::Acquire) != wide;
        let mut current = if changing {
            slot().try_write().map_err(|_| BUSY)?
        } else {
            slot().write().unwrap()
        };
        if changing {
            // Writers cannot obtain a new generation pin under this lock.
            // A failed check leaves both representations and the table alone.
            if !self.retired.is_empty() || Arc::get_mut(&mut current).is_none() {
                return Err(BUSY);
            }
            record.storage.convert(wide)?;
            record.wide.store(wide, Ordering::Release);
        } else if Arc::get_mut(&mut current).is_none() {
            self.retired.push(Arc::downgrade(&current));
        }
        *current = table;
        Ok(())
    }
}
