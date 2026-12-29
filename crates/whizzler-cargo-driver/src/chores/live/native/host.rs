//! Private development dependency shared by all instrumented workspace crates.
mod abi;
#[cfg(unix)]
pub mod listener;
mod loader;
pub mod migration;
mod scope;
mod session;

pub use abi::Value;
use abi::{Output, Render, Start, Task, WakeToken};
pub use scope::{deferred, enter, event, job, scoped};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::future::Future;
use std::io::{self, BufRead, BufReader, Write};
#[cfg(windows)]
use std::net::TcpStream as ControlStream;
#[cfg(unix)]
use std::os::unix::net::UnixStream as ControlStream;
use std::path::Path;
use std::pin::Pin;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, OnceLock, RwLock};
use std::task::{Context, Poll, Waker};

// Only referenced in an unreachable branch of a generated async block to
// preserve the return-type inference context provided by the original fn.
#[doc(hidden)]
pub fn return_type<T>() -> T {
    unreachable!()
}

// A renderer borrows the host's current UTF-8 buffer for one synchronous
// action. Never interpret its export as a task-producing Start (or vice versa).
#[derive(Clone, Copy)]
enum Target {
    Function(Start),
    Renderer(Render),
}
type Generation = BTreeMap<usize, Target>;
static ACTIVE: OnceLock<RwLock<Arc<Generation>>> = OnceLock::new();
fn slot() -> &'static RwLock<Arc<Generation>> {
    ACTIVE.get_or_init(Default::default)
}
fn latest() -> Arc<Generation> {
    slot().read().unwrap().clone()
}

// The driver only links trusted local code into private, uniquely named images.
// Prepare the entire table off to the side. Neither symbol lookup nor static
// binding needs the publication lock or can change the previous generation.
fn load(spec: &str, counters: &[*mut usize]) -> Option<Generation> {
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    // Tables contain only addresses in process-lifetime images. Clone the
    // table, never the Arc used as the live-work pin for checked migration.
    static HISTORY: OnceLock<RwLock<BTreeMap<usize, Generation>>> = OnceLock::new();
    if let Some((revision, old)) = spec.strip_suffix('\n')?.split_once(" @") {
        let revision = revision.parse::<usize>().ok()?;
        let old = old.parse::<usize>().ok()?;
        if old >= revision
            || revision <= SEEN.fetch_max(revision, std::sync::atomic::Ordering::Relaxed)
        {
            return None;
        }
        return HISTORY.get()?.read().ok()?.get(&old).cloned();
    }
    let (version, groups) = loader::request(spec, session::SLOTS)?;
    if version <= SEEN.fetch_max(version, std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let mut entries = Generation::new();
    let mut bindings = Vec::new();
    for (index, group) in groups.iter().enumerate() {
        let image = loader::Image::open(loader::image_filename(session::DIR, version, index))?;
        if !counters.is_empty() {
            let ptr = image.symbol(format!("wz_{}_bind", session::KEY))?;
            // SAFETY: the session-specific export has the generated Bind ABI.
            bindings.push(unsafe { std::mem::transmute::<*mut c_void, abi::Bind>(ptr) });
        }
        for &id in group {
            let target = if session::WHOLE_CRATE {
                let ptr = image.symbol(format!("wz_{}_render", session::KEY))?;
                // SAFETY: the private render export has the synchronous Render ABI.
                Target::Renderer(unsafe { std::mem::transmute::<*mut c_void, Render>(ptr) })
            } else {
                let ptr = image.symbol(format!("wz_{}_{id}", session::KEY))?;
                // SAFETY: the generated function exports all use Start from abi.rs.
                Target::Function(unsafe { std::mem::transmute::<*mut c_void, Start>(ptr) })
            };
            entries.insert(id, target);
        }
    }
    for bind in bindings {
        // SAFETY: the listener holds the array and each word belongs to a static
        // AtomicUsize in this process. Binding never executes user code.
        if !unsafe { bind(counters.as_ptr(), counters.len()) } {
            eprintln!("native library rejected the counter bindings");
            return None;
        }
    }
    if session::HISTORY && !entries.is_empty() {
        HISTORY
            .get_or_init(Default::default)
            .write()
            .ok()?
            .insert(version, entries.clone());
    }
    Some(entries)
}

pub fn start() {
    start_with_counters(|_| {});
}

// Keep the concrete type until Rust has inferred T. A parameter of type
// &AtomicUsize would accept a user-defined type via a Deref coercion.
pub struct Statics(Vec<Option<&'static dyn std::any::Any>>);

impl Statics {
    pub fn add<T: 'static>(&mut self, id: usize, value: &'static T) {
        assert!(
            self.0[id].replace(value).is_none(),
            "duplicate native static {id}"
        );
    }
}

pub fn start_with_counters(collect: fn(&mut Statics)) {
    let mut slots = Statics(vec![None; session::STATICS]);
    collect(&mut slots);
    let mut mask = Vec::with_capacity(session::STATICS);
    let counters: Vec<_> = slots
        .0
        .into_iter()
        .filter_map(|slot| {
            let counter = slot
                .expect("missing native static")
                .downcast_ref::<AtomicUsize>();
            mask.push(u8::from(counter.is_some()));
            counter
        })
        .collect();
    let mut hello = format!("{} {}\n", session::KEY, std::process::id()).into_bytes();
    hello.extend_from_slice(&mask);
    let channel = match connect(&hello) {
        Ok(channel) => channel,
        Err(error) => {
            // Only the already released, still-unpatched original may run
            // after a startup timeout. Never bypass a replacement's grant.
            if std::fs::read(Path::new(session::DIR).join("expired"))
                .is_ok_and(|original| original == hello)
            {
                eprintln!("native reload unavailable after startup timeout");
                return;
            }
            eprintln!("native attachment failed ({error})");
            std::process::exit(1);
        }
    };
    std::thread::Builder::new()
        .name("whizzler-native".into())
        .spawn(move || {
            let words: Vec<_> = counters.iter().map(|c| c.as_ptr()).collect();
            if let Err(e) = listen(channel, &words) {
                eprintln!("native reload disconnected ({e})");
            }
        })
        .expect("native reload listener");
}
fn connect(hello: &[u8]) -> io::Result<ControlStream> {
    let endpoint = Path::new(session::DIR).join("control");
    #[cfg(unix)]
    let mut channel = ControlStream::connect(&endpoint)?;
    #[cfg(windows)]
    let mut channel = {
        let raw = std::fs::read_to_string(&endpoint)?;
        let mut lines = raw.lines();
        let addr_str = lines
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing control address"))?;
        let token = lines
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing control token"))?;
        let addr: std::net::SocketAddr = addr_str
            .parse()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid control address"))?;
        if !addr.ip().is_loopback() || addr.port() == 0 || token.len() != 64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid control endpoint",
            ));
        }
        let mut stream = ControlStream::connect(addr)?;
        let _ = stream.set_nodelay(true);
        stream.write_all(format!("{token}\n").as_bytes())?;
        stream.flush()?;
        stream
    };
    channel.write_all(hello)?;
    channel.flush()?;
    // Stay out of main and stdin until the driver has checked the approved
    // inputs and, for a replacement, retired the previous application.
    let mut allow = [0];
    std::io::Read::read_exact(&mut channel, &mut allow)?;
    if allow != [b'+'] {
        return Err(io::Error::other("native launch declined"));
    }
    Ok(channel)
}
fn listen(channel: ControlStream, counters: &[*mut usize]) -> io::Result<()> {
    let mut input = BufReader::new(channel);
    let mut publication = migration::Publication::default();
    loop {
        let mut message = String::new();
        if input.read_line(&mut message)? == 0 {
            return Ok(());
        }
        #[cfg(unix)]
        if message == "PAUSE\n" || message == "RESUME\n" {
            listener::set(message == "PAUSE\n", input.get_mut())?;
            continue;
        }
        let Some(staged) = migration::stage(&message, |spec| load(spec, counters)) else {
            input.get_mut().write_all(b"!")?;
            continue;
        };
        // A second snapshot check after loading keeps a superseded save
        // out of the active slot. A disconnect never commits a candidate.
        input.get_mut().write_all(b"?")?;
        let mut commit = String::new();
        if input.read_line(&mut commit)? == 0 {
            return Ok(());
        }
        #[cfg(unix)]
        if commit.starts_with("DECIDE ") {
            let nonce = commit
                .strip_prefix("DECIDE ")
                .and_then(|s| s.strip_suffix('\n'))
                .filter(|s| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                .ok_or_else(|| io::Error::other("invalid native decision"))?;
            // load() checks this new revision against SEEN even on undo.
            let (revision, _) = message
                .strip_prefix('W')
                .unwrap_or(&message)
                .split_once(' ')
                .ok_or_else(|| io::Error::other("missing native revision"))?;
            decide(input.get_mut(), revision, nonce, staged, &mut publication)?;
            continue;
        }
        if commit == "+\n" {
            if let Err(reason) = publication.publish(staged) {
                input.get_mut().write_all(&[reason])?;
                continue;
            }
        }
        input.get_mut().write_all(b".")?;
    }
}

// Two independent streams for one revision. Reserve the second before
// publishing so even a broken first stream cannot strand the result.
#[cfg(unix)]
fn decide(
    control: &mut ControlStream,
    revision: &str,
    nonce: &str,
    staged: migration::Staged,
    publication: &mut migration::Publication,
) -> io::Result<()> {
    use std::{io::Read, time::Duration};
    let connect = |role: &str| -> io::Result<ControlStream> {
        let mut stream = ControlStream::connect(Path::new(session::DIR).join("decide"))?;
        stream.set_read_timeout(Some(Duration::from_secs(20)))?;
        stream.set_write_timeout(Some(Duration::from_secs(2)))?;
        writeln!(stream, "{} {revision} {role}", session::KEY)?;
        Ok(stream)
    };
    let streams = [connect("C")?, connect("S")?];
    control.write_all(b"?")?;

    let commit = format!("COMMIT {revision} {nonce}\n");
    let status = format!("STATUS {revision} {nonce}\n");
    let mut staged = Some(staged);
    let mut outcome = None;
    for mut stream in streams {
        let mut frame = vec![0; commit.len()];
        if stream.read_exact(&mut frame).is_err() {
            continue;
        }
        if frame == commit.as_bytes() {
            if let Some(candidate) = staged.take() {
                outcome = Some(publication.publish(candidate).err().unwrap_or(b'.'));
            }
        } else if frame != status.as_bytes() {
            continue;
        }
        // Record both success and rejection before attempting any reply.
        let _ = stream.write_all(&[outcome.unwrap_or(b'!')]);
    }
    Ok(())
}

unsafe extern "C" fn wake(ptr: *const c_void) {
    // A retained guest waker owns this host allocation until release.
    let _ = std::panic::catch_unwind(|| unsafe { &*ptr.cast::<Waker>() }.wake_by_ref())
        .map_err(std::mem::forget);
}
unsafe extern "C" fn release(ptr: *const c_void) {
    let _ =
        std::panic::catch_unwind(|| drop(unsafe { Box::from_raw(ptr.cast_mut().cast::<Waker>()) }))
            .map_err(std::mem::forget);
}
unsafe extern "C" fn receive(target: *mut c_void, data: *const u8, len: usize) {
    // SAFETY: Output is only used synchronously during the poll or render.
    unsafe { *target.cast::<Vec<u8>>() = std::slice::from_raw_parts(data, len).to_vec() }
}

pub struct Entry(Start, Arc<Generation>);

pub fn lookup(id: usize) -> Option<Entry> {
    let table = scope::current();
    let Target::Function(start) = table.get(&id)? else {
        return None;
    };
    Some(Entry(*start, table))
}

/// Return false only when the original println should run, including on undo.
pub fn render(input: &str, sequence: usize) -> bool {
    let table = scope::current();
    let Some(Target::Renderer(render)) = table.get(&1) else {
        return false;
    };
    let mut bytes = Vec::new();
    let output = Output {
        target: std::ptr::from_mut(&mut bytes).cast(),
        send: receive,
    };
    // SAFETY: the generation, borrowed input and exclusive output all live
    // through this call. No Rust allocation changes owners across the ABI.
    let ok = unsafe { render(input.as_ptr(), input.len(), sequence, output) };
    if ok {
        println!(
            "{}",
            String::from_utf8(bytes).expect("invalid native render output")
        );
    } else {
        // Don't replay an action or pass a diagnostic off as an application frame.
        eprintln!("native renderer panicked on input {sequence}");
    }
    true
}

impl Entry {
    fn begin(self, bytes: Vec<u8>) -> Pending {
        // The generated Start shim copies all input before returning.
        Pending(unsafe { (self.0)(bytes.as_ptr(), bytes.len()) }, self.1)
    }
    pub fn call<T: Value>(self, bytes: Vec<u8>) -> T {
        let mut task = self.begin(bytes);
        let Poll::Ready(result) = Pin::new(&mut task).poll(&mut Context::from_waker(Waker::noop()))
        else {
            panic!("synchronous native function suspended")
        };
        decode(result)
    }
    pub async fn run<T: Value>(self, bytes: Vec<u8>) -> T {
        decode(self.begin(bytes).await)
    }
}
fn decode<T: Value>(result: Vec<u8>) -> T {
    let mut bytes = result.as_slice();
    let output = T::get(&mut bytes);
    assert!(bytes.is_empty(), "unexpected native result data");
    output
}

struct Pending(Task, Arc<Generation>);
// SAFETY: guest::start requires a Send future. It owns everything it borrows,
// is pinned in the creating image, and can only be polled through &mut.
unsafe impl Send for Pending {}
impl Future for Pending {
    type Output = Vec<u8>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Vec<u8>> {
        let _guard = scope::pin(self.1.clone());
        let token = WakeToken {
            data: Box::into_raw(Box::new(cx.waker().clone())).cast(),
            wake,
            release,
        };
        let mut out = Vec::new();
        let target = Output {
            target: std::ptr::from_mut(&mut out).cast(),
            send: receive,
        };
        // SAFETY: this unique task uses the matching poll and free functions.
        match unsafe { (self.0.poll)(self.0.data, token, target) } {
            0 => Poll::Pending,
            1 => Poll::Ready(out),
            _ => panic!("reloaded native function panicked"),
        }
    }
}
impl Drop for Pending {
    fn drop(&mut self) {
        let _guard = scope::pin(self.1.clone());
        unsafe { (self.0.free)(self.0.data) }
    }
}
