mod logic;
mod tasks;

use std::future::Future;
use std::pin::Pin;
use std::sync::mpsc;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::runtime::{Builder, Handle, Runtime};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use logic::entries::*;

struct Handler<H>(H);

impl<H, F> Handler<H>
where
    H: Fn() -> F,
    F: Future<Output = u64> + Send + 'static,
{
    fn call(&self) -> Pin<Box<dyn Future<Output = u64> + Send>> {
        Box::pin((self.0)())
    }
}

const POLL_TIMEOUT: Duration = Duration::from_secs(180);

enum Gate {
    Park {
        release: oneshot::Receiver<()>,
        ready: Option<mpsc::Sender<()>>,
    },
    Active {
        entered: mpsc::Sender<()>,
        release: mpsc::Receiver<()>,
    },
}

impl Future for Gate {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        match self.get_mut() {
            Gate::Park { release, ready } => {
                // Acknowledge once, after polling the actual release channel to Pending.
                let result = Pin::new(release).poll(cx);
                if result.is_pending()
                    && let Some(tx) = ready.take()
                {
                    tx.send(()).unwrap();
                }
                result.map(Result::unwrap)
            }
            Gate::Active { entered, release } => {
                // Keep the old future on the stack of one of four workers.
                entered.send(()).unwrap();
                release
                    .recv_timeout(POLL_TIMEOUT)
                    .expect("old poll timed out");
                Poll::Ready(())
            }
        }
    }
}

struct Task {
    handle: JoinHandle<u64>,
    release: Option<oneshot::Sender<()>>,
    report: mpsc::Receiver<usize>,
    stamp: usize,
}

fn park(held: &mut Vec<Task>) {
    let first = held.len();
    let (ready, pending) = mpsc::channel();
    for index in 0..64 {
        let (go, release) = oneshot::channel();
        let (report, reports) = mpsc::channel();
        let gate = Gate::Park {
            release,
            ready: Some(ready.clone()),
        };
        let handle = if index % 2 == 0 {
            tokio::spawn(tasks::boxed(gate, report))
        } else {
            tasks::spawned(gate, report)
        };
        held.push(Task {
            handle,
            release: Some(go),
            report: reports,
            stamp: 0,
        });
    }
    drop(ready);
    for _ in 0..64 {
        pending.recv().unwrap();
    }
    for task in &mut held[first..] {
        task.stamp = task.report.try_recv().unwrap();
    }
    for task in held {
        assert!(!task.handle.is_finished());
        assert_eq!(task.report.try_recv(), Err(mpsc::TryRecvError::Empty));
    }
}

fn finish(rt: &Handle, held: &mut Vec<Task>) -> Vec<[u64; 2]> {
    // Resume and abort both kinds of task in every generation before joining.
    for (index, task) in held.iter_mut().enumerate() {
        if index % 4 < 2 {
            task.release.take().unwrap().send(()).unwrap();
        } else {
            task.handle.abort();
        }
    }
    let mut outcomes = Vec::new();
    for (index, task) in held.drain(..).enumerate() {
        let result = rt.block_on(task.handle);
        let value = if index % 4 < 2 {
            let value = result.unwrap();
            assert_eq!(value, task.stamp as u64 + 1, "resumed task {index}");
            value
        } else {
            assert!(
                matches!(&result, Err(e) if e.is_cancelled()),
                "task {index} expected cancellation, got {result:?}"
            );
            0
        };
        assert_eq!(task.report.try_recv(), Ok(task.stamp), "Drop for task {index}");
        assert_eq!(task.report.try_recv(), Err(mpsc::TryRecvError::Disconnected));
        outcomes.push([value, task.stamp as u64]);
    }
    outcomes
}

// Return only after the old boxed future has entered the blocking poll.
fn hold_old_poll(old: u64) -> impl FnOnce(&Handle) {
    let (entered, ready) = mpsc::channel();
    let (resume, release) = mpsc::channel();
    let (report, reports) = mpsc::channel();
    let gate = Gate::Active { entered, release };
    let task = tokio::spawn(tasks::boxed(gate, report));
    ready
        .recv_timeout(POLL_TIMEOUT)
        .expect("old poll never entered");
    assert_eq!(reports.try_recv(), Ok(old as usize), "first poll");

    move |rt: &Handle| {
        assert!(!task.is_finished());
        assert_eq!(reports.try_recv(), Err(mpsc::TryRecvError::Empty));
        resume.send(()).unwrap();
        assert_eq!(rt.block_on(task).unwrap(), old + 1, "old poll result");
        assert_eq!(reports.try_recv(), Ok(old as usize), "old poll Drop");
        assert_eq!(reports.try_recv(), Err(mpsc::TryRecvError::Disconnected));
    }
}

// Drive one batch at a time on the same Tokio workers as the parked cohorts.
struct Traffic {
    check: mpsc::SyncSender<()>,
    progress: mpsc::Receiver<usize>,
    worker: std::thread::JoinHandle<usize>,
}

impl Traffic {
    fn start(rt: &Runtime, old: u64, new: u64) -> Self {
        let rt = rt.handle().clone();
        let (check, requests) = mpsc::sync_channel(1);
        let (report, progress) = mpsc::sync_channel(1);
        let worker = std::thread::spawn(move || {
            let _entered = rt.enter();
            // The harness waits for our first checkpoint before saving.
            let release_old_poll = hold_old_poll(old);
            let mut batch = Vec::new();
            let mut last = [old; 2];
            let mut completed = 0;
            let mut started = false;
            loop {
                // Sample before construction so a checkpoint cannot count a
                // previous batch. Closing the channel requests a final new batch.
                let check = requests.try_recv();
                let stopping = check == Err(mpsc::TryRecvError::Disconnected);
                park(&mut batch);
                for (index, [_, stamp]) in finish(&rt, &mut batch).into_iter().enumerate() {
                    // Calls can straddle publication, even within a batch.
                    let slot = index % 2;
                    assert!(stamp == old || stamp == new, "unexpected stamp {stamp}");
                    assert!(stamp >= last[slot], "slot {slot} regressed to {stamp}");
                    last[slot] = stamp;
                    if !started {
                        assert_eq!(stamp, old, "initial task {index}");
                    } else if stopping {
                        assert_eq!(stamp, new, "post-patch task {index}");
                    }
                    completed += 1;
                }
                if stopping {
                    // Stop is sent after Patched. Both slots have now completed
                    // a full batch with the new stamp while the old poll waited.
                    release_old_poll(&rt);
                    return completed;
                }
                if check.is_ok() {
                    started = true;
                    report.send(completed).unwrap();
                }
            }
        });
        Self {
            check,
            progress,
            worker,
        }
    }

    fn checkpoint(&self) -> usize {
        self.check.send(()).unwrap();
        self.progress.recv().unwrap()
    }

    fn stop(self) -> usize {
        drop(self.check);
        self.worker.join().unwrap()
    }
}

fn runtime() -> Runtime {
    Builder::new_multi_thread()
        .worker_threads(4)
        .build()
        .unwrap()
}

#[test]
fn traffic_advances_while_an_old_poll_is_held() {
    let rt = runtime();
    // Exercise the handshake without a live driver or a generation change.
    let traffic = Traffic::start(&rt, 17, 17);
    let before = traffic.checkpoint();
    let during = traffic.checkpoint();
    let after = traffic.stop();
    assert!(0 < before && before < during && during < after);
}

fn main() {
    let rt = runtime();
    let _entered = rt.enter();
    let mut held = Vec::new();
    let mut traffic = None;
    let handler = Handler(logic::route);
    let saved = logic::callback();
    let erased = logic::vtable();
    let pid = std::process::id();
    // A new process emits frame zero without competing with its predecessor for stdin.
    let commands = std::iter::once(Ok("probe".to_owned())).chain(std::io::stdin().lines());
    for (seq, command) in commands.enumerate() {
        let command = command.unwrap();
        let mut words = command.split_whitespace();
        let reply = match words.next().unwrap() {
            "probe" => {
                let values = [
                    logic::plain(),
                    logic::capture(5),
                    rt.block_on(handler.call()),
                    logic::raw(&1),
                    saved(),
                    rt.block_on(logic::concrete()),
                    logic::unchecked(),
                    erased(),
                    a(),
                    b(),
                    c(),
                    d(),
                    e(),
                    f(),
                    g(),
                    h(),
                    i(),
                ];
                format!("{values:?}")
            }
            "park" => {
                park(&mut held);
                held.len().to_string()
            }
            "finish" => format!("{:?}", finish(rt.handle(), &mut held)),
            "start" => {
                assert!(traffic.is_none());
                let old = words.next().unwrap().parse().unwrap();
                let new = words.next().unwrap().parse().unwrap();
                let active = traffic.insert(Traffic::start(&rt, old, new));
                active.checkpoint().to_string()
            }
            "progress" => traffic.as_ref().unwrap().checkpoint().to_string(),
            "stop" => traffic.take().unwrap().stop().to_string(),
            other => panic!("unexpected command {other}"),
        };
        println!("frame {pid} {seq} {reply}");
    }
}
