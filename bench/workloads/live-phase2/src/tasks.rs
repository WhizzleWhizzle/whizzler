use std::future::Future;
use std::pin::Pin;
use std::sync::mpsc::Sender;
use tokio::task::JoinHandle;

use super::Gate;

// Each save changes the suspended layout and specializes Drop for a new N.
struct Stamp<const N: usize>(Sender<usize>, [u8; N]);

impl<const N: usize> Drop for Stamp<N> {
    fn drop(&mut self) {
        self.0.send(N).unwrap();
    }
}

async fn run(gate: Gate, report: Sender<usize>) -> u64 {
    let stamp = Stamp(report, [1; 17]);
    // Tag the first poll before Gate acknowledges Pending, independently of Drop.
    stamp.0.send(stamp.1.len()).unwrap();
    gate.await;
    // This literal must come from the poll body that created the future.
    17 + u64::from(stamp.1[0])
}

pub fn boxed(gate: Gate, report: Sender<usize>) -> Pin<Box<dyn Future<Output = u64> + Send>> {
    Box::pin(run(gate, report))
}

pub fn spawned(gate: Gate, report: Sender<usize>) -> JoinHandle<u64> {
    tokio::spawn(run(gate, report))
}
