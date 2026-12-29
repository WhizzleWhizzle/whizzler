//! This module is embedded in each generated native library.
use super::abi::{Output, Task, WakeToken};
use std::{
    ffi::c_void,
    future::Future,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll, Wake, Waker},
};

struct Relay(WakeToken);
// SAFETY: the host supplies an owned, immutable Waker (Send + Sync). Only
// the host's functions may access the pointer. Arc releases it exactly once.
unsafe impl Sync for Relay {}
unsafe impl Send for Relay {}
impl Wake for Relay {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref()
    }
    fn wake_by_ref(self: &Arc<Self>) {
        unsafe { (self.0.wake)(self.0.data) }
    }
}
impl Drop for Relay {
    fn drop(&mut self) {
        unsafe { (self.0.release)(self.0.data) }
    }
}

// Never unwind through a foreign frame, even with a panicking payload drop.
fn boundary<T>(f: impl FnOnce() -> T) -> Option<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
        .map_err(std::mem::forget)
        .ok()
}

/// # Safety
/// The host grants one synchronous call to the output callback. The higher
/// ranked function pointer prevents safe render code from retaining the input.
pub unsafe fn render(
    input: &[u8],
    sequence: usize,
    output: Output,
    action: fn(&str, usize) -> String,
) -> bool {
    boundary(|| {
        let frame = action(std::str::from_utf8(input).unwrap(), sequence);
        // SAFETY: the host copies the frame before the guest drops it.
        unsafe { (output.send)(output.target, frame.as_ptr(), frame.len()) };
    })
    .is_some()
}

unsafe extern "C" fn poll<F: Future<Output = Vec<u8>>>(
    data: *mut c_void,
    token: WakeToken,
    output: Output,
) -> i32 {
    boundary(|| {
        let waker = Waker::from(Arc::new(Relay(token)));
        // SAFETY: only the host's exclusive poll of this pinned Box<F> reaches here.
        let task = unsafe { Pin::new_unchecked(&mut *data.cast::<F>()) };
        match task.poll(&mut Context::from_waker(&waker)) {
            Poll::Pending => 0,
            Poll::Ready(bytes) => {
                // The host copies synchronously and never owns our buffer.
                unsafe { (output.send)(output.target, bytes.as_ptr(), bytes.len()) };
                1
            }
        }
    })
    .unwrap_or(-1)
}

unsafe extern "C" fn free<F>(data: *mut c_void) {
    // SAFETY: paired with Box::into_raw below, exactly once, including cancellation.
    boundary(|| drop(unsafe { Box::from_raw(data.cast::<F>()) }));
}

pub fn start<F: Future<Output = Vec<u8>> + Send + 'static>(f: F) -> Task {
    Task {
        data: Box::into_raw(Box::new(f)).cast(),
        poll: poll::<F>,
        free: free::<F>,
    }
}

// Compile one poll/free pair into the session runtime for all synchronous
// entries. Copy before returning across the ABI, but still run user code
// under the host's first poll and its panic boundary.
pub fn start_sync(input: &[u8], call: fn(&[u8]) -> Vec<u8>) -> Task {
    let bytes = input.to_vec();
    start(async move { call(&bytes) })
}
