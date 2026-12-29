use std::future::Future;

pub mod entries;

pub fn plain() -> u64 {
    10
}

pub fn capture(x: u64) -> u64 {
    let delta = x + 1;
    let _other = x + 2;
    let apply = move || delta + 3;
    apply()
}

pub async fn route() -> u64 {
    tokio::task::yield_now().await;
    30
}

pub fn raw(p: *const u64) -> u64 {
    let inspect = || if p.is_null() { 0 } else { 40 };
    inspect()
}

pub fn callback() -> fn() -> u64 {
    || 50
}

pub fn concrete() -> impl Future<Output = u64> {
    async {
        tokio::task::yield_now().await;
        60
    }
}

pub fn unchecked() -> u64 {
    // SAFETY: Both literals used by the live edit are nonzero.
    let read = || unsafe { std::num::NonZeroU64::new_unchecked(70).get() };
    read()
}

pub fn vtable() -> Box<dyn Fn() -> u64> {
    Box::new(|| 80)
}

// Changing just the parameter width also changes the value of !x.
fn eight(x: u8) -> u64 {
    u64::from(!x)
}

fn nine(x: u8) -> u64 {
    u64::from(!x)
}
