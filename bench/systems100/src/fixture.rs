use serde::{Deserialize, Serialize};
use std::hash::{DefaultHasher, Hash, Hasher};

pub fn digest(value: impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

#[derive(Clone, Debug, Deserialize, Serialize, Hash, PartialEq, Eq)]
pub struct Event {
    pub id: u64,
    pub tenant: u32,
    pub path: String,
    pub status: u16,
    pub bytes: u32,
    pub latency: u32,
    pub note: String,
}

// A stable mix of successful requests, throttling, retries and escaped text.
// IDs stay unique even at the largest u32 seed.
pub fn events(seed: u32) -> Vec<Event> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state >> 8
    };
    let routes = ["orders", "users", "items", "carts"];
    let notes = [
        "ok",
        "a,b",
        "say \"hi\"",
        "a\nb",
        "café ☕",
        "C:\\tmp",
        "a+b & c",
    ];
    (0..256)
        .map(|i| {
            let tenant = next() % 24;
            Event {
                id: u64::from(seed) * 1000 + i,
                tenant,
                path: format!(
                    "/v1/{}/{}",
                    routes[next() as usize % routes.len()],
                    next() % 1000
                ),
                status: [200, 200, 201, 204, 304, 404, 429, 503][next() as usize % 8],
                bytes: 100 + next() % 65_536,
                latency: 1 + next() % 1000,
                note: notes[next() as usize % notes.len()].into(),
            }
        })
        .collect()
}
