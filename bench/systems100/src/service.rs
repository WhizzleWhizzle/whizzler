use crate::fixture::{Event, digest, events};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};

pub struct Input {
    rows: Vec<Event>,
    ring: BTreeMap<u64, u32>,
}

pub fn prepare(seed: u32) -> Input {
    let rows = events(seed);
    let mut ring = BTreeMap::new();
    for shard in 0..16 {
        for replica in 0..32 {
            ring.insert(digest((shard, replica)), shard);
        }
    }
    Input { rows, ring }
}

pub fn deadlines(data: &Input) -> u64 {
    let mut pending = BinaryHeap::new();
    let mut fired = Vec::new();
    for (now, row) in data.rows.iter().enumerate() {
        let now = now as u32 * 10;
        pending.push(Reverse((now + row.latency, row.id)));
        while let Some(&Reverse((deadline, id))) = pending.peek() {
            if deadline > now {
                break;
            }
            pending.pop();
            fired.push((deadline, id));
        }
    }
    while let Some(Reverse(item)) = pending.pop() {
        fired.push(item);
    }
    assert_eq!(fired.len(), data.rows.len());
    assert!(fired.is_sorted());
    digest(fired)
}

pub fn token_bucket(data: &Input) -> u64 {
    let mut tokens = 4096u32;
    let mut admitted = Vec::new();
    for row in &data.rows {
        tokens = (tokens + row.latency).min(4096);
        if tokens >= 750 {
            tokens -= 750;
            admitted.push(row.id);
        }
    }
    assert!(tokens <= 4096);
    digest((tokens, admitted))
}

pub fn retry(data: &Input) -> u64 {
    let mut retries = Vec::new();
    for row in &data.rows {
        if !matches!(row.status, 429 | 503) {
            continue;
        }
        let mut elapsed = 0;
        for attempt in 0..5 {
            let delay = (100u32 << attempt).min(1000) + row.latency % 50;
            if elapsed + delay > 2000 {
                break;
            }
            elapsed += delay;
            retries.push((row.id, attempt, elapsed));
        }
    }
    assert!(retries.iter().all(|&(_, _, elapsed)| elapsed <= 2000));
    digest(retries)
}

pub fn sliding_window(data: &Input) -> u64 {
    let mut window = VecDeque::new();
    let mut failures = 0u32;
    let mut counts = Vec::new();
    let mut now = 0;
    for row in &data.rows {
        now += row.latency;
        while let Some(&(at, failed)) = window.front() {
            if now - at < 10_000 {
                break;
            }
            window.pop_front();
            failures -= failed;
        }
        let failed = u32::from(row.status >= 400);
        window.push_back((now, failed));
        failures += failed;
        assert!(failures as usize <= window.len());
        counts.push((window.len(), failures));
    }
    digest(counts)
}

pub fn circuit_breaker(data: &Input) -> u64 {
    enum State {
        Closed(u32),
        OpenUntil(usize),
        Probe,
    }
    let mut state = State::Closed(0);
    let mut decisions = Vec::new();
    for (tick, row) in data.rows.iter().enumerate() {
        if let State::OpenUntil(until) = state {
            if tick < until {
                decisions.push((row.id, false));
                continue;
            }
            state = State::Probe;
        }
        decisions.push((row.id, true));
        state = match (state, matches!(row.status, 429 | 503)) {
            (_, false) => State::Closed(0),
            (State::Closed(0), true) => State::Closed(1),
            (_, true) => State::OpenUntil(tick + 5),
        };
    }
    assert!(decisions[0].1);
    digest(decisions)
}

pub fn load_balance(data: &Input) -> u64 {
    let mut workers: BinaryHeap<_> = (0..8).map(|id| Reverse((0u32, id))).collect();
    let mut routing = Vec::new();
    for row in &data.rows {
        let Reverse((ready, worker)) = workers.pop().unwrap();
        routing.push((worker, ready));
        workers.push(Reverse((ready + row.latency, worker)));
    }
    assert_eq!(
        workers.iter().map(|Reverse((time, _))| time).sum::<u32>(),
        data.rows.iter().map(|r| r.latency).sum::<u32>()
    );
    digest(routing)
}

pub fn shard_lookup(data: &Input) -> u64 {
    let mut shards = Vec::new();
    for row in &data.rows {
        let key = digest(&row.path);
        let (_, shard) = data
            .ring
            .range(key..)
            .next()
            .or_else(|| data.ring.first_key_value())
            .unwrap();
        assert!(*shard < 16);
        shards.push(*shard);
    }
    digest(shards)
}

pub fn quota(data: &Input) -> u64 {
    let mut remaining = [250_000u32; 24];
    let mut rejected = Vec::new();
    for row in &data.rows {
        let free = &mut remaining[row.tenant as usize];
        if let Some(next) = free.checked_sub(row.bytes) {
            *free = next;
        } else {
            rejected.push((row.id, row.bytes));
        }
    }
    assert_eq!(
        remaining.iter().sum::<u32>() + data.rows.iter().map(|r| r.bytes).sum::<u32>(),
        250_000 * 24 + rejected.iter().map(|r| r.1).sum::<u32>()
    );
    digest((remaining, rejected))
}

pub fn invoice(data: &Input) -> u64 {
    let mut usage = [0u64; 24];
    for row in &data.rows {
        if row.status < 400 {
            usage[row.tenant as usize] += u64::from(row.bytes);
        }
    }
    // First 64 KiB free. Two cents per started KiB, then 7.5% tax rounded half up.
    let invoices = usage.map(|bytes| {
        let cents = bytes.saturating_sub(65536).div_ceil(1024) * 2;
        let tax = (cents * 75 + 500) / 1000;
        assert!(tax <= cents);
        (cents, tax)
    });
    digest(invoices)
}

pub fn inventory(data: &Input) -> u64 {
    let mut stock = [64u32; 24];
    let mut sold = 0;
    let mut restocked = 0;
    let mut backorders = Vec::new();
    for row in &data.rows {
        let count = 1 + row.bytes % 20;
        let available = &mut stock[row.tenant as usize];
        if row.status == 201 {
            *available += count;
            restocked += count;
        } else if *available >= count {
            *available -= count;
            sold += count;
        } else {
            backorders.push(row.id);
        }
    }
    assert_eq!(stock.iter().sum::<u32>() + sold, 64 * 24 + restocked);
    digest((stock, backorders))
}
