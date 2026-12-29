use crate::fixture::{Event, digest, events};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};

pub struct Input {
    rows: Vec<Event>,
    index: BTreeMap<(u32, u64), u32>,
    paths: Vec<String>,
    left: Vec<(u32, u64)>,
    right: Vec<(u32, u64)>,
}

pub fn prepare(seed: u32) -> Input {
    let rows = events(seed);
    let index = rows.iter().map(|r| ((r.tenant, r.id), r.bytes)).collect();
    let mut paths: Vec<_> = rows.iter().map(|r| r.path.clone()).collect();
    paths.sort_unstable();
    let (mut left, mut right): (Vec<_>, Vec<_>) = rows
        .iter()
        .map(|r| (r.latency, r.id))
        .partition(|&(_, id)| id % 2 == 0);
    left.sort_unstable();
    right.sort_unstable();
    Input {
        rows,
        index,
        paths,
        left,
        right,
    }
}

pub fn range_scan(data: &Input) -> u64 {
    let mut totals = Vec::new();
    for row in &data.rows {
        let first = (row.tenant, row.id.saturating_sub(64));
        let last = (row.tenant, row.id);
        let total = data
            .index
            .range(first..=last)
            .map(|(_, &bytes)| bytes)
            .sum::<u32>();
        assert!(total >= row.bytes);
        totals.push(total);
    }
    digest(totals)
}

pub fn hash_join(data: &Input) -> u64 {
    let plans: HashMap<_, _> = (0..24).map(|tenant| (tenant, tenant % 4)).collect();
    let mut bytes = [0u64; 4];
    for r in &data.rows {
        let plan = plans[&r.tenant];
        bytes[plan as usize] += u64::from(r.bytes);
    }
    assert_eq!(
        bytes.iter().sum::<u64>(),
        data.rows.iter().map(|r| u64::from(r.bytes)).sum::<u64>()
    );
    digest(bytes)
}

pub fn ttl(data: &Input) -> u64 {
    let mut expires = BinaryHeap::new();
    let mut live = HashMap::new();
    let mut expired = Vec::new();
    for (now, r) in data.rows.iter().enumerate() {
        while let Some(&Reverse((end, key))) = expires.peek() {
            if end > now {
                break;
            }
            expires.pop();
            // A later write can replace an entry before its expiry.
            if live.get(&key) == Some(&end) {
                live.remove(&key);
                expired.push((end, key));
            }
        }
        let end = now + 1 + r.latency as usize % 32;
        live.insert(r.tenant, end);
        expires.push(Reverse((end, r.tenant)));
    }
    assert!(live.values().all(|&end| end >= data.rows.len()));
    digest((expired, live.len()))
}

pub fn lru(data: &Input) -> u64 {
    let mut recency = VecDeque::new();
    let mut hits = Vec::new();
    for r in &data.rows {
        let position = recency.iter().position(|&key| key == r.tenant);
        if let Some(i) = position {
            recency.remove(i);
        } else if recency.len() == 8 {
            recency.pop_back();
        }
        recency.push_front(r.tenant);
        hits.push(position);
    }
    assert!(recency.len() <= 8);
    digest((recency, hits))
}

pub fn inverted_index(data: &Input) -> u64 {
    let mut postings: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for r in &data.rows {
        for term in r.path.split('/').filter(|s| !s.is_empty()) {
            postings.entry(term).or_default().push(r.id);
        }
    }
    assert_eq!(postings["v1"].len(), data.rows.len());
    digest(postings)
}

pub fn prefix(data: &Input) -> u64 {
    let mut matches = Vec::new();
    for r in &data.rows {
        let prefix = &r.path[..r.path.len() - 1];
        let start = data.paths.partition_point(|path| path.as_str() < prefix);
        let count = data.paths[start..]
            .iter()
            .take_while(|p| p.starts_with(prefix))
            .count();
        assert!(count > 0);
        matches.push((start, count));
    }
    digest(matches)
}

pub fn top_k(data: &Input) -> u64 {
    let mut heap = BinaryHeap::new();
    for r in &data.rows {
        heap.push(Reverse((r.bytes, r.id)));
        if heap.len() > 16 {
            heap.pop();
        }
    }
    let largest = heap.into_sorted_vec();
    assert_eq!(
        largest[0].0.0,
        data.rows.iter().map(|r| r.bytes).max().unwrap()
    );
    digest(largest)
}

pub fn sorted_merge(data: &Input) -> u64 {
    let mut left = data.left.iter().peekable();
    let mut right = data.right.iter().peekable();
    let mut merged = Vec::with_capacity(data.rows.len());
    while let (Some(a), Some(b)) = (left.peek(), right.peek()) {
        merged.push(if a < b { left.next() } else { right.next() }.unwrap());
    }
    merged.extend(left);
    merged.extend(right);
    assert_eq!(merged.len(), data.rows.len());
    assert!(merged.is_sorted());
    digest(merged)
}

pub fn latest_version(data: &Input) -> u64 {
    let mut latest = BTreeMap::new();
    for &(_, id) in data.left.iter().chain(&data.right) {
        let row = &data.rows[(id - data.rows[0].id) as usize];
        let entry = latest.entry(row.tenant).or_insert(row);
        if entry.id < row.id {
            *entry = row;
        }
    }
    assert!(data.rows.iter().all(|r| latest[&r.tenant].id >= r.id));
    digest(latest)
}

pub fn bitmap(data: &Input) -> u64 {
    let words = data.rows.len().div_ceil(64);
    let mut slow = vec![0u64; words];
    let mut failed = vec![0u64; words];
    for (i, r) in data.rows.iter().enumerate() {
        let bit = 1u64 << (i % 64);
        if r.latency > 500 {
            slow[i / 64] |= bit;
        }
        if r.status >= 400 {
            failed[i / 64] |= bit;
        }
    }
    let result: Vec<_> = slow.iter().zip(failed).map(|(a, b)| a & b).collect();
    assert_eq!(
        result.iter().map(|word| word.count_ones()).sum::<u32>() as usize,
        data.rows
            .iter()
            .filter(|r| r.latency > 500 && r.status >= 400)
            .count()
    );
    digest(result)
}
