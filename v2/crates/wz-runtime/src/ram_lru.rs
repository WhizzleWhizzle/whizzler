//! Byte-bounded RAM staging for WFC6. Small tiers retain global LRU ordering.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::content_cache::CacheKey;
use crate::hash::Digest;

/// Statistics for the optional in-RAM LRU staging tier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RamLruStats {
    pub entries: usize,
    pub used_bytes: usize,
    pub max_bytes: usize,
    pub evictions: u64,
}

#[derive(Debug, Default)]
struct RamLruInner {
    max_bytes: usize,
    used_bytes: usize,
    next_stamp: u64,
    evictions: u64,
    entries: HashMap<CacheKey, (u64, Arc<[u8]>)>,
    recency: BTreeMap<u64, CacheKey>,
}

impl RamLruInner {
    fn get(&mut self, key: CacheKey) -> Option<Arc<[u8]>> {
        let (stamp, value) = self.entries.get_mut(&key)?;
        self.recency.remove(stamp);
        self.next_stamp = self.next_stamp.wrapping_add(1);
        *stamp = self.next_stamp;
        self.recency.insert(*stamp, key);
        Some(Arc::clone(value))
    }

    fn touch(&mut self, key: CacheKey) -> u64 {
        self.next_stamp = self.next_stamp.wrapping_add(1);
        self.recency.insert(self.next_stamp, key);
        self.next_stamp
    }

    fn evict_to(&mut self, limit: usize) {
        while self.used_bytes > limit {
            let Some((_, key)) = self.recency.pop_first() else { break };
            let (_, value) = self.entries.remove(&key).unwrap();
            self.used_bytes -= value.len();
            self.evictions += 1;
        }
    }
}

/// The shard count stays fixed on resize so every key keeps its original owner.
#[derive(Debug)]
pub struct RamLruTier {
    shards: Box<[Mutex<RamLruInner>]>,
    entry_count: AtomicUsize,
}

fn budget(bytes: usize, count: usize, index: usize) -> usize {
    bytes / count + usize::from(index < bytes % count)
}

impl RamLruTier {
    pub fn new(max_bytes: usize) -> Self {
        let count = if max_bytes < 1024 * 1024 { 1 } else { 16 };
        let shards = (0..count)
            .map(|i| Mutex::new(RamLruInner {
                max_bytes: budget(max_bytes, count, i),
                ..RamLruInner::default()
            }))
            .collect();
        Self { shards, entry_count: AtomicUsize::new(0) }
    }

    fn lock(&self, i: usize) -> MutexGuard<'_, RamLruInner> {
        self.shards[i].lock().unwrap_or_else(|e| e.into_inner())
    }

    fn shard(&self, id: u32, key: &Digest) -> MutexGuard<'_, RamLruInner> {
        self.lock(usize::from(key[0] ^ id as u8) & (self.shards.len() - 1))
    }

    pub fn get(&self, id: u32, key: Digest) -> Option<Arc<[u8]>> {
        if self.entry_count.load(Ordering::Acquire) == 0 {
            return None;
        }
        self.shard(id, &key).get((id, key))
    }

    /// Oversized values leave the shard's existing entries untouched.
    pub fn put(&self, id: u32, key: Digest, value: impl Into<Arc<[u8]>>) -> bool {
        let value = value.into();
        let mut shard = self.shard(id, &key);
        if shard.max_bytes == 0 || value.len() > shard.max_bytes {
            return false;
        }
        let key = (id, key);
        let before = shard.entries.len();
        if let Some((stamp, old)) = shard.entries.remove(&key) {
            shard.recency.remove(&stamp);
            shard.used_bytes -= old.len();
        }
        let limit = shard.max_bytes - value.len();
        shard.evict_to(limit);
        let stamp = shard.touch(key);
        shard.used_bytes += value.len();
        shard.entries.insert(key, (stamp, value));
        let after = shard.entries.len();
        if after > before {
            self.entry_count.fetch_add(after - before, Ordering::Release);
        } else if after < before {
            self.entry_count.fetch_sub(before - after, Ordering::Release);
        }
        true
    }

    // Always take locks in index order for whole-tier operations.
    fn lock_all(&self) -> Vec<MutexGuard<'_, RamLruInner>> {
        (0..self.shards.len()).map(|i| self.lock(i)).collect()
    }

    pub fn clear(&self) {
        let mut shards = self.lock_all();
        for shard in &mut shards {
            shard.entries.clear();
            shard.recency.clear();
            shard.used_bytes = 0;
        }
        self.entry_count.store(0, Ordering::Release);
    }

    pub fn set_max_bytes(&self, max_bytes: usize) {
        let mut shards = self.lock_all();
        let mut entries = 0;
        for (i, shard) in shards.iter_mut().enumerate() {
            let limit = budget(max_bytes, self.shards.len(), i);
            shard.max_bytes = limit;
            shard.evict_to(limit);
            entries += shard.entries.len();
        }
        self.entry_count.store(entries, Ordering::Release);
    }

    pub fn stats(&self) -> RamLruStats {
        let mut stats = RamLruStats::default();
        for shard in self.lock_all() {
            stats.entries += shard.entries.len();
            stats.used_bytes += shard.used_bytes;
            stats.max_bytes += shard.max_bytes;
            stats.evictions += shard.evictions;
        }
        stats
    }

    /// Interleave MRU lists so a capped snapshot does not favor low shard indices.
    pub(crate) fn snapshot_mru_order(&self, namespace: Option<u32>) -> Vec<(CacheKey, Arc<[u8]>)> {
        let mut lists = Vec::new();
        let mut total = 0;
        for i in 0..self.shards.len() {
            let shard = self.lock(i);
            let mut list = Vec::new();
            for key in shard.recency.values() {
                if namespace.is_none_or(|ns| key.0 == ns) {
                    list.push((*key, Arc::clone(&shard.entries[key].1)));
                }
            }
            total += list.len();
            lists.push(list);
        }
        let mut entries = Vec::with_capacity(total);
        while entries.len() < total {
            entries.extend(lists.iter_mut().filter_map(Vec::pop));
        }
        entries
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_get_does_not_take_the_shard_lock() {
        let tier = RamLruTier::new(20);
        assert_eq!(tier.shards.len(), 1);
        std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::channel();
            let _held = tier.lock(0);
            let tier = &tier;
            scope.spawn(move || tx.send(tier.get(0, [0; 32])).unwrap());
            assert!(rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap().is_none());
        });
    }

    #[test]
    fn concurrent_insert_replace_and_read() {
        let tier = RamLruTier::new(1024 * 1024);
        assert_eq!(tier.shards.len(), 16);
        std::thread::scope(|scope| {
            for id in 0..16 {
                let tier = &tier;
                scope.spawn(move || {
                    for n in 0..64 {
                        let key = [n; 32];
                        assert!(tier.put(id, key, vec![n]));
                        assert!(tier.put(id, key, vec![n; 2]));
                        assert_eq!(&*tier.get(id, key).unwrap(), &[n; 2]);
                    }
                });
            }
        });
        assert_eq!(tier.entry_count.load(Ordering::Acquire), 1024);
        assert_eq!(tier.stats().used_bytes, 2048);
        assert_eq!(tier.snapshot_mru_order(Some(3)).len(), 64);
        tier.clear();
        assert_eq!(tier.entry_count.load(Ordering::Acquire), 0);
    }

    #[test]
    fn shrinking_evicts_the_oldest_in_each_shard() {
        let tier = RamLruTier::new(1024 * 1024);
        for i in 0..32 {
            assert!(tier.put(0, [i; 32], vec![i; 64]));
        }
        tier.set_max_bytes(1025);
        assert_eq!(tier.stats().max_bytes, 1025);
        assert_eq!(tier.stats().evictions, 16);
        for i in 0..16 {
            assert!(tier.get(0, [i; 32]).is_none());
            assert!(tier.get(0, [i + 16; 32]).is_some());
        }
        tier.set_max_bytes(0);
        assert_eq!(tier.entry_count.load(Ordering::Acquire), 0);
        assert!(!tier.put(0, [0; 32], vec![0]));
    }
}
