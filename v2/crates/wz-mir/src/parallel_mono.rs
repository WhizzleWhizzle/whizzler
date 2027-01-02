//! Barrier-free work-stealing parallel monomorphization pre-warmer.
//!
//! Stock `rustc_monomorphize::collector::collect_crate_mono_items` only parallelizes
//! across top-level roots via `par_for_each_in(&roots)`. For binary crates (where
//! almost the entire reachable call graph hangs off `main`) and skewed libraries
//! (where one or two large public entrypoints dominate), all remaining threads sit
//! idle while a single worker walks the graph serially and still pays the parallel
//! query lock tax.
//!
//! Before `tcx.collect_and_partition_mono_items(())` runs, this module warms the
//! exact same memoized `rustc` queries in parallel across the compiler's existing
//! Rayon pool using lock-free, stack-allocated binary work-stealing (`par_join`):
//! 1. Pre-loads `tcx.upstream_monomorphizations(())` once on the calling thread to
//!    eliminate multi-worker `QueryBlocked` pileups on upstream `.rmeta` decoding.
//! 2. Collects the crate's non-generic reachable function roots (`entry_fn` plus
//!    reachable non-generic free/associated functions).
//! 3. Expands reachable `CollectionMode::UsedItems` instances without wave barriers,
//!    warming `tcx.items_of_instance`, `tcx.symbol_name`, and `tcx.size_estimate`
//!    concurrently while deduplicating through a 64-shard cache-line-aligned set.
//!
//! Soundness and parity invariants:
//! - Only memoized read-only `tcx` queries are invoked; stock
//!   `collect_and_partition_mono_items` still constructs the authoritative `UsageMap`,
//!   evaluates `CollectionMode::MentionedItems`, runs target checks, and partitions
//!   CGUs deterministically.
//! - On any normalization error, diagnostic error, or recursion-depth bound hit, the
//!   pre-warmer aborts early without emitting fatal errors so stock `rustc` reports
//!   the exact original spans and diagnostics.
//! - Incremental builds (`tcx.dep_graph.is_fully_enabled()`) are skipped so warm
//!   green `collect_and_partition_mono_items` queries are never forced.

use std::hash::{BuildHasher, Hash};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::Instant;

use rustc_attr_ir::InlineAttr;
#[cfg(not(wz_rustc_1_101_plus))]
use rustc_data_structures::sync::{Lock, par_for_each_in};
use rustc_data_structures::sync::{IntoDynSyncSend, is_dyn_thread_safe};
#[cfg(wz_rustc_1_101_plus)]
use rustc_data_structures::sync::{FromDyn, check_dyn_thread_safe, par_join};
use rustc_hash::{FxBuildHasher, FxHashSet};
use rustc_hir::def::DefKind;
use rustc_hir::def_id::LocalDefId;
use rustc_middle::mono::{CollectionMode, MonoItem, MonoItemPartitions};
use rustc_middle::ty::{Instance, InstanceKind, TyCtxt};
use rustc_middle::util::Providers;

/// Environment kill-switch (`WHIZZLER_PARALLEL_MONO=0`, `false`, `off`, or `no`).
const PARALLEL_MONO_ENV: &str = "WHIZZLER_PARALLEL_MONO";

/// Number of cache-line-aligned shards in [`ShardedSeenSet`]. Must be a power of two.
const SHARD_COUNT: usize = 64;
const SHARD_MASK: usize = SHARD_COUNT - 1;

/// Upper bound on graph traversal depth during pre-warming so infinite generic
/// recursion stops harmlessly and lets stock `rustc` emit `RecursionLimit`.
const MAX_PREWARM_DEPTH_CAP: usize = 128;

/// Upper bound on recursive binary-split depth to guarantee bounded stack usage
/// even on pathologically wide and deep graphs.
const MAX_PAR_SPLIT_DEPTH: usize = 48;

/// Returns `true` when `WHIZZLER_PARALLEL_MONO` explicitly disables pre-warming.
pub(crate) fn parse_parallel_mono_disabled(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        let trimmed = v.trim();
        trimmed == "0"
            || trimmed.eq_ignore_ascii_case("false")
            || trimmed.eq_ignore_ascii_case("off")
            || trimmed.eq_ignore_ascii_case("no")
    })
}

/// Pure-data precondition snapshot for parallel monomorphization pre-warming.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ParallelMonoEligibility {
    pub dyn_thread_safe: bool,
    pub disabled_by_env: bool,
    pub should_codegen: bool,
    pub no_codegen: bool,
    pub dep_graph_enabled: bool,
    pub query_dep_graph: bool,
    pub has_errors: bool,
    /// `-O0` pure `rlib` crates without an entry function already expose many top-level
    /// roots that stock `collect_crate_mono_items` parallelizes directly; pre-warming
    /// them double-walks the mono graph and adds kernel futex overhead across wide builds.
    pub cold_rlib: bool,
}

impl ParallelMonoEligibility {
    /// Returns `true` iff every gate allows pre-warming monomorphization queries.
    pub(crate) fn is_eligible(&self) -> bool {
        self.dyn_thread_safe
            && !self.disabled_by_env
            && self.should_codegen
            && !self.no_codegen
            && !self.dep_graph_enabled
            && !self.query_dep_graph
            && !self.has_errors
            && !self.cold_rlib
    }

    fn from_tcx(tcx: TyCtxt<'_>) -> Self {
        let sess = tcx.sess;
        let is_spine = std::env::var_os("__WHIZZLER_SPINE_UNIT")
            .is_some_and(|v| v == "1" || v == "spine_hub");
        let cold_rlib = sess.opts.optimize == rustc_session::config::OptLevel::No
            && !sess.opts.test
            && !is_spine
            && tcx.entry_fn(()).is_none()
            && crate::rustc_compat::non_rlib_crate_types(tcx.crate_types()).is_empty();
        Self {
            dyn_thread_safe: is_dyn_thread_safe(),
            disabled_by_env: parse_parallel_mono_disabled(
                std::env::var(PARALLEL_MONO_ENV).ok().as_deref(),
            ),
            should_codegen: sess.opts.output_types.should_codegen(),
            no_codegen: sess.opts.unstable_opts.no_codegen,
            dep_graph_enabled: tcx.dep_graph.is_fully_enabled(),
            query_dep_graph: sess.opts.unstable_opts.query_dep_graph,
            has_errors: tcx.dcx().has_errors().is_some(),
            cold_rlib,
        }
    }
}

/// Cache-line-padded mutex shard preventing false sharing between worker threads.
#[repr(align(64))]
struct Shard<T>(Mutex<FxHashSet<T>>);

/// Concurrent deduplication set partitioned into [`SHARD_COUNT`] independent shards.
struct ShardedSeenSet<T> {
    shards: Box<[Shard<T>; SHARD_COUNT]>,
}

impl<T: Eq + Hash> ShardedSeenSet<T> {
    fn new() -> Self {
        let shards: Vec<Shard<T>> = (0..SHARD_COUNT)
            .map(|_| Shard(Mutex::new(FxHashSet::default())))
            .collect();
        let boxed: Box<[Shard<T>; SHARD_COUNT]> = shards
            .into_boxed_slice()
            .try_into()
            .unwrap_or_else(|_| unreachable!("SHARD_COUNT matches Vec length"));
        Self { shards: boxed }
    }

    /// Inserts `item` and returns `true` iff it was not previously present.
    #[inline]
    fn insert(&self, item: T) -> bool {
        let idx = (FxBuildHasher.hash_one(&item) as usize) & SHARD_MASK;
        self.shards[idx]
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(item)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|s| {
                s.0.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .len()
            })
            .sum()
    }
}

/// Result of expanding one node in [`walk_work_stealing`].
enum ExpandOutcome<N> {
    /// Node expanded cleanly into zero or more raw child nodes (not yet deduplicated).
    Children(Vec<N>),
    /// Expansion encountered an error condition; abort remaining traversal cleanly.
    Abort,
}

/// Shared traversal state for [`walk_work_stealing`].
struct WalkState<N> {
    seen: ShardedSeenSet<N>,
    aborted: AtomicBool,
    max_depth: usize,
    max_par_depth: usize,
}

impl<N: Copy + Eq + Hash> WalkState<N> {
    fn new(max_depth: usize, max_par_depth: usize) -> Self {
        Self {
            seen: ShardedSeenSet::new(),
            aborted: AtomicBool::new(false),
            max_depth,
            max_par_depth,
        }
    }

    #[inline]
    fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Relaxed)
    }

    #[inline]
    fn abort(&self) {
        self.aborted.store(true, Ordering::Relaxed);
    }

    fn seed_roots(&self, roots: impl IntoIterator<Item = N>) -> Vec<N> {
        let mut unique = Vec::new();
        for root in roots {
            if self.seen.insert(root) {
                unique.push(root);
            }
        }
        unique
    }
}

/// Zero-overhead fork-join abstraction unifying `rustc`'s `par_join` in production
/// with sequential and `std::thread::scope` runners in unit tests.
trait ForkJoin: Sync {
    fn fork_join<A, B>(&self, left: A, right: B)
    where
        A: FnOnce() + Send,
        B: FnOnce() + Send;
}

/// Barrier-free work-stealing graph traversal parameterized over a [`ForkJoin`] splitter.
///
/// Each node expands immediately; single-child chains execute via a zero-overhead tail
/// loop, while multi-child fan-outs split recursively via `joiner` so idle workers
/// steal newly discovered subtrees without waiting for global wave barriers.
fn walk_slice<N, E, J>(
    state: &WalkState<N>,
    items: &[N],
    depth: usize,
    par_depth: usize,
    expand: &E,
    joiner: &J,
) where
    N: Copy + Eq + Hash + Send + Sync,
    E: Fn(N) -> ExpandOutcome<N> + Sync,
    J: ForkJoin,
{
    if state.is_aborted() || items.is_empty() || depth >= state.max_depth {
        return;
    }
    if items.len() == 1 {
        walk_one(state, items[0], depth, par_depth, expand, joiner);
        return;
    }
    if par_depth >= state.max_par_depth {
        for &item in items {
            if state.is_aborted() {
                return;
            }
            walk_one(state, item, depth, par_depth, expand, joiner);
        }
        return;
    }
    let mid = items.len() / 2;
    let (left, right) = items.split_at(mid);
    let next_par = par_depth + 1;
    joiner.fork_join(
        || walk_slice(state, left, depth, next_par, expand, joiner),
        || walk_slice(state, right, depth, next_par, expand, joiner),
    );
}

fn walk_one<N, E, J>(
    state: &WalkState<N>,
    mut node: N,
    mut depth: usize,
    par_depth: usize,
    expand: &E,
    joiner: &J,
) where
    N: Copy + Eq + Hash + Send + Sync,
    E: Fn(N) -> ExpandOutcome<N> + Sync,
    J: ForkJoin,
{
    loop {
        if state.is_aborted() || depth >= state.max_depth {
            return;
        }
        let raw_children = match expand(node) {
            ExpandOutcome::Children(c) => c,
            ExpandOutcome::Abort => {
                state.abort();
                return;
            }
        };
        if state.is_aborted() {
            return;
        }
        let next_depth = depth + 1;
        if next_depth >= state.max_depth {
            return;
        }
        let mut unseen: Vec<N> = Vec::new();
        for child in raw_children {
            if state.seen.insert(child) {
                unseen.push(child);
            }
        }
        match unseen.len() {
            0 => return,
            1 => {
                node = unseen[0];
                depth = next_depth;
            }
            _ => {
                walk_slice(state, &unseen, next_depth, par_depth, expand, joiner);
                return;
            }
        }
    }
}

/// Computes the effective pre-warm depth limit from the crate's recursion limit.
#[inline]
fn effective_max_depth(recursion_limit: usize) -> usize {
    recursion_limit.clamp(1, MAX_PREWARM_DEPTH_CAP)
}

fn try_push_local_fn_root<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: LocalDefId,
    entry_local: Option<LocalDefId>,
    roots: &mut Vec<Instance<'tcx>>,
) {
    if tcx.generics_of(def_id).requires_monomorphization(tcx) {
        return;
    }
    if matches!(tcx.codegen_fn_attrs(def_id).inline, InlineAttr::Force { .. }) {
        return;
    }
    if entry_local != Some(def_id) && !tcx.is_reachable_non_generic(def_id) {
        return;
    }
    let inst = Instance::mono(tcx, def_id.to_def_id());
    if tcx.should_codegen_locally(inst) && MonoItem::Fn(inst).is_instantiable(tcx) {
        roots.push(inst);
    }
}

fn collect_prewarm_roots<'tcx>(tcx: TyCtxt<'tcx>) -> Vec<Instance<'tcx>> {
    let entry = tcx.entry_fn(());
    let entry_local = entry.and_then(|(id, _)| id.as_local());
    let mut roots = Vec::new();

    if let Some((entry_def_id, _)) = entry {
        let inst = Instance::mono(tcx, entry_def_id);
        if tcx.should_codegen_locally(inst) && MonoItem::Fn(inst).is_instantiable(tcx) {
            roots.push(inst);
        }
    }

    let crate_items = tcx.hir_crate_items(());
    for id in crate_items.free_items() {
        if tcx.def_kind(id.owner_id) == DefKind::Fn {
            try_push_local_fn_root(tcx, id.owner_id.def_id, entry_local, &mut roots);
        }
    }
    for id in crate_items.impl_items() {
        if tcx.def_kind(id.owner_id) == DefKind::AssocFn {
            try_push_local_fn_root(tcx, id.owner_id.def_id, entry_local, &mut roots);
        }
    }

    roots
}

#[inline]
fn expand_mono_instance<'tcx>(
    tcx: TyCtxt<'tcx>,
    inst: Instance<'tcx>,
    visited_counter: Option<&AtomicUsize>,
) -> ExpandOutcome<Instance<'tcx>> {
    if tcx.dcx().has_errors().is_some() {
        return ExpandOutcome::Abort;
    }
    let Ok((used, _mentioned)) = tcx.items_of_instance((inst, CollectionMode::UsedItems)) else {
        return ExpandOutcome::Abort;
    };
    let _ = tcx.symbol_name(inst);
    let _ = tcx.size_estimate(inst);
    if let Some(counter) = visited_counter {
        counter.fetch_add(1, Ordering::Relaxed);
    }
    if tcx.dcx().has_errors().is_some() {
        return ExpandOutcome::Abort;
    }
    let mut children = Vec::new();
    for item in used {
        if let MonoItem::Fn(child) = item.node
            && !matches!(
                child.def,
                InstanceKind::Virtual(..)
                    | InstanceKind::Intrinsic(_)
                    | InstanceKind::LlvmIntrinsic(_)
            )
        {
            children.push(child);
        }
    }
    ExpandOutcome::Children(children)
}

#[cfg(wz_rustc_1_101_plus)]
#[derive(Copy, Clone)]
struct SyncInst<'tcx>(FromDyn<Instance<'tcx>>);

#[cfg(wz_rustc_1_101_plus)]
impl PartialEq for SyncInst<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.into_inner() == other.0.into_inner()
    }
}

#[cfg(wz_rustc_1_101_plus)]
impl Eq for SyncInst<'_> {}

#[cfg(wz_rustc_1_101_plus)]
impl Hash for SyncInst<'_> {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.into_inner().hash(state);
    }
}

#[cfg(wz_rustc_1_101_plus)]
struct RustcParJoin;

#[cfg(wz_rustc_1_101_plus)]
impl ForkJoin for RustcParJoin {
    #[inline]
    fn fork_join<A, B>(&self, left: A, right: B)
    where
        A: FnOnce() + Send,
        B: FnOnce() + Send,
    {
        let left = IntoDynSyncSend(left);
        let right = IntoDynSyncSend(right);
        par_join(
            move || {
                let left = left;
                (left.0)();
            },
            move || {
                let right = right;
                (right.0)();
            },
        );
    }
}

#[cfg(wz_rustc_1_101_plus)]
fn run_parallel_walk<'tcx>(
    tcx: TyCtxt<'tcx>,
    raw_roots: Vec<Instance<'tcx>>,
    max_depth: usize,
    visited_counter: Option<&AtomicUsize>,
) -> (usize, bool) {
    let Some(proof) = check_dyn_thread_safe() else {
        return (0, false);
    };
    let state = WalkState::<SyncInst<'tcx>>::new(max_depth, MAX_PAR_SPLIT_DEPTH);
    let roots = state.seed_roots(raw_roots.into_iter().map(|inst| SyncInst(proof.derive(inst))));
    if roots.is_empty() {
        return (0, false);
    }
    let sync_tcx = proof.derive(tcx);
    let expand = |node: SyncInst<'tcx>| match expand_mono_instance(
        sync_tcx.into_inner(),
        node.0.into_inner(),
        visited_counter,
    ) {
        ExpandOutcome::Children(children) => ExpandOutcome::Children(
            children
                .into_iter()
                .map(|c| SyncInst(proof.derive(c)))
                .collect(),
        ),
        ExpandOutcome::Abort => ExpandOutcome::Abort,
    };
    walk_slice(&state, &roots, 0, 0, &expand, &RustcParJoin);
    (roots.len(), state.is_aborted())
}

#[cfg(not(wz_rustc_1_101_plus))]
fn run_parallel_walk<'tcx>(
    tcx: TyCtxt<'tcx>,
    raw_roots: Vec<Instance<'tcx>>,
    max_depth: usize,
    visited_counter: Option<&AtomicUsize>,
) -> (usize, bool) {
    struct CompatState<'tcx> {
        seen: Lock<FxHashSet<Instance<'tcx>>>,
        aborted: AtomicBool,
        max_depth: usize,
    }
    let state = CompatState {
        seen: Lock::new(FxHashSet::default()),
        aborted: AtomicBool::new(false),
        max_depth,
    };
    let mut roots = Vec::new();
    {
        let mut seen = state.seen.lock();
        for inst in raw_roots {
            if seen.insert(inst) {
                roots.push(inst);
            }
        }
    }
    if roots.is_empty() {
        return (0, false);
    }
    fn walk_compat<'tcx>(
        tcx: TyCtxt<'tcx>,
        state: &CompatState<'tcx>,
        items: &[Instance<'tcx>],
        depth: usize,
        visited_counter: Option<&AtomicUsize>,
    ) {
        if state.aborted.load(Ordering::Relaxed) || items.is_empty() || depth >= state.max_depth {
            return;
        }
        let next_depth = depth + 1;
        let counter = IntoDynSyncSend(visited_counter);
        par_for_each_in(items, |item| {
            let mut cur = **item;
            let mut cur_depth = depth;
            loop {
                if state.aborted.load(Ordering::Relaxed) || cur_depth >= state.max_depth {
                    return;
                }
                let raw = match expand_mono_instance(tcx, cur, counter.0) {
                    ExpandOutcome::Children(c) => c,
                    ExpandOutcome::Abort => {
                        state.aborted.store(true, Ordering::Relaxed);
                        return;
                    }
                };
                let d = cur_depth + 1;
                if d >= state.max_depth {
                    return;
                }
                let mut unseen = Vec::new();
                {
                    let mut seen = state.seen.lock();
                    for child in raw {
                        if seen.insert(child) {
                            unseen.push(child);
                        }
                    }
                }
                match unseen.len() {
                    0 => return,
                    1 => {
                        cur = unseen[0];
                        cur_depth = d;
                    }
                    _ => {
                        if d == next_depth && cur_depth < MAX_PAR_SPLIT_DEPTH {
                            walk_compat(tcx, state, &unseen, d, counter.0);
                        } else {
                            for child in unseen {
                                walk_compat(tcx, state, &[child], d, counter.0);
                            }
                        }
                        return;
                    }
                }
            }
        });
    }
    walk_compat(tcx, &state, &roots, 0, visited_counter);
    (roots.len(), state.aborted.load(Ordering::Relaxed))
}

/// Function-pointer type of `rustc_middle::util::Providers::collect_and_partition_mono_items`.
type CollectAndPartitionProvider = for<'tcx> fn(TyCtxt<'tcx>, ()) -> MonoItemPartitions<'tcx>;

/// Saved stock `rustc` provider captured once before overriding (daemon-safe across compilations).
static STOCK_COLLECT_AND_PARTITION: RwLock<Option<CollectAndPartitionProvider>> = RwLock::new(None);

/// Installs the `collect_and_partition_mono_items` pre-warming wrapper inside
/// `WzCodegenBackend::provide`.
///
/// Running at the query provider boundary ensures pre-warming executes **at most once**
/// right before stock monomorphization actually runs:
/// - For `-O0` `rlib` crates (`share_generics`), pre-warming runs before `.rmeta`
///   encoding triggers collection (unblocking downstream Cargo pipelining earlier and
///   never redundantly re-walking in `codegen_crate`).
/// - For binary, test, build-script, and `-O2`/`-O3` crates, pre-warming runs right
///   before `codegen_crate`'s first collection call.
/// - For warm incremental builds where `collect_and_partition_mono_items` is GREEN,
///   `rustc`'s query cache short-circuits before invoking this provider at all.
pub(crate) fn install_providers(providers: &mut Providers) {
    let current = providers.queries.collect_and_partition_mono_items;
    if !std::ptr::fn_addr_eq(
        current,
        parallel_collect_and_partition as CollectAndPartitionProvider,
    ) && let Ok(mut slot) = STOCK_COLLECT_AND_PARTITION.write()
    {
        *slot = Some(current);
    }
    providers.queries.collect_and_partition_mono_items = parallel_collect_and_partition;
}

fn parallel_collect_and_partition<'tcx>(tcx: TyCtxt<'tcx>, key: ()) -> MonoItemPartitions<'tcx> {
    prewarm(tcx);
    let stock = STOCK_COLLECT_AND_PARTITION
        .read()
        .ok()
        .and_then(|guard| *guard)
        .expect(
            "wz-mir parallel_mono: stock collect_and_partition_mono_items provider must be captured before override",
        );
    stock(tcx, key)
}

/// Pre-warms monomorphization (`items_of_instance`, `symbol_name`, `size_estimate`, and
/// `upstream_monomorphizations`) across `rustc`'s Rayon thread pool before stock
/// `collect_and_partition_mono_items` runs.
pub(crate) fn prewarm<'tcx>(tcx: TyCtxt<'tcx>) {
    if !ParallelMonoEligibility::from_tcx(tcx).is_eligible() {
        return;
    }

    let opt_time = std::env::var_os("WHIZZLER_OPT_TIME").is_some_and(|v| v == "1");
    let start = opt_time.then(Instant::now);

    // Warm upstream monomorphization map once on the calling thread so parallel workers
    // never collide on `QueryBlocked` while decoding upstream rlib metadata.
    let _ = tcx.upstream_monomorphizations(());

    let raw_roots = collect_prewarm_roots(tcx);
    if raw_roots.is_empty() || tcx.dcx().has_errors().is_some() {
        return;
    }

    let max_depth = effective_max_depth(tcx.recursion_limit().0);
    let visited_counter = opt_time.then(|| AtomicUsize::new(0));
    let (root_count, aborted) =
        run_parallel_walk(tcx, raw_roots, max_depth, visited_counter.as_ref());

    if let Some(t0) = start {
        let visited = visited_counter
            .as_ref()
            .map_or(0, |c| c.load(Ordering::Relaxed));
        eprintln!(
            "  stage:parallel_mono    {:8.3} ms {:6} visited  roots: {:5}  aborted: {}",
            t0.elapsed().as_secs_f64() * 1000.0,
            visited,
            root_count,
            aborted,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::thread;

    fn base_eligible() -> ParallelMonoEligibility {
        ParallelMonoEligibility {
            dyn_thread_safe: true,
            disabled_by_env: false,
            should_codegen: true,
            no_codegen: false,
            dep_graph_enabled: false,
            query_dep_graph: false,
            has_errors: false,
            cold_rlib: false,
        }
    }

    #[test]
    fn env_kill_switch_parses_truthy_and_falsy_values() {
        assert!(!parse_parallel_mono_disabled(None));
        assert!(!parse_parallel_mono_disabled(Some("")));
        assert!(!parse_parallel_mono_disabled(Some("1")));
        assert!(!parse_parallel_mono_disabled(Some("true")));
        assert!(!parse_parallel_mono_disabled(Some("on")));
        assert!(parse_parallel_mono_disabled(Some("0")));
        assert!(parse_parallel_mono_disabled(Some(" 0 ")));
        assert!(parse_parallel_mono_disabled(Some("false")));
        assert!(parse_parallel_mono_disabled(Some("FALSE")));
        assert!(parse_parallel_mono_disabled(Some("off")));
        assert!(parse_parallel_mono_disabled(Some("No")));
    }

    #[test]
    fn eligibility_gate_enforces_every_precondition() {
        let base = base_eligible();
        assert!(base.is_eligible());

        let cases: Vec<(&str, fn(&mut ParallelMonoEligibility))> = vec![
            ("not_dyn_thread_safe", |e| e.dyn_thread_safe = false),
            ("disabled_by_env", |e| e.disabled_by_env = true),
            ("no_should_codegen", |e| e.should_codegen = false),
            ("no_codegen", |e| e.no_codegen = true),
            ("dep_graph_enabled", |e| e.dep_graph_enabled = true),
            ("query_dep_graph", |e| e.query_dep_graph = true),
            ("has_errors", |e| e.has_errors = true),
            ("cold_rlib", |e| e.cold_rlib = true),
        ];

        for (name, mutate) in cases {
            let mut e = base;
            mutate(&mut e);
            assert!(
                !e.is_eligible(),
                "gate `{name}` must reject parallel mono pre-warming"
            );
        }
    }

    #[test]
    fn effective_max_depth_clamps_to_safe_bounds() {
        assert_eq!(effective_max_depth(0), 1);
        assert_eq!(effective_max_depth(64), 64);
        assert_eq!(effective_max_depth(128), 128);
        assert_eq!(effective_max_depth(1024), MAX_PREWARM_DEPTH_CAP);
    }

    #[test]
    fn sharded_seen_set_deduplicates_concurrently_without_duplicates() {
        let set = Arc::new(ShardedSeenSet::<u32>::new());
        let unique_inserts = Arc::new(AtomicUsize::new(0));
        let threads = 8;
        let items = 2_000u32;

        thread::scope(|s| {
            for t in 0..threads {
                let set = Arc::clone(&set);
                let unique_inserts = Arc::clone(&unique_inserts);
                s.spawn(move || {
                    for i in 0..items {
                        let key = (i + t * 131) % items;
                        if set.insert(key) {
                            unique_inserts.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
        });

        assert_eq!(unique_inserts.load(Ordering::Relaxed), items as usize);
        assert_eq!(set.len(), items as usize);
    }

    struct SeqJoin;

    impl ForkJoin for SeqJoin {
        fn fork_join<A, B>(&self, left: A, right: B)
        where
            A: FnOnce() + Send,
            B: FnOnce() + Send,
        {
            left();
            right();
        }
    }

    struct ScopedThreadJoin {
        active: AtomicUsize,
        limit: usize,
    }

    impl ForkJoin for ScopedThreadJoin {
        fn fork_join<A, B>(&self, left: A, right: B)
        where
            A: FnOnce() + Send,
            B: FnOnce() + Send,
        {
            if self.active.fetch_add(1, Ordering::Relaxed) < self.limit {
                thread::scope(|s| {
                    s.spawn(right);
                    left();
                });
            } else {
                left();
                right();
            }
            self.active.fetch_sub(1, Ordering::Relaxed);
        }
    }

    struct CountingJoin(AtomicUsize);

    impl ForkJoin for CountingJoin {
        fn fork_join<A, B>(&self, left: A, right: B)
        where
            A: FnOnce() + Send,
            B: FnOnce() + Send,
        {
            self.0.fetch_add(1, Ordering::Relaxed);
            left();
            right();
        }
    }

    #[test]
    fn walk_visits_diamond_dag_and_cycles_exactly_once() {
        // Build a synthetic graph with:
        // - wide fanout from root 0 -> 1..=32
        // - diamond convergence: all 1..=32 -> 100..=103 -> 200
        // - cycle: 200 -> 0 and 200 -> 201 -> 200
        // - tail chain: 201 -> 202 -> 203 -> 204
        // - unreachable node: 999
        let mut graph: HashMap<u32, Vec<u32>> = HashMap::new();
        graph.insert(0, (1..=32).collect());
        for n in 1..=32 {
            graph.insert(n, vec![100, 101, 102, 103]);
        }
        for n in 100..=103 {
            graph.insert(n, vec![200]);
        }
        graph.insert(200, vec![0, 201]);
        graph.insert(201, vec![200, 202]);
        graph.insert(202, vec![203]);
        graph.insert(203, vec![204]);
        graph.insert(204, vec![]);
        graph.insert(999, vec![1000]);

        let state = WalkState::<u32>::new(64, 16);
        let visits: Mutex<HashMap<u32, usize>> = Mutex::new(HashMap::new());
        let roots = state.seed_roots([0, 0]);
        assert_eq!(roots, vec![0]);

        let joiner = ScopedThreadJoin {
            active: AtomicUsize::new(0),
            limit: 6,
        };

        walk_slice(
            &state,
            &roots,
            0,
            0,
            &|node| {
                *visits.lock().unwrap().entry(node).or_insert(0) += 1;
                ExpandOutcome::Children(graph.get(&node).cloned().unwrap_or_default())
            },
            &joiner,
        );

        assert!(!state.is_aborted());
        let visits = visits.into_inner().unwrap();
        let expected_count = 1 + 32 + 4 + 5; // 0, 1..=32, 100..=103, 200..=204
        assert_eq!(visits.len(), expected_count);
        assert!(!visits.contains_key(&999));
        for (&node, &count) in &visits {
            assert_eq!(count, 1, "node {node} must be expanded exactly once");
        }
    }

    #[test]
    fn walk_stops_cleanly_at_max_depth_on_infinite_expansion() {
        let state = WalkState::<u32>::new(12, 8);
        let expanded = AtomicUsize::new(0);
        let roots = state.seed_roots([0]);

        // Every node n spawns n + 1 forever (models infinite generic recursion f::<(T,)>).
        walk_slice(
            &state,
            &roots,
            0,
            0,
            &|node| {
                expanded.fetch_add(1, Ordering::Relaxed);
                ExpandOutcome::Children(vec![node + 1])
            },
            &SeqJoin,
        );

        assert!(!state.is_aborted());
        assert_eq!(expanded.load(Ordering::Relaxed), 12);
    }

    #[test]
    fn walk_aborts_promptly_on_expand_error() {
        let state = WalkState::<u32>::new(64, 8);
        let expanded = AtomicUsize::new(0);
        let roots = state.seed_roots(0..50);

        walk_slice(
            &state,
            &roots,
            0,
            0,
            &|node| {
                expanded.fetch_add(1, Ordering::Relaxed);
                if node == 3 {
                    ExpandOutcome::Abort
                } else if node < 1000 {
                    ExpandOutcome::Children(vec![node + 1000])
                } else {
                    ExpandOutcome::Children(vec![])
                }
            },
            &SeqJoin,
        );

        assert!(state.is_aborted());
        // With left-to-right SeqJoin: roots 0, 1, 2 each expand 2 nodes (root + leaf),
        // then root 3 aborts immediately before roots 4..50 ever run (2*3 + 1 = 7).
        assert_eq!(expanded.load(Ordering::Relaxed), 7);
    }

    #[test]
    fn walk_stops_at_max_depth_on_branching_tree() {
        // Binary tree with depth cap 4: depths 0, 1, 2, 3 => 1 + 2 + 4 + 8 = 15 nodes.
        let state = WalkState::<u32>::new(4, 16);
        let expanded = AtomicUsize::new(0);
        let roots = state.seed_roots([1]);

        walk_slice(
            &state,
            &roots,
            0,
            0,
            &|node| {
                expanded.fetch_add(1, Ordering::Relaxed);
                ExpandOutcome::Children(vec![node * 2, node * 2 + 1])
            },
            &SeqJoin,
        );

        assert!(!state.is_aborted());
        assert_eq!(expanded.load(Ordering::Relaxed), 15);
    }

    #[test]
    fn walk_respects_par_split_depth_cap_on_wide_fanout() {
        // Force sequential fallback immediately (`max_par_depth = 1`) and verify every node visits once.
        let state = WalkState::<u32>::new(16, 1);
        let expanded = AtomicUsize::new(0);
        let roots = state.seed_roots([0]);
        let counting_join = CountingJoin(AtomicUsize::new(0));

        walk_slice(
            &state,
            &roots,
            0,
            0,
            &|node| {
                expanded.fetch_add(1, Ordering::Relaxed);
                if node == 0 {
                    ExpandOutcome::Children((1..=16).collect())
                } else {
                    ExpandOutcome::Children(vec![])
                }
            },
            &counting_join,
        );

        assert_eq!(expanded.load(Ordering::Relaxed), 17);
        assert_eq!(counting_join.0.load(Ordering::Relaxed), 1);
    }
}
