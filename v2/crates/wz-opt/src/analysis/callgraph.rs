//! Module call graph, bottom-up Tarjan SCCs, and `cold_tier` block classification
//! (`06-wz-opt.md` §2.4 & §3.9).

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, EhAux, FuncId, Function, InstFlags, InstId, Module, Opcode, RegionKind,
};

use crate::analysis::cfg::CfgInfo;
use crate::analysis::dom::PostDomTree;
use crate::analysis::loops::LoopForest;

/// A single direct call site in a module's call graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallSite {
    pub caller: FuncId,
    pub block: BlockId,
    pub inst: InstId,
    pub callee: FuncId,
}

/// Directed module call graph with deterministic bottom-up Tarjan SCCs.
#[derive(Clone, Debug, Default)]
pub struct CallGraph {
    /// Direct call sites emitted by each defined caller function.
    pub edges: FxHashMap<FuncId, Vec<CallSite>>,
    /// Strongly connected components of defined functions in bottom-up topological order
    /// (callees appear before their callers).
    pub sccs: Vec<Vec<FuncId>>,
}

impl CallGraph {
    /// Builds the direct call graph (`Call`/`TailCall`/`Invoke`) and bottom-up Tarjan SCCs.
    pub fn compute(module: &Module) -> Self {
        let mut edges: FxHashMap<FuncId, Vec<CallSite>> = FxHashMap::default();
        let mut nodes: Vec<FuncId> = module.functions.iter().map(|f| f.id).collect();
        nodes.sort_unstable();

        for func in &module.functions {
            let mut sites = Vec::new();
            for bb_idx in 0..func.blocks.len() {
                let bb = BlockId::from_usize(bb_idx);
                for inst_id in func.block_insts(bb) {
                    let inst = func.insts[inst_id.index()];
                    if matches!(inst.op, Opcode::Call | Opcode::TailCall | Opcode::Invoke)
                        && let Some(call_data) = func.aux_calls.get(inst.aux as usize)
                        && let CallTarget::Direct(callee) = call_data.target
                    {
                        sites.push(CallSite {
                            caller: func.id,
                            block: bb,
                            inst: inst_id,
                            callee,
                        });
                    }
                }
            }
            edges.insert(func.id, sites);
        }

        let sccs = compute_tarjan_sccs(&nodes, &edges);
        Self { edges, sccs }
    }
}

/// Execution-frequency tier for a basic block (`06-wz-opt.md` §3.9 `cold_tier`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Tier {
    /// Block inside a non-cold natural loop (`loop_depth > 0`).
    Hot,
    /// Ordinary non-cold, non-loop basic block.
    Default,
    /// Unlikely, panic/abort, EH/unwind, or unreachable-post-dominated block.
    Cold,
}

/// Per-block [`Tier`] classification for a [`Function`].
#[derive(Clone, Debug, Default)]
pub struct ColdTierMap {
    pub tiers: Vec<Tier>,
}

impl ColdTierMap {
    /// Classifies every basic block of `func` into `Hot`, `Default`, or `Cold`.
    ///
    /// A block is classified as [`Tier::Cold`] if any of the following hold (`06-wz-opt.md` §3.9):
    /// 1. [`has_cold_body`] holds for the function;
    /// 2. `block.cold` is set (or the block belongs to a `Cold` / `EhScope` region);
    /// 3. The block calls a cold, noreturn, panic, or abort callee (or executes `Trap` / noreturn asm);
    /// 4. The block is post-dominated by a block ending in `Unreachable`;
    /// 5. Every path from the function entry must traverse a conditional branch edge with weight `< 1%`
    ///    or an already-cold block;
    /// 6. The block is an EH pad (`LandingPad`, `CatchSwitch`, `CatchPad`, `CleanupPad`, `Resume`,
    ///    `CatchRet`, `CleanupRet`) or an unwind target (`Invoke`/`CatchSwitch`/`CleanupRet`).
    ///
    /// Non-cold blocks with `loops.loop_depth(bb) > 0` are classified as [`Tier::Hot`];
    /// all other non-cold blocks are classified as [`Tier::Default`].
    pub fn compute(
        func: &Function,
        module: Option<&Module>,
        cfg: &CfgInfo,
        post_dom: &PostDomTree,
        loops: &LoopForest,
    ) -> Self {
        Self::compute_with_cold_set(func, module, None, cfg, post_dom, loops)
    }

    /// Same as [`ColdTierMap::compute`], but consults a precomputed `cold_or_noreturn`
    /// function-ID set when provided (enabling parallel execution while `module.functions`
    /// is moved out of `module`).
    pub fn compute_with_cold_set(
        func: &Function,
        module: Option<&Module>,
        cold_or_noreturn: Option<&FxHashSet<FuncId>>,
        cfg: &CfgInfo,
        post_dom: &PostDomTree,
        loops: &LoopForest,
    ) -> Self {
        let n = func.blocks.len();
        if n == 0 {
            return Self { tiers: Vec::new() };
        }
        if has_cold_body(func) || func.pgo_entry_count == Some(0) {
            return Self {
                tiers: vec![Tier::Cold; n],
            };
        }
        let has_pgo = func.pgo_entry_count.is_some();

        let mut hard_cold = vec![false; n];
        let mut callee_cold = vec![false; n];
        let mut unreachable_blocks: Vec<BlockId> = Vec::new();

        // Pass 1: direct block metadata, regions, instructions, unwind targets, and Unreachable exits.
        for bb_idx in 0..n {
            let bb = BlockId::from_usize(bb_idx);
            let blk = &func.blocks[bb_idx];

            if blk.cold
                || is_in_cold_or_eh_region(func, blk.region)
                || (has_pgo && func.pgo_block_count(bb) == Some(0))
            {
                hard_cold[bb_idx] = true;
            }

            for inst_id in func.block_insts(bb) {
                let inst = func.insts[inst_id.index()];
                let ops = func.inst_raw_operands(&inst);

                if inst.op.is_eh_pad()
                    || matches!(
                        inst.op,
                        Opcode::Resume | Opcode::CatchRet | Opcode::CleanupRet | Opcode::Trap
                    )
                {
                    hard_cold[bb_idx] = true;
                }

                // Mark unwind destinations of terminators as directly cold.
                match inst.op {
                    Opcode::Invoke => {
                        if let Some(&unwind_raw) = ops.get(1) {
                            let unwind_bb = BlockId::new(unwind_raw);
                            if unwind_bb.is_valid() && unwind_bb.index() < n {
                                hard_cold[unwind_bb.index()] = true;
                            }
                        }
                    }
                    Opcode::CatchSwitch => {
                        if let Some(EhAux::CatchSwitch {
                            handlers,
                            unwind_dest,
                            ..
                        }) = func.aux_eh.get(inst.aux as usize)
                        {
                            for &h in handlers {
                                if h.is_valid() && h.index() < n {
                                    hard_cold[h.index()] = true;
                                }
                            }
                            if let Some(u) = *unwind_dest
                                && u.is_valid()
                                && u.index() < n
                            {
                                hard_cold[u.index()] = true;
                            }
                        }
                    }
                    Opcode::CleanupRet if inst.flags.contains(InstFlags::HAS_UNWIND_DEST) => {
                        if let Some(&unwind_raw) = ops.get(1) {
                            let unwind_bb = BlockId::new(unwind_raw);
                            if unwind_bb.is_valid() && unwind_bb.index() < n {
                                hard_cold[unwind_bb.index()] = true;
                            }
                        }
                    }
                    Opcode::Call | Opcode::TailCall => {}
                    Opcode::InlineAsm | Opcode::InlineAsmBr => {
                        if let Some(asm) = func.aux_asm.get(inst.aux as usize)
                            && asm.options.noreturn
                        {
                            hard_cold[bb_idx] = true;
                        }
                    }
                    _ => {}
                }

                // Check direct calls (Call / TailCall / Invoke) for cold/noreturn/panic/abort callees.
                // Record these separately from `hard_cold` so a returning `#[cold]` one-time init call
                // (e.g., `VecDeque::grow` or `RawVec::grow_one` on an unconditional path before a hot
                // loop) stays `Tier::Cold` itself without poisoning every subsequent hot loop in Pass 3.
                if matches!(inst.op, Opcode::Call | Opcode::TailCall | Opcode::Invoke)
                    && let Some(call_data) = func.aux_calls.get(inst.aux as usize)
                    && let CallTarget::Direct(callee) = call_data.target
                    && cold_or_noreturn.map_or_else(
                        || is_cold_or_noreturn_callee(module, callee),
                        |set| set.contains(&callee),
                    )
                {
                    callee_cold[bb_idx] = true;
                }
            }

            // Record reachable blocks ending in `Unreachable`.
            if cfg.is_reachable(bb)
                && blk.last_inst.is_valid()
                && let Some(term) = func.insts.get(blk.last_inst.index())
                && term.op == Opcode::Unreachable
            {
                hard_cold[bb_idx] = true;
                unreachable_blocks.push(bb);
            }
        }

        // Pass 2: blocks post-dominated by any reachable `Unreachable` block are hard-cold.
        // Walk descendants directly in the post-dominator tree in O(B + U) instead of O(B * U).
        if !unreachable_blocks.is_empty() {
            let mut pdom_vis = vec![false; n];
            let mut stack: Vec<BlockId> = Vec::with_capacity(unreachable_blocks.len());
            for &u in &unreachable_blocks {
                if u.index() < n && !pdom_vis[u.index()] {
                    pdom_vis[u.index()] = true;
                    stack.push(u);
                }
            }
            while let Some(cur) = stack.pop() {
                for &child in post_dom.children(cur) {
                    let ci = child.index();
                    if ci < n && !pdom_vis[ci] {
                        pdom_vis[ci] = true;
                        if cfg.is_reachable(child) {
                            hard_cold[ci] = true;
                        }
                        stack.push(child);
                    }
                }
            }
        }

        // Pass 3: warm-path BFS from entry `bb0`, excluding hard-cold blocks and `< 1%`
        // conditional branch edges. Returning `#[cold]` call blocks do not block reachability
        // to their normal continuation (their unwind edges are already `hard_cold`).
        let mut warm = vec![false; n];
        if !hard_cold[0] {
            let mut queue = VecDeque::new();
            warm[0] = true;
            queue.push_back(BlockId::new(0));

            while let Some(u) = queue.pop_front() {
                for &v in cfg.succs(u) {
                    if v.is_invalid() || v.index() >= n {
                        continue;
                    }
                    if warm[v.index()] || hard_cold[v.index()] {
                        continue;
                    }
                    if is_cold_branch_edge(func, u, v) {
                        continue;
                    }
                    warm[v.index()] = true;
                    queue.push_back(v);
                }
            }
        }

        // Pass 4: assign final tiers.
        let mut tiers = vec![Tier::Default; n];
        for (bb_idx, tier_slot) in tiers.iter_mut().enumerate() {
            let bb = BlockId::from_usize(bb_idx);
            if !warm[bb_idx] || hard_cold[bb_idx] || callee_cold[bb_idx] {
                *tier_slot = Tier::Cold;
            } else if has_pgo {
                if func
                    .pgo_block_count(bb)
                    .is_some_and(|c| c >= crate::passes::pgo_util::PGO_HOT_BLOCK_THRESHOLD)
                {
                    *tier_slot = Tier::Hot;
                } else {
                    *tier_slot = Tier::Default;
                }
            } else if loops.loop_depth(bb) > 0 {
                *tier_slot = Tier::Hot;
            } else {
                *tier_slot = Tier::Default;
            }
        }

        Self { tiers }
    }

    /// Returns the classified [`Tier`] for `bb` (`Tier::Default` if out of bounds).
    #[inline]
    pub fn tier(&self, bb: BlockId) -> Tier {
        if bb.is_invalid() {
            return Tier::Default;
        }
        self.tiers.get(bb.index()).copied().unwrap_or(Tier::Default)
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Iterative Tarjan's strongly connected components algorithm producing SCCs in deterministic
/// bottom-up topological order (callees before callers).
fn compute_tarjan_sccs(
    nodes: &[FuncId],
    edges: &FxHashMap<FuncId, Vec<CallSite>>,
) -> Vec<Vec<FuncId>> {
    let n = nodes.len();
    if n == 0 {
        return Vec::new();
    }

    let mut id_to_idx: FxHashMap<FuncId, usize> = FxHashMap::default();
    for (idx, &fid) in nodes.iter().enumerate() {
        id_to_idx.insert(fid, idx);
    }

    // Build deduplicated deterministic adjacency list restricted to defined module functions
    // using a reusable timestamp array (`O(V + E)` instead of `O(deg^2)`).
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut seen: Vec<u32> = vec![0; n];
    let mut stamp: u32 = 0;
    for (u, &fid) in nodes.iter().enumerate() {
        if let Some(sites) = edges.get(&fid) {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                seen.fill(0);
                stamp = 1;
            }
            for site in sites {
                if let Some(&v) = id_to_idx.get(&site.callee)
                    && seen[v] != stamp
                {
                    seen[v] = stamp;
                    adj[u].push(v);
                }
            }
        }
    }

    let mut next_index: u32 = 0;
    let mut index = vec![u32::MAX; n];
    let mut lowlink = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::with_capacity(n);
    let mut call_stack: Vec<(usize, usize)> = Vec::new();
    let mut sccs: Vec<Vec<FuncId>> = Vec::new();

    for start in 0..n {
        if index[start] != u32::MAX {
            continue;
        }
        index[start] = next_index;
        lowlink[start] = next_index;
        next_index += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;
        call_stack.push((start, 0));

        while let Some((u, edge_pos)) = call_stack.last_mut() {
            if *edge_pos < adj[*u].len() {
                let v = adj[*u][*edge_pos];
                *edge_pos += 1;
                if index[v] == u32::MAX {
                    index[v] = next_index;
                    lowlink[v] = next_index;
                    next_index += 1;
                    tarjan_stack.push(v);
                    on_stack[v] = true;
                    call_stack.push((v, 0));
                } else if on_stack[v] {
                    lowlink[*u] = lowlink[*u].min(index[v]);
                }
            } else {
                let u = *u;
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[u]);
                }
                if lowlink[u] == index[u] {
                    let mut scc = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        scc.push(nodes[w]);
                        if w == u {
                            break;
                        }
                    }
                    scc.sort_unstable();
                    sccs.push(scc);
                }
            }
        }
    }

    sccs
}

fn is_in_cold_or_eh_region(func: &Function, mut region: wz_ir::RegionId) -> bool {
    for _ in 0..64 {
        if region.is_invalid() {
            return false;
        }
        let Some(reg) = func.regions.get(region.index()) else {
            return false;
        };
        if matches!(reg.kind, RegionKind::Cold | RegionKind::EhScope { .. }) {
            return true;
        }
        if reg.parent == region {
            return false;
        }
        region = reg.parent;
    }
    false
}

/// Whether the code inside `func` is as rare as a call to it.
///
/// `cold` describes the calls to a function: they are laid out away from the hot path and never
/// inlined into it. A cold function that comes back, by a `Return` or a guaranteed tail call, is
/// a slow path of a longer computation rather than an error exit. It may run often enough to be
/// worth telling its own hot paths from its cold ones, so its body is optimised like ordinary
/// code. A single block has no paths to tell apart.
pub fn has_cold_body(func: &Function) -> bool {
    func.meta.cold && (func.blocks.len() < 2 || !comes_back(func))
}

fn comes_back(func: &Function) -> bool {
    func.blocks.iter().any(|block| {
        block.last_inst.is_valid()
            && matches!(
                func.insts[block.last_inst.index()].op,
                Opcode::TailCall | Opcode::Return
            )
    })
}

/// Precomputes the set of all defined and extern `FuncId`s in `module` that are
/// cold, noreturn, or match a cold/panic/abort symbol name.
pub fn compute_cold_or_noreturn_funcs(module: &Module) -> FxHashSet<FuncId> {
    let mut out = FxHashSet::default();
    for func in &module.functions {
        if func.meta.cold || is_defined_noreturn(func) || is_cold_symbol_name(&func.name) {
            out.insert(func.id);
        }
    }
    for ef in &module.extern_funcs {
        if is_cold_symbol_name(&ef.name) {
            out.insert(ef.id);
        }
    }
    out
}

fn is_cold_or_noreturn_callee(module: Option<&Module>, callee: FuncId) -> bool {
    let Some(m) = module else {
        return false;
    };

    if let Some(callee_fn) = m.defined_func(callee)
        && (callee_fn.meta.cold || is_defined_noreturn(callee_fn))
    {
        return true;
    }

    if let Some(name) = m.func_name(callee)
        && is_cold_symbol_name(name)
    {
        return true;
    }

    false
}

/// Returns `true` if `func` has a non-empty body that contains no `Return`/`TailCall` terminator
/// and has at least one `Unreachable`, `Trap`, or `Resume` terminator.
fn is_defined_noreturn(func: &Function) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut has_abort_term = false;
    for blk in &func.blocks {
        if blk.last_inst.is_invalid() {
            continue;
        }
        if let Some(term) = func.insts.get(blk.last_inst.index()) {
            match term.op {
                Opcode::Return | Opcode::TailCall => return false,
                Opcode::Unreachable | Opcode::Trap | Opcode::Resume => {
                    has_abort_term = true;
                }
                _ => {}
            }
        }
    }
    has_abort_term
}

fn is_cold_symbol_name(name: &str) -> bool {
    name.contains("panic")
        || name.contains("abort")
        || name.contains("_Unwind_")
        || name.contains("begin_unwind")
        || name.contains("rust_eh_")
        || name.contains("assert_fail")
        || name.contains("handle_alloc_error")
        || ((name.contains("raw_vec") || name.contains("RawVec")) && name.contains("handle_error"))
        || name.contains("slice_index_fail")
        || name.contains("slice_end_index_len_fail")
        || name.contains("slice_start_index_len_fail")
        || name.contains("capacity_overflow")
        || name.contains("unwrap_failed")
        || name.contains("expect_failed")
        || name.contains("unreachable_default_msg")
        || name.contains("drop_slow")
        || name.contains("grow_one")
        || name.contains("grow_amortized")
        || name.contains("finish_grow")
        || name.contains("do_reserve_and_handle")
        || name.contains("reserve_one_unchecked")
        || (name.contains("try_grow") && (name.contains("smallvec") || name.contains("SmallVec")))
        || name.contains("reserve_rehash")
        || (name.contains("reserve_inner") && (name.contains("bytes_mut") || name.contains("BytesMut")))
        || name.contains("get_or_init_slow")
        || name.contains("is_zero_slow_path")
        || name.contains("duplicate_field")
        || name.contains("missing_field")
        || name.contains("invalid_type")
        || name.contains("invalid_value")
        || name.contains("invalid_length")
        || name.contains("unknown_field")
        || name.contains("unknown_variant")
        || name.contains("peek_error")
        || name.contains("fix_position")
        || name.contains("position_of_index")
        || ((name.contains("5Error") || name.contains("Error::"))
            && (name.contains("6syntax") || name.contains("2io") || name.contains("6custom")))
        || (name.contains("12Deserializer") && name.contains("5error"))
        || (name.contains("4Once") && (name.contains("4call") || name.contains("15call_once_force")))
        || (name.contains("LazyLock") && name.contains("5force"))
        || matches!(name, "exit" | "_exit" | "_Exit")
        || name.ends_with("::exit")
}

/// Returns `true` if `pred` terminates with a conditional `Branch` whose weight metadata
/// assigns `< 1%` probability to edge `pred -> target`.
fn is_cold_branch_edge(func: &Function, pred: BlockId, target: BlockId) -> bool {
    if func.pgo_entry_count.is_some() && !func.pgo_edge_counts.is_empty() {
        let mut total: u64 = 0;
        let mut edge_cnt: Option<u64> = None;
        for &(s, d, c) in &func.pgo_edge_counts {
            if s == pred {
                total = total.saturating_add(c);
                if d == target {
                    edge_cnt = Some(edge_cnt.unwrap_or(0).saturating_add(c));
                }
            }
        }
        if let Some(ec) = edge_cnt
            && total > 0
        {
            return ec == 0 || ec.saturating_mul(100) < total;
        }
    }
    let Some((true_w, false_w)) = func.branch_weight(pred) else {
        return false;
    };
    let total = u64::from(true_w) + u64::from(false_w);
    if total == 0 {
        return false;
    }
    let Some(blk) = func.blocks.get(pred.index()) else {
        return false;
    };
    if blk.last_inst.is_invalid() {
        return false;
    }
    let Some(term) = func.insts.get(blk.last_inst.index()) else {
        return false;
    };
    if term.op != Opcode::Branch {
        return false;
    }
    let ops = func.inst_raw_operands(term);
    if ops.len() < 3 {
        return false;
    }
    let then_bb = BlockId::new(ops[1]);
    let else_bb = BlockId::new(ops[2]);

    let mut edge_w: u64 = 0;
    if then_bb == target {
        edge_w += u64::from(true_w);
    }
    if else_bb == target {
        edge_w += u64::from(false_w);
    }

    edge_w.saturating_mul(100) < total
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        EhClause, FunctionMeta, ModuleBuilder, Signature, TypeId, verify_module,
    };
    use wz_target::{CallingConv, TargetSpec};

    use super::*;
    use crate::analysis::cfg::CfgInfo;
    use crate::analysis::dom::{DomTree, PostDomTree};
    use crate::analysis::loops::LoopForest;

    fn test_target() -> TargetSpec {
        TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap()
    }

    #[test]
    fn callgraph_bottom_up_tarjan_sccs() {
        let mut mb = ModuleBuilder::new(test_target());
        let fa = mb.declare_function("a", vec![], vec![], CallingConv::Rust);
        let fb_id = mb.declare_function("b", vec![], vec![], CallingConv::Rust);
        let fc = mb.declare_function("c", vec![], vec![], CallingConv::Rust);

        // a <-> b (mutually recursive), b -> c (leaf)
        {
            let mut fb = mb.build_function(fa);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.call(fb_id, &[], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }
        {
            let mut fb = mb.build_function(fb_id);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.call(fa, &[], TypeId::VOID, None, None);
            fb.tail_call(fc, &[], None);
            fb.finish();
        }
        {
            let mut fb = mb.build_function(fc);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.ret(&[]);
            fb.finish();
        }

        let module = mb.finish();
        verify_module(&module).unwrap();

        let cg = CallGraph::compute(&module);
        assert_eq!(cg.edges[&fa].len(), 1);
        assert_eq!(cg.edges[&fb_id].len(), 2);
        assert_eq!(cg.edges[&fc].len(), 0);
        // Bottom-up: leaf `c` comes BEFORE mutually recursive SCC `[a, b]`.
        assert_eq!(cg.sccs, vec![vec![fc], vec![fa, fb_id]]);
    }

    #[test]
    fn callgraph_tarjan_sccs_dedups_repeated_edges_deterministically() {
        let mut mb = ModuleBuilder::new(test_target());
        let fa = mb.declare_function("a", vec![], vec![], CallingConv::Rust);
        let fb_id = mb.declare_function("b", vec![], vec![], CallingConv::Rust);
        let fc = mb.declare_function("c", vec![], vec![], CallingConv::Rust);

        // `a` calls `b` 50 times and `c` 50 times; `b` calls `c` 20 times.
        {
            let mut fb = mb.build_function(fa);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            for _ in 0..50 {
                fb.call(fb_id, &[], TypeId::VOID, None, None);
                fb.call(fc, &[], TypeId::VOID, None, None);
            }
            fb.ret(&[]);
            fb.finish();
        }
        {
            let mut fb = mb.build_function(fb_id);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            for _ in 0..20 {
                fb.call(fc, &[], TypeId::VOID, None, None);
            }
            fb.ret(&[]);
            fb.finish();
        }
        {
            let mut fb = mb.build_function(fc);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.ret(&[]);
            fb.finish();
        }

        let module = mb.finish();
        verify_module(&module).unwrap();
        let cg = CallGraph::compute(&module);
        assert_eq!(cg.edges[&fa].len(), 100);
        assert_eq!(cg.edges[&fb_id].len(), 20);
        assert_eq!(cg.sccs, vec![vec![fc], vec![fb_id], vec![fa]]);
    }

    #[test]
    fn cold_tier_classifies_hot_default_and_all_cold_sources() {
        let target = test_target();
        let mut mb = ModuleBuilder::new(target);

        let panic_fn = mb.declare_extern(
            "core::panicking::panic",
            Signature::new(vec![], vec![], CallingConv::Rust),
        );
        let pers_fn = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::SysV64),
        );
        let may_throw = mb.declare_extern(
            "may_throw",
            Signature::new(vec![], vec![], CallingConv::Rust),
        );

        let mut cold_meta = FunctionMeta::new(target.features);
        cold_meta.cold = true;
        let cold_fn = mb.declare_function_with_meta(
            "cold_helper",
            Signature::new(vec![], vec![], CallingConv::Rust),
            cold_meta,
        );
        {
            let mut fb = mb.build_function(cold_fn);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.ret(&[]);
            fb.finish();
        }

        let main_fn = mb.declare_function(
            "main_tier_test",
            vec![TypeId::I1, TypeId::I1, TypeId::I1, TypeId::I1],
            vec![],
            CallingConv::Rust,
        );
        let (entry, loop_hdr, unlikely_bb, panic_bb, invoke_bb, normal_bb, unwind_bb, unreach_bb);
        {
            let mut fb = mb.build_function(main_fn);
            let c0 = fb.param(0);
            let c1 = fb.param(1);
            let c2 = fb.param(2);
            let c3 = fb.param(3);

            entry = fb.create_block();
            loop_hdr = fb.create_block();
            unlikely_bb = fb.create_block();
            panic_bb = fb.create_block();
            invoke_bb = fb.create_block();
            normal_bb = fb.create_block();
            unwind_bb = fb.create_block();
            unreach_bb = fb.create_block();

            // entry -> (unlikely_bb [weight 1], loop_hdr [weight 1000])
            fb.switch_to_block(entry);
            fb.set_branch_weight(entry, 1, 1000);
            fb.branch(c0, unlikely_bb, loop_hdr);

            // unlikely_bb -> normal_bb
            fb.switch_to_block(unlikely_bb);
            fb.jump(normal_bb);

            // loop_hdr: hot loop with side branch to panic_bb / invoke_bb
            fb.switch_to_block(loop_hdr);
            fb.branch(c1, loop_hdr, invoke_bb);

            // invoke_bb: branches to panic_bb or does invoke -> (normal_bb, unwind_bb)
            fb.switch_to_block(invoke_bb);
            fb.branch(c2, panic_bb, normal_bb);

            // panic_bb calls panic and branches to unreach_bb
            fb.switch_to_block(panic_bb);
            fb.call(panic_fn, &[], TypeId::VOID, None, None);
            fb.jump(unreach_bb);

            fb.switch_to_block(unreach_bb);
            fb.unreachable();

            // normal_bb invokes `may_throw` -> (done, unwind_bb)
            let done_bb = fb.create_block();
            fb.switch_to_block(normal_bb);
            fb.invoke(may_throw, &[], TypeId::VOID, done_bb, unwind_bb, None, None);

            let ret_bb = fb.create_block();
            fb.switch_to_block(ret_bb);
            fb.ret(&[]);
            fb.switch_to_block(done_bb);
            fb.branch(c3, done_bb, ret_bb);

            fb.switch_to_block(unwind_bb);
            let exn_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
            let (_, exn) = fb.landingpad(exn_ty, pers_fn, true, vec![EhClause::CatchAll]);
            fb.resume(exn);

            fb.finish();
        }

        let module = mb.finish();
        verify_module(&module).unwrap();

        // Check cold_fn: every block is Cold because `func.meta.cold == true`.
        let cf = module.defined_func(cold_fn).unwrap();
        let c_cfg = CfgInfo::compute(cf);
        let c_dom = DomTree::compute(cf, &c_cfg);
        let c_pdom = PostDomTree::compute(cf, &c_cfg);
        let c_loops = LoopForest::compute(cf, &c_cfg, &c_dom);
        let c_tiers = ColdTierMap::compute(cf, Some(&module), &c_cfg, &c_pdom, &c_loops);
        assert_eq!(c_tiers.tier(BlockId::new(0)), Tier::Cold);

        // Check main_fn tiers.
        let mf = module.defined_func(main_fn).unwrap();
        let cfg = CfgInfo::compute(mf);
        let dom = DomTree::compute(mf, &cfg);
        let pdom = PostDomTree::compute(mf, &cfg);
        let loops = LoopForest::compute(mf, &cfg, &dom);
        let tiers = ColdTierMap::compute(mf, Some(&module), &cfg, &pdom, &loops);

        assert_eq!(tiers.tier(entry), Tier::Default);
        assert_eq!(tiers.tier(loop_hdr), Tier::Hot);
        assert_eq!(tiers.tier(unlikely_bb), Tier::Cold);
        assert_eq!(tiers.tier(panic_bb), Tier::Cold);
        assert_eq!(tiers.tier(unreach_bb), Tier::Cold);
        assert_eq!(tiers.tier(unwind_bb), Tier::Cold);
        assert_eq!(tiers.tier(invoke_bb), Tier::Default);
        assert_eq!(tiers.tier(normal_bb), Tier::Default);
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Exit {
        Returns,
        Traps,
    }

    /// Builds a function that loops on its parameter and then leaves through `exit`.
    fn looping_function(is_cold: bool, exit: Exit) -> (Module, FuncId, BlockId) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let mut meta = FunctionMeta::new(target.features);
        meta.cold = is_cold;
        let fid = mb.declare_function_with_meta(
            "looping",
            Signature::new(vec![TypeId::I1], vec![], CallingConv::Rust),
            meta,
        );
        let header = {
            let mut fb = mb.build_function(fid);
            let again = fb.param(0);
            let entry = fb.create_block();
            let header = fb.create_block();
            let done = fb.create_block();
            fb.switch_to_block(entry);
            fb.jump(header);
            fb.switch_to_block(header);
            fb.branch(again, header, done);
            fb.switch_to_block(done);
            match exit {
                Exit::Returns => fb.ret(&[]),
                Exit::Traps => fb.unreachable(),
            };
            fb.finish();
            header
        };
        let module = mb.finish();
        verify_module(&module).unwrap();
        (module, fid, header)
    }

    #[test]
    fn a_cold_function_that_comes_back_has_an_ordinary_body() {
        for (is_cold, exit, expect_cold) in [
            (true, Exit::Returns, false),
            (true, Exit::Traps, true),
            (false, Exit::Returns, false),
            (false, Exit::Traps, false),
        ] {
            let (module, fid, _) = looping_function(is_cold, exit);
            assert_eq!(has_cold_body(module.defined_func(fid).unwrap()), expect_cold);
        }
    }

    #[test]
    fn a_loop_in_a_cold_function_is_hot_only_when_the_function_comes_back() {
        for (exit, expected) in [(Exit::Returns, Tier::Hot), (Exit::Traps, Tier::Cold)] {
            let (module, fid, header) = looping_function(true, exit);
            let func = module.defined_func(fid).unwrap();
            let cfg = CfgInfo::compute(func);
            let dom = DomTree::compute(func, &cfg);
            let pdom = PostDomTree::compute(func, &cfg);
            let loops = LoopForest::compute(func, &cfg, &dom);
            let tiers = ColdTierMap::compute(func, Some(&module), &cfg, &pdom, &loops);
            assert_eq!(tiers.tier(header), expected);
        }
    }

    #[test]
    fn growth_and_slow_init_calls_are_cold() {
        for (name, expected) in [
            ("SmallVec::reserve_one_unchecked", Tier::Cold),
            ("smallvec::SmallVec::try_grow", Tier::Cold),
            ("hashbrown::raw::RawTable::reserve_rehash", Tier::Cold),
            ("bytes::bytes_mut::BytesMut::reserve_inner", Tier::Cold),
            ("std::sys::thread_local::Storage::get_or_init_slow", Tier::Cold),
            ("std::panicking::panic_count::is_zero_slow_path", Tier::Cold),
            ("is_zero_slow_path", Tier::Cold),
            ("VecDeque::grow", Tier::Default),
            ("_RNvMs4_NtNtCs_5alloc11collections9vec_dequeINtB5_8VecDequemE4growCs_test", Tier::Default),
            ("_RNvMs4_NtNtCs_5alloc11collections9vec_dequeINtB5_8VecDequemE4push", Tier::Default),
            ("other::try_grow", Tier::Default),
            ("other::reserve_inner", Tier::Default),
            ("other::grow", Tier::Default),
        ] {
            let mut mb = ModuleBuilder::new(test_target());
            let helper = mb.declare_extern(name, Signature::new(vec![], vec![], CallingConv::Rust));
            let caller = mb.declare_function("caller", vec![], vec![], CallingConv::Rust);
            let mut fb = mb.build_function(caller);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.call(helper, &[], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
            let module = mb.finish();
            verify_module(&module).unwrap();
            let f = module.defined_func(caller).unwrap();
            let cfg = CfgInfo::compute(f);
            let dom = DomTree::compute(f, &cfg);
            let pdom = PostDomTree::compute(f, &cfg);
            let loops = LoopForest::compute(f, &cfg, &dom);
            let tiers = ColdTierMap::compute(f, Some(&module), &cfg, &pdom, &loops);
            assert_eq!(tiers.tier(bb), expected, "{name}");
        }
    }

    #[test]
    fn cold_returning_init_call_does_not_poison_following_hot_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers_fn = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let mut cold_meta = FunctionMeta::new(target.features);
        cold_meta.cold = true;
        let grow_fn = mb.declare_function_with_meta(
            "vec_deque_grow",
            Signature::new(vec![], vec![], CallingConv::Rust),
            cold_meta,
        );
        {
            let mut fb = mb.build_function(grow_fn);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.ret(&[]);
            fb.finish();
        }
        let main_fn = mb.declare_function(
            "main_with_cold_init",
            vec![TypeId::I1],
            vec![],
            CallingConv::Rust,
        );
        let (entry, init_grow_bb, loop_hdr, ret_bb, unwind_bb);
        {
            let mut fb = mb.build_function(main_fn);
            let cond = fb.param(0);
            entry = fb.create_block();
            init_grow_bb = fb.create_block();
            loop_hdr = fb.create_block();
            ret_bb = fb.create_block();
            unwind_bb = fb.create_block();

            fb.switch_to_block(entry);
            fb.jump(init_grow_bb);

            fb.switch_to_block(init_grow_bb);
            fb.invoke(grow_fn, &[], TypeId::VOID, loop_hdr, unwind_bb, None, None);

            fb.switch_to_block(loop_hdr);
            fb.branch(cond, loop_hdr, ret_bb);

            fb.switch_to_block(ret_bb);
            fb.ret(&[]);

            fb.switch_to_block(unwind_bb);
            let exn_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
            let (_, exn) = fb.landingpad(exn_ty, pers_fn, true, vec![EhClause::CatchAll]);
            fb.resume(exn);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();
        let mf = module.defined_func(main_fn).unwrap();
        let cfg = CfgInfo::compute(mf);
        let dom = DomTree::compute(mf, &cfg);
        let pdom = PostDomTree::compute(mf, &cfg);
        let loops = LoopForest::compute(mf, &cfg, &dom);
        let tiers = ColdTierMap::compute(mf, Some(&module), &cfg, &pdom, &loops);

        assert_eq!(tiers.tier(entry), Tier::Default);
        assert_eq!(tiers.tier(init_grow_bb), Tier::Cold);
        assert_eq!(tiers.tier(loop_hdr), Tier::Hot);
        assert_eq!(tiers.tier(ret_bb), Tier::Default);
        assert_eq!(tiers.tier(unwind_bb), Tier::Cold);
    }
}
