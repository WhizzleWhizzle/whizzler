//! Dominator tree (`DomTree`) and post-dominator tree (`PostDomTree`) analyses
//! (`06-wz-opt.md` §2.1).
//!
//! - Small/medium CFGs (`blocks <= 512`) use Cooper-Harvey-Kennedy iterative dominance.
//! - Large CFGs (`blocks > 512`) switch automatically to Lengauer-Tarjan (`O(E * α(V))`).
//! - Both trees maintain iterative Euler-tour `tin`/`tout` timestamps for `O(1)`
//!   dominance / post-dominance queries without stack recursion.

use wz_ir::{BlockId, Function};

use crate::analysis::cfg::CfgInfo;

/// Block-count threshold above which [`DomTree::compute`] and [`PostDomTree::compute`]
/// switch from Cooper-Harvey-Kennedy to Lengauer-Tarjan.
const LENGAUER_TARJAN_THRESHOLD: usize = 512;

/// Immediate-dominator tree with `O(1)` Euler-tour dominance queries.
#[derive(Clone, Debug)]
pub struct DomTree {
    idom: Vec<Option<BlockId>>,
    children: Vec<Vec<BlockId>>,
    tin: Vec<u32>,
    tout: Vec<u32>,
}

impl DomTree {
    /// Computes the dominator tree for `func` using Cooper-Harvey-Kennedy for
    /// `func.blocks.len() <= 512` and Lengauer-Tarjan for `func.blocks.len() > 512`.
    pub fn compute(func: &Function, cfg: &CfgInfo) -> Self {
        if func.blocks.len() <= LENGAUER_TARJAN_THRESHOLD {
            Self::compute_chk(cfg)
        } else {
            Self::compute_lengauer_tarjan(cfg)
        }
    }

    /// Computes the dominator tree using the Cooper-Harvey-Kennedy iterative RPO algorithm.
    pub fn compute_chk(cfg: &CfgInfo) -> Self {
        let n = cfg.preds.len();
        if n == 0 || cfg.rpo.is_empty() {
            return Self::empty(n);
        }

        let preds_usize: Vec<Vec<usize>> = cfg
            .preds
            .iter()
            .map(|ps| ps.iter().map(|b| b.index()).collect())
            .collect();
        let rpo_usize: Vec<usize> = cfg.rpo.iter().map(|b| b.index()).collect();
        let idom_raw = compute_idom_chk(n, &preds_usize, &rpo_usize, &cfg.rpo_index);
        Self::from_idom_raw(n, 0, &idom_raw)
    }

    /// Computes the dominator tree using the balanced Lengauer-Tarjan algorithm
    /// (`O(E * α(V))`, fully iterative with zero call-stack recursion).
    pub fn compute_lengauer_tarjan(cfg: &CfgInfo) -> Self {
        let n = cfg.preds.len();
        if n == 0 || cfg.rpo.is_empty() {
            return Self::empty(n);
        }

        let preds_usize: Vec<Vec<usize>> = cfg
            .preds
            .iter()
            .map(|ps| ps.iter().map(|b| b.index()).collect())
            .collect();
        let succs_usize: Vec<Vec<usize>> = cfg
            .succs
            .iter()
            .map(|ss| ss.iter().map(|b| b.index()).collect())
            .collect();
        let idom_raw = compute_idom_lt(n, 0, &preds_usize, &succs_usize);
        Self::from_idom_raw(n, 0, &idom_raw)
    }

    fn empty(n: usize) -> Self {
        Self {
            idom: vec![None; n],
            children: vec![Vec::new(); n],
            tin: vec![0; n],
            tout: vec![0; n],
        }
    }

    fn from_idom_raw(n: usize, root: usize, idom_raw: &[Option<usize>]) -> Self {
        let mut idom = vec![None; n];
        let mut children = vec![Vec::new(); n];
        for (b, &parent) in idom_raw.iter().enumerate() {
            if let Some(p) = parent {
                idom[b] = Some(BlockId::from_usize(p));
                children[p].push(BlockId::from_usize(b));
            }
        }
        let (tin, tout) = compute_euler_tour(n, root, &children);
        Self {
            idom,
            children,
            tin,
            tout,
        }
    }

    /// Returns `true` if `a` dominates `b` in `O(1)` using Euler-tour timestamps.
    ///
    /// Returns `false` if either block is invalid, out-of-bounds, or unreachable.
    #[inline]
    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        if a.is_invalid() || b.is_invalid() {
            return false;
        }
        let ai = a.index();
        let bi = b.index();
        if ai >= self.tin.len() || bi >= self.tin.len() {
            return false;
        }
        let ta = self.tin[ai];
        let tb = self.tin[bi];
        ta != 0 && tb != 0 && ta <= tb && self.tout[bi] <= self.tout[ai]
    }

    /// Returns `true` if `a` strictly dominates `b` (`a != b && dominates(a, b)`).
    #[inline]
    pub fn strictly_dominates(&self, a: BlockId, b: BlockId) -> bool {
        a != b && self.dominates(a, b)
    }

    /// Returns the immediate dominator of `bb`, or `None` for the entry block or unreachable blocks.
    #[inline]
    pub fn idom(&self, bb: BlockId) -> Option<BlockId> {
        if bb.is_invalid() {
            return None;
        }
        self.idom.get(bb.index()).copied().flatten()
    }

    /// Returns the direct children of `bb` in the dominator tree.
    #[inline]
    pub fn children(&self, bb: BlockId) -> &[BlockId] {
        if bb.is_invalid() {
            return &[];
        }
        self.children.get(bb.index()).map_or(&[], Vec::as_slice)
    }

    /// Computes the dominance frontier `DF[bb]` for every block in `cfg`.
    ///
    /// Handles join points, self-loops, and backedges into the entry block (`bb0`).
    pub fn dom_frontiers(&self, cfg: &CfgInfo) -> Vec<Vec<BlockId>> {
        let n = self.idom.len();
        let mut df: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        let mut seen = vec![0u32; n];
        for (idx, &b) in cfg.rpo.iter().enumerate() {
            let stamp = (idx + 1) as u32;
            let idom_b = self.idom[b.index()];
            for &p in cfg.preds(b) {
                if !cfg.is_reachable(p) {
                    continue;
                }
                let mut runner = Some(p);
                while let Some(r) = runner {
                    if Some(r) == idom_b {
                        break;
                    }
                    let ri = r.index();
                    if seen[ri] == stamp {
                        break;
                    }
                    seen[ri] = stamp;
                    df[ri].push(b);
                    runner = self.idom[ri];
                }
            }
        }
        df
    }
}

/// Immediate post-dominator tree rooted at a synthetic virtual exit node,
/// with `O(1)` Euler-tour post-dominance queries.
#[derive(Clone, Debug)]
pub struct PostDomTree {
    ipdom: Vec<Option<BlockId>>,
    children: Vec<Vec<BlockId>>,
    tin: Vec<u32>,
    tout: Vec<u32>,
    virtual_exit: usize,
}

impl PostDomTree {
    /// Computes the post-dominator tree for `func`.
    ///
    /// Connects a synthetic virtual exit node to every reachable exit block (0 successors)
    /// as well as one deterministic representative per exit-less SCC (infinite loops) so
    /// every forward-reachable block participates cleanly in the post-dominator tree.
    pub fn compute(func: &Function, cfg: &CfgInfo) -> Self {
        let n = func.blocks.len();
        let virtual_exit = n;
        if n == 0 || cfg.rpo.is_empty() {
            return Self {
                ipdom: vec![None; n],
                children: vec![Vec::new(); n + 1],
                tin: vec![0; n + 1],
                tout: vec![0; n + 1],
                virtual_exit,
            };
        }

        // Build reversed CFG over `0..=n` where `virtual_exit = n` is the entry.
        let total = n + 1;
        let mut rev_succs: Vec<Vec<usize>> = vec![Vec::new(); total];
        let mut rev_preds: Vec<Vec<usize>> = vec![Vec::new(); total];

        for &u_bb in &cfg.rpo {
            let u = u_bb.index();
            for &v_bb in cfg.succs(u_bb) {
                let v = v_bb.index();
                // Forward edge u -> v becomes reversed edge v -> u.
                rev_succs[v].push(u);
                rev_preds[u].push(v);
            }
        }

        // Find all sink SCCs of the reachable subgraph:
        // - Every 0-successor exit block forms a singleton sink SCC.
        // - Every exit-less infinite loop forms a sink SCC; picking its minimum-RPO
        //   representative (the loop header for natural loops) avoids spurious
        //   post-dominance from internal branches.
        let exit_roots = find_sink_scc_representatives(n, cfg);
        for root_blk in exit_roots {
            rev_succs[virtual_exit].push(root_blk);
            rev_preds[root_blk].push(virtual_exit);
        }

        let idom_raw = if n <= LENGAUER_TARJAN_THRESHOLD {
            let (rev_rpo, rev_rpo_index) = compute_rpo_usize(total, virtual_exit, &rev_succs);
            compute_idom_chk(total, &rev_preds, &rev_rpo, &rev_rpo_index)
        } else {
            compute_idom_lt(total, virtual_exit, &rev_preds, &rev_succs)
        };

        let mut ipdom = vec![None; n];
        let mut children = vec![Vec::new(); total];
        for (b, &parent) in idom_raw.iter().enumerate().take(n) {
            if let Some(p) = parent {
                children[p].push(BlockId::from_usize(b));
                if p < virtual_exit {
                    ipdom[b] = Some(BlockId::from_usize(p));
                }
            }
        }

        let (tin, tout) = compute_euler_tour(total, virtual_exit, &children);

        Self {
            ipdom,
            children,
            tin,
            tout,
            virtual_exit,
        }
    }

    /// Returns `true` if `a` post-dominates `b` in `O(1)` using Euler-tour timestamps.
    #[inline]
    pub fn post_dominates(&self, a: BlockId, b: BlockId) -> bool {
        if a.is_invalid() || b.is_invalid() {
            return false;
        }
        let ai = a.index();
        let bi = b.index();
        if ai >= self.virtual_exit || bi >= self.virtual_exit {
            return false;
        }
        let ta = self.tin[ai];
        let tb = self.tin[bi];
        ta != 0 && tb != 0 && ta <= tb && self.tout[bi] <= self.tout[ai]
    }

    /// Returns the immediate post-dominator of `bb`, or `None` if its immediate
    /// post-dominator is the virtual exit or `bb` is unreachable.
    #[inline]
    pub fn ipdom(&self, bb: BlockId) -> Option<BlockId> {
        if bb.is_invalid() {
            return None;
        }
        self.ipdom.get(bb.index()).copied().flatten()
    }

    /// Returns the direct children of `bb` in the post-dominator tree.
    #[inline]
    pub fn children(&self, bb: BlockId) -> &[BlockId] {
        if bb.is_invalid() || bb.index() >= self.virtual_exit {
            return &[];
        }
        self.children.get(bb.index()).map_or(&[], Vec::as_slice)
    }
}

// ---------------------------------------------------------------------------
// Shared iterative dominance & SCC helpers
// ---------------------------------------------------------------------------

/// Iterative DFS RPO from `entry` on a `usize`-indexed graph.
fn compute_rpo_usize(
    num_nodes: usize,
    entry: usize,
    succs: &[Vec<usize>],
) -> (Vec<usize>, Vec<Option<usize>>) {
    let mut visited = vec![false; num_nodes];
    let mut postorder = Vec::with_capacity(num_nodes);
    let mut stack: Vec<(usize, usize)> = Vec::new();

    visited[entry] = true;
    stack.push((entry, 0));
    while let Some((u, cursor)) = stack.last_mut() {
        let u_idx = *u;
        let ss = &succs[u_idx];
        if *cursor < ss.len() {
            let v = ss[*cursor];
            *cursor += 1;
            if !visited[v] {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            stack.pop();
            postorder.push(u_idx);
        }
    }

    postorder.reverse();
    let rpo = postorder;
    let mut rpo_index = vec![None; num_nodes];
    for (idx, &node) in rpo.iter().enumerate() {
        rpo_index[node] = Some(idx);
    }
    (rpo, rpo_index)
}

/// Cooper-Harvey-Kennedy iterative immediate-dominator algorithm over RPO nodes.
fn compute_idom_chk(
    num_nodes: usize,
    preds: &[Vec<usize>],
    rpo: &[usize],
    rpo_index: &[Option<usize>],
) -> Vec<Option<usize>> {
    const UNDEF: usize = usize::MAX;
    let m = rpo.len();
    if m == 0 {
        return vec![None; num_nodes];
    }

    // `doms[r]` holds the RPO index of the immediate dominator of `rpo[r]`.
    let mut doms = vec![UNDEF; m];
    doms[0] = 0;

    fn intersect(mut f1: usize, mut f2: usize, doms: &[usize]) -> usize {
        while f1 != f2 {
            while f1 > f2 {
                f1 = doms[f1];
            }
            while f2 > f1 {
                f2 = doms[f2];
            }
        }
        f1
    }

    let mut changed = true;
    while changed {
        changed = false;
        for (r, &node) in rpo.iter().enumerate().skip(1) {
            let mut new_idom = UNDEF;
            for &p in &preds[node] {
                if let Some(pr) = rpo_index[p]
                    && doms[pr] != UNDEF
                {
                    if new_idom == UNDEF {
                        new_idom = pr;
                    } else {
                        new_idom = intersect(pr, new_idom, &doms);
                    }
                }
            }
            if new_idom != UNDEF && doms[r] != new_idom {
                doms[r] = new_idom;
                changed = true;
            }
        }
    }

    let mut idom = vec![None; num_nodes];
    for (r, &node) in rpo.iter().enumerate().skip(1) {
        if doms[r] != UNDEF {
            idom[node] = Some(rpo[doms[r]]);
        }
    }
    idom
}

/// Balanced Lengauer-Tarjan immediate-dominator algorithm (`O(E * α(V))`),
/// completely iterative (both DFS and union-find path compression use explicit stacks).
fn compute_idom_lt(
    num_nodes: usize,
    entry: usize,
    preds: &[Vec<usize>],
    succs: &[Vec<usize>],
) -> Vec<Option<usize>> {
    // Step 1: Iterative preorder DFS from `entry` assigning 1-based DFS numbers `1..=m`.
    let mut dfn = vec![0usize; num_nodes];
    let mut vertex: Vec<usize> = vec![usize::MAX]; // 1-based; index 0 is dummy sentinel
    let mut parent: Vec<usize> = vec![0];

    let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
    dfn[entry] = 1;
    vertex.push(entry);
    parent.push(0);
    dfs_stack.push((entry, 0));

    while let Some((u, cursor)) = dfs_stack.last_mut() {
        let u_idx = *u;
        let u_dfn = dfn[u_idx];
        let ss = &succs[u_idx];
        if *cursor < ss.len() {
            let v = ss[*cursor];
            *cursor += 1;
            if dfn[v] == 0 {
                let v_dfn = vertex.len();
                dfn[v] = v_dfn;
                vertex.push(v);
                parent.push(u_dfn);
                dfs_stack.push((v, 0));
            }
        } else {
            dfs_stack.pop();
        }
    }

    let m = vertex.len() - 1;
    if m <= 1 {
        return vec![None; num_nodes];
    }

    // Lengauer-Tarjan 1979 sophisticated (size-balanced) forest arrays over `0..=m`.
    let mut semi: Vec<usize> = (0..=m).collect();
    let mut dom: Vec<usize> = vec![0; m + 1];
    let mut ancestor: Vec<usize> = vec![0; m + 1];
    let mut label: Vec<usize> = (0..=m).collect();
    let mut size: Vec<usize> = vec![1; m + 1];
    size[0] = 0;
    let mut child: Vec<usize> = vec![0; m + 1];
    let mut bucket: Vec<Vec<usize>> = vec![Vec::new(); m + 1];
    let mut compress_path: Vec<usize> = Vec::new();

    fn compress(
        v: usize,
        ancestor: &mut [usize],
        label: &mut [usize],
        semi: &[usize],
        path: &mut Vec<usize>,
    ) {
        path.clear();
        let mut cur = v;
        while ancestor[cur] != 0 && ancestor[ancestor[cur]] != 0 {
            path.push(cur);
            cur = ancestor[cur];
        }
        for &node in path.iter().rev() {
            let anc = ancestor[node];
            if semi[label[anc]] < semi[label[node]] {
                label[node] = label[anc];
            }
            ancestor[node] = ancestor[anc];
        }
    }

    fn eval(
        v: usize,
        ancestor: &mut [usize],
        label: &mut [usize],
        semi: &[usize],
        path: &mut Vec<usize>,
    ) -> usize {
        if ancestor[v] == 0 {
            label[v]
        } else {
            compress(v, ancestor, label, semi, path);
            let anc = ancestor[v];
            if semi[label[anc]] >= semi[label[v]] {
                label[v]
            } else {
                label[anc]
            }
        }
    }

    fn link(
        v: usize,
        w: usize,
        ancestor: &mut [usize],
        label: &mut [usize],
        size: &mut [usize],
        child: &mut [usize],
        semi: &[usize],
    ) {
        let mut s = w;
        while semi[label[w]] < semi[label[child[s]]] {
            let cs = child[s];
            let ccs = child[cs];
            if size[s] + size[ccs] >= 2 * size[cs] {
                ancestor[cs] = s;
                child[s] = ccs;
            } else {
                size[cs] = size[s];
                ancestor[s] = cs;
                s = cs;
            }
        }
        label[s] = label[w];
        size[v] += size[w];
        if size[v] < 2 * size[w] {
            std::mem::swap(&mut s, &mut child[v]);
        }
        while s != 0 {
            ancestor[s] = v;
            s = child[s];
        }
    }

    // Steps 2 & 3: compute semidominators and implicit immediate dominators.
    for w in (2..=m).rev() {
        let w_node = vertex[w];
        for &p_node in &preds[w_node] {
            let v = dfn[p_node];
            if v == 0 {
                continue;
            }
            let u = eval(v, &mut ancestor, &mut label, &semi, &mut compress_path);
            if semi[u] < semi[w] {
                semi[w] = semi[u];
            }
        }
        bucket[semi[w]].push(w);
        let p = parent[w];
        link(p, w, &mut ancestor, &mut label, &mut size, &mut child, &semi);

        while let Some(v) = bucket[p].pop() {
            let u = eval(v, &mut ancestor, &mut label, &semi, &mut compress_path);
            dom[v] = if semi[u] < semi[v] { u } else { p };
        }
    }

    // Step 4: resolve explicit immediate dominators in DFS preorder.
    for w in 2..=m {
        if dom[w] != semi[w] {
            dom[w] = dom[dom[w]];
        }
    }
    dom[1] = 0;

    let mut idom = vec![None; num_nodes];
    for w in 2..=m {
        if dom[w] != 0 {
            idom[vertex[w]] = Some(vertex[dom[w]]);
        }
    }
    idom
}

/// Iterative Euler-tour `tin`/`tout` timestamps over a tree rooted at `root`.
///
/// Timestamps are 1-based so `0` unambiguously marks unvisited/unreachable nodes.
fn compute_euler_tour(
    num_nodes: usize,
    root: usize,
    children: &[Vec<BlockId>],
) -> (Vec<u32>, Vec<u32>) {
    let mut tin = vec![0u32; num_nodes];
    let mut tout = vec![0u32; num_nodes];
    if num_nodes == 0 || root >= num_nodes {
        return (tin, tout);
    }

    let mut timer = 0u32;
    let mut stack: Vec<(usize, usize)> = Vec::new();
    timer += 1;
    tin[root] = timer;
    stack.push((root, 0));

    while let Some((u, idx)) = stack.last_mut() {
        let u_idx = *u;
        let ch = &children[u_idx];
        if *idx < ch.len() {
            let c = ch[*idx].index();
            *idx += 1;
            timer += 1;
            tin[c] = timer;
            stack.push((c, 0));
        } else {
            tout[u_idx] = timer;
            stack.pop();
        }
    }

    (tin, tout)
}

/// Runs iterative Tarjan's SCC over reachable blocks in `cfg` and returns one
/// deterministic representative per sink SCC (every 0-successor exit block plus
/// one minimum-RPO representative per exit-less infinite-loop SCC).
fn find_sink_scc_representatives(n: usize, cfg: &CfgInfo) -> Vec<usize> {
    let mut index = 1usize;
    let mut disc = vec![0usize; n];
    let mut low = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut scc_stack: Vec<usize> = Vec::new();
    let mut scc_id = vec![usize::MAX; n];
    let mut sccs: Vec<Vec<usize>> = Vec::new();
    let mut dfs_stack: Vec<(usize, usize)> = Vec::new();

    for &start_bb in &cfg.rpo {
        let start = start_bb.index();
        if disc[start] != 0 {
            continue;
        }
        disc[start] = index;
        low[start] = index;
        index += 1;
        scc_stack.push(start);
        on_stack[start] = true;
        dfs_stack.push((start, 0));

        while let Some((u, cursor)) = dfs_stack.last_mut() {
            let u_idx = *u;
            let succs = &cfg.succs[u_idx];
            if *cursor < succs.len() {
                let v = succs[*cursor].index();
                *cursor += 1;
                if disc[v] == 0 {
                    disc[v] = index;
                    low[v] = index;
                    index += 1;
                    scc_stack.push(v);
                    on_stack[v] = true;
                    dfs_stack.push((v, 0));
                } else if on_stack[v] {
                    low[u_idx] = low[u_idx].min(disc[v]);
                }
            } else {
                dfs_stack.pop();
                if let Some(&(parent, _)) = dfs_stack.last() {
                    low[parent] = low[parent].min(low[u_idx]);
                }
                if low[u_idx] == disc[u_idx] {
                    let cid = sccs.len();
                    let mut comp = Vec::new();
                    loop {
                        let w = scc_stack.pop().expect("Tarjan SCC stack non-empty");
                        on_stack[w] = false;
                        scc_id[w] = cid;
                        comp.push(w);
                        if w == u_idx {
                            break;
                        }
                    }
                    sccs.push(comp);
                }
            }
        }
    }

    let mut reps = Vec::new();
    for (cid, comp) in sccs.iter().enumerate() {
        let has_external_edge = comp.iter().any(|&u| {
            cfg.succs[u]
                .iter()
                .any(|&s| scc_id[s.index()] != cid)
        });
        if !has_external_edge
            && let Some(&rep) = comp
                .iter()
                .min_by_key(|&&b| cfg.rpo_index[b].unwrap_or(usize::MAX))
        {
            reps.push(rep);
        }
    }
    // Sort deterministically by RPO index.
    reps.sort_by_key(|&b| cfg.rpo_index[b].unwrap_or(usize::MAX));
    reps
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ModuleBuilder, TargetSpec, TypeId};

    use super::*;

    fn assert_dom_trees_equal(cfg: &CfgInfo, a: &DomTree, b: &DomTree) {
        let n = cfg.preds.len();
        for i in 0..n {
            let bi = BlockId::from_usize(i);
            assert_eq!(a.idom(bi), b.idom(bi), "idom mismatch at {bi}");
            assert_eq!(a.children(bi), b.children(bi), "children mismatch at {bi}");
        }
        // Check a subset or all pairs for small CFGs.
        if n <= 128 {
            for i in 0..n {
                for j in 0..n {
                    let bi = BlockId::from_usize(i);
                    let bj = BlockId::from_usize(j);
                    assert_eq!(
                        a.dominates(bi, bj),
                        b.dominates(bi, bj),
                        "dominates({bi}, {bj}) mismatch"
                    );
                    assert_eq!(
                        a.strictly_dominates(bi, bj),
                        b.strictly_dominates(bi, bj),
                        "strictly_dominates({bi}, {bj}) mismatch"
                    );
                }
            }
        }
        let mut df_a = a.dom_frontiers(cfg);
        let mut df_b = b.dom_frontiers(cfg);
        for v in &mut df_a {
            v.sort();
        }
        for v in &mut df_b {
            v.sort();
        }
        assert_eq!(df_a, df_b, "dom_frontiers mismatch");
    }

    #[test]
    fn chk_and_lengauer_tarjan_match_on_irreducible_and_diamond_cfg() {
        // Irreducible CFG: bb0 -> {bb1, bb2}, bb1 -> {bb2, bb3}, bb2 -> {bb1, bb3}, bb3 -> ret
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("irred", vec![TypeId::I1], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            let bb2 = fb.create_block();
            let bb3 = fb.create_block();
            let cond = fb.param(0);

            fb.switch_to_block(bb0);
            fb.branch(cond, bb1, bb2);

            fb.switch_to_block(bb1);
            fb.branch(cond, bb2, bb3);

            fb.switch_to_block(bb2);
            fb.branch(cond, bb1, bb3);

            fb.switch_to_block(bb3);
            fb.ret(&[]);
            fb.finish();
        }
        let module = mb.finish();
        let func = module.defined_func(fid).unwrap();
        let cfg = CfgInfo::compute(func);

        let chk = DomTree::compute_chk(&cfg);
        let lt = DomTree::compute_lengauer_tarjan(&cfg);
        assert_dom_trees_equal(&cfg, &chk, &lt);

        assert_eq!(chk.idom(BlockId::new(0)), None);
        assert_eq!(chk.idom(BlockId::new(1)), Some(BlockId::new(0)));
        assert_eq!(chk.idom(BlockId::new(2)), Some(BlockId::new(0)));
        assert_eq!(chk.idom(BlockId::new(3)), Some(BlockId::new(0)));
        assert!(chk.strictly_dominates(BlockId::new(0), BlockId::new(3)));
        assert!(!chk.dominates(BlockId::new(1), BlockId::new(2)));
    }

    #[test]
    fn chk_and_lengauer_tarjan_match_on_large_random_cfg_above_512() {
        // Deterministic xorshift64 CFG with 640 blocks (> 512 threshold).
        let n = 640usize;
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("big", vec![TypeId::I1], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let blocks: Vec<BlockId> = (0..n).map(|_| fb.create_block()).collect();
            let cond = fb.param(0);
            let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
            let mut next_u64 = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };

            for i in 0..n - 1 {
                fb.switch_to_block(blocks[i]);
                let t = blocks[i + 1];
                let e_idx = (next_u64() as usize) % n;
                let e = blocks[e_idx];
                fb.branch(cond, t, e);
            }
            fb.switch_to_block(blocks[n - 1]);
            fb.ret(&[]);
            fb.finish();
        }
        let module = mb.finish();
        let func = module.defined_func(fid).unwrap();
        let cfg = CfgInfo::compute(func);

        let chk = DomTree::compute_chk(&cfg);
        let lt = DomTree::compute_lengauer_tarjan(&cfg);
        let auto = DomTree::compute(func, &cfg);
        assert_dom_trees_equal(&cfg, &chk, &lt);
        assert_dom_trees_equal(&cfg, &auto, &lt);
    }

    #[test]
    fn dom_frontiers_handles_entry_self_loop() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("entry_loop", vec![TypeId::I1], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            let cond = fb.param(0);

            fb.switch_to_block(bb0);
            fb.branch(cond, bb0, bb1);

            fb.switch_to_block(bb1);
            fb.ret(&[]);
            fb.finish();
        }
        let module = mb.finish();
        let func = module.defined_func(fid).unwrap();
        let cfg = CfgInfo::compute(func);
        let dom = DomTree::compute(func, &cfg);
        let df = dom.dom_frontiers(&cfg);
        assert_eq!(df[0], vec![BlockId::new(0)]);
        assert!(df[1].is_empty());
    }

    #[test]
    fn post_dom_diamond_and_infinite_loop() {
        // Diamond: bb0 -> {bb1, bb2} -> bb3 (ret)
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("diamond", vec![TypeId::I1], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            let bb2 = fb.create_block();
            let bb3 = fb.create_block();
            let cond = fb.param(0);

            fb.switch_to_block(bb0);
            fb.branch(cond, bb1, bb2);
            fb.switch_to_block(bb1);
            fb.jump(bb3);
            fb.switch_to_block(bb2);
            fb.jump(bb3);
            fb.switch_to_block(bb3);
            fb.ret(&[]);
            fb.finish();
        }
        let module = mb.finish();
        let func = module.defined_func(fid).unwrap();
        let cfg = CfgInfo::compute(func);
        let pdom = PostDomTree::compute(func, &cfg);

        assert_eq!(pdom.ipdom(BlockId::new(0)), Some(BlockId::new(3)));
        assert_eq!(pdom.ipdom(BlockId::new(1)), Some(BlockId::new(3)));
        assert_eq!(pdom.ipdom(BlockId::new(2)), Some(BlockId::new(3)));
        assert_eq!(pdom.ipdom(BlockId::new(3)), None);
        assert!(pdom.post_dominates(BlockId::new(3), BlockId::new(0)));
        assert!(!pdom.post_dominates(BlockId::new(1), BlockId::new(0)));

        // Infinite loop: bb0 -> bb1 -> {bb2, bb3} -> bb1 (exit-less SCC)
        let mut mb2 = ModuleBuilder::new(TargetSpec::host());
        let fid2 = mb2.declare_function("inf", vec![TypeId::I1], vec![], CallingConv::Rust);
        {
            let mut fb = mb2.build_function(fid2);
            let bb0 = fb.create_block();
            let bb1 = fb.create_block();
            let bb2 = fb.create_block();
            let bb3 = fb.create_block();
            let cond = fb.param(0);

            fb.switch_to_block(bb0);
            fb.jump(bb1);
            fb.switch_to_block(bb1);
            fb.branch(cond, bb2, bb3);
            fb.switch_to_block(bb2);
            fb.jump(bb1);
            fb.switch_to_block(bb3);
            fb.jump(bb1);
            fb.finish();
        }
        let module2 = mb2.finish();
        let func2 = module2.defined_func(fid2).unwrap();
        let cfg2 = CfgInfo::compute(func2);
        let pdom2 = PostDomTree::compute(func2, &cfg2);

        // bb1 (loop header / minimum RPO rep) post-dominates bb0, bb2, bb3, and itself.
        assert_eq!(pdom2.ipdom(BlockId::new(0)), Some(BlockId::new(1)));
        assert_eq!(pdom2.ipdom(BlockId::new(2)), Some(BlockId::new(1)));
        assert_eq!(pdom2.ipdom(BlockId::new(3)), Some(BlockId::new(1)));
        assert_eq!(pdom2.ipdom(BlockId::new(1)), None);
        assert!(pdom2.post_dominates(BlockId::new(1), BlockId::new(0)));
        assert!(!pdom2.post_dominates(BlockId::new(2), BlockId::new(1)));
    }

    #[test]
    fn post_dom_large_chain_above_512_uses_lt_without_overflow() {
        let n = 1_200usize;
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("big_pdom", vec![], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let blocks: Vec<BlockId> = (0..n).map(|_| fb.create_block()).collect();
            for i in 0..n - 1 {
                fb.switch_to_block(blocks[i]);
                fb.jump(blocks[i + 1]);
            }
            fb.switch_to_block(blocks[n - 1]);
            fb.ret(&[]);
            fb.finish();
        }
        let module = mb.finish();
        let func = module.defined_func(fid).unwrap();
        let cfg = CfgInfo::compute(func);
        let pdom = PostDomTree::compute(func, &cfg);

        assert_eq!(pdom.ipdom(BlockId::from_usize(n - 1)), None);
        assert_eq!(
            pdom.ipdom(BlockId::new(0)),
            Some(BlockId::new(1))
        );
        assert!(pdom.post_dominates(BlockId::from_usize(n - 1), BlockId::new(0)));
        assert!(!pdom.post_dominates(BlockId::new(0), BlockId::from_usize(n - 1)));
    }
}
