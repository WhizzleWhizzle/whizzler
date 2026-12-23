//! Shared integration-test support: deterministic RNG, random SSA function generator,
//! and a dynamic simulator that executes allocated code and checks every use.
#![allow(dead_code)]

use wz_regalloc::testing::{TFunc, TInst, TestFunc, caller_saved_set};
use wz_regalloc::{
    AllocOutput, Block, Constraint, Edit, Inst, InstPoint, MachineEnv, MachineFunc, Operand, PReg, RegClass,
    RematKind, VReg,
};

/// Deterministic PCG-RXS-M-XS-64 pseudo-random generator for reproducible tests.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
    stream: u64,
}

impl Rng {
    const LCG_MULT: u64 = 6_364_136_223_846_793_005;
    const OUTPUT_MULT: u64 = 12_605_985_483_714_917_081;

    pub fn new(seed: u64) -> Self {
        let stream = (seed.rotate_left(17) | 1).wrapping_add(0x517C_C1B7_2722_0A95) | 1;
        let mut rng = Self { state: 0, stream };
        let _ = rng.next();
        rng.state = rng.state.wrapping_add(seed);
        let _ = rng.next();
        rng
    }

    pub fn next(&mut self) -> u64 {
        let current = self.state;
        self.state = current.wrapping_mul(Self::LCG_MULT).wrapping_add(self.stream);
        let shift = (current >> 59) + 5;
        let mixed = ((current >> shift) ^ current).wrapping_mul(Self::OUTPUT_MULT);
        mixed ^ (mixed >> 43)
    }

    pub fn below(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        let span = u128::from(bound as u64);
        ((u128::from(self.next()) * span) >> 64) as usize
    }

    pub fn chance(&mut self, pct: u64) -> bool {
        pct >= 100 || (pct > 0 && self.below(100) < pct as usize)
    }

    pub fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len())]
    }
}

/// Executes the allocated program along a pseudo-random path and checks that every
/// `Use` reads the dynamic value of its vreg. Memory is modelled per 8-byte word so
/// overlapping slots interfere exactly as on hardware.
pub fn simulate(f: &TestFunc, env: &MachineEnv, out: &AllocOutput, seed: u64, max_steps: usize) -> Result<(), String> {
    const POISON: u64 = 0;
    let mut rng = Rng::new(seed);
    let mut regs = [POISON; PReg::NUM];
    let words = (out.spill_slots.frame_size as usize).div_ceil(8) + 1;
    let mut mem = vec![POISON; words];
    let mut cur = vec![POISON; f.num_vregs()];
    let mut next_id = 1u64;
    let mut write_reg = |regs: &mut [u64; PReg::NUM], r: PReg, val: u64| {
        for q in env.alias_mask(r).iter() {
            regs[q.index()] = POISON;
        }
        regs[r.index()] = val;
    };
    let slot_words = |s: wz_regalloc::SpillSlot| {
        let d = out.spill_slots.slots[s.index()];
        let w0 = d.offset as usize / 8;
        w0..w0 + (d.size as usize).div_ceil(8)
    };
    let mut b = Block(0);
    let mut steps = 0usize;
    loop {
        for i in f.block_insts(b).iter() {
            for e in out.edits_at(InstPoint::use_pt(i)) {
                apply(e.edit, &mut regs, &mut mem, &cur, &mut write_reg, &slot_words);
            }
            let ops = f.operands(i);
            let allocs = out.inst_allocs(i);
            for (op, &r) in ops.iter().zip(allocs) {
                if let Operand::Use(v, _) = *op
                    && (regs[r.index()] != cur[v.index()] || cur[v.index()] == POISON)
                {
                    return Err(format!(
                        "seed {seed}: inst {} use of {v} in {r}: found value {} expected {} (block {})",
                        i.0,
                        regs[r.index()],
                        cur[v.index()],
                        b.0
                    ));
                }
            }
            for op in ops {
                if let Operand::CallClobberSet(m) = *op {
                    for p in m.iter() {
                        for q in env.alias_mask(p).iter() {
                            regs[q.index()] = POISON;
                        }
                    }
                }
            }
            for (op, &r) in ops.iter().zip(allocs) {
                if let Operand::Def(v, _) | Operand::EarlyClobber(v, _) = *op {
                    cur[v.index()] = next_id;
                    write_reg(&mut regs, r, next_id);
                    next_id += 1;
                }
            }
            for e in out.edits_at(InstPoint::def_pt(i)) {
                apply(e.edit, &mut regs, &mut mem, &cur, &mut write_reg, &slot_words);
            }
            steps += 1;
        }
        let succs = f.succs(b);
        if succs.is_empty() || steps > max_steps {
            return Ok(());
        }
        let s = succs[rng.below(succs.len())];
        let k = f.preds(s).iter().position(|&p| p == b).unwrap();
        let vals: Vec<(VReg, u64)> = f
            .phis(s)
            .iter()
            .zip(f.phi_inputs(s, k))
            .map(|(&d, &u)| (d, cur[u.index()]))
            .collect();
        for (d, x) in vals {
            cur[d.index()] = x;
        }
        b = s;
    }
}

fn apply(
    e: Edit,
    regs: &mut [u64; PReg::NUM],
    mem: &mut [u64],
    cur: &[u64],
    write_reg: &mut impl FnMut(&mut [u64; PReg::NUM], PReg, u64),
    slot_words: &impl Fn(wz_regalloc::SpillSlot) -> std::ops::Range<usize>,
) {
    match e {
        Edit::Move { from, to, .. } => {
            let x = regs[from.index()];
            write_reg(regs, to, x);
        }
        Edit::Spill { src, slot, .. } => {
            let x = regs[src.index()];
            for w in slot_words(slot) {
                mem[w] = x;
            }
        }
        Edit::Reload { slot, dst, .. } => {
            let ws = slot_words(slot);
            let first = mem[ws.start];
            let x = if ws.clone().all(|w| mem[w] == first) { first } else { 0 };
            write_reg(regs, dst, x);
        }
        Edit::Remat { dst, vreg, .. } => {
            let x = cur[vreg.index()];
            write_reg(regs, dst, x);
        }
    }
}

/// Allocates, verifies explicitly, and simulates along several paths.
pub fn check(f: &TestFunc, env: &MachineEnv) -> AllocOutput {
    let out = wz_regalloc::allocate(f, env).unwrap_or_else(|e| panic!("allocation failed: {e}"));
    if let Err(e) = wz_regalloc::verify(f, env, &out) {
        panic!("verify failed: {e}");
    }
    for s in 0..4 {
        if let Err(e) = simulate(f, env, &out, s, 400) {
            panic!("simulation failed: {e}");
        }
    }
    out
}

// ---------------------------------------------------------------------------------
// Random CFG-SSA function generator.
// ---------------------------------------------------------------------------------

/// Generator knobs.
#[derive(Clone, Copy, Debug)]
pub struct GenCfg {
    pub max_blocks: usize,
    pub max_body: usize,
    pub extra_edges: usize,
    pub vec_pct: u64,
    pub call_pct: u64,
    pub remat_pct: u64,
}

impl Default for GenCfg {
    fn default() -> Self {
        Self {
            max_blocks: 10,
            max_body: 7,
            extra_edges: 4,
            vec_pct: 25,
            call_pct: 8,
            remat_pct: 10,
        }
    }
}

struct Cfg {
    succs: Vec<Vec<usize>>,
    preds: Vec<Vec<usize>>,
}

fn random_cfg(rng: &mut Rng, cfg: &GenCfg) -> Cfg {
    let n = 1 + rng.below(cfg.max_blocks);
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let add = |succs: &mut Vec<Vec<usize>>, a: usize, b: usize| {
        if !succs[a].contains(&b) && succs[a].len() < 3 {
            succs[a].push(b);
        }
    };
    for b in 1..n {
        let a = rng.below(b);
        add(&mut succs, a, b);
    }
    for _ in 0..rng.below(cfg.extra_edges + 1) {
        let a = rng.below(n);
        let b = rng.below(n);
        if b != 0 {
            add(&mut succs, a, b);
        }
    }
    // Split critical edges.
    let mut indeg = vec![0usize; n];
    for s in &succs {
        for &b in s {
            indeg[b] += 1;
        }
    }
    let orig = succs.len();
    for a in 0..orig {
        if succs[a].len() > 1 {
            for k in 0..succs[a].len() {
                let b = succs[a][k];
                if indeg[b] > 1 {
                    let z = succs.len();
                    succs.push(vec![b]);
                    succs[a][k] = z;
                }
            }
        }
    }
    // RPO renumbering.
    let n = succs.len();
    let mut seen = vec![false; n];
    let mut post = Vec::new();
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(&mut (b, ref mut k)) = stack.last_mut() {
        if *k < succs[b].len() {
            let s = succs[b][*k];
            *k += 1;
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            post.push(b);
            stack.pop();
        }
    }
    let rpo: Vec<usize> = post.into_iter().rev().collect();
    let mut num = vec![usize::MAX; n];
    for (i, &b) in rpo.iter().enumerate() {
        num[b] = i;
    }
    let m = rpo.len();
    let mut nsuccs = vec![Vec::new(); m];
    let mut npreds = vec![Vec::new(); m];
    for &b in &rpo {
        for &s in &succs[b] {
            nsuccs[num[b]].push(num[s]);
            npreds[num[s]].push(num[b]);
        }
    }
    Cfg {
        succs: nsuccs,
        preds: npreds,
    }
}

fn idoms(c: &Cfg) -> Vec<usize> {
    let n = c.succs.len();
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            let mut new = usize::MAX;
            for &p in &c.preds[b] {
                if idom[p] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX {
                    p
                } else {
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while x > y {
                            x = idom[x];
                        }
                        while y > x {
                            y = idom[y];
                        }
                    }
                    x
                };
            }
            if idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}

/// Generates a random valid function (RPO, critical edges split, SSA, dominance).
pub fn gen_func(seed: u64, env: &MachineEnv, cfg: &GenCfg) -> TestFunc {
    let mut rng = Rng::new(seed);
    let c = random_cfg(&mut rng, cfg);
    let n = c.succs.len();
    let idom = idoms(&c);
    let mut depth = vec![0u32; n];
    for (x, ss) in c.succs.iter().enumerate() {
        for &y in ss {
            if y <= x {
                for d in &mut depth[y..=x] {
                    *d = (*d + 1).min(6);
                }
            }
        }
    }
    let clobbers = caller_saved_set(env);
    let gpr = env.class(RegClass::Gpr64);
    let gpr_all: Vec<PReg> = gpr.preferred_caller_saved.iter().chain(&gpr.non_preferred_callee_saved).copied().collect();
    let vec_all: Vec<PReg> = {
        let v = env.class(RegClass::Vec128);
        v.preferred_caller_saved.iter().chain(&v.non_preferred_callee_saved).copied().collect()
    };
    let has_vec256 = !env.class(RegClass::Vec256).preferred_caller_saved.is_empty();

    let mut t = TFunc::new();
    let blocks: Vec<Block> = (0..n).map(|b| t.block(depth[b])).collect();
    for (a, ss) in c.succs.iter().enumerate() {
        for &s in ss {
            t.edge(blocks[a], blocks[s]);
        }
    }
    // Values defined per block (phis included), for dominance-based availability.
    let mut defs: Vec<Vec<VReg>> = vec![Vec::new(); n];
    let mut phis: Vec<Vec<VReg>> = vec![Vec::new(); n];
    for b in 0..n {
        // Available = defs of strict dominators.
        let mut avail: Vec<VReg> = Vec::new();
        let mut d = b;
        while d != 0 {
            d = idom[d];
            avail.extend(&defs[d]);
        }
        if b > 0 && (c.preds[b].len() > 1 || rng.chance(20)) {
            for _ in 0..rng.below(4) {
                let class = if rng.chance(cfg.vec_pct) { RegClass::Vec128 } else { RegClass::Gpr64 };
                let v = t.vreg(class);
                phis[b].push(v);
                defs[b].push(v);
                avail.push(v);
            }
        }
        let mut body: Vec<TInst> = Vec::new();
        let mut local_rng = Rng::new(rng.next());
        let mut remat_rng = Rng::new(rng.next());
        let mut newv = |t: &mut TFunc, class: RegClass, avail: &mut Vec<VReg>, defs: &mut Vec<VReg>| {
            let v = if remat_rng.chance(cfg.remat_pct) {
                t.remat_vreg(class, RematKind::ConstInt(remat_rng.next() % 1000))
            } else {
                t.vreg(class)
            };
            avail.push(v);
            defs.push(v);
            v
        };
        let r = &mut local_rng;
        if b == 0 {
            // Arguments.
            let a0 = newv(&mut t, RegClass::Gpr64, &mut avail, &mut defs[b]);
            let a1 = newv(&mut t, RegClass::Gpr64, &mut avail, &mut defs[b]);
            let f0 = newv(&mut t, RegClass::Vec128, &mut avail, &mut defs[b]);
            let mut ops = vec![
                Operand::Def(a0, Constraint::Fixed(gpr_all[0])),
                Operand::Def(a1, Constraint::Fixed(gpr_all[1])),
                Operand::Def(f0, Constraint::Fixed(vec_all[0])),
            ];
            let a2 = newv(&mut t, RegClass::Gpr64, &mut avail, &mut defs[b]);
            ops.push(Operand::Def(a2, Constraint::AnyReg));
            let f1 = newv(&mut t, RegClass::Vec128, &mut avail, &mut defs[b]);
            ops.push(Operand::Def(f1, Constraint::AnyReg));
            body.push(TInst { ops, ..Default::default() });
        }
        let pick_of = |r: &mut Rng, avail: &[VReg], t: &TFunc, class: RegClass| -> Option<VReg> {
            let c: Vec<VReg> = avail.iter().copied().filter(|v| t.class_of(*v) == class).collect();
            if c.is_empty() {
                None
            } else if r.chance(50) {
                // Bias toward recent values.
                Some(c[c.len() - 1 - r.below(c.len().min(3))])
            } else {
                Some(r.pick(&c))
            }
        };
        let nbody = 1 + r.below(cfg.max_body);
        for _ in 0..nbody {
            let class = if r.chance(cfg.vec_pct) { RegClass::Vec128 } else { RegClass::Gpr64 };
            let regs_c = if class == RegClass::Gpr64 { &gpr_all } else { &vec_all };
            let Some(u) = pick_of(r, &avail, &t, class) else { continue };
            let w = pick_of(r, &avail, &t, class).unwrap_or(u);
            let kind = r.below(16);
            let ops = match kind {
                0 if r.chance(cfg.call_pct * 8) => {
                    // Call: fixed args, fixed result, clobbers.
                    let a = pick_of(r, &avail, &t, RegClass::Gpr64).unwrap();
                    let bb = pick_of(r, &avail, &t, RegClass::Gpr64).unwrap();
                    let res = newv(&mut t, RegClass::Gpr64, &mut avail, &mut defs[b]);
                    let mut ops = vec![
                        Operand::Use(a, Constraint::Fixed(gpr_all[0])),
                        Operand::Def(res, Constraint::Fixed(gpr_all[0])),
                        Operand::CallClobberSet(clobbers),
                    ];
                    if bb != a {
                        ops.push(Operand::Use(bb, Constraint::Fixed(gpr_all[1])));
                    }
                    if let Some(fv) = pick_of(r, &avail, &t, RegClass::Vec128)
                        && r.chance(50)
                    {
                        ops.push(Operand::Use(fv, Constraint::Fixed(vec_all[0])));
                    }
                    body.push(TInst { ops, is_call: true, mov: None });
                    continue;
                }
                1 => {
                    let x = newv(&mut t, class, &mut avail, &mut defs[b]);
                    vec![Operand::Use(u, Constraint::Fixed(r.pick(regs_c))), Operand::Def(x, Constraint::AnyReg)]
                }
                2 => {
                    let x = newv(&mut t, class, &mut avail, &mut defs[b]);
                    vec![Operand::Use(u, Constraint::AnyReg), Operand::Def(x, Constraint::Fixed(r.pick(regs_c)))]
                }
                3 => {
                    let x = newv(&mut t, class, &mut avail, &mut defs[b]);
                    vec![Operand::Use(u, Constraint::AnyReg), Operand::Use(w, Constraint::AnyReg), Operand::Def(x, Constraint::Tied(0))]
                }
                4 => {
                    let x = newv(&mut t, class, &mut avail, &mut defs[b]);
                    vec![Operand::Use(u, Constraint::AnyReg), Operand::Use(w, Constraint::AnyReg), Operand::EarlyClobber(x, Constraint::AnyReg)]
                }
                5 => {
                    let x = newv(&mut t, class, &mut avail, &mut defs[b]);
                    body.push(TInst {
                        ops: vec![Operand::Def(x, Constraint::AnyReg), Operand::Use(u, Constraint::AnyReg)],
                        is_call: false,
                        mov: Some((x, u)),
                    });
                    continue;
                }
                6 => {
                    let x = newv(&mut t, class, &mut avail, &mut defs[b]);
                    vec![Operand::Def(x, Constraint::AnyReg)]
                }
                7 => vec![Operand::Use(u, Constraint::AnyReg), Operand::Use(u, Constraint::AnyReg), Operand::Use(w, Constraint::AnyReg)],
                8 if regs_c.len() >= 2 => {
                    // Same value in two fixed registers.
                    let x = newv(&mut t, class, &mut avail, &mut defs[b]);
                    vec![
                        Operand::Use(u, Constraint::Fixed(regs_c[0])),
                        Operand::Use(u, Constraint::Fixed(regs_c[1])),
                        Operand::Def(x, Constraint::AnyReg),
                    ]
                }
                9 if u != w && regs_c.len() >= 2 => {
                    // Fixed-register swap across two instructions.
                    body.push(TInst {
                        ops: vec![Operand::Use(u, Constraint::Fixed(regs_c[0])), Operand::Use(w, Constraint::Fixed(regs_c[1]))],
                        ..Default::default()
                    });
                    vec![Operand::Use(u, Constraint::Fixed(regs_c[1])), Operand::Use(w, Constraint::Fixed(regs_c[0]))]
                }
                10 => {
                    let x = newv(&mut t, class, &mut avail, &mut defs[b]);
                    vec![Operand::Use(u, Constraint::Fixed(r.pick(regs_c))), Operand::Def(x, Constraint::Tied(0))]
                }
                11 => {
                    let x = newv(&mut t, class, &mut avail, &mut defs[b]);
                    vec![Operand::Use(u, Constraint::AnyReg), Operand::EarlyClobber(x, Constraint::Fixed(r.pick(regs_c)))]
                }
                12 if has_vec256 => {
                    let x = newv(&mut t, RegClass::Vec256, &mut avail, &mut defs[b]);
                    let y = pick_of(r, &avail, &t, RegClass::Vec256).unwrap_or(x);
                    if y == x {
                        vec![Operand::Def(x, Constraint::AnyReg)]
                    } else {
                        vec![Operand::Use(y, Constraint::AnyReg), Operand::Def(x, Constraint::AnyReg)]
                    }
                }
                _ => {
                    let x = newv(&mut t, class, &mut avail, &mut defs[b]);
                    vec![Operand::Use(u, Constraint::AnyReg), Operand::Use(w, Constraint::AnyReg), Operand::Def(x, Constraint::AnyReg)]
                }
            };
            body.push(TInst { ops, ..Default::default() });
        }
        // Terminator.
        let term = match c.succs[b].len() {
            1 => vec![],
            0 => match pick_of(r, &avail, &t, RegClass::Gpr64) {
                Some(v) => vec![Operand::Use(v, Constraint::Fixed(gpr_all[0]))],
                None => vec![],
            },
            _ => match pick_of(r, &avail, &t, RegClass::Gpr64) {
                Some(v) => vec![Operand::Use(v, Constraint::AnyReg)],
                None => vec![],
            },
        };
        body.push(TInst { ops: term, ..Default::default() });
        for i in body {
            t.push(blocks[b], i);
        }
    }
    // Phi inputs: any same-class value available at the end of each predecessor.
    for b in 0..n {
        for &d in &phis[b] {
            let class = t.class_of(d);
            let mut ins = Vec::new();
            for &p in &c.preds[b] {
                let mut avail: Vec<VReg> = defs[p].clone();
                let mut x = p;
                while x != 0 {
                    x = idom[x];
                    avail.extend(&defs[x]);
                }
                let cands: Vec<VReg> = avail.into_iter().filter(|v| t.class_of(*v) == class).collect();
                ins.push(rng.pick(&cands));
            }
            t.phi(blocks[b], d, &ins);
        }
    }
    t.finish()
}

/// Number of simultaneously live vregs at the widest point (for stress assertions).
pub fn max_live(f: &TestFunc) -> usize {
    // Conservative linear estimate: count values whose def precedes and last use follows.
    let n = f.num_insts();
    let mut first = vec![usize::MAX; f.num_vregs()];
    let mut last = vec![0usize; f.num_vregs()];
    for i in 0..n {
        for op in f.operands(Inst(i as u32)) {
            if let Some(v) = op.vreg() {
                first[v.index()] = first[v.index()].min(i);
                last[v.index()] = last[v.index()].max(i);
            }
        }
    }
    (0..n)
        .map(|i| (0..f.num_vregs()).filter(|&v| first[v] < i && last[v] > i).count())
        .max()
        .unwrap_or(0)
}
