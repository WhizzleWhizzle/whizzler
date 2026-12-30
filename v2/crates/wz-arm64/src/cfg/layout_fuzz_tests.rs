use std::collections::BTreeSet;

use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, BlockId, CallingConv, FuncId, Function, FunctionBuilder,
    ICmpPred, Module, ModuleBuilder, Opcode, Signature, TrapCode, TypeId,
};
use wz_target::{OptLevel, TargetSpec};

use super::{CfgScratch, MachCfg, build_with_opt, build_with_opt_and_scratch, ir_succs};

const SMALL_GRAPHS: u64 = 1500;
const LARGE_GRAPHS: u64 = 6;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    fn one_in(&mut self, chance: usize) -> bool {
        self.below(chance) == 0
    }
}

/// The blocks a terminator may name: any block but the entry, and landing pads only for unwinding.
struct Targets {
    plain: Vec<BlockId>,
    pads: Vec<BlockId>,
}

struct Callees {
    helper: FuncId,
    personality: FuncId,
}

fn signature() -> Signature {
    Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::C)
}

fn fill_leaf(fb: &mut FunctionBuilder<'_>, rng: &mut Rng, callees: &Callees) {
    let arguments = [fb.param(0), fb.param(1)];
    match rng.below(6) {
        0 | 1 => {
            let next = fb.load(arguments[0], TypeId::PTR, 8);
            fb.indirect_tail_call(next, signature(), &arguments, None);
        }
        2 => {
            fb.tail_call(callees.helper, &arguments, None);
        }
        3 => {
            fb.unreachable();
        }
        4 => {
            fb.trap(TrapCode::Abort);
        }
        _ => {
            fb.ret(&[]);
        }
    }
}

fn fill_branch(fb: &mut FunctionBuilder<'_>, rng: &mut Rng, then: BlockId, other: BlockId) {
    let (state, word) = (fb.param(0), fb.param(1));
    let predicate = if rng.one_in(2) {
        ICmpPred::Eq
    } else {
        ICmpPred::Ne
    };
    let test = if rng.one_in(2) {
        let null = fb.const_zero(TypeId::PTR);
        fb.icmp(predicate, state, null)
    } else {
        let limit = fb.const_int(TypeId::I64, rng.below(3) as u128);
        fb.icmp(predicate, word, limit)
    };
    fb.branch(test, then, other);
    if rng.one_in(4) {
        let weights = [0, 1, 7, 100, 2000];
        let block = fb.current_block();
        fb.set_branch_weight(block, weights[rng.below(5)], weights[rng.below(5)]);
    }
}

fn fill_terminator(
    fb: &mut FunctionBuilder<'_>,
    rng: &mut Rng,
    targets: &Targets,
    callees: &Callees,
) {
    if targets.plain.is_empty() || rng.one_in(5) {
        return fill_leaf(fb, rng, callees);
    }
    let mut pick = || targets.plain[rng.below(targets.plain.len())];
    let (a, b, c) = (pick(), pick(), pick());
    let (state, word) = (fb.param(0), fb.param(1));
    match rng.below(12) {
        0..=2 => {
            fb.jump(a);
        }
        3 => {
            fb.switch(word, a, vec![(1, b), (2, c), (3, a)]);
        }
        4 => {
            fb.switch(word, a, Vec::new());
        }
        5 => {
            let asm = AsmData {
                template: "cbnz {0}, {1}".to_owned(),
                operands: vec![
                    AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: word,
                    },
                    AsmOperandKind::Label(0),
                ],
                clobbers: Vec::new(),
                options: AsmOptions::default(),
            };
            fb.inline_asm_br(asm, TypeId::VOID, Some(a), &[b]);
        }
        6 if !targets.pads.is_empty() => {
            let pad = targets.pads[rng.below(targets.pads.len())];
            fb.invoke(
                callees.helper,
                &[state, word],
                TypeId::VOID,
                a,
                pad,
                None,
                None,
            );
        }
        _ => fill_branch(fb, rng, a, b),
    }
}

fn random_function(rng: &mut Rng, block_count: usize) -> (Module, FuncId) {
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let params = vec![TypeId::PTR, TypeId::I64];
    let callees = Callees {
        helper: mb.declare_function("helper", params.clone(), vec![], CallingConv::C),
        personality: mb.declare_function("personality", vec![], vec![], CallingConv::C),
    };
    let subject = mb.declare_function("subject", params, vec![], CallingConv::C);
    let mut fb = mb.build_function(subject);
    let blocks: Vec<BlockId> = (0..block_count).map(|_| fb.create_block()).collect();
    let pad_count = rng.below(block_count / 4 + 1);
    let (plain, pads) = blocks[1..].split_at(block_count - 1 - pad_count);
    let targets = Targets {
        plain: plain.to_vec(),
        pads: pads.to_vec(),
    };
    for &block in &blocks {
        fb.switch_to_block(block);
        fb.set_block_cold(block, rng.one_in(8));
        let caught = targets.pads.contains(&block).then(|| {
            fb.landingpad(TypeId::PTR, callees.personality, true, Vec::new())
                .1
        });
        let (state, word) = (fb.param(0), fb.param(1));
        for _ in 0..[0, 0, 1, 12][rng.below(4)] {
            fb.store(state, word, 8);
        }
        if rng.one_in(8) {
            fb.call(callees.helper, &[state, word], TypeId::VOID, None, None);
        }
        match caught {
            Some(exception) if rng.one_in(2) => {
                fb.resume(exception);
            }
            _ => fill_terminator(&mut fb, rng, &targets, &callees),
        }
    }
    fb.finish();
    (mb.finish(), subject)
}

fn reached_without(cfg: &MachCfg, removed: Option<usize>) -> Vec<bool> {
    let mut reached = vec![false; cfg.blocks.len()];
    let mut work = Vec::new();
    if removed != Some(0) {
        reached[0] = true;
        work.push(0);
    }
    while let Some(b) = work.pop() {
        for &s in &cfg.blocks[b].succs {
            let s = s as usize;
            if Some(s) != removed && !std::mem::replace(&mut reached[s], true) {
                work.push(s);
            }
        }
    }
    reached
}

fn assert_dominators_come_first(cfg: &MachCfg) {
    for removed in 0..cfg.blocks.len() {
        let reached = reached_without(cfg, Some(removed));
        for (b, reached) in reached.into_iter().enumerate() {
            assert_eq!(cfg.dominates(removed as u32, b as u32), !reached);
            assert!(reached || removed <= b, "{removed} dominates {b}");
        }
    }
}

fn assert_edges_match_the_function(f: &Function, cfg: &MachCfg) {
    let mut machine_blocks = 0;
    let mut placed = BTreeSet::new();
    let mut work = vec![BlockId::new(0)];
    let mut reached = vec![false; f.blocks.len()];
    reached[0] = true;
    while let Some(from) = work.pop() {
        let position = cfg.ir_to_m[from.index()].unwrap();
        assert!(placed.insert(position));
        machine_blocks += 1;
        let block = &cfg.blocks[position as usize];
        assert_eq!(block.ir, Some(from));
        let successors = ir_succs(f, from).unwrap();
        assert_eq!(block.succs.len(), successors.len());
        for (&to, &edge) in successors.iter().zip(&block.succs) {
            assert_eq!(cfg.edge_target[&(from.raw(), to.raw())], edge);
            let target = cfg.ir_to_m[to.index()].unwrap();
            if edge != target {
                let split = &cfg.blocks[edge as usize];
                assert!(placed.insert(edge));
                machine_blocks += 1;
                assert_eq!((split.ir, &split.succs), (None, &vec![target]));
                assert_eq!(split.preds, [position]);
            }
            if !std::mem::replace(&mut reached[to.index()], true) {
                work.push(to);
            }
        }
    }
    assert_eq!(cfg.blocks.len(), machine_blocks);
    for (block, reached) in reached.into_iter().enumerate() {
        assert_eq!(cfg.ir_to_m[block].is_some(), reached);
    }
}

fn assert_every_block_follows_a_predecessor(cfg: &MachCfg) {
    assert!(cfg.blocks[0].preds.is_empty());
    for (b, block) in cfg.blocks.iter().enumerate().skip(1) {
        assert!(block.preds.iter().any(|&p| (p as usize) < b), "block {b}");
    }
}

/// Returns how many branches had a likelier arm that the layout was free to put next.
fn assert_explicit_weights_win(f: &Function, cfg: &MachCfg) -> usize {
    let mut decided = 0;
    for &(from, then_weight, else_weight) in &f.branch_weights {
        let Some(position) = cfg.ir_to_m[from.index()] else {
            continue;
        };
        let branch = &cfg.blocks[position as usize];
        let &[then, other] = branch.succs.as_slice() else {
            continue;
        };
        let comparable = [then, other].iter().all(|&arm| {
            let arm = &cfg.blocks[arm as usize];
            !arm.cold && arm.loop_depth == branch.loop_depth && arm.preds == [position]
        });
        if branch.cold || !comparable || then_weight == else_weight {
            continue;
        }
        let likelier = if then_weight > else_weight {
            then
        } else {
            other
        };
        assert_eq!(likelier, position + 1);
        decided += 1;
    }
    decided
}

fn assert_same_layout(a: &MachCfg, b: &MachCfg) {
    assert_eq!(a.ir_to_m, b.ir_to_m);
    assert_eq!(a.idom, b.idom);
    assert_eq!(a.edge_target, b.edge_target);
}

#[test]
fn random_graphs_keep_the_layout_invariants() {
    let mut reused = MachCfg::default();
    let mut scratch = CfgScratch::default();
    let (mut decided, mut dispatching, mut looping) = (0, 0, 0);
    for seed in 0..SMALL_GRAPHS + LARGE_GRAPHS {
        let mut rng = Rng(seed);
        let block_count = if seed < SMALL_GRAPHS {
            1 + rng.below(24)
        } else {
            200 + rng.below(300)
        };
        let (module, subject) = random_function(&mut rng, block_count);
        let f = module.defined_func(subject).unwrap();
        let cfg = build_with_opt(f, OptLevel::Aggressive).unwrap();
        assert_edges_match_the_function(f, &cfg);
        assert_every_block_follows_a_predecessor(&cfg);
        assert_dominators_come_first(&cfg);
        decided += assert_explicit_weights_win(f, &cfg);
        build_with_opt_and_scratch(f, OptLevel::Aggressive, &mut reused, &mut scratch).unwrap();
        assert_same_layout(&cfg, &reused);
        dispatching += usize::from(f.insts.iter().any(|inst| inst.op == Opcode::TailCall));
        looping += usize::from(cfg.blocks.iter().any(|block| block.loop_depth > 0));
    }
    assert!(decided > 100, "{decided}");
    assert!(dispatching > 500, "{dispatching}");
    assert!(looping > 500, "{looping}");
}
