//! Test support: a synthetic [`MachineFunc`] builder and small machine descriptions.
//!
//! Used by this crate's tests and available to backend test suites that want to
//! exercise the allocator without a real instruction set.

use crate::env::{ClassRegs, MachineEnv};
use crate::func::MachineFunc;
use crate::types::{Block, Inst, InstRange, Operand, PReg, PRegSet, RegClass, RematKind, VReg};

#[derive(Clone, Debug, Default)]
struct BBlock {
    depth: u32,
    cold: bool,
    insts: Vec<TInst>,
    succs: Vec<Block>,
    preds: Vec<Block>,
    phis: Vec<VReg>,
    /// `phi_inputs[phi][pred_index]` (transposed on `finish`).
    phi_in: Vec<Vec<VReg>>,
}

/// One instruction of a [`TestFunc`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TInst {
    /// Operands.
    pub ops: Vec<Operand>,
    /// Whether this is a call.
    pub is_call: bool,
    /// Copy hint `(dst, src)`.
    pub mov: Option<(VReg, VReg)>,
}

/// Builder for [`TestFunc`]. Blocks must be created in RPO order.
#[derive(Clone, Debug, Default)]
pub struct TFunc {
    blocks: Vec<BBlock>,
    classes: Vec<RegClass>,
    remat: Vec<Option<RematKind>>,
    spill_at_definitions: bool,
}

impl TFunc {
    /// New empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Makes [`MachineFunc::may_sink_spills`] return `false`.
    pub fn spill_at_definitions(&mut self) {
        self.spill_at_definitions = true;
    }

    /// Creates a vreg of `class`.
    pub fn vreg(&mut self, class: RegClass) -> VReg {
        self.classes.push(class);
        self.remat.push(None);
        VReg(self.classes.len() as u32 - 1)
    }

    /// Creates a rematerializable vreg.
    pub fn remat_vreg(&mut self, class: RegClass, kind: RematKind) -> VReg {
        let v = self.vreg(class);
        self.remat[v.index()] = Some(kind);
        v
    }

    /// Creates a block with loop depth `depth`.
    pub fn block(&mut self, depth: u32) -> Block {
        self.blocks.push(BBlock {
            depth,
            ..Default::default()
        });
        Block(self.blocks.len() as u32 - 1)
    }

    /// Creates a block outside loops that is expected to run rarely.
    pub fn cold_block(&mut self) -> Block {
        let block = self.block(0);
        self.blocks[block.index()].cold = true;
        block
    }

    /// Appends an instruction to `b`.
    pub fn inst(&mut self, b: Block, ops: Vec<Operand>) {
        self.push(b, TInst { ops, is_call: false, mov: None });
    }

    /// Appends a call instruction to `b`.
    pub fn call(&mut self, b: Block, ops: Vec<Operand>) {
        self.push(b, TInst { ops, is_call: true, mov: None });
    }

    /// Appends a copy `dst <- src` (AnyReg operands, flagged as a move).
    pub fn mov(&mut self, b: Block, dst: VReg, src: VReg) {
        use crate::types::Constraint::AnyReg;
        self.push(
            b,
            TInst {
                ops: vec![Operand::Def(dst, AnyReg), Operand::Use(src, AnyReg)],
                is_call: false,
                mov: Some((dst, src)),
            },
        );
    }

    /// Appends a raw instruction.
    pub fn push(&mut self, b: Block, inst: TInst) {
        self.blocks[b.index()].insts.push(inst);
    }

    /// Adds a CFG edge `from -> to`; predecessor order is edge-creation order.
    pub fn edge(&mut self, from: Block, to: Block) {
        self.blocks[from.index()].succs.push(to);
        self.blocks[to.index()].preds.push(from);
    }

    /// Adds a phi `dst = phi(inputs)` at the head of `b`; `inputs` follow `b`'s
    /// predecessor order (add all edges into `b` first, or keep the order consistent).
    pub fn phi(&mut self, b: Block, dst: VReg, inputs: &[VReg]) {
        let bb = &mut self.blocks[b.index()];
        bb.phis.push(dst);
        bb.phi_in.push(inputs.to_vec());
    }

    /// Number of vregs created so far.
    pub fn num_vregs(&self) -> usize {
        self.classes.len()
    }

    /// Class of a vreg created so far.
    pub fn class_of(&self, v: VReg) -> RegClass {
        self.classes[v.index()]
    }

    /// Number of blocks created so far.
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Predecessors of a block created so far.
    pub fn preds_of(&self, b: Block) -> &[Block] {
        &self.blocks[b.index()].preds
    }

    /// Successors of a block created so far.
    pub fn succs_of(&self, b: Block) -> &[Block] {
        &self.blocks[b.index()].succs
    }

    /// Freezes the function.
    pub fn finish(self) -> TestFunc {
        let mut insts = Vec::new();
        let mut blocks = Vec::new();
        let mut inst_block = Vec::new();
        for (bi, b) in self.blocks.into_iter().enumerate() {
            let start = insts.len() as u32;
            inst_block.extend(std::iter::repeat_n(Block(bi as u32), b.insts.len()));
            insts.extend(b.insts);
            let end = insts.len() as u32;
            let npreds = b.preds.len();
            let phi_inputs = (0..npreds)
                .map(|k| b.phi_in.iter().map(|ins| ins.get(k).copied().unwrap_or(VReg(u32::MAX))).collect())
                .collect();
            blocks.push(TBlock {
                range: InstRange::new(start, end),
                depth: b.depth,
                cold: b.cold,
                succs: b.succs,
                preds: b.preds,
                phis: b.phis,
                phi_inputs,
            });
        }
        TestFunc {
            blocks,
            insts,
            inst_block,
            classes: self.classes,
            remat: self.remat,
            spill_at_definitions: self.spill_at_definitions,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TBlock {
    range: InstRange,
    depth: u32,
    cold: bool,
    succs: Vec<Block>,
    preds: Vec<Block>,
    phis: Vec<VReg>,
    phi_inputs: Vec<Vec<VReg>>,
}

/// A frozen synthetic machine function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TestFunc {
    blocks: Vec<TBlock>,
    insts: Vec<TInst>,
    inst_block: Vec<Block>,
    classes: Vec<RegClass>,
    remat: Vec<Option<RematKind>>,
    spill_at_definitions: bool,
}

impl TestFunc {
    /// Block containing `inst`.
    pub fn inst_block(&self, inst: Inst) -> Block {
        self.inst_block[inst.index()]
    }

    /// The instruction record.
    pub fn inst_data(&self, inst: Inst) -> &TInst {
        &self.insts[inst.index()]
    }
}

impl MachineFunc for TestFunc {
    fn num_blocks(&self) -> usize {
        self.blocks.len()
    }
    fn num_insts(&self) -> usize {
        self.insts.len()
    }
    fn num_vregs(&self) -> usize {
        self.classes.len()
    }
    fn block_insts(&self, block: Block) -> InstRange {
        self.blocks[block.index()].range
    }
    fn succs(&self, block: Block) -> &[Block] {
        &self.blocks[block.index()].succs
    }
    fn preds(&self, block: Block) -> &[Block] {
        &self.blocks[block.index()].preds
    }
    fn phis(&self, block: Block) -> &[VReg] {
        &self.blocks[block.index()].phis
    }
    fn phi_inputs(&self, block: Block, pred_index: usize) -> &[VReg] {
        &self.blocks[block.index()].phi_inputs[pred_index]
    }
    fn operands(&self, inst: Inst) -> &[Operand] {
        &self.insts[inst.index()].ops
    }
    fn is_call(&self, inst: Inst) -> bool {
        self.insts[inst.index()].is_call
    }
    fn is_move(&self, inst: Inst) -> Option<(VReg, VReg)> {
        self.insts[inst.index()].mov
    }
    fn loop_depth(&self, block: Block) -> u32 {
        self.blocks[block.index()].depth
    }
    fn is_cold(&self, block: Block) -> bool {
        self.blocks[block.index()].cold
    }
    fn may_sink_spills(&self) -> bool {
        !self.spill_at_definitions
    }
    fn vreg_class(&self, vreg: VReg) -> RegClass {
        self.classes[vreg.index()]
    }
    fn remat(&self, vreg: VReg) -> Option<RematKind> {
        self.remat[vreg.index()]
    }
}

fn regs(r: core::ops::RangeInclusive<u8>) -> Vec<PReg> {
    r.map(PReg).collect()
}

/// Small test machine: `Gpr64` caller-saved `p0..=p5`, callee-saved `p6, p7`, scratch
/// `p8`; `Vec128` caller-saved `p16..=p18`, callee-saved `p19`, scratch `p20`;
/// `p31` reserved.
pub fn test_env() -> MachineEnv {
    let mut env = MachineEnv::empty();
    env.classes[RegClass::Gpr64.index()] = ClassRegs {
        preferred_caller_saved: regs(0..=5),
        non_preferred_callee_saved: regs(6..=7),
        scratch: vec![PReg(8)],
    };
    env.classes[RegClass::Vec128.index()] = ClassRegs {
        preferred_caller_saved: regs(16..=18),
        non_preferred_callee_saved: vec![PReg(19)],
        scratch: vec![PReg(20)],
    };
    env.reserved = PRegSet::empty().with(PReg(31));
    env
}

/// [`test_env`] without any scratch registers (forces free-register probing and the
/// emergency spill slot in parallel-move resolution).
pub fn test_env_no_scratch() -> MachineEnv {
    let mut env = test_env();
    for c in &mut env.classes {
        c.scratch.clear();
    }
    env
}

/// [`test_env`] plus a `Vec256` bank `p24..=p27` (scratch `p28`) aliasing `p16..=p20`
/// (`p24` overlaps `p16`, ...), modelling x86-64 `xmm`/`ymm` sharing.
pub fn test_env_aliased() -> MachineEnv {
    let mut env = test_env();
    env.classes[RegClass::Vec256.index()] = ClassRegs {
        preferred_caller_saved: regs(24..=26),
        non_preferred_callee_saved: vec![PReg(27)],
        scratch: vec![PReg(28)],
    };
    for k in 0..5u8 {
        env.aliases.push((PReg(24 + k), PRegSet::empty().with(PReg(16 + k))));
    }
    env
}

/// The caller-saved registers of `env` (all classes, including aliases): a typical
/// call clobber set.
pub fn caller_saved_set(env: &MachineEnv) -> PRegSet {
    let mut s = PRegSet::empty();
    for c in &env.classes {
        for &r in &c.preferred_caller_saved {
            s = s.union(env.alias_mask(r));
        }
    }
    s
}
