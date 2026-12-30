//! Cache state on single-predecessor forward edges.
use super::Emitter;
use crate::enc::asm::tail_merge::Heat;

pub(super) fn merge_tails(e: &mut Emitter<'_>, skip_block: &[bool], func_is_cold: bool) {
    if e.layout.shrink_wrap.is_some()
        || !e.invoke_sites.is_empty()
        || !e.seh_invoke_labels.is_empty()
        || e.has_inline_asm
        || e.vc.record_block_offsets
    {
        return;
    }
    let blocks: Vec<_> = skip_block
        .iter()
        .enumerate()
        .filter(|&(_, &skipped)| !skipped)
        .map(|(b, _)| {
            let block = &e.vc.blocks[b];
            let heat = if func_is_cold || block.cold {
                Heat::Cold
            } else if block.loop_depth > 0 {
                Heat::Loop
            } else {
                Heat::Straight
            };
            (e.labels[b], heat)
        })
        .collect();
    if let Some(&(entry, _)) = blocks.first() {
        e.a.merge_tails(&blocks, entry, e.noreturn_syms);
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Incoming {
    #[default]
    Reset,
    Fallthrough,
    Taken,
}

#[derive(Clone, Default)]
struct Block {
    pred: usize,
    incoming: Incoming,
    snapshot: bool,
    start: usize,
    count: u8,
}

pub(super) struct Edges {
    blocks: Vec<Block>,
    saved: Vec<(usize, u64)>,
}

impl Edges {
    pub(super) fn new(n: usize) -> Self {
        Self {
            blocks: vec![Block::default(); n],
            saved: Vec::new(),
        }
    }

    pub(super) fn note_pred(&mut self, b: usize, p: usize) {
        self.blocks[b].pred = p;
    }

    // Called only for a unique, unblocked predecessor after jump forwarding.
    pub(super) fn connect(&mut self, b: usize, e: &Emitter<'_>) {
        let p = self.blocks[b].pred;
        if e.next_emitted[p] == Some(b) {
            self.blocks[b].incoming = Incoming::Fallthrough;
        } else if p < b && !e.has_inline_asm && !e.vc.record_block_offsets {
            self.blocks[p].snapshot = true;
            self.blocks[b].incoming = Incoming::Taken;
        }
    }

    pub(super) fn enter(&self, b: usize, e: &mut Emitter<'_>) {
        let block = &self.blocks[b];
        if block.incoming == Incoming::Fallthrough {
            return;
        }
        e.gpr_imm_cache = [None; 31];
        e.sp_reload_cache = [None; 8];
        if block.incoming == Incoming::Taken {
            let p = &self.blocks[block.pred];
            for &(reg, value) in &self.saved[p.start..p.start + usize::from(p.count)] {
                e.gpr_imm_cache[reg] = Some(value);
            }
        }
    }

    // Jump, BrFlags, BrZero and BrBit leave GPRs unchanged. Capture after
    // use-point edits and before def-point edits, which a taken edge skips.
    pub(super) fn on_terminator(&mut self, b: usize, e: &Emitter<'_>) -> bool {
        let source = &mut self.blocks[b];
        if source.snapshot {
            source.start = self.saved.len();
            // Keep only potentially expensive constants in ordinary caller-saved
            // registers. Never rely on x16/x17 surviving a branch veneer.
            for (reg, &value) in e.gpr_imm_cache[..16].iter().enumerate() {
                if let Some(v) = value
                    && v > u64::from(u16::MAX)
                {
                    self.saved.push((reg, v));
                    source.count += 1;
                }
            }
        }
        e.next_emitted[b].is_some_and(|n| self.blocks[n].incoming == Incoming::Fallthrough)
    }
}
