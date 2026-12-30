//! Leaving the frame region of a shrink-wrapped function before the function ends.
use super::Emitter;
use crate::enc::{AsmOutput, Label};
use crate::frame::ShrinkWrapPlan;
use crate::unwind::UnframedRange;

/// Consecutive instructions, `len` bytes long, starting at `start`.
#[derive(Clone, Copy)]
pub(super) struct Span {
    start: Label,
    end: Label,
    len: u32,
}

impl Span {
    /// Byte range of the instructions. Padding inserted later to align a loop header may
    /// separate them from the label bound right after them, so `len` bounds the range.
    pub(super) fn resolve(self, asm: &AsmOutput) -> Option<(u32, u32)> {
        let start = asm.label_offset(self.start)?;
        Some((start, asm.label_offset(self.end)?.min(start + self.len)))
    }
}

impl Emitter<'_> {
    /// Ends a span whose first instruction was emitted at nominal offset `from`.
    pub(super) fn span_since(&mut self, start: Label, from: u32) -> Span {
        let end = self.a.new_label();
        self.a.bind(end);
        Span {
            start,
            end,
            len: self.a.nominal_offset() - from,
        }
    }

    /// Records the epilogue that began at `start`, unless the frame was already gone there.
    pub(super) fn end_slow_epilogue(&mut self, start: Option<Label>, from: u32) {
        if let Some(start) = start {
            let span = self.span_since(start, from);
            self.slow_epilog_spans.push(span);
        }
    }

    /// Tears the frame down in block `b`, whose remaining code runs without it.
    pub(super) fn leave_frame_region(&mut self, b: usize) {
        self.x17_base = None;
        self.gpr_imm_cache = [None; 31];
        self.sp_reload_cache = [None; 8];
        self.last_trap_imm = None;
        self.last_was_call = false;
        let nominal = self.a.nominal_offset();
        if let Some(start) = self.tear_down_frame() {
            let span = self.span_since(start, nominal);
            self.region_exits.push((b, span));
        }
    }
}

/// Resolves the code that runs without the frame, joining neighbouring blocks.
pub(super) fn unframed_ranges(
    plan: &ShrinkWrapPlan,
    skipped: &[bool],
    labels: &[Label],
    exits: &[(usize, Span)],
    asm: &AsmOutput,
    code_end: u32,
) -> Vec<UnframedRange> {
    let offset = |label: Label| asm.label_offset(label).unwrap_or(code_end);
    let emitted: Vec<usize> = (0..skipped.len()).filter(|&b| !skipped[b]).collect();
    let mut ranges: Vec<UnframedRange> = Vec::new();
    for (k, &b) in emitted.iter().enumerate() {
        let end = emitted.get(k + 1).map_or(code_end, |&next| offset(labels[next]));
        let teardown = exits.iter().find(|exit| exit.0 == b);
        let range = if let Some((start, restored)) = teardown.and_then(|exit| exit.1.resolve(asm)) {
            UnframedRange {
                start,
                restored,
                end,
            }
        } else if plan.framed[b] {
            continue;
        } else {
            UnframedRange::frameless(offset(labels[b]), end)
        };
        match ranges.last_mut() {
            Some(last) if last.end == range.start && range.start == range.restored => {
                last.end = range.end;
            }
            _ => ranges.push(range),
        }
    }
    ranges
}
