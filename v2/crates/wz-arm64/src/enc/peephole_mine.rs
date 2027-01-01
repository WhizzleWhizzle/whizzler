//! Opt-in post-peephole ARM64 straight-line instruction window harvester.
//!
//! Activated exclusively when `WHIZZLER_MINE_PEEPHOLES=<dir>` is set in the
//! environment. When unset, [`enabled`] resolves to a single cached `OnceLock`
//! check with zero allocation and zero behavioral effect on codegen.
//!
//! When enabled, [`Assembler::mine_peephole_windows`] runs right after all
//! existing `wz-arm64` peepholes and records each straight-line `Item::Word`
//! basic-block segment (plus its `loop_depth`, `cold` flag, trailing branch
//! kind, and provably dead outgoing GPR/NZCV masks) to a per-PID TSV file
//! under `<dir>/arm64-mine-<pid>.tsv` for offline canonicalization and
//! pattern ranking (`scripts/mine_arm64_peepholes.py`).

use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use wz_target::OptLevel;

use super::asm::{
    Assembler, BranchKind, Item, Label, RET_WORD, flags_dead_at, is_brk_word, is_udf_word,
    reg_dead_at,
};
use super::regs::{Cond, Size};

/// Environment variable naming the output directory for harvested ARM64 runs.
pub const MINE_PEEPHOLES_ENV: &str = "WHIZZLER_MINE_PEEPHOLES";

const NOP_WORD: u32 = 0xD503_201F;
const LIVENESS_LOOKAHEAD: usize = 16;

static MINE_DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
static MINE_FILE: OnceLock<Option<Mutex<File>>> = OnceLock::new();

fn mine_dir() -> Option<&'static PathBuf> {
    MINE_DIR
        .get_or_init(|| {
            std::env::var_os(MINE_PEEPHOLES_ENV)
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        })
        .as_ref()
}

fn mine_file() -> Option<&'static Mutex<File>> {
    MINE_FILE
        .get_or_init(|| {
            let dir = mine_dir()?;
            if std::fs::create_dir_all(dir).is_err() {
                return None;
            }
            let path = dir.join(format!("arm64-mine-{}.tsv", std::process::id()));
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .ok()
                .map(Mutex::new)
        })
        .as_ref()
}

/// Returns `true` iff `WHIZZLER_MINE_PEEPHOLES` is set to a non-empty path.
#[inline]
pub fn enabled() -> bool {
    mine_dir().is_some()
}

/// Terminator immediately following a harvested straight-line word run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TailKind {
    None,
    BCond(Cond),
    Cbz { nonzero: bool, size: Size, rt: u8 },
    Tbz { nonzero: bool, rt: u8, bit: u8 },
    Ret,
    Call,
}

impl TailKind {
    fn is_cond_branch(self) -> bool {
        matches!(self, Self::BCond(_) | Self::Cbz { .. } | Self::Tbz { .. })
    }

    fn write_to(self, out: &mut String) {
        match self {
            Self::None => out.push('-'),
            Self::BCond(c) => {
                out.push_str("b.");
                out.push_str(cond_name(c));
            }
            Self::Cbz { nonzero, size, rt } => {
                let op = if nonzero { "cbnz" } else { "cbz" };
                let w = match size {
                    Size::W => 'w',
                    Size::X => 'x',
                };
                let _ = write!(out, "{op}:{w}:{rt}");
            }
            Self::Tbz { nonzero, rt, bit } => {
                let op = if nonzero { "tbnz" } else { "tbz" };
                let _ = write!(out, "{op}:{bit}:{rt}");
            }
            Self::Ret => out.push_str("ret"),
            Self::Call => out.push_str("call"),
        }
    }
}

/// One straight-line run of encoded ARM64 instructions within a basic block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MinedRun {
    pub opt_level: OptLevel,
    pub cold: bool,
    pub loop_depth: u32,
    pub dead_gpr_out: u32,
    pub flags_dead_out: bool,
    pub tail: TailKind,
    pub words: Vec<u32>,
}

fn cond_name(c: Cond) -> &'static str {
    match c {
        Cond::Eq => "eq",
        Cond::Ne => "ne",
        Cond::Hs => "hs",
        Cond::Lo => "lo",
        Cond::Mi => "mi",
        Cond::Pl => "pl",
        Cond::Vs => "vs",
        Cond::Vc => "vc",
        Cond::Hi => "hi",
        Cond::Ls => "ls",
        Cond::Ge => "ge",
        Cond::Lt => "lt",
        Cond::Gt => "gt",
        Cond::Le => "le",
        Cond::Al => "al",
        Cond::Nv => "nv",
    }
}

fn opt_tag(opt: OptLevel) -> &'static str {
    match opt {
        OptLevel::None => "0",
        OptLevel::Less => "1",
        OptLevel::Default => "2",
        OptLevel::Aggressive => "3",
        OptLevel::Size => "s",
        OptLevel::MinSize => "z",
    }
}

/// Returns `true` if `w` breaks a straight-line peephole run (NOP padding,
/// control transfer, trap/exception, or memory/instruction barrier).
#[inline]
fn is_run_breaker_word(w: u32) -> bool {
    w == NOP_WORD
        || w == RET_WORD
        || is_brk_word(w)
        || is_udf_word(w)
        // BR / BLR / RET / ERET / DRPS
        || (w & 0xFE00_0000) == 0xD600_0000
        // SVC / HVC / SMC / BRK / HLT
        || (w & 0xFF00_0000) == 0xD400_0000
        // B / BL
        || (w & 0x7C00_0000) == 0x1400_0000
        // B.cond
        || (w & 0xFE00_0010) == 0x5400_0000
        // CBZ / CBNZ / TBZ / TBNZ
        || (w & 0x7C00_0000) == 0x3400_0000
        // DSB / DMB / ISB / CLREX
        || (w & 0xFFFF_F000) == 0xD503_3000
}

fn classify_tail(item: Option<&Item>) -> TailKind {
    match item {
        Some(Item::Branch { kind: BranchKind::BCond(c), .. }) => TailKind::BCond(*c),
        Some(Item::Branch { kind: BranchKind::Cbz { nonzero, size, rt }, .. }) => TailKind::Cbz {
            nonzero: *nonzero,
            size: *size,
            rt: rt.index(),
        },
        Some(Item::Branch { kind: BranchKind::Tbz { nonzero, rt, bit }, .. }) => TailKind::Tbz {
            nonzero: *nonzero,
            rt: rt.index(),
            bit: *bit,
        },
        Some(Item::Branch { kind: BranchKind::Bl, .. }) => TailKind::Call,
        Some(Item::Word(w)) if *w == RET_WORD => TailKind::Ret,
        Some(Item::Word(w)) if (*w & 0xFFFF_FC1F) == 0xD63F_0000 => TailKind::Call,
        _ => TailKind::None,
    }
}

/// Formats `runs` into TSV lines ready for `scripts/mine_arm64_peepholes.py`.
pub fn format_runs_tsv(runs: &[MinedRun]) -> String {
    let mut out = String::with_capacity(runs.len() * 48);
    for run in runs {
        let _ = write!(
            out,
            "{}\t{}\t{}\t{:08x}\t{}\t",
            opt_tag(run.opt_level),
            u8::from(run.cold),
            run.loop_depth,
            run.dead_gpr_out,
            u8::from(run.flags_dead_out),
        );
        run.tail.write_to(&mut out);
        out.push('\t');
        for (idx, w) in run.words.iter().enumerate() {
            if idx > 0 {
                out.push(' ');
            }
            let _ = write!(out, "{w:08x}");
        }
        out.push('\n');
    }
    out
}

impl Assembler {
    /// Collects all straight-line `Item::Word` runs from the finalized instruction
    /// stream together with loop depth, coldness, and conservative dead-out masks.
    pub fn collect_peephole_runs(
        &self,
        opt_level: OptLevel,
        func_is_cold: bool,
        block_meta: impl IntoIterator<Item = (Label, u32, bool)>,
    ) -> Vec<MinedRun> {
        let mut label_meta: Vec<(u32, bool)> = Vec::new();
        for (lbl, depth, cold) in block_meta {
            let idx = lbl.index() as usize;
            if idx >= label_meta.len() {
                label_meta.resize(idx + 1, (0, func_is_cold));
            }
            label_meta[idx] = (depth, func_is_cold || cold);
        }

        let mut runs = Vec::new();
        let mut cur_words: Vec<u32> = Vec::new();
        let mut cur_depth: u32 = 0;
        let mut cur_cold: bool = func_is_cold;

        let flush = |runs: &mut Vec<MinedRun>,
                     cur_words: &mut Vec<u32>,
                     end_idx: usize,
                     cur_depth: u32,
                     cur_cold: bool| {
            let tail = classify_tail(self.items.get(end_idx));
            let min_len = if tail.is_cond_branch() { 1 } else { 2 };
            if cur_words.len() >= min_len {
                let mut dead_gpr_out = 0u32;
                for r in 0..31usize {
                    if reg_dead_at(&self.items, end_idx, r, LIVENESS_LOOKAHEAD) {
                        dead_gpr_out |= 1u32 << r;
                    }
                }
                let flags_dead_out = flags_dead_at(&self.items, end_idx, LIVENESS_LOOKAHEAD);
                runs.push(MinedRun {
                    opt_level,
                    cold: cur_cold,
                    loop_depth: cur_depth,
                    dead_gpr_out,
                    flags_dead_out,
                    tail,
                    words: std::mem::take(cur_words),
                });
            } else {
                cur_words.clear();
            }
        };

        for (idx, item) in self.items.iter().enumerate() {
            match *item {
                Item::Word(w) if !is_run_breaker_word(w) => {
                    cur_words.push(w);
                }
                Item::Bind(lbl) => {
                    flush(&mut runs, &mut cur_words, idx, cur_depth, cur_cold);
                    if let Some(&(depth, cold)) = label_meta.get(lbl.index() as usize) {
                        cur_depth = depth;
                        cur_cold = cold;
                    }
                }
                _ => {
                    flush(&mut runs, &mut cur_words, idx, cur_depth, cur_cold);
                }
            }
        }
        flush(&mut runs, &mut cur_words, self.items.len(), cur_depth, cur_cold);
        runs
    }

    /// Harvests straight-line ARM64 runs and appends them to the per-PID file
    /// under `WHIZZLER_MINE_PEEPHOLES`. No-op unless [`enabled`] is true.
    pub fn mine_peephole_windows(
        &self,
        opt_level: OptLevel,
        func_is_cold: bool,
        block_meta: impl IntoIterator<Item = (Label, u32, bool)>,
    ) {
        let Some(file_lock) = mine_file() else {
            return;
        };
        let runs = self.collect_peephole_runs(opt_level, func_is_cold, block_meta);
        if runs.is_empty() {
            return;
        }
        let payload = format_runs_tsv(&runs);
        if let Ok(mut f) = file_lock.lock() {
            let _ = f.write_all(payload.as_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::inst::{A64Inst, AddSubOp, LogicImmOp};
    use crate::enc::regs::Gpr;

    #[test]
    fn collects_runs_with_loop_meta_tail_and_dead_masks() {
        let mut a = Assembler::new();
        let l_loop = a.new_label();
        let l_exit = a.new_label();
        let (x0, x1, x2, x8) = (Gpr::new(0), Gpr::new(1), Gpr::new(2), Gpr::new(8));

        // Entry block (depth 0): 2 instructions before loop label, x8 overwritten inside loop.
        a.emit(A64Inst::AddSubImm {
            op: AddSubOp::Add,
            size: Size::X,
            rd: x8,
            rn: x0,
            imm12: 8,
            lsl12: false,
        });
        a.emit(A64Inst::AddSubImm {
            op: AddSubOp::Add,
            size: Size::X,
            rd: x1,
            rn: x8,
            imm12: 4,
            lsl12: false,
        });

        // Loop block (depth 1): `and w8, w1, #1; cbz w8, l_exit`.
        a.bind(l_loop);
        a.emit(A64Inst::logic_imm(LogicImmOp::And, Size::W, x8, x1, 1).unwrap());
        a.cbz(Size::W, x8, l_exit);

        // Fallthrough still in loop (depth 1): 2 instructions before `ret`.
        a.emit(A64Inst::AddSubImm {
            op: AddSubOp::Adds,
            size: Size::X,
            rd: x0,
            rn: x1,
            imm12: 1,
            lsl12: false,
        });
        a.emit(A64Inst::AddSubImm {
            op: AddSubOp::Add,
            size: Size::X,
            rd: x2,
            rn: x0,
            imm12: 2,
            lsl12: false,
        });
        a.emit(A64Inst::Ret { rn: Gpr::LR });

        a.bind(l_exit);
        a.emit(A64Inst::Ret { rn: Gpr::LR });

        let runs = a.collect_peephole_runs(
            OptLevel::Aggressive,
            false,
            [(l_loop, 1, false), (l_exit, 0, true)],
        );
        assert_eq!(runs.len(), 3, "expected entry, loop-head, and loop-body runs");

        // Run 0: entry block, depth 0, x8 is killed by `and w8, w1, #1` at start of l_loop.
        assert_eq!(runs[0].loop_depth, 0);
        assert!(!runs[0].cold);
        assert_eq!(runs[0].words.len(), 2);
        assert_eq!(runs[0].tail, TailKind::None);
        assert_ne!(runs[0].dead_gpr_out & (1 << 8), 0, "x8 should be provably dead");
        assert_eq!(runs[0].dead_gpr_out & (1 << 1), 0, "x1 is read by l_loop");

        // Run 1: single instruction before cbz is kept because tail is conditional branch.
        assert_eq!(runs[1].loop_depth, 1);
        assert_eq!(runs[1].words.len(), 1);
        assert_eq!(runs[1].tail, TailKind::Cbz { nonzero: false, size: Size::W, rt: 8 });

        // Run 2: loop body ending at `ret` (flags dead at ret, x2 scratch dead at ret).
        assert_eq!(runs[2].loop_depth, 1);
        assert_eq!(runs[2].words.len(), 2);
        assert_eq!(runs[2].tail, TailKind::Ret);
        assert!(runs[2].flags_dead_out, "NZCV must be dead at ret");

        let tsv = format_runs_tsv(&runs);
        let lines: Vec<&str> = tsv.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[1].contains("\t1\t") && lines[1].contains("\tcbz:w:8\t"));
        assert!(lines[2].contains("\tret\t"));
    }

    #[test]
    fn splits_on_nop_and_skips_single_non_branch_word() {
        let mut a = Assembler::new();
        let (x0, x1) = (Gpr::new(0), Gpr::new(1));
        a.emit(A64Inst::AddSubImm {
            op: AddSubOp::Add,
            size: Size::X,
            rd: x0,
            rn: x1,
            imm12: 1,
            lsl12: false,
        });
        a.emit(A64Inst::Nop);
        a.emit(A64Inst::AddSubImm {
            op: AddSubOp::Add,
            size: Size::X,
            rd: x0,
            rn: x0,
            imm12: 2,
            lsl12: false,
        });
        a.emit(A64Inst::Ret { rn: Gpr::LR });

        let runs = a.collect_peephole_runs(OptLevel::Default, false, []);
        assert!(runs.is_empty(), "single words separated by NOP and ret should be skipped");
    }
}
