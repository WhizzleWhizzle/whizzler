//! Opt-in post-emission x86-64 straight-line instruction window harvester.
//!
//! Activated exclusively when `WHIZZLER_MINE_PEEPHOLES=<dir>` is set in the
//! environment (matching `wz-arm64`'s `TS-1988` interface). When unset,
//! [`enabled`] resolves to a single cached `OnceLock` check with zero
//! allocation and zero behavioral effect on codegen.
//!
//! When enabled, [`mine_function`] runs right after emission/relaxation and
//! records each straight-line basic-block instruction run (plus `opt_level`,
//! `cold`, `loop_depth`, conservative dead outgoing GPR/XMM/EFLAGS masks,
//! trailing terminator kind, and function symbol name) to a per-PID TSV file
//! under `<dir>/x86_64-mine-<pid>.tsv` for offline canonicalization, ranking,
//! and NoCompiler/typed-assembly export (`mine_x86_64_peepholes`).

use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use wz_target::OptLevel;

use crate::abi::AbiKind;
use crate::enc::x64_decode::{DecodedX64, TailKind, decode_one, gpr_bit, xmm_bit};

/// Environment variable naming the output directory for harvested x86-64 runs.
pub const MINE_PEEPHOLES_ENV: &str = "WHIZZLER_MINE_PEEPHOLES";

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
            let path = dir.join(format!("x86_64-mine-{}.tsv", std::process::id()));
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

/// Metadata for one machine block used during harvesting.
#[derive(Clone, Copy, Debug)]
pub struct BlockMeta {
    pub offset: u32,
    pub loop_depth: u32,
    pub cold: bool,
}

/// One straight-line run of encoded x86-64 instructions within a basic block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MinedRun {
    pub opt_level: OptLevel,
    pub cold: bool,
    pub loop_depth: u32,
    pub dead_gpr_out: u16,
    pub dead_xmm_out: u16,
    pub flags_dead_out: bool,
    pub tail: TailKind,
    pub func_name: String,
    pub inst_bytes: Vec<Vec<u8>>,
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

fn sanitize_func_name(name: &str) -> String {
    let mut s = String::with_capacity(name.len().min(128));
    for ch in name.chars().take(128) {
        if ch == '\t' || ch == '\n' || ch == '\r' {
            s.push('_');
        } else {
            s.push(ch);
        }
    }
    if s.is_empty() {
        s.push('-');
    }
    s
}

/// Conservative dead-register/flag masks at `ret` for a given calling convention.
fn ret_dead_masks(abi: AbiKind) -> (u16, u16) {
    // At `ret`, caller-saved volatile regs that are NOT return regs are dead.
    // Keep `rax`/`rdx` live (2-reg integer/pair returns) and `xmm0`/`xmm1` live (FP/vec returns).
    let live_gpr = gpr_bit(0) | gpr_bit(2) | gpr_bit(4) | gpr_bit(5);
    let volatile_gpr = match abi {
        AbiKind::Win64 => {
            gpr_bit(0) | gpr_bit(1) | gpr_bit(2) | gpr_bit(8) | gpr_bit(9) | gpr_bit(10) | gpr_bit(11)
        }
        AbiKind::SysV64 => {
            gpr_bit(0)
                | gpr_bit(1)
                | gpr_bit(2)
                | gpr_bit(6)
                | gpr_bit(7)
                | gpr_bit(8)
                | gpr_bit(9)
                | gpr_bit(10)
                | gpr_bit(11)
        }
    };
    let live_xmm = xmm_bit(0) | xmm_bit(1);
    let volatile_xmm = match abi {
        AbiKind::Win64 => 0x003F, // xmm0..xmm5
        AbiKind::SysV64 => 0xFFFF, // xmm0..xmm15
    };
    (volatile_gpr & !live_gpr, volatile_xmm & !live_xmm)
}

/// Conservative lookahead from `start_idx` in a decoded instruction slice for one function.
/// Returns `(dead_gpr_mask, dead_xmm_mask, flags_dead)`.
fn lookahead_dead(
    stream: &[(u32, DecodedX64)],
    start_idx: usize,
    tail: TailKind,
    abi: AbiKind,
) -> (u16, u16, bool) {
    match tail {
        TailKind::Ret => {
            let (dg, dx) = ret_dead_masks(abi);
            return (dg, dx, true);
        }
        TailKind::Call => {
            // Caller-saved scratch regs may be args, so stay conservative on GPR/XMM,
            // but EFLAGS is always dead across a call.
            return (0, 0, true);
        }
        TailKind::Jcc(_) => {
            // Conditional branch reads EFLAGS directly.
            return (0, 0, false);
        }
        TailKind::None => {}
    }

    let mut read_gpr = 0u16;
    let mut dead_gpr = 0u16;
    let mut read_xmm = 0u16;
    let mut dead_xmm = 0u16;
    let mut flags_read = false;
    let mut flags_dead = false;

    for (_, ins) in stream.iter().skip(start_idx).take(LIVENESS_LOOKAHEAD) {
        if !ins.decoded {
            break;
        }
        if ins.tail == Some(TailKind::Ret) {
            let (rg, rx) = ret_dead_masks(abi);
            dead_gpr |= rg & !read_gpr;
            dead_xmm |= rx & !read_xmm;
            if !flags_read {
                flags_dead = true;
            }
            break;
        }
        if ins.tail == Some(TailKind::Call) {
            if !flags_read {
                flags_dead = true;
            }
            break;
        }
        if ins.is_breaker {
            break;
        }
        read_gpr |= ins.reads_gpr & !dead_gpr;
        dead_gpr |= ins.writes_gpr & !read_gpr;
        read_xmm |= ins.reads_xmm & !dead_xmm;
        dead_xmm |= ins.writes_xmm & !read_xmm;
        if ins.reads_flags && !flags_dead {
            flags_read = true;
        } else if ins.writes_flags && !flags_read {
            flags_dead = true;
        }
    }
    (dead_gpr, dead_xmm, flags_dead)
}

/// Collects all straight-line x86-64 runs from finalized code bytes (`0..code_end`)
/// together with per-block loop depth, coldness, and conservative dead-out masks.
pub fn collect_peephole_runs(
    code: &[u8],
    code_end: usize,
    opt_level: OptLevel,
    func_is_cold: bool,
    abi: AbiKind,
    func_name: &str,
    blocks: &[BlockMeta],
) -> Vec<MinedRun> {
    let limit = code_end.min(code.len());
    if limit == 0 {
        return Vec::new();
    }

    // Sort unique block start offsets in ascending byte order.
    let mut sorted_blocks: Vec<BlockMeta> = blocks
        .iter()
        .copied()
        .filter(|b| (b.offset as usize) < limit)
        .collect();
    sorted_blocks.sort_by_key(|b| b.offset);

    // Decode linear instruction stream from 0..limit, resetting at block boundaries
    // so any misaligned data/padding never desynchronizes subsequent blocks.
    let mut decoded_stream: Vec<(u32, DecodedX64)> = Vec::new();
    let mut block_starts: Vec<(usize, u32, bool)> = Vec::new();

    if sorted_blocks.is_empty() {
        let mut off = 0usize;
        block_starts.push((0, 0, func_is_cold));
        while off < limit {
            let d = decode_one(&code[off..limit]);
            let step = d.len.max(1);
            decoded_stream.push((off as u32, d));
            off += step;
        }
    } else {
        for (idx, bm) in sorted_blocks.iter().enumerate() {
            let start = bm.offset as usize;
            let end = sorted_blocks
                .get(idx + 1)
                .map_or(limit, |n| (n.offset as usize).min(limit));
            if start >= end {
                continue;
            }
            block_starts.push((decoded_stream.len(), bm.loop_depth, func_is_cold || bm.cold));
            let mut off = start;
            while off < end {
                let d = decode_one(&code[off..end]);
                let step = d.len.max(1);
                decoded_stream.push((off as u32, d));
                off += step;
            }
        }
    }

    let clean_name = sanitize_func_name(func_name);
    let mut runs = Vec::new();
    let mut cur_bytes: Vec<Vec<u8>> = Vec::new();
    let mut cur_depth = 0u32;
    let mut cur_cold = func_is_cold;
    let mut b_ptr = 0usize;

    let flush = |runs: &mut Vec<MinedRun>,
                 cur_bytes: &mut Vec<Vec<u8>>,
                 end_idx: usize,
                 tail: TailKind,
                 depth: u32,
                 cold: bool| {
        let min_len = if tail.is_cond_branch() { 1 } else { 2 };
        if cur_bytes.len() >= min_len {
            let (dead_gpr_out, dead_xmm_out, flags_dead_out) =
                lookahead_dead(&decoded_stream, end_idx, tail, abi);
            runs.push(MinedRun {
                opt_level,
                cold,
                loop_depth: depth,
                dead_gpr_out,
                dead_xmm_out,
                flags_dead_out,
                tail,
                func_name: clean_name.clone(),
                inst_bytes: std::mem::take(cur_bytes),
            });
        } else {
            cur_bytes.clear();
        }
    };

    for (idx, (off, ins)) in decoded_stream.iter().enumerate() {
        while b_ptr < block_starts.len() && block_starts[b_ptr].0 == idx {
            if !cur_bytes.is_empty() {
                flush(&mut runs, &mut cur_bytes, idx, TailKind::None, cur_depth, cur_cold);
            }
            cur_depth = block_starts[b_ptr].1;
            cur_cold = block_starts[b_ptr].2;
            b_ptr += 1;
        }
        if ins.is_breaker || !ins.decoded {
            let tail = ins.tail.unwrap_or(TailKind::None);
            flush(&mut runs, &mut cur_bytes, idx + 1, tail, cur_depth, cur_cold);
        } else {
            let start = *off as usize;
            let end = (start + ins.len).min(limit);
            cur_bytes.push(code[start..end].to_vec());
        }
    }
    flush(
        &mut runs,
        &mut cur_bytes,
        decoded_stream.len(),
        TailKind::None,
        cur_depth,
        cur_cold,
    );
    runs
}

/// Formats `runs` into TSV lines ready for `mine_x86_64_peepholes`.
pub fn format_runs_tsv(runs: &[MinedRun]) -> String {
    let mut out = String::with_capacity(runs.len() * 64);
    for run in runs {
        let _ = write!(
            out,
            "{}\t{}\t{}\t{:04x}\t{:04x}\t{}\t",
            opt_tag(run.opt_level),
            u8::from(run.cold),
            run.loop_depth,
            run.dead_gpr_out,
            run.dead_xmm_out,
            u8::from(run.flags_dead_out),
        );
        run.tail.write_to(&mut out);
        out.push('\t');
        out.push_str(&run.func_name);
        out.push('\t');
        for (i, ib) in run.inst_bytes.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            for &b in ib {
                let _ = write!(out, "{b:02x}");
            }
        }
        out.push('\n');
    }
    out
}

/// Harvests straight-line x86-64 runs from a compiled function and appends them to
/// `<WHIZZLER_MINE_PEEPHOLES>/x86_64-mine-<pid>.tsv`. No-op unless [`enabled`].
#[allow(clippy::too_many_arguments)]
pub fn mine_function(
    code: &[u8],
    code_end: usize,
    opt_level: OptLevel,
    func_is_cold: bool,
    abi: AbiKind,
    func_name: &str,
    blocks: &[BlockMeta],
) {
    let Some(file_lock) = mine_file() else {
        return;
    };
    let runs = collect_peephole_runs(code, code_end, opt_level, func_is_cold, abi, func_name, blocks);
    if runs.is_empty() {
        return;
    }
    let payload = format_runs_tsv(&runs);
    if let Ok(mut f) = file_lock.lock() {
        let _ = f.write_all(payload.as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::asm::Assembler;
    use crate::enc::encode::AluOp;
    use crate::enc::regs::{Cc, Gpr, GprRm, GprSize, Mem};
    use wz_target::ObjectFormat;

    #[test]
    fn collects_runs_with_loop_depth_tail_and_dead_masks() {
        let mut asm = Assembler::new();
        let l_loop = asm.create_label();
        let l_exit = asm.create_label();

        // Block 0 (depth 0): `mov r10, rcx; add r10, 8; mov rax, [r10]` -> falls into loop
        // where `r10` is immediately overwritten (`xor r10d, r10d`), so `r10` is provably dead.
        asm.mov_rr(GprSize::B64, Gpr::R10, Gpr::Rcx).unwrap();
        asm.alu_ri(AluOp::Add, GprSize::B64, GprRm::Reg(Gpr::R10), 8).unwrap();
        asm.mov_rm(GprSize::B64, Gpr::Rax, Mem::base(Gpr::R10, 0)).unwrap();

        // Block 1 (depth 1): `xor r10d, r10d; test eax, eax; je l_exit`
        asm.bind_label(l_loop);
        let loop_off_lbl = l_loop;
        asm.alu_rr(AluOp::Xor, GprSize::B32, Gpr::R10, Gpr::R10).unwrap();
        asm.test_rr(GprSize::B32, Gpr::Rax, Gpr::Rax).unwrap();
        asm.jcc_label(Cc::E, l_exit);

        // Block 2 (depth 1): `add rax, 1; mov r11, rax; ret`
        let l_body = asm.create_label();
        asm.bind_label(l_body);
        asm.alu_ri(AluOp::Add, GprSize::B64, GprRm::Reg(Gpr::Rax), 1).unwrap();
        asm.mov_rr(GprSize::B64, Gpr::R11, Gpr::Rax).unwrap();
        asm.ret();

        asm.bind_label(l_exit);
        asm.ret();

        let assembled = asm.finish(ObjectFormat::Coff).unwrap();
        let blocks = [
            BlockMeta { offset: 0, loop_depth: 0, cold: false },
            BlockMeta { offset: assembled.label_offsets[loop_off_lbl.0 as usize], loop_depth: 1, cold: false },
            BlockMeta { offset: assembled.label_offsets[l_body.0 as usize], loop_depth: 1, cold: false },
            BlockMeta { offset: assembled.label_offsets[l_exit.0 as usize], loop_depth: 0, cold: true },
        ];
        let runs = collect_peephole_runs(
            &assembled.bytes,
            assembled.code_end as usize,
            OptLevel::Aggressive,
            false,
            AbiKind::Win64,
            "demo_fn",
            &blocks,
        );
        assert_eq!(runs.len(), 3, "expected 3 runs, got {runs:#?}");
        assert_eq!(runs[0].loop_depth, 0);
        assert_eq!(runs[0].inst_bytes.len(), 3);
        assert_ne!(runs[0].dead_gpr_out & gpr_bit(10), 0, "r10 overwritten by xor r10d,r10d");
        assert!(runs[0].flags_dead_out, "flags overwritten by xor r10d,r10d");

        assert_eq!(runs[1].loop_depth, 1);
        assert_eq!(runs[1].tail, TailKind::Jcc(Cc::E as u8));
        assert!(!runs[1].flags_dead_out, "je reads flags");

        assert_eq!(runs[2].loop_depth, 1);
        assert_eq!(runs[2].tail, TailKind::Ret);
        assert!(runs[2].flags_dead_out, "flags dead at ret");
        assert_ne!(runs[2].dead_gpr_out & gpr_bit(11), 0, "r11 volatile dead at Win64 ret");

        let tsv = format_runs_tsv(&runs);
        assert_eq!(tsv.lines().count(), 3);
        assert!(tsv.contains("\tje\tdemo_fn\t"));
        assert!(tsv.contains("\tret\tdemo_fn\t"));
    }
}
