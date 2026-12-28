//! Clean-room A64 SVE & SVE2 binary encoding parity tests against `llvm-mc`,
//! plus `arm64_sve_env()` validation, scalable spill/frame layout, DWARF `VG` (46)
//! unwind expressions, and Apple Silicon (`Os::MacOs`) fail-closed safety.

use std::io::Write;
use std::process::{Command, Stdio};

use wz_arm64::emit_sve::{
    DW_REG_P_BASE, DW_REG_VG, DW_REG_Z_BASE, SveEmitRegs, SveFrameLayout, emit_sve_ldr_p_offset,
    emit_sve_ldr_z_offset, emit_sve_move_p, emit_sve_move_z, emit_sve_op, emit_sve_str_p_offset,
    emit_sve_str_z_offset, ensure_sve_target_allowed,
};
use wz_arm64::enc::Gpr;
use wz_arm64::enc::sve::{
    self, PRegSve, PredPattern, SveAsm, SvePredMode, SvePrfOp, SveSize, ZReg, p, z,
};
use wz_arm64::regs::{arm64_sve_env, env_for_os, pffr, pp, pv, pz};
use wz_ir::sve::{SVE_FLAG_LANE, SVE_FLAG_SIGNED, SVE_FLAG_TOP, SveData, SveOpCode};
use wz_ir::{PRED_MERGING, PRED_NONE};
use wz_obj::CfiOp;
use wz_regalloc::{AllocOutput, PRegSet, RegClass, SpillSlotDesc, SpillSlotTable};
use wz_target::Os;

// Setting WZ_LLVM_MC makes the oracle mandatory (used by the cross CI job).
fn llvm_mc() -> Option<&'static std::ffi::OsStr> {
    static MC: std::sync::OnceLock<Option<std::ffi::OsString>> = std::sync::OnceLock::new();
    MC.get_or_init(|| {
        std::env::var_os("WZ_LLVM_MC").or_else(|| {
            ["llvm-mc", "/opt/homebrew/opt/llvm/bin/llvm-mc"]
                .into_iter()
                .find(|path| Command::new(path).arg("--version").output().is_ok_and(|o| o.status.success()))
                .map(Into::into)
        })
    }).as_deref()
}

fn assert_assembly(words: &[u32], lines: &[&str]) {
    assert_eq!(words.len(), lines.len());
    if let Some(mc) = llvm_mc() {
        assert_eq!(words, llvm_mc_assemble_batch(mc, lines));
    }
}

fn llvm_mc_assemble_batch(mc: &std::ffi::OsStr, lines: &[&str]) -> Vec<u32> {
    let mut child = Command::new(mc)
        .args([
            "-triple=aarch64-unknown-linux-gnu",
            "-mattr=+sve,+sve2,+f32mm,+f64mm,+i8mm,+bf16,+sve2-aes,+sve2-sm4,+sve2-sha3,+sve2-bitperm",
            "--show-encoding",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn llvm-mc");

    {
        let stdin = child.stdin.as_mut().expect("stdin");
        for line in lines {
            writeln!(stdin, "{line}").expect("write asm line");
        }
    }

    let output = child.wait_with_output().expect("wait llvm-mc");
    assert!(
        output.status.success(),
        "llvm-mc failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut words = Vec::with_capacity(lines.len());
    for line in stdout.lines() {
        if let Some(pos) = line.find("encoding: [") {
            let rest = &line[pos + 11..];
            let end = rest.find(']').expect("closing bracket");
            let bytes: Vec<u8> = rest[..end]
                .split(',')
                .map(|tok| {
                    let s = tok.trim().strip_prefix("0x").expect("0x hex byte");
                    u8::from_str_radix(s, 16).expect("valid hex byte")
                })
                .collect();
            assert_eq!(bytes.len(), 4, "expected 4-byte A64 instruction: {line}");
            words.push(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
        }
    }
    assert_eq!(
        words.len(),
        lines.len(),
        "llvm-mc returned {} words for {} lines",
        words.len(),
        lines.len()
    );
    words
}

fn verify_cases(cases: &[(&str, u32)]) {
    let asm_lines: Vec<&str> = cases.iter().map(|&(s, _)| s).collect();
    let Some(mc) = llvm_mc() else {
        eprintln!("Skipping differential comparison because llvm-mc is unavailable");
        return;
    };
    let expected = llvm_mc_assemble_batch(mc, &asm_lines);
    let mut mismatches = Vec::new();
    for (idx, (&(asm, got), &want)) in cases.iter().zip(expected.iter()).enumerate() {
        if got != want {
            mismatches.push(format!(
                "[{idx}] `{asm}`: got 0x{got:08x}, llvm-mc 0x{want:08x} (xor 0x{:08x})",
                got ^ want
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "SVE/SVE2 encoding mismatches ({}/{}):\n{}",
        mismatches.len(),
        cases.len(),
        mismatches.join("\n")
    );
}

#[test]
fn sve_predicate_vl_and_count_encodings_match_llvm_mc() {
    let cases: Vec<(&str, u32)> = vec![
        ("ptrue p0.b, all", sve::ptrue_all(SveSize::B, p(0))),
        ("ptrue p3.s, vl4", sve::ptrue(SveSize::S, p(3), PredPattern::Vl4 as u8, false)),
        ("ptrues p7.d, pow2", sve::ptrue(SveSize::D, p(7), PredPattern::Pow2 as u8, true)),
        ("pfalse p5.b", sve::pfalse(p(5))),
        ("ptest p2, p6.b", sve::ptest(p(2), p(6))),
        ("cntp x4, p1, p3.b", sve::cntp(SveSize::B, Gpr::new(4), p(1), p(3))),
        ("cntp x9, p7, p12.d", sve::cntp(SveSize::D, Gpr::new(9), p(7), p(12))),
        ("and p0.b, p1/z, p2.b, p3.b", sve::and_p(p(0), p(1), p(2), p(3), false)),
        ("ands p4.b, p5/z, p6.b, p7.b", sve::and_p(p(4), p(5), p(6), p(7), true)),
        ("bic p0.b, p1/z, p2.b, p3.b", sve::bic_p(p(0), p(1), p(2), p(3), false)),
        ("eor p0.b, p1/z, p2.b, p3.b", sve::eor_p(p(0), p(1), p(2), p(3), false)),
        ("orr p0.b, p1/z, p2.b, p3.b", sve::orr_p(p(0), p(1), p(2), p(3), false)),
        ("orn p0.b, p1/z, p2.b, p3.b", sve::orn_p(p(0), p(1), p(2), p(3), false)),
        ("nor p0.b, p1/z, p2.b, p3.b", sve::nor_p(p(0), p(1), p(2), p(3), false)),
        ("nand p0.b, p1/z, p2.b, p3.b", sve::nand_p(p(0), p(1), p(2), p(3), false)),
        ("sel p0.b, p1, p2.b, p3.b", sve::sel_p(p(0), p(1), p(2), p(3))),
        ("mov p4.b, p9.b", sve::mov_p(p(4), p(9))),
        ("not p2.b, p1/z, p3.b", sve::not_p(p(2), p(1), p(3))),
        ("brka p0.b, p1/z, p2.b", sve::brka(p(0), p(1), p(2), SvePredMode::Zeroing, false)),
        ("brka p0.b, p1/m, p2.b", sve::brka(p(0), p(1), p(2), SvePredMode::Merging, false)),
        ("brkb p0.b, p1/z, p2.b", sve::brkb(p(0), p(1), p(2), SvePredMode::Zeroing, false)),
        ("brkb p0.b, p1/m, p2.b", sve::brkb(p(0), p(1), p(2), SvePredMode::Merging, false)),
        ("brkn p3.b, p1/z, p2.b, p3.b", sve::brkn(p(3), p(1), p(2), false)),
        ("brkpa p0.b, p1/z, p2.b, p3.b", sve::brkpa(p(0), p(1), p(2), p(3), false)),
        ("brkpb p0.b, p1/z, p2.b, p3.b", sve::brkpb(p(0), p(1), p(2), p(3), false)),
        ("pfirst p4.b, p1, p4.b", sve::pfirst(p(4), p(1))),
        ("pnext p4.s, p1, p4.s", sve::pnext(SveSize::S, p(4), p(1))),
        ("punpklo p2.h, p5.b", sve::punpklo(p(2), p(5))),
        ("punpkhi p2.h, p5.b", sve::punpkhi(p(2), p(5))),
        ("rev p0.s, p1.s", sve::rev_p(SveSize::S, p(0), p(1))),
        ("trn1 p0.s, p1.s, p2.s", sve::trn1_p(SveSize::S, p(0), p(1), p(2))),
        ("trn2 p0.s, p1.s, p2.s", sve::trn2_p(SveSize::S, p(0), p(1), p(2))),
        ("uzp1 p0.s, p1.s, p2.s", sve::uzp1_p(SveSize::S, p(0), p(1), p(2))),
        ("uzp2 p0.s, p1.s, p2.s", sve::uzp2_p(SveSize::S, p(0), p(1), p(2))),
        ("zip1 p0.s, p1.s, p2.s", sve::zip1_p(SveSize::S, p(0), p(1), p(2))),
        ("zip2 p0.s, p1.s, p2.s", sve::zip2_p(SveSize::S, p(0), p(1), p(2))),
        ("rdffr p0.b", sve::rdffr_unpred(p(0))),
        ("rdffr p0.b, p1/z", sve::rdffr(p(0), p(1), false)),
        ("setffr", sve::setffr()),
        ("wrffr p2.b", sve::wrffr(p(2))),
        ("whilelt p0.s, x1, x2", sve::whilelt(SveSize::S, true, p(0), Gpr::new(1), Gpr::new(2))),
        ("whilelt p0.s, w1, w2", sve::whilelt(SveSize::S, false, p(0), Gpr::new(1), Gpr::new(2))),
        ("whilele p0.d, x3, x4", sve::whilele(SveSize::D, true, p(0), Gpr::new(3), Gpr::new(4))),
        ("whilelo p0.b, x5, x6", sve::whilelo(SveSize::B, true, p(0), Gpr::new(5), Gpr::new(6))),
        ("whilels p0.h, x7, x8", sve::whilels(SveSize::H, true, p(0), Gpr::new(7), Gpr::new(8))),
        ("whilege p0.s, x1, x2", sve::whilege(SveSize::S, true, p(0), Gpr::new(1), Gpr::new(2))),
        ("whilegt p0.s, x1, x2", sve::whilegt(SveSize::S, true, p(0), Gpr::new(1), Gpr::new(2))),
        ("whilehi p0.s, x1, x2", sve::whilehi(SveSize::S, true, p(0), Gpr::new(1), Gpr::new(2))),
        ("whilehs p0.s, x1, x2", sve::whilehs(SveSize::S, true, p(0), Gpr::new(1), Gpr::new(2))),
        ("whilerw p0.s, x1, x2", sve::whilerw(SveSize::S, p(0), Gpr::new(1), Gpr::new(2))),
        ("whilewr p0.s, x1, x2", sve::whilewr(SveSize::S, p(0), Gpr::new(1), Gpr::new(2))),
        ("addvl sp, sp, #-4", sve::addvl(Gpr::SP, Gpr::SP, -4)),
        ("addvl x0, x1, #15", sve::addvl(Gpr::new(0), Gpr::new(1), 15)),
        ("addpl sp, sp, #-2", sve::addpl(Gpr::SP, Gpr::SP, -2)),
        ("rdvl x0, #1", sve::rdvl(Gpr::new(0), 1)),
        ("rdvl x5, #-3", sve::rdvl(Gpr::new(5), -3)),
        ("cntb x0, all, mul #1", sve::cnt_elem(SveSize::B, Gpr::new(0), 31, 1)),
        ("cnth x1, all, mul #2", sve::cnt_elem(SveSize::H, Gpr::new(1), 31, 2)),
        ("cntw x2, all, mul #4", sve::cnt_elem(SveSize::S, Gpr::new(2), 31, 4)),
        ("cntd x3, all, mul #1", sve::cnt_elem(SveSize::D, Gpr::new(3), 31, 1)),
        ("sqincb x0, all, mul #1", sve::sat_incdec_scalar(SveSize::B, true, false, true, Gpr::new(0), 31, 1)),
        ("sqdecw x2, vl4, mul #2", sve::sat_incdec_scalar(SveSize::S, true, true, true, Gpr::new(2), 4, 2)),
        ("uqinch x3, all, mul #1", sve::sat_incdec_scalar(SveSize::H, false, false, true, Gpr::new(3), 31, 1)),
        ("uqdecd w4, all, mul #3", sve::sat_incdec_scalar(SveSize::D, false, true, false, Gpr::new(4), 31, 3)),
        ("sqinch z0.h, all, mul #1", sve::sat_incdec_vec(SveSize::H, true, false, z(0), 31, 1)),
        ("uqdecw z1.s, all, mul #2", sve::sat_incdec_vec(SveSize::S, false, true, z(1), 31, 2)),
        ("sqincp x0, p1.s", sve::sat_incdecp_scalar(SveSize::S, true, false, true, Gpr::new(0), p(1))),
        ("uqdecp x2, p3.d", sve::sat_incdecp_scalar(SveSize::D, false, true, true, Gpr::new(2), p(3))),
        ("sqincp z0.s, p1", sve::sat_incdecp_vec(SveSize::S, true, false, z(0), p(1))),
        ("uqdecp z2.d, p3", sve::sat_incdecp_vec(SveSize::D, false, true, z(2), p(3))),
    ];
    verify_cases(&cases);
}

#[test]
fn sve_memory_spill_gather_scatter_and_tuple_encodings_match_llvm_mc() {
    let cases: Vec<(&str, u32)> = vec![
        ("ldr z0, [sp, #0, mul vl]", sve::ldr_z(z(0), Gpr::SP, 0)),
        ("ldr z8, [x29, #-1, mul vl]", sve::ldr_z(z(8), Gpr::FP, -1)),
        ("ldr z23, [x1, #12, mul vl]", sve::ldr_z(z(23), Gpr::new(1), 12)),
        ("str z0, [sp, #0, mul vl]", sve::str_z(z(0), Gpr::SP, 0)),
        ("str z8, [x29, #-1, mul vl]", sve::str_z(z(8), Gpr::FP, -1)),
        ("str z23, [x1, #12, mul vl]", sve::str_z(z(23), Gpr::new(1), 12)),
        ("ldr p0, [sp, #0, mul vl]", sve::ldr_p(p(0), Gpr::SP, 0)),
        ("ldr p4, [x29, #-1, mul vl]", sve::ldr_p(p(4), Gpr::FP, -1)),
        ("ldr p15, [x1, #5, mul vl]", sve::ldr_p(p(15), Gpr::new(1), 5)),
        ("str p0, [sp, #0, mul vl]", sve::str_p(p(0), Gpr::SP, 0)),
        ("str p4, [x29, #-1, mul vl]", sve::str_p(p(4), Gpr::FP, -1)),
        ("str p15, [x1, #5, mul vl]", sve::str_p(p(15), Gpr::new(1), 5)),
        ("ld1b {z0.b}, p0/z, [x1]", sve::ld1_imm(SveSize::B, SveSize::B, false, z(0), p(0), Gpr::new(1), 0)),
        ("ld1b {z0.b}, p0/z, [x1, #2, mul vl]", sve::ld1_imm(SveSize::B, SveSize::B, false, z(0), p(0), Gpr::new(1), 2)),
        ("ld1b {z0.b}, p0/z, [x1, x2]", sve::ld1_reg(SveSize::B, SveSize::B, false, z(0), p(0), Gpr::new(1), Gpr::new(2))),
        ("ld1h {z3.h}, p2/z, [x4]", sve::ld1_imm(SveSize::H, SveSize::H, false, z(3), p(2), Gpr::new(4), 0)),
        ("ld1w {z5.s}, p3/z, [x6]", sve::ld1_imm(SveSize::S, SveSize::S, false, z(5), p(3), Gpr::new(6), 0)),
        ("ld1d {z7.d}, p4/z, [x8]", sve::ld1_imm(SveSize::D, SveSize::D, false, z(7), p(4), Gpr::new(8), 0)),
        ("ld1sb {z0.s}, p0/z, [x1]", sve::ld1_imm(SveSize::B, SveSize::S, true, z(0), p(0), Gpr::new(1), 0)),
        ("ld1sh {z0.d}, p0/z, [x1]", sve::ld1_imm(SveSize::H, SveSize::D, true, z(0), p(0), Gpr::new(1), 0)),
        ("ld1sw {z0.d}, p0/z, [x1]", sve::ld1_imm(SveSize::S, SveSize::D, true, z(0), p(0), Gpr::new(1), 0)),
        ("st1b {z0.b}, p0, [x1]", sve::st1_imm(SveSize::B, SveSize::B, z(0), p(0), Gpr::new(1), 0)),
        ("st1h {z3.h}, p2, [x4]", sve::st1_imm(SveSize::H, SveSize::H, z(3), p(2), Gpr::new(4), 0)),
        ("st1w {z5.s}, p3, [x6]", sve::st1_imm(SveSize::S, SveSize::S, z(5), p(3), Gpr::new(6), 0)),
        ("st1d {z7.d}, p4, [x8]", sve::st1_imm(SveSize::D, SveSize::D, z(7), p(4), Gpr::new(8), 0)),
        ("st1b {z0.s}, p0, [x1]", sve::st1_imm(SveSize::B, SveSize::S, z(0), p(0), Gpr::new(1), 0)),
        ("st1w {z0.d}, p0, [x1, x2, lsl #2]", sve::st1_reg(SveSize::S, SveSize::D, z(0), p(0), Gpr::new(1), Gpr::new(2))),
        ("ld1rb {z0.b}, p0/z, [x1]", sve::ld1r(SveSize::B, SveSize::B, false, z(0), p(0), Gpr::new(1), 0)),
        ("ld1rw {z0.s}, p0/z, [x1]", sve::ld1r(SveSize::S, SveSize::S, false, z(0), p(0), Gpr::new(1), 0)),
        ("ld1rd {z0.d}, p0/z, [x1]", sve::ld1r(SveSize::D, SveSize::D, false, z(0), p(0), Gpr::new(1), 0)),
        ("ld1rqw {z0.s}, p0/z, [x1]", sve::ld1rq_imm(SveSize::S, z(0), p(0), Gpr::new(1), 0)),
        ("ld1row {z0.s}, p0/z, [x1]", sve::ld1ro_imm(SveSize::S, z(0), p(0), Gpr::new(1), 0)),
        ("ldff1w {z0.s}, p0/z, [x1]", sve::ldff1_reg(SveSize::S, SveSize::S, false, z(0), p(0), Gpr::new(1), Gpr::ZR)),
        ("ldnf1w {z0.s}, p0/z, [x1]", sve::ldnf1_imm(SveSize::S, SveSize::S, false, z(0), p(0), Gpr::new(1), 0)),
        ("ldnt1w {z0.s}, p0/z, [x1]", sve::ldnt1_imm(SveSize::S, z(0), p(0), Gpr::new(1), 0)),
        ("stnt1w {z0.s}, p0, [x1]", sve::stnt1_imm(SveSize::S, z(0), p(0), Gpr::new(1), 0)),
        ("ld2w {z0.s, z1.s}, p0/z, [x1]", sve::ld_struct_imm(2, SveSize::S, z(0), p(0), Gpr::new(1), 0)),
        ("ld3w {z0.s, z1.s, z2.s}, p0/z, [x1]", sve::ld_struct_imm(3, SveSize::S, z(0), p(0), Gpr::new(1), 0)),
        ("ld4w {z0.s, z1.s, z2.s, z3.s}, p0/z, [x1]", sve::ld_struct_imm(4, SveSize::S, z(0), p(0), Gpr::new(1), 0)),
        ("st2w {z0.s, z1.s}, p0, [x1]", sve::st_struct_imm(2, SveSize::S, z(0), p(0), Gpr::new(1), 0)),
        ("st3w {z0.s, z1.s, z2.s}, p0, [x1]", sve::st_struct_imm(3, SveSize::S, z(0), p(0), Gpr::new(1), 0)),
        ("st4w {z0.s, z1.s, z2.s, z3.s}, p0, [x1]", sve::st_struct_imm(4, SveSize::S, z(0), p(0), Gpr::new(1), 0)),
        ("ld1w {z0.s}, p0/z, [x1, z2.s, uxtw #2]", sve::ld1_gather_32(SveSize::S, false, false, true, false, z(0), p(0), Gpr::new(1), z(2))),
        ("ld1w {z0.s}, p0/z, [x1, z2.s, sxtw #2]", sve::ld1_gather_32(SveSize::S, false, true, true, false, z(0), p(0), Gpr::new(1), z(2))),
        ("ld1d {z0.d}, p0/z, [x1, z2.d, lsl #3]", sve::ld1_gather_64(SveSize::D, false, true, false, z(0), p(0), Gpr::new(1), z(2))),
        ("ld1d {z0.d}, p0/z, [z2.d, #8]", sve::ld1_gather_vi_64(SveSize::D, false, false, z(0), p(0), z(2), 1)),
        ("st1w {z0.s}, p0, [x1, z2.s, uxtw #2]", sve::st1_scatter_32(SveSize::S, false, true, z(0), p(0), Gpr::new(1), z(2))),
        ("st1d {z0.d}, p0, [x1, z2.d, lsl #3]", sve::st1_scatter_64(SveSize::D, true, z(0), p(0), Gpr::new(1), z(2))),
        ("prfb pldl1keep, p0, [x1]", sve::prf_imm(SveSize::B, SvePrfOp::Pldl1Keep, p(0), Gpr::new(1), 0)),
        ("prfw pldl1keep, p0, [x1]", sve::prf_imm(SveSize::S, SvePrfOp::Pldl1Keep, p(0), Gpr::new(1), 0)),
    ];
    verify_cases(&cases);
}

#[test]
fn sve_int_fp_and_permute_encodings_match_llvm_mc() {
    let cases: Vec<(&str, u32)> = vec![
        // Integer
        ("add z0.s, z1.s, z2.s", sve::add_u(SveSize::S, z(0), z(1), z(2))),
        ("sub z0.d, z1.d, z2.d", sve::sub_u(SveSize::D, z(0), z(1), z(2))),
        ("sqadd z0.s, z1.s, z2.s", sve::sqadd_u(SveSize::S, z(0), z(1), z(2))),
        ("uqsub z0.h, z1.h, z2.h", sve::uqsub_u(SveSize::H, z(0), z(1), z(2))),
        ("and z0.d, z1.d, z2.d", sve::and_u(z(0), z(1), z(2))),
        ("orr z0.d, z1.d, z2.d", sve::orr_u(z(0), z(1), z(2))),
        ("eor z0.d, z1.d, z2.d", sve::eor_u(z(0), z(1), z(2))),
        ("bic z0.d, z1.d, z2.d", sve::bic_u(z(0), z(1), z(2))),
        ("mov z4.d, z9.d", sve::mov_z(z(4), z(9))),
        ("add z0.s, p1/m, z0.s, z2.s", sve::add_m(SveSize::S, z(0), p(1), z(2))),
        ("subr z0.s, p1/m, z0.s, z2.s", sve::subr_m(SveSize::S, z(0), p(1), z(2))),
        ("mul z0.s, p1/m, z0.s, z2.s", sve::mul_m(SveSize::S, z(0), p(1), z(2))),
        ("smulh z0.s, p1/m, z0.s, z2.s", sve::smulh_m(SveSize::S, z(0), p(1), z(2))),
        ("sdiv z0.s, p1/m, z0.s, z2.s", sve::sdiv_m(SveSize::S, z(0), p(1), z(2))),
        ("udivr z0.d, p1/m, z0.d, z2.d", sve::udivr_m(SveSize::D, z(0), p(1), z(2))),
        ("smin z0.s, p1/m, z0.s, z2.s", sve::smin_m(SveSize::S, z(0), p(1), z(2))),
        ("umax z0.s, p1/m, z0.s, z2.s", sve::umax_m(SveSize::S, z(0), p(1), z(2))),
        ("sabd z0.s, p1/m, z0.s, z2.s", sve::sabd_m(SveSize::S, z(0), p(1), z(2))),
        ("abs z0.s, p1/m, z2.s", sve::abs_m(SveSize::S, z(0), p(1), z(2))),
        ("neg z0.s, p1/m, z2.s", sve::neg_m(SveSize::S, z(0), p(1), z(2))),
        ("not z0.s, p1/m, z2.s", sve::not_m(SveSize::S, z(0), p(1), z(2))),
        ("cnot z0.s, p1/m, z2.s", sve::cnot_m(SveSize::S, z(0), p(1), z(2))),
        ("clz z0.s, p1/m, z2.s", sve::clz_m(SveSize::S, z(0), p(1), z(2))),
        ("cnt z0.s, p1/m, z2.s", sve::cnt_m(SveSize::S, z(0), p(1), z(2))),
        ("rbit z0.s, p1/m, z2.s", sve::rbit_m(SveSize::S, z(0), p(1), z(2))),
        ("mla z0.s, p1/m, z2.s, z3.s", sve::mla_m(SveSize::S, z(0), p(1), z(2), z(3))),
        ("mls z0.s, p1/m, z2.s, z3.s", sve::mls_m(SveSize::S, z(0), p(1), z(2), z(3))),
        ("mad z0.s, p1/m, z2.s, z3.s", sve::mad_m(SveSize::S, z(0), p(1), z(2), z(3))),
        ("msb z0.s, p1/m, z2.s, z3.s", sve::msb_m(SveSize::S, z(0), p(1), z(2), z(3))),
        ("lsl z0.s, p1/m, z0.s, z2.s", sve::lsl_m(SveSize::S, z(0), p(1), z(2))),
        ("lsr z0.s, p1/m, z0.s, #3", sve::lsr_imm_m(SveSize::S, z(0), p(1), 3)),
        ("asr z0.s, p1/m, z0.s, #3", sve::asr_imm_m(SveSize::S, z(0), p(1), 3)),
        ("asrd z0.s, p1/m, z0.s, #3", sve::asrd_imm_m(SveSize::S, z(0), p(1), 3)),
        ("cmpeq p0.s, p1/z, z2.s, z3.s", sve::cmpeq(SveSize::S, p(0), p(1), z(2), z(3))),
        ("cmpgt p0.s, p1/z, z2.s, z3.s", sve::cmpgt(SveSize::S, p(0), p(1), z(2), z(3))),
        ("cmphi p0.s, p1/z, z2.s, z3.s", sve::cmphi(SveSize::S, p(0), p(1), z(2), z(3))),
        ("saddv d0, p1, z2.s", sve::saddv(SveSize::S, z(0), p(1), z(2))),
        ("uaddv d0, p1, z2.s", sve::uaddv(SveSize::S, z(0), p(1), z(2))),
        ("smaxv s0, p1, z2.s", sve::smaxv(SveSize::S, z(0), p(1), z(2))),
        ("eorv s0, p1, z2.s", sve::eorv(SveSize::S, z(0), p(1), z(2))),
        ("sdot z0.s, z1.b, z2.b", sve::sdot(false, z(0), z(1), z(2))),
        ("udot z0.s, z1.b, z2.b", sve::udot(false, z(0), z(1), z(2))),
        ("usdot z0.s, z1.b, z2.b", sve::usdot(z(0), z(1), z(2))),
        ("sudot z0.s, z1.b, z2.b[1]", sve::sudot_lane_s(z(0), z(1), z(2), 1)),
        ("smmla z0.s, z1.b, z2.b", sve::smmla(z(0), z(1), z(2))),
        ("ummla z0.s, z1.b, z2.b", sve::ummla(z(0), z(1), z(2))),
        ("usmmla z0.s, z1.b, z2.b", sve::usmmla(z(0), z(1), z(2))),
        ("index z0.s, w1, w2", sve::index_rr(SveSize::S, z(0), Gpr::new(1), Gpr::new(2))),
        ("index z0.s, #1, #2", sve::index_ii(SveSize::S, z(0), 1, 2)),
        ("dup z0.s, w1", sve::dup_r(SveSize::S, z(0), Gpr::new(1))),
        ("dup z0.s, z1.s[0]", sve::dup_z_lane(SveSize::S, z(0), z(1), 0)),
        ("dup z0.s, #5", sve::dup_imm(SveSize::S, z(0), 5, false)),
        ("cpy z0.s, p1/m, w2", sve::cpy_r(SveSize::S, z(0), p(1), Gpr::new(2))),
        ("cpy z0.s, p1/z, #5", sve::cpy_imm(SveSize::S, z(0), p(1), SvePredMode::Zeroing, 5, false)),
        // FP
        ("fadd z0.s, z1.s, z2.s", sve::fadd_u(SveSize::S, z(0), z(1), z(2))),
        ("fmul z0.d, z1.d, z2.d", sve::fmul_u(SveSize::D, z(0), z(1), z(2))),
        ("fadd z0.s, p1/m, z0.s, z2.s", sve::fadd_m(SveSize::S, z(0), p(1), z(2))),
        ("fdiv z0.s, p1/m, z0.s, z2.s", sve::fdiv_m(SveSize::S, z(0), p(1), z(2))),
        ("fminnm z0.s, p1/m, z0.s, z2.s", sve::fminnm_m(SveSize::S, z(0), p(1), z(2))),
        ("fscale z0.s, p1/m, z0.s, z2.s", sve::fscale_m(SveSize::S, z(0), p(1), z(2))),
        ("fabs z0.s, p1/m, z2.s", sve::fabs_m(SveSize::S, z(0), p(1), z(2))),
        ("fsqrt z0.s, p1/m, z2.s", sve::fsqrt_m(SveSize::S, z(0), p(1), z(2))),
        ("frecpe z0.s, z1.s", sve::frecpe(SveSize::S, z(0), z(1))),
        ("frsqrts z0.s, z1.s, z2.s", sve::frsqrts(SveSize::S, z(0), z(1), z(2))),
        ("fexpa z0.s, z1.s", sve::fexpa(SveSize::S, z(0), z(1))),
        ("ftmad z0.s, z0.s, z1.s, #2", sve::ftmad(SveSize::S, z(0), z(1), 2)),
        ("fmla z0.s, p1/m, z2.s, z3.s", sve::fmla_m(SveSize::S, z(0), p(1), z(2), z(3))),
        ("fnmsb z0.d, p1/m, z2.d, z3.d", sve::fnmsb_m(SveSize::D, z(0), p(1), z(2), z(3))),
        ("fcmeq p0.s, p1/z, z2.s, z3.s", sve::fcmeq(SveSize::S, p(0), p(1), z(2), z(3))),
        ("facgt p0.s, p1/z, z2.s, z3.s", sve::facgt(SveSize::S, p(0), p(1), z(2), z(3))),
        ("faddv s0, p1, z2.s", sve::faddv(SveSize::S, z(0), p(1), z(2))),
        ("fadda s0, p1, s0, z2.s", sve::fadda(SveSize::S, z(0), p(1), z(2))),
        ("frintn z0.s, p1/m, z2.s", sve::frintn_m(SveSize::S, z(0), p(1), z(2))),
        ("fcvt z0.s, p1/m, z2.d", sve::fcvt_f32_f64(z(0), p(1), z(2))),
        ("fcvt z0.d, p1/m, z2.s", sve::fcvt_f64_f32(z(0), p(1), z(2))),
        ("fcvtzs z0.s, p1/m, z2.s", sve::fcvtzs_same(SveSize::S, z(0), p(1), z(2))),
        ("scvtf z0.s, p1/m, z2.s", sve::scvtf_same(SveSize::S, z(0), p(1), z(2))),
        ("fcadd z0.s, p1/m, z0.s, z2.s, #90", sve::fcadd(SveSize::S, z(0), p(1), z(2), false)),
        ("fcmla z0.s, p1/m, z2.s, z3.s, #90", sve::fcmla(SveSize::S, z(0), p(1), z(2), z(3), 1)),
        ("fmmla z0.s, z1.s, z2.s", sve::fmmla_s(z(0), z(1), z(2))),
        ("fmmla z0.d, z1.d, z2.d", sve::fmmla_d(z(0), z(1), z(2))),
        ("bfdot z0.s, z1.h, z2.h", sve::bfdot(z(0), z(1), z(2))),
        ("bfmmla z0.s, z1.h, z2.h", sve::bfmmla(z(0), z(1), z(2))),
        ("bfmlalb z0.s, z1.h, z2.h", sve::bfmlalb(z(0), z(1), z(2))),
        ("bfmlalt z0.s, z1.h, z2.h", sve::bfmlalt(z(0), z(1), z(2))),
        // Permutes
        ("sel z0.s, p1, z2.s, z3.s", sve::sel(SveSize::S, z(0), p(1), z(2), z(3))),
        ("ext z0.b, z0.b, z1.b, #4", sve::ext(z(0), z(1), 4)),
        ("tbl z0.s, {z1.s}, z2.s", sve::tbl(SveSize::S, z(0), z(1), z(2))),
        ("trn1 z0.s, z1.s, z2.s", sve::trn1(SveSize::S, z(0), z(1), z(2))),
        ("uzp2 z0.s, z1.s, z2.s", sve::uzp2(SveSize::S, z(0), z(1), z(2))),
        ("zip1 z0.s, z1.s, z2.s", sve::zip1(SveSize::S, z(0), z(1), z(2))),
        ("rev z0.s, z1.s", sve::rev(SveSize::S, z(0), z(1))),
        ("revb z0.s, p1/m, z2.s", sve::revb(SveSize::S, z(0), p(1), z(2))),
        ("compact z0.s, p1, z2.s", sve::compact(SveSize::S, z(0), p(1), z(2))),
        ("splice z0.s, p1, z0.s, z2.s", sve::splice(SveSize::S, z(0), p(1), z(2))),
        ("clasta z0.s, p1, z0.s, z2.s", sve::clasta_v(SveSize::S, z(0), p(1), z(2))),
        ("clastb w0, p1, w0, z2.s", sve::clastb_r(SveSize::S, Gpr::new(0), p(1), z(2))),
        ("lasta s0, p1, z2.s", sve::lasta_v(SveSize::S, z(0), p(1), z(2))),
        ("lastb w0, p1, z2.s", sve::lastb_r(SveSize::S, Gpr::new(0), p(1), z(2))),
        ("insr z0.s, w1", sve::insr_r(SveSize::S, z(0), Gpr::new(1))),
        ("sunpklo z0.s, z1.h", sve::sunpklo(SveSize::S, z(0), z(1))),
        ("uunpkhi z0.s, z1.h", sve::uunpkhi(SveSize::S, z(0), z(1))),
    ];
    verify_cases(&cases);
}

#[test]
fn sve2_and_crypto_bitperm_encodings_match_llvm_mc() {
    let cases: Vec<(&str, u32)> = vec![
        ("addhnb z0.h, z1.s, z2.s", sve::addhnb(SveSize::S, z(0), z(1), z(2))),
        ("raddhnt z0.h, z1.s, z2.s", sve::raddhnt(SveSize::S, z(0), z(1), z(2))),
        ("subhnb z0.h, z1.s, z2.s", sve::subhnb(SveSize::S, z(0), z(1), z(2))),
        ("rsubhnt z0.h, z1.s, z2.s", sve::rsubhnt(SveSize::S, z(0), z(1), z(2))),
        ("adclb z0.s, z1.s, z2.s", sve::adclb(false, z(0), z(1), z(2))),
        ("sbclt z0.d, z1.d, z2.d", sve::sbclt(true, z(0), z(1), z(2))),
        ("addp z0.s, p1/m, z0.s, z2.s", sve::addp(SveSize::S, z(0), p(1), z(2))),
        ("smaxp z0.s, p1/m, z0.s, z2.s", sve::smaxp(SveSize::S, z(0), p(1), z(2))),
        ("faddp z0.s, p1/m, z0.s, z2.s", sve::faddp(SveSize::S, z(0), p(1), z(2))),
        ("fminnmp z0.s, p1/m, z0.s, z2.s", sve::fminnmp(SveSize::S, z(0), p(1), z(2))),
        ("saba z0.s, z1.s, z2.s", sve::saba(SveSize::S, z(0), z(1), z(2))),
        ("sabalb z0.s, z1.h, z2.h", sve::sabalb(SveSize::S, z(0), z(1), z(2))),
        ("uabdlt z0.s, z1.h, z2.h", sve::uabdlt(SveSize::S, z(0), z(1), z(2))),
        ("sadalp z0.s, p1/m, z2.h", sve::sadalp(SveSize::S, z(0), p(1), z(2))),
        ("saddlb z0.s, z1.h, z2.h", sve::saddlb(SveSize::S, z(0), z(1), z(2))),
        ("saddlbt z0.s, z1.h, z2.h", sve::saddlbt(SveSize::S, z(0), z(1), z(2))),
        ("uaddwt z0.s, z1.s, z2.h", sve::uaddwt(SveSize::S, z(0), z(1), z(2))),
        ("ssubltb z0.s, z1.h, z2.h", sve::ssubltb(SveSize::S, z(0), z(1), z(2))),
        ("shadd z0.s, p1/m, z0.s, z2.s", sve::shadd(SveSize::S, z(0), p(1), z(2))),
        ("urhadd z0.s, p1/m, z0.s, z2.s", sve::urhadd(SveSize::S, z(0), p(1), z(2))),
        ("shsubr z0.s, p1/m, z0.s, z2.s", sve::shsubr(SveSize::S, z(0), p(1), z(2))),
        ("smlalb z0.s, z1.h, z2.h", sve::smlalb(SveSize::S, z(0), z(1), z(2))),
        ("umlslt z0.s, z1.h, z2.h", sve::umlslt(SveSize::S, z(0), z(1), z(2))),
        ("smullb z0.s, z1.h, z2.h", sve::smullb(SveSize::S, z(0), z(1), z(2))),
        ("sqdmlalb z0.s, z1.h, z2.h", sve::sqdmlalb(SveSize::S, z(0), z(1), z(2))),
        ("sqdmlalbt z0.s, z1.h, z2.h", sve::sqdmlalbt(SveSize::S, z(0), z(1), z(2))),
        ("sqdmulh z0.s, z1.s, z2.s", sve::sqdmulh(SveSize::S, z(0), z(1), z(2))),
        ("sqrdmlah z0.s, z1.s, z2.s", sve::sqrdmlah(SveSize::S, z(0), z(1), z(2))),
        ("sqdmullt z0.s, z1.h, z2.h", sve::sqdmullt(SveSize::S, z(0), z(1), z(2))),
        ("sqabs z0.s, p1/m, z2.s", sve::sqabs(SveSize::S, z(0), p(1), z(2))),
        ("sqneg z0.s, p1/m, z2.s", sve::sqneg(SveSize::S, z(0), p(1), z(2))),
        ("sqshl z0.s, p1/m, z0.s, z2.s", sve::sqshl(SveSize::S, z(0), p(1), z(2))),
        ("uqrshl z0.s, p1/m, z0.s, z2.s", sve::uqrshl(SveSize::S, z(0), p(1), z(2))),
        ("sqshlu z0.s, p1/m, z0.s, #3", sve::sqshlu_imm_m(SveSize::S, z(0), p(1), 3)),
        ("srshr z0.s, p1/m, z0.s, #3", sve::srshr_imm_m(SveSize::S, z(0), p(1), 3)),
        ("urshr z0.s, p1/m, z0.s, #3", sve::urshr_imm_m(SveSize::S, z(0), p(1), 3)),
        ("ssra z0.s, z1.s, #3", sve::ssra(SveSize::S, z(0), z(1), 3)),
        ("ursra z0.s, z1.s, #3", sve::ursra(SveSize::S, z(0), z(1), 3)),
        ("sshllb z0.s, z1.h, #3", sve::sshllb(SveSize::S, z(0), z(1), 3)),
        ("ushllt z0.s, z1.h, #3", sve::ushllt(SveSize::S, z(0), z(1), 3)),
        ("sli z0.s, z1.s, #3", sve::sli(SveSize::S, z(0), z(1), 3)),
        ("sri z0.s, z1.s, #3", sve::sri(SveSize::S, z(0), z(1), 3)),
        ("shrnb z0.h, z1.s, #3", sve::shrnb(SveSize::S, z(0), z(1), 3)),
        ("sqrshrnt z0.h, z1.s, #3", sve::sqrshrnt(SveSize::S, z(0), z(1), 3)),
        ("uqshrnb z0.h, z1.s, #3", sve::uqshrnb(SveSize::S, z(0), z(1), 3)),
        ("sqrshrunb z0.h, z1.s, #3", sve::sqrshrunb(SveSize::S, z(0), z(1), 3)),
        ("sqxtnb z0.h, z1.s", sve::sqxtnb(SveSize::S, z(0), z(1))),
        ("uqxtnt z0.h, z1.s", sve::uqxtnt(SveSize::S, z(0), z(1))),
        ("sqxtunb z0.h, z1.s", sve::sqxtunb(SveSize::S, z(0), z(1))),
        ("urecpe z0.s, p1/m, z2.s", sve::urecpe(z(0), p(1), z(2))),
        ("ursqrte z0.s, p1/m, z2.s", sve::ursqrte(z(0), p(1), z(2))),
        ("bsl z0.d, z0.d, z1.d, z2.d", sve::bsl(z(0), z(1), z(2))),
        ("bsl1n z0.d, z0.d, z1.d, z2.d", sve::bsl1n(z(0), z(1), z(2))),
        ("bsl2n z0.d, z0.d, z1.d, z2.d", sve::bsl2n(z(0), z(1), z(2))),
        ("nbsl z0.d, z0.d, z1.d, z2.d", sve::nbsl(z(0), z(1), z(2))),
        ("eor3 z0.d, z0.d, z1.d, z2.d", sve::eor3(z(0), z(1), z(2))),
        ("bcax z0.d, z0.d, z1.d, z2.d", sve::bcax(z(0), z(1), z(2))),
        ("xar z0.s, z0.s, z1.s, #3", sve::xar(SveSize::S, z(0), z(1), 3)),
        ("eorbt z0.s, z1.s, z2.s", sve::eorbt(SveSize::S, z(0), z(1), z(2))),
        ("eortb z0.s, z1.s, z2.s", sve::eortb(SveSize::S, z(0), z(1), z(2))),
        ("bdep z0.s, z1.s, z2.s", sve::bdep(SveSize::S, z(0), z(1), z(2))),
        ("bext z0.s, z1.s, z2.s", sve::bext(SveSize::S, z(0), z(1), z(2))),
        ("bgrp z0.s, z1.s, z2.s", sve::bgrp(SveSize::S, z(0), z(1), z(2))),
        ("cadd z0.s, z0.s, z1.s, #90", sve::cadd(SveSize::S, z(0), z(1), false)),
        ("sqcadd z0.s, z0.s, z1.s, #90", sve::sqcadd(SveSize::S, z(0), z(1), false)),
        ("cdot z0.s, z1.b, z2.b, #90", sve::cdot(SveSize::S, z(0), z(1), z(2), 1)),
        ("cmla z0.s, z1.s, z2.s, #90", sve::cmla(SveSize::S, z(0), z(1), z(2), 1)),
        ("sqrdcmlah z0.s, z1.s, z2.s, #90", sve::sqrdcmlah(SveSize::S, z(0), z(1), z(2), 1)),
        ("histcnt z0.s, p1/z, z2.s, z3.s", sve::histcnt(SveSize::S, z(0), p(1), z(2), z(3))),
        ("histseg z0.b, z1.b, z2.b", sve::histseg(z(0), z(1), z(2))),
        ("match p0.b, p1/z, z2.b, z3.b", sve::match_sve2(SveSize::B, p(0), p(1), z(2), z(3))),
        ("nmatch p0.b, p1/z, z2.b, z3.b", sve::nmatch_sve2(SveSize::B, p(0), p(1), z(2), z(3))),
        ("pmul z0.b, z1.b, z2.b", sve::pmul(z(0), z(1), z(2))),
        ("pmullb z0.h, z1.b, z2.b", sve::pmullb(SveSize::H, z(0), z(1), z(2))),
        ("pmullt z0.h, z1.b, z2.b", sve::pmullt(SveSize::H, z(0), z(1), z(2))),
        ("aese z0.b, z0.b, z1.b", sve::aese(z(0), z(1))),
        ("aesd z0.b, z0.b, z1.b", sve::aesd(z(0), z(1))),
        ("aesmc z0.b, z0.b", sve::aesmc(z(0))),
        ("aesimc z0.b, z0.b", sve::aesimc(z(0))),
        ("sm4e z0.s, z0.s, z1.s", sve::sm4e(z(0), z(1))),
        ("sm4ekey z0.s, z1.s, z2.s", sve::sm4ekey(z(0), z(1), z(2))),
        ("rax1 z0.d, z1.d, z2.d", sve::rax1(z(0), z(1), z(2))),
        ("tbl z0.s, {z1.s, z2.s}, z3.s", sve::tbl2(SveSize::S, z(0), z(1), z(3))),
        ("tbx z0.s, z1.s, z2.s", sve::tbx(SveSize::S, z(0), z(1), z(2))),
        ("fcvtlt z0.d, p1/m, z2.s", sve::fcvtlt_f64_f32(z(0), p(1), z(2))),
        ("fcvtnt z0.s, p1/m, z2.d", sve::fcvtnt_f32_f64(z(0), p(1), z(2))),
        ("fcvtx z0.s, p1/m, z2.d", sve::fcvtx_f32_f64(z(0), p(1), z(2))),
        ("fcvtxnt z0.s, p1/m, z2.d", sve::fcvtxnt_f32_f64(z(0), p(1), z(2))),
        ("flogb z0.h, p1/m, z2.h", sve::flogb(SveSize::H, z(0), p(1), z(2))),
        ("flogb z0.s, p1/m, z2.s", sve::flogb(SveSize::S, z(0), p(1), z(2))),
        ("flogb z0.d, p1/m, z2.d", sve::flogb(SveSize::D, z(0), p(1), z(2))),
    ];
    verify_cases(&cases);
}

#[test]
fn arm64_sve_env_validates_and_preserves_zero_alias_base_env() {
    // Non-SVE base env must remain strictly zero-alias (`has_aliases = false`).
    for os in [Os::Linux, Os::MacOs, Os::Windows] {
        let base = env_for_os(os);
        assert!(base.aliases.is_empty(), "base env must keep aliases empty");
        assert!(!base.is_scalable[RegClass::ScalableVec.index()]);
        assert!(!base.is_scalable[RegClass::Predicate.index()]);
        base.validate().expect("base env validates");
    }

    // SVE env validates cleanly and enforces z31/p15 scratch, pffr reserved, zN<->vN aliases.
    for os in [Os::Linux, Os::MacOs, Os::Windows] {
        let sve = arm64_sve_env(os);
        sve.validate().expect("arm64_sve_env must pass validate()");
        assert!(sve.is_scalable[RegClass::ScalableVec.index()]);
        assert_eq!(sve.spill_vscale_units[RegClass::ScalableVec.index()], 1);
        assert!(sve.is_scalable[RegClass::Predicate.index()]);
        assert_eq!(sve.spill_vscale_units[RegClass::Predicate.index()], 1);

        let z_alloc = sve.allocatable(RegClass::ScalableVec);
        assert!(z_alloc.contains(pz(0)));
        assert!(z_alloc.contains(pz(30)));
        assert!(!z_alloc.contains(pz(31)), "z31 must NOT be allocatable (matches pv(31) scratch)");
        assert_eq!(sve.class(RegClass::ScalableVec).scratch, vec![pz(31)]);

        let p_alloc = sve.allocatable(RegClass::Predicate);
        assert!(p_alloc.contains(pp(0)));
        assert!(p_alloc.contains(pp(14)));
        assert!(!p_alloc.contains(pp(15)), "p15 is reserved scratch");
        assert!(sve.reserved.contains(pffr()));

        // Bidirectional aliasing: zN <-> vN for all 0..=31.
        for n in 0..=31u8 {
            assert!(sve.alias_mask(pz(n)).contains(pv(n)));
            assert!(sve.alias_mask(pv(n)).contains(pz(n)));
        }
    }
}

#[test]
fn sve_frame_layout_prologue_epilogue_and_dwarf_vg_unwind() {
    let alloc = AllocOutput {
        clobbered_callee_saved: PRegSet::from_slice(&[pz(8), pz(9), pp(4), pp(5)]),
        spill_slots: SpillSlotTable {
            slots: vec![
                SpillSlotDesc {
                    offset: 0,
                    size: 1,
                    align: 1,
                    class: RegClass::ScalableVec,
                    is_scalable: true,
                },
                SpillSlotDesc {
                    offset: 1,
                    size: 1,
                    align: 1,
                    class: RegClass::ScalableVec,
                    is_scalable: true,
                },
                SpillSlotDesc {
                    offset: 0,
                    size: 1,
                    align: 1,
                    class: RegClass::Predicate,
                    is_scalable: true,
                },
            ],
            frame_size: 0,
            max_align: 16,
            scalable_z_units: 2,
            scalable_p_units: 1,
        },
        ..Default::default()
    };

    let layout = SveFrameLayout::compute(&alloc);
    assert_eq!(layout.saved_z, vec![8, 9]);
    assert_eq!(layout.saved_p, vec![4, 5]);
    assert_eq!(layout.z_spill_vl_units, 2);
    assert_eq!(layout.p_spill_pl_units, 1);
    // 2 saved Z + 2 Z spills + ceil((2 saved P + 1 P spill)/8) = 5 VL units.
    assert_eq!(layout.total_vl_units, 5);

    let mut prolog = Vec::new();
    layout.emit_prologue(&mut prolog);
    assert_assembly(&prolog, &[
        "addvl sp, sp, #-5",
        "str z8, [sp, #4, mul vl]",
        "str z9, [sp, #3, mul vl]",
        "str p4, [sp, #23, mul vl]",
        "str p5, [sp, #22, mul vl]",
    ]);

    let mut epilog = Vec::new();
    layout.emit_epilogue(&mut epilog);
    assert_assembly(&epilog, &[
        "ldr p5, [sp, #22, mul vl]",
        "ldr p4, [sp, #23, mul vl]",
        "ldr z9, [sp, #3, mul vl]",
        "ldr z8, [sp, #4, mul vl]",
        "addvl sp, sp, #5",
    ]);

    // DWARF VG (46) DefCfaExpression & callee-save Expression ops.
    let cfa = layout.cfa_expression(false, 16);
    match &cfa {
        CfiOp::DefCfaExpression(bytes) => {
            // DW_OP_breg31 (0x8f), sleb128(16)=0x10, DW_OP_bregx (0x92), uleb128(46)=0x2e, 0,
            // DW_OP_consts (0x11), sleb128(40)=0x28, DW_OP_mul (0x1e), DW_OP_plus (0x22)
            assert_eq!(
                bytes,
                &vec![0x8f, 16, 0x92, DW_REG_VG as u8, 0, 0x11, 40, 0x1e, 0x22]
            );
        }
        other => panic!("expected DefCfaExpression, got {other:?}"),
    }

    let cs_ops = layout.callee_save_cfi_ops(32);
    assert_eq!(cs_ops.len(), 4);
    assert!(matches!(cs_ops[0], CfiOp::Expression { reg, .. } if reg == DW_REG_Z_BASE + 8));
    assert!(matches!(cs_ops[1], CfiOp::Expression { reg, .. } if reg == DW_REG_Z_BASE + 9));
    assert!(matches!(cs_ops[2], CfiOp::Expression { reg, .. } if reg == DW_REG_P_BASE + 4));
    assert!(matches!(cs_ops[3], CfiOp::Expression { reg, .. } if reg == DW_REG_P_BASE + 5));
}

#[test]
fn sve_macos_fails_closed_and_linux_emits_cleanly() {
    assert!(
        ensure_sve_target_allowed(Os::MacOs).is_err(),
        "non-streaming SVE MUST fail closed on macOS Apple Silicon"
    );
    assert!(ensure_sve_target_allowed(Os::Linux).is_ok());

    let mut out = Vec::new();
    let regs = SveEmitRegs {
        size: SveSize::S,
        zd: ZReg::new(0),
        zn: ZReg::new(1),
        zm: ZReg::new(2),
        pg: PRegSve::new(1),
        ..SveEmitRegs::default()
    };
    let add_data = SveData::from_op(SveOpCode::Add, PRED_MERGING, 0, 0);
    assert!(emit_sve_op(Os::MacOs, &mut out, &add_data, &regs).is_err());
    emit_sve_op(Os::Linux, &mut out, &add_data, &regs).expect("Linux SVE emit succeeds");
    // Expect `mov z0.d, z1.d` + `add z0.s, p1/m, z0.s, z2.s`.
    assert_assembly(&out, &["mov z0.d, z1.d", "add z0.s, p1/m, z0.s, z2.s"]);

    // Test SveAsm + spill/move helpers + SVE2 dispatch against llvm-mc.
    let mut asm = SveAsm::new();
    let mut words = Vec::new();
    emit_sve_move_z(&mut words, z(2), z(5));
    emit_sve_move_p(&mut words, p(1), p(3));
    emit_sve_str_z_offset(&mut words, z(2), Gpr::SP, 3);
    emit_sve_ldr_z_offset(&mut words, z(2), Gpr::SP, 3);
    emit_sve_str_p_offset(&mut words, p(1), Gpr::SP, 2);
    emit_sve_ldr_p_offset(&mut words, p(1), Gpr::SP, 2);
    let mul_data = SveData::from_op(SveOpCode::Mull, PRED_NONE, SVE_FLAG_SIGNED | SVE_FLAG_TOP, 0);
    emit_sve_op(Os::Linux, &mut words, &mul_data, &regs).expect("SVE2 smullt emit");
    assert_assembly(&words, &[
            "mov z2.d, z5.d",
            "mov p1.b, p3.b",
            "str z2, [sp, #3, mul vl]",
            "ldr z2, [sp, #3, mul vl]",
            "str p1, [sp, #2, mul vl]",
            "ldr p1, [sp, #2, mul vl]",
            "smullt z0.s, z1.h, z2.h",
        ]);
    for w in &words {
        asm.emit(*w);
    }
    assert_eq!(asm.bytes().len(), words.len() * 4);
}

#[test]
fn sve_indexed_lane_gather_scatter_prf_adr_sat_and_convert_encodings_match_llvm_mc() {
    let cases: Vec<(&str, u32)> = vec![
        // Indexed-lane dot, int, FP, complex, BF16, SVE2 widening/saturating
        ("sdot z0.d, z1.h, z2.h[1]", sve::sdot_lane_d(z(0), z(1), z(2), 1)),
        ("udot z0.d, z1.h, z10.h[0]", sve::udot_lane_d(z(0), z(1), z(10), 0)),
        ("sdot z0.s, z1.b, z2.b[3]", sve::sdot_lane_s(z(0), z(1), z(2), 3)),
        ("udot z0.s, z1.b, z2.b[2]", sve::udot_lane_s(z(0), z(1), z(2), 2)),
        ("usdot z0.s, z1.b, z2.b[1]", sve::usdot_lane_s(z(0), z(1), z(2), 1)),
        ("mla z0.h, z1.h, z2.h[7]", sve::mla_lane(SveSize::H, z(0), z(1), z(2), 7)),
        ("mla z0.s, z1.s, z2.s[2]", sve::mla_lane(SveSize::S, z(0), z(1), z(2), 2)),
        ("mla z0.d, z1.d, z10.d[1]", sve::mla_lane(SveSize::D, z(0), z(1), z(10), 1)),
        ("mls z0.h, z1.h, z2.h[4]", sve::mls_lane(SveSize::H, z(0), z(1), z(2), 4)),
        ("mls z0.s, z1.s, z2.s[3]", sve::mls_lane(SveSize::S, z(0), z(1), z(2), 3)),
        ("mls z0.d, z1.d, z10.d[1]", sve::mls_lane(SveSize::D, z(0), z(1), z(10), 1)),
        ("mul z0.h, z1.h, z2.h[5]", sve::mul_lane(SveSize::H, z(0), z(1), z(2), 5)),
        ("mul z0.s, z1.s, z2.s[1]", sve::mul_lane(SveSize::S, z(0), z(1), z(2), 1)),
        ("mul z0.d, z1.d, z10.d[0]", sve::mul_lane(SveSize::D, z(0), z(1), z(10), 0)),
        ("fmla z0.h, z1.h, z2.h[6]", sve::fmla_lane(SveSize::H, z(0), z(1), z(2), 6)),
        ("fmla z0.s, z1.s, z2.s[2]", sve::fmla_lane(SveSize::S, z(0), z(1), z(2), 2)),
        ("fmla z0.d, z1.d, z10.d[1]", sve::fmla_lane(SveSize::D, z(0), z(1), z(10), 1)),
        ("fmls z0.h, z1.h, z2.h[3]", sve::fmls_lane(SveSize::H, z(0), z(1), z(2), 3)),
        ("fmls z0.s, z1.s, z2.s[1]", sve::fmls_lane(SveSize::S, z(0), z(1), z(2), 1)),
        ("fmls z0.d, z1.d, z10.d[1]", sve::fmls_lane(SveSize::D, z(0), z(1), z(10), 1)),
        ("fmul z0.h, z1.h, z2.h[2]", sve::fmul_lane(SveSize::H, z(0), z(1), z(2), 2)),
        ("fmul z0.s, z1.s, z2.s[3]", sve::fmul_lane(SveSize::S, z(0), z(1), z(2), 3)),
        ("fmul z0.d, z1.d, z10.d[1]", sve::fmul_lane(SveSize::D, z(0), z(1), z(10), 1)),
        ("fcmla z0.h, z1.h, z2.h[3], #270", sve::fcmla_lane(SveSize::H, z(0), z(1), z(2), 3, 3)),
        ("fcmla z0.s, z1.s, z10.s[1], #180", sve::fcmla_lane(SveSize::S, z(0), z(1), z(10), 1, 2)),
        ("bfdot z0.s, z1.h, z2.h[2]", sve::bfdot_lane(z(0), z(1), z(2), 2)),
        ("bfmlalb z0.s, z1.h, z2.h[5]", sve::bfmlalb_lane(z(0), z(1), z(2), 5)),
        ("bfmlalt z0.s, z1.h, z2.h[7]", sve::bfmlalt_lane(z(0), z(1), z(2), 7)),
        ("smullb z0.s, z1.h, z2.h[5]", sve::smullb_lane(SveSize::S, z(0), z(1), z(2), 5)),
        ("smullb z0.d, z1.s, z10.s[3]", sve::smullb_lane(SveSize::D, z(0), z(1), z(10), 3)),
        ("smullt z0.s, z1.h, z2.h[6]", sve::smullt_lane(SveSize::S, z(0), z(1), z(2), 6)),
        ("smullt z0.d, z1.s, z10.s[2]", sve::smullt_lane(SveSize::D, z(0), z(1), z(10), 2)),
        ("umullb z0.s, z1.h, z2.h[1]", sve::umullb_lane(SveSize::S, z(0), z(1), z(2), 1)),
        ("umullt z0.d, z1.s, z10.s[1]", sve::umullt_lane(SveSize::D, z(0), z(1), z(10), 1)),
        ("smlalb z0.s, z1.h, z2.h[5]", sve::smlalb_lane(SveSize::S, z(0), z(1), z(2), 5)),
        ("smlalt z0.d, z1.s, z10.s[2]", sve::smlalt_lane(SveSize::D, z(0), z(1), z(10), 2)),
        ("umlalb z0.s, z1.h, z2.h[4]", sve::umlalb_lane(SveSize::S, z(0), z(1), z(2), 4)),
        ("umlalt z0.d, z1.s, z10.s[3]", sve::umlalt_lane(SveSize::D, z(0), z(1), z(10), 3)),
        ("smlslb z0.s, z1.h, z2.h[7]", sve::smlslb_lane(SveSize::S, z(0), z(1), z(2), 7)),
        ("smlslt z0.d, z1.s, z10.s[1]", sve::smlslt_lane(SveSize::D, z(0), z(1), z(10), 1)),
        ("umlslb z0.s, z1.h, z2.h[3]", sve::umlslb_lane(SveSize::S, z(0), z(1), z(2), 3)),
        ("umlslt z0.d, z1.s, z10.s[2]", sve::umlslt_lane(SveSize::D, z(0), z(1), z(10), 2)),
        ("sqdmulh z0.h, z1.h, z2.h[5]", sve::sqdmulh_lane(SveSize::H, z(0), z(1), z(2), 5)),
        ("sqrdmulh z0.s, z1.s, z2.s[2]", sve::sqrdmulh_lane(SveSize::S, z(0), z(1), z(2), 2)),
        ("sqrdmlah z0.d, z1.d, z10.d[1]", sve::sqrdmlah_lane(SveSize::D, z(0), z(1), z(10), 1)),
        ("sqrdmlsh z0.h, z1.h, z2.h[4]", sve::sqrdmlsh_lane(SveSize::H, z(0), z(1), z(2), 4)),
        ("sqdmullb z0.s, z1.h, z2.h[5]", sve::sqdmullb_lane(SveSize::S, z(0), z(1), z(2), 5)),
        ("sqdmullt z0.d, z1.s, z10.s[2]", sve::sqdmullt_lane(SveSize::D, z(0), z(1), z(10), 2)),
        ("sqdmlalb z0.s, z1.h, z2.h[5]", sve::sqdmlalb_lane(SveSize::S, z(0), z(1), z(2), 5)),
        ("sqdmlalt z0.d, z1.s, z10.s[2]", sve::sqdmlalt_lane(SveSize::D, z(0), z(1), z(10), 2)),
        ("sqdmlslb z0.s, z1.h, z2.h[5]", sve::sqdmlslb_lane(SveSize::S, z(0), z(1), z(2), 5)),
        ("sqdmlslt z0.d, z1.s, z10.s[2]", sve::sqdmlslt_lane(SveSize::D, z(0), z(1), z(10), 2)),
        ("cdot z0.s, z1.b, z2.b[2], #90", sve::cdot_lane(SveSize::S, z(0), z(1), z(2), 2, 1)),
        ("cdot z0.d, z1.h, z10.h[1], #180", sve::cdot_lane(SveSize::D, z(0), z(1), z(10), 1, 2)),
        ("cmla z0.h, z1.h, z2.h[2], #90", sve::cmla_lane(SveSize::H, z(0), z(1), z(2), 2, 1)),
        ("cmla z0.s, z1.s, z10.s[1], #270", sve::cmla_lane(SveSize::S, z(0), z(1), z(10), 1, 3)),
        ("sqrdcmlah z0.h, z1.h, z2.h[2], #90", sve::sqrdcmlah_lane(SveSize::H, z(0), z(1), z(2), 2, 1)),
        ("sqrdcmlah z0.s, z1.s, z10.s[1], #180", sve::sqrdcmlah_lane(SveSize::S, z(0), z(1), z(10), 1, 2)),
        // ADR & predicated saturating add/sub (suqadd / usqadd / sqadd / uqsubr ...)
        ("adr z0.s, [z1.s, z2.s, lsl #1]", sve::adr(false, z(0), z(1), z(2), 1)),
        ("adr z0.s, [z1.s, z2.s, lsl #3]", sve::adr(false, z(0), z(1), z(2), 3)),
        ("adr z0.d, [z1.d, z2.d, lsl #2]", sve::adr(true, z(0), z(1), z(2), 2)),
        ("adr z0.d, [z1.d, z2.d]", sve::adr(true, z(0), z(1), z(2), 0)),
        ("adr z0.d, [z1.d, z2.d, uxtw #2]", sve::adr_ext(false, z(0), z(1), z(2), 2)),
        ("adr z0.d, [z1.d, z2.d, sxtw #3]", sve::adr_ext(true, z(0), z(1), z(2), 3)),
        ("suqadd z0.s, p1/m, z0.s, z2.s", sve::suqadd_m(SveSize::S, z(0), p(1), z(2))),
        ("usqadd z0.d, p1/m, z0.d, z2.d", sve::usqadd_m(SveSize::D, z(0), p(1), z(2))),
        ("sqadd z0.s, p1/m, z0.s, z2.s", sve::sqadd_m(SveSize::S, z(0), p(1), z(2))),
        ("uqadd z0.s, p1/m, z0.s, z2.s", sve::uqadd_m(SveSize::S, z(0), p(1), z(2))),
        ("sqsub z0.s, p1/m, z0.s, z2.s", sve::sqsub_m(SveSize::S, z(0), p(1), z(2))),
        ("uqsub z0.s, p1/m, z0.s, z2.s", sve::uqsub_m(SveSize::S, z(0), p(1), z(2))),
        ("sqsubr z0.s, p1/m, z0.s, z2.s", sve::sqsubr_m(SveSize::S, z(0), p(1), z(2))),
        ("uqsubr z0.s, p1/m, z0.s, z2.s", sve::uqsubr_m(SveSize::S, z(0), p(1), z(2))),
        // Gather prefetch, vector+imm scatter/gather, non-temporal gather/scatter
        ("prfb pldl1keep, p0, [x1, z2.s, uxtw]", sve::prf_gather_scalar_vec_32(SveSize::B, SvePrfOp::Pldl1Keep, false, p(0), Gpr::new(1), z(2))),
        ("prfw pldl1keep, p0, [x1, z2.s, sxtw #2]", sve::prf_gather_scalar_vec_32(SveSize::S, SvePrfOp::Pldl1Keep, true, p(0), Gpr::new(1), z(2))),
        ("prfd pldl1keep, p0, [x1, z2.d, lsl #3]", sve::prf_gather_scalar_vec_64(SveSize::D, SvePrfOp::Pldl1Keep, p(0), Gpr::new(1), z(2))),
        ("prfw pldl1keep, p0, [z2.s, #20]", sve::prf_gather_vec_imm_32(SveSize::S, SvePrfOp::Pldl1Keep, p(0), z(2), 5)),
        ("prfd pldl1keep, p0, [z2.d, #40]", sve::prf_gather_vec_imm_64(SveSize::D, SvePrfOp::Pldl1Keep, p(0), z(2), 5)),
        ("ld1sb {z0.s}, p1/z, [z2.s, #5]", sve::ld1_gather_vi_32(SveSize::B, true, false, z(0), p(1), z(2), 5)),
        ("ldff1w {z0.s}, p1/z, [z2.s, #20]", sve::ld1_gather_vi_32(SveSize::S, false, true, z(0), p(1), z(2), 5)),
        ("st1w {z0.s}, p1, [z2.s, #20]", sve::st1_scatter_vi_32(SveSize::S, z(0), p(1), z(2), 5)),
        ("st1d {z0.d}, p1, [z2.d, #40]", sve::st1_scatter_vi_64(SveSize::D, z(0), p(1), z(2), 5)),
        ("ldnt1sb {z0.s}, p1/z, [z2.s, x3]", sve::ldnt1_gather_32(SveSize::B, true, z(0), p(1), z(2), Gpr::new(3))),
        ("ldnt1w {z0.s}, p1/z, [z2.s, x3]", sve::ldnt1_gather_32(SveSize::S, false, z(0), p(1), z(2), Gpr::new(3))),
        ("ldnt1sw {z0.d}, p1/z, [z2.d, x3]", sve::ldnt1_gather_64(SveSize::S, true, z(0), p(1), z(2), Gpr::new(3))),
        ("ldnt1d {z0.d}, p1/z, [z2.d, x3]", sve::ldnt1_gather_64(SveSize::D, false, z(0), p(1), z(2), Gpr::new(3))),
        ("stnt1w {z0.s}, p1, [z2.s, x3]", sve::stnt1_scatter_32(SveSize::S, z(0), p(1), z(2), Gpr::new(3))),
        ("stnt1d {z0.d}, p1, [z2.d, x3]", sve::stnt1_scatter_64(SveSize::D, z(0), p(1), z(2), Gpr::new(3))),
        // Mixed-width & half-precision FP/int conversions
        ("fcvt z0.h, p1/m, z2.s", sve::fcvt_f16_f32(z(0), p(1), z(2))),
        ("fcvt z0.s, p1/m, z2.h", sve::fcvt_f32_f16(z(0), p(1), z(2))),
        ("fcvt z0.h, p1/m, z2.d", sve::fcvt_f16_f64(z(0), p(1), z(2))),
        ("fcvt z0.d, p1/m, z2.h", sve::fcvt_f64_f16(z(0), p(1), z(2))),
        ("bfcvt z0.h, p1/m, z2.s", sve::bfcvt(z(0), p(1), z(2))),
        ("fcvtzs z0.h, p1/m, z2.h", sve::fcvtzs_same(SveSize::H, z(0), p(1), z(2))),
        ("fcvtzs z0.s, p1/m, z2.d", sve::fcvtzs_s_d(z(0), p(1), z(2))),
        ("fcvtzs z0.d, p1/m, z2.s", sve::fcvtzs_d_s(z(0), p(1), z(2))),
        ("fcvtzs z0.s, p1/m, z2.h", sve::fcvtzs_s_h(z(0), p(1), z(2))),
        ("fcvtzs z0.d, p1/m, z2.h", sve::fcvtzs_d_h(z(0), p(1), z(2))),
        ("fcvtzu z0.h, p1/m, z2.h", sve::fcvtzu_same(SveSize::H, z(0), p(1), z(2))),
        ("fcvtzu z0.s, p1/m, z2.d", sve::fcvtzu_s_d(z(0), p(1), z(2))),
        ("fcvtzu z0.d, p1/m, z2.s", sve::fcvtzu_d_s(z(0), p(1), z(2))),
        ("scvtf z0.h, p1/m, z2.h", sve::scvtf_same(SveSize::H, z(0), p(1), z(2))),
        ("scvtf z0.s, p1/m, z2.d", sve::scvtf_s_d(z(0), p(1), z(2))),
        ("scvtf z0.d, p1/m, z2.s", sve::scvtf_d_s(z(0), p(1), z(2))),
        ("scvtf z0.h, p1/m, z2.s", sve::scvtf_h_s(z(0), p(1), z(2))),
        ("scvtf z0.h, p1/m, z2.d", sve::scvtf_h_d(z(0), p(1), z(2))),
        ("ucvtf z0.h, p1/m, z2.h", sve::ucvtf_same(SveSize::H, z(0), p(1), z(2))),
        ("ucvtf z0.s, p1/m, z2.d", sve::ucvtf_s_d(z(0), p(1), z(2))),
        ("ucvtf z0.d, p1/m, z2.s", sve::ucvtf_d_s(z(0), p(1), z(2))),
    ];
    verify_cases(&cases);
}

#[test]
fn sve_emit_op_destructive_clobber_guards_lane_dispatch_and_vector_insert_match_llvm_mc() {
    // 1. Destructive 2-input `zd == zm != zn`: must save `zm` into `z31` before `mov zd, zn`.
    let mut out = Vec::new();
    let alias_z2 = SveEmitRegs {
        size: SveSize::S,
        zd: z(2),
        zn: z(1),
        zm: z(2),
        pg: p(1),
        ..SveEmitRegs::default()
    };
    emit_sve_op(
        Os::Linux,
        &mut out,
        &SveData::from_op(SveOpCode::Lsl, PRED_MERGING, 0, 0),
        &alias_z2,
    )
    .unwrap();
    emit_sve_op(
        Os::Linux,
        &mut out,
        &SveData::from_op(SveOpCode::Suqadd, PRED_MERGING, SVE_FLAG_SIGNED, 0),
        &alias_z2,
    )
    .unwrap();
    assert_assembly(&out, &[
            "mov z31.d, z2.d",
            "mov z2.d, z1.d",
            "lsl z2.s, p1/m, z2.s, z31.s",
            "mov z31.d, z2.d",
            "mov z2.d, z1.d",
            "suqadd z2.s, p1/m, z2.s, z31.s",
        ]);

    // 2. Destructive 3-input `bsl` with `zd == zk != zn`: must save `zk` into `z31`.
    out.clear();
    let alias_z3 = SveEmitRegs {
        size: SveSize::S,
        zd: z(3),
        zn: z(1),
        zm: z(2),
        zk: z(3),
        ..SveEmitRegs::default()
    };
    emit_sve_op(
        Os::Linux,
        &mut out,
        &SveData::from_op(SveOpCode::Bsl, PRED_NONE, 0, 0),
        &alias_z3,
    )
    .unwrap();
    assert_assembly(&out, &[
            "mov z31.d, z3.d",
            "mov z3.d, z1.d",
            "bsl z3.d, z3.d, z2.d, z31.d",
        ]);

    // 3. Predicate destructive `pfirst` (`pd == pg != pn`) and `brkn` (`pd == pn != pm`).
    out.clear();
    let alias_p = SveEmitRegs {
        size: SveSize::S,
        pd: p(1),
        pg: p(1),
        pn: p(2),
        pm: p(3),
        ..SveEmitRegs::default()
    };
    emit_sve_op(
        Os::Linux,
        &mut out,
        &SveData::from_op(SveOpCode::Pfirst, PRED_NONE, 0, 0),
        &alias_p,
    )
    .unwrap();
    emit_sve_op(
        Os::Linux,
        &mut out,
        &SveData::from_op(SveOpCode::Brkn, wz_ir::PRED_ZEROING, 0, 0),
        &alias_p,
    )
    .unwrap();
    assert_assembly(&out, &[
            "mov p15.b, p1.b",
            "mov p1.b, p2.b",
            "pfirst p1.b, p15, p1.b",
            "mov p15.b, p1.b",
            "mov p1.b, p3.b",
            "brkn p1.b, p15/z, p2.b, p1.b",
        ]);

    // 4. `SVE_FLAG_LANE` dispatch + `Adr` + mixed-width `Fcvtzs` + non-zero `VectorInsert`.
    out.clear();
    let r_lane = SveEmitRegs {
        size: SveSize::S,
        mem_size: SveSize::D,
        zd: z(0),
        zn: z(1),
        zm: z(2),
        pg: p(1),
        ..SveEmitRegs::default()
    };
    emit_sve_op(
        Os::Linux,
        &mut out,
        &SveData::from_op(SveOpCode::Fmla, PRED_NONE, SVE_FLAG_LANE, 2),
        &r_lane,
    )
    .unwrap();
    emit_sve_op(
        Os::Linux,
        &mut out,
        &SveData::from_op(SveOpCode::Adr, PRED_NONE, 0, 2),
        &r_lane,
    )
    .unwrap();
    emit_sve_op(
        Os::Linux,
        &mut out,
        &SveData::from_op(SveOpCode::Fcvtzs, PRED_MERGING, 0, 1),
        &r_lane,
    )
    .unwrap();
    assert_assembly(&out, &[
            "fmla z0.s, z1.s, z2.s[2]",
            "adr z0.s, [z1.s, z2.s, lsl #2]",
            "fcvtzs z0.s, p1/m, z1.d",
        ]);

    // 5. `VectorInsert` at lane 4 (`imm = 4`, `.s`): emits `index` + `tbl` + 2x `whilelo`/`sel`.
    out.clear();
    emit_sve_op(
        Os::Linux,
        &mut out,
        &SveData::from_op(SveOpCode::VectorInsert, PRED_NONE, 0, 4),
        &r_lane,
    )
    .unwrap();
    assert!(
        out.contains(&sve::index_rr(SveSize::S, z(31), Gpr::IP0, Gpr::IP1))
            && out.contains(&sve::tbl(SveSize::S, z(31), z(2), z(31)))
            && out.contains(&sve::sel(SveSize::S, z(0), p(15), z(1), z(31))),
        "expected non-zero-lane VectorInsert to emit index+tbl+whilelo+sel, got {out:x?}"
    );
}

fn build_sve_e2e_module(target: wz_target::TargetSpec) -> wz_ir::Module {
    use wz_ir::{CallingConv, ModuleBuilder, TypeId};
    use wz_target::{Arm64Features, CpuFeatures};

    let mut mb = ModuleBuilder::new(target);
    let fid = mb.declare_function(
        "sve_kernel_spill",
        vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I1],
        vec![TypeId::NXV4_I32],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let p_in0 = fb.param(0);
        let p_in1 = fb.param(1);
        let p_out = fb.param(2);
        let cond_i1 = fb.param(3);

        // Allocate a scalable stack slot to verify scalable StackSlot lowering.
        let scal_slot = fb.create_scalable_slot(16, 16);
        let slot_ptr = fb.addr_of_slot(scal_slot);

        // Materialize multiple live predicates (forcing p4+ callee-save / P-bank pressure)
        // and > 20 simultaneously live scalable Z registers (forcing z8+ callee-saves AND Z spills!).
        let ptrue_data = SveData::from_op(SveOpCode::Ptrue, PRED_NONE, 0, PredPattern::All as i32);
        let mut preds = Vec::new();
        for _ in 0..6 {
            let pv_i = fb
                .sve_op(ptrue_data.clone(), &[], TypeId::NXV4_I1)
                .expect("ptrue result");
            preds.push(pv_i);
        }

        let ld1_data = SveData::from_op(SveOpCode::Ld1, wz_ir::PRED_ZEROING, 0, 0);
        let add_m_data = SveData::from_op(SveOpCode::Add, PRED_MERGING, 0, 0);
        let sel_data = SveData::from_op(SveOpCode::Sel, PRED_NONE, 0, 0);
        let st1_data = SveData::from_op(SveOpCode::St1, PRED_NONE, 0, 0);

        let v0 = fb
            .sve_op(ld1_data.clone(), &[preds[0], p_in0], TypeId::NXV4_I32)
            .expect("ld1w v0");
        let v1 = fb
            .sve_op(ld1_data.clone(), &[preds[1], p_in1], TypeId::NXV4_I32)
            .expect("ld1w v1");

        // Exercise generic scalable Store + Load + Select (i1) + SVE lane-wise Sel through the scalable slot.
        fb.store(slot_ptr, v0, 16);
        let v_slot = fb.load(slot_ptr, TypeId::NXV4_I32, 16);
        let v_sel_scalar = fb.select(cond_i1, v_slot, v1);
        let v_sel = fb
            .sve_op(sel_data, &[preds[2], v_sel_scalar, v1], TypeId::NXV4_I32)
            .expect("sve sel");

        // Create 34 simultaneously live scalable Z values to force BOTH `z8..=z23` callee-saves
        // AND scalable Z spills (`str z, [sp, ..., mul vl]` / `ldr z, [sp, ..., mul vl]`).
        let mut live_vecs = Vec::with_capacity(34);
        let mut cur = v_sel;
        for k in 0..34 {
            let pg = preds[k % preds.len()];
            let next = fb
                .sve_op(add_m_data.clone(), &[pg, cur, v1], TypeId::NXV4_I32)
                .expect("add_m");
            live_vecs.push(next);
            cur = next;
        }
        // Reduce all 34 values back together so every one of them was live across the chain.
        let mut acc = live_vecs[0];
        for (k, &lv) in live_vecs.iter().enumerate().skip(1) {
            let pg = preds[k % preds.len()];
            acc = fb
                .sve_op(add_m_data.clone(), &[pg, acc, lv], TypeId::NXV4_I32)
                .expect("reduce add_m");
        }
        // Store final result via `st1w` and also return `acc` in `z0`.
        fb.sve_op(st1_data, &[acc, preds[0], p_out], TypeId::VOID);
        fb.ret(&[acc]);
    }
    let mut m = mb.finish();
    m.functions[0].meta.target_features = CpuFeatures::AArch64(Arm64Features {
        sve: true,
        sve2: true,
        ..Arm64Features::baseline()
    });
    m
}

#[test]
fn sve_wzir_e2e_elf64_object_spills_callee_saves_and_dwarf_vg46() {
    use object::{Object, ObjectSection};
    use wz_arm64::enc::SymRef;
    use wz_arm64::{ModuleCtx, compile_module};
    use wz_ir::verify_module;
    use wz_obj::{
        DefinedFunction, Linkage, ObjSymbolId, ObjectModule, ObjectOptions, SymbolDecl, SymbolKind,
        UnwindRecord, Visibility, write_object,
    };
    use wz_target::TargetSpec;

    let linux = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let module = build_sve_e2e_module(linux);
    verify_module(&module).expect("SVE WZIR module must verify");

    let func_syms = [SymRef(0)];
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let compiled = compile_module(&module, &ctx).expect("Linux SVE compile_module must succeed");
    assert_eq!(compiled.functions.len(), 1);
    let cf = &compiled.functions[0];
    assert!(!cf.bytes.is_empty() && cf.bytes.len().is_multiple_of(4));

    // Inspect emitted A64 instruction words for `addvl sp, sp, #-N`, `str z`, `ldr z`,
    // `ptrue`, `ld1w`, `st1w`, and `add z`.
    let words: Vec<u32> = cf
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    // Guard against stray epilogue words emitted at function entry: the FIRST word
    // MUST be the framed prologue `stp x29, x30, [sp, #-16]!` (never `ldr z`/`addvl`).
    let expected_stp = 0xa9bf_7bfdu32;
    assert_eq!(
        words[0], expected_stp,
        "first instruction of framed SVE function must be `stp x29, x30, [sp, #-16]!` (0x{expected_stp:08x}), got 0x{:08x}",
        words[0]
    );
    // `addvl sp, sp, #imm6`: matches `sve::addvl(Gpr::SP, Gpr::SP, 0)` outside 6-bit imm `[10:5]`.
    let addvl_sp_mask: u32 = !0x0000_07e0;
    let addvl_sp_pat: u32 = sve::addvl(Gpr::SP, Gpr::SP, 0) & addvl_sp_mask;
    assert!(
        words.iter().any(|&w| (w & addvl_sp_mask) == addvl_sp_pat),
        "expected `addvl sp, sp, #imm` in SVE prologue/epilogue"
    );
    // `str zt, [base, #imm, mul vl]`: top bits 0xe580_4000 (mask 0xffc0_e000 == 0xe580_4000)
    assert!(
        words.iter().any(|&w| (w & 0xffc0_e000) == 0xe580_4000),
        "expected SVE `str z` spill/callee-save instruction"
    );
    // `ldr zt, [base, #imm, mul vl]`: top bits 0x8580_4000 (mask 0xffc0_e000 == 0x8580_4000)
    assert!(
        words.iter().any(|&w| (w & 0xffc0_e000) == 0x8580_4000),
        "expected SVE `ldr z` reload/callee-save instruction"
    );
    // `str z8` callee-save (`Zt == 8`)
    assert!(
        words
            .iter()
            .any(|&w| (w & 0xffc0_e000) == 0xe580_4000 && (w & 0x1f) == 8),
        "expected `str z8` SVE PCS callee-save in prologue"
    );

    // Verify DWARF CFI record contains VG=46 `DefCfaExpression` and `Expression` for `z8` (`96+8=104`).
    let UnwindRecord::DwarfCfi { ref cfi_ops, .. } = cf.unwind else {
        panic!("expected DwarfCfi unwind for Linux ELF64 SVE function, got {:?}", cf.unwind);
    };
    assert!(
        cfi_ops.iter().any(|op| matches!(
            op,
            CfiOp::DefCfaExpression(expr) if expr.windows(2).any(|w| w == [0x92, DW_REG_VG as u8])
        )),
        "expected DefCfaExpression referencing DW_REG_VG (46) in CFI ops: {cfi_ops:?}"
    );
    assert!(
        cfi_ops.iter().any(|op| matches!(
            op,
            CfiOp::Expression { reg, expr }
                if *reg == DW_REG_Z_BASE + 8
                    && expr.windows(2).any(|w| w == [0x92, DW_REG_VG as u8])
        )),
        "expected Expression for z8 (DWARF reg 104) referencing DW_REG_VG (46): {cfi_ops:?}"
    );

    // Emit a real ELF64 object via `wz_obj::write_object` and verify with `object::File::parse`.
    let mut obj = ObjectModule::new(linux);
    obj.options = ObjectOptions::default();
    obj.functions.push(DefinedFunction {
        symbol: SymbolDecl {
            id: ObjSymbolId(0),
            name: "sve_kernel_spill".to_owned(),
            linkage: Linkage::Global,
            visibility: Visibility::Default,
            kind: SymbolKind::Function,
            weak_import: false,
            verbatim_name: false,
        },
        bytes: cf.bytes.clone(),
        align: cf.align,
        relocs: cf.relocs.clone(),
        unwind: Some(cf.unwind.clone()),
        cold: false,
        address_significant: true,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    });
    let elf_bytes = write_object(&linux, &obj, &obj.options).expect("ELF64 write_object");
    let parsed = object::File::parse(&*elf_bytes).expect("ELF64 object must parse cleanly");
    assert_eq!(parsed.architecture(), object::Architecture::Aarch64);
    let eh_frame = parsed
        .section_by_name(".eh_frame")
        .expect("ELF64 SVE object must contain .eh_frame");
    let eh_data = eh_frame.data().expect(".eh_frame bytes");
    assert!(
        eh_data.windows(2).any(|w| w == [0x92, DW_REG_VG as u8]),
        "ELF64 .eh_frame must contain DWARF VG=46 expression bytes"
    );
}

#[test]
fn sve_wzir_e2e_macos_apple_silicon_fails_closed() {
    use wz_arm64::enc::SymRef;
    use wz_arm64::{ModuleCtx, compile_module};
    use wz_target::TargetSpec;

    let darwin = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let module = build_sve_e2e_module(darwin);
    let func_syms = [SymRef(0)];
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let err = compile_module(&module, &ctx)
        .expect_err("non-streaming SVE WZIR function MUST fail closed on aarch64-apple-darwin");
    let msg = err.to_string();
    assert!(
        msg.contains("SVE") && msg.contains("macOS"),
        "expected clear SVE/macOS fail-closed diagnostic, got: {msg}"
    );
}

#[test]
fn sve_wzir_e2e_fmla_tied_acc_ld2_st2_and_tuples() {
    use wz_arm64::enc::SymRef;
    use wz_arm64::{ModuleCtx, compile_module};
    use wz_ir::{CallingConv, ModuleBuilder, TypeId, verify_module};
    use wz_target::{Arm64Features, CpuFeatures, TargetSpec};

    let linux = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
    let mut mb = ModuleBuilder::new(linux);
    let fid = mb.declare_function(
        "sve_fmla_tuple_kernel",
        vec![TypeId::PTR, TypeId::PTR],
        vec![TypeId::NXV4_F32],
        CallingConv::C,
    );
    {
        let mut fb = mb.build_function(fid);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let p_in = fb.param(0);
        let p_out = fb.param(1);

        let ptrue = fb
            .sve_op(
                SveData::from_op(SveOpCode::Ptrue, PRED_NONE, 0, PredPattern::All as i32),
                &[],
                TypeId::NXV4_I1,
            )
            .expect("ptrue");
        let ptrue2 = fb
            .sve_op(
                SveData::from_op(SveOpCode::Ptrue, PRED_NONE, 0, PredPattern::Vl4 as i32),
                &[],
                TypeId::NXV4_I1,
            )
            .expect("ptrue2");
        let pf = fb
            .sve_op(
                SveData::from_op(SveOpCode::Pfirst, PRED_NONE, 0, 0),
                &[ptrue, ptrue2],
                TypeId::NXV4_I1,
            )
            .expect("pfirst");
        let bk = fb
            .sve_op(
                SveData::from_op(SveOpCode::Brkn, wz_ir::PRED_ZEROING, 0, 0),
                &[ptrue, pf, ptrue2],
                TypeId::NXV4_I1,
            )
            .expect("brkn");

        // Load 2-vector interleaved pair via `ld2w` and unpack via `ExtractResult`.
        let pair_ty = TypeId::pair(TypeId::NXV4_F32, TypeId::NXV4_F32).expect("pair nxv4f32");
        let ld2_pair = fb
            .sve_op(
                SveData::from_op(SveOpCode::Ld2, wz_ir::PRED_ZEROING, 0, 0),
                &[ptrue, p_in],
                pair_ty,
            )
            .expect("ld2w");
        let v0 = fb.extract_result(ld2_pair, 0);
        let v1 = fb.extract_result(ld2_pair, 1);

        // 3-operand accumulator-destructive `fmla` (tied `zda` = `v0`, multiplicands `v1`, `v0`)
        // AND indexed-lane `fmla.lane` (lane 1, `zm` pinned to `z7`) while `v0` & `v1` remain live.
        let acc1 = fb
            .sve_op(
                SveData::from_op(SveOpCode::Fmla, PRED_MERGING, 0, 0),
                &[bk, v0, v1, v0],
                TypeId::NXV4_F32,
            )
            .expect("fmla");
        let acc2 = fb
            .sve_op(
                SveData::from_op(SveOpCode::Fmla, PRED_NONE, SVE_FLAG_LANE, 1),
                &[acc1, v0, v1],
                TypeId::NXV4_F32,
            )
            .expect("fmla.lane");

        // Rebuild a tuple with `TupleCreate2`, update lane 1 via `ExtractResult` + `TupleCreate2`,
        // extract both lanes, and store via `st2w`.
        let tup = fb
            .sve_op(
                SveData::from_op(SveOpCode::TupleCreate2, PRED_NONE, 0, 0),
                &[acc2, v1],
                pair_ty,
            )
            .expect("tuple_create2");
        let kept0 = fb.extract_result(tup, 0);
        let tup2 = fb
            .sve_op(
                SveData::from_op(SveOpCode::TupleCreate2, PRED_NONE, 0, 0),
                &[kept0, acc1],
                pair_ty,
            )
            .expect("tuple_set_via_create2");
        let out0 = fb.extract_result(tup2, 0);
        let out1 = fb.extract_result(tup2, 1);
        fb.sve_op(
            SveData::from_op(SveOpCode::St2, PRED_NONE, 0, 0),
            &[out0, out1, ptrue, p_out],
            TypeId::VOID,
        );
        fb.ret(&[out0]);
    }
    let mut module = mb.finish();
    module.functions[0].meta.target_features = CpuFeatures::AArch64(Arm64Features {
        sve: true,
        sve2: true,
        ..Arm64Features::baseline()
    });
    verify_module(&module).expect("fmla+tuple WZIR module verifies");

    let func_syms = [SymRef(0)];
    let ctx = ModuleCtx {
        func_syms: &func_syms,
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    let compiled = compile_module(&module, &ctx).expect("fmla+tuple E2E compile_module succeeds");
    let words: Vec<u32> = compiled.functions[0]
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();

    // Check `ld2w {z24.s, z25.s}, p0/z, [xn]` (masking xn bits [9:5])
    let ld2_pat = sve::ld_struct_imm(2, SveSize::S, z(24), p(0), Gpr::new(0), 0);
    assert!(
        words.iter().any(|&w| (w & !0x0000_03e0) == ld2_pat),
        "expected `ld2w {{z24.s, z25.s}}, p0/z, [xn]` in emitted code"
    );
    // Check `st2w {z24.s, z25.s}, p0, [xn]` (masking xn bits [9:5])
    let st2_pat = sve::st_struct_imm(2, SveSize::S, z(24), p(0), Gpr::new(0), 0);
    assert!(
        words.iter().any(|&w| (w & !0x0000_03e0) == st2_pat),
        "expected `st2w {{z24.s, z25.s}}, p0, [xn]` in emitted code"
    );
    // Check `fmla zda.s, pg/m, zn.s, zm.s`: top bits 0x65a0_0000 (mask 0xffe0_e000 == 0x65a0_0000)
    assert!(
        words.iter().any(|&w| (w & 0xffe0_e000) == 0x65a0_0000),
        "expected predicated `fmla.s` in emitted code"
    );
    // Check indexed `fmla zda.s, zn.s, z7.s[1]`: zm=7, lane=1 -> bits [23:16] = 0xaf (0x64af_0000)
    assert!(
        words.iter().any(|&w| (w & 0xffff_fc00) == 0x64af_0000),
        "expected indexed `fmla.s ..., z7.s[1]` in emitted code"
    );
}

// Exercise the path between stdarch-shaped WZIR operands and actual machine
// words. Direct encoder tests do not cover operand roles or lane selection.
fn compile_sve_probe(op: SveOpCode, imm: i32, params: &[wz_ir::TypeId], ret: wz_ir::TypeId) -> Vec<u32> {
    use wz_arm64::enc::SymRef;
    use wz_arm64::{ModuleCtx, compile_module};
    use wz_ir::{CallingConv, ModuleBuilder, verify_module};
    use wz_target::{Arm64Features, CpuFeatures, TargetSpec};

    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap());
    let returns = if ret.is_void() { vec![] } else { vec![ret] };
    let fid = mb.declare_function("probe", params.to_vec(), returns, CallingConv::C);
    {
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let args: Vec<_> = (0..params.len()).map(|i| fb.param(i)).collect();
        let mode = if op.reads_mem() { wz_ir::PRED_ZEROING } else { PRED_NONE };
        let result = fb.sve_op(SveData::from_op(op, mode, 0, imm), &args, ret);
        fb.ret(result.as_slice());
    }
    let mut module = mb.finish();
    module.functions[0].meta.target_features = CpuFeatures::AArch64(Arm64Features {
        sve: true,
        ..Arm64Features::baseline()
    });
    verify_module(&module).unwrap();
    let ctx = ModuleCtx {
        func_syms: &[SymRef(0)],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 1,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: false,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    compile_module(&module, &ctx).unwrap().functions[0].bytes.as_chunks::<4>().0
        .iter().map(|&b| u32::from_le_bytes(b)).collect()
}

#[test]
fn sve_scalar_byte_offset_is_an_input_register() {
    use wz_ir::TypeId as T;
    // x0 carries the signed byte displacement, including negative and
    // unaligned offsets. Neither width may scale it by the element size.
    for (vec, pred, load, first_fault, store) in [
        (T::NXV2_I64, T::NXV2_I1, 0xc5c0_c000, 0xc5c0_e000, 0xe581_a000),
        (T::NXV4_I32, T::NXV4_I1, 0x8500_4000, 0x8500_6000, 0xe541_8000),
    ] {
        for (op, word) in [
            (SveOpCode::Ld1GatherScalarOffset, load),
            (SveOpCode::Ldff1GatherScalarOffset, first_fault),
        ] {
            let code = compile_sve_probe(op, 0, &[pred, vec, T::I64], vec);
            assert!(code.contains(&word), "{op:?} {code:08x?}");
        }
        let code = compile_sve_probe(SveOpCode::St1ScatterScalarOffset, 0, &[vec, pred, vec, T::I64], T::VOID);
        assert!(code.contains(&store), "scatter {code:08x?}");
    }
}

#[test]
fn sve_predicate_operands_and_granularity() {
    use wz_ir::TypeId as T;
    for (ty, size) in [(T::NXV16_I1, SveSize::B), (T::NXV8_I1, SveSize::H),
                       (T::NXV4_I1, SveSize::S), (T::NXV2_I1, SveSize::D)] {
        let code = compile_sve_probe(SveOpCode::Cntp, 0, &[ty, ty], T::I64);
        assert!(code.contains(&sve::cntp(size, Gpr::new(0), p(0), p(1))), "{code:08x?}");
        let bool_ty = T::NXV16_I1;
        for (op, expected) in [
            (SveOpCode::PZip1, sve::zip1_p(size, p(0), p(0), p(1))),
            (SveOpCode::PZip2, sve::zip2_p(size, p(0), p(0), p(1))),
            (SveOpCode::PUzp1, sve::uzp1_p(size, p(0), p(0), p(1))),
            (SveOpCode::PUzp2, sve::uzp2_p(size, p(0), p(0), p(1))),
            (SveOpCode::PTrn1, sve::trn1_p(size, p(0), p(0), p(1))),
            (SveOpCode::PTrn2, sve::trn2_p(size, p(0), p(0), p(1))),
        ] {
            let code = compile_sve_probe(op, size.enc() as i32, &[bool_ty; 2], bool_ty);
            assert!(code.contains(&expected), "{op:?} {code:08x?}");
        }
    }
}
