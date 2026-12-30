//! Stack-probe prologue emission for Darwin (`___chkstk_darwin`), Windows ARM64
//! (`__chkstk`), and Linux ELF64 (inline 4 KiB page-touch unrolled / looped probes).

use wz_target::Os;

use crate::enc::{
    A64Inst, AddSubOp, AddrMode, Assembler, Cond, Extend, Gpr, LdStOp, Size, SymRef,
    materialize_imm64,
};

/// Maximum number of full 4 KiB pages unrolled inline on Linux before switching
/// to a compact 4-instruction backward-branch probe loop.
const LINUX_INLINE_UNROLL_MAX_PAGES: u64 = 4;

/// AArch64 stack guard page size in bytes (`4096 = 1 << 12`).
const PROBE_PAGE_SIZE: u64 = 4096;

/// Emits the OS-specific stack probe and `sp` adjustment for `total` bytes (`>= 4096`).
/// `keep_x9` picks the inline probe on Darwin, for functions that take an argument in `x9`.
/// Returns the number of prologue setup instructions before the Windows `.xdata`
/// stack-allocation opcode (`0` on Darwin and Linux).
pub(crate) fn emit_stack_probe(
    a: &mut Assembler,
    os: Os,
    keep_x9: bool,
    chkstk: SymRef,
    total: u64,
) -> usize {
    match os {
        Os::Windows => {
            // Windows ARM64 probe protocol (spec 05 §7.1):
            // `mov x15, #(total / 16); bl __chkstk; sub sp, sp, x15, lsl #4`.
            let units = total / 16;
            let seq = materialize_imm64(Gpr::new(15), units, Size::X);
            for i in seq.iter() {
                a.emit(*i);
            }
            a.bl_sym(chkstk, 0);
            a.emit(A64Inst::AddSubExtended {
                op: AddSubOp::Sub,
                size: Size::X,
                rd: Gpr::SP,
                rn: Gpr::SP,
                rm: Gpr::new(15),
                extend: Extend::Uxtx,
                amount: 4,
            });
            seq.len() + 1
        }
        _ if os == Os::Linux || keep_x9 => {
            emit_linux_stack_probe(a, total);
            0
        }
        _ => {
            // Darwin probe protocol: size in bytes in x9; ___chkstk_darwin touches
            // every page below sp. Do not reuse x9 after the call: statically linked
            // `___chkstk_darwin_probe` implementations decrement x9 in place during
            // their 4 KiB page loop, leaving x9 <= 0x1000 on return.
            for i in materialize_imm64(Gpr::new(9), total, Size::X).iter() {
                a.emit(*i);
            }
            a.bl_sym(chkstk, 0);
            if total & 0xfff == 0 && (total >> 12) < 4096 {
                a.emit(A64Inst::AddSubImm {
                    op: AddSubOp::Sub,
                    size: Size::X,
                    rd: Gpr::SP,
                    rn: Gpr::SP,
                    imm12: (total >> 12) as u16,
                    lsl12: true,
                });
            } else {
                for i in materialize_imm64(Gpr::IP1, total, Size::X).iter() {
                    a.emit(*i);
                }
                a.emit(A64Inst::AddSubExtended {
                    op: AddSubOp::Sub,
                    size: Size::X,
                    rd: Gpr::SP,
                    rn: Gpr::SP,
                    rm: Gpr::IP1,
                    extend: Extend::Uxtx,
                    amount: 0,
                });
            }
            0
        }
    }
}

/// Emits the inline 4 KiB page-touch stack probe (`stack_alloc >= 4096`).
///
/// Requires no external `__chkstk` helper, preserves all argument registers (`x0..=x15`,
/// `v0..=v7`) and `x30` (`lr`), and uses only `x16` (`IP0`) plus `NZCV` flags.
/// All probe instructions are emitted as pinned words so assembler peepholes never
/// fold, reorder, or eliminate guard-page touches.
pub(crate) fn emit_linux_stack_probe(a: &mut Assembler, stack_alloc: u64) {
    debug_assert!(stack_alloc >= PROBE_PAGE_SIZE);
    let full_pages = stack_alloc / PROBE_PAGE_SIZE;
    let rem = stack_alloc % PROBE_PAGE_SIZE;

    let sub_page = A64Inst::AddSubImm {
        op: AddSubOp::Sub,
        size: Size::X,
        rd: Gpr::SP,
        rn: Gpr::SP,
        imm12: 1,
        lsl12: true,
    };
    let touch_sp = A64Inst::LoadStore {
        op: LdStOp::StrX,
        rt: Gpr::ZR,
        rn: Gpr::SP,
        mode: AddrMode::Scaled(0),
    };

    if full_pages <= LINUX_INLINE_UNROLL_MAX_PAGES {
        for _ in 0..full_pages {
            a.emit_pinned(sub_page);
            a.emit_pinned(touch_sp);
        }
    } else {
        let pages_bytes = full_pages * PROBE_PAGE_SIZE;
        for i in materialize_imm64(Gpr::IP0, pages_bytes, Size::X).iter() {
            a.emit_pinned(*i);
        }
        // `sub x16, sp, x16, uxtx` (`Rn = SP` requires the extended-register form).
        a.emit_pinned(A64Inst::AddSubExtended {
            op: AddSubOp::Sub,
            size: Size::X,
            rd: Gpr::IP0,
            rn: Gpr::SP,
            rm: Gpr::IP0,
            extend: Extend::Uxtx,
            amount: 0,
        });
        let probe_lbl = a.new_label();
        a.bind(probe_lbl);
        a.emit_pinned(sub_page);
        a.emit_pinned(touch_sp);
        // `cmp sp, x16` (`subs xzr, sp, x16, uxtx`).
        a.emit_pinned(A64Inst::AddSubExtended {
            op: AddSubOp::Subs,
            size: Size::X,
            rd: Gpr::ZR,
            rn: Gpr::SP,
            rm: Gpr::IP0,
            extend: Extend::Uxtx,
            amount: 0,
        });
        a.b_cond(Cond::Ne, probe_lbl);
    }

    if rem > 0 {
        // `rem = stack_alloc % 4096` is strictly `< 4096`, so it always fits in `imm12`.
        a.emit_pinned(A64Inst::add_imm(
            AddSubOp::Sub,
            Size::X,
            Gpr::SP,
            Gpr::SP,
            rem as u16,
        ));
        a.emit_pinned(touch_sp);
    }
}
