use wz_ir::{
    AtomicOrder, BlockId, FuncId, FunctionBuilder, ICmpPred, InstFlags, Module, ModuleBuilder, Opcode,
    Signature, TypeId, ValueId,
};
use wz_obj::{CfiOp, UnwindRecord};
use wz_target::{CallingConv, OptLevel, TargetSpec};

use crate::enc::SymRef;
use crate::{CompiledFunction, ModuleCtx, compile_module_with_opt};

const RET: u32 = 0xd65f_03c0;
const TARGETS: [&str; 2] = ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"];

struct Callees {
    hook: FuncId,
    leaf: FuncId,
    next: FuncId,
}

/// A handler `fn(ptr, ptr, i64) -> i64` with three callees: `hook(ptr)`, which preserves the
/// handler's argument registers, `leaf(i64) -> i64`, which clobbers everything, and `next`,
/// which the handler may tail call.
fn compile_handler(
    triple: &str,
    opt: OptLevel,
    cc: CallingConv,
    build: impl FnOnce(&mut FunctionBuilder<'_>, &Callees),
) -> CompiledFunction {
    compile_handler_as(false, triple, opt, cc, build)
}

fn compile_handler_as(
    is_cold: bool,
    triple: &str,
    opt: OptLevel,
    cc: CallingConv,
    build: impl FnOnce(&mut FunctionBuilder<'_>, &Callees),
) -> CompiledFunction {
    let mut m = Module::new(TargetSpec::parse(triple).unwrap());
    let handler = |cc| Signature::new(vec![TypeId::PTR, TypeId::PTR, TypeId::I64], vec![TypeId::I64], cc);
    let callees = Callees {
        hook: m.declare_extern_func("hook", Signature::new(vec![TypeId::PTR], vec![], CallingConv::C)),
        leaf: m.declare_extern_func(
            "leaf",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::PreserveNone),
        ),
        next: m.declare_extern_func("next", handler(cc)),
    };
    let id = m.define_function("handler", handler(cc), None);
    let mut fb = FunctionBuilder::new(m.defined_func_mut(id).unwrap());
    build(&mut fb, &callees);
    m.defined_func_mut(id).unwrap().meta.cold = is_cold;
    let ctx = ModuleCtx {
        func_syms: &[SymRef(0), SymRef(1), SymRef(2), SymRef(3)],
        data_syms: &[],
        extern_data: &[],
        first_free_sym: 4,
        pic: true,
        emit_debug: false,
        verify_regalloc: true,
        force_dwarf_unwind: true,
        patchable_min_prefix: 0,
        outline_size_opt: false,
    };
    compile_module_with_opt(&m, &ctx, opt).unwrap().functions.remove(0)
}

fn handler_code(build: impl Fn(&mut FunctionBuilder<'_>, &Callees)) -> Vec<Code> {
    TARGETS
        .into_iter()
        .map(|triple| {
            let f = compile_handler(triple, OptLevel::Aggressive, CallingConv::PreserveNone, &build);
            Code::check(&f)
        })
        .collect()
}

fn blocks<const N: usize>(fb: &mut FunctionBuilder<'_>) -> [BlockId; N] {
    std::array::from_fn(|_| fb.create_block())
}

fn is_nonzero(fb: &mut FunctionBuilder<'_>, v: ValueId) -> ValueId {
    let zero = fb.const_int(TypeId::I64, 0);
    fb.icmp(ICmpPred::Ne, v, zero)
}

/// Loads eight bytes at `base + offset`.
fn load_at(fb: &mut FunctionBuilder<'_>, base: ValueId, offset: u64) -> ValueId {
    let offset = fb.const_int(TypeId::I64, u128::from(offset));
    let addr = fb.ptr_offset(base, offset);
    fb.load(addr, TypeId::I64, 8)
}

/// Passes `hook` a pointer to a local holding `v`.
fn hook_with_local(fb: &mut FunctionBuilder<'_>, callees: &Callees, v: ValueId) {
    let slot = fb.create_slot(48, 8);
    let addr = fb.addr_of_slot(slot);
    fb.store(addr, v, 8);
    fb.call(callees.hook, &[addr], TypeId::VOID, None, None);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Frame {
    /// Bytes `sp` lies below its value on entry.
    depth: u32,
    /// Bytes `x29` lies below the entry `sp` once it points at the saved pair.
    record: Option<u32>,
    /// Whether the caller's `x29` and `x30` are in their registers.
    restored: bool,
}

const NO_FRAME: Frame = Frame { depth: 0, record: None, restored: true };

/// Machine code whose frame state was checked on every path.
struct Code {
    words: Vec<u32>,
    frames: Vec<Option<Frame>>,
}

impl Code {
    /// Follows every path through `f` and checks that `sp`, `x29` and `x30` are intact at each
    /// exit and that no frameless code touches the stack or calls. The unwind table must
    /// describe a frame built after the entry at every instruction; one built at the entry
    /// has no unwind rows for its epilogues.
    fn check(f: &CompiledFunction) -> Self {
        let words: Vec<u32> =
            f.bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
        let mut frames: Vec<Option<Frame>> = vec![None; words.len()];
        let mut work = vec![(0usize, NO_FRAME)];
        while let Some((pc, frame)) = work.pop() {
            if let Some(known) = frames[pc] {
                assert_eq!(known, frame, "paths disagree at {pc}: {words:x?}");
                continue;
            }
            frames[pc] = Some(frame);
            let w = words[pc];
            let external = f.relocs.iter().any(|r| r.offset as usize == pc * 4);
            let target = |bits: u32, shift: u32| {
                let raw = (w >> shift) & ((1 << bits) - 1);
                let offset = ((raw << (32 - bits)) as i32) >> (32 - bits);
                (pc as i32 + offset) as usize
            };
            let leaves = w == RET
                || w & 0xffff_fc1f == 0xd61f_0000
                || (w & 0xfc00_0000 == 0x1400_0000 && external);
            if let Some(targets) = jump_table(&words, pc) {
                work.extend(targets.into_iter().map(|target| (target, frame)));
            } else if leaves {
                assert_eq!(frame, NO_FRAME, "exit at {pc} with a frame: {words:x?}");
            } else if w & 0xffe0_001f == 0xd420_0000 {
            } else if w & 0xfc00_0000 == 0x1400_0000 {
                work.push((target(26, 0), frame));
            } else {
                if w & 0xff00_0010 == 0x5400_0000 || w & 0x7e00_0000 == 0x3400_0000 {
                    work.push((target(19, 5), frame));
                } else if w & 0x7e00_0000 == 0x3600_0000 {
                    work.push((target(14, 5), frame));
                }
                work.push((pc + 1, step(w, frame, pc)));
            }
        }
        let code = Self { words, frames };
        if code.has_frameless_path() && code.prologues() > 0 {
            code.check_unwind_table(&f.unwind);
        }
        code
    }

    fn check_unwind_table(&self, unwind: &UnwindRecord) {
        let (UnwindRecord::MachoCompact { fallback_cfi: Some(ops), .. }
        | UnwindRecord::DwarfCfi { cfi_ops: ops, .. }) = unwind
        else {
            panic!("expected DWARF unwind info, got {unwind:?}");
        };
        let mut rows = Vec::new();
        let mut row = ((31u16, 0u64), false);
        let mut remembered = row;
        for op in ops {
            match *op {
                CfiOp::AdvanceLoc(n) => rows.extend(std::iter::repeat_n(row, n as usize / 4)),
                CfiOp::DefCfa { reg, offset } => row.0 = (reg, offset),
                CfiOp::DefCfaOffset(offset) => row.0.1 = offset,
                CfiOp::DefCfaRegister(reg) => row.0.0 = reg,
                CfiOp::Offset { reg: 30, offset } => {
                    assert_eq!(offset, -8);
                    row.1 = true;
                }
                CfiOp::Restore(30) => row.1 = false,
                CfiOp::RememberState => remembered = row,
                CfiOp::RestoreState => row = remembered,
                _ => {}
            }
        }
        assert!(rows.len() <= self.words.len());
        rows.resize(self.words.len(), row);
        for (pc, (frame, ((reg, offset), saved))) in self.frames.iter().zip(rows).enumerate() {
            let Some(frame) = frame else { continue };
            let cfa = match reg {
                31 => offset as i64 - i64::from(frame.depth),
                29 => {
                    let record = frame.record.unwrap_or_else(|| {
                        panic!("x29 is not set up at {pc}: {:x?} {ops:?}", self.words)
                    });
                    offset as i64 - i64::from(record)
                }
                _ => panic!("unexpected CFA register {reg}"),
            };
            assert_eq!(cfa, 0, "wrong CFA at {pc}: {:x?} {ops:?}", self.words);
            assert!(saved || frame.restored, "x30 is lost at {pc}: {:x?} {ops:?}", self.words);
        }
    }

    fn prologues(&self) -> usize {
        self.words.iter().filter(|&&w| w == 0xa9bf_7bfd || w & 0xffc0_7fff == 0xa900_7bfd).count()
    }

    fn starts_with_prologue(&self) -> bool {
        self.words[0] & 0xffc0_03ff == 0xd100_03ff || self.words[0] == 0xa9bf_7bfd
    }

    fn calls(&self) -> Vec<usize> {
        (0..self.words.len()).filter(|&pc| self.words[pc] & 0xfc00_0000 == 0x9400_0000).collect()
    }

    /// Whether some path reaches an exit without building a frame.
    fn has_frameless_path(&self) -> bool {
        !self.starts_with_prologue()
    }
}

/// Targets of the `br x16` at `pc` when it reads a jump table laid out right after it:
/// `cmp index, #n; b.hs; adr x16, table; ldrsw x17, [x16, index]; add; br x16`.
fn jump_table(words: &[u32], pc: usize) -> Option<Vec<usize>> {
    if words[pc] != 0xd61f_0200 || pc < 5 || words[pc - 3] != 0x1000_0090 {
        return None;
    }
    let bounds_check = words[pc - 5];
    assert_eq!(bounds_check & 0x7fc0_001f, 0x7100_001f, "bounds check: {words:x?}");
    let entries = ((bounds_check >> 10) & 0xfff) as usize;
    let table = pc + 1;
    let target = |entry: usize| (table as i32 + words[table + entry] as i32 / 4) as usize;
    Some((0..entries).map(target).collect())
}

/// The frame after running the non-branch instruction `w`.
fn step(w: u32, mut frame: Frame, pc: usize) -> Frame {
    let imm12 = ((w >> 10) & 0xfff) << (12 * ((w >> 22) & 1));
    let pair = ((((w >> 15) & 0x7f) << 25) as i32 >> 25) * 8;
    if w & 0xff80_03ff == 0xd100_03ff {
        frame.depth += imm12;
    } else if w == 0x9100_03bf {
        frame.depth = frame.record.expect("sp restored from an unset x29");
    } else if w & 0xff80_03ff == 0x9100_03ff {
        frame.depth = frame.depth.checked_sub(imm12).expect("sp above its entry value");
    } else if w & 0xffc0_03ff == 0x9100_03fd {
        assert!(frame.record.is_none());
        frame.record = Some(frame.depth - imm12);
        frame.restored = false;
    } else if w == 0xa9bf_7bfd {
        assert!(frame.restored);
        frame.depth += 16;
    } else if w == 0xa8c1_7bfd {
        assert_eq!(frame.record, Some(frame.depth));
        frame = Frame { depth: frame.depth - 16, ..NO_FRAME };
    } else if w & 0xffc0_7fff == 0xa940_7bfd {
        assert_eq!(frame.record.map(|r| r + pair as u32), Some(frame.depth));
        frame = Frame { depth: frame.depth, ..NO_FRAME };
    } else if w & 0xbbc0_03e0 == 0xa8c0_03e0 {
        frame.depth -= pair as u32;
    } else {
        let is_call = w & 0xfc00_0000 == 0x9400_0000 || w & 0xffff_fc1f == 0xd63f_0000;
        let uses_stack = w & 0x0a00_0000 == 0x0800_0000 && (w >> 5) & 31 == 31;
        let takes_address = w & 0xff80_03e0 == 0x9100_03e0;
        assert!(!is_call || frame.record.is_some(), "call at {pc} without a frame");
        assert!(!(uses_stack || takes_address) || frame.depth > 0, "{w:x} at {pc} needs a frame");
    }
    frame
}

#[test]
fn a_cold_call_frames_only_itself_before_a_tail_call() {
    let codes = handler_code(|fb, callees| {
        let [entry, cold, dispatch] = blocks(fb);
        fb.switch_to_block(entry);
        let (vm, code, x) = (fb.param(0), fb.param(1), fb.param(2));
        let flag = load_at(fb, vm, 8);
        let hot = is_nonzero(fb, flag);
        fb.branch(hot, dispatch, cold);
        fb.switch_to_block(cold);
        hook_with_local(fb, callees, x);
        fb.jump(dispatch);
        fb.switch_to_block(dispatch);
        let next = load_at(fb, code, 16);
        fb.tail_call(callees.next, &[vm, code, next], None);
    });
    for code in codes {
        assert!(code.has_frameless_path(), "{:x?}", code.words);
        assert_eq!(code.prologues(), 1);
        let call = code.calls()[0];
        assert!(code.frames[call].unwrap().record.is_some());
        let exits: Vec<usize> = (0..code.words.len())
            .filter(|&pc| code.words[pc] & 0xfc00_0000 == 0x1400_0000)
            .collect();
        assert!(exits.iter().any(|&pc| code.frames[pc] == Some(NO_FRAME)));
    }
}

#[test]
fn an_interpreter_dispatch_through_a_table_stays_frameless() {
    let codes = handler_code(|fb, callees| {
        let [entry, taken, hook, jumped, skipped, budget, dispatch, stop] = blocks(fb);
        fb.switch_to_block(entry);
        let (vm, code, pc) = (fb.param(0), fb.param(1), fb.param(2));
        let [one, two, three, mask] = [1u128, 2, 3, 0x7f].map(|c| fb.const_int(TypeId::I64, c));
        let instruction = |fb: &mut FunctionBuilder<'_>, pc| {
            let offset = fb.binop(Opcode::Shl, InstFlags::NONE, pc, three);
            let addr = fb.ptr_offset(code, offset);
            fb.load(addr, TypeId::I64, 8)
        };
        let flag = load_at(fb, vm, 8);
        let holds = is_nonzero(fb, flag);
        fb.branch(holds, taken, skipped);
        fb.switch_to_block(taken);
        let after = fb.add(pc, one);
        let jump = instruction(fb, after);
        let hooked = load_at(fb, vm, 0x3b8);
        let calls_hook = is_nonzero(fb, hooked);
        fb.branch(calls_hook, hook, jumped);
        fb.switch_to_block(hook);
        hook_with_local(fb, callees, pc);
        fb.jump(jumped);
        fb.switch_to_block(jumped);
        let landed = fb.add(jump, pc);
        fb.jump(budget);
        fb.switch_to_block(skipped);
        let fell = fb.add(pc, two);
        fb.jump(budget);
        fb.switch_to_block(budget);
        let (_, next_pc) = fb.phi(TypeId::I64, &[(jumped, landed), (skipped, fell)]);
        let left = load_at(fb, vm, 0x378);
        let left = fb.sub(left, next_pc);
        let spent = fb.const_int(TypeId::I64, 0x378);
        let spent = fb.ptr_offset(vm, spent);
        fb.store(spent, left, 8);
        let go_on = is_nonzero(fb, left);
        fb.branch(go_on, dispatch, stop);
        fb.switch_to_block(dispatch);
        let word = instruction(fb, next_pc);
        let op = fb.binop(Opcode::And, InstFlags::NONE, word, mask);
        let table = fb.addr_of_func(callees.leaf);
        let offset = fb.binop(Opcode::Shl, InstFlags::NONE, op, three);
        let entry_addr = fb.ptr_offset(table, offset);
        let target = fb.load(entry_addr, TypeId::PTR, 8);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::PreserveNone,
        );
        fb.indirect_tail_call(target, sig, &[vm, code, next_pc], None);
        fb.switch_to_block(stop);
        fb.ret(&[next_pc]);
    });
    for code in codes {
        assert!(code.has_frameless_path(), "{:x?}", code.words);
        assert_eq!(code.prologues(), 1);
        for (pc, w) in code.words.iter().enumerate() {
            if *w == RET || w & 0xffff_fc1f == 0xd61f_0000 {
                let unframed_before = code.frames[pc - 1] == Some(NO_FRAME);
                assert!(unframed_before, "the frame must be gone before {pc}: {:x?}", code.words);
            }
        }
    }
}

#[test]
fn a_region_with_a_branch_leaves_through_every_exit() {
    let codes = handler_code(|fb, callees| {
        let [entry, cold, stop, dispatch] = blocks(fb);
        fb.switch_to_block(entry);
        let (vm, code, x) = (fb.param(0), fb.param(1), fb.param(2));
        let flag = load_at(fb, vm, 8);
        let hot = is_nonzero(fb, flag);
        fb.branch(hot, dispatch, cold);
        fb.switch_to_block(cold);
        fb.call(callees.hook, &[vm], TypeId::VOID, None, None);
        let r = load_at(fb, vm, 32);
        let go_on = is_nonzero(fb, r);
        fb.branch(go_on, dispatch, stop);
        fb.switch_to_block(stop);
        fb.ret(&[r]);
        fb.switch_to_block(dispatch);
        fb.tail_call(callees.next, &[vm, code, x], None);
    });
    for code in codes {
        assert!(code.has_frameless_path(), "{:x?}", code.words);
        assert_eq!(code.prologues(), 1);
    }
}

#[test]
fn a_call_in_a_loop_builds_the_frame_once_before_the_loop() {
    let codes = handler_code(|fb, callees| {
        let [entry, preheader, body, done, dispatch] = blocks(fb);
        fb.switch_to_block(entry);
        let (vm, code, x) = (fb.param(0), fb.param(1), fb.param(2));
        let enter = is_nonzero(fb, x);
        fb.branch(enter, preheader, dispatch);
        fb.switch_to_block(preheader);
        fb.jump(body);
        fb.switch_to_block(body);
        let (phi, i) = fb.phi(TypeId::I64, &[(preheader, x)]);
        fb.call(callees.hook, &[vm], TypeId::VOID, None, None);
        let one = fb.const_int(TypeId::I64, 1);
        let next = fb.sub(i, one);
        fb.add_phi_incoming(phi, body, next);
        let more = is_nonzero(fb, next);
        fb.branch(more, body, done);
        fb.switch_to_block(done);
        fb.jump(dispatch);
        fb.switch_to_block(dispatch);
        fb.tail_call(callees.next, &[vm, code, x], None);
    });
    for code in codes {
        assert!(code.has_frameless_path(), "{:x?}", code.words);
        assert_eq!(code.prologues(), 1);
        let call = code.calls()[0];
        let back_edge = (call..code.words.len()).find(|&pc| {
            let w = code.words[pc];
            let conditional = w & 0xff00_0010 == 0x5400_0000 || w & 0x7e00_0000 == 0x3400_0000;
            conditional && w & (1 << 23) != 0
        });
        let frame = code.frames[back_edge.expect("loop")].unwrap();
        assert_eq!(Some(frame), code.frames[call], "the frame must stay up across the loop");
    }
}

/// `next_load` reads the bytecode after the cold call joined the hot path.
fn escaping_local(next_load: impl Fn(&mut FunctionBuilder<'_>) -> ValueId) -> Vec<Code> {
    handler_code(|fb, callees| {
        let [entry, cold, dispatch] = blocks(fb);
        fb.switch_to_block(entry);
        let (vm, code, x) = (fb.param(0), fb.param(1), fb.param(2));
        let flag = load_at(fb, vm, 8);
        let hot = is_nonzero(fb, flag);
        fb.branch(hot, dispatch, cold);
        fb.switch_to_block(cold);
        hook_with_local(fb, callees, x);
        fb.jump(dispatch);
        fb.switch_to_block(dispatch);
        let next = next_load(fb);
        fb.tail_call(callees.next, &[vm, code, next], None);
    })
}

#[test]
fn a_pointer_the_callee_may_have_stored_keeps_the_frame() {
    let through_memory = escaping_local(|fb| {
        let vm = fb.param(0);
        let stored = fb.load(vm, TypeId::PTR, 8);
        fb.load(stored, TypeId::I64, 8)
    });
    for code in through_memory {
        assert!(code.starts_with_prologue(), "{:x?}", code.words);
    }
    let through_argument = escaping_local(|fb| {
        let vm = fb.param(0);
        load_at(fb, vm, 24)
    });
    for code in through_argument {
        assert!(code.has_frameless_path(), "{:x?}", code.words);
    }
}

#[test]
fn every_way_back_to_an_escaped_local_keeps_the_frame() {
    type Reach = fn(&mut FunctionBuilder<'_>) -> ValueId;
    let ways: [(&str, Reach); 6] = [
        ("selected pointer", |fb| {
            let (vm, x) = (fb.param(0), fb.param(2));
            let stored = fb.load(vm, TypeId::PTR, 8);
            let pick = is_nonzero(fb, x);
            let addr = fb.select(pick, stored, vm);
            fb.load(addr, TypeId::I64, 8)
        }),
        ("loaded integer added to an argument", |fb| {
            let vm = fb.param(0);
            let distance = fb.load(vm, TypeId::I64, 8);
            let addr = fb.ptr_offset(vm, distance);
            fb.load(addr, TypeId::I64, 8)
        }),
        ("narrow load at an offset", |fb| {
            let vm = fb.param(0);
            let stored = fb.load(vm, TypeId::PTR, 8);
            let two = fb.const_int(TypeId::I64, 2);
            let addr = fb.ptr_offset(stored, two);
            let half = fb.load(addr, TypeId::I16, 2);
            fb.cast(Opcode::ZExt, half, TypeId::I64)
        }),
        ("store", |fb| {
            let (vm, x) = (fb.param(0), fb.param(2));
            let stored = fb.load(vm, TypeId::PTR, 8);
            fb.store(stored, x, 8);
            x
        }),
        ("acquire load that may wait for another thread", |fb| {
            let vm = fb.param(0);
            fb.atomic_load(vm, TypeId::I64, 8, AtomicOrder::Acquire)
        }),
        ("fence that may order another thread's access", |fb| {
            fb.fence(AtomicOrder::SeqCst, false);
            fb.param(2)
        }),
    ];
    for (way, reach) in ways {
        for code in escaping_local(reach) {
            assert!(code.starts_with_prologue(), "{way}: {:x?}", code.words);
        }
    }
}

#[test]
fn a_returned_pointer_merged_with_an_argument_keeps_the_frame() {
    let codes = handler_code(|fb, callees| {
        let [entry, cold, dispatch] = blocks(fb);
        fb.switch_to_block(entry);
        let (vm, code, x) = (fb.param(0), fb.param(1), fb.param(2));
        let hot = is_nonzero(fb, x);
        fb.branch(hot, dispatch, cold);
        fb.switch_to_block(cold);
        hook_with_local(fb, callees, x);
        let returned = fb.call(callees.leaf, &[x], TypeId::I64, None, None).unwrap();
        let returned = fb.cast(Opcode::IntToPtr, returned, TypeId::PTR);
        fb.jump(dispatch);
        fb.switch_to_block(dispatch);
        let (_, addr) = fb.phi(TypeId::PTR, &[(entry, vm), (cold, returned)]);
        let next = fb.load(addr, TypeId::I64, 8);
        fb.tail_call(callees.next, &[code, code, next], None);
    });
    for code in codes {
        assert!(code.starts_with_prologue(), "{:x?}", code.words);
    }
}

#[test]
fn a_variadic_function_saves_its_register_arguments_at_the_entry() {
    for triple in TARGETS {
        let mut mb = ModuleBuilder::new(TargetSpec::parse(triple).unwrap());
        let mut sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
        sig.variadic = true;
        let hook =
            mb.declare_extern("hook", Signature::new(vec![TypeId::PTR], vec![], CallingConv::C));
        let id = mb.declare_function_sig("log", sig);
        let mut fb = mb.build_function(id);
        let [entry, disabled, enabled] = blocks(&mut fb);
        fb.switch_to_block(entry);
        let level = fb.param(0);
        let on = is_nonzero(&mut fb, level);
        fb.branch(on, enabled, disabled);
        fb.switch_to_block(disabled);
        fb.ret(&[level]);
        fb.switch_to_block(enabled);
        let list = fb.create_slot(32, 8);
        let list = fb.addr_of_slot(list);
        fb.va_start(list);
        fb.call(hook, &[list], TypeId::VOID, None, None);
        let done = fb.const_int(TypeId::I64, 1);
        fb.ret(&[done]);
        fb.finish();
        let ctx = ModuleCtx {
            func_syms: &[SymRef(0), SymRef(1)],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 2,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: true,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let f = compile_module_with_opt(&mb.finish(), &ctx, OptLevel::Aggressive)
            .unwrap()
            .functions
            .remove(0);
        let words: Vec<u32> =
            f.bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
        let saves_x7 = words.iter().any(|w| {
            let pair = w & 0xffc0_0000 == 0xa900_0000;
            let one = w & 0xffc0_0000 == 0xf900_0000;
            (pair || one) && (w & 31 == 7 || pair && (w >> 10) & 31 == 7)
        });
        assert_eq!(saves_x7, triple.contains("linux"), "{words:x?}");
        assert_eq!(words[0] & 0xffc0_03ff, 0xd100_03ff, "{words:x?}");
    }
}

#[test]
fn a_local_read_after_the_join_keeps_the_frame() {
    let codes = handler_code(|fb, callees| {
        let [entry, cold, dispatch] = blocks(fb);
        fb.switch_to_block(entry);
        let (vm, code, x) = (fb.param(0), fb.param(1), fb.param(2));
        let slot = fb.create_slot(16, 8);
        let addr = fb.addr_of_slot(slot);
        fb.store(addr, x, 8);
        let hot = is_nonzero(fb, x);
        fb.branch(hot, dispatch, cold);
        fb.switch_to_block(cold);
        fb.call(callees.hook, &[addr], TypeId::VOID, None, None);
        fb.jump(dispatch);
        fb.switch_to_block(dispatch);
        let v = fb.load(addr, TypeId::I64, 8);
        fb.tail_call(callees.next, &[vm, code, v], None);
    });
    for code in codes {
        assert!(code.starts_with_prologue(), "{:x?}", code.words);
    }
}

#[test]
fn a_function_that_always_calls_keeps_its_entry_prologue() {
    let codes = handler_code(|fb, callees| {
        let [entry, left, right, join] = blocks(fb);
        fb.switch_to_block(entry);
        let (vm, code, x) = (fb.param(0), fb.param(1), fb.param(2));
        let cond = is_nonzero(fb, x);
        fb.branch(cond, left, right);
        for side in [left, right] {
            fb.switch_to_block(side);
            fb.call(callees.hook, &[if side == left { vm } else { code }], TypeId::VOID, None, None);
            fb.jump(join);
        }
        fb.switch_to_block(join);
        fb.tail_call(callees.next, &[vm, code, x], None);
    });
    for code in codes {
        assert!(code.starts_with_prologue(), "{:x?}", code.words);
    }
}

fn hot_call(exit_is_cold: bool) -> impl Fn(&mut FunctionBuilder<'_>, &Callees) {
    move |fb, callees| {
        let [entry, call, out] = blocks(fb);
        fb.set_block_cold(out, exit_is_cold);
        fb.switch_to_block(entry);
        let (vm, code, x) = (fb.param(0), fb.param(1), fb.param(2));
        let cond = is_nonzero(fb, x);
        fb.branch(cond, call, out);
        fb.switch_to_block(call);
        fb.call(callees.hook, &[vm], TypeId::VOID, None, None);
        fb.tail_call(callees.next, &[vm, code, x], None);
        fb.switch_to_block(out);
        fb.tail_call(callees.next, &[code, vm, x], None);
    }
}

#[test]
fn a_cold_exit_does_not_move_the_prologue() {
    for (exit_is_cold, moved) in [(false, true), (true, false)] {
        for code in handler_code(hot_call(exit_is_cold)) {
            assert_eq!(code.has_frameless_path(), moved, "{:x?}", code.words);
        }
    }
}

#[test]
fn a_cold_function_frames_only_the_path_that_calls() {
    for (exit_is_cold, moved) in [(false, true), (true, false)] {
        for triple in TARGETS {
            let build = hot_call(exit_is_cold);
            let f = compile_handler_as(
                true, triple, OptLevel::Aggressive, CallingConv::PreserveNone, build,
            );
            let code = Code::check(&f);
            assert_eq!(code.has_frameless_path(), moved, "{:x?}", code.words);
            assert_eq!(code.prologues(), 1);
        }
    }
}

#[test]
fn a_cold_function_that_always_calls_keeps_its_entry_prologue() {
    let f = compile_handler_as(
        true, TARGETS[0], OptLevel::Aggressive, CallingConv::PreserveNone, |fb, callees| {
            let [entry] = blocks(fb);
            fb.switch_to_block(entry);
            let (vm, code, x) = (fb.param(0), fb.param(1), fb.param(2));
            fb.call(callees.hook, &[vm], TypeId::VOID, None, None);
            fb.tail_call(callees.next, &[vm, code, x], None);
        },
    );
    assert!(Code::check(&f).starts_with_prologue());
}

#[test]
fn only_the_highest_optimisation_level_moves_the_prologue() {
    for (opt, moved) in [(OptLevel::Default, false), (OptLevel::Aggressive, true)] {
        let f = compile_handler(TARGETS[0], opt, CallingConv::PreserveNone, hot_call(false));
        assert_eq!(Code::check(&f).has_frameless_path(), moved);
    }
}

#[test]
fn a_value_saved_across_the_call_keeps_the_entry_prologue() {
    let f = compile_handler(TARGETS[0], OptLevel::Aggressive, CallingConv::C, |fb, callees| {
        let [entry, cold, join] = blocks(fb);
        fb.switch_to_block(entry);
        let (vm, x) = (fb.param(0), fb.param(2));
        let cond = is_nonzero(fb, x);
        fb.branch(cond, join, cold);
        fb.switch_to_block(cold);
        fb.call(callees.hook, &[vm], TypeId::VOID, None, None);
        fb.jump(join);
        fb.switch_to_block(join);
        fb.ret(&[x]);
    });
    let first = u32::from_le_bytes(f.bytes[..4].try_into().unwrap());
    assert_eq!(first & 0xffc0_03ff, 0xd100_03ff);
}

/// Xorshift, so that failures reproduce.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

fn random_handler(rng: &mut Rng, fb: &mut FunctionBuilder<'_>, callees: &Callees) {
    let n = 4 + rng.below(9);
    let all: Vec<BlockId> = (0..n).map(|_| fb.create_block()).collect();
    fb.switch_to_block(all[0]);
    let (vm, code, x) = (fb.param(0), fb.param(1), fb.param(2));
    let sizes = [8, 32, 480, 496, 512, 1040, 4032];
    let slot = fb.create_slot(sizes[rng.below(sizes.len())], 8);
    let live = load_at(fb, vm, 8);
    for (b, &block) in all.iter().enumerate() {
        fb.switch_to_block(block);
        fb.set_block_cold(block, b != 0 && rng.below(4) == 0);
        let mut v = if rng.below(2) == 0 { x } else { live };
        for _ in 0..rng.below(3) {
            match rng.below(if b == 0 { 2 } else { 8 }) {
                0 => v = load_at(fb, vm, 16),
                1 => v = fb.add(v, live),
                2 => {
                    let stored = fb.load(code, TypeId::PTR, 8);
                    v = fb.load(stored, TypeId::I64, 8);
                }
                3 => {
                    fb.call(callees.hook, &[vm], TypeId::VOID, None, None);
                }
                4 => v = fb.call(callees.leaf, &[v], TypeId::I64, None, None).unwrap(),
                5 => hook_with_local(fb, callees, v),
                6 => {
                    let addr = fb.addr_of_slot(slot);
                    fb.store(addr, v, 8);
                }
                _ => {
                    let addr = fb.addr_of_slot(slot);
                    v = fb.load(addr, TypeId::I64, 8);
                }
            }
        }
        let target = |rng: &mut Rng| {
            let forward = b + 1 < n && rng.below(6) != 0;
            all[if forward { b + 1 + rng.below(n - b - 1) } else { 1 + rng.below(n - 1) }]
        };
        match rng.below(if b == 0 { 6 } else { 10 }) {
            0..=4 => {
                let (then, other) = (target(rng), target(rng));
                let cond = is_nonzero(fb, v);
                fb.branch(cond, then, other);
            }
            5 => {
                let to = target(rng);
                fb.jump(to);
            }
            6 => {
                fb.ret(&[v]);
            }
            7 => {
                fb.tail_call(callees.next, &[vm, code, v], None);
            }
            8 => {
                let cases = (0..3 + rng.below(6)).map(|case| (case as u128, target(rng))).collect();
                let default = target(rng);
                fb.switch(v, default, cases);
            }
            _ => {
                fb.unreachable();
            }
        }
    }
}

#[test]
fn random_control_flow_keeps_the_stack_and_the_unwind_table_right() {
    let mut early_teardowns = 0;
    let mut moved = 0;
    for seed in 1..=3000u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let cc = if seed % 4 < 3 { CallingConv::PreserveNone } else { CallingConv::C };
        let f = compile_handler(
            TARGETS[seed as usize % 2],
            OptLevel::Aggressive,
            cc,
            |fb, callees| random_handler(&mut rng, fb, callees),
        );
        let code = Code::check(&f);
        if code.prologues() == 1 && code.has_frameless_path() {
            moved += 1;
            let restores = code.words.iter().filter(|&&w| {
                w == 0xa8c1_7bfd || w & 0xffc0_7fff == 0xa940_7bfd
            });
            let framed_exits = (0..code.words.len()).any(|pc| {
                code.frames[pc] == Some(NO_FRAME)
                    && pc > 0
                    && code.frames[pc - 1].is_some_and(|f| f.depth > 0)
                    && code.words[pc] != RET
                    && code.words[pc] & 0xfc00_0000 != 0x1400_0000
            });
            early_teardowns += usize::from(restores.count() > 0 && framed_exits);
        }
    }
    assert!(moved > 100, "only {moved} functions were shrink-wrapped");
    assert!(early_teardowns > 20, "only {early_teardowns} functions left the region early");
}
