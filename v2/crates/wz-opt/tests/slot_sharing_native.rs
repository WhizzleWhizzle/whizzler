//! Runs random well-defined uses of stack slots through the interpreter and natively, before and
//! after slots share space.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "../../wz-arm64/tests/common/mod.rs"]
mod common;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use wz_ir::{
    BlockId, CallingConv, DataId, DataSection, EhClause, FuncId, FunctionBuilder, ICmpPred,
    InstFlags, InterpConfig, InterpStatus, InterpValue, Interpreter, Linkage, Module,
    ModuleBuilder, Opcode, ParamAttrs, ParamKind, Signature, SlotId, TargetSpec, TypeId, ValueId,
    verify_module,
};
use wz_opt::passes::{InlinePass, StackColoringPass};
use wz_opt::{OptLevel, OptPipeline, OptPipelineConfig};

const INPUTS: [i64; 4] = [0, 1, 77, -5];
const PROGRAMS: u64 = 150;

struct Random(u64);

impl Random {
    fn below(&mut self, bound: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as usize % bound
    }

    fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }
}

/// The functions every program calls. `keep`, `peek` and `poke` reach a slot through memory only.
/// `by_value` restores its copy, as the interpreter passes the original.
#[derive(Clone, Copy)]
struct Helpers {
    log: DataId,
    keep: FuncId,
    peek: FuncId,
    poke: FuncId,
    mix: FuncId,
    fill: FuncId,
    by_value: FuncId,
    scoped: FuncId,
    personality: FuncId,
}

/// What is known about every slot on all paths to a point of the program.
#[derive(Clone)]
struct Known {
    live: Vec<bool>,
    written: Vec<u8>,
    holds: Vec<Option<usize>>,
    kept: [Option<usize>; 2],
}

impl Known {
    fn forget(&mut self, slot: usize) {
        self.written[slot] = 0;
        self.holds[slot] = None;
    }

    /// Begins or ends a lifetime, after which addresses stored before name no slot any more.
    fn renew(&mut self, slot: usize, live: bool) {
        self.live[slot] = live;
        self.forget(slot);
        for place in self.holds.iter_mut().chain(&mut self.kept) {
            *place = place.filter(|&held| held != slot);
        }
    }

    fn join(&mut self, other: &Self) {
        for n in 0..self.live.len() {
            self.live[n] &= other.live[n];
            self.written[n] &= other.written[n];
            if self.holds[n] != other.holds[n] {
                self.holds[n] = None;
            }
        }
        for (kept, other) in self.kept.iter_mut().zip(other.kept) {
            if *kept != other {
                *kept = None;
            }
        }
    }

    fn reads(&self, slot: usize, word: usize) -> bool {
        self.live[slot] && self.written[slot] >> word & 1 == 1
    }
}

fn offset(fb: &mut FunctionBuilder<'_>, base: ValueId, word: usize) -> ValueId {
    let bytes = fb.const_int(TypeId::I64, 8 * word as u128);
    fb.ptr_offset(base, bytes)
}

fn note(fb: &mut FunctionBuilder<'_>, log: DataId, value: ValueId) {
    let log = fb.addr_of_data(log);
    let prime = fb.const_int(TypeId::I64, 31);
    let old = fb.load(log, TypeId::I64, 8);
    let scaled = fb.mul(old, prime);
    let new = fb.add(scaled, value);
    fb.store(log, new, 8);
}

/// Whether a bit of the log chosen by `random` is clear.
fn coin(fb: &mut FunctionBuilder<'_>, random: &mut Random, log: DataId) -> ValueId {
    let log = fb.addr_of_data(log);
    let seen = fb.load(log, TypeId::I64, 8);
    let factor = fb.const_int(TypeId::I64, 0x9e37_79b9_7f4a_7c15);
    let mixed = fb.mul(seen, factor);
    let mask = fb.const_int(TypeId::I64, 1 << (40 + random.below(20)));
    let bit = fb.binop(Opcode::And, InstFlags::NONE, mixed, mask);
    let zero = fb.const_int(TypeId::I64, 0);
    fb.icmp(ICmpPred::Eq, bit, zero)
}

fn landing(fb: &mut FunctionBuilder<'_>, personality: FuncId, catches: bool) -> ValueId {
    let pair = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
    let clauses = if catches { vec![EhClause::CatchAll] } else { Vec::new() };
    let (_, pad) = fb.landingpad(pair, personality, !catches, clauses);
    fb.extract_result(pad, 0)
}

fn helpers(mb: &mut ModuleBuilder, random: &mut Random) -> Helpers {
    let log = mb.add_data("log", 8, DataSection::Data, vec![0; 8]);
    let kept = mb.add_data("kept", 8, DataSection::Data, vec![0; 24]);
    for data in &mut mb.module_mut().data_objects {
        data.linkage = Linkage::Internal;
    }
    let signature = |params: &[TypeId]| Signature::new(params.to_vec(), vec![], CallingConv::Rust);
    let throw = mb.declare_extern(
        "__wz_throw",
        Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
    );
    let personality = mb.declare_extern(
        "__gxx_personality_v0",
        Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
    );
    let mut declare = |name: &str, params: &[TypeId], kind: Option<ParamKind>| {
        let mut sig = signature(params);
        if let Some(kind) = kind {
            sig.param_attrs = vec![ParamAttrs::default(); params.len()];
            sig.param_attrs[0].kind = kind;
        }
        let id = mb.declare_function_sig(name, sig);
        let meta = &mut mb.module_mut().defined_func_mut(id).unwrap().meta;
        meta.linkage = Linkage::Internal;
        meta.no_inline = random.one_in(2);
        meta.inline_hint = !meta.no_inline;
        id
    };
    let (ptr, int) = (TypeId::PTR, TypeId::I64);
    let keep = declare("keep", &[ptr, int], None);
    let peek = declare("peek", &[int], None);
    let poke = declare("poke", &[int, int], None);
    let mix = declare("mix", &[ptr], None);
    let fill = declare("fill", &[ptr, int], Some(ParamKind::SRet));
    let by_value = declare("by_value", &[ptr], Some(ParamKind::ByVal { size: 16, align: 8 }));
    let raise = declare("raise", &[int], None);
    let scoped = declare("scoped", &[ptr, int], None);

    let mut define = |id: FuncId, body: &mut dyn FnMut(&mut FunctionBuilder<'_>)| {
        let mut fb = mb.build_function(id);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        body(&mut fb);
        fb.finish();
    };
    let kept_at = |fb: &mut FunctionBuilder<'_>, index: ValueId| {
        let eight = fb.const_int(int, 8);
        let bytes = fb.mul(index, eight);
        let base = fb.addr_of_data(kept);
        fb.ptr_offset(base, bytes)
    };
    define(keep, &mut |fb| {
        let at = kept_at(fb, fb.param(1));
        fb.store(at, fb.param(0), 8);
        fb.ret(&[]);
    });
    define(peek, &mut |fb| {
        let at = kept_at(fb, fb.param(0));
        let ptr = fb.load(at, ptr, 8);
        let seen = fb.load(ptr, int, 8);
        note(fb, log, seen);
        fb.ret(&[]);
    });
    define(poke, &mut |fb| {
        let at = kept_at(fb, fb.param(0));
        let ptr = fb.load(at, ptr, 8);
        fb.store(ptr, fb.param(1), 8);
        fb.ret(&[]);
    });
    define(mix, &mut |fb| {
        let seen = fb.load(fb.param(0), int, 8);
        note(fb, log, seen);
        fb.ret(&[]);
    });
    define(fill, &mut |fb| {
        let one = fb.const_int(int, 1);
        let next = fb.add(fb.param(1), one);
        fb.store(fb.param(0), fb.param(1), 8);
        let tail = offset(fb, fb.param(0), 1);
        fb.store(tail, next, 8);
        fb.ret(&[]);
    });
    define(by_value, &mut |fb| {
        let own = fb.param(0);
        let tail = offset(fb, own, 1);
        let [first, second] = [own, tail].map(|at| fb.load(at, int, 8));
        let sum = fb.add(first, second);
        fb.store(own, sum, 8);
        fb.call(mix, &[own], TypeId::VOID, None, None);
        fb.store(own, first, 8);
        fb.ret(&[]);
    });
    define(raise, &mut |fb| {
        let [throws, stays] = std::array::from_fn(|_| fb.create_block());
        let is_thrown = coin(fb, random, log);
        fb.branch(is_thrown, throws, stays);
        fb.switch_to_block(throws);
        let null = fb.const_zero(ptr);
        fb.call(throw, &[null], TypeId::VOID, None, None);
        fb.unreachable();
        fb.switch_to_block(stays);
        note(fb, log, fb.param(0));
        fb.ret(&[]);
    });
    define(scoped, &mut |fb| {
        let [after, cleanup] = std::array::from_fn(|_| fb.create_block());
        let [first, second] = std::array::from_fn(|_| fb.create_slot(16, 8));
        let [first_ptr, second_ptr] = [first, second].map(|slot| fb.addr_of_slot(slot));
        let two = fb.const_int(int, 2);
        fb.store(first_ptr, fb.param(1), 8);
        fb.call(keep, &[first_ptr, two], TypeId::VOID, None, None);
        fb.store(fb.param(0), fb.param(1), 8);
        fb.invoke(raise, &[two], TypeId::VOID, after, cleanup, None, None);
        fb.switch_to_block(cleanup);
        let exception = landing(fb, personality, false);
        fb.call(peek, &[two], TypeId::VOID, None, None);
        fb.resume(exception);
        fb.switch_to_block(after);
        fb.call(peek, &[two], TypeId::VOID, None, None);
        fb.lifetime_start(second);
        fb.store(second_ptr, two, 8);
        fb.call(keep, &[second_ptr, two], TypeId::VOID, None, None);
        fb.call(peek, &[two], TypeId::VOID, None, None);
        fb.lifetime_end(second);
        fb.ret(&[]);
    });
    Helpers { log, keep, peek, poke, mix, fill, by_value, scoped, personality }
}

struct Program<'a, 'b> {
    fb: &'a mut FunctionBuilder<'b>,
    random: &'a mut Random,
    helpers: Helpers,
    slots: Vec<SlotId>,
    words: Vec<usize>,
    is_marked: Vec<bool>,
    early: Vec<Option<ValueId>>,
    known: Known,
    breaks: Vec<(BlockId, Vec<Known>)>,
    exit: BlockId,
    left: usize,
}

impl Program<'_, '_> {
    fn ptr(&mut self, slot: usize) -> ValueId {
        self.early[slot].unwrap_or_else(|| self.fb.addr_of_slot(self.slots[slot]))
    }

    fn number(&mut self) -> ValueId {
        let value = self.random.below(1000) as u128;
        self.fb.const_int(TypeId::I64, value)
    }

    fn note(&mut self, value: ValueId) {
        note(self.fb, self.helpers.log, value);
    }

    fn call(&mut self, callee: FuncId, args: &[ValueId]) {
        self.fb.call(callee, args, TypeId::VOID, None, None);
    }

    fn coin(&mut self) -> ValueId {
        coin(self.fb, self.random, self.helpers.log)
    }

    fn start(&mut self, slot: usize) {
        self.fb.lifetime_start(self.slots[slot]);
        self.known.renew(slot, true);
    }

    fn write(&mut self, slot: usize, word: usize) {
        let base = self.ptr(slot);
        let at = offset(self.fb, base, word);
        let value = self.number();
        self.fb.store(at, value, 8);
        self.wrote(slot, 1 << word);
    }

    fn wrote(&mut self, slot: usize, words: u8) {
        self.known.written[slot] |= words;
        if words & 1 == 1 {
            self.known.holds[slot] = None;
        }
    }

    fn keep(&mut self, slot: usize, place: usize) {
        let ptr = self.ptr(slot);
        let index = self.fb.const_int(TypeId::I64, place as u128);
        self.call(self.helpers.keep, &[ptr, index]);
        self.known.kept[place] = Some(slot);
    }

    fn block(&mut self, depth: usize) {
        for _ in 0..1 + self.random.below(7) {
            if self.left == 0 {
                return;
            }
            self.left -= 1;
            self.statement(depth);
        }
    }

    fn statement(&mut self, depth: usize) {
        let n = self.random.below(self.slots.len());
        let m = self.random.below(self.slots.len());
        let word = self.random.below(self.words[n]);
        let place = self.random.below(2);
        if !self.known.live[n] {
            self.start(n);
            return self.write(n, word);
        }
        match self.random.below(24) {
            0 if self.is_marked[n] => self.start(n),
            1 | 2 if self.is_marked[n] => {
                self.fb.lifetime_end(self.slots[n]);
                self.known.renew(n, false);
            }
            3 | 4 => self.write(n, word),
            5 | 6 if self.known.reads(n, word) => {
                let base = self.ptr(n);
                let at = offset(self.fb, base, word);
                let seen = self.fb.load(at, TypeId::I64, 8);
                self.note(seen);
            }
            7 | 8 => self.keep(n, place),
            9 | 10 => {
                if self.known.kept[place].is_some_and(|slot| self.known.reads(slot, 0)) {
                    let index = self.fb.const_int(TypeId::I64, place as u128);
                    self.call(self.helpers.peek, &[index]);
                }
            }
            11 => {
                if let Some(slot) = self.known.kept[place].filter(|&slot| self.known.live[slot]) {
                    let index = self.fb.const_int(TypeId::I64, place as u128);
                    let value = self.number();
                    self.call(self.helpers.poke, &[index, value]);
                    self.wrote(slot, 1);
                }
            }
            12 => {
                let (holder, held) = (self.ptr(n), self.ptr(m));
                self.fb.store(holder, held, 8);
                self.known.written[n] &= !1;
                self.known.holds[n] = Some(m);
            }
            13 | 14 => self.follow(n),
            15 => self.copy(n, m),
            16 if self.words[n] > 1 => {
                let (ptr, value) = (self.ptr(n), self.number());
                self.call(self.helpers.fill, &[ptr, value]);
                self.wrote(n, 3);
            }
            17 if self.known.reads(n, 0) && self.known.reads(n, 1) => {
                let ptr = self.ptr(n);
                self.call(self.helpers.by_value, &[ptr]);
            }
            18 => self.invoke_scoped(n, depth),
            19 if self.known.reads(n, 0) && self.known.reads(m, 0) => self.either(n, m),
            20 if self.known.live[m] && self.random.one_in(4) => {
                let (left, right) = (self.ptr(n), self.ptr(m));
                let is_same = self.fb.icmp(ICmpPred::Eq, left, right);
                let is_same = self.fb.cast(Opcode::ZExt, is_same, TypeId::I64);
                self.note(is_same);
            }
            21 if depth > 0 => self.branch(depth - 1),
            22 if depth > 0 => self.repeat(depth - 1),
            23 => self.leave(),
            _ => {
                if self.known.reads(n, 0) {
                    let ptr = self.ptr(n);
                    self.call(self.helpers.mix, &[ptr]);
                }
            }
        }
    }

    fn follow(&mut self, holder: usize) {
        let Some(held) = self.known.holds[holder].filter(|&slot| self.known.live[slot]) else {
            return;
        };
        let ptr = self.ptr(holder);
        let ptr = self.fb.load(ptr, TypeId::PTR, 8);
        let last = self.words[held] - 1;
        if self.random.one_in(3) {
            let value = self.number();
            self.fb.store(ptr, value, 8);
            self.wrote(held, 1);
        } else if self.known.reads(held, 0) && self.random.one_in(2) {
            self.call(self.helpers.mix, &[ptr]);
        } else if self.known.reads(held, 0) {
            let seen = self.fb.load(ptr, TypeId::I64, 8);
            self.note(seen);
        } else if self.known.reads(held, last) {
            let tail = offset(self.fb, ptr, last);
            let seen = self.fb.load(tail, TypeId::I64, 8);
            self.note(seen);
        }
    }

    fn copy(&mut self, from: usize, to: usize) {
        let words = self.words[from].min(self.words[to]);
        let mask = (1u8 << words) - 1;
        let holds = u8::from(self.known.holds[from].is_some());
        let is_known = (self.known.written[from] | holds) & mask == mask;
        if from == to || !self.known.live[to] || !is_known {
            return;
        }
        let (dst, src) = (self.ptr(to), self.ptr(from));
        let len = self.fb.const_int(TypeId::I64, 8 * words as u128);
        self.fb.memcpy(dst, src, len, 8, false);
        self.known.written[to] = self.known.written[to] & !mask | self.known.written[from] & mask;
        self.known.holds[to] = self.known.holds[from];
    }

    fn either(&mut self, n: usize, m: usize) {
        let cond = self.coin();
        let pick = if self.random.one_in(2) {
            let (left, right) = (self.ptr(n), self.ptr(m));
            self.fb.select(cond, left, right)
        } else {
            let [then, other, join] = std::array::from_fn(|_| self.fb.create_block());
            self.fb.branch(cond, then, other);
            self.fb.switch_to_block(then);
            let left = self.ptr(n);
            self.fb.jump(join);
            self.fb.switch_to_block(other);
            let right = self.ptr(m);
            self.fb.jump(join);
            self.fb.switch_to_block(join);
            self.fb.phi(TypeId::PTR, &[(then, left), (other, right)]).1
        };
        let seen = self.fb.load(pick, TypeId::I64, 8);
        self.note(seen);
    }

    fn invoke_scoped(&mut self, slot: usize, depth: usize) {
        let [normal, unwind, join] = std::array::from_fn(|_| self.fb.create_block());
        let (ptr, value) = (self.ptr(slot), self.number());
        let args = [ptr, value];
        self.fb.invoke(self.helpers.scoped, &args, TypeId::VOID, normal, unwind, None, None);
        self.wrote(slot, 1);
        let known = self.known.clone();
        self.fb.switch_to_block(unwind);
        landing(self.fb, self.helpers.personality, true);
        if self.known.reads(slot, 0) {
            self.call(self.helpers.mix, &[ptr]);
        }
        self.block(depth.saturating_sub(1));
        self.fb.jump(join);
        let unwound = std::mem::replace(&mut self.known, known);
        self.fb.switch_to_block(normal);
        if self.random.one_in(2) {
            self.block(depth.saturating_sub(1));
        }
        self.fb.jump(join);
        self.known.join(&unwound);
        self.fb.switch_to_block(join);
    }

    fn branch(&mut self, depth: usize) {
        let [then, other, join] = std::array::from_fn(|_| self.fb.create_block());
        let cond = self.coin();
        self.fb.branch(cond, then, other);
        let known = self.known.clone();
        self.fb.switch_to_block(then);
        self.block(depth);
        self.fb.jump(join);
        let first = std::mem::replace(&mut self.known, known);
        self.fb.switch_to_block(other);
        self.block(depth);
        self.fb.jump(join);
        self.known.join(&first);
        self.fb.switch_to_block(join);
    }

    fn repeat(&mut self, depth: usize) {
        let [head, exit] = std::array::from_fn(|_| self.fb.create_block());
        let counter = self.fb.create_slot(8, 8);
        let rounds = self.fb.const_int(TypeId::I64, 1 + self.random.below(3) as u128);
        let counter_ptr = self.fb.addr_of_slot(counter);
        self.fb.store(counter_ptr, rounds, 8);
        for slot in 0..self.slots.len() {
            self.known.holds[slot] = None;
            if self.random.one_in(2) {
                self.known.renew(slot, !self.is_marked[slot]);
            }
        }
        let at_head = self.known.clone();
        self.breaks.push((exit, Vec::new()));
        self.fb.jump(head);
        self.fb.switch_to_block(head);
        self.block(depth);
        self.restore(&at_head);
        let one = self.fb.const_int(TypeId::I64, 1);
        let zero = self.fb.const_int(TypeId::I64, 0);
        let old = self.fb.load(counter_ptr, TypeId::I64, 8);
        let new = self.fb.sub(old, one);
        self.fb.store(counter_ptr, new, 8);
        let is_done = self.fb.icmp(ICmpPred::Eq, new, zero);
        self.fb.branch(is_done, exit, head);
        for known in self.breaks.pop().unwrap().1 {
            self.known.join(&known);
        }
        self.fb.switch_to_block(exit);
    }

    /// Brings every slot back to what the head of a loop relies on.
    fn restore(&mut self, wanted: &Known) {
        for slot in 0..self.slots.len() {
            if wanted.live[slot] && !self.known.live[slot] {
                self.start(slot);
            }
            for word in 0..self.words[slot] {
                let is_wanted = wanted.written[slot] >> word & 1 == 1;
                if is_wanted && !self.known.reads(slot, word) {
                    self.write(slot, word);
                }
            }
        }
        for place in 0..wanted.kept.len() {
            if let Some(slot) = wanted.kept[place].filter(|_| wanted.kept != self.known.kept) {
                self.keep(slot, place);
            }
        }
    }

    /// Leaves the innermost loop, or the function outside of one, on some runs.
    fn leave(&mut self) {
        let cond = self.coin();
        let next = self.fb.create_block();
        let target = match self.breaks.last_mut() {
            Some((exit, states)) if self.random.one_in(2) => {
                states.push(self.known.clone());
                *exit
            }
            _ => self.exit,
        };
        self.fb.branch(cond, target, next);
        self.fb.switch_to_block(next);
    }
}

fn program(seed: u64) -> (Module, FuncId, String) {
    let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let helpers = helpers(&mut mb, &mut random);
    let name = format!("slots_{seed}");
    let types = || vec![TypeId::I64];
    let entry = mb.declare_function(&name, types(), types(), CallingConv::Aapcs64);
    let mut fb = mb.build_function(entry);
    let [first, exit] = std::array::from_fn(|_| fb.create_block());
    fb.switch_to_block(first);
    let log = fb.addr_of_data(helpers.log);
    let input = fb.param(0);
    fb.store(log, input, 8);
    let count = 3 + random.below(6);
    let words: Vec<_> = (0..count).map(|_| 1 + random.below(4)).collect();
    let slots: Vec<_> = words.iter().map(|&words| fb.create_slot(8 * words as u32, 8)).collect();
    let is_marked: Vec<_> = slots.iter().map(|_| !random.one_in(3)).collect();
    let early = slots.iter().map(|&s| random.one_in(2).then(|| fb.addr_of_slot(s))).collect();
    let known = Known {
        live: is_marked.iter().map(|marked| !marked).collect(),
        written: vec![0; count],
        holds: vec![None; count],
        kept: [None; 2],
    };
    let mut program = Program {
        fb: &mut fb,
        random: &mut random,
        helpers,
        slots,
        words,
        is_marked,
        early,
        known,
        breaks: Vec::new(),
        exit,
        left: [15, 40, 120][seed as usize % 3],
    };
    while program.left > 0 {
        program.block(3);
    }
    fb.jump(exit);
    fb.switch_to_block(exit);
    let log = fb.addr_of_data(helpers.log);
    let result = fb.load(log, TypeId::I64, 8);
    fb.ret(&[result]);
    fb.finish();
    let module = mb.finish();
    verify_module(&module).unwrap_or_else(|error| panic!("seed {seed}: {error:?}"));
    (module, entry, name)
}

fn interpret(module: &Module, name: &str, input: i64) -> Result<i64, String> {
    let entry = module.functions.iter().find(|func| func.name == name).unwrap().id;
    let run = Interpreter::new(module, InterpConfig::default())
        .run(entry, &[InterpValue::i64(input)])
        .map_err(|error| error.to_string())?;
    match run.status {
        InterpStatus::Returned(values) => values[0].as_i64().ok_or("no number".to_owned()),
        status => Err(format!("{status:?}")),
    }
}

fn optimized(module: &Module, fill: impl FnOnce(OptPipelineConfig) -> OptPipeline) -> Module {
    let mut config = OptPipelineConfig::for_level(OptLevel::Aggressive, module.target);
    config.verify_each = true;
    let mut after = module.clone();
    fill(config).run_module(&mut after, None).unwrap();
    verify_module(&after).unwrap();
    after
}

fn variants(module: &Module) -> [Module; 3] {
    [
        optimized(module, |config| {
            let mut pipe = OptPipeline::empty(config);
            pipe.add_function_pass(StackColoringPass);
            pipe
        }),
        optimized(module, |config| {
            let mut pipe = OptPipeline::empty(config);
            pipe.add_module_pass(InlinePass);
            pipe.add_function_pass(StackColoringPass);
            pipe
        }),
        optimized(module, |_| OptPipeline::for_level(OptLevel::Aggressive, module.target)),
    ]
}

fn run_natively(dir: &Path, objects: &[PathBuf], source: &str) -> String {
    let (main, exe) = (dir.join("main.cc"), dir.join("prog"));
    std::fs::write(&main, source).unwrap();
    let built = Command::new("c++")
        .env("SDKROOT", common::sdkroot())
        .arg("-o")
        .args([&exe, &main])
        .args(objects)
        .output()
        .unwrap();
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    let run = Command::new(&exe).output().unwrap();
    assert!(run.status.success(), "{:?} {}", run.status, String::from_utf8_lossy(&run.stderr));
    String::from_utf8(run.stdout).unwrap()
}

#[test]
fn shared_slots_keep_every_result() {
    let dir = common::scratch_dir("slot-sharing");
    let mut objects = Vec::new();
    let mut source = String::from(
        "#include <stdio.h>\nextern \"C\" void __wz_throw(void *) { throw 1; }\n",
    );
    let (mut calls, mut expected) = (String::new(), String::new());
    let mut merged = 0;
    for seed in 1..=PROGRAMS {
        let (module, entry, name) = program(seed);
        let results = INPUTS.map(|input| {
            interpret(&module, &name, input).unwrap_or_else(|error| panic!("{name}: {error}"))
        });
        let slots = module.defined_func(entry).unwrap().slots.len();
        for (kind, mut after) in variants(&module).into_iter().enumerate() {
            for (input, result) in INPUTS.into_iter().zip(results) {
                assert_eq!(interpret(&after, &name, input), Ok(result), "{name} {kind} {input}");
                writeln!(expected, "{name} {kind} {input} {result}").unwrap();
                writeln!(
                    calls,
                    "printf(\"{name} {kind} {input} %lld\\n\", {name}_{kind}({input}));"
                )
                .unwrap();
            }
            let func = after.functions.iter_mut().find(|func| func.name == name).unwrap();
            merged += u64::from(kind == 0 && func.slots.len() < slots);
            func.name = format!("{name}_{kind}");
            writeln!(source, "extern \"C\" long long {name}_{kind}(long long);").unwrap();
            let object = dir.join(format!("{name}_{kind}.o"));
            std::fs::write(&object, common::object_bytes(&after).unwrap()).unwrap();
            objects.push(object);
        }
    }
    writeln!(source, "int main() {{\n{calls}return 0;\n}}").unwrap();
    let out = run_natively(&dir, &objects, &source);
    for (got, want) in out.lines().zip(expected.lines()) {
        assert_eq!(got, want);
    }
    assert_eq!(out.lines().count(), expected.lines().count());
    assert!(merged * 2 > PROGRAMS, "slots merged in {merged} programs");
    let _ = std::fs::remove_dir_all(&dir);
}
