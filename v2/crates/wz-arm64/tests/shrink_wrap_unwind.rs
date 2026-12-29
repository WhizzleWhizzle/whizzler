//! Runs a function whose frame exists only around a cold call and unwinds through it with
//! the system unwinder.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use std::fmt::Write;

use wz_ir::{BlockId, FuncId, FunctionBuilder, ICmpPred, ModuleBuilder, Signature, TypeId, ValueId};
use wz_target::{CallingConv, OptLevel, TargetSpec};

const HARNESS: &str = r#"
#include <stdio.h>
#include <string.h>
#include <dlfcn.h>
#include <unwind.h>

long enter(long *vm, long *code, long x);

static int saw_main;
static int depth;
static long hooked;

static _Unwind_Reason_Code visit(struct _Unwind_Context *context, void *unused) {
    Dl_info info;
    (void)unused;
    depth++;
    if (dladdr((void *)(_Unwind_GetIP(context) - 1), &info) && info.dli_sname &&
        strcmp(info.dli_sname, "main") == 0) {
        saw_main = 1;
    }
    return _URC_NO_REASON;
}

void hook(long *local) {
    char noise[512];
    memset(noise, 0x5a, sizeof noise);
    hooked += *local + (noise[17] == 0x5a ? 0 : 1);
    _Unwind_Backtrace(visit, 0);
}

int main(void) {
    long vm[4] = {0, 1, 0, 0};
    long code[4] = {5, 6, 7, 8};
    long hot = enter(vm, code, 100);
    long before = hooked;
    vm[1] = 0;
    long cold = enter(vm, code, 200);
    printf("%ld %ld %ld %ld %d %d", hot, before, cold, hooked, saw_main, depth >= 4);
    return 0;
}
"#;

#[test]
fn a_frame_around_one_cold_call_returns_and_unwinds() {
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let params = vec![TypeId::PTR, TypeId::PTR, TypeId::I64];
    let returns = vec![TypeId::I64];
    let hook =
        mb.declare_extern("hook", Signature::new(vec![TypeId::PTR], vec![], CallingConv::C));
    let none = CallingConv::PreserveNone;
    let next = mb.declare_function("next", params.clone(), returns.clone(), none);
    let handler = mb.declare_function("handler", params.clone(), returns.clone(), none);
    let enter = mb.declare_function("enter", params, returns, CallingConv::C);
    {
        let mut fb = mb.build_function(next);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let (code, x) = (fb.param(1), fb.param(2));
        let word = fb.load(code, TypeId::I64, 8);
        let sum = fb.add(word, x);
        fb.ret(&[sum]);
        fb.finish();
    }
    {
        let mut fb = mb.build_function(handler);
        let [entry, cold, dispatch] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let (vm, code, x) = (fb.param(0), fb.param(1), fb.param(2));
        let eight = fb.const_int(TypeId::I64, 8);
        let flag = fb.ptr_offset(vm, eight);
        let flag = fb.load(flag, TypeId::I64, 8);
        let zero = fb.const_int(TypeId::I64, 0);
        let hot = fb.icmp(ICmpPred::Ne, flag, zero);
        fb.branch(hot, dispatch, cold);
        fb.switch_to_block(cold);
        let slot = fb.create_slot(48, 8);
        let local = fb.addr_of_slot(slot);
        fb.store(local, x, 8);
        fb.call(hook, &[local], TypeId::VOID, None, None);
        fb.jump(dispatch);
        fb.switch_to_block(dispatch);
        let next_code = fb.ptr_offset(code, eight);
        fb.tail_call(next, &[vm, next_code, x], None);
        fb.finish();
    }
    {
        let mut fb = mb.build_function(enter);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let args = [fb.param(0), fb.param(1), fb.param(2)];
        let r = fb.call(handler, &args, TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
    }

    let object = common::object_bytes_with_opt(&mb.finish(), OptLevel::Aggressive).unwrap();
    let dir = common::scratch_dir("shrink-wrap");
    let path = dir.join("handler.o");
    std::fs::write(&path, object).unwrap();
    let (status, stdout, stderr) = common::link_and_run(&dir, &[path], HARNESS);
    assert_eq!((status, stdout.as_str()), (0, "106 0 206 200 1 1"), "{stderr}");
    let _ = std::fs::remove_dir_all(dir);
}

const HANDLERS: usize = 400;

const TRACE_HARNESS: &str = r#"
#include <stdio.h>
#include <string.h>

typedef long entry_fn(long *vm, long *code, long x);
#define HANDLER(n) entry_fn enter##n;
#include "handlers.inc"
#undef HANDLER
#define HANDLER(n) enter##n,
static entry_fn *const handlers[] = {
#include "handlers.inc"
};

static long vm[8], code[4], fallback[2];

void mix(long *local) {
    char noise[256];
    memset(noise, (int)vm[0] | 1, sizeof noise);
    __asm__ volatile("" : : "r"(noise) : "memory");
    vm[2] = vm[2] * 31 + *local;
    *local += vm[2] ^ noise[7];
}

void hook(long *local) {
    mix(local);
    vm[5] = (long)local;
}

int main(void) {
    for (unsigned n = 0; n < sizeof handlers / sizeof *handlers; n++) {
        for (long input = 0; input < 12; input++) {
            for (int i = 0; i < 4; i++) code[i] = input * 7 + i;
            fallback[0] = 99;
            vm[0] = 40;
            vm[1] = input * 0x9e3779b97f4a7c15;
            vm[2] = input;
            vm[5] = (long)fallback;
            long result = handlers[n](vm, code, input % 3);
            printf("%u %ld %lx %lx %ld\n", n, input, result, vm[2], vm[0]);
        }
    }
    return 0;
}
"#;

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

fn field(fb: &mut FunctionBuilder<'_>, base: ValueId, index: usize) -> ValueId {
    let offset = fb.const_int(TypeId::I64, 8 * index as u128);
    fb.ptr_offset(base, offset)
}

fn is_nonzero(fb: &mut FunctionBuilder<'_>, v: ValueId) -> ValueId {
    let zero = fb.const_int(TypeId::I64, 0);
    fb.icmp(ICmpPred::Ne, v, zero)
}

/// Adds `v` to the running total in `vm[2]`.
fn accumulate(fb: &mut FunctionBuilder<'_>, vm: ValueId, v: ValueId) {
    let total = field(fb, vm, 2);
    let old = fb.load(total, TypeId::I64, 8);
    let new = fb.add(old, v);
    fb.store(total, new, 8);
}

/// Branches on a bit of `vm[1]`, taking a backward edge only while `vm[0]` lasts.
fn random_branch(
    rng: &mut Rng,
    fb: &mut FunctionBuilder<'_>,
    vm: ValueId,
    all: &[BlockId],
    b: usize,
    exit: BlockId,
) {
    let forward = |rng: &mut Rng| all.get(b + 1 + rng.below(4)).copied().unwrap_or(exit);
    let (then, mut other) = (forward(rng), forward(rng));
    let selector = field(fb, vm, 1);
    let selector = fb.load(selector, TypeId::I64, 8);
    let back = (b > 0 && rng.below(5) == 0).then(|| all[1 + rng.below(b)]);
    let retry = back.map(|target| (fb.create_block(), target));
    if let Some((block, _)) = retry {
        other = block;
    }
    let bit = fb.const_int(TypeId::I64, 1 << rng.below(60));
    let bit = fb.binop(wz_ir::Opcode::And, wz_ir::InstFlags::NONE, selector, bit);
    let taken = is_nonzero(fb, bit);
    fb.branch(taken, then, other);
    let Some((block, target)) = retry else { return };
    fb.switch_to_block(block);
    let fuel = field(fb, vm, 0);
    let left = fb.load(fuel, TypeId::I64, 8);
    let one = fb.const_int(TypeId::I64, 1);
    let left = fb.sub(left, one);
    fb.store(fuel, left, 8);
    let go_on = is_nonzero(fb, left);
    fb.branch(go_on, target, exit);
}

fn random_handler(
    rng: &mut Rng,
    fb: &mut FunctionBuilder<'_>,
    hook: FuncId,
    leaf: FuncId,
    next: FuncId,
) {
    let all: Vec<BlockId> = (0..4 + rng.below(8)).map(|_| fb.create_block()).collect();
    let exit = fb.create_block();
    fb.switch_to_block(all[0]);
    let (vm, code, x) = (fb.param(0), fb.param(1), fb.param(2));
    let slot = fb.create_slot([8, 32, 512, 1040][rng.below(4)], 8);
    for (b, &block) in all.iter().enumerate() {
        fb.switch_to_block(block);
        let mut v = x;
        for _ in 0..rng.below(3) {
            match rng.below(if b == 0 { 2 } else { 6 }) {
                0 => {
                    let word = field(fb, code, 1);
                    let word = fb.load(word, TypeId::I64, 8);
                    v = fb.add(v, word);
                }
                1 => accumulate(fb, vm, v),
                2 => {
                    let escaped = field(fb, vm, 5);
                    let escaped = fb.load(escaped, TypeId::PTR, 8);
                    v = fb.load(escaped, TypeId::I64, 8);
                    accumulate(fb, vm, v);
                }
                3 => v = fb.call(leaf, &[v], TypeId::I64, None, None).unwrap(),
                _ => {
                    let local = fb.addr_of_slot(slot);
                    fb.store(local, v, 8);
                    fb.call(hook, &[local], TypeId::VOID, None, None);
                    v = fb.load(local, TypeId::I64, 8);
                }
            }
        }
        match rng.below(if b == 0 { 4 } else { 7 }) {
            0..=3 => random_branch(rng, fb, vm, &all, b, exit),
            4 => {
                fb.ret(&[v]);
            }
            5 => {
                fb.tail_call(next, &[vm, code, v], None);
            }
            _ => {
                fb.jump(all.get(b + 1).copied().unwrap_or(exit));
            }
        }
    }
    fb.switch_to_block(exit);
    fb.tail_call(next, &[vm, code, x], None);
}

/// Handlers without a frame around cold calls must behave like the ones that always have one.
#[test]
fn random_handlers_behave_the_same_with_and_without_shrink_wrapping() {
    let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let params = vec![TypeId::PTR, TypeId::PTR, TypeId::I64];
    let returns = vec![TypeId::I64];
    let none = CallingConv::PreserveNone;
    let hook =
        mb.declare_extern("hook", Signature::new(vec![TypeId::PTR], vec![], CallingConv::C));
    let mix =
        mb.declare_extern("mix", Signature::new(vec![TypeId::PTR], vec![], CallingConv::C));
    let leaf = mb.declare_function("leaf", vec![TypeId::I64], returns.clone(), none);
    let next = mb.declare_function("next", params.clone(), returns.clone(), none);
    {
        let mut fb = mb.build_function(leaf);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let slot = fb.create_slot(64, 8);
        let local = fb.addr_of_slot(slot);
        let v = fb.param(0);
        fb.store(local, v, 8);
        fb.call(mix, &[local], TypeId::VOID, None, None);
        let changed = fb.load(local, TypeId::I64, 8);
        fb.ret(&[changed]);
        fb.finish();
    }
    {
        let mut fb = mb.build_function(next);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let (vm, code, x) = (fb.param(0), fb.param(1), fb.param(2));
        accumulate(&mut fb, vm, x);
        let word = fb.load(code, TypeId::I64, 8);
        let sum = fb.add(word, x);
        fb.ret(&[sum]);
        fb.finish();
    }
    let mut list = String::new();
    for n in 0..HANDLERS {
        let mut rng = Rng((n as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let handler = mb.declare_function(&format!("handler{n}"), params.clone(), returns.clone(), none);
        let enter =
            mb.declare_function(&format!("enter{n}"), params.clone(), returns.clone(), CallingConv::C);
        let mut fb = mb.build_function(handler);
        random_handler(&mut rng, &mut fb, hook, leaf, next);
        fb.finish();
        let mut fb = mb.build_function(enter);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let args = [fb.param(0), fb.param(1), fb.param(2)];
        let r = fb.call(handler, &args, TypeId::I64, None, None).unwrap();
        fb.ret(&[r]);
        fb.finish();
        writeln!(list, "HANDLER({n})").unwrap();
    }
    let module = mb.finish();
    let harness = TRACE_HARNESS.replace("#include \"handlers.inc\"\n", &list);
    let run = |opt| {
        let dir = common::scratch_dir("shrink-wrap-trace");
        let path = dir.join("handlers.o");
        std::fs::write(&path, common::object_bytes_with_opt(&module, opt).unwrap()).unwrap();
        let (status, stdout, stderr) = common::link_and_run(&dir, &[path], &harness);
        assert_eq!(status, 0, "{opt:?}: {stderr}");
        let _ = std::fs::remove_dir_all(dir);
        stdout
    };
    let framed = run(OptLevel::Default);
    let wrapped = run(OptLevel::Aggressive);
    let difference = framed.lines().zip(wrapped.lines()).find(|(a, b)| a != b);
    assert_eq!(difference, None);
    assert_eq!(framed.lines().count(), HANDLERS * 12);
}
