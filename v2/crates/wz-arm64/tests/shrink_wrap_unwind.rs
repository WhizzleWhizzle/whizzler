//! Runs a function whose frame exists only around a cold call and unwinds through it with
//! the system unwinder.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

mod common;

use wz_ir::{ICmpPred, ModuleBuilder, Signature, TypeId};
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
