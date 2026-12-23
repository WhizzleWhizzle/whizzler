//! Spec 05 §2 / §9.2: the leaf fast path performs zero heap allocations
//! (`assert_eq!(alloc_count, 0)`), measured with a counting global allocator.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use wz_regalloc::testing::{TFunc, TestFunc, test_env, test_env_aliased};
use wz_regalloc::{AllocOutput, Constraint::*, MachineEnv, Operand::*, PReg, RegClass::*, VReg};

struct Counting;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}

fn note() {
    if COUNTING.with(|c| c.get()) {
        ALLOCS.fetch_add(1, Ordering::SeqCst);
    }
}

// SAFETY: forwards to the system allocator; only adds a counter.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Runs the fast path once to size `out`, then again under the counter.
fn count_fast_path(f: &TestFunc, env: &MachineEnv) -> usize {
    let mut out = AllocOutput::default();
    assert!(wz_regalloc::try_fast_path(f, env, &mut out), "function not fast-path eligible");
    wz_regalloc::verify(f, env, &out).unwrap();
    ALLOCS.store(0, Ordering::SeqCst);
    COUNTING.with(|c| c.set(true));
    let ok = wz_regalloc::try_fast_path(f, env, &mut out);
    COUNTING.with(|c| c.set(false));
    assert!(ok);
    let n = ALLOCS.load(Ordering::SeqCst);
    wz_regalloc::verify(f, env, &out).unwrap();
    n
}

fn getter() -> TestFunc {
    let mut t = TFunc::new();
    let b = t.block(0);
    let p = t.vreg(Gpr64);
    let x = t.vreg(Gpr64);
    t.inst(b, vec![Def(p, Fixed(PReg(0)))]);
    t.inst(b, vec![Use(p, AnyReg), Def(x, AnyReg)]);
    t.inst(b, vec![Use(x, Fixed(PReg(0)))]);
    t.finish()
}

fn arithmetic_with_constraints() -> TestFunc {
    let mut t = TFunc::new();
    let b = t.block(0);
    let a = t.vreg(Gpr64);
    let c = t.vreg(Gpr64);
    let d = t.vreg(Gpr64);
    let e = t.vreg(Gpr64);
    let g = t.vreg(Gpr64);
    let h = t.vreg(Gpr64);
    let fv = t.vreg(Vec128);
    let fw = t.vreg(Vec128);
    t.inst(b, vec![Def(a, Fixed(PReg(0))), Def(c, Fixed(PReg(1))), Def(fv, Fixed(PReg(16)))]);
    t.inst(b, vec![Use(a, AnyReg), Use(c, AnyReg), Def(d, Tied(0))]);
    t.inst(b, vec![Use(d, AnyReg), Use(c, AnyReg), EarlyClobber(e, AnyReg)]);
    t.inst(b, vec![Use(fv, AnyReg), Use(fv, AnyReg), Def(fw, Tied(0))]);
    t.mov(b, g, e);
    t.inst(b, vec![Use(g, Fixed(PReg(2))), Use(c, Fixed(PReg(3))), Def(h, Fixed(PReg(0)))]);
    t.inst(b, vec![Use(h, Fixed(PReg(0))), Use(fw, Fixed(PReg(16)))]);
    t.finish()
}

fn sixty_four_vregs() -> TestFunc {
    let mut t = TFunc::new();
    let b = t.block(0);
    let mut prev = t.vreg(Gpr64);
    t.inst(b, vec![Def(prev, Fixed(PReg(0)))]);
    for k in 1..64 {
        let v: VReg = t.vreg(Gpr64);
        if k % 3 == 0 {
            t.inst(b, vec![Use(prev, AnyReg), Def(v, Tied(0))]);
        } else {
            t.inst(b, vec![Use(prev, AnyReg), Def(v, AnyReg)]);
        }
        prev = v;
    }
    t.inst(b, vec![Use(prev, Fixed(PReg(0)))]);
    t.finish()
}

#[test]
fn fast_path_performs_zero_heap_allocations() {
    // Sanity: the counter observes allocations on this thread.
    ALLOCS.store(0, Ordering::SeqCst);
    COUNTING.with(|c| c.set(true));
    let v: Vec<u64> = std::hint::black_box(Vec::with_capacity(16));
    COUNTING.with(|c| c.set(false));
    drop(v);
    assert!(ALLOCS.load(Ordering::SeqCst) >= 1, "counting allocator is not counting");

    let env = test_env();
    assert_eq!(count_fast_path(&getter(), &env), 0);
    assert_eq!(count_fast_path(&arithmetic_with_constraints(), &env), 0);
    assert_eq!(count_fast_path(&sixty_four_vregs(), &env), 0);
    assert_eq!(count_fast_path(&getter(), &test_env_aliased()), 0);
    // Random eligible leaves.
    let mut checked = 0;
    for seed in 0..200u64 {
        let f = common::gen_func(
            seed,
            &env,
            &common::GenCfg {
                max_blocks: 1,
                max_body: 10,
                call_pct: 0,
                ..Default::default()
            },
        );
        let mut out = AllocOutput::default();
        if wz_regalloc::try_fast_path(&f, &env, &mut out) {
            assert_eq!(count_fast_path(&f, &env), 0, "seed {seed}");
            checked += 1;
        }
    }
    assert!(checked > 50, "only {checked} random leaves were eligible");
}
