//! Property test: random CFG-SSA functions (seeded, deterministic) must allocate, pass
//! the verifier, and execute correctly in the dynamic simulator.

mod common;

use common::{GenCfg, check, gen_func};
use wz_regalloc::testing::{test_env, test_env_aliased, test_env_no_scratch};

const SEEDS: u64 = 6000;

fn describe_panic(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(owned) = payload.downcast_ref::<String>() {
        owned.clone()
    } else if let Some(lit) = payload.downcast_ref::<&str>() {
        (*lit).to_owned()
    } else {
        String::from("<non-string panic payload>")
    }
}

fn run_range(lo: u64, hi: u64) -> (u64, u64) {
    let envs = [test_env(), test_env_no_scratch(), test_env_aliased()];
    let mut spilled = 0;
    let mut fast = 0;
    let (mut splits, mut evictions, mut insts, mut edits, mut slots, mut multi_block) = (0, 0, 0, 0, 0, 0);
    for seed in lo..hi {
        let env = &envs[(seed % 3) as usize];
        let cfg = match seed % 4 {
            0 => GenCfg::default(),
            1 => GenCfg {
                max_blocks: 3,
                max_body: 14,
                ..GenCfg::default()
            },
            2 => GenCfg {
                max_blocks: 16,
                max_body: 5,
                extra_edges: 8,
                call_pct: 20,
                ..GenCfg::default()
            },
            _ => GenCfg {
                max_blocks: 1,
                max_body: 20,
                call_pct: 0,
                ..GenCfg::default()
            },
        };
        let f = gen_func(seed, env, &cfg);
        let out = std::panic::catch_unwind(|| check(&f, env)).unwrap_or_else(|err| {
            let reason = describe_panic(err);
            panic!("seed {seed}: {reason}\nfunction: {f:#?}");
        });
        if out.stats.spills > 0 {
            spilled += 1;
        }
        if out.stats.fast_path {
            fast += 1;
        }
        splits += u64::from(out.stats.splits);
        evictions += u64::from(out.stats.evictions);
        insts += wz_regalloc::MachineFunc::num_insts(&f) as u64;
        edits += out.edits.len() as u64;
        slots += out.spill_slots.slots.len() as u64;
        multi_block += u64::from(wz_regalloc::MachineFunc::num_blocks(&f) > 1);
        // Determinism: identical input => bit-identical output.
        if seed % 8 == 0 {
            let again = wz_regalloc::allocate(&f, env).unwrap();
            assert_eq!(out, again, "seed {seed}: nondeterministic output");
        }
    }
    eprintln!(
        "seeds {lo}..{hi}: spilled={spilled} fast_path={fast} multi_block={multi_block} splits={splits} \
         evictions={evictions} insts={insts} edits={edits} slots={slots}"
    );
    (spilled, fast)
}

#[test]
fn fuzz_random_functions_part1() {
    let (spilled, fast) = run_range(0, SEEDS / 2);
    assert!(spilled > 0, "fuzzer never exercised spilling");
    assert!(fast > 0, "fuzzer never exercised the fast path");
}

#[test]
fn fuzz_random_functions_part2() {
    run_range(SEEDS / 2, SEEDS);
}

#[test]
fn fuzz_high_pressure() {
    // Long bodies, few blocks: heavy register pressure and splitting.
    let env = test_env();
    for seed in 10_000..10_600u64 {
        let f = gen_func(
            seed,
            &env,
            &GenCfg {
                max_blocks: 6,
                max_body: 30,
                extra_edges: 3,
                vec_pct: 40,
                call_pct: 15,
                remat_pct: 20,
            },
        );
        check(&f, &env);
    }
}
