use wz_ir::{InterpConfig, InterpValue, Module, Opcode, parse_module, verify_module};
use wz_target::OptLevel;

use super::FillMemsetPass;
use crate::fuzz::diff_check_pass;
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};

const PLAIN_BODY: &str = "  %byte: i8 = load %from, align 1
  store %to, %byte, align 1
";

struct Loop {
    params: &'static str,
    setup: &'static str,
    start: u64,
    step: u64,
    from: &'static str,
    header: &'static str,
    body: &'static str,
    latch: u32,
    exit: &'static str,
}

impl Default for Loop {
    fn default() -> Self {
        Self {
            params: "%dst: ptr [nonnull noalias], %src: ptr [nonnull], %n: i64",
            setup: "",
            start: 0,
            step: 1,
            from: "%from: ptr = ptr_offset %src, %i",
            header: "",
            body: PLAIN_BODY,
            latch: 3,
            exit: "  ret %i",
        }
    }
}

impl Loop {
    fn module(&self) -> Module {
        let Self {
            params,
            setup,
            start,
            step,
            from,
            header,
            body,
            latch,
            exit,
        } = self;
        let text = format!(
            r#"target = "aarch64-apple-darwin"
extern func @__rust_alloc(i64, i64) -> ptr [cc=rust linkage=external vis=default]
extern func @keep(ptr) [cc=rust linkage=external vis=default]
func @copy({params}) -> i64 {{
  slot %s0: size 16, align 8
  slot %s1: size 16, align 8
bb0:
  %start: i64 = const.i64 {start}
  %step: i64 = const.i64 {step}
  %eight: i64 = const.i64 8
  %null: ptr = const_zero
{setup}  jmp bb1
bb1:
  %i: i64 = phi [bb0: %start], [bb{latch}: %next]
{header}  %more: i1 = icmp.ult %i, %n
  br %more, bb2, bb4
bb2:
  %to: ptr = ptr_offset %dst, %i
  {from}
  %gone: i1 = icmp.eq %to, %null
  br %gone, bb4, bb3
bb3:
{body}  %next: i64 = add.wrap %i, %step
  jmp bb1
bb4:
{exit}
}}
"#
        );
        parse_module(&text).unwrap_or_else(|err| panic!("{err:?}\n{text}"))
    }

    fn optimised(&self) -> Module {
        let before = self.module();
        let mut module = before.clone();
        FillMemsetPass
            .run(
                &mut module.functions[0],
                Some(&before),
                &config(&before),
                &mut FunctionAnalysisCache::new(),
            )
            .unwrap();
        verify_module(&module).unwrap();
        module
    }

    fn assert_copied(&self) {
        let module = self.optimised();
        assert_eq!(live_ops(&module, Opcode::Memcpy), 1);
        assert_eq!(live_ops(&module, Opcode::Branch), 0);
    }

    fn assert_kept(&self) {
        assert_eq!(live_ops(&self.optimised(), Opcode::Memcpy), 0);
    }

    fn null_exits(&self) -> usize {
        live_ops(&self.optimised(), Opcode::Branch) - 1
    }
}

fn config(module: &Module) -> OptPipelineConfig {
    OptPipelineConfig::for_level(OptLevel::Aggressive, module.target)
}

/// Counts `op` in the reachable blocks of the first function.
fn live_ops(module: &Module, op: Opcode) -> usize {
    let func = &module.functions[0];
    let cfg = crate::analysis::CfgInfo::compute(func);
    cfg.rpo()
        .iter()
        .flat_map(|&bb| func.block_insts(bb))
        .filter(|iid| func.insts[iid.index()].op == op)
        .count()
}

fn slot_loop(setup: &'static str) -> Loop {
    Loop {
        params: "%n: i64",
        setup,
        exit: SUM_AND_COUNT,
        ..Loop::default()
    }
}

const SUM_AND_COUNT: &str = "  %lo: ptr = slot_addr %s0
  %hi: ptr = ptr_offset %lo, %eight
  %lo_bytes: i64 = load %lo, align 8
  %hi_bytes: i64 = load %hi, align 8
  %twice: i64 = add.wrap %hi_bytes, %hi_bytes
  %sum: i64 = add.wrap %lo_bytes, %twice
  %out: i64 = add.wrap %sum, %i
  ret %out";

const TWO_SLOTS: &str = "  %dst: ptr [nonnull] = slot_addr %s0
  %src: ptr [nonnull] = slot_addr %s1
  %low: i64 = const.i64 578437695752307201
  %high: i64 = const.i64 1157159078456920585
  %src_high: ptr = ptr_offset %src, %eight
  %dst_high: ptr = ptr_offset %dst, %eight
  store %src, %low, align 8
  store %src_high, %high, align 8
  store %dst, %start, align 8
  store %dst_high, %start, align 8
";

fn after(case: &Loop, n: i64) -> Module {
    let module = case.module();
    let cfg = config(&module);
    let args = [InterpValue::i64(n)];
    diff_check_pass(
        &module,
        &FillMemsetPass,
        module.functions[0].id,
        &args,
        cfg,
        InterpConfig::default(),
    )
    .unwrap()
}

#[test]
fn copies_between_distinct_slots_and_keeps_the_final_count() {
    for n in [0, 1, 7, 16] {
        assert_eq!(
            live_ops(&after(&slot_loop(TWO_SLOTS), n), Opcode::Memcpy),
            1
        );
    }
}

#[test]
fn keeps_overlapping_ranges_of_one_slot() {
    let setup = "  %src: ptr [nonnull] = slot_addr %s0
  %one: i64 = const.i64 1
  %dst: ptr [nonnull] = ptr_offset %src, %one
  %low: i64 = const.i64 578437695752307201
  %high: ptr = ptr_offset %src, %eight
  store %src, %low, align 8
  store %high, %low, align 8
";
    for n in [0, 1, 15] {
        assert_eq!(live_ops(&after(&slot_loop(setup), n), Opcode::Memcpy), 0);
    }
}

#[test]
fn copies_into_a_noalias_parameter_only() {
    Loop::default().assert_copied();
    let aliasing = Loop {
        params: "%dst: ptr [nonnull], %src: ptr [nonnull], %n: i64",
        ..Loop::default()
    };
    aliasing.assert_kept();
    assert_eq!(aliasing.null_exits(), 0);
}

const FRESH: &str = "%holder: ptr [nonnull], %n: i64";

fn fresh(setup: &'static str) -> Loop {
    Loop {
        params: FRESH,
        setup,
        ..Loop::default()
    }
}

#[test]
fn copies_into_a_fresh_allocation_nobody_else_knows() {
    fresh(
        "  %raw: ptr = call @__rust_alloc(%n, %eight)
  store %raw, %n, align 8
  %dst: ptr = ptr_offset %raw, %eight
  %src: ptr = load %holder, align 8
",
    )
    .assert_copied();
}

#[test]
fn copies_out_of_a_fresh_allocation_nobody_else_knows() {
    fresh(
        "  %src: ptr = call @__rust_alloc(%n, %eight)
  %dst: ptr [nonnull] = load %holder, align 8
",
    )
    .assert_copied();
}

#[test]
fn keeps_copies_into_an_allocation_whose_address_got_out() {
    for setup in [
        "  %raw: ptr = call @__rust_alloc(%n, %eight)
  store %holder, %raw, align 8
  %dst: ptr [nonnull] = ptr_offset %raw, %eight
  %src: ptr = load %holder, align 8
",
        "  %raw: ptr = call @__rust_alloc(%n, %eight)
  call @keep(%raw)
  %dst: ptr [nonnull] = ptr_offset %raw, %eight
  %src: ptr = load %holder, align 8
",
        "  %raw: ptr = call @__rust_alloc(%n, %eight)
  %address: i64 = ptrtoint %raw
  %dst: ptr [nonnull] = ptr_offset %raw, %eight
  %src: ptr = inttoptr %address
",
        "  %raw: ptr = call @__rust_alloc(%n, %eight)
  %dst: ptr [nonnull] = ptr_offset %raw, %eight
  %other: ptr = load %holder, align 8
  %pick: i1 = icmp.eq %n, %eight
  %src: ptr = select %pick, %raw, %other
",
    ] {
        fresh(setup).assert_kept();
    }
}

#[test]
fn keeps_loops_that_do_more_than_copy() {
    for body in [
        "  %byte: i8 = load %from, align 1 [volatile]
  store %to, %byte, align 1
",
        "  %byte: i8 = load %from, align 1
  store %to, %byte, align 1 [volatile]
",
        "  %byte: i8 = load %from, align 1
  %other: i8 = add.wrap %byte, %byte
  store %to, %other, align 1
",
        "  %byte: i8 = load %from, align 1
  store %to, %byte, align 1
  store %src, %byte, align 1
",
        "  %byte: i8 = load %from, align 1
  store %to, %byte, align 1
  call @keep(%src)
",
        "  %byte: i32 = load %from, align 1
  store %to, %byte, align 1
",
    ] {
        Loop {
            body,
            ..Loop::default()
        }
        .assert_kept();
    }
}

#[test]
fn keeps_loops_that_visit_other_indices() {
    Loop {
        start: 1,
        ..Loop::default()
    }
    .assert_kept();
    Loop {
        step: 2,
        ..Loop::default()
    }
    .assert_kept();
    let from = "%back: i64 = sub.wrap %n, %i\n  %from: ptr = ptr_offset %src, %back";
    Loop {
        from,
        ..Loop::default()
    }
    .assert_kept();
}

#[test]
fn keeps_a_loop_that_stops_at_a_byte() {
    let body = "  %byte: i8 = load %from, align 1
  store %to, %byte, align 1
  %stop: i8 = const_zero
  %done: i1 = icmp.eq %byte, %stop
  br %done, bb4, bb5
bb5:
";
    Loop {
        body,
        latch: 5,
        ..Loop::default()
    }
    .assert_kept();
}

#[test]
fn keeps_a_loop_whose_last_byte_is_read_later() {
    Loop {
        setup: "  %blank: i8 = const_zero\n",
        header: "  %last: i8 = phi [bb0: %blank], [bb3: %byte]\n",
        exit: "  %out: i64 = zext %last\n  ret %out",
        ..Loop::default()
    }
    .assert_kept();
}

#[test]
fn keeps_null_exits_that_can_be_taken() {
    let nullable = Loop {
        params: "%dst: ptr [noalias], %src: ptr [nonnull], %n: i64",
        ..Loop::default()
    };
    assert_eq!(nullable.null_exits(), 1);
    assert_eq!(
        Loop {
            start: 1,
            ..Loop::default()
        }
        .null_exits(),
        1
    );
    assert_eq!(
        Loop {
            step: 2,
            ..Loop::default()
        }
        .null_exits(),
        1
    );
    let volatile = Loop {
        body: "  %byte: i8 = load %from, align 1
  store %to, %byte, align 1 [volatile]
",
        ..Loop::default()
    };
    assert_eq!(volatile.null_exits(), 1);
    let apart = fresh(
        "  %raw: ptr = call @__rust_alloc(%n, %eight)
  %zero: i32 = const_zero
  store %raw, %zero, align 4
  %dst: ptr = ptr_offset %raw, %eight
  %src: ptr = load %holder, align 8
",
    );
    assert_eq!(apart.null_exits(), 1);
}
