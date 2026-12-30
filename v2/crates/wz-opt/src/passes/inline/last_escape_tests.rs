use wz_ir::{FuncId, Module, Opcode, parse_module};

use super::frees_local_slot;

const READS_FIELDS: &str = "  %eight: i64 = const.i64 8
  %end: ptr = ptr_offset %at, %eight
  %x: i64 = load %at, align 8
  store %end, %x, align 8
  ret
";

/// `@user` fills a slot, runs `before` and passes the slot's address to `@finish`.
fn module(finish: &str, before: &str) -> Module {
    let text = format!(
        r#"target = "aarch64-apple-darwin"
extern func @keep(ptr) [cc=rust linkage=external vis=default]
func @finish(%at: ptr) {{
bb0:
{finish}}}
func @user(%n: i64, %out: ptr) {{
  slot %s0: size 16, align 8
bb0:
  %here: ptr = slot_addr %s0
  store %here, %n, align 8
{before}  call @finish(%here)
  ret
}}
"#
    );
    parse_module(&text).unwrap_or_else(|err| panic!("{err:?}\n{text}"))
}

fn frees(module: &Module, callee_inst_count: usize) -> bool {
    let id = |name: &str| -> FuncId {
        module.functions.iter().find(|func| func.name == name).unwrap().id
    };
    let callee_id = id("finish");
    let caller = module.defined_func(id("user")).unwrap();
    let call = super::insts_of(caller)
        .filter(|inst| inst.op == Opcode::Call)
        .find(|inst| {
            caller.aux_calls[inst.aux as usize].target == wz_ir::CallTarget::Direct(callee_id)
        })
        .unwrap();
    let args = caller.inst_raw_operands(call);
    let callee = module.defined_func(callee_id).unwrap();
    frees_local_slot(caller, callee, callee_id, args, callee_inst_count)
}

#[test]
fn a_local_only_passed_to_a_field_reader_is_freed() {
    assert!(frees(&module(READS_FIELDS, ""), 5));
    assert!(frees(&module(READS_FIELDS, "  call @finish(%here)\n"), 5));
}

#[test]
fn a_local_that_something_else_can_reach_is_not_freed() {
    for before in ["  call @keep(%here)\n", "  store %out, %here, align 8\n"] {
        assert!(!frees(&module(READS_FIELDS, before), 5), "{before}");
    }
}

#[test]
fn a_callee_that_passes_the_address_on_frees_nothing() {
    for finish in [
        "  call @keep(%at)\n  ret\n",
        "  store %at, %at, align 8\n  ret\n",
        "  %x: i64 = ptrtoint %at\n  ret\n",
    ] {
        assert!(!frees(&module(finish, ""), 5), "{finish}");
    }
}

#[test]
fn a_large_callee_stays_a_call() {
    assert!(frees(&module(READS_FIELDS, ""), 128));
    assert!(!frees(&module(READS_FIELDS, ""), 129));
}
