use wz_ir::{AliasScopeTable, BlockId, Function, InstId, Module, Opcode, TargetSpec, parse_module};
use wz_target::OptLevel;

use super::*;
use crate::analysis::CfgInfo;
use crate::passes::{
    CfgSimplifyPass, DseAdcePass, InlinePass, InstCombinePass, SroaMem2RegPass, StackColoringPass,
};
use crate::pipeline::{FunctionPass, OptPipeline, OptPipelineConfig};

const ROTATED: &str = r#"target = "aarch64-apple-darwin"
func @rotated(%p: ptr, %q: ptr, %n: i64) {
bb0:
  %one: i64 = const.i64 1
  %zero: i64 = const.i64 0
  %some: i1 = icmp.ne %n, %zero
  br %some, bb3, bb2
bb1:
  jmp bb2
bb2:
  ret
bb3:
  %i: i64 = phi [bb0: %zero], [bb3: %next]
  %v: i64 = load %p, align 8
  store %q, %v, align 8
  %next: i64 = add %i, %one
  %more: i1 = icmp.ne %next, %n
  br %more, bb3, bb2
}
"#;

fn parse(text: &str) -> Module {
    parse_module(text).unwrap_or_else(|err| panic!("{err:?}"))
}

fn pipeline() -> OptPipeline {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target))
}

fn insts(func: &Function, op: Opcode) -> Vec<InstId> {
    (0..func.blocks.len())
        .flat_map(|bb| func.block_insts(BlockId::from_usize(bb)))
        .filter(|id| func.insts[id.index()].op == op)
        .collect()
}

fn enter_scope_at(func: &mut Function, entry: BlockId) {
    let (load, store) = (insts(func, Opcode::Load)[0], insts(func, Opcode::Store)[0]);
    func.alias_scopes = Some(Box::new(AliasScopeTable {
        entries: vec![entry],
        insts: Vec::new(),
    }));
    func.set_inst_alias_scope(load, 1, 0);
    func.set_inst_alias_scope(store, 0, 1);
}

fn loop_mask(func: &Function, header: BlockId) -> u64 {
    let cfg = CfgInfo::compute(func);
    alias_scope_valid_mask_for_loop(func, &DomTree::compute(func, &cfg), header)
}

#[test]
fn a_scope_entered_in_the_loop_header_starts_anew_in_every_iteration() {
    let mut module = parse(ROTATED);
    let func = &mut module.functions[0];
    let header = BlockId::new(3);
    enter_scope_at(func, header);
    assert_eq!(loop_mask(func, header), 0);
    enter_scope_at(func, BlockId::new(0));
    assert_eq!(loop_mask(func, header), 1);
}

#[test]
fn scopes_follow_their_entry_block_when_blocks_are_renumbered() {
    let mut module = parse(ROTATED);
    enter_scope_at(&mut module.functions[0], BlockId::new(3));
    let mut pipe = pipeline();
    pipe.add_function_pass(CfgSimplifyPass);
    pipe.run_module(&mut module, None).unwrap();

    let func = &module.functions[0];
    let load = insts(func, Opcode::Load)[0];
    let entry = func.alias_scopes.as_ref().unwrap().entries[0];
    assert!(func.blocks.len() < 4, "no block was removed");
    assert_eq!(entry, func.inst_links[load.index()].block);
}

/// `first` is read by the copy into `scratch`, which the copy out of `scratch` takes over.
#[test]
fn a_copy_that_reads_from_elsewhere_loses_its_scopes() {
    let mut module = parse(
        r#"target = "aarch64-apple-darwin"
func @through_scratch(%first: ptr [noalias nonnull], %second: ptr [noalias nonnull], %scratch: ptr [noalias nonnull]) [cc=rust linkage=internal] {
bb0:
  %one: i64 = const.i64 1
  %two: i64 = const.i64 2
  %size: i64 = const.i64 24
  store %first, %one, align 8
  memcpy %scratch, %first, %size, align 8
  memcpy %second, %scratch, %size, align 8
  store %first, %two, align 8
  ret
}
func @caller(%places: ptr [nonnull], %init: ptr [nonnull]) -> i64 {
  slot %s0: size 24, align 8
  slot %s1: size 24, align 8
bb0:
  %size: i64 = const.i64 24
  %first: ptr = slot_addr %s0
  %scratch: ptr = slot_addr %s1
  %second: ptr = load %places, align 8
  memcpy %first, %init, %size, align 8
  call @through_scratch(%first, %second, %scratch)
  %left: i64 = load %first, align 8
  ret %left
}
"#,
    );
    let mut pipe = pipeline();
    pipe.add_module_pass(InlinePass);
    pipe.add_function_pass(DseAdcePass);
    pipe.add_function_pass(DseAdcePass);
    pipe.run_module(&mut module, None).unwrap();
    let caller = module
        .functions
        .iter()
        .find(|f| f.name == "caller")
        .unwrap();
    assert_eq!(
        insts(caller, Opcode::Memcpy).len(),
        2,
        "the copy was not forwarded"
    );
    assert_eq!(
        insts(caller, Opcode::Store).len(),
        2,
        "the store the copy reads was removed"
    );
}

#[test]
fn slots_that_share_memory_lose_their_scopes() {
    let mut module = parse(
        r#"target = "aarch64-apple-darwin"
extern func @see(ptr) [cc=rust linkage=external vis=default]
func @caller() -> i64 {
  slot %s0: size 64, align 8
  slot %s1: size 64, align 8
bb0:
  %one: i64 = const.i64 1
  %a: ptr = slot_addr %s0
  %b: ptr = slot_addr %s1
  lifetime_start %s0
  call @see(%a)
  %v: i64 = load %a, align 8
  lifetime_end %s0
  lifetime_start %s1
  store %b, %one, align 8
  call @see(%b)
  lifetime_end %s1
  ret %v
}
"#,
    );
    let caller = module
        .functions
        .iter_mut()
        .find(|f| f.name == "caller")
        .unwrap();
    enter_scope_at(caller, BlockId::new(0));
    let mut pipe = pipeline();
    pipe.add_function_pass(StackColoringPass);
    pipe.run_module(&mut module, None).unwrap();
    let caller = module
        .functions
        .iter()
        .find(|f| f.name == "caller")
        .unwrap();
    assert_eq!(caller.slots.len(), 1, "the slots were not merged");
    let (load, store) = (
        insts(caller, Opcode::Load)[0],
        insts(caller, Opcode::Store)[0],
    );
    assert!(!scoped_noalias(caller, load, store));
}

/// Runs `pass` over the body of `moves` after tagging its only `op` that reads or writes through
/// `%moved`, and returns the scopes left on it.
fn scopes_after_moving(pass: impl FunctionPass + 'static, op: Opcode, moves: &str) -> (u64, u64) {
    let mut module = parse(&format!(
        r#"target = "aarch64-apple-darwin"
extern func @make(ptr sret) [cc=rust linkage=external vis=default]
extern func @see(ptr) [cc=rust linkage=external vis=default]
{moves}"#
    ));
    let func = &mut module.functions[0];
    let accesses = insts(func, op);
    let through_moved = accesses[accesses.len() - 1];
    let address = func
        .inst_raw_operands(&func.insts[through_moved.index()])
        .to_vec();
    enter_first_scope(func, through_moved);
    let mut pipe = pipeline();
    pipe.add_function_pass(pass);
    pipe.run_module(&mut module, None).unwrap();
    let func = &module.functions[0];
    assert!(
        insts(func, op).contains(&through_moved),
        "the access is gone: {moves}"
    );
    let moved = func
        .inst_raw_operands(&func.insts[through_moved.index()])
        .to_vec();
    let still_there = insts(func, Opcode::AddrOfSlot).iter().any(|id| {
        let inst = func.insts[id.index()];
        address.contains(&inst.result.raw()) && func.inst_raw_operands(&inst) == [0]
    });
    assert!(
        moved != address || !still_there,
        "the access did not move: {moves}"
    );
    func.inst_alias_scope(through_moved)
}

fn enter_first_scope(func: &mut Function, access: InstId) {
    func.alias_scopes = Some(Box::new(AliasScopeTable {
        entries: vec![BlockId::new(0)],
        insts: Vec::new(),
    }));
    func.set_inst_alias_scope(access, 1, 0);
}

/// Every body accesses `%s0` through its tagged instruction, and the pass puts that access into
/// another object to save a copy.
#[test]
fn accesses_moved_to_another_object_lose_their_scopes() {
    let built_in_the_return_place = r#"func @f(%out: ptr sret [noalias], %x: i64) {
  slot %s0: size 64, align 8
bb0:
  %size: i64 = const.i64 64
  %local: ptr = slot_addr %s0
  store %local, %x, align 8
  memcpy %out, %local, %size, align 8
  ret
}
"#;
    assert_eq!(
        scopes_after_moving(DseAdcePass, Opcode::Store, built_in_the_return_place),
        (0, 0)
    );

    let built_in_the_next_slot = r#"func @f(%x: i64, %at: i64, %to: ptr) {
  slot %s0: size 64, align 8
  slot %s1: size 64, align 8
bb0:
  %size: i64 = const.i64 64
  %first: ptr = slot_addr %s0
  %second: ptr = slot_addr %s1
  store %first, %x, align 8
  memcpy %second, %first, %size, align 8
  call @make(%second)
  ret
}
"#;
    assert_eq!(
        scopes_after_moving(DseAdcePass, Opcode::Store, built_in_the_next_slot),
        (0, 0)
    );

    let returned_by_a_call = r#"func @f(%out: ptr sret [noalias]) -> i64 {
  slot %s0: size 232, align 8
bb0:
  %local: ptr = slot_addr %s0
  call @make(%local)
  %tag: i64 = load %local, align 8
  %zero: i64 = const.i64 0
  %pending: i1 = icmp.eq %tag, %zero
  br %pending, bb1, bb2
bb1:
  ret %zero
bb2:
  %size: i64 = const.i64 232
  memcpy %out, %local, %size, align 8
  ret %tag
}
"#;
    assert_eq!(
        scopes_after_moving(SroaMem2RegPass, Opcode::Load, returned_by_a_call),
        (0, 0)
    );

    let copied_out_of_another_slot = r#"func @f(%from: ptr, %at: i64) -> i64 {
  slot %s0: size 232, align 8
  slot %s1: size 232, align 8
bb0:
  %size: i64 = const.i64 232
  %part: i64 = const.i64 160
  %first: ptr = slot_addr %s1
  %second: ptr = slot_addr %s0
  memcpy %first, %from, %part, align 8
  memcpy %second, %first, %size, align 8
  %more: i1 = icmp.eq %at, %size
  br %more, bb1, bb2
bb1:
  %seen: i64 = load %second, align 8
  ret %seen
bb2:
  ret %at
}
"#;
    assert_eq!(
        scopes_after_moving(SroaMem2RegPass, Opcode::Load, copied_out_of_another_slot),
        (0, 0)
    );

    let built_inside_a_larger_slot = r#"func @f(%x: i64, %from: ptr, %to: ptr) {
  slot %s0: size 488, align 8
  slot %s1: size 496, align 8
bb0:
  %eight: i64 = const.i64 8
  %size: i64 = const.i64 488
  %rest: i64 = const.i64 480
  %all: i64 = const.i64 496
  %payload: ptr = slot_addr %s0
  %whole: ptr = slot_addr %s1
  %field: ptr = ptr_offset %whole, %eight
  %tail: ptr = ptr_offset %payload, %eight
  store %whole, %eight, align 8
  memmove %tail, %from, %rest, align 8
  store %payload, %x, align 8
  memcpy %field, %payload, %size, align 8
  %more: i1 = icmp.eq %x, %all
  br %more, bb1, bb2
bb1:
  memcpy %to, %whole, %all, align 8
  ret
bb2:
  ret
}
"#;
    assert_eq!(
        scopes_after_moving(SroaMem2RegPass, Opcode::Memmove, built_inside_a_larger_slot),
        (0, 0)
    );
}

/// The next slot is visible to other code before the copy into it.
#[test]
fn accesses_moved_to_an_escaped_slot_lose_their_scopes() {
    let built_in_an_escaped_slot = r#"func @f(%x: i64) {
  slot %s0: size 64, align 8
  slot %s1: size 64, align 8
bb0:
  %size: i64 = const.i64 64
  %first: ptr = slot_addr %s0
  %second: ptr = slot_addr %s1
  call @see(%second)
  store %first, %x, align 8
  memcpy %second, %first, %size, align 8
  call @see(%second)
  ret
}
"#;
    assert_eq!(
        scopes_after_moving(SroaMem2RegPass, Opcode::Store, built_in_an_escaped_slot),
        (0, 0)
    );
}

/// Every body reads what it just copied into a slot, and the pass reads the original instead.
#[test]
fn reads_of_the_original_lose_the_scopes_of_the_copy() {
    let staged_copy = r#"func @f(%from: ptr, %at: i64) -> i64 {
  slot %s0: size 232, align 8
  slot %s1: size 232, align 8
bb0:
  %size: i64 = const.i64 232
  %staging: ptr = slot_addr %s0
  %kept: ptr = slot_addr %s1
  memcpy %staging, %from, %size, align 8
  memcpy %kept, %staging, %size, align 8
  %more: i1 = icmp.eq %at, %size
  br %more, bb1, bb2
bb1:
  %seen: i64 = load %kept, align 8
  ret %seen
bb2:
  ret %at
}
"#;
    assert_eq!(
        scopes_after_moving(SroaMem2RegPass, Opcode::Memcpy, staged_copy),
        (0, 0)
    );

    let small_copy = r#"func @f(%from: ptr) -> i32 {
  slot %s0: size 4, align 4
bb0:
  %size: i64 = const.i64 4
  %copy: ptr = slot_addr %s0
  memcpy %copy, %from, %size, align 1
  %seen: i32 = load %copy, align 4
  ret %seen
}
"#;
    assert_eq!(
        scopes_after_moving(SroaMem2RegPass, Opcode::Load, small_copy),
        (0, 0)
    );
    assert_eq!(
        scopes_after_moving(InstCombinePass, Opcode::Load, small_copy),
        (0, 0)
    );

    let large_copy = r#"func @f(%x: i64, %from: ptr, %to: ptr) -> i64 {
  slot %s0: size 488, align 8
  slot %s1: size 168, align 8
bb0:
  %flag: i8 = const.i8 0
  %size: i64 = const.i64 168
  %tag: i64 = const.i64 480
  %first: ptr = slot_addr %s1
  %second: ptr = slot_addr %s0
  memcpy %first, %from, %size, align 8
  store %first, %x, align 8
  memcpy %second, %first, %size, align 8
  %last: ptr = ptr_offset %second, %tag
  store %last, %flag, align 1
  memcpy %to, %second, %size, align 8
  %kept: i64 = load %first, align 8
  ret %kept
}
"#;
    assert_eq!(
        scopes_after_moving(SroaMem2RegPass, Opcode::Memcpy, large_copy),
        (0, 0)
    );
}

#[test]
fn unique_heap_cache_accepts_page_zero_dangling_sentinel_for_noalias_disjointness() {
    use wz_ir::{CallingConv, ModuleBuilder, Opcode, Signature, TypeId, ValueFlags};
    use wz_target::TargetSpec;
    use crate::analysis::alias::{AliasResult, alias_with_module_and_param_safe, compute_escape_map, compute_noalias_param_safe};

    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let alloc_fid = mb.declare_extern(
        "__rust_alloc",
        Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
    );
    let fid = mb.declare_function(
        "dangling_or_alloc",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (p_val, phi_val);
    {
        let mut b = mb.build_function(fid);
        let p = b.param(0);
        b.add_value_flags(p, ValueFlags::NO_ALIAS);
        let len = b.param(1);
        let bb0 = b.create_block();
        let bb_z = b.create_block();
        let bb_a = b.create_block();
        let bb_m = b.create_block();
        b.switch_to_block(bb0);
        let c0 = b.const_int(TypeId::I64, 0);
        let c4 = b.const_int(TypeId::I64, 4);
        let is_z = b.icmp(wz_ir::ICmpPred::Eq, len, c0);
        b.branch(is_z, bb_z, bb_a);
        b.switch_to_block(bb_z);
        let dang = b.cast(Opcode::IntToPtr, c4, TypeId::PTR);
        b.jump(bb_m);
        b.switch_to_block(bb_a);
        let heap = b.call(alloc_fid, &[len, c4], TypeId::PTR, None, None).unwrap();
        b.jump(bb_m);
        b.switch_to_block(bb_m);
        let (_, merged) = b.phi(TypeId::PTR, &[(bb_z, dang), (bb_a, heap)]);
        let v = b.load(p, TypeId::I64, 8);
        b.store(merged, v, 8);
        b.ret(&[v]);
        b.finish();
        p_val = p;
        phi_val = merged;
    }
    let m = mb.finish();
    let f = &m.functions[0];
    let escapes = compute_escape_map(f, None);
    let psafe = compute_noalias_param_safe(f, None);
    assert_eq!(
        alias_with_module_and_param_safe(f, Some(&m), &escapes, &psafe, p_val, 8, phi_val, 8),
        AliasResult::NoAlias,
        "Phi(IntToPtr(4), __rust_alloc) must be disjoint from NO_ALIAS param"
    );
}

#[test]
fn unique_heap_cache_accepts_inttoptr_phi_of_page_zero_and_ptrtoint_alloc() {
    use wz_ir::{CallingConv, ModuleBuilder, Opcode, Signature, TypeId, ValueFlags};
    use wz_target::TargetSpec;
    use crate::analysis::alias::{AliasResult, alias_with_module_and_param_safe, compute_escape_map, compute_noalias_param_safe};

    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let mut mb = ModuleBuilder::new(target);
    let alloc_fid = mb.declare_extern(
        "__rust_alloc",
        Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
    );
    let fid = mb.declare_function(
        "inttoptr_dangling_or_alloc",
        vec![TypeId::PTR, TypeId::I64],
        vec![TypeId::I64],
        CallingConv::Rust,
    );
    let (p_val, ptr_val);
    {
        let mut b = mb.build_function(fid);
        let p = b.param(0);
        b.add_value_flags(p, ValueFlags::NO_ALIAS);
        let len = b.param(1);
        let bb0 = b.create_block();
        let bb_z = b.create_block();
        let bb_a = b.create_block();
        let bb_m = b.create_block();
        b.switch_to_block(bb0);
        let c0 = b.const_int(TypeId::I64, 0);
        let c4 = b.const_int(TypeId::I64, 4);
        let is_z = b.icmp(wz_ir::ICmpPred::Eq, len, c0);
        b.branch(is_z, bb_z, bb_a);
        b.switch_to_block(bb_z);
        b.jump(bb_m);
        b.switch_to_block(bb_a);
        let heap = b.call(alloc_fid, &[len, c4], TypeId::PTR, None, None).unwrap();
        let heap_i = b.cast(Opcode::PtrToInt, heap, TypeId::I64);
        b.jump(bb_m);
        b.switch_to_block(bb_m);
        let (_, merged_i) = b.phi(TypeId::I64, &[(bb_z, c4), (bb_a, heap_i)]);
        let merged_p = b.cast(Opcode::IntToPtr, merged_i, TypeId::PTR);
        let v = b.load(p, TypeId::I64, 8);
        b.store(merged_p, v, 8);
        b.ret(&[v]);
        b.finish();
        p_val = p;
        ptr_val = merged_p;
    }
    let m = mb.finish();
    let f = &m.functions[0];
    let escapes = compute_escape_map(f, None);
    let psafe = compute_noalias_param_safe(f, None);
    assert_eq!(
        alias_with_module_and_param_safe(f, Some(&m), &escapes, &psafe, p_val, 8, ptr_val, 8),
        AliasResult::NoAlias,
        "IntToPtr(Phi(4, PtrToInt(__rust_alloc))) must be disjoint from NO_ALIAS param"
    );
}

