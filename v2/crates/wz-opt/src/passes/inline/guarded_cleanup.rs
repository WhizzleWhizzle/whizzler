//! Size exception for a destructor followed by one guarded field callback.
//! The entry invoke prevents the usual entry-guard test from seeing the return.
//! Keep charging the full invoke cost, including the cold cleanup blocks.
use wz_ir::{BlockId, CallTarget, Function, Linkage, Opcode, TypeId};

use super::CalleeSummary;

pub(super) fn eligible(
    callee: &Function,
    summary: &CalleeSummary,
    non_cold_calls: u32,
    non_cold_insts: usize,
) -> bool {
    if !summary.is_drop_glue
        || !summary.has_resume
        || summary.has_seh
        || summary.has_switch
        || summary.live_stack_bytes != 0
        || summary.live_insts > 32
        || non_cold_insts > 12
        || non_cold_calls != 2
        || !matches!(callee.meta.linkage, Linkage::Internal | Linkage::Private)
        || callee.sig.params != [TypeId::PTR]
        || !callee.sig.returns.is_empty()
    {
        return false;
    }

    let term = |bb: BlockId| {
        let block = callee.blocks.get(bb.index())?;
        callee.insts.get(block.last_inst.index())
    };
    let Some(invoke) = term(BlockId::new(0)) else {
        return false;
    };
    if invoke.op != Opcode::Invoke
        || !matches!(
            callee
                .aux_calls
                .get(invoke.aux as usize)
                .map(|cd| &cd.target),
            Some(CallTarget::Direct(_))
        )
    {
        return false;
    }
    let &[normal, _, arg] = callee.inst_raw_operands(invoke) else {
        return false;
    };
    if arg != callee.params[0].raw() {
        return false;
    }
    let Some(guard) = term(BlockId::new(normal)) else {
        return false;
    };
    if guard.op != Opcode::Branch {
        return false;
    }
    let &[_, left, right] = callee.inst_raw_operands(guard) else {
        return false;
    };

    let guarded = |exit, callback| {
        let exit = BlockId::new(exit);
        let callback = BlockId::new(callback);
        term(exit).is_some_and(|i| i.op == Opcode::Return)
            && callee.block_insts(exit).count() == 1
            && callback.index() < callee.blocks.len()
            && callee
                .block_insts(callback)
                .any(|id| callee.insts[id.index()].op == Opcode::IndirectCall)
    };
    guarded(left, right) || guarded(right, left)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::InlinePass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::verify_module;
    use wz_target::{OptLevel, TargetSpec};

    const IR: &str = r#"target = "aarch64-apple-darwin"
extern func @personality() -> i32 [cc=c]
extern func @release(ptr) [cc=rust]
extern func @cleanup(ptr) [cc=rust]
extern func @terminate() [cc=rust]

func @drop_glue_guard(%p: ptr) [opt=aggressive cc=rust linkage=internal personality=@personality] {
bb0:
  %eight: i64 = const.i64 8
  invoke @release(%p) to bb2 unwind bb1
bb1 [cold]:
  %lp: (ptr, i32) = landingpad personality=@personality cleanup=true []
  %exn: ptr = extract_result %lp, 0
  %field: ptr = ptr_offset %p, %eight
  invoke @cleanup(%field) to bb4 unwind bb3
bb2:
  %slot: ptr = ptr_offset %p, %eight
  %table: ptr = load %slot, align 8
  %null: ptr = const_zero
  %empty: i1 = icmp.eq %table, %null
  br %empty, bb5, bb6
bb3 [cold]:
  %failure: (ptr, i32) = landingpad personality=@personality cleanup=false [filter []]
  call @terminate()
  unreachable
bb4 [cold]:
  resume %exn
bb5:
  ret
bb6:
  %offset: i64 = const.i64 24
  %addr: ptr = ptr_offset %table, %offset
  %callback: ptr = load %addr, align 8
  %data: ptr = ptr_offset %slot, %eight
  %value: ptr = load %data, align 8
  indirect_call %callback sig((ptr) cc=rust) (%value)
  jmp bb5
}

func @caller(%p: ptr, %ready: i1) [opt=aggressive cc=rust personality=@personality] {
bb0:
  br %ready, bb1, bb2
bb1:
  PADDING
  invoke @drop_glue_guard(%p) to bb3 unwind bb4
bb2 [cold]:
  invoke @drop_glue_guard(%p) to bb3 unwind bb4
bb3:
  ret
bb4 [cold]:
  %lp: (ptr, i32) = landingpad personality=@personality cleanup=true []
  %exn: ptr = extract_result %lp, 0
  resume %exn
}
"#;

    fn check(ir: &str, padding: usize, should_inline: bool) {
        let text = ir.replace("PADDING", &"store %p, %p, align 8\n  ".repeat(padding));
        let mut module = wz_ir::parse_module(&text).unwrap();
        verify_module(&module).unwrap();
        let glue = module
            .functions
            .iter()
            .find(|f| f.name == "drop_glue_guard")
            .unwrap()
            .id;
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(InlinePass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        let caller = module
            .functions
            .iter()
            .find(|f| f.name == "caller")
            .unwrap();
        let mut outlined = Vec::new();
        let mut callbacks = Vec::new();
        let mut release_unwinds = Vec::new();
        for bi in 0..caller.blocks.len() {
            let bb = BlockId::from_usize(bi);
            for id in caller.block_insts(bb) {
                let inst = &caller.insts[id.index()];
                if inst.op != Opcode::Invoke {
                    continue;
                }
                let unwind = caller.inst_raw_operands(inst)[1];
                match &caller.aux_calls[inst.aux as usize].target {
                    CallTarget::Direct(fid) if *fid == glue => outlined.push((bb, unwind)),
                    CallTarget::Direct(fid) if module.func_name(*fid) == Some("release") => {
                        release_unwinds.push(unwind);
                    }
                    CallTarget::Indirect(_) => callbacks.push(unwind),
                    _ => {}
                }
            }
        }
        if should_inline {
            assert_eq!(outlined.len(), 1);
            assert!(caller.blocks[outlined[0].0.index()].cold);
            assert_eq!(
                callbacks,
                [outlined[0].1],
                "callback must unwind to the caller"
            );

            assert_eq!(release_unwinds.len(), 1);
            assert_ne!(release_unwinds[0], outlined[0].1);
            let term =
                |bb: u32| &caller.insts[caller.blocks[BlockId::new(bb).index()].last_inst.index()];
            let cleanup = term(release_unwinds[0]);
            assert_eq!(cleanup.op, Opcode::Invoke);
            assert!(matches!(
                &caller.aux_calls[cleanup.aux as usize].target,
                CallTarget::Direct(fid) if module.func_name(*fid) == Some("cleanup")
            ));
            let jump_target = |bb| {
                let inst = term(bb);
                assert_eq!(inst.op, Opcode::Jump);
                caller.inst_raw_operands(inst)[0]
            };
            let resume = caller.inst_raw_operands(cleanup)[0];
            assert_eq!(jump_target(resume), jump_target(outlined[0].1));
        } else {
            assert_eq!(outlined.len(), 2);
            assert!(callbacks.is_empty());
            assert!(release_unwinds.is_empty());
        }
    }

    #[test]
    fn guarded_callback_preserves_outer_unwind_and_cold_site() {
        check(IR, 421, true);
    }

    #[test]
    fn guarded_callback_respects_size_and_call_limits() {
        check(IR, 901, false);
        let extra = IR.replace("indirect_call", "call @release(%p)\n  indirect_call");
        check(&extra, 64, false);
    }
}
