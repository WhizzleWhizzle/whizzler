//! Use the emitted body of a local leaf to free untouched argument registers.
use super::*;
use std::sync::Mutex;
use vcode::{CallTgt, MKind, VCode};
use wz_ir::Function;
use wz_regalloc::{Constraint::Fixed, Operand, PRegSet};

pub(super) type CompiledOneResult = (
    CompiledFunction,
    outline::OutlineFuncMeta,
    Vec<OutlinedFunction>,
);
type Output = Result<CompiledOneResult, CodegenError>;
pub(super) type Masks = FxHashMap<u32, PRegSet>;

struct Ready {
    preserved: PRegSet,
    output: Mutex<Option<Output>>,
}

struct Leaf<'a> {
    func: &'a Function,
    ready: OnceLock<Box<Ready>>,
}

impl Leaf<'_> {
    fn get(&self, emit: &mut impl FnMut(&Function, &Masks) -> Output) -> &Ready {
        self.ready.get_or_init(|| {
            // No recursive dependency: a leaf is emitted with ordinary ABI masks.
            let output = emit(self.func, &Masks::default());
            let mut preserved = PRegSet::empty();
            if let Ok((cf, meta, _)) = &output
                && cf.relocs.is_empty()
                && meta.code_end as usize == cf.bytes.len()
                && meta.non_code_ranges.is_empty()
                && !meta.has_shrink_wrap
                && !meta.is_cold
                && let Some(writes) = leaf_writes(&cf.bytes)
            {
                // Late dead-register folds assume BL kills x9..17. Keep those,
                // x0, the indirect-result register, and all vector masks intact.
                for n in 1..=7 {
                    if writes & (1 << n) == 0 {
                        preserved.insert(regs::px(n));
                    }
                }
            }
            Box::new(Ready {
                preserved,
                output: Mutex::new(Some(output)),
            })
        })
    }
}

#[derive(Default)]
pub(super) struct Leaves<'a>(FxHashMap<u32, Leaf<'a>>);

impl<'a> Leaves<'a> {
    pub(super) fn new(mi: &isel::ModuleInfo<'a>, ctx: &ModuleCtx<'_>, opt: OptLevel) -> Self {
        let mut table = Self::default();
        if mi.m.target.os != Os::MacOs
            || !matches!(opt, OptLevel::Default | OptLevel::Aggressive)
            || ctx.patchable_min_prefix != 0
            || ctx.outline_size_opt
            || !mi.m.global_asm.is_empty()
        {
            return table;
        }
        for f in &mi.m.functions {
            if matches!(f.meta.linkage, IrLinkage::Private | IrLinkage::Internal)
                && !f.meta.cold
                && f.aux_calls.is_empty()
                && f.aux_asm.is_empty()
                && f.insts.len() <= 512
                && matches!(
                    f.sig.calling_conv,
                    wz_target::CallingConv::C | wz_target::CallingConv::Rust
                )
            {
                table.0.insert(
                    mi.func_syms[f.id.index()].0,
                    Leaf {
                        func: f,
                        ready: OnceLock::new(),
                    },
                );
            }
        }
        // VCode only carries a symbol. Reject nonunique mappings and runtime helpers.
        for (i, sym) in mi.func_syms.iter().enumerate() {
            if table
                .0
                .get(&sym.0)
                .is_some_and(|leaf| leaf.func.id.index() != i)
            {
                table.0.remove(&sym.0);
            }
        }
        for alias in &mi.m.aliases {
            table.0.remove(&mi.func_syms[alias.target.index()].0);
        }
        for sym in mi
            .data_syms
            .iter()
            .copied()
            .chain(mi.helpers.iter().map(|h| h.sym))
            .chain(mi.copy_dyn_32_sym)
        {
            table.0.remove(&sym.0);
        }
        table
    }

    pub(super) fn compile(
        &self,
        syms: &[SymRef],
        f: &Function,
        mut emit: impl FnMut(&Function, &Masks) -> Output,
    ) -> Output {
        let mut masks = Masks::default();
        if !self.0.is_empty() {
            if let Some(leaf) = self.0.get(&syms[f.id.index()].0) {
                // Only the function's own scheduled job takes the output. Callers
                // read the immutable mask, even if they emitted the leaf first.
                return leaf
                    .get(&mut emit)
                    .output
                    .lock()
                    .unwrap()
                    .take()
                    .expect("scheduled twice");
            }
            if f.aux_calls.is_empty() {
                return emit(f, &masks);
            }
            for inst in f.insts.iter().filter(|i| i.op == Opcode::Call) {
                let Some(call) = f.aux_calls.get(inst.aux as usize) else {
                    continue;
                };
                if let CallTarget::Direct(id) = call.target
                    && let Some(sym) = syms.get(id.index())
                    && let Some(leaf) = self.0.get(&sym.0)
                {
                    let keep = leaf.get(&mut emit).preserved;
                    if !keep.is_empty() {
                        masks.insert(sym.0, keep);
                    }
                }
            }
        }
        emit(f, &masks)
    }
}

pub(super) fn refine(vc: &mut VCode, masks: &Masks) {
    if masks.is_empty() {
        return;
    }
    for inst in &vc.insts {
        let MKind::Call {
            tgt: CallTgt::Sym(sym),
        } = &inst.kind
        else {
            continue;
        };
        let Some(mut keep) = masks.get(&sym.0).copied() else {
            continue;
        };
        let start = inst.ops_start as usize;
        let ops = &mut vc.ops[start..start + inst.ops_len as usize];
        let Some((Operand::CallClobberSet(mask), fixed)) = ops.split_last_mut() else {
            continue;
        };
        for op in fixed {
            if let Operand::Use(_, Fixed(p)) | Operand::Def(_, Fixed(p)) = op {
                keep.remove(*p);
            }
        }
        *mask = mask.difference(keep);
    }
}

// Require a closed body. The outliner's GPR decoder is only used on integer
// ALU, ordinary GPR loads/stores and pairs. Reject FP, atomics and system ops.
fn leaf_writes(bytes: &[u8]) -> Option<u32> {
    const RET: u32 = 0xd65f_03c0;
    if !bytes.len().is_multiple_of(4) || !bytes.ends_with(&RET.to_le_bytes()) {
        return None;
    }
    let mut writes = 0;
    for (i, &chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let w = u32::from_le_bytes(chunk);
        if w == RET || w == 0xd503_201f {
            continue;
        }
        if let Some(target) = outline::decode_internal_branch_target(w, i) {
            if w & 0xfc00_0000 == 0x9400_0000 || target as usize >= bytes.len() / 4 {
                return None;
            }
            continue;
        }
        let alu = matches!(w & 0x1f00_0000, 0x0a00_0000 | 0x0b00_0000 | 0x1100_0000 | 0x1200_0000 | 0x1300_0000)
            || w & 0x3fe0_0800 == 0x1a80_0000 // CSEL family
            || w & 0x7fe0_f000 == 0x1ac0_2000 // variable shifts
            || w & 0x7fe0_0000 == 0x1b00_0000; // MADD/MSUB
        let memory = w & 0x3f00_0000 == 0x3900_0000 // unsigned offset
            || w & 0x3fa0_0c00 == 0x3820_0800 // register offset
            || w & 0x7f80_0000 == 0x2900_0000; // offset pair, no writeback
        if !alu && !memory {
            return None;
        }
        writes |= outline::written_gpr_mask(w);
    }
    Some(writes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{ModuleBuilder, TypeId};
    use wz_target::{CallingConv, TargetSpec};

    #[test]
    fn leaf_proof_requires_closed_integer_code() {
        let check = |words: &[u32]| {
            leaf_writes(
                &words
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
        };
        let ret = 0xd65f_03c0;
        // cbz x0, +8; ldp x3, x4, [x0]; add w5, w0, #1; ret
        assert_eq!(
            check(&[0xb400_0040, 0xa940_1003, 0x1100_0405, ret]),
            Some(0x38)
        );
        for w in [
            0x9400_0001,
            0x1400_0002,
            0xd63f_0000,
            0x9ed8_f5a5,
            0xf840_8423,
        ] {
            assert_eq!(check(&[w, ret]), None);
        }
    }

    #[test]
    fn caller_before_leaf_only_drops_save_for_local_double() {
        struct LeafOnly;
        impl MonoBodyHook for LeafOnly {
            fn lookup(&self, _: &MonoSymContext<'_>, f: &Function) -> MonoLookup<CompiledFunction> {
                assert_eq!(f.name, "double");
                MonoLookup::Miss(Some(Box::new(())))
            }

            fn store(
                &self,
                _: &MonoSymContext<'_>,
                f: &Function,
                _: &CompiledFunction,
                _: Box<dyn std::any::Any>,
            ) {
                assert_eq!(f.name, "double");
            }
        }

        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let ty = TypeId::I64;
        let caller = mb.declare_function("calculate", vec![ty, ty], vec![ty], CallingConv::Rust);
        let leaf = mb.declare_function("double", vec![ty], vec![ty], CallingConv::Rust);
        let mut fb = mb.build_function(caller);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let a = fb.param(0);
        let b = fb.param(1);
        let ten = fb.const_int(ty, 10);
        let live = fb.add(a, ten);
        let result = fb.call(leaf, &[b], ty, None, None).unwrap();
        let sum = fb.add(result, live);
        fb.ret(&[sum]);
        fb.finish();
        let mut fb = mb.build_function(leaf);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let two = fb.const_int(ty, 2);
        let twice = fb.mul(x, two);
        fb.ret(&[twice]);
        fb.finish();
        let mut m = mb.finish();
        m.functions[1].meta.no_inline = true;
        let ctx = ModuleCtx {
            func_syms: &[SymRef(1), SymRef(0)],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 2,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        for (link, save) in [
            (IrLinkage::Private, false),
            (IrLinkage::Internal, false),
            (IrLinkage::External, true),
        ] {
            m.functions[1].meta.linkage = link;
            let hook = (!save).then_some(&LeafOnly as &dyn MonoBodyHook);
            let out = compile_module_with_opt_mono_cache_and_threads(
                &m,
                &ctx,
                OptLevel::Default,
                hook,
                1,
            )
            .unwrap();
            let cf = &out.functions[0];
            assert!(cf.relocs.iter().any(|r| r.kind == RelocKind::Arm64Call26));
            let UnwindRecord::MachoCompact { encoding, .. } = &cf.unwind else {
                panic!()
            };
            assert_eq!(encoding & unwind::FRAME_X19_X20 != 0, save);
        }
    }

    #[test]
    fn parallel_callers_share_one_cached_leaf_and_obey_its_writes() {
        struct Warm {
            leaf: CompiledFunction,
            hits: AtomicUsize,
        }
        impl MonoBodyHook for Warm {
            fn lookup(&self, _: &MonoSymContext<'_>, _: &Function) -> MonoLookup<CompiledFunction> {
                unreachable!()
            }

            fn lookup_with_meta(
                &self,
                _: &MonoSymContext<'_>,
                f: &Function,
            ) -> MonoLookup<(CompiledFunction, outline::OutlineFuncMeta)> {
                if f.id != self.leaf.func {
                    return MonoLookup::Miss(None);
                }
                self.hits.fetch_add(1, Ordering::Relaxed);
                let meta = outline::OutlineFuncMeta {
                    code_end: self.leaf.bytes.len() as u32,
                    ..Default::default()
                };
                MonoLookup::Hit((self.leaf.clone(), meta))
            }

            fn store(
                &self,
                _: &MonoSymContext<'_>,
                _: &Function,
                _: &CompiledFunction,
                _: Box<dyn std::any::Any>,
            ) {
                unreachable!()
            }
        }

        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let ty = TypeId::I64;
        let cc = CallingConv::Rust;
        let callers: Vec<_> = (0..16)
            .map(|i| mb.declare_function(format!("caller{i}"), vec![ty, ty], vec![ty], cc))
            .collect();
        let leaf = mb.declare_function("double", vec![ty], vec![ty], cc);
        for caller in callers {
            let mut fb = mb.build_function(caller);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let (mut live, b) = (fb.param(0), fb.param(1));
            // 16 × 256 live adds cross the parallel gate and schedule callers first.
            for _ in 0..256 {
                live = fb.add(live, b);
            }
            let result = fb.call(leaf, &[b], ty, None, None).unwrap();
            let sum = fb.add(result, live);
            fb.ret(&[sum]);
            fb.finish();
        }
        let mut fb = mb.build_function(leaf);
        let entry = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let twice = fb.add(x, x);
        fb.ret(&[twice]);
        fb.finish();
        let mut m = mb.finish();
        m.functions[16].meta.linkage = IrLinkage::Private;
        let syms: Vec<_> = (0..17).map(SymRef).collect();
        let ctx = ModuleCtx {
            func_syms: &syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 17,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mut cached = compile_module(&m, &ctx).unwrap().functions.pop().unwrap();
        for clobber in [false, true] {
            if clobber {
                // Prefix the same result computation with MOV x1..x7, xzr.
                let writes = (1u32..=7).flat_map(|r| (0xaa1f_03e0_u32 | r).to_le_bytes());
                cached.bytes.splice(..0, writes);
            }
            assert_eq!(
                leaf_writes(&cached.bytes).unwrap() & 0xfe,
                if clobber { 0xfe } else { 0 }
            );
            let hook = Warm {
                leaf: cached.clone(),
                hits: AtomicUsize::new(0),
            };
            let out = compile_module_with_opt_mono_cache_and_threads(
                &m,
                &ctx,
                OptLevel::Default,
                Some(&hook),
                2,
            )
            .unwrap();
            assert_eq!(hook.hits.load(Ordering::Relaxed), 1);
            assert_eq!(out.functions[16].bytes, cached.bytes);
            for cf in &out.functions[..16] {
                assert!(cf.relocs.iter().any(|r| r.kind == RelocKind::Arm64Call26));
                let UnwindRecord::MachoCompact { encoding, .. } = &cf.unwind else {
                    panic!()
                };
                assert_eq!(encoding & unwind::FRAME_X19_X20 != 0, clobber);
            }
        }
    }
}
