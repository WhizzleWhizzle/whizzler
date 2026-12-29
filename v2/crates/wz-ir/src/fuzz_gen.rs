//! Structure-aware seeded deterministic random valid-IR generator and
//! deterministic test-case reducer for differential verification.

use std::collections::VecDeque;

use wz_target::{CallingConv, TargetSpec};

use crate::builder::{FunctionBuilder, ModuleBuilder};
use crate::func::{Function, Region, RegionKind};
use crate::ids::{BlockId, FuncId, InstId, RegionId, ValueId};
use crate::inst::{
    AbiExt, AsmData, AsmOperandKind, AtomicOrder, AtomicRmwOp, CallData, EhAux, FCmpPred, ICmpPred,
    Inst, InstFlags, Opcode, ParamAttrs, RetAttrs, Signature, SwitchData, ValueFlags, ValueMeta,
};
use crate::module::{DataSection, Module};
use crate::types::{LaneType, TypeId, VecWidth};
use crate::verify::verify_module;

/// Self-contained deterministic `SplitMix64` PRNG (zero external RNG dependencies).
#[derive(Copy, Clone, Debug)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn bool(&mut self) -> bool {
        (self.next_u64() & 1) != 0
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.range(items.len())]
    }
}

/// Configuration for [`RandomIrGenerator`].
#[derive(Copy, Clone, Debug)]
pub struct FuzzGenConfig {
    /// Target specification for generated modules.
    pub target: TargetSpec,
    /// Approximate number of scalar/float/SIMD ops emitted per basic block.
    pub ops_per_block: usize,
    /// Maximum loop iteration count (keeps execution well within interpreter fuel).
    pub max_loop_iters: u64,
    /// Include wide SIMD (`V128`/`V256`/`V512`) instructions.
    pub enable_simd: bool,
    /// Include IEEE-754 floating-point instructions.
    pub enable_float: bool,
    /// Include stack-slot memory, bulk-mem, lifetime, and atomic instructions.
    pub enable_memory: bool,
    /// Allow generating irreducible 2-entry loop CFG variants in addition to reducible loops.
    pub enable_irreducible_cfg: bool,
}

impl Default for FuzzGenConfig {
    fn default() -> Self {
        Self {
            target: TargetSpec::parse("aarch64-apple-darwin").expect("valid default triple"),
            ops_per_block: 10,
            max_loop_iters: 6,
            enable_simd: true,
            enable_float: true,
            enable_memory: true,
            enable_irreducible_cfg: true,
        }
    }
}

/// Structure-aware seeded generator synthesizing 100%-valid multi-block `wz-ir` modules.
pub struct RandomIrGenerator {
    config: FuzzGenConfig,
}

/// Declared ABI-attributed helper plus how `fuzz_entry` should call it.
struct AbiHelper {
    id: FuncId,
    sig: Signature,
    /// `sret` + `byval` pointer params present (memory-enabled configs only).
    with_mem: bool,
    /// Call through `global_addr` + `indirect_call` instead of a direct `call`.
    indirect: bool,
}

impl RandomIrGenerator {
    /// Creates a new generator with `config`.
    pub fn new(config: FuzzGenConfig) -> Self {
        Self { config }
    }

    /// Declares and defines `abi_helper`:
    /// `([ptr sret,] i8 <ext>[, ptr byval(16, 8)]) -> i16 <ext>`.
    fn build_abi_helper(&self, mb: &mut ModuleBuilder, rng: &mut Rng) -> AbiHelper {
        let exts = [AbiExt::None, AbiExt::Zext, AbiExt::Sext];
        let p_ext = *rng.pick(&exts);
        let r_ext = *rng.pick(&exts);
        let with_mem = self.config.enable_memory;
        let (params, param_attrs) = if with_mem {
            (
                vec![TypeId::PTR, TypeId::I8, TypeId::PTR],
                vec![
                    ParamAttrs::SRET,
                    ParamAttrs::ext(p_ext),
                    ParamAttrs::byval(16, 8),
                ],
            )
        } else {
            (vec![TypeId::I8], vec![ParamAttrs::ext(p_ext)])
        };
        let sig = Signature::new(params, vec![TypeId::I16], CallingConv::C)
            .with_param_attrs(param_attrs)
            .with_ret_attrs(vec![RetAttrs { ext: r_ext }]);
        let id = mb.declare_function_sig("abi_helper", sig.clone());
        {
            let mut fb = mb.build_function(id);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let narrow = fb.param(usize::from(with_mem));
            let widen = if p_ext == AbiExt::Sext {
                Opcode::SExt
            } else {
                Opcode::ZExt
            };
            let mut w = fb.cast(widen, narrow, TypeId::I16);
            if with_mem {
                let sret = fb.param(0);
                let byval = fb.param(2);
                let v = fb.load(byval, TypeId::I64, 8);
                fb.store(sret, v, 8);
                let low = fb.cast(Opcode::Trunc, v, TypeId::I16);
                w = fb.add(w, low);
            }
            fb.ret(&[w]);
            fb.finish();
        }
        AbiHelper {
            id,
            sig,
            with_mem,
            indirect: rng.bool(),
        }
    }

    /// Emits a call to `abi_helper` from the current block and folds its results into `acc`.
    fn emit_abi_helper_call(fb: &mut FunctionBuilder<'_>, h: &AbiHelper, acc: ValueId) -> ValueId {
        let narrow = fb.cast(Opcode::Trunc, acc, TypeId::I8);
        let mut args = Vec::with_capacity(3);
        let mut ret_slot = None;
        if h.with_mem {
            // Slots without lifetime markers are live for the whole frame.
            let dst = fb.create_named_slot("abi_ret", 8, 8, false);
            let src = fb.create_named_slot("abi_byval", 16, 8, false);
            let dst_ptr = fb.addr_of_slot(dst);
            let src_ptr = fb.addr_of_slot(src);
            let zero = fb.const_int(TypeId::I8, 0);
            let len16 = fb.const_int(TypeId::I64, 16);
            fb.memset(src_ptr, zero, len16, 8, false);
            fb.store(src_ptr, acc, 8);
            args.extend([dst_ptr, narrow, src_ptr]);
            ret_slot = Some(dst_ptr);
        } else {
            args.push(narrow);
        }
        let r16 = if h.indirect {
            let fptr = fb.addr_of_func(h.id);
            fb.indirect_call(fptr, h.sig.clone(), &args, None, None)
        } else {
            fb.call(h.id, &args, TypeId::I16, None, None)
        }
        .expect("abi_helper returns i16");
        let r64 = fb.cast(Opcode::ZExt, r16, TypeId::I64);
        let mut out = fb.add(acc, r64);
        if let Some(p) = ret_slot {
            let back = fb.load(p, TypeId::I64, 8);
            out = fb.binop(Opcode::Xor, InstFlags::NONE, out, back);
        }
        out
    }

    /// Deterministically generates a valid multi-block [`Module`] with entry function `FuncId`.
    ///
    /// Every generated module is guaranteed by construction to pass [`verify_module`],
    /// round-trip through `WZIR` v2 binary encoding and textual print/parse, and execute
    /// cleanly in [`crate::interp::Interpreter`] with two `I64` arguments.
    pub fn generate(&self, seed: u64) -> (Module, FuncId) {
        let mut rng = Rng::new(seed);
        let mut mb = ModuleBuilder::new(self.config.target);

        // Add one rodata table and one writable static global
        let mut ro_bytes = vec![0u8; 32];
        for b in &mut ro_bytes {
            *b = (rng.next_u64() & 0xFF) as u8;
        }
        let ro_id = mb.add_data("ro_const", 8, DataSection::Rodata, ro_bytes);
        let rw_id = mb.add_data("rw_state", 8, DataSection::Data, vec![0u8; 16]);

        // Helper leaf function called from main entry
        let helper_id = mb.declare_function(
            "helper_mix",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(helper_id);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let a = fb.param(0);
            let b = fb.param(1);
            let k = fb.const_int(TypeId::I64, (rng.next_u64() | 1) as u128);
            let x = fb.binop(Opcode::Xor, InstFlags::NONE, a, b);
            let y = fb.mul(x, k);
            let r = fb.const_int(TypeId::I64, (rng.range(63) + 1) as u128);
            let rot = fb.binop(Opcode::Rotl, InstFlags::NONE, y, r);
            fb.ret(&[rot]);
            fb.finish();
        }

        // Main entry function: (i64, i64) -> i64
        let entry_id = mb.declare_function(
            "fuzz_entry",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );

        // ABI-attributed helper (`sret` / `byval` / `zext` / `sext`). Attribute choices use an
        // independent PRNG stream so the main stream (and every pre-existing seed's shape) is
        // unchanged; the helper is declared after `fuzz_entry` so existing FuncIds are stable.
        let mut abi_rng = Rng::new(seed ^ 0xAB1A_77E5_0000_0001);
        let abi_helper = self.build_abi_helper(&mut mb, &mut abi_rng);
        {
            let mut fb = mb.build_function(entry_id);
            let bb_entry = fb.create_block();
            let bb_then = fb.create_block();
            let bb_else = fb.create_block();
            let bb_after_diamond = fb.create_block();
            let bb_loop_hdr = fb.create_block();
            let bb_loop_body = fb.create_block();
            let bb_after_loop = fb.create_block();
            let emit_irreducible = self.config.enable_irreducible_cfg && rng.bool();
            let irr_blocks = if emit_irreducible {
                Some((fb.create_block(), fb.create_block(), fb.create_block()))
            } else {
                None
            };
            let bb_sw_0 = fb.create_block();
            let bb_sw_1 = fb.create_block();
            let bb_sw_def = fb.create_block();
            let bb_exit = fb.create_block();

            let loop_region = fb.create_region(
                RegionId::INVALID,
                RegionKind::Loop {
                    header: bb_loop_hdr,
                    latches: vec![bb_loop_body],
                    depth: 1,
                },
            );
            fb.set_block_region(bb_loop_hdr, loop_region);
            fb.set_block_region(bb_loop_body, loop_region);

            // Stack slots: scalar/atomic slot (16B, align 8) and wide SIMD slot (64B, align 64)
            let slot_mem = fb.create_named_slot("mem", 16, 8, false);
            let slot_mem2 = fb.create_named_slot("mem2", 16, 8, false);
            let slot_vec = fb.create_named_slot("vec_buf", 64, 64, false);

            // --- bb_entry ---
            fb.switch_to_block(bb_entry);
            let p0 = fb.param(0);
            let p1 = fb.param(1);
            let mut dom_i64 = vec![p0, p1];
            let mut dom_i32 = vec![fb.cast(Opcode::Trunc, p0, TypeId::I32)];
            let mut dom_f64 = Vec::new();

            // Seed constants
            for _ in 0..3 {
                let c = fb.const_int(TypeId::I64, rng.next_u64() as u128);
                dom_i64.push(c);
            }
            if self.config.enable_float {
                let f0 = fb.const_f64(((rng.range(200) as f64) - 100.0) * 0.25 + 1.5);
                let f1 = fb.const_f64(((rng.range(200) as f64) - 100.0) * 0.25 + 2.25);
                dom_f64.push(f0);
                dom_f64.push(f1);
            }

            // Emit random scalar / float / memory / SIMD blocks in entry
            let mut acc_entry = self.emit_random_block_ops(
                &mut fb,
                &mut rng,
                &mut dom_i64,
                &mut dom_i32,
                &mut dom_f64,
                p0,
            );

            if self.config.enable_memory {
                fb.lifetime_start(slot_mem);
                fb.lifetime_start(slot_mem2);
                let sp = fb.addr_of_slot(slot_mem);
                let sp2 = fb.addr_of_slot(slot_mem2);
                let byte_fill = fb.const_int(TypeId::I8, (rng.next_u64() & 0xFF) as u128);
                let len16 = fb.const_int(TypeId::I64, 16);
                fb.memset(sp, byte_fill, len16, 8, false);
                fb.store(sp, acc_entry, 8);
                fb.memcpy(sp2, sp, len16, 8, false);
                let loaded = fb.load(sp2, TypeId::I64, 8);

                // Atomic RMW & CmpXchg on slot_mem
                let rmw_op = *rng.pick(&[
                    AtomicRmwOp::Xchg,
                    AtomicRmwOp::Add,
                    AtomicRmwOp::Sub,
                    AtomicRmwOp::And,
                    AtomicRmwOp::Nand,
                    AtomicRmwOp::Or,
                    AtomicRmwOp::Xor,
                    AtomicRmwOp::Max,
                    AtomicRmwOp::Min,
                    AtomicRmwOp::UMax,
                    AtomicRmwOp::UMin,
                ]);
                let delta = *rng.pick(&dom_i64);
                let old_rmw = fb.atomic_rmw(rmw_op, sp, delta, 8, AtomicOrder::AcqRel);
                let cur_val = fb.atomic_load(sp, TypeId::I64, 8, AtomicOrder::Acquire);
                let des_val = fb.binop(Opcode::Xor, InstFlags::NONE, cur_val, loaded);
                let cmpx = fb.atomic_cmpxchg(
                    sp,
                    cur_val,
                    des_val,
                    8,
                    AtomicOrder::SeqCst,
                    AtomicOrder::Acquire,
                    rng.bool(),
                );
                let old_cx = fb.extract_result(cmpx, 0);
                let ok_cx = fb.extract_result(cmpx, 1);
                let ok_ext = fb.cast(Opcode::ZExt, ok_cx, TypeId::I64);
                fb.fence(AtomicOrder::SeqCst, rng.bool());

                // Read rodata & update writable global
                let ro_ptr = fb.addr_of_data(ro_id);
                let ro_val = fb.load(ro_ptr, TypeId::I64, 8);
                let rw_ptr = fb.addr_of_data(rw_id);
                fb.store(rw_ptr, old_rmw, 8);
                let rw_back = fb.load(rw_ptr, TypeId::I64, 8);

                acc_entry = fb.binop(Opcode::Xor, InstFlags::NONE, acc_entry, old_cx);
                acc_entry = fb.add(acc_entry, ok_ext);
                acc_entry = fb.binop(Opcode::Xor, InstFlags::NONE, acc_entry, ro_val);
                acc_entry = fb.add(acc_entry, rw_back);

                fb.lifetime_end(slot_mem);
                fb.lifetime_end(slot_mem2);
            }

            if self.config.enable_simd {
                let simd_hash = self.emit_random_simd_ops(&mut fb, &mut rng, acc_entry, slot_vec);
                acc_entry = fb.binop(Opcode::Xor, InstFlags::NONE, acc_entry, simd_hash);
            }

            // Direct helper call
            let call_res = fb
                .call(helper_id, &[acc_entry, p1], TypeId::I64, None, None)
                .expect("helper returns i64");
            acc_entry = fb.add(acc_entry, call_res);
            acc_entry = Self::emit_abi_helper_call(&mut fb, &abi_helper, acc_entry);
            dom_i64.push(acc_entry);

            // Diamond branch
            let one = fb.const_int(TypeId::I64, 1);
            let zero = fb.const_int(TypeId::I64, 0);
            let bit0 = fb.binop(Opcode::And, InstFlags::NONE, acc_entry, one);
            let cond = fb.icmp(ICmpPred::Ne, bit0, zero);
            fb.branch(cond, bb_then, bb_else);

            // --- bb_then ---
            fb.switch_to_block(bb_then);
            let mut then_i64 = dom_i64.clone();
            let mut then_i32 = dom_i32.clone();
            let mut then_f64 = dom_f64.clone();
            let then_val = self.emit_random_block_ops(
                &mut fb,
                &mut rng,
                &mut then_i64,
                &mut then_i32,
                &mut then_f64,
                acc_entry,
            );
            fb.jump(bb_after_diamond);

            // --- bb_else ---
            fb.switch_to_block(bb_else);
            let mut else_i64 = dom_i64.clone();
            let mut else_i32 = dom_i32.clone();
            let mut else_f64 = dom_f64.clone();
            let else_val = self.emit_random_block_ops(
                &mut fb,
                &mut rng,
                &mut else_i64,
                &mut else_i32,
                &mut else_f64,
                acc_entry,
            );
            fb.jump(bb_after_diamond);

            // --- bb_after_diamond ---
            fb.switch_to_block(bb_after_diamond);
            let (_, diamond_merged) =
                fb.phi(TypeId::I64, &[(bb_then, then_val), (bb_else, else_val)]);
            let loop_init_i = fb.const_int(TypeId::I64, 0);
            let loop_limit = fb.const_int(
                TypeId::I64,
                (rng.range(self.config.max_loop_iters as usize) + 1) as u128,
            );
            fb.jump(bb_loop_hdr);

            // --- bb_loop_hdr ---
            fb.switch_to_block(bb_loop_hdr);
            let (phi_i_inst, phi_i) = fb.phi(TypeId::I64, &[(bb_after_diamond, loop_init_i)]);
            let (phi_acc_inst, phi_acc) =
                fb.phi(TypeId::I64, &[(bb_after_diamond, diamond_merged)]);
            let loop_cond = fb.icmp(ICmpPred::Ult, phi_i, loop_limit);
            fb.branch(loop_cond, bb_loop_body, bb_after_loop);

            // --- bb_loop_body ---
            fb.switch_to_block(bb_loop_body);
            let step_one = fb.const_int(TypeId::I64, 1);
            let next_i = fb.add(phi_i, step_one);
            let c31 = fb.const_int(TypeId::I64, 31);
            let mixed = fb.mul(phi_acc, c31);
            let next_acc = fb.binop(Opcode::Xor, InstFlags::NONE, mixed, next_i);
            fb.add_phi_incoming(phi_i_inst, bb_loop_body, next_i);
            fb.add_phi_incoming(phi_acc_inst, bb_loop_body, next_acc);
            fb.jump(bb_loop_hdr);

            // --- bb_after_loop (optional irreducible 2-entry loop, then Switch) ---
            fb.switch_to_block(bb_after_loop);
            let switch_input = if let Some((bb_irr_a, bb_irr_b, bb_irr_exit)) = irr_blocks {
                // Textbook irreducible 2-entry loop:
                //   bb_after_loop branches into BOTH bb_irr_a and bb_irr_b;
                //   bb_irr_a <-> bb_irr_b form a cycle with no single dominating header;
                //   both exit to bb_irr_exit once shared trip counter reaches irr_limit.
                let irr_zero = fb.const_int(TypeId::I64, 0);
                let irr_one = fb.const_int(TypeId::I64, 1);
                let irr_two = fb.const_int(TypeId::I64, 2);
                let irr_bound = self.config.max_loop_iters.max(2) as usize;
                let irr_limit = fb.const_int(TypeId::I64, (rng.range(irr_bound - 1) + 2) as u128);
                let irr_k1 = fb.const_int(TypeId::I64, (rng.next_u64() | 1) as u128);
                let irr_k2 = fb.const_int(TypeId::I64, (rng.next_u64() | 1) as u128);
                let entry_sel = fb.binop(Opcode::And, InstFlags::NONE, phi_acc, irr_two);
                let enter_a = fb.icmp(ICmpPred::Ne, entry_sel, irr_zero);
                fb.branch(enter_a, bb_irr_a, bb_irr_b);

                // --- bb_irr_a (preds: bb_after_loop, bb_irr_b) ---
                fb.switch_to_block(bb_irr_a);
                let (phi_cnt_a_inst, cnt_a) = fb.phi(TypeId::I64, &[(bb_after_loop, irr_zero)]);
                let (phi_acc_a_inst, acc_a) = fb.phi(TypeId::I64, &[(bb_after_loop, phi_acc)]);
                let next_cnt_a = fb.add(cnt_a, irr_one);
                let mix_a = fb.add(acc_a, next_cnt_a);
                let next_acc_a = fb.binop(Opcode::Xor, InstFlags::NONE, mix_a, irr_k1);
                let cond_a = fb.icmp(ICmpPred::Ult, next_cnt_a, irr_limit);
                fb.branch(cond_a, bb_irr_b, bb_irr_exit);

                // --- bb_irr_b (preds: bb_after_loop, bb_irr_a) ---
                fb.switch_to_block(bb_irr_b);
                let (_, cnt_b) = fb.phi(
                    TypeId::I64,
                    &[(bb_after_loop, irr_zero), (bb_irr_a, next_cnt_a)],
                );
                let (_, acc_b) = fb.phi(
                    TypeId::I64,
                    &[(bb_after_loop, phi_acc), (bb_irr_a, next_acc_a)],
                );
                let next_cnt_b = fb.add(cnt_b, irr_one);
                let mix_b = fb.binop(Opcode::Xor, InstFlags::NONE, acc_b, next_cnt_b);
                let next_acc_b = fb.add(mix_b, irr_k2);
                let cond_b = fb.icmp(ICmpPred::Ult, next_cnt_b, irr_limit);
                fb.add_phi_incoming(phi_cnt_a_inst, bb_irr_b, next_cnt_b);
                fb.add_phi_incoming(phi_acc_a_inst, bb_irr_b, next_acc_b);
                fb.branch(cond_b, bb_irr_a, bb_irr_exit);

                // --- bb_irr_exit (preds: bb_irr_a, bb_irr_b) ---
                fb.switch_to_block(bb_irr_exit);
                let (_, irr_merged) = fb.phi(
                    TypeId::I64,
                    &[(bb_irr_a, next_acc_a), (bb_irr_b, next_acc_b)],
                );
                irr_merged
            } else {
                phi_acc
            };

            let mask3 = fb.const_int(TypeId::I64, 3);
            let sw_key = fb.binop(Opcode::And, InstFlags::NONE, switch_input, mask3);
            fb.switch(sw_key, bb_sw_def, vec![(0, bb_sw_0), (1, bb_sw_1)]);

            // --- switch arms ---
            fb.switch_to_block(bb_sw_0);
            let v_sw0 = fb.unop(Opcode::BitRev, InstFlags::NONE, switch_input);
            fb.jump(bb_exit);

            fb.switch_to_block(bb_sw_1);
            let v_sw1 = fb.unop(Opcode::Bswap, InstFlags::NONE, switch_input);
            fb.jump(bb_exit);

            fb.switch_to_block(bb_sw_def);
            let v_swd = fb.unop(Opcode::Popcnt, InstFlags::NONE, switch_input);
            fb.jump(bb_exit);

            // --- bb_exit ---
            fb.switch_to_block(bb_exit);
            let (_, final_sw) = fb.phi(
                TypeId::I64,
                &[(bb_sw_0, v_sw0), (bb_sw_1, v_sw1), (bb_sw_def, v_swd)],
            );
            let out = fb.binop(Opcode::Xor, InstFlags::NONE, final_sw, switch_input);
            fb.ret(&[out]);
            fb.finish();
        }

        let module = mb.finish();
        debug_assert!(
            verify_module(&module).is_ok(),
            "RandomIrGenerator produced invalid module for seed {seed}: {:?}",
            verify_module(&module).err()
        );
        (module, entry_id)
    }

    fn emit_random_block_ops(
        &self,
        fb: &mut FunctionBuilder<'_>,
        rng: &mut Rng,
        dom_i64: &mut Vec<ValueId>,
        dom_i32: &mut Vec<ValueId>,
        dom_f64: &mut Vec<ValueId>,
        mut acc: ValueId,
    ) -> ValueId {
        for _ in 0..self.config.ops_per_block {
            let choice = rng.range(18);
            match choice {
                0..=2 => {
                    let a = *rng.pick(dom_i64);
                    let b = *rng.pick(dom_i64);
                    let op = *rng.pick(&[
                        Opcode::Add,
                        Opcode::Sub,
                        Opcode::Mul,
                        Opcode::And,
                        Opcode::Or,
                        Opcode::Xor,
                    ]);
                    let v = fb.binop(op, InstFlags::NONE, a, b);
                    dom_i64.push(v);
                    acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, v);
                }
                3..=4 => {
                    // Safe shifts (amount masked to 0..63) and rotates
                    let a = *rng.pick(dom_i64);
                    let amt = fb.const_int(TypeId::I64, rng.range(64) as u128);
                    let op = *rng.pick(&[
                        Opcode::Shl,
                        Opcode::LShr,
                        Opcode::AShr,
                        Opcode::Rotl,
                        Opcode::Rotr,
                    ]);
                    let v = fb.binop(op, InstFlags::NONE, a, amt);
                    dom_i64.push(v);
                    acc = fb.add(acc, v);
                }
                5 => {
                    // Safe division/remainder (divisor forced non-zero & non -1 via `| 1` and `& 0xFFFF`)
                    let a = *rng.pick(dom_i64);
                    let b_raw = *rng.pick(dom_i64);
                    let mask = fb.const_int(TypeId::I64, 0xFFFF);
                    let one = fb.const_int(TypeId::I64, 1);
                    let b_small = fb.binop(Opcode::And, InstFlags::NONE, b_raw, mask);
                    let divisor = fb.binop(Opcode::Or, InstFlags::NONE, b_small, one);
                    let op = *rng.pick(&[Opcode::SDiv, Opcode::UDiv, Opcode::SRem, Opcode::URem]);
                    let v = fb.binop(op, InstFlags::NONE, a, divisor);
                    dom_i64.push(v);
                    acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, v);
                }
                6 => {
                    // Unary bit ops
                    let a = *rng.pick(dom_i64);
                    let op = *rng.pick(&[
                        Opcode::Neg,
                        Opcode::Not,
                        Opcode::Clz,
                        Opcode::Ctz,
                        Opcode::Popcnt,
                        Opcode::Bswap,
                        Opcode::BitRev,
                    ]);
                    let v = fb.unop(op, InstFlags::NONE, a);
                    dom_i64.push(v);
                    acc = fb.add(acc, v);
                }
                7 => {
                    // Checked overflow arithmetic + ExtractResult
                    let a = *rng.pick(dom_i64);
                    let b = *rng.pick(dom_i64);
                    let op = *rng.pick(&[
                        Opcode::AddOverflow,
                        Opcode::SubOverflow,
                        Opcode::MulOverflow,
                    ]);
                    let pair = fb.int_overflow(op, rng.bool(), a, b);
                    let r = fb.extract_result(pair, 0);
                    let f = fb.extract_result(pair, 1);
                    let fe = fb.cast(Opcode::ZExt, f, TypeId::I64);
                    let combined = fb.binop(Opcode::Xor, InstFlags::NONE, r, fe);
                    dom_i64.push(combined);
                    acc = fb.add(acc, combined);
                }
                8 => {
                    // AddCarry / SubBorrow + ExtractResult
                    let a = *rng.pick(dom_i64);
                    let b = *rng.pick(dom_i64);
                    let cin = fb.const_int(TypeId::I1, u128::from(rng.bool()));
                    let pair = if rng.bool() {
                        fb.add_carry(a, b, cin)
                    } else {
                        fb.sub_borrow(a, b, cin)
                    };
                    let r = fb.extract_result(pair, 0);
                    let cout = fb.extract_result(pair, 1);
                    let ce = fb.cast(Opcode::ZExt, cout, TypeId::I64);
                    let combined = fb.add(r, ce);
                    dom_i64.push(combined);
                    acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, combined);
                }
                9 => {
                    // ICmp + Select
                    let a = *rng.pick(dom_i64);
                    let b = *rng.pick(dom_i64);
                    let pred = *rng.pick(&ICmpPred::ALL);
                    let cmp = fb.icmp(pred, a, b);
                    let t = *rng.pick(dom_i64);
                    let f = *rng.pick(dom_i64);
                    let sel = fb.select(cmp, t, f);
                    dom_i64.push(sel);
                    acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, sel);
                }
                10 => {
                    // Trunc / ZExt / SExt
                    let a = *rng.pick(dom_i64);
                    let n = fb.cast(Opcode::Trunc, a, TypeId::I32);
                    dom_i32.push(n);
                    let ext = if rng.bool() {
                        fb.cast(Opcode::ZExt, n, TypeId::I64)
                    } else {
                        fb.cast(Opcode::SExt, n, TypeId::I64)
                    };
                    dom_i64.push(ext);
                    acc = fb.add(acc, ext);
                }
                11..=14 if self.config.enable_float && !dom_f64.is_empty() => {
                    let fa = *rng.pick(dom_f64);
                    let fb_val = *rng.pick(dom_f64);
                    let fc = *rng.pick(dom_f64);
                    let fv = match rng.range(5) {
                        0 => {
                            let op = *rng.pick(&[
                                Opcode::FAdd,
                                Opcode::FSub,
                                Opcode::FMul,
                                Opcode::FMin,
                                Opcode::FMax,
                                Opcode::FCopySign,
                            ]);
                            fb.binop(op, InstFlags::NONE, fa, fb_val)
                        }
                        1 => {
                            let op = *rng.pick(&[
                                Opcode::FNeg,
                                Opcode::FAbs,
                                Opcode::FCeil,
                                Opcode::FFloor,
                                Opcode::FTrunc,
                                Opcode::FRound,
                            ]);
                            fb.unop(op, InstFlags::NONE, fa)
                        }
                        2 => fb.fma(fa, fb_val, fc),
                        3 => {
                            let pred = *rng.pick(&FCmpPred::ALL);
                            let c = fb.fcmp(pred, fa, fb_val);
                            let ce = fb.cast(Opcode::ZExt, c, TypeId::I64);
                            acc = fb.add(acc, ce);
                            fa
                        }
                        _ => {
                            let si = fb.cast(Opcode::FPToSISat, fa, TypeId::I64);
                            let ui = fb.cast(Opcode::FPToUISat, fb_val, TypeId::I64);
                            let both = fb.binop(Opcode::Xor, InstFlags::NONE, si, ui);
                            dom_i64.push(both);
                            acc = fb.add(acc, both);
                            fb.cast(Opcode::SIToFP, *rng.pick(dom_i32), TypeId::F64)
                        }
                    };
                    dom_f64.push(fv);
                    let fbits = fb.cast(Opcode::Bitcast, fv, TypeId::I64);
                    acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, fbits);
                }
                _ => {
                    let a = *rng.pick(dom_i64);
                    let b = *rng.pick(dom_i64);
                    let v = fb.add(a, b);
                    dom_i64.push(v);
                    acc = fb.binop(Opcode::Xor, InstFlags::NONE, acc, v);
                }
            }
        }
        acc
    }

    fn emit_random_simd_ops(
        &self,
        fb: &mut FunctionBuilder<'_>,
        rng: &mut Rng,
        seed_val: ValueId,
        slot_vec: crate::ids::SlotId,
    ) -> ValueId {
        let width = *rng.pick(&[VecWidth::V128, VecWidth::V256, VecWidth::V512]);
        let v_i32 = TypeId::vec(width, LaneType::I32);
        let v_i8 = TypeId::vec(width, LaneType::I8);
        let i32_lanes = (width.bytes() / 4) as u8;
        let byte_len = width.bytes() as usize;

        let s32 = fb.cast(Opcode::Trunc, seed_val, TypeId::I32);
        let va = fb.vec_splat(s32, v_i32);

        let mut raw_b = [0u8; 64];
        for b in &mut raw_b[..byte_len] {
            *b = (rng.next_u64() & 0xFF) as u8;
        }
        let vb = fb.const_vec(v_i32, &raw_b[..byte_len]);

        // Elementwise & saturating & shuffle & swizzle & select
        let v_add = fb.add(va, vb);
        let v_sat = fb.binop(Opcode::VecAddSatS, InstFlags::NONE, v_add, vb);
        let v_pc = fb.vec_popcnt(v_sat);

        let mut mask_lanes = Vec::with_capacity(i32_lanes as usize);
        for _ in 0..i32_lanes {
            mask_lanes.push(rng.range((i32_lanes as usize) * 2) as u8);
        }
        let v_shuf = fb.vec_shuffle(v_sat, v_pc, &mask_lanes);
        let v_swiz = fb.vec_swizzle(v_shuf, vb);
        let v_cmp = fb.icmp(ICmpPred::Sgt, v_shuf, vb);
        let v_sel = fb.vec_select(v_cmp, v_shuf, v_swiz, rng.bool());

        // SDot / UDot on V*(i8) -> V*(i32)
        let mut raw_a8 = [0u8; 64];
        let mut raw_b8 = [0u8; 64];
        for i in 0..byte_len {
            raw_a8[i] = (rng.next_u64() & 0xFF) as u8;
            raw_b8[i] = (rng.next_u64() & 0xFF) as u8;
        }
        let va8 = fb.const_vec(v_i8, &raw_a8[..byte_len]);
        let vb8 = fb.const_vec(v_i8, &raw_b8[..byte_len]);
        let v_dot = if rng.bool() {
            fb.vec_sdot(Some(v_sel), va8, vb8)
        } else {
            fb.vec_udot(None, va8, vb8)
        };

        // Masked store + masked load on stack slot
        fb.lifetime_start(slot_vec);
        let buf_ptr = fb.addr_of_slot(slot_vec);
        fb.store(buf_ptr, v_sel, width.bytes());
        fb.vec_masked_store(buf_ptr, v_cmp, v_dot, width.bytes());
        let v_mload = fb.vec_masked_load(buf_ptr, v_cmp, v_shuf, width.bytes());
        fb.lifetime_end(slot_vec);

        let lane_idx = rng.range(i32_lanes as usize) as u8;
        let extracted = fb.vec_extract_lane(v_mload, lane_idx);
        let red_op = *rng.pick(&[
            Opcode::VecReduceAdd,
            Opcode::VecReduceMin,
            Opcode::VecReduceMax,
            Opcode::VecReduceUMin,
            Opcode::VecReduceUMax,
            Opcode::VecReduceAnd,
            Opcode::VecReduceOr,
            Opcode::VecReduceXor,
        ]);
        let reduced = fb.vec_reduce(red_op, v_mload);
        let movemask = fb.vec_movemask(v_cmp, TypeId::I64);

        let e64 = fb.cast(Opcode::ZExt, extracted, TypeId::I64);
        let r64 = fb.cast(Opcode::ZExt, reduced, TypeId::I64);
        let t0 = fb.binop(Opcode::Xor, InstFlags::NONE, e64, r64);
        fb.binop(Opcode::Xor, InstFlags::NONE, t0, movemask)
    }
}

/// Computes reachability from entry block `bb0` using cached CFG successors.
fn reachable_blocks(func: &Function) -> Vec<bool> {
    let n = func.blocks.len();
    let mut visited = vec![false; n];
    if n == 0 {
        return visited;
    }
    let mut queue = VecDeque::new();
    visited[0] = true;
    queue.push_back(BlockId::new(0));
    while let Some(bb) = queue.pop_front() {
        for &succ in func.block_succs(bb) {
            if succ.is_valid() && succ.index() < n && !visited[succ.index()] {
                visited[succ.index()] = true;
                queue.push_back(succ);
            }
        }
    }
    visited
}

/// Compacts a [`Function`]'s block, instruction, value, operand, region, and auxiliary
/// arenas into dense canonical print-order indices, retaining only blocks with `keep_blocks[i] == true`
/// and only instructions currently linked into those blocks.
///
/// Returns `None` if any surviving instruction references a dropped value, block, or aux entry.
#[allow(clippy::too_many_lines)]
fn compact_function_with_blocks(func: &Function, keep_blocks: &[bool]) -> Option<Function> {
    if func.blocks.is_empty() || keep_blocks.len() != func.blocks.len() || !keep_blocks[0] {
        return None;
    }

    // 1. Dense BlockId remap
    let mut bb_map = vec![BlockId::INVALID; func.blocks.len()];
    let mut kept_block_count = 0usize;
    for (old_idx, &keep) in keep_blocks.iter().enumerate() {
        if keep {
            bb_map[old_idx] = BlockId::from_usize(kept_block_count);
            kept_block_count += 1;
        }
    }

    // 2. Dense ValueId & InstId remap in exact canonical print order
    let mut inst_map = vec![InstId::INVALID; func.insts.len()];
    let mut val_map = vec![ValueId::INVALID; func.values.len()];
    let mut new_params = Vec::with_capacity(func.params.len());
    let mut new_values = Vec::with_capacity(func.values.len());

    for (param_idx, &old_pvid) in func.params.iter().enumerate() {
        if old_pvid.is_invalid() || old_pvid.index() >= func.values.len() {
            return None;
        }
        let new_pvid = ValueId::from_usize(param_idx);
        val_map[old_pvid.index()] = new_pvid;
        let old_meta = func.values[old_pvid.index()];
        new_params.push(new_pvid);
        new_values.push(ValueMeta {
            def: param_idx as u32,
            ty: old_meta.ty,
            flags: old_meta.flags.union(ValueFlags::IS_PARAM),
        });
    }

    let mut next_inst_idx = 0usize;
    for (old_bb_idx, &keep) in keep_blocks.iter().enumerate() {
        if !keep {
            continue;
        }
        let old_bb = BlockId::from_usize(old_bb_idx);
        for old_inst_id in func.block_insts(old_bb) {
            if old_inst_id.is_invalid() || old_inst_id.index() >= func.insts.len() {
                return None;
            }
            let new_inst_id = InstId::from_usize(next_inst_idx);
            next_inst_idx += 1;
            inst_map[old_inst_id.index()] = new_inst_id;

            let old_inst = func.insts[old_inst_id.index()];
            if old_inst.result.is_valid() {
                if old_inst.result.index() >= func.values.len() {
                    return None;
                }
                let new_vid = ValueId::from_usize(new_values.len());
                val_map[old_inst.result.index()] = new_vid;
                let old_meta = func.values[old_inst.result.index()];
                new_values.push(ValueMeta {
                    def: new_inst_id.raw(),
                    ty: old_meta.ty,
                    flags: old_meta.flags,
                });
            }
        }
    }

    let map_val = |raw: u32| -> Option<ValueId> {
        let vid = ValueId::new(raw);
        if vid.is_invalid() {
            return None;
        }
        let mapped = *val_map.get(vid.index())?;
        if mapped.is_valid() {
            Some(mapped)
        } else {
            None
        }
    };
    let map_bb = |raw: u32| -> Option<BlockId> {
        let bb = BlockId::new(raw);
        if bb.is_invalid() {
            return None;
        }
        let mapped = *bb_map.get(bb.index())?;
        if mapped.is_valid() {
            Some(mapped)
        } else {
            None
        }
    };

    // 3. Compact & remap structural regions
    let mut region_map = vec![RegionId::INVALID; func.regions.len()];
    let mut kept_regions: Vec<(usize, RegionKind)> = Vec::with_capacity(func.regions.len());
    for (old_idx, reg) in func.regions.iter().enumerate() {
        let remapped_kind = match &reg.kind {
            RegionKind::Loop {
                header,
                latches,
                depth,
            } => {
                let Some(new_hdr) = map_bb(header.raw()) else {
                    continue;
                };
                let new_latches: Vec<BlockId> =
                    latches.iter().filter_map(|l| map_bb(l.raw())).collect();
                if new_latches.is_empty() {
                    continue;
                }
                RegionKind::Loop {
                    header: new_hdr,
                    latches: new_latches,
                    depth: *depth,
                }
            }
            RegionKind::Cold => RegionKind::Cold,
            RegionKind::EhScope {
                pad_inst,
                is_funclet,
            } => {
                if pad_inst.is_invalid() || pad_inst.index() >= inst_map.len() {
                    continue;
                }
                let new_pad = inst_map[pad_inst.index()];
                if new_pad.is_invalid() {
                    continue;
                }
                RegionKind::EhScope {
                    pad_inst: new_pad,
                    is_funclet: *is_funclet,
                }
            }
        };
        let new_rid = RegionId::from_usize(kept_regions.len());
        region_map[old_idx] = new_rid;
        kept_regions.push((old_idx, remapped_kind));
    }

    let resolve_region_ancestor = |mut rid: RegionId| -> RegionId {
        let mut steps = 0;
        while rid.is_valid() && rid.index() < func.regions.len() && steps <= func.regions.len() {
            let mapped = region_map[rid.index()];
            if mapped.is_valid() {
                return mapped;
            }
            rid = func.regions[rid.index()].parent;
            steps += 1;
        }
        RegionId::INVALID
    };

    let new_regions: Vec<Region> = kept_regions
        .into_iter()
        .enumerate()
        .map(|(new_idx, (old_idx, kind))| Region {
            id: RegionId::from_usize(new_idx),
            parent: resolve_region_ancestor(func.regions[old_idx].parent),
            kind,
        })
        .collect();

    // 4. Construct compacted Function in exact print order
    let mut new_func = Function {
        id: func.id,
        name: func.name.clone(),
        sig: func.sig.clone(),
        meta: func.meta.clone(),
        params: new_params,
        blocks: Vec::with_capacity(kept_block_count),
        insts: Vec::with_capacity(next_inst_idx),
        inst_links: Vec::with_capacity(next_inst_idx),
        values: new_values,
        operand_pool: Vec::new(),
        cfg_edges: Vec::new(),
        slots: func.slots.clone(),
        regions: new_regions,
        aux_consts: Vec::new(),
        aux_calls: Vec::new(),
        aux_switches: Vec::new(),
        aux_eh: Vec::new(),
        aux_shuffles: Vec::new(),
        aux_asm: Vec::new(),
        aux_sve: Vec::new(),
        branch_weights: Vec::new(),
        value_ranges: Vec::new(),
        param_deref: func.param_deref.clone(),
        pgo_entry_count: func.pgo_entry_count,
        pgo_block_counts: Vec::new(),
        pgo_edge_counts: Vec::new(),
        pgo_cfg_hash: func.pgo_cfg_hash,
        locs: Vec::new(),
        alias_scopes: None,
    };

    for (old_bb_idx, &keep) in keep_blocks.iter().enumerate() {
        if !keep {
            continue;
        }
        let new_bb = new_func.create_block();
        let old_blk = &func.blocks[old_bb_idx];
        new_func.blocks[new_bb.index()].cold = old_blk.cold;
        new_func.blocks[new_bb.index()].region = resolve_region_ancestor(old_blk.region);
    }

    for (old_bb_idx, &keep) in keep_blocks.iter().enumerate() {
        if !keep {
            continue;
        }
        let old_bb = BlockId::from_usize(old_bb_idx);
        let new_bb = bb_map[old_bb_idx];
        let old_preds = func.block_preds(old_bb);

        for old_inst_id in func.block_insts(old_bb) {
            let old_inst = func.insts[old_inst_id.index()];
            let ops = func.inst_raw_operands(&old_inst);
            let new_res = if old_inst.result.is_valid() {
                val_map[old_inst.result.index()]
            } else {
                ValueId::INVALID
            };

            let new_inst = match old_inst.op {
                Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstVec => {
                    let cd = *func.aux_consts.get(old_inst.ops_start as usize)?;
                    let new_idx = u32::try_from(new_func.aux_consts.len()).ok()?;
                    new_func.aux_consts.push(cd);
                    Inst {
                        op: old_inst.op,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start: new_idx,
                        ops_len: 0,
                        aux: 0,
                    }
                }
                Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::Unreachable
                | Opcode::Trap
                | Opcode::Fence => Inst {
                    op: old_inst.op,
                    flags: old_inst.flags,
                    result: new_res,
                    ops_start: 0,
                    ops_len: 0,
                    aux: old_inst.aux,
                },
                Opcode::Phi => {
                    let mut words = Vec::with_capacity(ops.len());
                    let mut i = 0;
                    while i + 1 < ops.len() {
                        let pred_bb = BlockId::new(ops[i]);
                        let val_raw = ops[i + 1];
                        if pred_bb.is_valid()
                            && pred_bb.index() < keep_blocks.len()
                            && keep_blocks[pred_bb.index()]
                            && old_preds.contains(&pred_bb)
                        {
                            words.push(map_bb(pred_bb.raw())?.raw());
                            words.push(map_val(val_raw)?.raw());
                        }
                        i += 2;
                    }
                    let (ops_start, ops_len) = new_func.push_operands(&words);
                    Inst {
                        op: Opcode::Phi,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                Opcode::Jump => {
                    let target = map_bb(*ops.first()?)?;
                    let (ops_start, ops_len) = new_func.push_operands(&[target.raw()]);
                    Inst {
                        op: Opcode::Jump,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                Opcode::Branch => {
                    if ops.len() < 3 {
                        return None;
                    }
                    let c = map_val(ops[0])?;
                    let t = map_bb(ops[1])?;
                    let e = map_bb(ops[2])?;
                    let (ops_start, ops_len) = new_func.push_operands(&[c.raw(), t.raw(), e.raw()]);
                    Inst {
                        op: Opcode::Branch,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                Opcode::Switch => {
                    if ops.len() < 2 {
                        return None;
                    }
                    let scrut = map_val(ops[0])?;
                    let def_bb = map_bb(ops[1])?;
                    let old_sw = func.aux_switches.get(old_inst.aux as usize)?;
                    let mut new_cases = Vec::with_capacity(old_sw.cases.len());
                    for &(k, bb) in &old_sw.cases {
                        new_cases.push((k, map_bb(bb.raw())?));
                    }
                    let aux = u16::try_from(new_func.aux_switches.len()).ok()?;
                    new_func.aux_switches.push(SwitchData { cases: new_cases });
                    let (ops_start, ops_len) = new_func.push_operands(&[scrut.raw(), def_bb.raw()]);
                    Inst {
                        op: Opcode::Switch,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux,
                    }
                }
                Opcode::Call | Opcode::IndirectCall | Opcode::TailCall => {
                    let old_cd = func.aux_calls.get(old_inst.aux as usize)?;
                    let new_funclet = match old_cd.funclet {
                        Some(fv) => Some(map_val(fv.raw())?),
                        None => None,
                    };
                    let aux = u16::try_from(new_func.aux_calls.len()).ok()?;
                    new_func.aux_calls.push(CallData {
                        target: old_cd.target.clone(),
                        fixed_arg_count: old_cd.fixed_arg_count,
                        funclet: new_funclet,
                    });
                    let mut words = Vec::with_capacity(ops.len());
                    for &w in ops {
                        words.push(map_val(w)?.raw());
                    }
                    let (ops_start, ops_len) = new_func.push_operands(&words);
                    Inst {
                        op: old_inst.op,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux,
                    }
                }
                Opcode::Invoke => {
                    if ops.len() < 2 {
                        return None;
                    }
                    let old_cd = func.aux_calls.get(old_inst.aux as usize)?;
                    let new_funclet = match old_cd.funclet {
                        Some(fv) => Some(map_val(fv.raw())?),
                        None => None,
                    };
                    let aux = u16::try_from(new_func.aux_calls.len()).ok()?;
                    new_func.aux_calls.push(CallData {
                        target: old_cd.target.clone(),
                        fixed_arg_count: old_cd.fixed_arg_count,
                        funclet: new_funclet,
                    });
                    let mut words = Vec::with_capacity(ops.len());
                    words.push(map_bb(ops[0])?.raw());
                    words.push(map_bb(ops[1])?.raw());
                    for &w in &ops[2..] {
                        words.push(map_val(w)?.raw());
                    }
                    let (ops_start, ops_len) = new_func.push_operands(&words);
                    Inst {
                        op: Opcode::Invoke,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux,
                    }
                }
                Opcode::LandingPad => {
                    let old_eh = func.aux_eh.get(old_inst.aux as usize)?.clone();
                    let aux = u16::try_from(new_func.aux_eh.len()).ok()?;
                    new_func.aux_eh.push(old_eh);
                    Inst {
                        op: Opcode::LandingPad,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start: 0,
                        ops_len: 0,
                        aux,
                    }
                }
                Opcode::CatchSwitch => {
                    let EhAux::CatchSwitch {
                        parent_pad,
                        handlers,
                        unwind_dest,
                    } = func.aux_eh.get(old_inst.aux as usize)?
                    else {
                        return None;
                    };
                    let new_parent = match parent_pad {
                        Some(pv) => Some(map_val(pv.raw())?),
                        None => None,
                    };
                    let mut new_handlers = Vec::with_capacity(handlers.len());
                    for &h in handlers {
                        new_handlers.push(map_bb(h.raw())?);
                    }
                    let new_unwind = match unwind_dest {
                        Some(u) => Some(map_bb(u.raw())?),
                        None => None,
                    };
                    let aux = u16::try_from(new_func.aux_eh.len()).ok()?;
                    new_func.aux_eh.push(EhAux::CatchSwitch {
                        parent_pad: new_parent,
                        handlers: new_handlers,
                        unwind_dest: new_unwind,
                    });
                    Inst {
                        op: Opcode::CatchSwitch,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start: 0,
                        ops_len: 0,
                        aux,
                    }
                }
                Opcode::CatchRet => {
                    if ops.len() < 2 {
                        return None;
                    }
                    let pad = map_val(ops[0])?;
                    let target = map_bb(ops[1])?;
                    let (ops_start, ops_len) = new_func.push_operands(&[pad.raw(), target.raw()]);
                    Inst {
                        op: Opcode::CatchRet,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                Opcode::CleanupRet => {
                    if ops.is_empty() {
                        return None;
                    }
                    let pad = map_val(ops[0])?;
                    let words = if old_inst.flags.contains(InstFlags::HAS_UNWIND_DEST) {
                        if ops.len() < 2 {
                            return None;
                        }
                        vec![pad.raw(), map_bb(ops[1])?.raw()]
                    } else {
                        vec![pad.raw()]
                    };
                    let (ops_start, ops_len) = new_func.push_operands(&words);
                    Inst {
                        op: Opcode::CleanupRet,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd => {
                    let (ops_start, ops_len) = new_func.push_operands(ops);
                    Inst {
                        op: old_inst.op,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: old_inst.aux,
                    }
                }
                Opcode::Load | Opcode::AtomicLoad => {
                    if ops.len() < 2 {
                        return None;
                    }
                    let p = map_val(ops[0])?;
                    let (ops_start, ops_len) = new_func.push_operands(&[p.raw(), ops[1]]);
                    Inst {
                        op: old_inst.op,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: old_inst.aux,
                    }
                }
                Opcode::Store
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicNotify => {
                    if ops.len() < 3 {
                        return None;
                    }
                    let p = map_val(ops[0])?;
                    let v = map_val(ops[1])?;
                    let (ops_start, ops_len) = new_func.push_operands(&[p.raw(), v.raw(), ops[2]]);
                    Inst {
                        op: old_inst.op,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: old_inst.aux,
                    }
                }
                Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicCmpXchg
                | Opcode::AtomicWait
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore => {
                    if ops.len() < 4 {
                        return None;
                    }
                    let v0 = map_val(ops[0])?;
                    let v1 = map_val(ops[1])?;
                    let v2 = map_val(ops[2])?;
                    let (ops_start, ops_len) =
                        new_func.push_operands(&[v0.raw(), v1.raw(), v2.raw(), ops[3]]);
                    Inst {
                        op: old_inst.op,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: old_inst.aux,
                    }
                }
                Opcode::VecShuffle => {
                    if ops.len() < 2 {
                        return None;
                    }
                    let a = map_val(ops[0])?;
                    let b = map_val(ops[1])?;
                    let sm = *func.aux_shuffles.get(old_inst.aux as usize)?;
                    let aux = u16::try_from(new_func.aux_shuffles.len()).ok()?;
                    new_func.aux_shuffles.push(sm);
                    let (ops_start, ops_len) = new_func.push_operands(&[a.raw(), b.raw()]);
                    Inst {
                        op: Opcode::VecShuffle,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux,
                    }
                }
                Opcode::SveOp => {
                    let sve = func.aux_sve.get(old_inst.aux as usize)?.clone();
                    let aux = u16::try_from(new_func.aux_sve.len()).ok()?;
                    new_func.aux_sve.push(sve);
                    let mut words = Vec::with_capacity(ops.len());
                    for &w in ops {
                        words.push(map_val(w)?.raw());
                    }
                    let (ops_start, ops_len) = new_func.push_operands(&words);
                    Inst {
                        op: Opcode::SveOp,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux,
                    }
                }
                Opcode::InlineAsm | Opcode::InlineAsmBr => {
                    let old_asm = func.aux_asm.get(old_inst.aux as usize)?;
                    let mut new_ops = Vec::with_capacity(old_asm.operands.len());
                    for op in &old_asm.operands {
                        new_ops.push(match op {
                            AsmOperandKind::In { constraint, value } => AsmOperandKind::In {
                                constraint: constraint.clone(),
                                value: map_val(value.raw())?,
                            },
                            AsmOperandKind::Out { constraint, ty } => AsmOperandKind::Out {
                                constraint: constraint.clone(),
                                ty: *ty,
                            },
                            AsmOperandKind::InOut {
                                constraint,
                                in_value,
                                out_ty,
                            } => AsmOperandKind::InOut {
                                constraint: constraint.clone(),
                                in_value: map_val(in_value.raw())?,
                                out_ty: *out_ty,
                            },
                            AsmOperandKind::LateOut { constraint, ty } => AsmOperandKind::LateOut {
                                constraint: constraint.clone(),
                                ty: *ty,
                            },
                            AsmOperandKind::InLateOut {
                                constraint,
                                in_value,
                                out_ty,
                            } => AsmOperandKind::InLateOut {
                                constraint: constraint.clone(),
                                in_value: map_val(in_value.raw())?,
                                out_ty: *out_ty,
                            },
                            AsmOperandKind::Sym(g) => AsmOperandKind::Sym(*g),
                            AsmOperandKind::Const(c) => AsmOperandKind::Const(*c),
                            AsmOperandKind::Label(idx) => AsmOperandKind::Label(*idx),
                        });
                    }
                    let aux = u16::try_from(new_func.aux_asm.len()).ok()?;
                    new_func.aux_asm.push(AsmData {
                        template: old_asm.template.clone(),
                        operands: new_ops,
                        clobbers: old_asm.clobbers.clone(),
                        options: old_asm.options,
                    });
                    let (ops_start, ops_len) = if old_inst.op == Opcode::InlineAsmBr {
                        let (&ft, labels) = ops.split_first()?;
                        let mut words = Vec::with_capacity(ops.len());
                        let ft_bb = BlockId::new(ft);
                        words.push(if ft_bb.is_valid() {
                            map_bb(ft)?.raw()
                        } else {
                            BlockId::INVALID.raw()
                        });
                        for &lbl in labels {
                            words.push(map_bb(lbl)?.raw());
                        }
                        new_func.push_operands(&words)
                    } else {
                        (0, 0)
                    };
                    Inst {
                        op: old_inst.op,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux,
                    }
                }
                Opcode::ExtractResult
                | Opcode::Return
                | Opcode::Resume
                | Opcode::CatchPad
                | Opcode::CleanupPad
                | Opcode::Prefetch
                | Opcode::Add
                | Opcode::Sub
                | Opcode::Mul
                | Opcode::Neg
                | Opcode::SDiv
                | Opcode::UDiv
                | Opcode::SRem
                | Opcode::URem
                | Opcode::AddOverflow
                | Opcode::SubOverflow
                | Opcode::MulOverflow
                | Opcode::AddCarry
                | Opcode::SubBorrow
                | Opcode::And
                | Opcode::Or
                | Opcode::Xor
                | Opcode::Not
                | Opcode::Shl
                | Opcode::LShr
                | Opcode::AShr
                | Opcode::Rotl
                | Opcode::Rotr
                | Opcode::Clz
                | Opcode::Ctz
                | Opcode::Popcnt
                | Opcode::Bswap
                | Opcode::BitRev
                | Opcode::ICmp
                | Opcode::Select
                | Opcode::Trunc
                | Opcode::ZExt
                | Opcode::SExt
                | Opcode::PtrToInt
                | Opcode::IntToPtr
                | Opcode::Bitcast
                | Opcode::FAdd
                | Opcode::FSub
                | Opcode::FMul
                | Opcode::FDiv
                | Opcode::FRem
                | Opcode::FNeg
                | Opcode::FAbs
                | Opcode::FSqrt
                | Opcode::FMin
                | Opcode::FMax
                | Opcode::FCeil
                | Opcode::FFloor
                | Opcode::FTrunc
                | Opcode::FRound
                | Opcode::FCopySign
                | Opcode::Fma
                | Opcode::FCmp
                | Opcode::FPTrunc
                | Opcode::FPExt
                | Opcode::SIToFP
                | Opcode::UIToFP
                | Opcode::FPToSI
                | Opcode::FPToUI
                | Opcode::FPToSISat
                | Opcode::FPToUISat
                | Opcode::PtrOffset
                | Opcode::VecSplat
                | Opcode::VecExtractLane
                | Opcode::VecInsertLane
                | Opcode::VecSwizzle
                | Opcode::VecReduceAdd
                | Opcode::VecReduceMin
                | Opcode::VecReduceMax
                | Opcode::VecReduceUMin
                | Opcode::VecReduceUMax
                | Opcode::VecReduceAnd
                | Opcode::VecReduceOr
                | Opcode::VecReduceXor
                | Opcode::VecPopcnt
                | Opcode::VecAddSatS
                | Opcode::VecAddSatU
                | Opcode::VecSubSatS
                | Opcode::VecSubSatU
                | Opcode::VecSDot
                | Opcode::VecUDot
                | Opcode::VecSadZero
                | Opcode::VecMovemask
                | Opcode::VecSelect
                | Opcode::MemSize
                | Opcode::MemGrow
                | Opcode::WasmSimd
                | Opcode::VaStart => {
                    let mut words = Vec::with_capacity(ops.len());
                    for &w in ops {
                        words.push(map_val(w)?.raw());
                    }
                    let (ops_start, ops_len) = new_func.push_operands(&words);
                    Inst {
                        op: old_inst.op,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: old_inst.aux,
                    }
                }
            };

            new_func.append_inst(new_bb, new_inst);
        }
    }

    for &(old_bb, tw, fw) in &func.branch_weights {
        if let Some(new_bb) = map_bb(old_bb.raw()) {
            let last = new_func.blocks[new_bb.index()].last_inst;
            if last.is_valid() && new_func.insts[last.index()].op == Opcode::Branch {
                new_func.branch_weights.push((new_bb, tw, fw));
            }
        }
    }
    for &(old_val, range) in &func.value_ranges {
        if let Some(new_val) = map_val(old_val.raw()) {
            new_func.value_ranges.push((new_val, range));
        }
    }

    new_func.recompute_cfg();
    Some(new_func)
}

/// Compacts all arenas of `func` while keeping all existing blocks.
fn compact_function(func: &Function) -> Option<Function> {
    let keep = vec![true; func.blocks.len()];
    compact_function_with_blocks(func, &keep)
}

/// Deterministic test-case reducer that simplifies a [`Module`] while preserving
/// both [`verify_module`] validity and a user-supplied failure predicate `pred`.
///
/// Every reduced module's arenas are densely compacted in canonical print order so
/// `parse_module(&print_module(&reduced)) == Ok(reduced)` holds unconditionally.
pub fn reduce_module<F>(module: &Module, mut pred: F) -> Module
where
    F: FnMut(&Module) -> bool,
{
    let mut best = module.clone();
    if verify_module(&best).is_err() || !pred(&best) {
        return best;
    }

    // Ensure initial module is canonically compacted when valid
    {
        let mut compacted = best.clone();
        let mut all_ok = true;
        for f in &mut compacted.functions {
            f.recompute_cfg();
            if let Some(cf) = compact_function(f) {
                *f = cf;
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok && verify_module(&compacted).is_ok() && pred(&compacted) {
            best = compacted;
        }
    }

    // Iteratively prune unreachable blocks, simplify conditional branches, and remove unused instructions
    let mut changed = true;
    while changed {
        changed = false;

        // 1. Prune unreachable blocks
        for fn_idx in 0..best.functions.len() {
            let reach = reachable_blocks(&best.functions[fn_idx]);
            if reach.iter().any(|&r| !r)
                && let Some(cf) = compact_function_with_blocks(&best.functions[fn_idx], &reach)
            {
                let mut candidate = best.clone();
                candidate.functions[fn_idx] = cf;
                if verify_module(&candidate).is_ok() && pred(&candidate) {
                    best = candidate;
                    changed = true;
                    break;
                }
            }
        }
        if changed {
            continue;
        }

        // 2. Try folding conditional branches (`Branch(c, t, e)` -> `Jump(t)` / `Jump(e)`)
        'branch_fold: for fn_idx in 0..best.functions.len() {
            let num_blocks = best.functions[fn_idx].blocks.len();
            for bb_idx in 0..num_blocks {
                let last = best.functions[fn_idx].blocks[bb_idx].last_inst;
                if last.is_invalid() {
                    continue;
                }
                let inst = best.functions[fn_idx].insts[last.index()];
                if inst.op != Opcode::Branch {
                    continue;
                }
                let ops = best.functions[fn_idx].inst_raw_operands(&inst);
                if ops.len() < 3 {
                    continue;
                }
                let targets = [BlockId::new(ops[1]), BlockId::new(ops[2])];
                for target in targets {
                    let mut cand_fn = best.functions[fn_idx].clone();
                    let (ops_start, ops_len) = cand_fn.push_operands(&[target.raw()]);
                    cand_fn.insts[last.index()] = Inst {
                        op: Opcode::Jump,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start,
                        ops_len,
                        aux: 0,
                    };
                    cand_fn.recompute_cfg();
                    let reach = reachable_blocks(&cand_fn);
                    if let Some(cf) = compact_function_with_blocks(&cand_fn, &reach) {
                        let mut candidate = best.clone();
                        candidate.functions[fn_idx] = cf;
                        if verify_module(&candidate).is_ok() && pred(&candidate) {
                            best = candidate;
                            changed = true;
                            break 'branch_fold;
                        }
                    }
                }
            }
        }
        if changed {
            continue;
        }

        // 3. Remove unused non-terminator, non-Phi, non-EH-pad instructions and compact arenas
        'inst_trim: for fn_idx in 0..best.functions.len() {
            let num_blocks = best.functions[fn_idx].blocks.len();
            for bb_idx in 0..num_blocks {
                let bb = BlockId::from_usize(bb_idx);
                let inst_ids: Vec<_> = best.functions[fn_idx].block_insts(bb).collect();
                for inst_id in inst_ids.into_iter().rev() {
                    let inst = best.functions[fn_idx].insts[inst_id.index()];
                    if inst.op.is_terminator() || inst.op == Opcode::Phi || inst.op.is_eh_pad() {
                        continue;
                    }
                    let mut cand_fn = best.functions[fn_idx].clone();
                    cand_fn.unlink_inst(inst_id);
                    cand_fn.recompute_cfg();
                    if let Some(cf) = compact_function(&cand_fn) {
                        let mut candidate = best.clone();
                        candidate.functions[fn_idx] = cf;
                        if verify_module(&candidate).is_ok() && pred(&candidate) {
                            best = candidate;
                            changed = true;
                            break 'inst_trim;
                        }
                    }
                }
            }
        }
    }

    best
}
