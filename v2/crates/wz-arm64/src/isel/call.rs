//! Call lowering (direct, indirect, tail-as-call, variadic, byval, sret, stack args).

use wz_ir::{AbiExt, CallTarget, Inst, Opcode, ParamKind, Signature, TypeId, ValueId};
use wz_regalloc::{Constraint, Operand, PReg, VReg};

use super::mem::Addr;
use super::{HelperId, Lower, int_bits};
use crate::CodegenError;
use crate::abi::{self, ArgLoc, Part, type_parts};
use crate::enc::{FpMemSize, FpSize, LdStOp, SymRef};
use crate::regs::px;
use crate::vcode::{CallTgt, MBase, MKind, MemOp, OpList, def_fixed, use_fixed};

impl Lower<'_> {
    /// Emits `bl sym` with fixed argument registers; returns fresh vregs for `rets`.
    pub(crate) fn call_helper(&mut self, sym: SymRef, args: Vec<(VReg, PReg)>, rets: &[PReg]) -> Vec<VReg> {
        let args = self.dedup_fixed(args);
        let mut o = OpList::default();
        for (v, p) in args {
            o.raw(use_fixed(v, p));
        }
        let mut out = Vec::with_capacity(rets.len());
        for &p in rets {
            let v = self.new_vreg_for_preg(p);
            o.raw(def_fixed(v, p));
            out.push(v);
        }
        o.clobbers = Some(self.call_clobber_set());
        self.emit(MKind::Call { tgt: CallTgt::Sym(sym) }, o);
        out
    }

    pub(crate) fn lower_call_inst(&mut self, inst: &Inst) -> Result<(), CodegenError> {
        let f = self.f;
        let ops = f.inst_raw_operands(inst);
        let is_invoke = inst.op == Opcode::Invoke;
        // `invoke` operands: `[normal_bb, unwind_bb, (callee_ptr,) args...]`.
        let ops = if is_invoke {
            if ops.len() < 2 {
                return Err(CodegenError::new("wz-arm64: malformed invoke".into()));
            }
            &ops[2..]
        } else {
            ops
        };
        let cd = f
            .aux_calls
            .get(inst.aux as usize)
            .ok_or_else(|| CodegenError::new("wz-arm64: call without call data".into()))?;
        self.check_seh_funclet_token(cd.funclet)?;
        let (tgt, sig, arg_words): (CallTarget, &Signature, &[u32]) = match &cd.target {
            CallTarget::Direct(fid) => {
                let sig = self
                    .mi
                    .m
                    .func_signature(*fid)
                    .ok_or_else(|| CodegenError::new("wz-arm64: call to unknown function".into()))?;
                (CallTarget::Direct(*fid), sig, ops)
            }
            CallTarget::Indirect(sig) => (CallTarget::Indirect(sig.clone()), sig, &ops[1..]),
        };
        let args: Vec<ValueId> = arg_words.iter().map(|&w| ValueId::new(w)).collect();
        let fixed = cd.fixed_arg_count.map_or(sig.params.len(), usize::from);
        let arg_tys: Vec<TypeId> = args.iter().map(|&a| self.ty(a)).collect();
        // Inline direct non-weak extern `memcpy(dst, src, const_len <= 16)` calls at -O2/-O3
        // (e.g. `Value::serialize` copying 4B `"true"` / 5B `"false"`).
        if !is_invoke
            && inst.op == Opcode::Call
            && !sig.variadic
            && sig.params.len() == 3
            && args.len() == 3
            && matches!(
                self.opt_level,
                wz_target::OptLevel::Default | wz_target::OptLevel::Aggressive
            )
            && matches!(
                self.f.meta.opt_level,
                wz_ir::OptLevel::Default | wz_ir::OptLevel::Aggressive
            )
            && matches!(arg_tys[0], TypeId::PTR)
            && matches!(arg_tys[1], TypeId::PTR)
            && arg_tys[2] == TypeId::I64
            && (sig.returns.is_empty() || sig.returns.as_slice() == [TypeId::PTR])
            && (0..3).all(|i| matches!(sig.param_attr(i).kind, ParamKind::Plain))
            && let CallTarget::Direct(fid) = &tgt
            && self.mi.dllimport_func_sym(*fid).is_none()
            && let Some(wz_ir::FuncEntry::Extern(ei)) = self.mi.m.func_index.get(fid.index())
            && let Some(ext) = self.mi.m.extern_funcs.get(*ei as usize)
            && !matches!(
                ext.linkage,
                wz_ir::Linkage::WeakAny | wz_ir::Linkage::LinkOnceAny | wz_ir::Linkage::Common
            )
            && ext.name == "memcpy"
            && let Some(n) = self.const_int(args[2])
            && n <= 16
        {
            self.lower_memcpy(false, args[0], args[1], args[2], false)?;
            if inst.result.is_valid() && !sig.returns.is_empty() {
                self.alias(inst.result, args[0])?;
            }
            return Ok(());
        }
        let plan = abi::plan_args_for_os(self.mi.m.target.os, sig, &arg_tys, fixed)?;
        let rets = abi::plan_rets(&sig.returns)?;

        // Argument values (byval copies first: they may call memcpy).
        let mut arg_regs: Vec<Vec<VReg>> = Vec::with_capacity(args.len());
        let mut has_byval = false;
        for (i, &a) in args.iter().enumerate() {
            let attr = if i < sig.params.len() { sig.param_attr(i) } else { Default::default() };
            let mut regs = self.regs(a)?;
            if let ParamKind::ByVal { size, align } = attr.kind {
                has_byval = true;
                let obj = self.new_frame_obj(size, align.max(1));
                let tmp = self.frame_addr(obj, 0);
                if size > 0 {
                    if u64::from(size) <= 64 {
                        let mut o = OpList::default();
                        o.raw(Operand::Use(tmp, Constraint::AnyReg));
                        o.raw(Operand::Use(regs[0], Constraint::AnyReg));
                        if size >= 32 {
                            for _ in 0..2 {
                                let q = self.new_f();
                                o.raw(Operand::EarlyClobber(q, Constraint::AnyReg));
                            }
                        }
                        self.emit(MKind::InlineCopy { len: size, overlap: false }, o);
                    } else {
                        let len = self.iconst(u64::from(size));
                        let sym = self.mi.helper(HelperId::Memcpy);
                        self.call_helper(sym, vec![(tmp, px(0)), (regs[0], px(1)), (len, px(2))], &[]);
                    }
                }
                regs = vec![self.frame_addr(obj, 0)];
            } else if attr.ext == AbiExt::Sext
                && let Some(b) = int_bits(arg_tys[i])
                && b < 32
            {
                regs[0] = self.sext_from(regs[0], b);
            }
            arg_regs.push(regs);
        }

        // Stack arguments.
        self.out_args = self.out_args.max(plan.stack_size);
        let mut reg_uses: Vec<(VReg, PReg)> = Vec::new();
        let is_win_va = self.mi.m.target.os == wz_target::Os::Windows
            && sig.calling_conv != wz_target::CallingConv::EfiApi;
        for (i, locs) in plan.args.iter().enumerate() {
            let parts = type_parts(arg_tys[i])?;
            let parts = if matches!(locs.as_slice(), [ArgLoc::Reg(_)]) && parts.len() != 1 {
                vec![Part::Gpr]
            } else {
                parts
            };
            // Windows ARM64 variadic SIMD vectors (`v128`/`v256`/`v512`) split each 128-bit
            // chunk into two 8-byte GPR / stack slots.
            if !parts.is_empty()
                && parts.iter().all(|p| *p == Part::Vec)
                && locs.len() == parts.len() * 2
            {
                for (chunk, &v) in arg_regs[i].iter().enumerate() {
                    let (lo, hi) = self.vec128_to_gpr_pair(v);
                    for (half_reg, loc) in [(lo, locs[chunk * 2]), (hi, locs[chunk * 2 + 1])] {
                        match loc {
                            ArgLoc::Reg(p) => reg_uses.push((half_reg, p)),
                            ArgLoc::Stack { off, .. } => {
                                let addr = Addr {
                                    base: MBase::OutArg,
                                    reg: None,
                                    off: i64::from(off),
                                };
                                self.mem(false, MemOp::Int(LdStOp::StrX), half_reg, &addr, 0);
                            }
                        }
                    }
                }
                continue;
            }
            for (k, loc) in locs.iter().enumerate() {
                let r = arg_regs[i][k];
                let part = parts.get(k).copied().unwrap_or(Part::Gpr);
                match *loc {
                    ArgLoc::Reg(p) => {
                        if let Part::Fp(sz) = part
                            && !crate::regs::is_vec(p)
                        {
                            let g = self.fp_to_gpr_bits(sz, r);
                            reg_uses.push((g, p));
                        } else {
                            reg_uses.push((r, p));
                        }
                    }
                    ArgLoc::Stack { off, size } => {
                        if let Part::Fp(sz) = part
                            && is_win_va
                            && (sig.variadic || i >= fixed)
                        {
                            let g = self.fp_to_gpr_bits(sz, r);
                            let addr = Addr {
                                base: MBase::OutArg,
                                reg: None,
                                off: i64::from(off),
                            };
                            self.mem(false, MemOp::Int(LdStOp::StrX), g, &addr, 0);
                            continue;
                        }
                        let op = match (part, size) {
                            (Part::Fp(FpSize::S), 4) => MemOp::Fp(FpMemSize::S),
                            (Part::Fp(FpSize::S), _) => {
                                return Err(CodegenError::unsupported("variadic f32 argument (promote to f64)"));
                            }
                            (Part::Fp(FpSize::H), 2) => MemOp::Fp(FpMemSize::H),
                            (Part::Fp(FpSize::H), _) => {
                                return Err(CodegenError::unsupported("variadic f16 argument (promote to f64)"));
                            }
                            (Part::Fp(_), _) => MemOp::Fp(FpMemSize::D),
                            (Part::Vec, _) => MemOp::Fp(FpMemSize::Q),
                            (Part::Gpr, 1) => MemOp::Int(LdStOp::Strb),
                            (Part::Gpr, 2) => MemOp::Int(LdStOp::Strh),
                            (Part::Gpr, 4) => MemOp::Int(LdStOp::StrW),
                            (Part::Gpr, _) => MemOp::Int(LdStOp::StrX),
                            (Part::ScalableVec | Part::Predicate, _) => {
                                return Err(CodegenError::unsupported("scalable SVE stack argument"));
                            }
                        };
                        let addr = Addr {
                            base: MBase::OutArg,
                            reg: None,
                            off: i64::from(off),
                        };
                        self.mem(false, op, r, &addr, 0);
                    }
                }
            }
        }

        // True sibling tail call (`b sym` / `br x9` after epilogue teardown) when the
        // callee uses no outgoing stack arguments or byval temporaries and returns the
        // exact same signature/extension as the caller.
        let caller_cc = self.f.sig.calling_conv;
        let same_csr_abi = crate::regs::callee_saved_reg_set_for_cc(caller_cc)
            == crate::regs::callee_saved_reg_set_for_cc(sig.calling_conv)
            && crate::regs::callee_saved_vregs_are_128bit(caller_cc)
                == crate::regs::callee_saved_vregs_are_128bit(sig.calling_conv);
        let indirect_ok = matches!(tgt, CallTarget::Direct(_))
            || !crate::regs::callee_saved_gprs_for_cc(caller_cc).contains(&9);
        let can_sibling_tail_call = inst.op == Opcode::TailCall
            && self.seh.is_none()
            && plan.stack_size == 0
            && !has_byval
            && !matches!(self.f.meta.calling_conv, wz_target::CallingConv::Naked)
            && same_csr_abi
            && indirect_ok
            && self.f.sig.returns == sig.returns
            && (0..sig.returns.len()).all(|k| self.f.sig.ret_attr(k).ext == sig.ret_attr(k).ext);
        let direct_call_tgt = |fid: wz_ir::FuncId| {
            if let Some(imp) = self.mi.dllimport_func_sym(fid) {
                CallTgt::CoffIat(imp)
            } else {
                CallTgt::Sym(self.mi.func_syms[fid.index()])
            }
        };
        if can_sibling_tail_call {
            let mut o = OpList::default();
            let (call_tgt, all_uses) = match tgt {
                CallTarget::Direct(fid) => (direct_call_tgt(fid), self.dedup_fixed(reg_uses)),
                CallTarget::Indirect(_) => {
                    let callee = self.reg(ValueId::new(ops[0]))?;
                    // Pin indirect callee to caller-saved `x9` (not an arg reg `x0..x8`
                    // and untouched by epilogue teardown).
                    let mut combined = Vec::with_capacity(reg_uses.len() + 1);
                    combined.push((callee, px(9)));
                    combined.extend(reg_uses);
                    (CallTgt::Reg, self.dedup_fixed(combined))
                }
            };
            for (v, p) in all_uses {
                o.raw(use_fixed(v, p));
            }
            self.emit(MKind::TailCall { tgt: call_tgt }, o);
            return Ok(());
        }

        // The call itself.
        let reg_uses = self.dedup_fixed(reg_uses);
        let (call_tgt, callee_vreg) = match tgt {
            CallTarget::Direct(fid) => (direct_call_tgt(fid), None),
            CallTarget::Indirect(_) => (CallTgt::Reg, Some(self.reg(ValueId::new(ops[0]))?)),
        };
        let mut clobbers = self.call_clobber_set_for_sig(sig);
        for regs in &rets {
            for &p in regs {
                clobbers.insert(p);
            }
        }

        if is_invoke {
            if self.mi.m.target.os == wz_target::Os::Linux {
                // libgcc's unwinder restores only the C convention's callee-saved registers
                // before it enters a landing pad.
                clobbers = clobbers.union(self.call_clobber_set());
            }
            if self.seh.is_some() {
                return self.lower_seh_invoke(inst, call_tgt, callee_vreg, reg_uses, clobbers, sig, rets);
            }
            if self.mi.m.target.uses_msvc_seh() {
                return Err(CodegenError::unsupported("Itanium invoke on Windows MSVC COFF"));
            }
            let mut o = OpList::default();
            if let Some(callee) = callee_vreg {
                o.raw(Operand::Use(callee, Constraint::AnyReg));
            }
            for (v, p) in reg_uses {
                o.raw(use_fixed(v, p));
            }
            // The call terminates the block; results are defined at the head of the
            // normal-edge block, the exception at the head of the unwind-edge block.
            let raw = f.inst_raw_operands(inst);
            let (normal_ir, unwind_ir) = (wz_ir::BlockId::new(raw[0]), wz_ir::BlockId::new(raw[1]));
            let (normal, unwind) = (self.edge(normal_ir), self.edge(unwind_ir));
            o.clobbers = Some(clobbers);
            self.emit(
                MKind::Invoke {
                    tgt: call_tgt,
                    normal,
                    unwind,
                    unwind_ir,
                },
                o,
            );
            let result = (inst.result.is_valid() && !sig.returns.is_empty()).then_some(inst.result);
            self.add_entry_action(
                normal,
                super::EntryAction::CallResults {
                    rets,
                    ret_tys: sig.returns.clone(),
                    ret_exts: (0..sig.returns.len()).map(|k| sig.ret_attr(k).ext).collect(),
                    result,
                },
            );
            self.add_entry_action(unwind, super::EntryAction::LandingPad { pad: unwind_ir });
            return Ok(());
        }

        let mut o = OpList::default();
        if let Some(callee) = callee_vreg {
            o.raw(Operand::Use(callee, Constraint::AnyReg));
        }
        for (v, p) in reg_uses {
            o.raw(use_fixed(v, p));
        }

        let mut results: Vec<VReg> = Vec::new();
        for regs in &rets {
            for &p in regs {
                let v = self.new_vreg_for_preg(p);
                o.raw(def_fixed(v, p));
                results.push(v);
            }
        }
        o.clobbers = Some(clobbers);
        self.emit(MKind::Call { tgt: call_tgt }, o);
        let ret_exts: Vec<AbiExt> = (0..sig.returns.len()).map(|k| sig.ret_attr(k).ext).collect();
        let result = inst.result.is_valid().then_some(inst.result);
        let canon = self.call_results_for_use(result, &results, &sig.returns, &ret_exts)?;

        if inst.op == Opcode::TailCall {
            // Tail call lowered as call + return of the callee's results.
            let mut per = Vec::with_capacity(sig.returns.len());
            let mut it = canon.into_iter();
            for &rty in &sig.returns {
                let n = type_parts(rty)?.len();
                per.push(it.by_ref().take(n).collect());
            }
            self.emit_ret(per)?;
            return Ok(());
        }
        if inst.result.is_valid() && !sig.returns.is_empty() {
            self.set(inst.result, canon);
        }
        Ok(())
    }

    /// A branch on a scalar i1 reads bit zero with TBZ/TBNZ. Only in this
    /// single-use case may the ABI's unspecified upper bits reach the consumer.
    pub(super) fn call_results_for_use(
        &mut self,
        result: Option<ValueId>,
        results: &[VReg],
        ret_tys: &[TypeId],
        ret_exts: &[AbiExt],
    ) -> Result<Vec<VReg>, CodegenError> {
        if !self.is_o0 && ret_tys == [TypeId::I1]
            && let Some(v) = result
            && self.use_count(v) == 1
            && let Some(bb) = self.cfg.blocks[self.cur as usize].ir
            && let Some(term) = self.f.insts.get(self.f.blocks[bb.index()].last_inst.index())
            && term.op == Opcode::Branch
            && self.f.inst_raw_operands(term).first() == Some(&v.raw())
        {
            return Ok(results.to_vec());
        }
        self.canon_call_results(results, ret_tys, ret_exts)
    }

    /// Canonicalizes narrow integer call results (their upper bits are unspecified
    /// unless guaranteed zero-extended by `AbiExt::Zext` for `< 32`-bit values).
    pub(crate) fn canon_call_results(
        &mut self,
        results: &[VReg],
        ret_tys: &[TypeId],
        ret_exts: &[AbiExt],
    ) -> Result<Vec<VReg>, CodegenError> {
        let mut k = 0;
        let mut canon = Vec::with_capacity(results.len());
        for (i, &rty) in ret_tys.iter().enumerate() {
            let n = type_parts(rty)?.len();
            let skip_zext = ret_exts.get(i).copied() == Some(AbiExt::Zext);
            for j in 0..n {
                let r = results[k + j];
                let r = match int_bits(rty) {
                    // `AbiExt::Zext` guarantees bits `31..b` are zero, NOT bits `63..32`;
                    // emit `mov wD, wR` (`zext_from(r, 32)`) instead of `and #mask` to
                    // clear bits `63..32` cheaply while upholding 64-bit canonicalization.
                    Some(b) if b < 32 && skip_zext => self.zext_from(r, 32),
                    Some(b) if b < 64 => self.zext_from(r, b),
                    _ => r,
                };
                canon.push(r);
            }
            k += n;
        }
        Ok(canon)
    }
}

#[cfg(test)]
mod tests;
