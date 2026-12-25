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
            let v = if crate::regs::is_vec(p) { self.new_f() } else { self.new_g() };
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
        if cd.funclet.is_some() {
            return Err(CodegenError::unsupported("funclet call (Windows SEH)"));
        }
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
        for (i, locs) in plan.args.iter().enumerate() {
            let parts = type_parts(arg_tys[i])?;
            let parts = if matches!(locs.as_slice(), [ArgLoc::Reg(_)]) && parts.len() != 1 {
                vec![Part::Gpr]
            } else {
                parts
            };
            for (k, loc) in locs.iter().enumerate() {
                let r = arg_regs[i][k];
                match *loc {
                    ArgLoc::Reg(p) => reg_uses.push((r, p)),
                    ArgLoc::Stack { off, size } => {
                        let op = match (parts.get(k).copied().unwrap_or(Part::Gpr), size) {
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
        let can_sibling_tail_call = inst.op == Opcode::TailCall
            && plan.stack_size == 0
            && !has_byval
            && !matches!(self.f.meta.calling_conv, wz_target::CallingConv::Naked)
            && self.f.sig.returns == sig.returns
            && (0..sig.returns.len()).all(|k| self.f.sig.ret_attr(k).ext == sig.ret_attr(k).ext);
        if can_sibling_tail_call {
            let mut o = OpList::default();
            let (call_tgt, all_uses) = match tgt {
                CallTarget::Direct(fid) => {
                    (CallTgt::Sym(self.mi.func_syms[fid.index()]), self.dedup_fixed(reg_uses))
                }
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
        let mut o = OpList::default();
        let call_tgt = match tgt {
            CallTarget::Direct(fid) => CallTgt::Sym(self.mi.func_syms[fid.index()]),
            CallTarget::Indirect(_) => {
                let callee = self.reg(ValueId::new(ops[0]))?;
                o.raw(Operand::Use(callee, Constraint::AnyReg));
                CallTgt::Reg
            }
        };
        for (v, p) in reg_uses {
            o.raw(use_fixed(v, p));
        }
        let clobbers = self.call_clobber_set();

        if is_invoke {
            if self.mi.m.target.object_format() == wz_target::ObjectFormat::Coff {
                return Err(CodegenError::unsupported("Itanium invoke on Windows COFF"));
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

        let mut results: Vec<VReg> = Vec::new();
        for regs in &rets {
            for &p in regs {
                let v = if crate::regs::is_vec(p) { self.new_f() } else { self.new_g() };
                o.raw(def_fixed(v, p));
                results.push(v);
            }
        }
        o.clobbers = Some(clobbers);
        self.emit(MKind::Call { tgt: call_tgt }, o);
        let ret_exts: Vec<AbiExt> = (0..sig.returns.len()).map(|k| sig.ret_attr(k).ext).collect();
        let canon = self.canon_call_results(&results, &sig.returns, &ret_exts)?;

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
