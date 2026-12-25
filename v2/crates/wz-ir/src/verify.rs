//! Complete zero-panic SSA, CFG, Cooper-Harvey-Kennedy dominance, type, atomic-ordering,
//! dual-EH pad nesting, and table-bounds verifier for `wz-ir`.

use core::fmt;
use std::collections::{HashMap, HashSet, VecDeque};

use crate::func::{Function, RegionKind};
use crate::ids::{BlockId, DataId, FuncId, InstId, RegionId, SlotId, ValueId};
use crate::inst::{
    AbiExt, AsmOperandKind, AtomicOrder, AtomicRmwOp, CallTarget, ConstData, EhAux, EhClause,
    FCmpPred, GlobalRef, ICmpPred, Inst, InstFlags, Opcode, ParamAttrs, ParamKind, RetAttrs,
    Signature, TrapCode, ValueFlags,
};
use crate::module::{FuncEntry, Module};
use crate::types::{LaneType, TypeId};

/// Structured verification diagnostic produced without panicking on malformed IR.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VerifyError {
    /// Function in which the error occurred (`None` for module-level errors).
    pub func: Option<FuncId>,
    /// Basic block in which the error occurred, if applicable.
    pub block: Option<BlockId>,
    /// Instruction in which the error occurred, if applicable.
    pub inst: Option<InstId>,
    /// Categorized error kind.
    pub kind: VerifyErrorKind,
    /// Human-readable diagnostic message.
    pub message: String,
}

/// Classification of [`VerifyError`] diagnostics.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum VerifyErrorKind {
    /// Module symbol/function/data table inconsistency.
    ModuleTable,
    /// Invalid type or signature descriptor.
    InvalidType,
    /// Block list or intrusive instruction link corruption.
    Structure,
    /// Entry block has incoming CFG edges or contains `Phi` nodes.
    EntryBlockRule,
    /// `Phi` placement, predecessor set, or type mismatch.
    PhiRule,
    /// Missing, misplaced, or invalid terminator or CFG target.
    TerminatorRule,
    /// Operand use is not strictly dominated by its definition.
    DominanceViolation,
    /// Opcode operand count, type, or flag mismatch.
    TypeMismatch,
    /// Invalid power-of-two alignment.
    InvalidAlignment,
    /// Illegal atomic memory ordering or compare-exchange ordering pair.
    InvalidAtomicOrder,
    /// Out-of-bounds slot, function, data, aux, lane, or shuffle index.
    OutOfBounds,
    /// Illegal Itanium EH or Windows MSVC SEH pad placement or funclet nesting.
    EhRule,
    /// Invalid or cyclic `RegionId` metadata.
    RegionRule,
    /// Invalid signature ABI attribute (`sret` / `byval` / `zext` / `sext`) or a
    /// call-site vs statically-known-callee ABI attribute mismatch.
    AbiAttr,
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{:?}]", self.kind)?;
        if let Some(fid) = self.func {
            write!(f, " {fid}")?;
        }
        if let Some(bb) = self.block {
            write!(f, " {bb}")?;
        }
        if let Some(inst) = self.inst {
            write!(f, " {inst}")?;
        }
        write!(f, ": {}", self.message)
    }
}

impl std::error::Error for VerifyError {}

/// Cooper-Harvey-Kennedy dominator tree computed over a function's CFG from `bb0`.
#[derive(Clone, Debug)]
pub struct DomTree {
    /// Immediate dominator of each block (`BlockId::INVALID` for unreachable blocks; `bb0` dominates itself).
    pub idom: Vec<BlockId>,
    /// Reverse postorder sequence of reachable blocks from `bb0`.
    pub rpo: Vec<BlockId>,
    /// Reachability flag per block.
    pub reachable: Vec<bool>,
}

impl DomTree {
    /// Computes the exact dominator tree from `bb0` using Cooper-Harvey-Kennedy iteration.
    pub fn compute(num_blocks: usize, preds: &[Vec<BlockId>], succs: &[Vec<BlockId>]) -> Self {
        if num_blocks == 0 {
            return Self {
                idom: Vec::new(),
                rpo: Vec::new(),
                reachable: Vec::new(),
            };
        }

        // Iterative DFS to compute postorder without risking stack overflow on deep CFGs.
        let mut visited = vec![false; num_blocks];
        let mut postorder = Vec::with_capacity(num_blocks);
        let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
        visited[0] = true;

        while let Some((node, next_edge)) = stack.last_mut() {
            let cur = *node;
            let cur_succs = &succs[cur];
            if *next_edge < cur_succs.len() {
                let target = cur_succs[*next_edge].index();
                *next_edge += 1;
                if target < num_blocks && !visited[target] {
                    visited[target] = true;
                    stack.push((target, 0));
                }
            } else {
                postorder.push(BlockId::from_usize(cur));
                stack.pop();
            }
        }

        postorder.reverse();
        let rpo = postorder;

        let mut rpo_num = vec![usize::MAX; num_blocks];
        for (idx, &bb) in rpo.iter().enumerate() {
            rpo_num[bb.index()] = idx;
        }

        let mut idom = vec![BlockId::INVALID; num_blocks];
        idom[0] = BlockId::new(0);

        let intersect =
            |mut b1: usize, mut b2: usize, idom: &[BlockId], rpo_num: &[usize]| -> usize {
                while b1 != b2 {
                    while rpo_num[b1] > rpo_num[b2] {
                        b1 = idom[b1].index();
                    }
                    while rpo_num[b2] > rpo_num[b1] {
                        b2 = idom[b2].index();
                    }
                }
                b1
            };

        let mut changed = true;
        while changed {
            changed = false;
            for &bb in rpo.iter().skip(1) {
                let b = bb.index();
                let mut new_idom: Option<usize> = None;
                for &p in &preds[b] {
                    let pi = p.index();
                    if pi < num_blocks && idom[pi].is_valid() {
                        new_idom = Some(match new_idom {
                            None => pi,
                            Some(cur) => intersect(pi, cur, &idom, &rpo_num),
                        });
                    }
                }
                if let Some(nd) = new_idom {
                    let nd_id = BlockId::from_usize(nd);
                    if idom[b] != nd_id {
                        idom[b] = nd_id;
                        changed = true;
                    }
                }
            }
        }

        Self {
            idom,
            rpo,
            reachable: visited,
        }
    }

    /// Returns `true` if `dom` dominates `node` (both must be reachable).
    #[inline]
    pub fn dominates(&self, dom: BlockId, node: BlockId) -> bool {
        let di = dom.index();
        let ni = node.index();
        if di >= self.idom.len() || ni >= self.idom.len() {
            return false;
        }
        if !self.reachable[di] || !self.reachable[ni] {
            return false;
        }
        let mut cur = node;
        let mut fuel = self.idom.len() + 1;
        while fuel > 0 {
            if cur == dom {
                return true;
            }
            let next = self.idom[cur.index()];
            if next == cur || next.is_invalid() {
                return false;
            }
            cur = next;
            fuel -= 1;
        }
        false
    }

    /// Returns `true` if `dom` strictly dominates `node` (`dom != node` and `dom` dominates `node`).
    #[inline]
    pub fn strictly_dominates(&self, dom: BlockId, node: BlockId) -> bool {
        dom != node && self.dominates(dom, node)
    }
}

/// Verifies an entire [`Module`] and every defined function within it.
pub fn verify_module(module: &Module) -> Result<(), Vec<VerifyError>> {
    let mut errors = Vec::new();
    verify_module_tables(module, &mut errors);

    for func in &module.functions {
        verify_function_into(module, func, &mut errors);
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Verifies a single defined function within `module`.
pub fn verify_function(module: &Module, func_id: FuncId) -> Result<(), Vec<VerifyError>> {
    let mut errors = Vec::new();
    let Some(func) = module.defined_func(func_id) else {
        errors.push(VerifyError {
            func: Some(func_id),
            block: None,
            inst: None,
            kind: VerifyErrorKind::OutOfBounds,
            message: format!("{func_id} is not a valid defined function in module"),
        });
        return Err(errors);
    };
    verify_function_into(module, func, &mut errors);
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn push_err(
    errors: &mut Vec<VerifyError>,
    func: Option<FuncId>,
    block: Option<BlockId>,
    inst: Option<InstId>,
    kind: VerifyErrorKind,
    message: impl Into<String>,
) {
    errors.push(VerifyError {
        func,
        block,
        inst,
        kind,
        message: message.into(),
    });
}

fn verify_signature(
    sig: &Signature,
    func: Option<FuncId>,
    block: Option<BlockId>,
    inst: Option<InstId>,
    errors: &mut Vec<VerifyError>,
) {
    for (idx, &ty) in sig.params.iter().enumerate() {
        if !ty.is_valid() || ty.is_void() || ty.is_token() || ty.is_multi() {
            push_err(
                errors,
                func,
                block,
                inst,
                VerifyErrorKind::InvalidType,
                format!("signature parameter {idx} has invalid type {ty}"),
            );
        }
    }
    if sig.returns.len() > 4 {
        push_err(
            errors,
            func,
            block,
            inst,
            VerifyErrorKind::InvalidType,
            format!(
                "signature has {} return values; at most 4 direct return values are supported",
                sig.returns.len()
            ),
        );
    }
    for (idx, &ty) in sig.returns.iter().enumerate() {
        if !ty.is_valid() || ty.is_void() || ty.is_token() || ty.is_multi() {
            push_err(
                errors,
                func,
                block,
                inst,
                VerifyErrorKind::InvalidType,
                format!("signature return {idx} has invalid type {ty}"),
            );
        }
    }
    if sig.returns.len() >= 2 && sig.returns.len() <= 4 && sig.call_result_type().is_none() {
        push_err(
            errors,
            func,
            block,
            inst,
            VerifyErrorKind::InvalidType,
            format!(
                "multi-value return signature {:?} cannot form a valid call result type",
                sig.returns
            ),
        );
    }
    verify_signature_abi_attrs(sig, func, block, inst, errors);
}

/// Returns the [`FuncId`] if `val` is defined by `global_addr` of a function (a statically
/// known callee reached through an indirect call).
fn static_func_addr(func: &Function, val: ValueId) -> Option<FuncId> {
    let meta = func.value_meta(val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let def = func.insts.get(InstId::new(meta.def).index())?;
    if def.op != Opcode::AddrOfGlobal || !def.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
        return None;
    }
    func.inst_raw_operands(def)
        .first()
        .map(|&raw| FuncId::new(raw))
}

/// A call-site signature whose shape (params / returns / cc / variadic) matches the
/// statically known callee's signature must also agree on every ABI attribute: the
/// callee's definition decides where it reads `sret` and how it treats narrow ints.
#[allow(clippy::too_many_arguments)]
fn check_call_site_abi_attrs(
    call_sig: &Signature,
    callee: FuncId,
    callee_sig: &Signature,
    fid: Option<FuncId>,
    bb: BlockId,
    inst_id: InstId,
    op: Opcode,
    errors: &mut Vec<VerifyError>,
) {
    let same_shape = call_sig.params == callee_sig.params
        && call_sig.returns == callee_sig.returns
        && call_sig.calling_conv == callee_sig.calling_conv
        && call_sig.variadic == callee_sig.variadic;
    if same_shape && !call_sig.abi_attrs_eq(callee_sig) {
        push_err(
            errors,
            fid,
            Some(bb),
            Some(inst_id),
            VerifyErrorKind::AbiAttr,
            format!(
                "{op} call-site signature ABI attributes differ from callee {callee}'s signature"
            ),
        );
    }
}

/// True if `ty` may carry a `zext` / `sext` ABI extension attribute (integers narrower than 32 bits).
fn ext_allowed_on(ty: TypeId) -> bool {
    matches!(ty, TypeId::I1 | TypeId::I8 | TypeId::I16)
}

/// Enforces the `Signature::param_attrs` / `ret_attrs` invariants (spec 03 §3.1).
fn verify_signature_abi_attrs(
    sig: &Signature,
    func: Option<FuncId>,
    block: Option<BlockId>,
    inst: Option<InstId>,
    errors: &mut Vec<VerifyError>,
) {
    let mut err = |msg: String| {
        push_err(errors, func, block, inst, VerifyErrorKind::AbiAttr, msg);
    };
    if !sig.param_attrs.is_empty() && sig.param_attrs.len() != sig.params.len() {
        err(format!(
            "signature has {} param attr(s) for {} param(s); must be 0 or equal",
            sig.param_attrs.len(),
            sig.params.len()
        ));
    }
    if !sig.ret_attrs.is_empty() && sig.ret_attrs.len() != sig.returns.len() {
        err(format!(
            "signature has {} return attr(s) for {} return value(s); must be 0 or equal",
            sig.ret_attrs.len(),
            sig.returns.len()
        ));
    }
    if !sig.param_attrs.is_empty() && sig.param_attrs.iter().all(ParamAttrs::is_plain) {
        err("non-canonical param attrs: all-plain list must be empty".to_owned());
    }
    if !sig.ret_attrs.is_empty() && sig.ret_attrs.iter().all(RetAttrs::is_plain) {
        err("non-canonical return attrs: all-plain list must be empty".to_owned());
    }

    let mut sret_count = 0usize;
    for (idx, (attr, &ty)) in sig.param_attrs.iter().zip(&sig.params).enumerate() {
        match attr.kind {
            ParamKind::Plain => {}
            ParamKind::SRet => {
                sret_count += 1;
                if ty != TypeId::PTR {
                    err(format!("sret param {idx} must have type ptr, found {ty}"));
                }
                if idx > 1 {
                    err(format!(
                        "sret param must be param 0 or 1, found param {idx}"
                    ));
                }
            }
            ParamKind::ByVal { size, align } => {
                if ty != TypeId::PTR {
                    err(format!("byval param {idx} must have type ptr, found {ty}"));
                }
                if size == 0 {
                    err(format!("byval param {idx} has zero size"));
                }
                if align == 0 || !align.is_power_of_two() {
                    err(format!(
                        "byval param {idx} alignment {align} is not a non-zero power of two"
                    ));
                }
            }
        }
        if attr.ext != AbiExt::None {
            if attr.kind != ParamKind::Plain {
                err(format!(
                    "param {idx}: zext/sext cannot be combined with sret/byval"
                ));
            } else if !ext_allowed_on(ty) {
                err(format!(
                    "param {idx}: zext/sext only allowed on i1/i8/i16, found {ty}"
                ));
            }
        }
    }
    if sret_count > 1 {
        err(format!(
            "signature has {sret_count} sret params; at most 1 allowed"
        ));
    }
    for (idx, (attr, &ty)) in sig.ret_attrs.iter().zip(&sig.returns).enumerate() {
        if attr.ext != AbiExt::None && !ext_allowed_on(ty) {
            err(format!(
                "return {idx}: zext/sext only allowed on i1/i8/i16, found {ty}"
            ));
        }
    }
}

fn verify_module_tables(module: &Module, errors: &mut Vec<VerifyError>) {
    let mut seen_defined = vec![false; module.functions.len()];
    let mut seen_extern = vec![false; module.extern_funcs.len()];
    let mut seen_names: HashSet<&str> = HashSet::new();

    for (idx, entry) in module.func_index.iter().enumerate() {
        let expected_id = FuncId::from_usize(idx);
        match *entry {
            FuncEntry::Defined(fi) => {
                let fi = fi as usize;
                if fi >= module.functions.len() {
                    push_err(
                        errors,
                        Some(expected_id),
                        None,
                        None,
                        VerifyErrorKind::ModuleTable,
                        format!("func_index[{idx}] references out-of-bounds defined func {fi}"),
                    );
                    continue;
                }
                if seen_defined[fi] {
                    push_err(
                        errors,
                        Some(expected_id),
                        None,
                        None,
                        VerifyErrorKind::ModuleTable,
                        format!("defined function {fi} referenced multiple times in func_index"),
                    );
                }
                seen_defined[fi] = true;
                let func = &module.functions[fi];
                if func.id != expected_id {
                    push_err(
                        errors,
                        Some(expected_id),
                        None,
                        None,
                        VerifyErrorKind::ModuleTable,
                        format!(
                            "function '{}' has id {} != {expected_id}",
                            func.name, func.id
                        ),
                    );
                }
                if !seen_names.insert(func.name.as_str()) {
                    push_err(
                        errors,
                        Some(expected_id),
                        None,
                        None,
                        VerifyErrorKind::ModuleTable,
                        format!("duplicate function symbol name '{}'", func.name),
                    );
                }
            }
            FuncEntry::Extern(ei) => {
                let ei = ei as usize;
                if ei >= module.extern_funcs.len() {
                    push_err(
                        errors,
                        Some(expected_id),
                        None,
                        None,
                        VerifyErrorKind::ModuleTable,
                        format!("func_index[{idx}] references out-of-bounds extern func {ei}"),
                    );
                    continue;
                }
                if seen_extern[ei] {
                    push_err(
                        errors,
                        Some(expected_id),
                        None,
                        None,
                        VerifyErrorKind::ModuleTable,
                        format!("extern function {ei} referenced multiple times in func_index"),
                    );
                }
                seen_extern[ei] = true;
                let ext = &module.extern_funcs[ei];
                if ext.id != expected_id {
                    push_err(
                        errors,
                        Some(expected_id),
                        None,
                        None,
                        VerifyErrorKind::ModuleTable,
                        format!("extern '{}' has id {} != {expected_id}", ext.name, ext.id),
                    );
                }
                if !seen_names.insert(ext.name.as_str()) {
                    push_err(
                        errors,
                        Some(expected_id),
                        None,
                        None,
                        VerifyErrorKind::ModuleTable,
                        format!("duplicate extern symbol name '{}'", ext.name),
                    );
                }
                verify_signature(&ext.sig, Some(expected_id), None, None, errors);
            }
        }
    }

    for (fi, &seen) in seen_defined.iter().enumerate() {
        if !seen {
            push_err(
                errors,
                None,
                None,
                None,
                VerifyErrorKind::ModuleTable,
                format!("defined function slot {fi} missing from func_index"),
            );
        }
    }
    for (ei, &seen) in seen_extern.iter().enumerate() {
        if !seen {
            push_err(
                errors,
                None,
                None,
                None,
                VerifyErrorKind::ModuleTable,
                format!("extern function slot {ei} missing from func_index"),
            );
        }
    }

    let ptr_bytes = module.target.pointer_bytes() as u64;
    let mut seen_data_names: HashSet<&str> = HashSet::new();
    for (idx, data) in module.data_objects.iter().enumerate() {
        let expected_id = DataId::from_usize(idx);
        if data.id != expected_id {
            push_err(
                errors,
                None,
                None,
                None,
                VerifyErrorKind::ModuleTable,
                format!(
                    "data object '{}' has id {} != {expected_id}",
                    data.name, data.id
                ),
            );
        }
        if !seen_data_names.insert(data.name.as_str()) {
            push_err(
                errors,
                None,
                None,
                None,
                VerifyErrorKind::ModuleTable,
                format!("duplicate data symbol name '{}'", data.name),
            );
        }
        if data.align == 0 || !data.align.is_power_of_two() {
            push_err(
                errors,
                None,
                None,
                None,
                VerifyErrorKind::InvalidAlignment,
                format!(
                    "data object '{}' has non-power-of-two align {}",
                    data.name, data.align
                ),
            );
        }
        for reloc in &data.relocs {
            let width = reloc.kind.byte_width(ptr_bytes);
            let end = (reloc.offset as u64).saturating_add(width);
            if end > data.bytes.len() as u64 {
                push_err(
                    errors,
                    None,
                    None,
                    None,
                    VerifyErrorKind::OutOfBounds,
                    format!(
                        "data '{}' {:?} relocation at offset {} (width {}) exceeds byte length {}",
                        data.name,
                        reloc.kind,
                        reloc.offset,
                        width,
                        data.bytes.len()
                    ),
                );
            }
            verify_global_ref(module, reloc.target, None, None, None, errors);
        }
    }

    let mut seen_alias_names: HashSet<&str> = HashSet::new();
    for alias in &module.aliases {
        if alias.name.is_empty() {
            push_err(
                errors,
                None,
                None,
                None,
                VerifyErrorKind::ModuleTable,
                "function alias has empty symbol name",
            );
        } else if seen_names.contains(alias.name.as_str())
            || seen_data_names.contains(alias.name.as_str())
            || !seen_alias_names.insert(alias.name.as_str())
        {
            push_err(
                errors,
                None,
                None,
                None,
                VerifyErrorKind::ModuleTable,
                format!("duplicate alias symbol name '{}'", alias.name),
            );
        }
        if alias.target.is_invalid() || alias.target.index() >= module.func_index.len() {
            push_err(
                errors,
                None,
                None,
                None,
                VerifyErrorKind::OutOfBounds,
                format!(
                    "alias '{}' targets out-of-bounds {}",
                    alias.name, alias.target
                ),
            );
        } else if !matches!(
            module.func_index[alias.target.index()],
            FuncEntry::Defined(_)
        ) {
            push_err(
                errors,
                None,
                None,
                None,
                VerifyErrorKind::ModuleTable,
                format!(
                    "alias '{}' targets extern declaration {} instead of a defined function",
                    alias.name, alias.target
                ),
            );
        }
    }
}

fn verify_global_ref(
    module: &Module,
    gref: GlobalRef,
    func: Option<FuncId>,
    block: Option<BlockId>,
    inst: Option<InstId>,
    errors: &mut Vec<VerifyError>,
) {
    match gref {
        GlobalRef::Data(did) => {
            if did.is_invalid() || did.index() >= module.data_objects.len() {
                push_err(
                    errors,
                    func,
                    block,
                    inst,
                    VerifyErrorKind::OutOfBounds,
                    format!("out-of-bounds DataId {did}"),
                );
            }
        }
        GlobalRef::Func(fid) => {
            if fid.is_invalid() || fid.index() >= module.func_index.len() {
                push_err(
                    errors,
                    func,
                    block,
                    inst,
                    VerifyErrorKind::OutOfBounds,
                    format!("out-of-bounds FuncId {fid}"),
                );
            }
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum EdgeKind {
    Normal,
    InvokeUnwind,
    CatchSwitchHandler(InstId),
    SehUnwind,
}

fn verify_function_into(module: &Module, func: &Function, errors: &mut Vec<VerifyError>) {
    let fid = Some(func.id);

    // 1. Metadata & signature
    verify_signature(&func.sig, fid, None, None, errors);
    if func.meta.target_features.arch() != module.target.arch {
        push_err(
            errors,
            fid,
            None,
            None,
            VerifyErrorKind::ModuleTable,
            format!(
                "function '{}' target_features arch {} mismatches module target arch {}",
                func.name,
                func.meta.target_features.arch(),
                module.target.arch
            ),
        );
    }
    if func.meta.calling_conv != func.sig.calling_conv {
        push_err(
            errors,
            fid,
            None,
            None,
            VerifyErrorKind::ModuleTable,
            format!(
                "function '{}' meta.calling_conv ({}) mismatches sig.calling_conv ({})",
                func.name, func.meta.calling_conv, func.sig.calling_conv
            ),
        );
    }
    if let Some(pers) = func.meta.personality
        && (pers.is_invalid() || pers.index() >= module.func_index.len())
    {
        push_err(
            errors,
            fid,
            None,
            None,
            VerifyErrorKind::OutOfBounds,
            format!("function personality {pers} is out of bounds"),
        );
    }

    // 2. Entry block & basic structural invariants
    if func.blocks.is_empty() {
        push_err(
            errors,
            fid,
            None,
            None,
            VerifyErrorKind::EntryBlockRule,
            "defined function must have at least one basic block (bb0)",
        );
        return;
    }

    if func.insts.len() != func.inst_links.len() {
        push_err(
            errors,
            fid,
            None,
            None,
            VerifyErrorKind::Structure,
            format!(
                "insts.len() ({}) != inst_links.len() ({})",
                func.insts.len(),
                func.inst_links.len()
            ),
        );
        return;
    }

    // Stack slots
    for (idx, slot) in func.slots.iter().enumerate() {
        if slot.align == 0 || !slot.align.is_power_of_two() {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::InvalidAlignment,
                format!(
                    "stack slot {} has invalid alignment {} (must be non-zero power of two)",
                    SlotId::from_usize(idx),
                    slot.align
                ),
            );
        }
    }

    // Regions
    verify_regions(func, fid, errors);

    // Parameter values
    let mut val_claimed = vec![false; func.values.len()];
    if func.params.len() != func.sig.params.len() {
        push_err(
            errors,
            fid,
            None,
            None,
            VerifyErrorKind::Structure,
            format!(
                "params.len() ({}) != sig.params.len() ({})",
                func.params.len(),
                func.sig.params.len()
            ),
        );
    }
    for (pidx, &vid) in func.params.iter().enumerate() {
        if vid.is_invalid() || vid.index() >= func.values.len() {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::OutOfBounds,
                format!("parameter {pidx} has out-of-bounds ValueId {vid}"),
            );
            continue;
        }
        if val_claimed[vid.index()] {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::Structure,
                format!("duplicate ValueId {vid} in parameter list"),
            );
        }
        val_claimed[vid.index()] = true;
        let meta = func.values[vid.index()];
        if !meta.flags.contains(ValueFlags::IS_PARAM) || meta.def != pidx as u32 {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::Structure,
                format!("parameter {vid} ValueMeta must have IS_PARAM and def == {pidx}"),
            );
        }
        if let Some(&expected_ty) = func.sig.params.get(pidx)
            && meta.ty != expected_ty
        {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::TypeMismatch,
                format!(
                    "parameter {vid} type {} mismatches signature param type {expected_ty}",
                    meta.ty
                ),
            );
        }
    }

    // 3. Walk every block's intrusive instruction list, verify ordering & build CFG
    let num_blocks = func.blocks.len();
    let mut block_inst_lists: Vec<Vec<InstId>> = vec![Vec::new(); num_blocks];
    let mut inst_seen = vec![false; func.insts.len()];
    let mut inst_pos_in_block: Vec<(BlockId, usize)> =
        vec![(BlockId::INVALID, 0); func.insts.len()];
    let mut succs: Vec<Vec<BlockId>> = vec![Vec::new(); num_blocks];
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); num_blocks];
    let mut incoming_edges: Vec<Vec<(BlockId, EdgeKind)>> = vec![Vec::new(); num_blocks];

    for bb_idx in 0..num_blocks {
        let bb = BlockId::from_usize(bb_idx);
        let blk = &func.blocks[bb_idx];
        if blk.region.is_valid() && blk.region.index() >= func.regions.len() {
            push_err(
                errors,
                fid,
                Some(bb),
                None,
                VerifyErrorKind::RegionRule,
                format!("block {bb} references out-of-bounds region {}", blk.region),
            );
        }

        if blk.first_inst.is_invalid() {
            push_err(
                errors,
                fid,
                Some(bb),
                None,
                VerifyErrorKind::TerminatorRule,
                format!("block {bb} is empty (must contain at least a terminator)"),
            );
            continue;
        }

        let mut cur = blk.first_inst;
        let mut prev = InstId::INVALID;
        let mut seen_non_phi = false;
        let mut pos = 0usize;

        while cur.is_valid() {
            if cur.index() >= func.insts.len() {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(cur),
                    VerifyErrorKind::Structure,
                    format!("instruction link {cur} out of bounds"),
                );
                break;
            }
            if inst_seen[cur.index()] {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(cur),
                    VerifyErrorKind::Structure,
                    format!("instruction {cur} appears multiple times or forms a cycle"),
                );
                break;
            }
            inst_seen[cur.index()] = true;
            let link = func.inst_links[cur.index()];
            if link.block != bb {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(cur),
                    VerifyErrorKind::Structure,
                    format!(
                        "instruction {cur} link.block is {}, expected {bb}",
                        link.block
                    ),
                );
            }
            if link.prev != prev {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(cur),
                    VerifyErrorKind::Structure,
                    format!(
                        "instruction {cur} link.prev is {}, expected {prev}",
                        link.prev
                    ),
                );
            }

            let inst = func.insts[cur.index()];
            inst_pos_in_block[cur.index()] = (bb, pos);
            block_inst_lists[bb_idx].push(cur);

            // Check ValueId definition uniqueness & ValueMeta consistency
            if inst.result.is_valid() {
                if inst.op.is_always_void() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(cur),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "void opcode {} must have result == ValueId::INVALID",
                            inst.op
                        ),
                    );
                } else if inst.result.index() >= func.values.len() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(cur),
                        VerifyErrorKind::OutOfBounds,
                        format!("result {} out of bounds", inst.result),
                    );
                } else {
                    if val_claimed[inst.result.index()] {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(cur),
                            VerifyErrorKind::Structure,
                            format!("SSA value {} is defined more than once", inst.result),
                        );
                    }
                    val_claimed[inst.result.index()] = true;
                    let meta = func.values[inst.result.index()];
                    if meta.flags.contains(ValueFlags::IS_PARAM) || meta.def != cur.raw() {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(cur),
                            VerifyErrorKind::Structure,
                            format!(
                                "ValueMeta for {} has def={} (flags={:?}), expected inst {cur}",
                                inst.result, meta.def, meta.flags
                            ),
                        );
                    }
                    if !meta.ty.is_valid() || meta.ty.is_void() {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(cur),
                            VerifyErrorKind::InvalidType,
                            format!("result {} has invalid/void type {}", inst.result, meta.ty),
                        );
                    }
                }
            } else if !inst.op.is_always_void() && !inst.op.has_optional_result() {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(cur),
                    VerifyErrorKind::TypeMismatch,
                    format!(
                        "value-producing opcode {} must define a valid ValueId",
                        inst.op
                    ),
                );
            }

            // Phi ordering & entry block phi check
            if inst.op == Opcode::Phi {
                if bb_idx == 0 {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(cur),
                        VerifyErrorKind::EntryBlockRule,
                        "entry block bb0 must not contain Phi instructions",
                    );
                }
                if seen_non_phi {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(cur),
                        VerifyErrorKind::PhiRule,
                        "Phi instruction appears after a non-Phi instruction",
                    );
                }
            } else {
                seen_non_phi = true;
            }

            // Terminator placement check
            if inst.op.is_terminator() && link.next.is_valid() {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(cur),
                    VerifyErrorKind::TerminatorRule,
                    format!("terminator {} appears before end of block {bb}", inst.op),
                );
            }

            prev = cur;
            cur = link.next;
            pos += 1;
        }

        if prev != blk.last_inst {
            push_err(
                errors,
                fid,
                Some(bb),
                Some(prev),
                VerifyErrorKind::Structure,
                format!("block {bb} last_inst is {}, expected {prev}", blk.last_inst),
            );
        }

        if let Some(&last_id) = block_inst_lists[bb_idx].last() {
            let last_inst = func.insts[last_id.index()];
            if !last_inst.op.is_terminator() {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(last_id),
                    VerifyErrorKind::TerminatorRule,
                    format!("block {bb} ends with non-terminator {}", last_inst.op),
                );
            } else {
                collect_terminator_edges(
                    func,
                    bb,
                    last_id,
                    &last_inst,
                    &mut succs[bb_idx],
                    &mut preds,
                    &mut incoming_edges,
                    errors,
                );
            }
        }
    }

    // Entry block must have zero incoming CFG edges
    if !preds[0].is_empty() {
        push_err(
            errors,
            fid,
            Some(BlockId::new(0)),
            None,
            VerifyErrorKind::EntryBlockRule,
            format!(
                "entry block bb0 has {} incoming CFG edge(s); entry block cannot be a branch target",
                preds[0].len()
            ),
        );
    }

    // 4. Compute exact dominator tree
    let dom = DomTree::compute(num_blocks, &preds, &succs);

    // 5. Verify every instruction's operands, types, dominance, flags, and aux bounds
    for (bb_idx, inst_list) in block_inst_lists.iter().enumerate() {
        let bb = BlockId::from_usize(bb_idx);
        let reachable = dom.reachable[bb_idx];
        for (pos, &inst_id) in inst_list.iter().enumerate() {
            let inst = func.insts[inst_id.index()];
            verify_operand_pool_bounds(func, fid, bb, inst_id, &inst, errors);
            verify_instruction(
                module,
                func,
                &dom,
                &preds,
                &inst_pos_in_block,
                bb,
                reachable,
                inst_id,
                pos,
                &inst,
                errors,
            );
        }
    }

    // 6. Verify structured EH pad placement & MSVC SEH funclet nesting
    verify_eh_structure(
        module,
        func,
        &dom,
        &block_inst_lists,
        &incoming_edges,
        errors,
    );

    // 7. Verify optional branch weight & value range metadata
    verify_function_metadata(func, fid, &val_claimed, errors);
}

fn verify_function_metadata(
    func: &Function,
    fid: Option<FuncId>,
    val_claimed: &[bool],
    errors: &mut Vec<VerifyError>,
) {
    let mut seen_bw_blocks: HashSet<BlockId> = HashSet::new();
    for &(bb, tw, fw) in &func.branch_weights {
        if bb.is_invalid() || bb.index() >= func.blocks.len() {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::OutOfBounds,
                format!("branch_weights references out-of-bounds block {bb}"),
            );
            continue;
        }
        if !seen_bw_blocks.insert(bb) {
            push_err(
                errors,
                fid,
                Some(bb),
                None,
                VerifyErrorKind::Structure,
                format!("duplicate branch_weights entry for {bb}"),
            );
        }
        let last = func.blocks[bb.index()].last_inst;
        let is_branch = last.is_valid()
            && last.index() < func.insts.len()
            && func.insts[last.index()].op == Opcode::Branch;
        if !is_branch {
            push_err(
                errors,
                fid,
                Some(bb),
                None,
                VerifyErrorKind::TerminatorRule,
                format!(
                    "branch_weights attached to {bb}, whose terminator is not a conditional branch"
                ),
            );
        }
        if tw == 0 && fw == 0 {
            push_err(
                errors,
                fid,
                Some(bb),
                None,
                VerifyErrorKind::Structure,
                format!("branch_weights for {bb} cannot both be zero"),
            );
        }
    }

    let mut seen_vr_vals: HashSet<ValueId> = HashSet::new();
    for &(vid, range) in &func.value_ranges {
        if vid.is_invalid() || vid.index() >= func.values.len() {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::OutOfBounds,
                format!("value_ranges references out-of-bounds value {vid}"),
            );
            continue;
        }
        if !val_claimed[vid.index()] {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::Structure,
                format!("value_ranges references unclaimed/unlinked value {vid}"),
            );
            continue;
        }
        if !seen_vr_vals.insert(vid) {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::Structure,
                format!("duplicate value_ranges entry for {vid}"),
            );
        }
        let ty = func.values[vid.index()].ty;
        let Some(bits) = ty.int_bits() else {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::TypeMismatch,
                format!("value_range for {vid} requires scalar integer type, found {ty}"),
            );
            continue;
        };
        let max_val = if bits == 128 {
            u128::MAX
        } else {
            (1u128 << bits) - 1
        };
        if range.lo > range.hi {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::TypeMismatch,
                format!(
                    "value_range [{}, {}] for {vid} has lo > hi",
                    range.lo, range.hi
                ),
            );
        }
        if range.lo > max_val || range.hi > max_val {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::TypeMismatch,
                format!(
                    "value_range [{}, {}] for {vid} exceeds {ty} range 0..={max_val}",
                    range.lo, range.hi
                ),
            );
        }
    }

    let mut seen_pd_params: HashSet<u32> = HashSet::new();
    for &(param_idx, bytes, align) in &func.param_deref {
        if (param_idx as usize) >= func.sig.params.len() {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::OutOfBounds,
                format!(
                    "param_deref references out-of-bounds parameter index {param_idx} (len={})",
                    func.sig.params.len()
                ),
            );
            continue;
        }
        if !seen_pd_params.insert(param_idx) {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::Structure,
                format!("duplicate param_deref entry for parameter {param_idx}"),
            );
        }
        if func.sig.params[param_idx as usize] != TypeId::PTR {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::TypeMismatch,
                format!(
                    "param_deref for parameter {param_idx} requires ptr type, found {}",
                    func.sig.params[param_idx as usize]
                ),
            );
        }
        if bytes == 0 {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::Structure,
                format!("param_deref for parameter {param_idx} must have bytes > 0"),
            );
        }
        if align == 0 || !align.is_power_of_two() {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::InvalidAlignment,
                format!(
                    "param_deref for parameter {param_idx} has non-power-of-two align {align}"
                ),
            );
        }
    }
}

fn verify_regions(func: &Function, fid: Option<FuncId>, errors: &mut Vec<VerifyError>) {
    let n = func.regions.len();
    for (idx, reg) in func.regions.iter().enumerate() {
        let expected = RegionId::from_usize(idx);
        if reg.id != expected {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::RegionRule,
                format!("region[{idx}] has id {} != {expected}", reg.id),
            );
        }
        if reg.parent.is_valid() && reg.parent.index() >= n {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::RegionRule,
                format!("region {expected} parent {} is out of bounds", reg.parent),
            );
        }
        // Check acyclicity of parent chain
        let mut cur = reg.parent;
        let mut steps = 0;
        while cur.is_valid() && cur.index() < n {
            if cur == expected {
                push_err(
                    errors,
                    fid,
                    None,
                    None,
                    VerifyErrorKind::RegionRule,
                    format!("region {expected} has cyclic parent chain"),
                );
                break;
            }
            steps += 1;
            if steps > n {
                push_err(
                    errors,
                    fid,
                    None,
                    None,
                    VerifyErrorKind::RegionRule,
                    format!("region {expected} leads into a parent cycle"),
                );
                break;
            }
            cur = func.regions[cur.index()].parent;
        }

        match &reg.kind {
            RegionKind::Loop {
                header, latches, ..
            } => {
                if header.is_invalid() || header.index() >= func.blocks.len() {
                    push_err(
                        errors,
                        fid,
                        None,
                        None,
                        VerifyErrorKind::RegionRule,
                        format!("loop region {expected} header {header} is out of bounds"),
                    );
                }
                for &latch in latches {
                    if latch.is_invalid() || latch.index() >= func.blocks.len() {
                        push_err(
                            errors,
                            fid,
                            None,
                            None,
                            VerifyErrorKind::RegionRule,
                            format!("loop region {expected} latch {latch} is out of bounds"),
                        );
                    }
                }
            }
            RegionKind::Cold => {}
            RegionKind::EhScope { pad_inst, .. } => {
                if pad_inst.is_invalid() || pad_inst.index() >= func.insts.len() {
                    push_err(
                        errors,
                        fid,
                        None,
                        None,
                        VerifyErrorKind::RegionRule,
                        format!("EH region {expected} pad_inst {pad_inst} is out of bounds"),
                    );
                } else if !func.insts[pad_inst.index()].op.is_eh_pad() {
                    push_err(
                        errors,
                        fid,
                        None,
                        Some(*pad_inst),
                        VerifyErrorKind::RegionRule,
                        format!(
                            "EH region {expected} pad_inst {pad_inst} is {}, not an EH pad",
                            func.insts[pad_inst.index()].op
                        ),
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_terminator_edges(
    func: &Function,
    bb: BlockId,
    inst_id: InstId,
    inst: &Inst,
    bb_succs: &mut Vec<BlockId>,
    preds: &mut [Vec<BlockId>],
    incoming_edges: &mut [Vec<(BlockId, EdgeKind)>],
    errors: &mut Vec<VerifyError>,
) {
    let fid = Some(func.id);
    let num_blocks = func.blocks.len();
    let ops = func.inst_raw_operands(inst);

    let mut add_edge = |target: BlockId, kind: EdgeKind| {
        if target.is_invalid() || target.index() >= num_blocks {
            push_err(
                errors,
                fid,
                Some(bb),
                Some(inst_id),
                VerifyErrorKind::TerminatorRule,
                format!("{} target {target} is out of bounds", inst.op),
            );
            return;
        }
        if !bb_succs.contains(&target) {
            bb_succs.push(target);
        }
        if !preds[target.index()].contains(&bb) {
            preds[target.index()].push(bb);
        }
        incoming_edges[target.index()].push((bb, kind));
    };

    match inst.op {
        Opcode::Jump => {
            if let Some(&t) = ops.first() {
                add_edge(BlockId::new(t), EdgeKind::Normal);
            }
        }
        Opcode::Branch => {
            if let Some(&t) = ops.get(1) {
                add_edge(BlockId::new(t), EdgeKind::Normal);
            }
            if let Some(&e) = ops.get(2) {
                add_edge(BlockId::new(e), EdgeKind::Normal);
            }
        }
        Opcode::Switch => {
            if let Some(&def) = ops.get(1) {
                add_edge(BlockId::new(def), EdgeKind::Normal);
            }
            if let Some(sw) = func.aux_switches.get(inst.aux as usize) {
                for &(_, target) in &sw.cases {
                    add_edge(target, EdgeKind::Normal);
                }
            }
        }
        Opcode::Invoke => {
            if let Some(&normal) = ops.first() {
                add_edge(BlockId::new(normal), EdgeKind::Normal);
            }
            if let Some(&unwind) = ops.get(1) {
                add_edge(BlockId::new(unwind), EdgeKind::InvokeUnwind);
            }
        }
        Opcode::CatchSwitch => {
            if let Some(EhAux::CatchSwitch {
                handlers,
                unwind_dest,
                ..
            }) = func.aux_eh.get(inst.aux as usize)
            {
                for &h in handlers {
                    add_edge(h, EdgeKind::CatchSwitchHandler(inst_id));
                }
                if let Some(u) = *unwind_dest {
                    add_edge(u, EdgeKind::SehUnwind);
                }
            }
        }
        Opcode::CatchRet => {
            if let Some(&target) = ops.get(1) {
                add_edge(BlockId::new(target), EdgeKind::Normal);
            }
        }
        Opcode::CleanupRet => {
            if inst.flags.contains(InstFlags::HAS_UNWIND_DEST)
                && let Some(&u) = ops.get(1)
            {
                add_edge(BlockId::new(u), EdgeKind::SehUnwind);
            }
        }
        Opcode::Return | Opcode::Unreachable | Opcode::Trap | Opcode::TailCall | Opcode::Resume => {
        }
        _ => {}
    }
}

fn verify_operand_pool_bounds(
    func: &Function,
    fid: Option<FuncId>,
    bb: BlockId,
    inst_id: InstId,
    inst: &Inst,
    errors: &mut Vec<VerifyError>,
) {
    if inst.ops_len == 0 {
        return;
    }
    let start = inst.ops_start as usize;
    if inst.ops_len == u16::MAX {
        let Some(&len) = func.operand_pool.get(start) else {
            push_err(
                errors,
                fid,
                Some(bb),
                Some(inst_id),
                VerifyErrorKind::OutOfBounds,
                "wide operand_pool header start is out of bounds",
            );
            return;
        };
        let end = start.saturating_add(1).saturating_add(len as usize);
        if end > func.operand_pool.len() {
            push_err(
                errors,
                fid,
                Some(bb),
                Some(inst_id),
                VerifyErrorKind::OutOfBounds,
                "wide operand_pool slice exceeds pool length",
            );
        }
    } else {
        let end = start.saturating_add(inst.ops_len as usize);
        if end > func.operand_pool.len() {
            push_err(
                errors,
                fid,
                Some(bb),
                Some(inst_id),
                VerifyErrorKind::OutOfBounds,
                "operand_pool slice exceeds pool length",
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn invoke_normal_edge_dominates(
    dom: &DomTree,
    preds: &[Vec<BlockId>],
    def_bb: BlockId,
    normal_bb: BlockId,
    unwind_bb: BlockId,
    target: BlockId,
) -> bool {
    if normal_bb == unwind_bb || normal_bb.is_invalid() || normal_bb.index() >= preds.len() {
        return false;
    }
    if !dom.strictly_dominates(def_bb, normal_bb) || !dom.dominates(normal_bb, target) {
        return false;
    }
    preds[normal_bb.index()].iter().all(|&p| {
        p.index() >= dom.reachable.len()
            || !dom.reachable[p.index()]
            || p == def_bb
            || dom.dominates(normal_bb, p)
    })
}

#[allow(clippy::too_many_arguments)]
fn check_value_dominates_use(
    func: &Function,
    dom: &DomTree,
    preds: &[Vec<BlockId>],
    inst_pos: &[(BlockId, usize)],
    use_bb: BlockId,
    use_pos: usize,
    use_inst: InstId,
    val: ValueId,
    reachable: bool,
    errors: &mut Vec<VerifyError>,
) -> Option<TypeId> {
    let fid = Some(func.id);
    let Some(meta) = func.value_meta(val) else {
        push_err(
            errors,
            fid,
            Some(use_bb),
            Some(use_inst),
            VerifyErrorKind::OutOfBounds,
            format!("operand {val} is out of bounds"),
        );
        return None;
    };
    if !reachable || meta.flags.contains(ValueFlags::IS_PARAM) {
        return Some(meta.ty);
    }
    let def_inst = InstId::new(meta.def);
    if def_inst.index() >= func.insts.len() {
        push_err(
            errors,
            fid,
            Some(use_bb),
            Some(use_inst),
            VerifyErrorKind::Structure,
            format!("operand {val} references invalid defining instruction {def_inst}"),
        );
        return Some(meta.ty);
    }
    let (def_bb, def_pos) = inst_pos[def_inst.index()];
    if def_bb.is_invalid() {
        push_err(
            errors,
            fid,
            Some(use_bb),
            Some(use_inst),
            VerifyErrorKind::DominanceViolation,
            format!("operand {val} is defined by unlinked instruction {def_inst}"),
        );
        return Some(meta.ty);
    }

    let def_record = func.insts[def_inst.index()];
    let ok = if def_record.op == Opcode::Invoke {
        let ops = func.inst_raw_operands(&def_record);
        if let (Some(&normal_raw), Some(&unwind_raw)) = (ops.first(), ops.get(1)) {
            invoke_normal_edge_dominates(
                dom,
                preds,
                def_bb,
                BlockId::new(normal_raw),
                BlockId::new(unwind_raw),
                use_bb,
            )
        } else {
            false
        }
    } else if def_bb == use_bb {
        def_pos < use_pos
    } else {
        dom.strictly_dominates(def_bb, use_bb)
    };

    if !ok {
        push_err(
            errors,
            fid,
            Some(use_bb),
            Some(use_inst),
            VerifyErrorKind::DominanceViolation,
            format!(
                "operand {val} (defined in {def_bb}) does not strictly dominate use in {use_bb}"
            ),
        );
    }
    Some(meta.ty)
}

#[allow(clippy::too_many_arguments)]
fn check_value_dominates_phi_edge(
    func: &Function,
    dom: &DomTree,
    preds: &[Vec<BlockId>],
    inst_pos: &[(BlockId, usize)],
    phi_bb: BlockId,
    phi_inst: InstId,
    pred_bb: BlockId,
    val: ValueId,
    errors: &mut Vec<VerifyError>,
) -> Option<TypeId> {
    let fid = Some(func.id);
    let Some(meta) = func.value_meta(val) else {
        push_err(
            errors,
            fid,
            Some(phi_bb),
            Some(phi_inst),
            VerifyErrorKind::OutOfBounds,
            format!("Phi incoming value {val} is out of bounds"),
        );
        return None;
    };
    if pred_bb.index() >= dom.reachable.len()
        || !dom.reachable[pred_bb.index()]
        || meta.flags.contains(ValueFlags::IS_PARAM)
    {
        return Some(meta.ty);
    }
    let def_inst = InstId::new(meta.def);
    if def_inst.index() >= func.insts.len() {
        push_err(
            errors,
            fid,
            Some(phi_bb),
            Some(phi_inst),
            VerifyErrorKind::Structure,
            format!("Phi incoming value {val} references invalid defining inst {def_inst}"),
        );
        return Some(meta.ty);
    }
    let (def_bb, _) = inst_pos[def_inst.index()];
    if def_bb.is_invalid() {
        push_err(
            errors,
            fid,
            Some(phi_bb),
            Some(phi_inst),
            VerifyErrorKind::DominanceViolation,
            format!("Phi incoming value {val} is defined by unlinked inst {def_inst}"),
        );
        return Some(meta.ty);
    }
    let def_record = func.insts[def_inst.index()];
    let ok = if def_record.op == Opcode::Invoke {
        let ops = func.inst_raw_operands(&def_record);
        if let (Some(&normal_raw), Some(&unwind_raw)) = (ops.first(), ops.get(1)) {
            let normal_bb = BlockId::new(normal_raw);
            let unwind_bb = BlockId::new(unwind_raw);
            (normal_bb != unwind_bb && pred_bb == def_bb && phi_bb == normal_bb)
                || invoke_normal_edge_dominates(dom, preds, def_bb, normal_bb, unwind_bb, pred_bb)
        } else {
            false
        }
    } else {
        dom.dominates(def_bb, pred_bb)
    };
    if !ok {
        push_err(
            errors,
            fid,
            Some(phi_bb),
            Some(phi_inst),
            VerifyErrorKind::DominanceViolation,
            format!(
                "Phi incoming value {val} (defined in {def_bb}) does not dominate predecessor {pred_bb}"
            ),
        );
    }
    Some(meta.ty)
}

fn check_align(
    align: u32,
    fid: Option<FuncId>,
    bb: BlockId,
    inst_id: InstId,
    op: Opcode,
    errors: &mut Vec<VerifyError>,
) {
    if align == 0 || !align.is_power_of_two() {
        push_err(
            errors,
            fid,
            Some(bb),
            Some(inst_id),
            VerifyErrorKind::InvalidAlignment,
            format!("{op} has invalid alignment {align} (must be non-zero power of two)"),
        );
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn verify_instruction(
    module: &Module,
    func: &Function,
    dom: &DomTree,
    preds: &[Vec<BlockId>],
    inst_pos: &[(BlockId, usize)],
    bb: BlockId,
    reachable: bool,
    inst_id: InstId,
    pos: usize,
    inst: &Inst,
    errors: &mut Vec<VerifyError>,
) {
    let fid = Some(func.id);
    let ops = func.inst_raw_operands(inst);
    let res_ty = if inst.result.is_valid() {
        func.value_type(inst.result).unwrap_or(TypeId::INVALID)
    } else {
        TypeId::VOID
    };
    let ptr_bits = module.target.pointer_bits() as u32;

    let use_val = |raw: u32, errors: &mut Vec<VerifyError>| -> Option<TypeId> {
        check_value_dominates_use(
            func,
            dom,
            preds,
            inst_pos,
            bb,
            pos,
            inst_id,
            ValueId::new(raw),
            reachable,
            errors,
        )
    };

    let expect_ops = |expected: usize, errors: &mut Vec<VerifyError>| -> bool {
        if ops.len() != expected {
            push_err(
                errors,
                fid,
                Some(bb),
                Some(inst_id),
                VerifyErrorKind::TypeMismatch,
                format!(
                    "{} expects {expected} operand word(s), found {}",
                    inst.op,
                    ops.len()
                ),
            );
            false
        } else {
            true
        }
    };

    if inst.op.supports_fast_math() && (inst.flags.raw() & !InstFlags::FM_ALL.raw()) != 0 {
        push_err(
            errors,
            fid,
            Some(bb),
            Some(inst_id),
            VerifyErrorKind::TypeMismatch,
            format!(
                "invalid fast-math flags {:#x} on {}",
                inst.flags.raw(),
                inst.op
            ),
        );
    }

    match inst.op {
        Opcode::ConstInt => {
            if inst.ops_len != 0 {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::Structure,
                    format!("const_int must have ops_len == 0, found {}", inst.ops_len),
                );
            }
            if !res_ty.is_int() {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("const_int result must be integer type, found {res_ty}"),
                );
            }
            match func.aux_consts.get(inst.ops_start as usize) {
                Some(ConstData::Int(_)) => {}
                _ => push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::OutOfBounds,
                    format!(
                        "const_int aux_consts index {} invalid or wrong kind",
                        inst.ops_start
                    ),
                ),
            }
        }
        Opcode::ConstFloat => {
            if inst.ops_len != 0 {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::Structure,
                    format!("const_float must have ops_len == 0, found {}", inst.ops_len),
                );
            }
            if !res_ty.is_float() {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("const_float result must be float type, found {res_ty}"),
                );
            }
            match func.aux_consts.get(inst.ops_start as usize) {
                Some(ConstData::Float(_)) => {}
                _ => push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::OutOfBounds,
                    format!(
                        "const_float aux_consts index {} invalid or wrong kind",
                        inst.ops_start
                    ),
                ),
            }
        }
        Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison => {
            expect_ops(0, errors);
            if !res_ty.is_valid() || res_ty.is_void() || res_ty.is_token() {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("{} cannot produce type {res_ty}", inst.op),
                );
            }
        }
        Opcode::ConstVec => {
            if inst.ops_len != 0 {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::Structure,
                    format!("const_vec must have ops_len == 0, found {}", inst.ops_len),
                );
            }
            let Some((width, _, _)) = res_ty.vec_info() else {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("const_vec result must be vector type, found {res_ty}"),
                );
                return;
            };
            match func.aux_consts.get(inst.ops_start as usize) {
                Some(ConstData::Vec { bytes, len }) => {
                    if *len as u32 != width.bytes() {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::TypeMismatch,
                            format!(
                                "const_vec byte length {len} does not match vector width {} ({} bytes)",
                                width,
                                width.bytes()
                            ),
                        );
                    }
                    let used = (*len as usize).min(bytes.len());
                    if bytes[used..].iter().any(|&b| b != 0) {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::Structure,
                            format!("const_vec unused trailing bytes [{used}..64] must be zeroed"),
                        );
                    }
                }
                _ => push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::OutOfBounds,
                    format!(
                        "const_vec aux_consts index {} invalid or wrong kind",
                        inst.ops_start
                    ),
                ),
            }
        }
        Opcode::Phi => {
            if !ops.len().is_multiple_of(2) {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::PhiRule,
                    format!("Phi has odd operand word count {}", ops.len()),
                );
                return;
            }
            let expected_preds = &preds[bb.index()];
            let mut seen_preds: HashSet<BlockId> = HashSet::new();
            let mut i = 0;
            while i < ops.len() {
                let pred = BlockId::new(ops[i]);
                let val = ValueId::new(ops[i + 1]);
                i += 2;

                if pred.is_invalid() || pred.index() >= func.blocks.len() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::PhiRule,
                        format!("Phi incoming predecessor {pred} is out of bounds"),
                    );
                    continue;
                }
                if !seen_preds.insert(pred) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::PhiRule,
                        format!("Phi has duplicate incoming predecessor {pred}"),
                    );
                }
                if !expected_preds.contains(&pred) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::PhiRule,
                        format!("Phi incoming block {pred} is not a CFG predecessor of {bb}"),
                    );
                }
                if let Some(vty) = check_value_dominates_phi_edge(
                    func, dom, preds, inst_pos, bb, inst_id, pred, val, errors,
                ) && vty != res_ty
                {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::PhiRule,
                        format!("Phi incoming value {val} has type {vty}, expected {res_ty}"),
                    );
                }
            }
            for &ep in expected_preds {
                if !seen_preds.contains(&ep) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::PhiRule,
                        format!("Phi in {bb} is missing incoming entry for predecessor {ep}"),
                    );
                }
            }
        }
        Opcode::ExtractResult => {
            if expect_ops(1, errors)
                && let Some(pty) = use_val(ops[0], errors)
            {
                if let Some((t0, t1)) = pty.pair_elements() {
                    let expected = match inst.aux {
                        0 => Some(t0),
                        1 => Some(t1),
                        _ => None,
                    };
                    match expected {
                        Some(et) if et == res_ty => {}
                        Some(et) => push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::TypeMismatch,
                            format!(
                                "extract_result index {} produces {et}, but result is {res_ty}",
                                inst.aux
                            ),
                        ),
                        None => push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::OutOfBounds,
                            format!(
                                "extract_result index {} out of range (must be 0 or 1)",
                                inst.aux
                            ),
                        ),
                    }
                } else if let Some((elem, count)) = pty.multi_elements() {
                    if (inst.aux as usize) >= (count as usize) {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::OutOfBounds,
                            format!(
                                "extract_result index {} out of range (must be < {count})",
                                inst.aux
                            ),
                        );
                    } else if elem != res_ty {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::TypeMismatch,
                            format!(
                                "extract_result index {} produces {elem}, but result is {res_ty}",
                                inst.aux
                            ),
                        );
                    }
                } else if pty == TypeId::TOKEN {
                    let src_val = ValueId::new(ops[0]);
                    let asm_outputs = func
                        .value_meta(src_val)
                        .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
                        .and_then(|m| func.insts.get(m.def as usize))
                        .filter(|def_inst| def_inst.op == Opcode::InlineAsm)
                        .and_then(|def_inst| func.aux_asm.get(def_inst.aux as usize))
                        .map(|asm| asm.output_types());
                    if let Some(output_tys) = asm_outputs {
                        match output_tys.get(inst.aux as usize).copied() {
                            Some(et) if et == res_ty => {}
                            Some(et) => push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::TypeMismatch,
                                format!(
                                    "extract_result index {} on inline_asm produces {et}, but result is {res_ty}",
                                    inst.aux
                                ),
                            ),
                            None => push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::OutOfBounds,
                                format!(
                                    "extract_result index {} out of range for inline_asm with {} outputs",
                                    inst.aux,
                                    output_tys.len()
                                ),
                            ),
                        }
                    } else {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::TypeMismatch,
                            format!(
                                "extract_result operand must be pair or inline_asm token, found {pty}"
                            ),
                        );
                    }
                } else {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "extract_result operand must be pair or inline_asm token, found {pty}"
                        ),
                    );
                }
            }
        }
        Opcode::Jump => {
            expect_ops(1, errors);
        }
        Opcode::Branch => {
            if expect_ops(3, errors)
                && let Some(cty) = use_val(ops[0], errors)
                && cty != TypeId::I1
            {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("branch condition must be i1, found {cty}"),
                );
            }
        }
        Opcode::Switch => {
            if expect_ops(2, errors) {
                let scrut_ty = use_val(ops[0], errors);
                let bits = scrut_ty.and_then(TypeId::int_bits);
                if bits.is_none() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("switch scrutinee must be integer, found {:?}", scrut_ty),
                    );
                }
                let Some(sw) = func.aux_switches.get(inst.aux as usize) else {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::OutOfBounds,
                        format!("switch aux index {} out of bounds", inst.aux),
                    );
                    return;
                };
                let max_key = bits.map_or(u128::MAX, |w| {
                    if w == 128 {
                        u128::MAX
                    } else {
                        (1u128 << w) - 1
                    }
                });
                let mut seen_keys = HashSet::new();
                for &(key, _) in &sw.cases {
                    if !seen_keys.insert(key) {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::TerminatorRule,
                            format!("switch has duplicate case key {key}"),
                        );
                    }
                    if key > max_key {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::TypeMismatch,
                            format!("switch case key {key} exceeds scrutinee range 0..={max_key}"),
                        );
                    }
                }
            }
        }
        Opcode::Return => {
            if ops.len() != func.sig.returns.len() {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!(
                        "return provides {} value(s), function signature expects {}",
                        ops.len(),
                        func.sig.returns.len()
                    ),
                );
            }
            for (idx, &raw) in ops.iter().enumerate() {
                if let Some(vty) = use_val(raw, errors)
                    && let Some(&expected) = func.sig.returns.get(idx)
                    && vty != expected
                {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("return value {idx} has type {vty}, expected {expected}"),
                    );
                }
            }
        }
        Opcode::Unreachable => {
            expect_ops(0, errors);
        }
        Opcode::Trap => {
            expect_ops(0, errors);
            if TrapCode::from_u16(inst.aux).is_none() {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::OutOfBounds,
                    format!("invalid TrapCode {}", inst.aux),
                );
            }
        }
        Opcode::Call | Opcode::IndirectCall | Opcode::TailCall | Opcode::Invoke => {
            verify_call_like(
                module, func, dom, preds, inst_pos, bb, reachable, inst_id, pos, inst, res_ty,
                errors,
            );
        }
        Opcode::LandingPad => {
            expect_ops(0, errors);
            if !res_ty.is_valid() || res_ty.is_void() || res_ty.is_token() {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("landingpad cannot produce type {res_ty}"),
                );
            }
            match func.aux_eh.get(inst.aux as usize) {
                Some(EhAux::LandingPad {
                    personality,
                    clauses,
                    ..
                }) => {
                    if personality.is_invalid() || personality.index() >= module.func_index.len() {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::OutOfBounds,
                            format!("landingpad personality {personality} is out of bounds"),
                        );
                    }
                    for clause in clauses {
                        match clause {
                            EhClause::Catch(g) => {
                                verify_global_ref(module, *g, fid, Some(bb), Some(inst_id), errors);
                            }
                            EhClause::CatchAll => {}
                            EhClause::Filter(gs) => {
                                for &g in gs {
                                    verify_global_ref(
                                        module,
                                        g,
                                        fid,
                                        Some(bb),
                                        Some(inst_id),
                                        errors,
                                    );
                                }
                            }
                        }
                    }
                }
                _ => push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::OutOfBounds,
                    format!("landingpad aux_eh index {} invalid or wrong kind", inst.aux),
                ),
            }
        }
        Opcode::Resume => {
            if expect_ops(1, errors) {
                use_val(ops[0], errors);
            }
        }
        Opcode::CatchSwitch => {
            expect_ops(0, errors);
            if res_ty != TypeId::TOKEN {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("catchswitch must produce token, found {res_ty}"),
                );
            }
            match func.aux_eh.get(inst.aux as usize) {
                Some(EhAux::CatchSwitch {
                    parent_pad,
                    handlers,
                    ..
                }) => {
                    if handlers.is_empty() {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::EhRule,
                            "catchswitch must have at least one handler block",
                        );
                    }
                    if let Some(p) = *parent_pad
                        && let Some(pty) = use_val(p.raw(), errors)
                        && pty != TypeId::TOKEN
                    {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::TypeMismatch,
                            format!("catchswitch parent_pad must be token, found {pty}"),
                        );
                    }
                }
                _ => push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::OutOfBounds,
                    format!(
                        "catchswitch aux_eh index {} invalid or wrong kind",
                        inst.aux
                    ),
                ),
            }
        }
        Opcode::CatchPad => {
            if res_ty != TypeId::TOKEN {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("catchpad must produce token, found {res_ty}"),
                );
            }
            if ops.is_empty() {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::EhRule,
                    "catchpad requires a switch_token operand",
                );
            } else {
                if let Some(sty) = use_val(ops[0], errors)
                    && sty != TypeId::TOKEN
                {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("catchpad switch_token must be token, found {sty}"),
                    );
                }
                for &arg in &ops[1..] {
                    use_val(arg, errors);
                }
            }
        }
        Opcode::CleanupPad => {
            if res_ty != TypeId::TOKEN {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("cleanuppad must produce token, found {res_ty}"),
                );
            }
            let has_parent = inst.flags.contains(InstFlags::HAS_PARENT_PAD);
            if has_parent {
                if ops.is_empty() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::EhRule,
                        "cleanuppad with HAS_PARENT_PAD missing parent_pad operand",
                    );
                } else {
                    if let Some(pty) = use_val(ops[0], errors)
                        && pty != TypeId::TOKEN
                    {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::TypeMismatch,
                            format!("cleanuppad parent_pad must be token, found {pty}"),
                        );
                    }
                    for &arg in &ops[1..] {
                        use_val(arg, errors);
                    }
                }
            } else {
                for &arg in ops {
                    use_val(arg, errors);
                }
            }
        }
        Opcode::CatchRet => {
            if expect_ops(2, errors)
                && let Some(pty) = use_val(ops[0], errors)
                && pty != TypeId::TOKEN
            {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("catchret pad operand must be token, found {pty}"),
                );
            }
        }
        Opcode::CleanupRet => {
            let expected = if inst.flags.contains(InstFlags::HAS_UNWIND_DEST) {
                2
            } else {
                1
            };
            if expect_ops(expected, errors)
                && let Some(pty) = use_val(ops[0], errors)
                && pty != TypeId::TOKEN
            {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("cleanupret pad operand must be token, found {pty}"),
                );
            }
        }

        // Integer & Bitwise binary ops (scalar int OR int-vec)
        Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::SDiv
        | Opcode::UDiv
        | Opcode::SRem
        | Opcode::URem
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr
        | Opcode::Rotl
        | Opcode::Rotr => {
            if expect_ops(2, errors) {
                let ta = use_val(ops[0], errors);
                let tb = use_val(ops[1], errors);
                if !res_ty.is_int_or_int_vec() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "{} requires integer or integer-vector type, found {res_ty}",
                            inst.op
                        ),
                    );
                }
                if ta != Some(res_ty) || tb != Some(res_ty) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "{} operand types ({ta:?}, {tb:?}) must match result {res_ty}",
                            inst.op
                        ),
                    );
                }
            }
        }
        // Integer & Bitwise unary ops
        Opcode::Neg | Opcode::Not | Opcode::Clz | Opcode::Ctz | Opcode::Popcnt | Opcode::BitRev => {
            if expect_ops(1, errors) {
                let ta = use_val(ops[0], errors);
                if !res_ty.is_int_or_int_vec() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "{} requires integer or integer-vector type, found {res_ty}",
                            inst.op
                        ),
                    );
                }
                if ta != Some(res_ty) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("{} operand type {ta:?} must match result {res_ty}", inst.op),
                    );
                }
            }
        }
        Opcode::Bswap => {
            if expect_ops(1, errors) {
                let ta = use_val(ops[0], errors);
                let valid_bswap = matches!(
                    res_ty,
                    TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::I128
                ) || matches!(
                    res_ty.vec_info(),
                    Some((_, LaneType::I16 | LaneType::I32 | LaneType::I64, _))
                );
                if !valid_bswap || ta != Some(res_ty) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "bswap requires >=16-bit int or int-vec matching result, found {ta:?} -> {res_ty}"
                        ),
                    );
                }
            }
        }
        Opcode::AddOverflow | Opcode::SubOverflow | Opcode::MulOverflow => {
            if expect_ops(2, errors) {
                let ta = use_val(ops[0], errors);
                let tb = use_val(ops[1], errors);
                if let Some((vty, fty)) = res_ty.pair_elements() {
                    if !vty.is_int() || fty != TypeId::I1 || ta != Some(vty) || tb != Some(vty) {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::TypeMismatch,
                            format!(
                                "{} expects matching scalar ints returning (T, i1), found ({ta:?}, {tb:?}) -> {res_ty}",
                                inst.op
                            ),
                        );
                    }
                } else {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("{} must return pair (T, i1), found {res_ty}", inst.op),
                    );
                }
            }
        }
        Opcode::AddCarry | Opcode::SubBorrow => {
            if expect_ops(3, errors) {
                let ta = use_val(ops[0], errors);
                let tb = use_val(ops[1], errors);
                let tc = use_val(ops[2], errors);
                if let Some((vty, fty)) = res_ty.pair_elements() {
                    if !vty.is_int()
                        || fty != TypeId::I1
                        || ta != Some(vty)
                        || tb != Some(vty)
                        || tc != Some(TypeId::I1)
                    {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::TypeMismatch,
                            format!(
                                "{} expects (T, T, i1) -> (T, i1), found ({ta:?}, {tb:?}, {tc:?}) -> {res_ty}",
                                inst.op
                            ),
                        );
                    }
                } else {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("{} must return pair (T, i1), found {res_ty}", inst.op),
                    );
                }
            }
        }
        Opcode::ICmp => {
            if ICmpPred::from_u16(inst.aux).is_none() {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::OutOfBounds,
                    format!("invalid ICmpPred {}", inst.aux),
                );
            }
            if expect_ops(2, errors) {
                let ta = use_val(ops[0], errors);
                let tb = use_val(ops[1], errors);
                if let (Some(a), Some(b)) = (ta, tb) {
                    if a != b {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::TypeMismatch,
                            format!("icmp operands must have identical types, found {a} and {b}"),
                        );
                    } else if a.is_int() || a.is_ptr() {
                        if res_ty != TypeId::I1 {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::TypeMismatch,
                                format!("scalar icmp must return i1, found {res_ty}"),
                            );
                        }
                    } else if a.is_int_vec() {
                        if Some(res_ty) != a.vec_mask_type() {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::TypeMismatch,
                                format!(
                                    "vector icmp must return {:?}, found {res_ty}",
                                    a.vec_mask_type()
                                ),
                            );
                        }
                    } else {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::TypeMismatch,
                            format!("icmp does not accept type {a}"),
                        );
                    }
                }
            }
        }
        Opcode::Select => {
            if expect_ops(3, errors) {
                let tc = use_val(ops[0], errors);
                let tt = use_val(ops[1], errors);
                let tf = use_val(ops[2], errors);
                if tc != Some(TypeId::I1) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("select condition must be i1, found {tc:?}"),
                    );
                }
                if res_ty.is_void() || res_ty.is_token() || tt != Some(res_ty) || tf != Some(res_ty)
                {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("select arms ({tt:?}, {tf:?}) must match non-void result {res_ty}"),
                    );
                }
            }
        }
        Opcode::Trunc => {
            if expect_ops(1, errors)
                && let Some(src) = use_val(ops[0], errors)
            {
                let ok = match (src.int_bits(), res_ty.int_bits()) {
                    (Some(sb), Some(db)) => db < sb,
                    _ => false,
                };
                if !ok {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "trunc requires strictly narrower integer target ({src} -> {res_ty})"
                        ),
                    );
                }
            }
        }
        Opcode::ZExt | Opcode::SExt => {
            if expect_ops(1, errors)
                && let Some(src) = use_val(ops[0], errors)
            {
                let ok = match (src.int_bits(), res_ty.int_bits()) {
                    (Some(sb), Some(db)) => db > sb,
                    _ => match (src.vec_info(), res_ty.vec_info()) {
                        (Some((_, sl, sn)), Some((_, dl, dn))) => {
                            sn == dn && sl.is_int() && dl.is_int() && sl.bits() < dl.bits()
                        }
                        _ => false,
                    },
                };
                if !ok {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "{} requires strictly wider integer target ({src} -> {res_ty})",
                            inst.op
                        ),
                    );
                }
            }
        }
        Opcode::PtrToInt => {
            if expect_ops(1, errors)
                && let Some(src) = use_val(ops[0], errors)
                && (!src.is_ptr() || !res_ty.is_int())
            {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("ptrtoint requires ptr -> int, found {src} -> {res_ty}"),
                );
            }
        }
        Opcode::IntToPtr => {
            if expect_ops(1, errors)
                && let Some(src) = use_val(ops[0], errors)
                && (!src.is_int() || !res_ty.is_ptr())
            {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("inttoptr requires int -> ptr, found {src} -> {res_ty}"),
                );
            }
        }
        Opcode::Bitcast => {
            if expect_ops(1, errors)
                && let Some(src) = use_val(ops[0], errors)
            {
                let sb = src.bit_width(ptr_bits);
                let db = res_ty.bit_width(ptr_bits);
                if sb.is_none() || sb != db {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "bitcast requires equal bit widths ({src} [{sb:?}] -> {res_ty} [{db:?}])"
                        ),
                    );
                }
            }
        }

        // IEEE-754 Floating-Point ops
        Opcode::FAdd
        | Opcode::FSub
        | Opcode::FMul
        | Opcode::FDiv
        | Opcode::FRem
        | Opcode::FMin
        | Opcode::FMax
        | Opcode::FCopySign => {
            if expect_ops(2, errors) {
                let ta = use_val(ops[0], errors);
                let tb = use_val(ops[1], errors);
                if !res_ty.is_float_or_float_vec() || ta != Some(res_ty) || tb != Some(res_ty) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "{} requires matching float or float-vector operands ({ta:?}, {tb:?}) -> {res_ty}",
                            inst.op
                        ),
                    );
                }
            }
        }
        Opcode::FNeg
        | Opcode::FAbs
        | Opcode::FSqrt
        | Opcode::FCeil
        | Opcode::FFloor
        | Opcode::FTrunc
        | Opcode::FRound => {
            if expect_ops(1, errors) {
                let ta = use_val(ops[0], errors);
                if !res_ty.is_float_or_float_vec() || ta != Some(res_ty) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "{} requires float or float-vector operand ({ta:?} -> {res_ty})",
                            inst.op
                        ),
                    );
                }
            }
        }
        Opcode::Fma => {
            if expect_ops(3, errors) {
                let ta = use_val(ops[0], errors);
                let tb = use_val(ops[1], errors);
                let tc = use_val(ops[2], errors);
                if !res_ty.is_float_or_float_vec()
                    || ta != Some(res_ty)
                    || tb != Some(res_ty)
                    || tc != Some(res_ty)
                {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("fma requires 3 matching float/float-vec operands -> {res_ty}"),
                    );
                }
            }
        }
        Opcode::FCmp => {
            if FCmpPred::from_u16(inst.aux).is_none() {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::OutOfBounds,
                    format!("invalid FCmpPred {}", inst.aux),
                );
            }
            if expect_ops(2, errors) {
                let ta = use_val(ops[0], errors);
                let tb = use_val(ops[1], errors);
                if let (Some(a), Some(b)) = (ta, tb) {
                    if a != b {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::TypeMismatch,
                            format!("fcmp operands must have identical types, found {a} and {b}"),
                        );
                    } else if a.is_float() {
                        if res_ty != TypeId::I1 {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::TypeMismatch,
                                format!("scalar fcmp must return i1, found {res_ty}"),
                            );
                        }
                    } else if a.is_float_vec() {
                        if Some(res_ty) != a.vec_mask_type() {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::TypeMismatch,
                                format!(
                                    "vector fcmp must return {:?}, found {res_ty}",
                                    a.vec_mask_type()
                                ),
                            );
                        }
                    } else {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::TypeMismatch,
                            format!("fcmp requires float or float-vector operands, found {a}"),
                        );
                    }
                }
            }
        }
        Opcode::FPTrunc => {
            if expect_ops(1, errors)
                && let Some(src) = use_val(ops[0], errors)
            {
                let ok = match (src.float_bits(), res_ty.float_bits()) {
                    (Some(sb), Some(db)) => db < sb,
                    _ => false,
                };
                if !ok {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("fptrunc requires strictly narrower float ({src} -> {res_ty})"),
                    );
                }
            }
        }
        Opcode::FPExt => {
            if expect_ops(1, errors)
                && let Some(src) = use_val(ops[0], errors)
            {
                let ok = match (src.float_bits(), res_ty.float_bits()) {
                    (Some(sb), Some(db)) => db > sb,
                    _ => false,
                };
                if !ok {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("fpext requires strictly wider float ({src} -> {res_ty})"),
                    );
                }
            }
        }
        Opcode::SIToFP | Opcode::UIToFP => {
            if expect_ops(1, errors)
                && let Some(src) = use_val(ops[0], errors)
                && (!src.is_int() || !res_ty.is_float())
            {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("{} requires int -> float, found {src} -> {res_ty}", inst.op),
                );
            }
        }
        Opcode::FPToSI | Opcode::FPToUI | Opcode::FPToSISat | Opcode::FPToUISat => {
            if expect_ops(1, errors)
                && let Some(src) = use_val(ops[0], errors)
                && (!src.is_float() || !res_ty.is_int())
            {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("{} requires float -> int, found {src} -> {res_ty}", inst.op),
                );
            }
        }

        // Memory, Lifetimes & Atomics
        Opcode::AddrOfSlot => {
            if expect_ops(1, errors) {
                if res_ty != TypeId::PTR {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("slot_addr must return ptr, found {res_ty}"),
                    );
                }
                let slot = SlotId::new(ops[0]);
                if slot.is_invalid() || slot.index() >= func.slots.len() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::OutOfBounds,
                        format!("slot_addr references out-of-bounds slot {slot}"),
                    );
                }
            }
        }
        Opcode::AddrOfGlobal => {
            if expect_ops(1, errors) {
                if res_ty != TypeId::PTR {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("global_addr must return ptr, found {res_ty}"),
                    );
                }
                let gref = if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                    GlobalRef::Func(FuncId::new(ops[0]))
                } else {
                    GlobalRef::Data(DataId::new(ops[0]))
                };
                verify_global_ref(module, gref, fid, Some(bb), Some(inst_id), errors);
            }
        }
        Opcode::PtrOffset => {
            if expect_ops(2, errors) {
                let tb = use_val(ops[0], errors);
                let to = use_val(ops[1], errors);
                if res_ty != TypeId::PTR
                    || tb != Some(TypeId::PTR)
                    || !matches!(to, Some(TypeId::I32 | TypeId::I64))
                {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "ptr_offset requires (ptr, i32|i64) -> ptr, found ({tb:?}, {to:?}) -> {res_ty}"
                        ),
                    );
                }
            }
        }
        Opcode::Load => {
            if expect_ops(2, errors) {
                let tp = use_val(ops[0], errors);
                check_align(ops[1], fid, bb, inst_id, inst.op, errors);
                if tp != Some(TypeId::PTR) || !res_ty.is_memory_type() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "load requires ptr operand and loadable result type, found {tp:?} -> {res_ty}"
                        ),
                    );
                }
            }
        }
        Opcode::Store => {
            if expect_ops(3, errors) {
                let tp = use_val(ops[0], errors);
                let tv = use_val(ops[1], errors);
                check_align(ops[2], fid, bb, inst_id, inst.op, errors);
                if tp != Some(TypeId::PTR) || !tv.is_some_and(TypeId::is_memory_type) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("store requires (ptr, memory_ty), found ({tp:?}, {tv:?})"),
                    );
                }
            }
        }
        Opcode::Memcpy | Opcode::Memmove => {
            if expect_ops(4, errors) {
                let td = use_val(ops[0], errors);
                let ts = use_val(ops[1], errors);
                let tl = use_val(ops[2], errors);
                check_align(ops[3], fid, bb, inst_id, inst.op, errors);
                if td != Some(TypeId::PTR) || ts != Some(TypeId::PTR) || tl != Some(TypeId::I64) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "{} requires (ptr, ptr, i64), found ({td:?}, {ts:?}, {tl:?})",
                            inst.op
                        ),
                    );
                }
            }
        }
        Opcode::Memset => {
            if expect_ops(4, errors) {
                let td = use_val(ops[0], errors);
                let tb = use_val(ops[1], errors);
                let tl = use_val(ops[2], errors);
                check_align(ops[3], fid, bb, inst_id, inst.op, errors);
                if td != Some(TypeId::PTR) || tb != Some(TypeId::I8) || tl != Some(TypeId::I64) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("memset requires (ptr, i8, i64), found ({td:?}, {tb:?}, {tl:?})"),
                    );
                }
            }
        }
        Opcode::LifetimeStart | Opcode::LifetimeEnd => {
            if expect_ops(1, errors) {
                let slot = SlotId::new(ops[0]);
                if slot.is_invalid() || slot.index() >= func.slots.len() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::OutOfBounds,
                        format!("{} references out-of-bounds slot {slot}", inst.op),
                    );
                }
            }
        }
        Opcode::AtomicLoad => {
            if expect_ops(2, errors) {
                let tp = use_val(ops[0], errors);
                check_align(ops[1], fid, bb, inst_id, inst.op, errors);
                if tp != Some(TypeId::PTR) || !res_ty.is_atomic_type() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "atomic_load requires ptr and atomic scalar type, found {tp:?} -> {res_ty}"
                        ),
                    );
                }
                match AtomicOrder::from_u8(inst.aux as u8) {
                    Some(ord) if inst.aux <= 255 && ord.is_valid_load() => {}
                    _ => push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::InvalidAtomicOrder,
                        format!("invalid atomic_load ordering (aux={})", inst.aux),
                    ),
                }
            }
        }
        Opcode::AtomicStore => {
            if expect_ops(3, errors) {
                let tp = use_val(ops[0], errors);
                let tv = use_val(ops[1], errors);
                check_align(ops[2], fid, bb, inst_id, inst.op, errors);
                if tp != Some(TypeId::PTR) || !tv.is_some_and(TypeId::is_atomic_type) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("atomic_store requires (ptr, atomic_ty), found ({tp:?}, {tv:?})"),
                    );
                }
                match AtomicOrder::from_u8(inst.aux as u8) {
                    Some(ord) if inst.aux <= 255 && ord.is_valid_store() => {}
                    _ => push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::InvalidAtomicOrder,
                        format!("invalid atomic_store ordering (aux={})", inst.aux),
                    ),
                }
            }
        }
        Opcode::AtomicRmw => {
            if expect_ops(3, errors) {
                let tp = use_val(ops[0], errors);
                let tv = use_val(ops[1], errors);
                check_align(ops[2], fid, bb, inst_id, inst.op, errors);
                let op_opt = AtomicRmwOp::from_u16(inst.aux);
                if op_opt.is_none() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::OutOfBounds,
                        format!("invalid AtomicRmwOp {}", inst.aux),
                    );
                }
                if inst.flags.atomic_order().is_none() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::InvalidAtomicOrder,
                        "invalid AtomicRmw memory ordering",
                    );
                }
                let ty_ok = match op_opt {
                    Some(AtomicRmwOp::FAdd) => matches!(res_ty, TypeId::F32 | TypeId::F64),
                    Some(AtomicRmwOp::Xchg) => res_ty.is_atomic_type(),
                    Some(_) => res_ty.is_atomic_type() && !res_ty.is_ptr(),
                    None => false,
                };
                if tp != Some(TypeId::PTR) || tv != Some(res_ty) || !ty_ok {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "atomic_rmw ({op_opt:?}) type mismatch: ptr={tp:?}, val={tv:?}, res={res_ty}"
                        ),
                    );
                }
            }
        }
        Opcode::AtomicCmpXchg => {
            if expect_ops(4, errors) {
                let tp = use_val(ops[0], errors);
                let te = use_val(ops[1], errors);
                let td = use_val(ops[2], errors);
                check_align(ops[3], fid, bb, inst_id, inst.op, errors);
                let succ = AtomicOrder::from_u8((inst.aux & 0xFF) as u8);
                let fail = AtomicOrder::from_u8((inst.aux >> 8) as u8);
                match (succ, fail) {
                    (Some(s), Some(f)) if AtomicOrder::is_valid_cmpxchg_pair(s, f) => {}
                    _ => push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::InvalidAtomicOrder,
                        format!("invalid atomic_cmpxchg order pair ({succ:?}, {fail:?})"),
                    ),
                }
                if let Some((vty, fty)) = res_ty.pair_elements() {
                    if tp != Some(TypeId::PTR)
                        || !vty.is_atomic_type()
                        || fty != TypeId::I1
                        || te != Some(vty)
                        || td != Some(vty)
                    {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::TypeMismatch,
                            format!(
                                "atomic_cmpxchg expects (ptr, T, T) -> (T, i1), found ({tp:?}, {te:?}, {td:?}) -> {res_ty}"
                            ),
                        );
                    }
                } else {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("atomic_cmpxchg must return pair (T, i1), found {res_ty}"),
                    );
                }
            }
        }
        Opcode::Fence => {
            expect_ops(0, errors);
            match AtomicOrder::from_u8(inst.aux as u8) {
                Some(ord) if inst.aux <= 255 && ord.is_valid_fence() => {}
                _ => push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::InvalidAtomicOrder,
                    format!("invalid fence ordering (aux={})", inst.aux),
                ),
            }
        }

        // Wide SIMD (V128 / V256 / V512)
        Opcode::VecSplat => {
            if expect_ops(1, errors) {
                let ts = use_val(ops[0], errors);
                match res_ty.vec_info() {
                    Some((_, lane, _)) if ts == Some(lane.scalar_type()) => {}
                    _ => push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "vec_splat scalar {ts:?} does not match vector lane type of {res_ty}"
                        ),
                    ),
                }
            }
        }
        Opcode::VecExtractLane => {
            if expect_ops(1, errors)
                && let Some(tv) = use_val(ops[0], errors)
            {
                match tv.vec_info() {
                    Some((_, lane, count)) => {
                        if inst.aux >= count as u16 {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::OutOfBounds,
                                format!("vec_extract lane {} out of range 0..{count}", inst.aux),
                            );
                        }
                        if res_ty != lane.scalar_type() {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::TypeMismatch,
                                format!(
                                    "vec_extract result must be {}, found {res_ty}",
                                    lane.scalar_type()
                                ),
                            );
                        }
                    }
                    None => push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("vec_extract requires vector operand, found {tv}"),
                    ),
                }
            }
        }
        Opcode::VecInsertLane => {
            if expect_ops(2, errors) {
                let tv = use_val(ops[0], errors);
                let ts = use_val(ops[1], errors);
                match res_ty.vec_info() {
                    Some((_, lane, count)) => {
                        if inst.aux >= count as u16 {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::OutOfBounds,
                                format!("vec_insert lane {} out of range 0..{count}", inst.aux),
                            );
                        }
                        if tv != Some(res_ty) || ts != Some(lane.scalar_type()) {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::TypeMismatch,
                                format!(
                                    "vec_insert expects ({res_ty}, {}), found ({tv:?}, {ts:?})",
                                    lane.scalar_type()
                                ),
                            );
                        }
                    }
                    None => push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("vec_insert requires vector result type, found {res_ty}"),
                    ),
                }
            }
        }
        Opcode::VecShuffle => {
            if expect_ops(2, errors) {
                let ta = use_val(ops[0], errors);
                let tb = use_val(ops[1], errors);
                let Some((_, _, lanes)) = res_ty.vec_info() else {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("vec_shuffle requires vector result type, found {res_ty}"),
                    );
                    return;
                };
                if ta != Some(res_ty) || tb != Some(res_ty) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("vec_shuffle operands ({ta:?}, {tb:?}) must match {res_ty}"),
                    );
                }
                match func.aux_shuffles.get(inst.aux as usize) {
                    Some(sm) => {
                        let used = (sm.len as usize).min(sm.lanes.len());
                        if sm.lanes[used..].iter().any(|&b| b != 0) {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::Structure,
                                format!(
                                    "vec_shuffle unused trailing mask bytes [{used}..64] must be zeroed"
                                ),
                            );
                        }
                        if sm.len != lanes {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::TypeMismatch,
                                format!("vec_shuffle mask len {} != vector lanes {lanes}", sm.len),
                            );
                        } else {
                            let limit = lanes.saturating_mul(2);
                            for &idx in sm.as_slice() {
                                if idx >= limit {
                                    push_err(
                                        errors,
                                        fid,
                                        Some(bb),
                                        Some(inst_id),
                                        VerifyErrorKind::OutOfBounds,
                                        format!("vec_shuffle lane index {idx} >= 2 * {lanes}"),
                                    );
                                    break;
                                }
                            }
                        }
                    }
                    None => push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::OutOfBounds,
                        format!("vec_shuffle aux_shuffles index {} out of bounds", inst.aux),
                    ),
                }
            }
        }
        Opcode::VecSwizzle => {
            if expect_ops(2, errors) {
                let tt = use_val(ops[0], errors);
                let ti = use_val(ops[1], errors);
                match (res_ty.vec_info(), ti.and_then(TypeId::vec_info)) {
                    (Some((w1, _, n1)), Some((w2, l2, n2)))
                        if tt == Some(res_ty) && w1 == w2 && n1 == n2 && l2.is_int() => {}
                    _ => push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "vec_swizzle requires (vec, int_vec_same_lanes) -> vec, found ({tt:?}, {ti:?}) -> {res_ty}"
                        ),
                    ),
                }
            }
        }
        Opcode::VecReduceAdd | Opcode::VecReduceMin | Opcode::VecReduceMax => {
            if expect_ops(1, errors)
                && let Some(tv) = use_val(ops[0], errors)
            {
                match tv.vec_info() {
                    Some((_, lane, _)) if res_ty == lane.scalar_type() => {}
                    _ => push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "{} requires vector -> lane scalar, found {tv} -> {res_ty}",
                            inst.op
                        ),
                    ),
                }
            }
        }
        Opcode::VecReduceUMin
        | Opcode::VecReduceUMax
        | Opcode::VecReduceAnd
        | Opcode::VecReduceOr
        | Opcode::VecReduceXor => {
            if expect_ops(1, errors)
                && let Some(tv) = use_val(ops[0], errors)
            {
                match tv.vec_info() {
                    Some((_, lane, _)) if lane.is_int() && res_ty == lane.scalar_type() => {}
                    _ => push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "{} requires int vector -> int lane scalar, found {tv} -> {res_ty}",
                            inst.op
                        ),
                    ),
                }
            }
        }
        Opcode::VecPopcnt => {
            if expect_ops(1, errors) {
                let tv = use_val(ops[0], errors);
                if !res_ty.is_int_vec() || tv != Some(res_ty) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "vec_popcnt requires int vector -> same int vector, found {tv:?} -> {res_ty}"
                        ),
                    );
                }
            }
        }
        Opcode::VecAddSatS | Opcode::VecAddSatU | Opcode::VecSubSatS | Opcode::VecSubSatU => {
            if expect_ops(2, errors) {
                let ta = use_val(ops[0], errors);
                let tb = use_val(ops[1], errors);
                if !res_ty.is_int_vec() || ta != Some(res_ty) || tb != Some(res_ty) {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "{} requires matching int vectors, found ({ta:?}, {tb:?}) -> {res_ty}",
                            inst.op
                        ),
                    );
                }
            }
        }
        Opcode::VecSDot | Opcode::VecUDot => {
            if ops.len() != 2 && ops.len() != 3 {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("{} expects 2 or 3 operands, found {}", inst.op, ops.len()),
                );
                return;
            }
            let (t_acc, ta, tb) = if ops.len() == 3 {
                (
                    Some(use_val(ops[0], errors)),
                    use_val(ops[1], errors),
                    use_val(ops[2], errors),
                )
            } else {
                (None, use_val(ops[0], errors), use_val(ops[1], errors))
            };
            let Some((width, LaneType::I32, _)) = res_ty.vec_info() else {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("{} result must be V*(i32), found {res_ty}", inst.op),
                );
                return;
            };
            let expected_i8 = TypeId::vec(width, LaneType::I8);
            let expected_i16 = TypeId::vec(width, LaneType::I16);
            let inputs_ok = if inst.op == Opcode::VecSDot {
                (ta == Some(expected_i8) && tb == Some(expected_i8))
                    || (ta == Some(expected_i16) && tb == Some(expected_i16))
            } else {
                ta == Some(expected_i8) && tb == Some(expected_i8)
            };
            if !inputs_ok {
                let msg = if inst.op == Opcode::VecSDot {
                    format!(
                        "{} inputs must both be {expected_i8} or both be {expected_i16}, found ({ta:?}, {tb:?})",
                        inst.op
                    )
                } else {
                    format!(
                        "{} inputs must be {expected_i8}, found ({ta:?}, {tb:?})",
                        inst.op
                    )
                };
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    msg,
                );
            }
            if let Some(acc) = t_acc
                && acc != Some(res_ty)
            {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("{} accumulator must be {res_ty}, found {acc:?}", inst.op),
                );
            }
        }
        Opcode::VecSadZero => {
            if ops.len() != 1 && ops.len() != 2 {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("vec_sad_zero expects 1 or 2 operands, found {}", ops.len()),
                );
                return;
            }
            let (t_acc, tx) = if ops.len() == 2 {
                (Some(use_val(ops[0], errors)), use_val(ops[1], errors))
            } else {
                (None, use_val(ops[0], errors))
            };
            let Some((width, LaneType::I64, _)) = res_ty.vec_info() else {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("vec_sad_zero result must be V*(i64), found {res_ty}"),
                );
                return;
            };
            let expected_in = TypeId::vec(width, LaneType::I8);
            if tx != Some(expected_in) {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("vec_sad_zero input must be {expected_in}, found {tx:?}"),
                );
            }
            if let Some(acc) = t_acc
                && acc != Some(res_ty)
            {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("vec_sad_zero accumulator must be {res_ty}, found {acc:?}"),
                );
            }
        }
        Opcode::VecMovemask => {
            if expect_ops(1, errors)
                && let Some(tv) = use_val(ops[0], errors)
            {
                match tv.vec_info() {
                    Some((_, _, lanes)) => {
                        let ok = matches!(res_ty, TypeId::I16 | TypeId::I32 | TypeId::I64)
                            && res_ty.int_bits().is_some_and(|b| b >= lanes);
                        if !ok {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::TypeMismatch,
                                format!(
                                    "vec_movemask of {tv} ({lanes} lanes) requires i16|i32|i64 with width >= {lanes}, found {res_ty}"
                                ),
                            );
                        }
                    }
                    None => push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!("vec_movemask requires vector operand, found {tv}"),
                    ),
                }
            }
        }
        Opcode::VecSelect => {
            if expect_ops(3, errors) {
                let tm = use_val(ops[0], errors);
                let tt = use_val(ops[1], errors);
                let tf = use_val(ops[2], errors);
                let ok = res_ty.vec_mask_type().is_some_and(|m| tm == Some(m))
                    && tt == Some(res_ty)
                    && tf == Some(res_ty);
                if !ok {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "vec_select expects (mask, {res_ty}, {res_ty}), found ({tm:?}, {tt:?}, {tf:?})"
                        ),
                    );
                }
            }
        }
        Opcode::VecMaskedLoad => {
            if expect_ops(4, errors) {
                let tp = use_val(ops[0], errors);
                let tm = use_val(ops[1], errors);
                let tpass = use_val(ops[2], errors);
                check_align(ops[3], fid, bb, inst_id, inst.op, errors);
                let ok = tp == Some(TypeId::PTR)
                    && res_ty.vec_mask_type().is_some_and(|m| tm == Some(m))
                    && tpass == Some(res_ty);
                if !ok {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "vec_masked_load type mismatch: ptr={tp:?}, mask={tm:?}, passthru={tpass:?}, res={res_ty}"
                        ),
                    );
                }
            }
        }
        Opcode::VecMaskedStore => {
            if expect_ops(4, errors) {
                let tp = use_val(ops[0], errors);
                let tm = use_val(ops[1], errors);
                let tv = use_val(ops[2], errors);
                check_align(ops[3], fid, bb, inst_id, inst.op, errors);
                let ok = tp == Some(TypeId::PTR)
                    && tv
                        .and_then(TypeId::vec_mask_type)
                        .is_some_and(|m| tm == Some(m));
                if !ok {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::TypeMismatch,
                        format!(
                            "vec_masked_store type mismatch: ptr={tp:?}, mask={tm:?}, val={tv:?}"
                        ),
                    );
                }
            }
        }
        Opcode::InlineAsm => {
            expect_ops(0, errors);
            let Some(asm) = func.aux_asm.get(inst.aux as usize) else {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::OutOfBounds,
                    format!("inline_asm aux index {} out of bounds", inst.aux),
                );
                return;
            };
            let output_tys = asm.output_types();
            if inst.result.is_valid() {
                if res_ty.is_token() {
                    if output_tys.len() < 2 {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::InvalidType,
                            format!(
                                "inline_asm cannot produce token result with {} output(s) (requires >= 2)",
                                output_tys.len()
                            ),
                        );
                    }
                } else if let Some((t0, t1)) = res_ty.pair_elements() {
                    if output_tys.len() != 2 || output_tys[0] != t0 || output_tys[1] != t1 {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(inst_id),
                            VerifyErrorKind::TypeMismatch,
                            format!(
                                "inline_asm pair result {res_ty} does not match output operand types {output_tys:?}"
                            ),
                        );
                    }
                } else if !res_ty.is_memory_type() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::InvalidType,
                        format!("inline_asm cannot produce result type {res_ty}"),
                    );
                }
            }
            for operand in &asm.operands {
                match operand {
                    AsmOperandKind::In { value, .. } => {
                        if let Some(in_ty) = use_val(value.raw(), errors)
                            && !in_ty.is_memory_type()
                        {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::InvalidType,
                                format!("inline_asm input has invalid type {in_ty}"),
                            );
                        }
                    }
                    AsmOperandKind::InOut {
                        in_value, out_ty, ..
                    }
                    | AsmOperandKind::InLateOut {
                        in_value, out_ty, ..
                    } => {
                        if let Some(in_ty) = use_val(in_value.raw(), errors)
                            && !in_ty.is_memory_type()
                        {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::InvalidType,
                                format!("inline_asm in-out input has invalid type {in_ty}"),
                            );
                        }
                        if !out_ty.is_memory_type() {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::InvalidType,
                                format!("inline_asm in-out output has invalid type {out_ty}"),
                            );
                        }
                    }
                    AsmOperandKind::Out { ty, .. } | AsmOperandKind::LateOut { ty, .. } => {
                        if !ty.is_memory_type() {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(inst_id),
                                VerifyErrorKind::InvalidType,
                                format!("inline_asm output has invalid type {ty}"),
                            );
                        }
                    }
                    AsmOperandKind::Sym(g) => {
                        verify_global_ref(module, *g, fid, Some(bb), Some(inst_id), errors);
                    }
                    AsmOperandKind::Const(_) => {}
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_call_like(
    module: &Module,
    func: &Function,
    dom: &DomTree,
    preds: &[Vec<BlockId>],
    inst_pos: &[(BlockId, usize)],
    bb: BlockId,
    reachable: bool,
    inst_id: InstId,
    pos: usize,
    inst: &Inst,
    res_ty: TypeId,
    errors: &mut Vec<VerifyError>,
) {
    let fid = Some(func.id);
    let ops = func.inst_raw_operands(inst);
    let Some(call_data) = func.aux_calls.get(inst.aux as usize) else {
        push_err(
            errors,
            fid,
            Some(bb),
            Some(inst_id),
            VerifyErrorKind::OutOfBounds,
            format!("{} aux_calls index {} out of bounds", inst.op, inst.aux),
        );
        return;
    };

    if inst.op == Opcode::TailCall && call_data.funclet.is_some() {
        push_err(
            errors,
            fid,
            Some(bb),
            Some(inst_id),
            VerifyErrorKind::EhRule,
            "tail_call cannot carry a funclet token (tail calls cannot execute inside or exit SEH funclets)",
        );
    }

    if let Some(ftok) = call_data.funclet
        && let Some(fty) = check_value_dominates_use(
            func, dom, preds, inst_pos, bb, pos, inst_id, ftok, reachable, errors,
        )
        && fty != TypeId::TOKEN
    {
        push_err(
            errors,
            fid,
            Some(bb),
            Some(inst_id),
            VerifyErrorKind::TypeMismatch,
            format!("{} funclet operand must be token, found {fty}", inst.op),
        );
    }

    let (sig_ref, is_indirect): (Option<&Signature>, bool) = match &call_data.target {
        CallTarget::Direct(callee) => {
            let s = module.func_signature(*callee);
            if s.is_none() {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::OutOfBounds,
                    format!("{} callee {callee} is out of bounds", inst.op),
                );
            }
            if inst.op == Opcode::IndirectCall {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    "indirect_call must have CallTarget::Indirect",
                );
            }
            (s, false)
        }
        CallTarget::Indirect(sig) => {
            verify_signature(sig, fid, Some(bb), Some(inst_id), errors);
            if inst.op == Opcode::Call {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    "direct call must have CallTarget::Direct",
                );
            }
            (Some(sig), true)
        }
    };

    let prefix_len = match (inst.op, is_indirect) {
        (Opcode::Invoke, false) => 2, // normal_bb, unwind_bb
        (Opcode::Invoke, true) => 3,  // normal_bb, unwind_bb, callee_ptr
        (_, true) => 1,               // callee_ptr
        (_, false) => 0,
    };

    if ops.len() < prefix_len {
        push_err(
            errors,
            fid,
            Some(bb),
            Some(inst_id),
            VerifyErrorKind::TypeMismatch,
            format!("{} missing required operands", inst.op),
        );
        return;
    }

    if is_indirect {
        let ptr_idx = if inst.op == Opcode::Invoke { 2 } else { 0 };
        if let Some(pty) = check_value_dominates_use(
            func,
            dom,
            preds,
            inst_pos,
            bb,
            pos,
            inst_id,
            ValueId::new(ops[ptr_idx]),
            reachable,
            errors,
        ) && pty != TypeId::PTR
        {
            push_err(
                errors,
                fid,
                Some(bb),
                Some(inst_id),
                VerifyErrorKind::TypeMismatch,
                format!("{} callee pointer must be ptr, found {pty}", inst.op),
            );
        }
        if let Some(call_sig) = sig_ref
            && let Some(callee) = static_func_addr(func, ValueId::new(ops[ptr_idx]))
            && let Some(callee_sig) = module.func_signature(callee)
        {
            check_call_site_abi_attrs(
                call_sig, callee, callee_sig, fid, bb, inst_id, inst.op, errors,
            );
        }
    }

    let args = &ops[prefix_len..];
    if let Some(sig) = sig_ref {
        if sig.variadic {
            if args.len() < sig.params.len() {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!(
                        "variadic {} passed {} arg(s), fewer than {} fixed param(s)",
                        inst.op,
                        args.len(),
                        sig.params.len()
                    ),
                );
            }
        } else if args.len() != sig.params.len() {
            push_err(
                errors,
                fid,
                Some(bb),
                Some(inst_id),
                VerifyErrorKind::TypeMismatch,
                format!(
                    "{} passed {} arg(s), callee expects {}",
                    inst.op,
                    args.len(),
                    sig.params.len()
                ),
            );
        }

        for (idx, &raw_arg) in args.iter().enumerate() {
            if let Some(aty) = check_value_dominates_use(
                func,
                dom,
                preds,
                inst_pos,
                bb,
                pos,
                inst_id,
                ValueId::new(raw_arg),
                reachable,
                errors,
            ) && let Some(&expected) = sig.params.get(idx)
                && aty != expected
            {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!("{} arg {idx} has type {aty}, expected {expected}", inst.op),
                );
            }
        }

        if inst.op == Opcode::TailCall {
            if sig.returns != func.sig.returns {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::TypeMismatch,
                    format!(
                        "tail_call callee return types {:?} do not match caller return types {:?}",
                        sig.returns, func.sig.returns
                    ),
                );
            }
        } else if let Some(expected_res) = sig.call_result_type()
            && res_ty != expected_res
        {
            push_err(
                errors,
                fid,
                Some(bb),
                Some(inst_id),
                VerifyErrorKind::TypeMismatch,
                format!(
                    "{} result type is {res_ty}, callee returns {expected_res}",
                    inst.op
                ),
            );
        }
    }
}

fn verify_eh_structure(
    _module: &Module,
    func: &Function,
    dom: &DomTree,
    block_insts: &[Vec<InstId>],
    incoming_edges: &[Vec<(BlockId, EdgeKind)>],
    errors: &mut Vec<VerifyError>,
) {
    let fid = Some(func.id);
    let num_blocks = func.blocks.len();

    // Map each EH pad result ValueId -> (InstId, parent_pad)
    let mut pad_parent: HashMap<ValueId, Option<ValueId>> = HashMap::new();
    let mut pad_opcode: HashMap<ValueId, Opcode> = HashMap::new();
    let mut catch_switch_of_pad: HashMap<ValueId, ValueId> = HashMap::new();
    let mut first_non_phi_inst: Vec<Option<InstId>> = vec![None; num_blocks];

    for bb_idx in 0..num_blocks {
        let bb = BlockId::from_usize(bb_idx);
        let mut seen_non_phi = false;
        for &inst_id in &block_insts[bb_idx] {
            let inst = func.insts[inst_id.index()];
            if inst.op == Opcode::Phi {
                continue;
            }
            if !seen_non_phi {
                seen_non_phi = true;
                first_non_phi_inst[bb_idx] = Some(inst_id);
            } else if inst.op.is_eh_pad() {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::EhRule,
                    format!(
                        "{} must be the first non-Phi instruction in its block",
                        inst.op
                    ),
                );
            }

            // Record pad parent links
            match inst.op {
                Opcode::CatchSwitch => {
                    if let Some(EhAux::CatchSwitch { parent_pad, .. }) =
                        func.aux_eh.get(inst.aux as usize)
                    {
                        pad_parent.insert(inst.result, *parent_pad);
                        pad_opcode.insert(inst.result, Opcode::CatchSwitch);
                    }
                }
                Opcode::CatchPad => {
                    let ops = func.inst_raw_operands(&inst);
                    if let Some(&sw_raw) = ops.first() {
                        let sw_val = ValueId::new(sw_raw);
                        catch_switch_of_pad.insert(inst.result, sw_val);
                        pad_opcode.insert(inst.result, Opcode::CatchPad);
                    }
                }
                Opcode::CleanupPad => {
                    let ops = func.inst_raw_operands(&inst);
                    let parent = if inst.flags.contains(InstFlags::HAS_PARENT_PAD) {
                        ops.first().copied().map(ValueId::new)
                    } else {
                        None
                    };
                    pad_parent.insert(inst.result, parent);
                    pad_opcode.insert(inst.result, Opcode::CleanupPad);
                }
                _ => {}
            }
        }
    }

    // Resolve CatchPad parent = its CatchSwitch's parent
    for (&cp_val, &sw_val) in &catch_switch_of_pad {
        if pad_opcode.get(&sw_val) != Some(&Opcode::CatchSwitch) {
            push_err(
                errors,
                fid,
                None,
                None,
                VerifyErrorKind::EhRule,
                format!("catchpad {cp_val} references {sw_val} which is not a CatchSwitch token"),
            );
        } else {
            let parent = pad_parent.get(&sw_val).copied().flatten();
            pad_parent.insert(cp_val, parent);
        }
    }

    // Verify parent pad references are CatchPad/CleanupPad and acyclic
    for (&pad_val, &parent_opt) in &pad_parent {
        if let Some(p) = parent_opt {
            match pad_opcode.get(&p) {
                Some(Opcode::CatchPad | Opcode::CleanupPad) => {}
                _ => push_err(
                    errors,
                    fid,
                    None,
                    None,
                    VerifyErrorKind::EhRule,
                    format!("EH pad {pad_val} parent {p} must be a CatchPad or CleanupPad token"),
                ),
            }
        }
        let mut cur = parent_opt;
        let mut steps = 0usize;
        while let Some(p) = cur {
            if p == pad_val || steps > pad_parent.len() {
                push_err(
                    errors,
                    fid,
                    None,
                    None,
                    VerifyErrorKind::EhRule,
                    format!("EH pad {pad_val} has cyclic parent pad chain"),
                );
                break;
            }
            steps += 1;
            cur = pad_parent.get(&p).copied().flatten();
        }
    }

    // Validate pad entry incoming edge kinds and unwind targets
    for bb_idx in 0..num_blocks {
        let bb = BlockId::from_usize(bb_idx);
        let edges = &incoming_edges[bb_idx];
        let Some(first_id) = first_non_phi_inst[bb_idx] else {
            for &(src, kind) in edges {
                match kind {
                    EdgeKind::InvokeUnwind => {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            None,
                            VerifyErrorKind::EhRule,
                            format!(
                                "Invoke unwind edge from {src} targets block {bb} which does not begin with LandingPad, CatchSwitch, or CleanupPad"
                            ),
                        );
                    }
                    EdgeKind::SehUnwind => {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            None,
                            VerifyErrorKind::EhRule,
                            format!(
                                "SEH unwind edge from {src} targets block {bb} which does not begin with CatchSwitch or CleanupPad"
                            ),
                        );
                    }
                    EdgeKind::Normal | EdgeKind::CatchSwitchHandler(_) => {}
                }
            }
            continue;
        };
        let first_inst = func.insts[first_id.index()];

        match first_inst.op {
            Opcode::LandingPad => {
                if edges.is_empty() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(first_id),
                        VerifyErrorKind::EhRule,
                        "LandingPad block has no incoming Invoke unwind edges",
                    );
                }
                for &(src, kind) in edges {
                    if kind != EdgeKind::InvokeUnwind {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(first_id),
                            VerifyErrorKind::EhRule,
                            format!(
                                "LandingPad block {bb} targeted by non-Invoke-unwind edge from {src}"
                            ),
                        );
                    }
                }
            }
            Opcode::CatchSwitch => {
                if edges.is_empty() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(first_id),
                        VerifyErrorKind::EhRule,
                        "CatchSwitch block has no incoming unwind edges",
                    );
                }
                for &(src, kind) in edges {
                    if !matches!(kind, EdgeKind::InvokeUnwind | EdgeKind::SehUnwind) {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(first_id),
                            VerifyErrorKind::EhRule,
                            format!(
                                "CatchSwitch block {bb} targeted by non-unwind edge from {src}"
                            ),
                        );
                    }
                }
                // Check every handler starts with CatchPad referencing this CatchSwitch
                if let Some(EhAux::CatchSwitch { handlers, .. }) =
                    func.aux_eh.get(first_inst.aux as usize)
                {
                    for &hbb in handlers {
                        if hbb.index() >= num_blocks {
                            continue;
                        }
                        let ok = first_non_phi_inst[hbb.index()].is_some_and(|hid| {
                            let hinst = func.insts[hid.index()];
                            hinst.op == Opcode::CatchPad
                                && func.inst_raw_operands(&hinst).first()
                                    == Some(&first_inst.result.raw())
                        });
                        if !ok {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(first_id),
                                VerifyErrorKind::EhRule,
                                format!(
                                    "CatchSwitch handler {hbb} must begin with CatchPad referencing {}",
                                    first_inst.result
                                ),
                            );
                        }
                    }
                }
            }
            Opcode::CatchPad => {
                let sw_val = func
                    .inst_raw_operands(&first_inst)
                    .first()
                    .copied()
                    .map(ValueId::new);
                let sw_inst = sw_val
                    .and_then(|v| func.value_meta(v))
                    .map(|m| InstId::new(m.def));
                if edges.is_empty() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(first_id),
                        VerifyErrorKind::EhRule,
                        "CatchPad block has no incoming CatchSwitch handler edges",
                    );
                }
                for &(src, kind) in edges {
                    if Some(kind) != sw_inst.map(EdgeKind::CatchSwitchHandler) {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(first_id),
                            VerifyErrorKind::EhRule,
                            format!(
                                "CatchPad block {bb} must be targeted exclusively by its CatchSwitch (bad edge from {src})"
                            ),
                        );
                    }
                }
            }
            Opcode::CleanupPad => {
                if edges.is_empty() {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(first_id),
                        VerifyErrorKind::EhRule,
                        "CleanupPad block has no incoming unwind edges",
                    );
                }
                for &(src, kind) in edges {
                    if !matches!(kind, EdgeKind::InvokeUnwind | EdgeKind::SehUnwind) {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(first_id),
                            VerifyErrorKind::EhRule,
                            format!("CleanupPad block {bb} targeted by non-unwind edge from {src}"),
                        );
                    }
                }
            }
            _ => {
                for &(src, kind) in edges {
                    match kind {
                        EdgeKind::InvokeUnwind => {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(first_id),
                                VerifyErrorKind::EhRule,
                                format!(
                                    "Invoke unwind edge from {src} targets {bb}, which begins with {} instead of LandingPad, CatchSwitch, or CleanupPad",
                                    first_inst.op
                                ),
                            );
                        }
                        EdgeKind::SehUnwind => {
                            push_err(
                                errors,
                                fid,
                                Some(bb),
                                Some(first_id),
                                VerifyErrorKind::EhRule,
                                format!(
                                    "SEH unwind edge from {src} targets {bb}, which begins with {} instead of CatchSwitch or CleanupPad",
                                    first_inst.op
                                ),
                            );
                        }
                        EdgeKind::Normal | EdgeKind::CatchSwitchHandler(_) => {}
                    }
                }
            }
        }
    }

    // Validate CatchRet / CleanupRet pad token kinds
    for (bb_idx, inst_list) in block_insts.iter().enumerate() {
        let bb = BlockId::from_usize(bb_idx);
        let Some(&last_id) = inst_list.last() else {
            continue;
        };
        let last = func.insts[last_id.index()];
        match last.op {
            Opcode::CatchRet => {
                if let Some(&tok_raw) = func.inst_raw_operands(&last).first() {
                    let tok = ValueId::new(tok_raw);
                    if pad_opcode.get(&tok) != Some(&Opcode::CatchPad) {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(last_id),
                            VerifyErrorKind::EhRule,
                            format!("catchret token {tok} is not defined by a CatchPad"),
                        );
                    }
                }
            }
            Opcode::CleanupRet => {
                if let Some(&tok_raw) = func.inst_raw_operands(&last).first() {
                    let tok = ValueId::new(tok_raw);
                    if pad_opcode.get(&tok) != Some(&Opcode::CleanupPad) {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(last_id),
                            VerifyErrorKind::EhRule,
                            format!("cleanupret token {tok} is not defined by a CleanupPad"),
                        );
                    }
                }
            }
            _ => {}
        }
    }

    // Funclet nesting color propagation (only needed if function uses SEH funclets)
    if pad_opcode.is_empty() {
        for (bb_idx, inst_list) in block_insts.iter().enumerate() {
            let bb = BlockId::from_usize(bb_idx);
            for &inst_id in inst_list {
                let inst = func.insts[inst_id.index()];
                if matches!(
                    inst.op,
                    Opcode::Call | Opcode::IndirectCall | Opcode::Invoke
                ) && let Some(cd) = func.aux_calls.get(inst.aux as usize)
                    && cd.funclet.is_some()
                {
                    push_err(
                        errors,
                        fid,
                        Some(bb),
                        Some(inst_id),
                        VerifyErrorKind::EhRule,
                        format!(
                            "{} carries funclet token {:?} in function with no SEH funclets",
                            inst.op, cd.funclet
                        ),
                    );
                }
            }
        }
        return;
    }

    // Color: Option<Option<ValueId>> -> None = unvisited, Some(None) = root function, Some(Some(pad)) = inside funclet `pad`
    let mut color: Vec<Option<Option<ValueId>>> = vec![None; num_blocks];
    let mut queue: VecDeque<BlockId> = VecDeque::new();
    color[0] = Some(None);
    queue.push_back(BlockId::new(0));

    let set_color = |target: BlockId,
                     expected: Option<ValueId>,
                     src: BlockId,
                     term_id: InstId,
                     color: &mut [Option<Option<ValueId>>],
                     queue: &mut VecDeque<BlockId>,
                     errors: &mut Vec<VerifyError>| {
        if target.index() >= num_blocks {
            return;
        }
        // Entering CatchPad / CleanupPad transitions from parent color to pad's own color
        let target_first = first_non_phi_inst[target.index()].map(|id| func.insts[id.index()]);
        let block_color = match target_first {
            Some(fi) if fi.op == Opcode::CatchPad || fi.op == Opcode::CleanupPad => {
                let declared_parent = pad_parent.get(&fi.result).copied().flatten();
                if expected != declared_parent {
                    push_err(
                        errors,
                        fid,
                        Some(target),
                        first_non_phi_inst[target.index()],
                        VerifyErrorKind::EhRule,
                        format!(
                            "entering {} {} from {src} with active funclet {:?}, expected parent {:?}",
                            fi.op, fi.result, expected, declared_parent
                        ),
                    );
                }
                Some(fi.result)
            }
            Some(fi) if fi.op == Opcode::CatchSwitch => {
                let declared_parent = pad_parent.get(&fi.result).copied().flatten();
                if expected != declared_parent {
                    push_err(
                        errors,
                        fid,
                        Some(target),
                        first_non_phi_inst[target.index()],
                        VerifyErrorKind::EhRule,
                        format!(
                            "entering CatchSwitch {} from {src} with active funclet {:?}, expected parent {:?}",
                            fi.result, expected, declared_parent
                        ),
                    );
                }
                expected
            }
            _ => expected,
        };

        match color[target.index()] {
            None => {
                color[target.index()] = Some(block_color);
                queue.push_back(target);
            }
            Some(existing) if existing != block_color => {
                push_err(
                    errors,
                    fid,
                    Some(target),
                    Some(term_id),
                    VerifyErrorKind::EhRule,
                    format!(
                        "control edge {src} -> {target} crosses funclet boundary (existing {:?} vs incoming {:?})",
                        existing, block_color
                    ),
                );
            }
            Some(_) => {}
        }
    };

    while let Some(bb) = queue.pop_front() {
        let cur_color = color[bb.index()].expect("queued block has color");
        if !dom.reachable[bb.index()] {
            continue;
        }

        // Check calls/invokes inside block carry matching funclet token
        for &inst_id in &block_insts[bb.index()] {
            let inst = func.insts[inst_id.index()];
            if matches!(
                inst.op,
                Opcode::Call | Opcode::IndirectCall | Opcode::Invoke
            ) && let Some(cd) = func.aux_calls.get(inst.aux as usize)
                && cd.funclet != cur_color
            {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(inst_id),
                    VerifyErrorKind::EhRule,
                    format!(
                        "{} funclet token {:?} does not match active enclosing funclet {:?}",
                        inst.op, cd.funclet, cur_color
                    ),
                );
            }
        }

        let Some(&last_id) = block_insts[bb.index()].last() else {
            continue;
        };
        let last = func.insts[last_id.index()];
        let ops = func.inst_raw_operands(&last);

        match last.op {
            Opcode::Jump => {
                if let Some(&t) = ops.first() {
                    set_color(
                        BlockId::new(t),
                        cur_color,
                        bb,
                        last_id,
                        &mut color,
                        &mut queue,
                        errors,
                    );
                }
            }
            Opcode::Branch => {
                if let Some(&t) = ops.get(1) {
                    set_color(
                        BlockId::new(t),
                        cur_color,
                        bb,
                        last_id,
                        &mut color,
                        &mut queue,
                        errors,
                    );
                }
                if let Some(&e) = ops.get(2) {
                    set_color(
                        BlockId::new(e),
                        cur_color,
                        bb,
                        last_id,
                        &mut color,
                        &mut queue,
                        errors,
                    );
                }
            }
            Opcode::Switch => {
                if let Some(&d) = ops.get(1) {
                    set_color(
                        BlockId::new(d),
                        cur_color,
                        bb,
                        last_id,
                        &mut color,
                        &mut queue,
                        errors,
                    );
                }
                if let Some(sw) = func.aux_switches.get(last.aux as usize) {
                    for &(_, t) in &sw.cases {
                        set_color(t, cur_color, bb, last_id, &mut color, &mut queue, errors);
                    }
                }
            }
            Opcode::Invoke => {
                if let Some(&n) = ops.first() {
                    set_color(
                        BlockId::new(n),
                        cur_color,
                        bb,
                        last_id,
                        &mut color,
                        &mut queue,
                        errors,
                    );
                }
                if let Some(&u) = ops.get(1) {
                    set_color(
                        BlockId::new(u),
                        cur_color,
                        bb,
                        last_id,
                        &mut color,
                        &mut queue,
                        errors,
                    );
                }
            }
            Opcode::CatchSwitch => {
                if let Some(EhAux::CatchSwitch {
                    handlers,
                    unwind_dest,
                    ..
                }) = func.aux_eh.get(last.aux as usize)
                {
                    for &h in handlers {
                        set_color(h, cur_color, bb, last_id, &mut color, &mut queue, errors);
                    }
                    if let Some(u) = *unwind_dest {
                        set_color(u, cur_color, bb, last_id, &mut color, &mut queue, errors);
                    }
                }
            }
            Opcode::CatchRet => {
                if let (Some(&tok_raw), Some(&target_raw)) = (ops.first(), ops.get(1)) {
                    let tok = ValueId::new(tok_raw);
                    if cur_color != Some(tok) {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(last_id),
                            VerifyErrorKind::EhRule,
                            format!(
                                "catchret token {tok} does not match active enclosing funclet {cur_color:?}"
                            ),
                        );
                    }
                    let parent = pad_parent.get(&tok).copied().flatten();
                    set_color(
                        BlockId::new(target_raw),
                        parent,
                        bb,
                        last_id,
                        &mut color,
                        &mut queue,
                        errors,
                    );
                }
            }
            Opcode::CleanupRet => {
                if let Some(&tok_raw) = ops.first() {
                    let tok = ValueId::new(tok_raw);
                    if cur_color != Some(tok) {
                        push_err(
                            errors,
                            fid,
                            Some(bb),
                            Some(last_id),
                            VerifyErrorKind::EhRule,
                            format!(
                                "cleanupret token {tok} does not match active enclosing funclet {cur_color:?}"
                            ),
                        );
                    }
                    if last.flags.contains(InstFlags::HAS_UNWIND_DEST)
                        && let Some(&u_raw) = ops.get(1)
                    {
                        let parent = pad_parent.get(&tok).copied().flatten();
                        set_color(
                            BlockId::new(u_raw),
                            parent,
                            bb,
                            last_id,
                            &mut color,
                            &mut queue,
                            errors,
                        );
                    }
                }
            }
            Opcode::Return | Opcode::TailCall if cur_color.is_some() => {
                push_err(
                    errors,
                    fid,
                    Some(bb),
                    Some(last_id),
                    VerifyErrorKind::EhRule,
                    format!(
                        "{} is illegal inside active SEH funclet {cur_color:?} (use catchret/cleanupret)",
                        last.op
                    ),
                );
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod vec_sdot_i16_verify_tests {
    use super::verify_module;
    use crate::builder::ModuleBuilder;
    use crate::inst::InstFlags;
    use crate::types::TypeId;
    use wz_target::{CallingConv, TargetSpec};

    #[test]
    fn vec_sdot_i16_v128_and_v256_verify_2op_and_3op() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let f128 = mb.declare_function(
            "sdot_i16_v128",
            vec![TypeId::V128_I16, TypeId::V128_I16, TypeId::V128_I32],
            vec![TypeId::V128_I32, TypeId::V128_I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f128);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let b = fb.param(1);
            let acc = fb.param(2);
            let d2 = fb.vec_sdot(None, a, b);
            let d3 = fb.vec_sdot(Some(acc), a, b);
            fb.ret(&[d2, d3]);
            fb.finish();
        }

        let f256 = mb.declare_function(
            "sdot_i16_v256",
            vec![TypeId::V256_I16, TypeId::V256_I16, TypeId::V256_I32],
            vec![TypeId::V256_I32, TypeId::V256_I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(f256);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.param(0);
            let b = fb.param(1);
            let acc = fb.param(2);
            let d2 = fb.vec_sdot(None, a, b);
            let d3 = fb.vec_sdot(Some(acc), a, b);
            fb.ret(&[d2, d3]);
            fb.finish();
        }

        let module = mb.finish();
        verify_module(&module).expect("V128/V256 I16 VecSDot (2-op and 3-op) must verify");
    }

    #[test]
    fn vec_sdot_i16_mismatched_and_udot_i16_rejected() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();

        // 1. Mixed I8 and I16 inputs to VecSDot must be rejected.
        {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function(
                "sdot_mixed_i8_i16",
                vec![TypeId::V128_I8, TypeId::V128_I16],
                vec![TypeId::V128_I32],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(f);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let a = fb.param(0);
                let b = fb.param(1);
                let d = fb.vec_sdot(None, a, b);
                fb.ret(&[d]);
                fb.finish();
            }
            let module = mb.finish();
            assert!(
                verify_module(&module).is_err(),
                "VecSDot with mismatched (V128_I8, V128_I16) inputs must be rejected"
            );
        }

        // 2. I16 inputs to VecUDot must be rejected.
        {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function(
                "udot_i16",
                vec![TypeId::V128_I16, TypeId::V128_I16],
                vec![TypeId::V128_I32],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(f);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let a = fb.param(0);
                let b = fb.param(1);
                let d = fb.vec_udot(None, a, b);
                fb.ret(&[d]);
                fb.finish();
            }
            let module = mb.finish();
            assert!(
                verify_module(&module).is_err(),
                "VecUDot with V128_I16 inputs must be rejected"
            );
        }

        // 3. I32 inputs to VecSDot must be rejected.
        {
            let mut mb = ModuleBuilder::new(target);
            let f = mb.declare_function(
                "sdot_i32_invalid",
                vec![TypeId::V128_I32, TypeId::V128_I32],
                vec![TypeId::V128_I32],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(f);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let a = fb.param(0);
                let b = fb.param(1);
                let _ = InstFlags::NONE;
                let d = fb.vec_sdot(None, a, b);
                fb.ret(&[d]);
                fb.finish();
            }
            let module = mb.finish();
            assert!(
                verify_module(&module).is_err(),
                "VecSDot with V128_I32 inputs must be rejected"
            );
        }
    }
}
