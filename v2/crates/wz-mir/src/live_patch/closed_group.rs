//! Phase 2 runs only after Phase 1 fails, in a complete, unpruned executable crate.
//! Work on codegen instances. A DefId alone conflates different specializations of a
//! generic service and cannot distinguish its polling code from the handler factory.
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use rustc_hir::{
    self as hir,
    def::{DefKind, Res},
    def_id::{DefId, LOCAL_CRATE, LocalDefId},
    intravisit::{self, Visitor},
};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::mir::{Place, ProjectionElem, Rvalue, StatementKind, TerminatorKind, RETURN_PLACE};
use rustc_middle::mono::{CollectionMode, MonoItem};
use rustc_middle::ty::{self, Instance, InstanceKind, Ty, TyCtxt, TypingEnv};
use rustc_session::config::OptLevel;

use crate::delta_compile::{DeltaAbiFingerprint, DeltaFallbackReason, compute_crate_abi_fingerprint};
use crate::rustc_compat::CrateType;

mod await_pin;
mod dependencies;
mod sync_callback;
pub(crate) use dependencies::{CLONES, record_indirect_clones};

const LIMIT: usize = 8;
type Proof<T> = Result<T, DeltaFallbackReason>;

pub(super) struct ClosedGroup<'tcx> {
    pub(super) boundaries: Vec<Instance<'tcx>>,
    pub(super) private: Vec<Instance<'tcx>>,
    pub(super) independent: HashSet<Instance<'tcx>>,
    pub(super) edges: Vec<(String, String)>,
    pub(super) bodies: super::revision::Bodies,
}

fn reject(why: impl std::fmt::Display) -> DeltaFallbackReason {
    DeltaFallbackReason::EmitFailed(format!("live-patch ineligible: widening: {why}"))
}

// Same canonical key as delta_compile::canonical_item_key. Never join on
// def_path_str alone (impl paths and block-local definitions can collide).
fn key(tcx: TyCtxt<'_>, id: LocalDefId) -> String {
    let (lo, hi) = tcx.def_path_hash(id.to_def_id()).0.split();
    format!("{}#{:016x}{:016x}", tcx.def_path_str(id), lo.as_u64(), hi.as_u64())
}

fn private_fn(tcx: TyCtxt<'_>, id: DefId) -> bool {
    id.as_local().is_some_and(|local| {
        !tcx.visibility(id).is_public() && !tcx.effective_visibilities(()).is_exported(local)
    })
}

fn closure(tcx: TyCtxt<'_>, id: DefId) -> bool {
    matches!(tcx.def_kind(id), DefKind::Closure | DefKind::SyntheticCoroutineBody)
}

#[derive(Default)]
struct Changes {
    dirty: HashSet<DefId>,
    // A changed structural digest never authorizes a slot, even if the
    // current signature happens to be scalar or has the old symbol name.
    inner: HashSet<DefId>,
    bodies: super::revision::Bodies,
}

fn changes(
    tcx: TyCtxt<'_>,
    base: &DeltaAbiFingerprint,
    changed: &HashSet<PathBuf>,
    prior: &HashMap<&str, &str>,
) -> Proof<Changes> {
    let now = compute_crate_abi_fingerprint(tcx);
    if base.schema_version != now.schema_version
        || base.crate_name != now.crate_name
        || base.target_triple != now.target_triple
        || !base.source_files.keys().eq(now.source_files.keys())
        || changed.is_empty()
        || changed.iter().any(|p| !now.source_files.contains_key(p.to_string_lossy().as_ref()))
        || base.source_files.iter().any(|(p, hash)| {
            !changed.contains(Path::new(p)) && now.source_files.get(p) != Some(hash)
        })
    {
        return Err(reject("different crate, target, source set or undeclared edit"));
    }

    let mut defs = HashMap::new();
    for local in tcx.hir_crate_items(()).definitions().chain(tcx.hir_body_owners()) {
        defs.insert(key(tcx, local), local.to_def_id());
    }
    // File dependencies have structural rows but no DefId. A changed dependency,
    // missing body hash or deleted definition must not disappear from the proof.
    if base.items.keys().any(|k| !now.items.contains_key(k))
        || base.body_hashes.keys().any(|k| !now.body_hashes.contains_key(k))
    {
        return Err(reject("removed definition, body fingerprint or dependency"));
    }
    let mut out = Changes::default();
    for (k, hash) in &now.items {
        let structural = base.items.get(k) != Some(hash);
        let previous = prior.get(k.as_str()).copied();
        let force_group = structural || previous.is_some();
        let same_body = base.body_hashes.get(k) == now.body_hashes.get(k);
        if !force_group && same_body {
            continue;
        }
        // A published caller can retain its private copy even after signature
        // undo. Keep the proof row for helpers eligible for body-only edits.
        // Compare to the acknowledged digest only to decide what changed.
        let mut dirty = true;
        if force_group && base.items.contains_key(k) {
            let digest = blake3::hash(hash.as_bytes()).to_hex();
            dirty = !same_body || previous != Some(&digest[..32]);
            if structural || base.body_hashes.contains_key(k) {
                out.bodies.insert(format!("@{k}"), digest[..32].to_owned());
            }
        }
        let mut id = *defs.get(k).ok_or_else(|| reject(format!("changed dependency {k}")))?;
        // A const argument inside a function, or the opaque return of an
        // async constructor, is covered by that owner and its callers.
        let mut force = force_group;
        if matches!(tcx.def_kind(id), DefKind::AnonConst | DefKind::OpaqueTy) {
            id = tcx.parent(id);
            force = true;
        }
        if !closure(tcx, id) {
            if !matches!(tcx.def_kind(id), DefKind::Fn | DefKind::AssocFn)
                || tcx.is_foreign_item(id)
                || tcx.is_const_fn(id)
                || (force && !private_fn(tcx, id))
            {
                return Err(reject(format!("unproven public signature or layout {k}")));
            }
            if force {
                out.inner.insert(id);
                // An anonymous constant or opaque type can force its owner
                // private even though the owner's own signature did not move.
                let owner = key(tcx, id.expect_local());
                if owner != *k && base.body_hashes.contains_key(&owner) {
                    let sig = now.items.get(&owner).ok_or_else(|| reject("missing owner"))?;
                    let digest = blake3::hash(sig.as_bytes()).to_hex();
                    out.bodies.insert(format!("@{owner}"), digest[..32].to_owned());
                }
            }
        }
        if dirty {
            out.dirty.insert(id);
        }
    }
    // At O0 this map is normally empty. Preserve baseline inlining evidence
    // even if the new MIR no longer has the old call site.
    let mut pending: Vec<_> = out.dirty.iter().copied().collect();
    while let Some(id) = pending.pop() {
        if let Some(callers) = base.inline_dependents.get(&key(tcx, id.expect_local())) {
            for k in callers {
                let caller = *defs.get(k).ok_or_else(|| reject("unknown inlined caller"))?;
                if out.dirty.insert(caller) {
                    pending.push(caller);
                }
            }
        }
    }
    if out.dirty.is_empty() {
        return Err(DeltaFallbackReason::NoDirtyFunctions);
    }
    out.bodies.extend(now.body_hashes);
    Ok(out)
}

// The collector records reifications, vtable and implicit edges too. A missing
// direct call in optimized MIR is not sufficient evidence of non-use.
struct Graph<'tcx> {
    nodes: Vec<Instance<'tcx>>,
    index: HashMap<Instance<'tcx>, usize>,
    by_def: HashMap<DefId, Vec<usize>>,
    callers: Vec<Vec<usize>>,
    children: Vec<Vec<usize>>,
    uses: Vec<Vec<usize>>,
}

impl<'tcx> Graph<'tcx> {
    fn build(tcx: TyCtxt<'tcx>, changes: &Changes) -> Proof<Self> {
        let mut nodes = Vec::new();
        let mut index = HashMap::new();
        let mut by_def: HashMap<DefId, Vec<usize>> = HashMap::new();
        for cgu in tcx.collect_and_partition_mono_items(()).codegen_units {
            for &item in cgu.items().keys() {
                if let MonoItem::GlobalAsm(_) = item {
                    return Err(reject("unproven global assembly references"));
                }
                if let MonoItem::Fn(i) = item {
                    index.entry(i).or_insert_with(|| {
                        let n = nodes.len();
                        if let InstanceKind::Item(id) = i.def {
                            by_def.entry(id).or_default().push(n);
                        }
                        nodes.push(i);
                        n
                    });
                }
            }
        }
        let mut callers = vec![Vec::new(); nodes.len()];
        let mut children = callers.clone();
        let mut uses = callers.clone();
        let mut invokers: HashMap<usize, Vec<usize>> = HashMap::new();
        for (n, &inst) in nodes.iter().enumerate() {
            if let InstanceKind::Item(id) = inst.def
                && closure(tcx, id)
            {
                // Constructing a coroutine does not call its poll body. Connect
                // the enclosing instance, not all executor/poll/drop consumers.
                if let Some(parents) = by_def.get(&tcx.parent(id)) {
                    // A nested closure inherits the enclosing item's generic
                    // arguments. Its synthetic signature and capture arguments
                    // differ from those of its parent closure or coroutine.
                    let inherited = tcx.generics_of(id).parent_count;
                    for &p in parents {
                        let args = nodes[p].args;
                        if inst.args.len() >= inherited && args.len() >= inherited
                            && inst.args.iter().take(inherited).eq(args.iter().take(inherited))
                        {
                            children[p].push(n);
                            callers[n].push(p);
                            uses[p].push(n);
                        }
                    }
                }
            }
            let (used, _) = tcx.items_of_instance((inst, CollectionMode::UsedItems))
                .map_err(|_| reject("could not resolve instance dependencies"))?;
            for item in used {
                if let MonoItem::Fn(child) = item.node
                    && let Some(&c) = index.get(&child)
                {
                    uses[n].push(c);
                    if let InstanceKind::Item(id) = child.def && closure(tcx, id) {
                        if id.is_local() && tcx.coroutine_kind(id).is_none() {
                            invokers.entry(c).or_default().push(n);
                        }
                    } else {
                        callers[c].push(n);
                    }
                }
            }
        }
        // Constructing a capture-free handler does not invoke it. If an
        // unchanged, ABI-stable wrapper calls this exact specialization,
        // follow every collector use (including shims), not the constructor.
        // Keep lexical edges for captures, poll bodies and ordinary closures.
        for (c, actual) in invokers {
            let handler = nodes[c];
            if actual.iter().any(|&n| {
                let caller = nodes[n];
                matches!(caller.def, InstanceKind::Item(_))
                    && caller.args.types().any(|t| matches!(*t.kind(), ty::Closure(id, args)
                        if id == handler.def_id() && args == handler.args
                            && tcx.closure_captures(id.expect_local()).is_empty()))
                    && matches!(boundary(tcx, caller, changes), Ok(true))
            }) {
                callers[c] = actual;
            }
        }
        Ok(Self { nodes, index, by_def, callers, children, uses })
    }
}

#[derive(Clone, Copy, Default)]
struct Shape {
    state: bool,
    future: bool,
    handler: bool,
    erased: bool,
}

impl Shape {
    fn merge(&mut self, other: Self) {
        self.state |= other.state;
        self.future |= other.future;
        self.handler |= other.handler;
        self.erased |= other.erased;
    }
}

fn boxed_future<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    let ty::Adt(pin, args) = *t.kind() else { return false };
    if Some(pin.did()) != tcx.lang_items().pin_type() {
        return false;
    }
    let boxed = args.type_at(0);
    let ty::Adt(_, args) = *boxed.kind() else { return false };
    if !boxed.is_box_global(tcx) {
        return false;
    }
    let ty::Dynamic(predicates, ..) = *args.type_at(0).kind() else { return false };
    predicates.principal_def_id().is_some_and(|id| Some(id) == tcx.lang_items().future_trait())
}

// Recurse through local fields as well as generic arguments. Looking only at
// the arguments of a non-generic struct misses e.g. struct Leak(fn(u32)).
fn shape<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Proof<Shape> {
    let env = TypingEnv::fully_monomorphized();
    let mut stack = vec![t];
    let mut seen = HashSet::new();
    let mut shape = Shape::default();
    while let Some(t) = stack.pop() {
        if !seen.insert(t) {
            continue;
        }
        if seen.len() > 512 {
            return Err(reject("type proof budget exceeded"));
        }
        match *t.kind() {
            ty::RawPtr(..) => return Err(reject("raw pointer")),
            ty::FnPtr(..) => return Err(reject("function pointer")),
            ty::Ref(_, inner, _) | ty::Array(inner, _) | ty::Slice(inner) => stack.push(inner),
            ty::Tuple(fields) => stack.extend(fields.iter()),
            ty::Coroutine(..) | ty::CoroutineWitness(..) | ty::CoroutineClosure(..) => {
                shape.state = true;
                shape.future = true;
            }
            ty::Closure(id, _) | ty::FnDef(id, _) => {
                if id.is_local() && !t.needs_drop(tcx, env)
                    && tcx.layout_of(env.as_query_input(t))
                        .is_ok_and(|l| l.is_zst() && l.align.bytes() == 1)
                {
                    shape.handler = true;
                } else {
                    shape.state = true;
                }
            }
            ty::Adt(_, _) if boxed_future(tcx, t) => {
                shape.erased = true;
                // Check the associated Output behind the erased principal.
                let mut principal = false;
                for ty in t.walk().skip(1).filter_map(|a| a.as_type()) {
                    if matches!(ty.kind(), ty::Dynamic(..)) && !principal {
                        principal = true;
                    } else if !ty.is_box() {
                        stack.push(ty);
                    }
                }
            }
            ty::Adt(def, args) => {
                if tcx.crate_name(def.did().krate).as_str() == "std"
                    && tcx.item_name(def.did()).as_str() == "LocalKey"
                {
                    return Err(reject("thread-local key"));
                }
                stack.extend(args.types());
                if def.did().is_local() {
                    for f in def.all_fields() {
                        stack.push(tcx.try_normalize_erasing_regions(env, f.ty(tcx, args))
                            .map_err(|_| reject("unknown field layout"))?);
                    }
                }
            }
            ty::Dynamic(..) => return Err(reject("unproven vtable")),
            ty::Bool | ty::Char | ty::Int(_) | ty::Uint(_) | ty::Float(_) | ty::Str | ty::Never => {}
            _ => return Err(reject("unresolved layout")),
        }
    }
    Ok(shape)
}

// A generic framework entry is admissible only if its specialization is
// emitted here, its defining item is unchanged, the local handler is ZST and
// drop-free, every input is stable, and the result erases the concrete state.
// The loader separately requires the exact symbol in the base dispatch table.
fn boundary<'tcx>(tcx: TyCtxt<'tcx>, inst: Instance<'tcx>, changes: &Changes) -> Proof<bool> {
    let id = inst.def_id();
    if closure(tcx, id) {
        return Ok(false);
    }
    if !matches!(tcx.def_kind(id), DefKind::Fn | DefKind::AssocFn)
        || tcx.is_foreign_item(id) || tcx.is_const_fn(id)
    {
        return Err(reject("foreign or non-runtime function"));
    }
    let attrs = tcx.codegen_fn_attrs(id);
    let flags = CodegenFnAttrFlags::USED_LINKER | CodegenFnAttrFlags::USED_COMPILER
        | CodegenFnAttrFlags::NAKED;
    if attrs.link_section.is_some() || attrs.symbol_name.is_some() || attrs.linkage.is_some()
        || attrs.flags.intersects(flags)
        || tcx.fn_sig(id).instantiate_identity().skip_binder().safety() == hir::Safety::Unsafe
    {
        return Err(reject("unsafe function or explicit linkage"));
    }
    let env = TypingEnv::fully_monomorphized();
    let abi = tcx.fn_abi_of_instance(env.as_query_input((inst, ty::List::empty())))
        .map_err(|_| reject("unknown ABI"))?;
    if abi.conv != rustc_abi::CanonAbi::Rust || abi.c_variadic {
        return Err(reject("non-Rust calling convention"));
    }
    let mut inputs = Shape::default();
    for arg in abi.args.iter() {
        inputs.merge(shape(tcx, arg.layout.ty)?);
    }
    let ret = abi.ret.layout.ty;
    let output = shape(tcx, ret)?;
    let stable = !changes.inner.contains(&id)
        && !inputs.state && !inputs.erased && !output.state && !output.handler
        && (!output.erased || boxed_future(tcx, ret));
    if stable && id.krate == LOCAL_CRATE && !inputs.handler
        && !tcx.generics_of(id).requires_monomorphization(tcx)
    {
        return Ok(true);
    }
    if inputs.handler && tcx.generics_of(id).requires_monomorphization(tcx)
        && boxed_future(tcx, ret)
        && inst.upstream_monomorphization(tcx).is_none()
    {
        // A baseline inline dependency can dirty a wrapper without changing its ABI.
        if changes.dirty.contains(&id) {
            return Err(reject("changed generic handler wrapper"));
        }
        if stable {
            return Ok(true);
        }
    }
    // A pub async fn in a private module can still be crate-internal. Keep
    // the unchanged constructor private and follow all callers to a slot.
    let hidden_async = id.as_local().is_some_and(|local| {
        tcx.def_kind(id) == DefKind::Fn && !changes.inner.contains(&id)
            && !tcx.effective_visibilities(()).is_exported(local)
            && tcx.asyncness(id).is_async()
            && matches!(*ret.kind(), ty::Coroutine(body, _) if tcx.parent(body) == id)
    });
    if !private_fn(tcx, id) && !hidden_async {
        return Err(reject("public or external caller, concrete future or layout escape"));
    }
    Ok(false)
}

// Lowering can discover additional local bodies (e.g. a generic Drop impl).
// They may neither publish a slot nor introduce private state edges.
pub(super) fn check_bundled_safety<'tcx>(
    tcx: TyCtxt<'tcx>,
    inst: Instance<'tcx>,
) -> Proof<()> {
    if !matches!(inst.def, InstanceKind::Item(id) if id.is_local() && tcx.is_mir_available(id)) {
        return Err(reject("unproven bundled body"));
    }
    scan(tcx, None, inst, false, &mut Vec::new())
}

// A dependency can supply both halves of a nongeneric, argument-free
// async fn. Neither constructing its own frame nor polling that exact
// frame passes any local state to code outside the instance graph.
fn upstream_await<'tcx>(
    tcx: TyCtxt<'tcx>,
    callee: DefId,
    target: Instance<'tcx>,
    result: Ty<'tcx>,
) -> bool {
    let InstanceKind::Item(id) = target.def else { return false };
    if id.is_local() {
        return false;
    }
    let factory = if Some(callee) == tcx.lang_items().future_poll_fn() && closure(tcx, id) {
        tcx.parent(id)
    } else if callee == id
        && matches!(*result.kind(), ty::Coroutine(body, _) if tcx.parent(body) == id)
    {
        id
    } else {
        return false;
    };
    tcx.def_kind(factory) == DefKind::Fn && tcx.asyncness(factory).is_async()
        && !tcx.generics_of(factory).requires_monomorphization(tcx)
        && tcx.fn_sig(factory).instantiate_identity().skip_binder().inputs().is_empty()
}

fn scan<'tcx>(
    tcx: TyCtxt<'tcx>,
    graph: Option<&Graph<'tcx>>,
    inst: Instance<'tcx>,
    outer: bool,
    pending: &mut Vec<usize>,
) -> Proof<()> {
    let id = inst.def_id();
    let body = tcx.instance_mir(inst.def);
    let env = TypingEnv::fully_monomorphized();
    let mono = |t| inst.try_instantiate_mir_and_normalize_erasing_regions(
        tcx, env, ty::EarlyBinder::bind(tcx, t),
    ).map_err(|_| reject("unresolved MIR type"));
    let mut cache = HashMap::new();
    let mut check = |t| -> Proof<Shape> {
        if let Some(&s) = cache.get(&t) {
            return Ok(s);
        }
        let s = shape(tcx, mono(t)?)?;
        if graph.is_none() && (s.state || s.handler || s.erased) {
            return Err(reject("private state or callback in a bundled body"));
        }
        cache.insert(t, s);
        Ok(s)
    };
    if id.is_local() {
        super::check_group_def_safety(tcx, id)?;
    }
    for local in body.local_decls.iter() {
        check(local.ty)?;
    }
    let coroutine = closure(tcx, id) && tcx.coroutine_kind(id).is_some();
    // rustc can copy Pin's inner &mut Self from _1 into a temporary.
    // Only a saved field of this exact frame is private. In particular,
    // a further dereference through a captured &mut is an external store.
    let frame_field = |dest: &Place<'tcx>| -> Proof<bool> {
        if !coroutine || !matches!(&dest.projection[..],
            [ProjectionElem::Deref, ProjectionElem::Downcast(..), ProjectionElem::Field(..)])
        {
            return Ok(false);
        }
        let base = mono(body.local_decls[dest.local].ty)?;
        Ok(matches!(*base.kind(), ty::Ref(_, frame, hir::Mutability::Mut)
            if matches!(*frame.kind(), ty::Coroutine(owner, args)
                if owner == id && args == inst.args)))
    };
    for block in body.basic_blocks.iter() {
        for stmt in &block.statements {
            let StatementKind::Assign(pair) = &stmt.kind else { continue };
            let (dest, value) = &**pair;
            let t = dest.ty(&body.local_decls, tcx).ty;
            let s = check(t)?;
            if dest.is_indirect() && (s.state || s.handler || s.erased)
                && !frame_field(dest)?
            {
                return Err(reject("concrete future or callback stored through a reference"));
            }
            match value {
                Rvalue::RawPtr(..) => return Err(reject("raw pointer")),
                Rvalue::ThreadLocalRef(..) => return Err(reject("thread-local reference")),
                Rvalue::Cast(_, from, to) => {
                    let source = check(from.ty(&body.local_decls, tcx))?;
                    let target = check(*to)?;
                    if target.erased {
                        if !source.state || !boxed_future(tcx, mono(*to)?)
                            || !outer || dest.local != RETURN_PLACE
                        {
                            return Err(reject("vtable escapes the return boundary"));
                        }
                    } else if source.state || source.handler || source.erased {
                        return Err(reject("cast of private state"));
                    }
                }
                _ => {}
            }
        }
        let term = &block.terminator().kind;
        let (func, args, dest) = match term {
            TerminatorKind::Call { func, args, destination, .. } => (func, args, destination),
            TerminatorKind::InlineAsm { .. } => return Err(reject("inline assembly")),
            TerminatorKind::TailCall { .. } => return Err(reject("unproven tail call")),
            _ => continue,
        };
        let Some((callee, substitutions)) = func.const_fn_def() else {
            return Err(reject("indirect function pointer"));
        };
        if tcx.is_foreign_item(callee) {
            return Err(reject("foreign call"));
        }
        // Upstream wrappers have no local HIR safety scan. Check the MIR
        // callee before the scalar fast path, preserving desugared await.
        let await_pin = coroutine && Some(callee) == tcx.lang_items().new_unchecked_fn()
            && await_pin::prove(tcx, body, term);
        let sig = tcx.fn_sig(callee).instantiate_identity().skip_binder();
        if !await_pin && sig.safety() == hir::Safety::Unsafe {
            // rustc lowers safe format_args! to the private unsafe constructor
            // on core's diagnostic impl. Only local bodies have also passed
            // the HIR scan for user-provided unsafe blocks.
            let fmt = id.is_local() && !callee.is_local()
                && tcx.def_kind(callee) == DefKind::AssocFn
                && tcx.item_name(callee).as_str() == "new"
                && tcx.get_diagnostic_item(rustc_span::Symbol::intern("FmtArgumentsNew"))
                    == Some(tcx.parent(callee))
                && super::bundled_runtime(tcx, callee);
            if !fmt {
                return Err(reject(format!("unsafe call to {} in {}",
                    tcx.def_path_str(callee), tcx.def_path_str(id))));
            }
        }
        let mut input = Shape::default();
        for arg in args.iter() {
            input.merge(check(arg.node.ty(&body.local_decls, tcx))?);
        }
        let result = dest.ty(&body.local_decls, tcx).ty;
        let output = check(result)?;
        if dest.is_indirect() && (output.state || output.handler || output.erased)
            && !frame_field(dest)?
        {
            return Err(reject("call writes private state through a reference"));
        }
        if !(input.state || input.handler || input.erased || output.state || output.handler) {
            continue;
        }
        let graph = graph.ok_or_else(|| reject("unproven bundled callback"))?;
        let args = inst.try_instantiate_mir_and_normalize_erasing_regions(
            tcx, env, ty::EarlyBinder::bind(tcx, substitutions),
        ).map_err(|_| reject("unknown call substitutions"))?;
        let target = Instance::try_resolve(tcx, env, callee, args)
            .ok().flatten().ok_or_else(|| reject("unresolved callback"))?;
        if !graph.index.contains_key(&target)
            && !(id.is_local() && coroutine && upstream_await(tcx, callee, target, mono(result)?))
        {
            return Err(reject("concrete future or callback leaves the codegen crate"));
        }
        if !input.state && !input.handler && !input.erased {
            continue;
        }
        if input.handler && !input.state && !input.erased
            && !output.state && !output.handler && !output.erased
            && let Some(callback) = sync_callback::prove(tcx, graph, inst, callee, target)
        {
            pending.push(callback);
            continue;
        }
        let did = target.def_id();
        let krate = tcx.crate_name(did.krate);
        let path = tcx.def_path_str(did);
        let adapter = matches!(
            target.def,
            InstanceKind::Shim(ty::ShimKind::FnPtr(..) | ty::ShimKind::ClosureOnce { .. })
        );
        let invoke = input.handler && !input.state && output.state && did.is_local()
            && tcx.crate_name(callee.krate).as_str() == "core"
            && tcx.def_path_str(callee).ends_with("::call");
        let pin = krate.as_str() == "alloc" && path.ends_with("::pin") && output.state;
        let await_glue = krate.as_str() == "core" && coroutine
            && (path.ends_with("::into_future") || await_pin);
        let spawn = krate.as_str() == "tokio" && path.ends_with("::spawn")
            && !input.handler && input.state && args.types().any(|t| t.is_coroutine())
            && matches!(mono(result)?.kind(), ty::Adt(def, _)
                if def.did().krate == did.krate && tcx.item_name(def.did()).as_str() == "JoinHandle");
        if did.is_local() && matches!(target.def, InstanceKind::Item(_))
            && !closure(tcx, did) && private_fn(tcx, did)
            && !input.erased && !input.future
        {
            pending.push(graph.index[&target]);
            continue;
        }
        if !(closure(tcx, did) || adapter || invoke || pin || await_glue || spawn) {
            return Err(reject(format!("concrete future or callback escapes via {path}")));
        }
    }
    Ok(())
}

// Static initializers (including promoted constants) need not have a caller
// MonoItem::Fn. Check them independently of the runtime dependency graph.
struct StaticUse<'a, 'tcx> {
    types: &'tcx ty::TypeckResults<'tcx>,
    group: &'a HashSet<DefId>,
    found: bool,
}

impl<'tcx> Visitor<'tcx> for StaticUse<'_, 'tcx> {
    fn visit_expr(&mut self, expr: &'tcx hir::Expr<'tcx>) {
        // walk_path only sees the qualifier of <S>::h. The method resolution
        // is keyed by the expression's HirId in the enclosing typeck results.
        if let hir::ExprKind::Path(path) = &expr.kind {
            self.found |= match self.types.qpath_res(path, expr.hir_id) {
                Res::Def(_, id) => self.group.contains(&id),
                Res::Err => true,
                _ => false,
            };
        }
        intravisit::walk_expr(self, expr);
    }

    fn visit_path(&mut self, path: &hir::Path<'tcx>, _id: hir::HirId) {
        if let Res::Def(_, id) = path.res && self.group.contains(&id) {
            self.found = true;
        }
        intravisit::walk_path(self, path);
    }
}

pub(super) fn check_static_uses<'tcx>(
    tcx: TyCtxt<'tcx>,
    private: &[Instance<'tcx>],
) -> Proof<()> {
    if private.is_empty() {
        return Ok(());
    }
    let mut ids = HashSet::new();
    for inst in private {
        let id = inst.def_id();
        ids.insert(id);
        // A qualified path can name the trait declaration before selection
        // of the concrete implementation. Conservatively cover both.
        if tcx.def_kind(id) == DefKind::AssocFn {
            ids.extend(tcx.trait_item_of(id));
        }
    }
    for local in tcx.hir_body_owners() {
        // CTFE can erase the entire call chain from the collector. Check
        // each const fn body, including inherent methods, once per scan.
        if closure(tcx, local.to_def_id())
            || (matches!(tcx.def_kind(local), DefKind::Fn | DefKind::AssocFn)
                && !tcx.is_const_fn(local.to_def_id()))
        {
            continue;
        }
        let body = tcx.hir_maybe_body_owned_by(local)
            .ok_or_else(|| reject("missing static or constant body"))?;
        if !tcx.has_typeck_results(local) {
            return Err(reject("untyped static or constant body"));
        }
        let types = tcx.typeck(local);
        if types.hir_owner != body.value.hir_id.owner {
            return Err(reject("unknown static or constant typeck owner"));
        }
        let mut refs = StaticUse { types, group: &ids, found: false };
        refs.visit_body(body);
        if refs.found {
            return Err(reject("function pointer or callback in a static or constant"));
        }
    }
    Ok(())
}

fn reachable(uses: &[Vec<usize>], group: &HashSet<usize>, slots: &[usize]) -> bool {
    let mut todo = slots.to_vec();
    let mut visited = HashSet::new();
    while let Some(n) = todo.pop() {
        if visited.insert(n) {
            todo.extend(uses[n].iter().copied().filter(|c| group.contains(c)));
        }
    }
    visited == *group
}

fn is_safe_direct_stdlib_dep<'tcx>(tcx: TyCtxt<'tcx>, dep: Instance<'tcx>) -> bool {
    let did = dep.def_id();
    if did.is_local()
        || tcx.is_foreign_item(did)
        || !crate::test_graph_crates::is_stdlib_crate(tcx, did.krate)
    {
        return false;
    }
    if dep
        .args
        .types()
        .any(|t| crate::test_graph::ty_contains_fnptr_or_dynamic(t, 0))
    {
        return false;
    }
    if matches!(tcx.def_kind(did), DefKind::Fn | DefKind::AssocFn) {
        let sig = tcx.fn_sig(did).instantiate(tcx, dep.args).skip_binder();
        if sig
            .inputs_and_output
            .iter()
            .any(|t| crate::test_graph::ty_contains_fnptr_or_dynamic(t, 0))
        {
            return false;
        }
    }
    true
}

// A call between exports of one patch can bypass the callee's dispatch
// slot permanently. Keep independent direct edits cheap. If the call can
// go through a bundled helper or shim, require the full graph below.
pub(super) fn check_direct_roots<'tcx>(
    tcx: TyCtxt<'tcx>,
    roots: &[Instance<'tcx>],
    defs: &HashSet<LocalDefId>,
) -> Proof<()> {
    if roots.len() < 2 {
        return Ok(());
    }
    let mut visited: HashSet<Instance<'tcx>> = roots.iter().copied().collect();
    let mut queue: Vec<Instance<'tcx>> = roots.to_vec();
    while let Some(cur) = queue.pop() {
        let (used, _) = tcx
            .items_of_instance((cur, CollectionMode::UsedItems))
            .map_err(|_| reject("could not resolve root dependencies"))?;
        for item in used {
            let MonoItem::Fn(dep) = item.node else { continue };
            if dep == cur {
                continue;
            }
            if roots.contains(&dep) {
                return Err(reject("call between patch boundaries"));
            }
            if is_safe_direct_stdlib_dep(tcx, dep) {
                continue;
            }
            if let InstanceKind::Item(id) = dep.def
                && let Some(local) = id.as_local()
                && !closure(tcx, id)
                && dep.args.non_erasable_generics().next().is_none()
            {
                if defs.contains(&local) {
                    if visited.insert(dep) {
                        queue.push(dep);
                    }
                    continue;
                }
                continue;
            }
            return Err(DeltaFallbackReason::NewMonoItem(
                "check patch boundary calls".into(),
            ));
        }
    }
    Ok(())
}

fn walk_uses(
    uses: &[Vec<usize>],
    start: usize,
    visited: &mut HashSet<usize>,
    mut visit: impl FnMut(usize) -> Proof<()>,
) -> Proof<()> {
    let mut todo = vec![start];
    while let Some(n) = todo.pop() {
        if visited.insert(n) {
            visit(n)?;
            todo.extend_from_slice(&uses[n]);
        }
    }
    Ok(())
}

pub(super) fn analyze<'tcx>(
    tcx: TyCtxt<'tcx>,
    baseline: &DeltaAbiFingerprint,
    changed: &HashSet<PathBuf>,
    prior: &HashMap<&str, &str>,
) -> Proof<ClosedGroup<'tcx>> {
    if tcx.sess.opts.optimize != OptLevel::No || tcx.crate_types() != [CrateType::Executable] {
        return Err(reject("requires an unpruned dev executable"));
    }
    let edits = changes(tcx, baseline, changed, prior)?;
    let graph = Graph::build(tcx, &edits)?;
    let mut pending = Vec::new();
    for id in &edits.dirty {
        let instances = graph.by_def.get(id)
            .ok_or_else(|| reject(format!("missing local instance of {}", tcx.def_path_str(*id))))?;
        pending.extend_from_slice(instances);
    }
    let has_unchanged_inner = !edits.inner.is_subset(&edits.dirty);
    let mut visited = HashSet::new();
    let mut selected = HashSet::new();
    let mut slots = vec![];
    let mut private = vec![];
    while let Some(n) = pending.pop() {
        if !selected.insert(n) {
            continue;
        }
        // A new or edited caller still needs the current private helper,
        // even if the helper didn't change in this save.
        if has_unchanged_inner {
            walk_uses(&graph.uses, n, &mut visited, |c| {
                if let InstanceKind::Item(id) = graph.nodes[c].def
                    && edits.inner.contains(&id) && !selected.contains(&c)
                {
                    pending.push(c);
                }
                Ok(())
            })?;
        }
        let inst = graph.nodes[n];
        match inst.def {
            InstanceKind::Item(id) => {
                if !tcx.is_mir_available(id) {
                    return Err(reject("missing caller MIR"));
                }
                let outer = boundary(tcx, inst, &edits)?;
                scan(tcx, Some(&graph), inst, outer, &mut pending)?;
                pending.extend_from_slice(&graph.children[n]);
                if outer {
                    slots.push(n);
                    if slots.len() > LIMIT {
                        return Err(reject("more than 8 outer boundaries"));
                    }
                    continue;
                }
                private.push(inst);
            }
            // A generic Fn* call on a local fn item goes through a compiler
            // adapter. Lowering bundles it. It may never become a slot.
            InstanceKind::Shim(ty::ShimKind::FnPtr(_, t))
                if matches!(t.kind(), ty::FnDef(id, _) if id.is_local()) => {}
            _ => return Err(reject("indirect function pointer, vtable or external caller")),
        }
        if graph.callers[n].is_empty() {
            return Err(reject(format!(
                "no caller for private state or concrete future in {} (parent {})",
                tcx.def_path_str(inst.def_id()), tcx.def_path_str(tcx.parent(inst.def_id())),
            )));
        }
        pending.extend_from_slice(&graph.callers[n]);
    }
    if slots.is_empty() || !reachable(&graph.uses, &selected, &slots) {
        return Err(reject("private cycle without an outer boundary"));
    }

    if slots.len() > 1 {
        for &slot in &slots {
            walk_uses(&graph.uses, slot, &mut HashSet::new(), |c| {
                if c != slot && slots.contains(&c) {
                    return Err(reject("call between patch boundaries"));
                }
                Ok(())
            })?;
        }
    }
    check_static_uses(tcx, &private)?;
    let symbol = |i: &Instance<'tcx>| tcx.symbol_name(*i).name.to_owned();
    let mut boundaries: Vec<_> = slots.into_iter().map(|n| graph.nodes[n]).collect();
    boundaries.sort_by_cached_key(symbol);
    private.sort_by_cached_key(symbol);
    let mut symbols = HashSet::new();
    for i in boundaries.iter().chain(&private) {
        if !symbols.insert(symbol(i)) {
            return Err(reject("ambiguous group symbol"));
        }
    }
    let mut edges = vec![];
    if std::env::var_os("WHIZZLER_LIVE_TRACE").is_some_and(|v| v == "1") {
        for &n in &selected {
            for &c in &graph.uses[n] {
                if selected.contains(&c) {
                    edges.push((symbol(&graph.nodes[n]), symbol(&graph.nodes[c])));
                }
            }
        }
        edges.sort();
        edges.dedup();
    }
    // Only a mounted external invocation boundary needs upstream extractor
    // specializations on application data. Changes has already checked every
    // local layout, including fields in otherwise non-generic records.
    let allowed = baseline.inline_dependents.get(CLONES).map(Vec::as_slice).unwrap_or_default();
    let independent = if !allowed.is_empty() || boundaries.iter().any(|inst| !inst.def_id().is_local()) {
        graph.independent_dependencies(tcx, &selected, allowed)?
    } else {
        HashSet::new()
    };
    Ok(ClosedGroup { boundaries, private, independent, edges, bodies: edits.bodies })
}


#[cfg(test)]
pub(super) mod tests {
    extern crate rustc_interface;

    use super::*;
    use rustc_driver::{Callbacks, Compilation};
    use std::fs;
    use std::process::{Command, ExitCode};

    pub(in crate::live_patch) fn independent<'tcx>(tcx: TyCtxt<'tcx>) -> HashSet<Instance<'tcx>> {
        let graph = Graph::build(tcx, &Changes::default()).unwrap();
        let roots = graph.nodes.iter().enumerate().filter_map(|(i, inst)| {
            inst.def_id().is_local().then_some(i)
        }).collect();
        let mut base = compute_crate_abi_fingerprint(tcx);
        record_indirect_clones(tcx, &mut base);
        let allowed = base.inline_dependents.get(CLONES).map(Vec::as_slice).unwrap_or_default();
        graph.independent_dependencies(tcx, &roots, allowed).unwrap()
    }

    #[test]
    fn private_cycle_needs_a_path_from_a_boundary() {
        let edges = vec![vec![1], vec![0], vec![3], vec![2]];
        let group = HashSet::from([0, 1, 2, 3]);
        assert!(!reachable(&edges, &group, &[0]));
        assert!(reachable(&edges, &group, &[0, 2]));
    }

    type Check = for<'tcx> fn(TyCtxt<'tcx>, &ClosedGroup<'tcx>) -> Proof<()>;

    struct Probe {
        check: Check,
        path: PathBuf,
        base: Option<DeltaAbiFingerprint>,
        active: Option<String>,
        result: Option<Proof<(Vec<String>, usize)>>,
    }

    impl Callbacks for Probe {
        fn after_analysis<'tcx>(
            &mut self,
            _: &rustc_interface::interface::Compiler,
            tcx: TyCtxt<'tcx>,
        ) -> Compilation {
            if let Some(base) = &self.base {
                let files = HashSet::from([self.path.clone()]);
                let proof = if let Some(json) = &mut self.active {
                    use crate::live_patch::revision::select;
                    let mut mixed = files.clone();
                    mixed.insert(self.path.with_file_name("other.rs"));
                    assert!(select(tcx, base, &mixed, Default::default(), json).is_err());
                    assert!(select(tcx, base, &files, Default::default(), "null").is_err());
                    select(tcx, base, &files, Default::default(), json).map(|step| {
                        *json = serde_json::to_string(&step.group.bodies).unwrap();
                        step.group
                    })
                } else {
                    analyze(tcx, base, &files, &HashMap::new())
                };
                self.result = Some(proof.and_then(|g| {
                    (self.check)(tcx, &g)?;
                    let mut names: Vec<_> = g.boundaries.iter()
                        .map(|i| tcx.item_name(i.def_id()).to_string()).collect();
                    names.sort();
                    Ok((names, g.private.len()))
                }));
            } else {
                let mut base = compute_crate_abi_fingerprint(tcx);
                record_indirect_clones(tcx, &mut base);
                self.base = Some(base);
            }
            Compilation::Stop
        }
    }

    pub(super) fn edit(old: &str, new: &str) -> Proof<(Vec<String>, usize)> {
        edit_with(old, new, |_, _| Ok(()))
    }

    pub(in crate::live_patch) fn edit_with(
        old: &str,
        new: &str,
        check: Check,
    ) -> Proof<(Vec<String>, usize)> {
        fixture(old, new, check, None)
    }

    pub(super) fn fixture(
        old: &str,
        new: &str,
        check: Check,
        upstream: Option<&str>,
    ) -> Proof<(Vec<String>, usize)> {
        run(&[old, new], check, upstream, None).result.unwrap()
    }

    fn run(sources: &[&str], check: Check, upstream: Option<&str>, active: Option<String>) -> Probe {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("wz_group_{}_{seq}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let path = root.canonicalize().unwrap().join("main.rs");
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let sysroot = Command::new(&rustc)
            .args(["--print", "sysroot"]).output().unwrap();
        assert!(sysroot.status.success());
        let mut args = vec![
            "rustc".into(), "--edition=2024".into(), "--crate-name=fixture".into(),
            "--crate-type=bin".into(), "-Copt-level=0".into(), "--sysroot".into(),
            String::from_utf8(sysroot.stdout).unwrap().trim().into(),
            path.to_str().unwrap().into(), "-o".into(), root.join("out").display().to_string(),
        ];
        if let Some(src) = upstream {
            let lib = root.join("framework.rs");
            let rlib = root.join("libframework.rlib");
            fs::write(&lib, src).unwrap();
            let out = Command::new(&rustc)
                .args(["--edition=2024", "--crate-type=rlib", "-Copt-level=0"])
                .arg(lib).arg("-o").arg(&rlib).output().unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            args.push(format!("--extern=framework={}", rlib.display()));
        }
        let mut probe = Probe { path, base: None, result: None, check, active };
        for &src in sources {
            fs::write(&probe.path, src).unwrap();
            let status = rustc_driver::catch_with_exit_code(|| {
                rustc_driver::compiler_entrypoint(&args, &mut probe);
            });
            assert_eq!(status, ExitCode::SUCCESS);
            if probe.result.as_ref().is_some_and(Result::is_err) {
                break;
            }
        }
        fs::remove_dir_all(root).unwrap();
        probe
    }

    fn replay(sources: &[&str], expected: &[&str], empty: bool) {
        let probe = run(sources, |_, _| Ok(()), None, Some("{}".into()));
        assert_eq!(probe.result.unwrap().unwrap().0, expected);
        assert_eq!(probe.active.as_deref() == Some("{}"), empty);
    }

    #[test]
    fn acknowledged_mixed_undo_and_private_addition() {
        let old = "fn f()->u8{10} fn g()->u8{20} fn main(){f();g();}";
        let first = old.replace("10", "11");
        let second = old.replace("20", "21");
        replay(&[old, &first, &second], &["f", "g"], false);
        replay(&[old, &first, &second, old], &["g"], true);
        let added = old.replace("10}", "h()} fn h()->u8{11}");
        replay(&[old, &added, &added.replace("11", "12")], &["f"], false);
    }

    #[test]
    fn acknowledged_widening_and_undo() {
        let old = "fn f()->u8{10} fn g(n:u32)->u32{let h=|x| x+n+20; h(1)} fn main(){f();g(1);}";
        let first = old.replace("10", "11").replace("20", "21");
        let second = old.replace("20", "22");
        replay(&[old, &first, &first.replace("21", "22")], &["g"], false);
        replay(&[old, &first, &second], &["f", "g"], false);
        replay(&[old, &first, &second, old], &["g"], true);
        let sig = "fn h(x:u8)->u8{x as u8} fn f()->u8{h(1)} fn main(){f();}";
        let wide = sig.replace("x:u8", "x:u16");
        replay(&[sig, &wide, sig], &["f"], false);
        replay(&[sig, &wide, sig, &sig.replace("x as u8", "2")], &["f"], false);
    }

    #[test]
    fn acknowledged_private_proof_survives_unrelated_edits() {
        let sig = "fn h(x:u8)->u8{x as u8} fn f()->u8{h(1)} fn g()->u8{10} fn main(){f();g();}";
        let wide = sig.replace("x:u8", "x:u16");
        let other = sig.replace("10", "11");
        replay(&[sig, &wide, sig, &other], &["g"], false);
        replay(&[sig, &wide, sig, &other, &other.replace("x as u8", "2")], &["f"], false);
        let caller = wide.replace("h(1)", "h(3)");
        let probe = run(&[sig, &wide, &caller], |_, _| Ok(()), None, Some("{}".into()));
        assert_eq!(probe.result.unwrap().unwrap(), (vec!["f".to_owned()], 1));
    }

    #[test]
    fn acknowledged_roots_cannot_bypass_each_others_slots() {
        for via in ["h()", "via::<()>()"] {
            let old = format!("fn h()->u8{{1}} fn via<T>()->u8{{h()}} \
                               fn f()->u8{{{via}+10}} fn main(){{f();}}");
            let new = old.replace("{1}", "{2}").replace("+10", "+11");
            let probe = run(&[&old, &new], |_, _| Ok(()), None, Some("{}".into()));
            let err = probe.result.unwrap().unwrap_err();
            assert!(format!("{err:?}").contains("call between patch boundaries"), "{err:?}");
        }
    }

    #[test]
    fn private_signature_reaches_both_callers() {
        let old = "fn h(x:u8)->u8{x} fn a()->u8{h(1)} fn b()->u8{h(2)} fn main(){a();b();}";
        let new = old.replace("x:u8)->u8{x}", "x:u16)->u8{x as u8}");
        let (names, inner) = edit(old, &new).unwrap();
        assert_eq!(names, ["a", "b"]);
        assert_eq!(inner, 1);
    }

    #[test]
    fn closure_and_erased_async_boundaries() {
        let old = "fn a(n:u32)->u32{let f=|x| x+n; f(1)} fn main(){a(2);}";
        let (names, inner) = edit(old, &old.replace("x+n", "x+n+1")).unwrap();
        assert_eq!(names, ["a"]);
        assert!(inner >= 1);
        let old = "fn apply<F: Fn(u32)->u32>(f:F)->u32{f(1)} fn b(n:u32)->u32{apply(|x|x+n)} fn main(){b(2);}";
        let (names, inner) = edit(old, &old.replace("x+n", "x+n+1")).unwrap();
        assert_eq!(names, ["b"]);
        assert!(inner >= 2);
        let old = r#"
            use std::{future::Future, pin::Pin};
            async fn work() -> u32 { 10 }
            type Task = Pin<Box<dyn Future<Output=u32> + Send>>;
            fn boxed() -> Task { Box::pin(work()) }
            struct Service<H>(H);
            impl<H> Service<H> {
                fn call<F: Future<Output=u32> + Send + 'static>(&self) -> Task
                    where H: Fn() -> F { Box::pin((self.0)()) }
            }
            fn main() { drop(boxed()); drop(Service(work).call()); }
        "#;
        let (names, inner) = edit(old, &old.replace("10", "11")).unwrap();
        assert_eq!(names, ["boxed", "call"]);
        assert!(inner >= 2);
        let zst = old.replace("Service(work)", "Service(|| work())")
            .replace("{ 10 }", "{ std::future::ready(10).await }");
        let (names, inner) = edit(&zst, &zst.replace("10", "11")).unwrap();
        assert_eq!(names, ["boxed", "call"]);
        assert!(inner >= 3);

        let new = old.replace("Box::pin((self.0)())", "let f = (self.0)(); Box::pin(f)");
        let err = edit(old, &new).unwrap_err();
        assert!(format!("{err:?}").contains("changed generic handler wrapper"), "{err:?}");
    }

    #[test]
    fn handler_saves_an_upstream_future_in_its_own_frame() {
        let lib = "pub async fn yield_now() { std::future::pending::<()>().await; }";
        let old = r#"
            use std::{future::Future, pin::Pin};
            mod logic {
                pub async fn route() -> u64 { framework::yield_now().await; 30 }
            }
            struct Handler<H>(H);
            impl<H, F> Handler<H> where H: Fn() -> F, F: Future<Output=u64> + Send + 'static {
                fn call(&self) -> Pin<Box<dyn Future<Output=u64> + Send>> {
                    Box::pin((self.0)())
                }
            }
            fn main() { let handler = Handler(logic::route); drop(handler.call()); }
        "#;
        let run = |src: &str| fixture(src, &src.replace("30", "31"), |_, _| Ok(()), Some(lib));
        let (names, inner) = run(old).unwrap();
        assert_eq!(names, ["call"]);
        assert!(inner >= 2);
        let err = run(&format!("{old} pub use logic::route;")).unwrap_err();
        assert!(format!("{err:?}").contains("concrete future"), "{err:?}");
    }

    #[test]
    fn coroutine_cannot_publish_a_future_through_a_capture() {
        let old = r#"
            use std::{future::Future, pin::Pin};
            type Task = Pin<Box<dyn Future<Output=u64>>>;
            fn replace<'a>(dst: &'a mut Option<Task>, next: Task)
                -> Pin<Box<dyn Future<Output=u64> + 'a>>
            {
                Box::pin(async move { *dst = Some(next); 30 })
            }
            fn main() { drop(replace(&mut None, Box::pin(async { 1 }))); }
        "#;
        let err = edit(old, &old.replace("30", "31")).unwrap_err();
        assert!(format!("{err:?}").contains("stored through a reference"), "{err:?}");
    }

    #[test]
    fn formatting_in_a_poll_body_keeps_the_unsafe_block_guard() {
        let old = r#"
            use std::{future::Future, pin::Pin};
            async fn work(n:u32) -> String {
                println!("held {n}");
                let total = n + 10;
                format!("frame {n} {total}")
            }
            fn boxed() -> Pin<Box<dyn Future<Output=String>>> { Box::pin(work(2)) }
            fn main() { drop(boxed()); }
        "#;
        assert_eq!(edit(old, &old.replace("10", "11")).unwrap().0, ["boxed"]);
        let unsafe_fmt = old.replace("n + 10", "unsafe { n.unchecked_add(10) }");
        let err = edit(&unsafe_fmt, &unsafe_fmt.replace("10", "11")).unwrap_err();
        assert!(format!("{err:?}").contains("unsafe"), "{err:?}");
    }

    #[test]
    fn upstream_handler_checks_unsafe_scalar_calls() {
        let lib = r#"
            use std::{future::Future, pin::Pin};
            pub struct Service<H>(pub H);
            impl<H> Service<H> {
                pub fn call<F: Future<Output=u32> + 'static>(&self) -> Pin<Box<dyn Future<Output=u32>>>
                    where H: Fn() -> F {
                    let _ = scalar(1);
                    Box::pin((self.0)())
                }
            }
            #[inline(never)] fn scalar(n: u8) -> u8 { n }
        "#;
        let old = "async fn work()->u32{10} fn main(){drop(framework::Service(|| work()).call());}";
        let run = |src: &str| fixture(old, &old.replace("10", "11"), |_, _| Ok(()), Some(src));
        assert_eq!(run(lib).unwrap().0, ["call"]);
        let unsafe_lib = lib.replace("fn scalar", "unsafe fn scalar")
            .replace("= scalar(1)", "= unsafe { scalar(1) }");
        let err = run(&unsafe_lib).unwrap_err();
        assert!(format!("{err:?}").contains("unsafe call"), "{err:?}");
    }

    fn check_retained_slot(remove_use: bool) {
        let lib = r#"
            use std::{future::Future, pin::Pin};
            pub struct Slot(pub fn() -> Slot);
            impl Clone for Slot {
                #[inline]
                fn clone(&self) -> Self { (self.0)() }
            }
            #[inline(never)]
            pub fn extract<T>(s: &Slot) { let _ = s.clone(); }
            pub struct Service<H, T>(pub H, pub T);
            impl<H, T> Service<H, T> {
                pub fn call<F: Future<Output=u32> + 'static>(&self, s: &Slot)
                    -> Pin<Box<dyn Future<Output=u32>>> where H: Fn() -> F
                {
                    extract::<T>(s);
                    Box::pin((self.0)())
                }
            }
        "#;
        let old = r#"
            use framework::{Service, Slot};
            struct App;
            fn make<T>() -> Slot { Slot(make::<T>) }
            fn seed(dst: &mut Option<Slot>) { *dst = Some(Slot(make::<u8>)); }
            async fn work() -> u32 { 10 }
            fn main() {
                let mut saved = None;
                seed(&mut saved);
                let Some(s) = saved else { return };
                let handler = Service(|| work(), App);
                loop { drop(handler.call(&s)); }
            }
        "#;
        let mut new = old.replace("10", "11");
        if remove_use {
            new = new.replace("Some(Slot(make::<u8>))", "None");
        }
        fn check<'tcx>(tcx: TyCtxt<'tcx>, group: &ClosedGroup<'tcx>) -> Proof<()> {
            let graph = Graph::build(tcx, &Changes::default()).unwrap();
            let extract = graph.nodes.iter().find(|i| {
                let id = i.def_id();
                !id.is_local() && tcx.def_kind(id) == DefKind::Fn
                    && tcx.item_name(id).as_str() == "extract"
            }).expect("missing extractor");
            assert!(group.boundaries.iter().any(|i| !i.def_id().is_local()));
            assert!(!group.independent.contains(extract), "saved Slot can call make::<u8>");
            Ok(())
        }
        fixture(old, &new, check, Some(lib)).unwrap();
        if remove_use {
            // Reverse the sequence too. A control mounted without a local
            // producer must never acquire one between two apparently safe
            // saves. This edit only changes seed, not the async handler.
            // Call the producer directly. Constructing Slot here would hit
            // the independent function-pointer rejection in seed's MIR.
            let introduce = new.replace("*dst = None", "*dst = Some(make::<u8>())");
            assert_ne!(new, introduce);
            let step = run(&[&new, &introduce], |_, _| Ok(()), Some(lib), Some("{}".into()));
            let err = step.result.unwrap().unwrap_err();
            assert!(format!("{err:?}").contains("indirect clone producer changed"), "{err:?}");
        }
    }

    #[test]
    fn retained_slot_current_producer() {
        check_retained_slot(false);
    }

    #[test]
    fn retained_slot_previous_producer() {
        check_retained_slot(true);
    }

    #[test]
    fn rejects_callbacks_returned_by_const_fns() {
        let old = "fn h<T>()->u8{1} const fn addr()->fn()->u8{h::<()>} \
                   static F:fn()->u8=addr(); fn a()->u8{h::<()>()} fn main(){a(); F();}";
        let nested = old.replace("const fn addr()->fn()->u8{h::<()>}",
            "struct S; impl S { const fn get()->fn()->u8{h::<()>} } \
             const fn addr()->fn()->u8{S::get()}");
        for src in [old, nested.as_str()] {
            let err = edit(src, &src.replace("{1}", "{2}")).unwrap_err();
            assert!(format!("{err:?}").contains("in a static or constant"), "{err:?}");
        }
        let unrelated = old.replace("u8{h::<()>} ", "u8{other} fn other()->u8{3} ");
        assert_eq!(edit(&unrelated, &unrelated.replace("{1}", "{2}")).unwrap().0, ["a"]);
    }

    #[test]
    fn rejects_type_relative_static_and_const_callbacks() {
        let old = "struct S; impl S{fn h<T>()->u8{1}} static F:fn()->u8=<S>::h::<()>; \
                   fn a()->u8{S::h::<()>()} fn main(){assert_eq!(a(),F());}";
        let via_const = old.replace("static F", "static F:fn()->u8=C; const C");
        for src in [old, via_const.as_str()] {
            let err = edit(src, &src.replace("{1}", "{2}")).unwrap_err();
            assert!(format!("{err:?}").contains("in a static or constant"), "{err:?}");
        }
    }

    #[test]
    fn unrelated_type_relative_callback_is_allowed() {
        let old = "struct S; impl S{fn h<T>()->u8{1}} struct U; impl U{fn h<T>()->u8{3}} \
                   static F:fn()->u8=<U>::h::<()>; fn a()->u8{S::h::<()>()} fn main(){a(); F();}";
        let (names, _) = edit(old, &old.replace("{1}", "{2}")).unwrap();
        assert_eq!(names, ["a"]);
    }

    #[test]
    fn rejects_address_taken_and_layout_escapes() {
        for (old, reason) in [
            ("fn h()->u8{1} static F:fn()->u8=h; fn main(){F(); h();}", "function pointer"),
            ("fn h()->u8{1} fn leak(p:*const u8)->u8{let _=p;h()} fn main(){leak(&0);}", "raw pointer"),
            ("fn h()->u8{1} fn a()->u8{unsafe{std::ptr::read(&h())}} fn main(){a();}", "unsafe"),
        ] {
            let new = old.replace("h()->u8{1}", "h()->u8{2}");
            // Force a structural change without changing the callable type.
            let new = new.replacen("fn h", "#[inline(never)] fn h", 1);
            let err = edit(old, &new).unwrap_err();
            assert!(format!("{err:?}").contains(reason), "{err:?}");
        }
        let old = "pub async fn h()->u8{1} fn main(){drop(h());}";
        assert!(edit(old, &old.replace("{1}", "{2}")).is_err());
    }

    #[test]
    fn ninth_caller_rejected() {
        let mut old = "fn h(n:u8)->u8{n}".to_owned();
        let mut main = "fn main(){".to_owned();
        for i in 0..9 {
            old.push_str(&format!("fn f{i}()->u8{{h({i})}}"));
            main.push_str(&format!("f{i}();"));
        }
        old.push_str(&main);
        old.push('}');
        let new = old.replace("n:u8)->u8{n}", "n:u16)->u8{n as u8}");
        let err = edit(&old, &new).unwrap_err();
        assert!(format!("{err:?}").contains("more than 8"), "{err:?}");
    }
}
