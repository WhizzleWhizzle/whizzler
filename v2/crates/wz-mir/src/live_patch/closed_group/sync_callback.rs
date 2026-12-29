//! Only synchronous, non-escaping uses of a capture-free closure in core.
use super::{DefId, DefKind, Graph, Instance, InstanceKind, TyCtxt, TypingEnv, shape, ty};
use rustc_middle::mir::visit::{PlaceContext, Visitor};
use rustc_middle::mir::{Local, Location, Operand, RETURN_PLACE, Rvalue, StatementKind, TerminatorKind};
use std::collections::{HashMap, HashSet};

#[derive(Default)]
struct Uses {
    locals: HashSet<Local>,
    seen: usize,
}

impl<'tcx> Visitor<'tcx> for Uses {
    fn visit_local(&mut self, local: Local, context: PlaceContext, _: Location) {
        if self.locals.contains(&local) && !matches!(context, PlaceContext::NonUse(_)) {
            self.seen += 1;
        }
    }
}

// Return the callback node for the ordinary private-body scan. The core
// specialization and any compiler shim remain lowering dependencies.
pub(super) fn prove<'tcx>(
    tcx: TyCtxt<'tcx>,
    graph: &Graph<'tcx>,
    caller: Instance<'tcx>,
    callee: DefId,
    target: Instance<'tcx>,
) -> Option<usize> {
    let InstanceKind::Item(id) = target.def else { return None };
    if id != callee || id.is_local() || tcx.def_kind(id) != DefKind::AssocFn
        || tcx.crate_name(id.krate).as_str() != "core"
        || !super::super::bundled_runtime(tcx, id) || !tcx.is_mir_available(id)
    {
        return None;
    }
    let lang = tcx.lang_items();
    let owner = match tcx.item_name(id).as_str() {
        "is_some_and" => lang.option_type()?,
        "map_err" => tcx.parent(lang.result_err_variant()?),
        _ => return None,
    };
    if id.krate != owner.krate || !tcx.inherent_impls(owner).contains(&tcx.parent(id)) {
        return None;
    }
    let &parent = graph.index.get(&caller)?;
    let &adapter = graph.index.get(&target)?;
    if !graph.uses[parent].contains(&adapter) {
        return None;
    }
    let env = TypingEnv::fully_monomorphized();
    let body = tcx.instance_mir(target.def);
    let mono = |t| target.try_instantiate_mir_and_normalize_erasing_regions(
        tcx, env, ty::EarlyBinder::bind(tcx, t),
    ).ok();
    let mut params = body.args_iter();
    let receiver = params.next()?;
    let param = params.next()?;
    let recv = mono(body.local_decls[receiver].ty)?;
    if params.next().is_some() || !matches!(*recv.kind(), ty::Adt(d, _) if d.did() == owner) {
        return None;
    }
    let callback = mono(body.local_decls[param].ty)?;
    let ty::Closure(cid, cargs) = *callback.kind() else { return None };
    if !cid.is_local() || !tcx.closure_captures(cid.expect_local()).is_empty()
        || !shape(tcx, callback).ok()?.handler || !tcx.is_mir_available(cid)
    {
        return None;
    }
    let &node = graph.children[parent].iter().find(|&&n| {
        matches!(graph.nodes[n].def, InstanceKind::Item(d) if d == cid)
            && graph.nodes[n].args == cargs
    })?;

    // Reject unstable receiver, return, or intermediate data, including
    // aggregate or borrowed copies of the callback. Track whole moves only.
    let mut uses = Uses::default();
    for (local, decl) in body.local_decls.iter_enumerated() {
        let t = mono(decl.ty)?;
        if t == callback && local != RETURN_PLACE {
            uses.locals.insert(local);
        } else {
            let s = shape(tcx, t).ok()?;
            if s.state || s.handler || s.erased {
                return None;
            }
        }
    }

    // Each approved operand below accounts for exactly one MIR local use.
    // Count independently with the visitor so any extra use fails closed.
    let mut approved = 0;
    let mut moves = HashMap::new();
    let mut invoked = None;
    for block in body.basic_blocks.iter() {
        for stmt in &block.statements {
            let StatementKind::Assign(pair) = &stmt.kind else { continue };
            let (dst, value) = &**pair;
            if matches!(value, Rvalue::Cast(..)) {
                return None;
            }
            if let Rvalue::Use(Operand::Move(src), ..) = value
                && uses.locals.contains(&src.local) && uses.locals.contains(&dst.local)
                && src.projection.is_empty() && dst.projection.is_empty()
            {
                if dst.local == param || moves.insert(dst.local, src.local).is_some() {
                    return None;
                }
                approved += 2;
            }
        }
        match &block.terminator().kind {
            TerminatorKind::Drop { place, .. } => {
                if place.projection.is_empty() && uses.locals.contains(&place.local) {
                    approved += 1;
                }
            }
            TerminatorKind::Call { func, args, destination, .. } => {
                let (method, subst) = func.const_fn_def()?;
                if invoked.is_some() || args.len() != 2 || tcx.def_kind(method) != DefKind::AssocFn
                    || tcx.parent(method) != lang.fn_once_trait()?
                    || tcx.item_name(method).as_str() != "call_once"
                {
                    return None;
                }
                let Operand::Move(src) = &args[0].node else { return None };
                if !src.projection.is_empty() || !uses.locals.contains(&src.local) {
                    return None;
                }
                let output = mono(destination.ty(&body.local_decls, tcx).ty)?;
                let s = shape(tcx, output).ok()?;
                if s.state || s.handler || s.erased {
                    return None;
                }
                let subst = target.try_instantiate_mir_and_normalize_erasing_regions(
                    tcx, env, ty::EarlyBinder::bind(tcx, subst),
                ).ok()?;
                let call = Instance::try_resolve(tcx, env, method, subst).ok()??;
                let &edge = graph.index.get(&call)?;
                if !graph.uses[adapter].contains(&edge) {
                    return None;
                }
                if edge != node && !(matches!(call.def,
                    InstanceKind::Shim(ty::ShimKind::ClosureOnce { .. }))
                    && graph.uses[edge].contains(&node))
                {
                    return None;
                }
                invoked = Some(src.local);
                approved += 1;
            }
            TerminatorKind::Goto { .. } | TerminatorKind::SwitchInt { .. }
            | TerminatorKind::Return | TerminatorKind::Unreachable
            | TerminatorKind::UnwindResume | TerminatorKind::UnwindTerminate(..) => {}
            _ => return None,
        }
    }
    let mut source = invoked?;
    while source != param {
        source = moves.remove(&source)?;
    }
    uses.visit_body(body);
    (moves.is_empty() && approved == uses.seen).then_some(node)
}

#[cfg(test)]
mod tests {
    use super::super::tests::edit;

    #[test]
    fn synchronous_callbacks_are_private() {
        for old in [
            "fn a(x:Option<&u8>)->bool{x.is_some_and(|n| *n>10)} fn main(){a(Some(&1));}",
            "fn a(x:Result<(),u8>)->Result<(),u16>{x.map_err(|_| 10u16)}
             fn main(){let _=a(Err(1));}",
            "use std::{future::Future,pin::Pin};
             fn a()->Pin<Box<dyn Future<Output=bool>>>{
                 Box::pin(async { Some(1u8).is_some_and(|n| n>10) })
             } fn main(){drop(a());}",
        ] {
            let (roots, private) = edit(old, &old.replace("10", "11"))
                .unwrap_or_else(|err| panic!("{old}: {err:?}"));
            assert_eq!(roots, ["a"]);
            assert!(private >= 1);
        }
    }

    #[test]
    fn rejects_lookalikes_captures_and_callback_data() {
        for old in [
            "pub struct Fake; impl Fake {
                 pub fn is_some_and(self, f:impl FnOnce(u8)->bool)->bool{f(1)}
             } fn a()->bool{Fake.is_some_and(|n| n>10)} fn main(){a();}",
            "struct Token; fn a()->bool{let t=Token;
                 Some(1).is_some_and(move |n|{let _token=t; n>10})
             } fn main(){a();}",
            "fn f(){} fn a()->bool{Some(f).is_some_and(|_| 10>1)} fn main(){a();}",
            "fn f(){} fn a(){let _=Err::<(),_>(10u8).map_err(|_| f);} fn main(){a();}",
            "fn a()->bool{let f= (|n:u8| n>10) as fn(u8)->bool; Some(1).is_some_and(f)}
             fn main(){a();}",
            "fn a()->bool{Some(1).is_none_or(|n| n>10)} fn main(){a();}",
        ] {
            assert!(edit(old, &old.replace("10", "11")).is_err(), "{old}");
        }
    }
}
