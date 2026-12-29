//! Evidence for reusing an upstream dependency in a mounted handler.
use super::*;

// An older frame can hold an address even after the last source reference
// disappears. Never infer absence from just the current crate's collector.
pub(crate) const CLONES: &str = "!live-indirect-clones-v1";

pub(crate) fn record_indirect_clones(tcx: TyCtxt<'_>, base: &mut DeltaAbiFingerprint) {
    let has_candidate = tcx.collect_and_partition_mono_items(()).codegen_units.iter().any(|cgu| {
        cgu.items().keys().any(|item| {
            let MonoItem::Fn(inst) = *item else { return false };
            let id = inst.def_id();
            !id.is_local() && inst.args.is_empty() && tcx.def_kind(id) == DefKind::AssocFn
                && tcx.trait_item_of(id).is_some_and(|it|
                    Some(tcx.parent(it)) == tcx.lang_items().clone_trait())
                && matches!(Graph::indirect_result(tcx, inst), Ok(Some(_)))
        })
    });
    if has_candidate && let Ok(graph) = Graph::build(tcx, &Changes::default()) {
        let (_, proven) = graph.blocked_dependencies(tcx, &HashSet::new(), None);
        if !proven.is_empty() {
            base.inline_dependents.insert(CLONES.into(), proven);
        }
    }
}

impl<'tcx> Graph<'tcx> {
    // An indirect call can be hidden inside an upstream field. In particular
    // it need not appear in the generic arguments or the collector graph.
    // For a nongeneric Clone that delegates to a function returning Self,
    // conservatively include *every* possible local producer of Self below.
    fn indirect_result(tcx: TyCtxt<'tcx>, inst: Instance<'tcx>) -> Result<Option<Ty<'tcx>>, ()> {
        let InstanceKind::Item(id) = inst.def else {
            return Ok(None);
        };
        if !tcx.is_mir_available(id) {
            return Err(());
        }
        let body = tcx.instance_mir(inst.def);
        let mut indirect = None;
        for bb in body.basic_blocks.iter() {
            match &bb.terminator().kind {
                TerminatorKind::Call { func, destination, .. } if func.const_fn_def().is_none() => {
                    let output = destination.ty(&body.local_decls, tcx).ty;
                    let ty::Adt(def, args) = *output.kind() else { return Err(()) };
                    if !args.is_empty() || !inst.args.is_empty() || def.did().krate != id.krate
                        || tcx.def_kind(id) != DefKind::AssocFn
                        || tcx.trait_item_of(id).map(|it| tcx.parent(it))
                            .is_none_or(|tr| Some(tr) != tcx.lang_items().clone_trait())
                        || body.return_ty() != output
                        || !matches!(func.ty(&body.local_decls, tcx).kind(), ty::FnPtr(..))
                    {
                        return Err(());
                    }
                    indirect = Some(output);
                }
                TerminatorKind::InlineAsm { .. } | TerminatorKind::TailCall { .. } => return Err(()),
                _ => {}
            }
        }
        Ok(indirect)
    }

    fn blocked_dependencies(
        &self,
        tcx: TyCtxt<'tcx>,
        selected: &HashSet<usize>,
        allowed: Option<&[String]>,
    ) -> (Vec<bool>, Vec<String>) {
        // Follow collector edges (including drop shims and reifications),
        // not just the direct caller edges used to choose slots. An extractor
        // using a local callback even indirectly must never be reused.
        let mut indirect = HashMap::<Ty<'tcx>, Vec<usize>>::new();
        let mut parents = vec![Vec::new(); self.nodes.len()];
        let mut blocked = vec![false; self.nodes.len()];
        let mut pending = Vec::new();
        for (i, &inst) in self.nodes.iter().enumerate() {
            for &dep in &self.uses[i] {
                parents[dep].push(i);
            }
            if selected.contains(&i) || inst.def_id().is_local() {
                pending.push(i);
            } else {
                match Self::indirect_result(tcx, inst) {
                    Ok(None) => {}
                    Ok(Some(ty)) => {
                        if allowed.is_none_or(|symbols| symbols.iter().any(|name|
                            name == tcx.symbol_name(inst).name))
                        {
                            indirect.entry(ty).or_default().push(i);
                        } else {
                            pending.push(i);
                        }
                    }
                    Err(()) => pending.push(i),
                }
            }
        }
        while let Some(i) = pending.pop() {
            if !std::mem::replace(&mut blocked[i], true) {
                pending.extend_from_slice(&parents[i]);
                // An address-taken target need not be a direct callee of
                // the extractor. Check blocked producers across all CGUs,
                // including otherwise unrelated functions and shims.
                if !indirect.is_empty() {
                    let env = TypingEnv::fully_monomorphized();
                    let query = env.as_query_input((self.nodes[i], ty::List::empty()));
                    if let Ok(abi) = tcx.fn_abi_of_instance(query) {
                        if let Some(callers) = indirect.remove(&abi.ret.layout.ty) {
                            pending.extend(callers);
                        }
                    } else {
                        pending.extend(indirect.drain().flat_map(|(_, callers)| callers));
                    }
                }
            }
        }
        let mut proven: Vec<_> = indirect.values().flatten()
            .filter(|&&i| !blocked[i])
            .map(|&i| tcx.symbol_name(self.nodes[i]).name.to_owned())
            .collect();
        proven.sort_unstable();
        (blocked, proven)
    }

    pub(super) fn independent_dependencies(
        &self, tcx: TyCtxt<'tcx>, selected: &HashSet<usize>, allowed: &[String],
    ) -> Proof<HashSet<Instance<'tcx>>> {
        let (blocked, proven) = self.blocked_dependencies(tcx, selected, Some(allowed));
        // Every accepted revision must preserve the original proof. This
        // includes a producer added on save N and removed on save N + 1.
        if proven != allowed {
            return Err(reject("indirect clone producer changed"));
        }
        Ok(self.nodes.iter().enumerate().filter_map(|(i, &inst)| {
            if blocked[i] || !matches!(inst.def, InstanceKind::Item(_)) {
                return None;
            }
            let data = inst.args.iter().all(|arg| {
                if let Some(t) = arg.as_type() {
                    shape(tcx, t).is_ok_and(|s| !s.handler && !s.erased && !s.state)
                } else {
                    arg.as_const().is_none_or(crate::live_patch::deps::val_const)
                }
            });
            data.then_some(inst)
        }).collect())
    }
}
