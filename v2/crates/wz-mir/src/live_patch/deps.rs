//! Base-image code-symbol routing for widened live patches.
pub(super) use super::base_symbols::BaseCodeSymbols;
use rustc_hash::{FxHashMap as Map, FxHashSet as Set};
use rustc_hir::def::DefKind;
use rustc_middle::ty::{self, Instance, InstanceKind, TyCtxt};

// Stable crate IDs alone survive edits. Bind them to rustc's strict version
// hashes in the executable sidecar, independent of crate loading order.
pub(crate) const GRAPH: &str = "!live-external-graph-v1";
pub(crate) fn graph(tcx: TyCtxt<'_>) -> Vec<String> {
    let mut ids: Vec<_> = tcx.crates(()).iter().map(|&c| {
        format!("{:016x}:{}", tcx.stable_crate_id(c), tcx.crate_hash(c))
    }).collect();
    ids.sort_unstable();
    ids
}
pub(super) struct GroupDepSelector<'a, 'tcx> {
    tcx: TyCtxt<'tcx>,
    base: Option<&'a BaseCodeSymbols<'a>>,
    pinned: bool,
    independent: Option<&'a std::collections::HashSet<Instance<'tcx>>>,
    syms: Set<String>,
    cache: Map<Instance<'tcx>, bool>,
}
impl<'a, 'tcx> GroupDepSelector<'a, 'tcx> {
    pub(super) fn new(
        tcx: TyCtxt<'tcx>,
        roots: &[Instance<'tcx>],
        private: &[Instance<'tcx>],
        base: Option<&'a BaseCodeSymbols<'a>>,
    ) -> Self {
        let syms = roots
            .iter()
            .chain(private)
            .map(|&i| tcx.symbol_name(i).name.to_owned())
            .collect();
        Self {
            tcx,
            base,
            pinned: false,
            independent: None,
            syms,
            cache: Map::default(),
        }
    }
    pub(super) fn with_graph(
        mut self,
        saved: Option<&[String]>,
        independent: Option<&'a std::collections::HashSet<Instance<'tcx>>>,
    ) -> Self {
        self.pinned = saved.is_some_and(|ids| !ids.is_empty() && ids == graph(self.tcx).as_slice());
        self.independent = independent;
        self
    }
    pub(super) fn can_route_to_base(&mut self, inst: Instance<'tcx>) -> bool {
        if let Some(&ok) = self.cache.get(&inst) {
            return ok;
        }
        let ok = self.allow(inst);
        self.cache.insert(inst, ok);
        ok
    }
    fn allow(&self, inst: Instance<'tcx>) -> bool {
        if self.pinned
            && let Some(base) = self.base
            && let InstanceKind::Shim(ty::ShimKind::DropGlue(_, Some(t))) = inst.def
            && matches!(t.kind(), ty::Adt(..))
            && stable_tys(self.tcx, Vec::new(), vec![t], true)
        {
            // Only the exact glue for a closed dependency type. Local data,
            // closures and coroutine frames keep generation-private glue.
            let sym = self.tcx.symbol_name(inst).name;
            return !self.syms.contains(sym) && base.contains_unique(sym);
        }
        let (Some(base), InstanceKind::Item(id)) = (self.base, inst.def) else {
            return false;
        };
        let (tcx, dk) = (self.tcx, self.tcx.def_kind(id));
        if id.is_local() || tcx.is_foreign_item(id) {
            return false;
        }
        if self.pinned && self.independent.is_some_and(|set| set.contains(&inst))
            && matches!(dk, DefKind::Fn | DefKind::AssocFn | DefKind::Closure)
        {
            let sym = tcx.symbol_name(inst).name;
            let attrs = tcx.codegen_fn_attrs(id);
            if attrs.symbol_name.is_none() && attrs.linkage.is_none()
                && attrs.link_section.is_none() && (sym.starts_with("_R") || sym.starts_with("_ZN"))
                && !self.syms.contains(sym) && base.contains_unique(sym)
            {
                return true;
            }
        }
        if tcx.coroutine_kind(id).is_some() || !super::bundled_runtime(tcx, id) {
            return false;
        }
        match dk {
            DefKind::Fn => {
                if !stable_args(tcx, inst) {
                    return false;
                }
            }
            DefKind::AssocFn => {
                if tcx.trait_item_of(id).is_some_and(|it| {
                    let l = tcx.lang_items();
                    Some(it) == l.future_poll_fn() || Some(tcx.parent(it)) == l.drop_trait()
                }) || !stable_args(tcx, inst)
                {
                    return false;
                }
            }
            DefKind::Closure => {
                if !stable_const_closure(tcx, id, inst) {
                    return false;
                }
            }
            _ => return false,
        }
        let sym = tcx.symbol_name(inst).name;
        !sym.is_empty()
            && !sym.starts_with('\x01')
            && !self.syms.contains(sym)
            && base.contains_symbol(sym)
    }
}


pub(super) fn val_const(c: ty::Const<'_>) -> bool {
    #[cfg(wz_rustc_1_101_plus)]
    {
        c.try_to_value().is_some()
    }
    #[cfg(not(wz_rustc_1_101_plus))]
    {
        matches!(c.kind(), ty::ConstKind::Value(_))
    }
}
fn const_or_static_owner(tcx: TyCtxt<'_>, id: rustc_hir::def_id::DefId) -> bool {
    let mut cur = id;
    while let Some(parent) = tcx.opt_parent(cur) {
        match tcx.def_kind(parent) {
            DefKind::AnonConst => cur = parent,
            DefKind::Const | DefKind::AssocConst | DefKind::Static { .. } => {
                return !parent.is_local() && super::bundled_runtime(tcx, parent);
            }
            _ => return false,
        }
    }
    false
}
// thread_local! can put a noncapturing accessor inside a runtime constant.
// Reuse its existing code only when the entire closure ABI is independent
// of this generation. Copying the accessor would duplicate its TLS references.
fn stable_const_closure<'tcx>(
    tcx: TyCtxt<'tcx>,
    id: rustc_hir::def_id::DefId,
    inst: Instance<'tcx>,
) -> bool {
    if !const_or_static_owner(tcx, id) {
        return false;
    }
    let env = ty::TypingEnv::fully_monomorphized();
    let Ok(abi) = tcx.fn_abi_of_instance(env.as_query_input((inst, ty::List::empty()))) else {
        return false;
    };
    let Some(first) = abi.args.first() else {
        return false;
    };
    let env_ty = match *first.layout.ty.kind() {
        ty::Ref(_, inner, _) => inner,
        _ => first.layout.ty,
    };
    let ty::Closure(cid, cargs) = *env_ty.kind() else {
        return false;
    };
    if cid != id || env_ty.needs_drop(tcx, env) {
        return false;
    }
    let Ok(layout) = tcx.layout_of(env.as_query_input(env_ty)) else {
        return false;
    };
    if !layout.is_zst() || crate::rustc_compat::layout_align(layout.align).bytes() != 1 {
        return false;
    }
    let ca = cargs.as_closure();
    if !matches!(*ca.tupled_upvars_ty().kind(), ty::Tuple(ts) if ts.is_empty()) {
        return false;
    }
    let mut st = Vec::new();
    for a in ca.parent_args().iter() {
        if let Some(t) = a.as_type() {
            st.push(t);
        } else if let Some(c) = a.as_const()
            && !val_const(c)
        {
            return false;
        }
    }
    for arg in abi.args.iter().skip(1) {
        st.push(arg.layout.ty);
    }
    st.push(abi.ret.layout.ty);
    stable_tys(tcx, Vec::new(), st, false)
}
fn stable_args<'tcx>(tcx: TyCtxt<'tcx>, inst: Instance<'tcx>) -> bool {
    stable_tys(tcx, vec![inst.args], Vec::new(), false)
}
fn stable_tys<'tcx>(
    tcx: TyCtxt<'tcx>,
    mut ls: Vec<ty::GenericArgs<'tcx>>,
    mut st: Vec<ty::Ty<'tcx>>,
    pinned: bool,
) -> bool {
    let mut seen = Set::default();
    loop {
        while let Some(args) = ls.pop() {
            for a in args.iter() {
                if let Some(t) = a.as_type() {
                    st.push(t);
                } else if let Some(c) = a.as_const()
                    && !val_const(c)
                {
                    return false;
                }
            }
        }
        let Some(t) = st.pop() else { return true };
        if !seen.insert(t) {
            continue;
        }
        if seen.len() > 256 {
            return false;
        }
        match *t.kind() {
            ty::Bool | ty::Char | ty::Int(_) | ty::Uint(_) | ty::Float(_) | ty::Str | ty::Never => {
            }
            ty::Ref(_, u, _) | ty::RawPtr(u, _) | ty::Slice(u) => st.push(u),
            ty::Array(u, n) if val_const(n) => st.push(u),
            ty::Tuple(ts) => st.extend(ts.iter()),
            ty::Adt(d, a) if !d.did().is_local() && (pinned || super::bundled_runtime(tcx, d.did())) => {
                ls.push(a)
            }
            _ => return false,
        }
    }
}
