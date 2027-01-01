//! Stable crate-local edges used to prove that edits preserve dead-code reachability.
use super::*;
use rustc_hir as hir;
use rustc_hir::def::Res;
use rustc_hir::def_id::DefId;
use rustc_hir::intravisit::{self, Visitor};
use std::ops::ControlFlow::{self, Break, Continue};

pub(super) fn hash_visibility(
    tcx: TyCtxt<'_>,
    did: DefId,
    kind: DefKind,
    h: &mut blake3::Hasher,
) {
    // Only ask for visibility on definitions for which the resolver supplies it.
    if !matches!(kind,
        DefKind::Fn | DefKind::AssocFn | DefKind::Struct | DefKind::Enum | DefKind::Union
        | DefKind::Static { .. } | DefKind::Const { .. } | DefKind::AssocConst { .. }
        | DefKind::Trait | DefKind::TraitAlias | DefKind::TyAlias | DefKind::AssocTy
        | DefKind::Mod | DefKind::Use | DefKind::ExternCrate | DefKind::ForeignTy
        | DefKind::Macro(_) | DefKind::Variant | DefKind::Field | DefKind::Ctor(..)
    ) {
        return;
    }
    match tcx.visibility(did) {
        ty::Visibility::Public => update_tagged_str(h, b"VIS:", "pub"),
        ty::Visibility::Restricted(parent) => {
            let path = ty::print::with_no_trimmed_paths!(tcx.def_path_str(parent.to_def_id()));
            update_tagged_str(h, b"VIS:", &format!("res:{path}"));
        }
    }
}

// Keep inferred types separate from paths and methods that rustc follows from
// a live body. Likewise, constructing a field must never hide a lost read.
struct LocalRefs<'tcx> {
    tcx: TyCtxt<'tcx>,
    owner: LocalDefId,
    types: &'tcx ty::TypeckResults<'tcx>,
    edges: FxHashSet<(&'static str, LocalDefId)>,
    in_pattern: bool,
    ignored_variants: Vec<DefId>,
    writes: FxHashSet<hir::HirId>,
}

impl<'tcx> LocalRefs<'tcx> {
    fn insert(&mut self, role: &'static str, did: DefId) {
        if let Some(local) = did.as_local() && local != self.owner {
            self.edges.insert((role, local));
        }
    }

    fn resolution(&mut self, res: Res) -> ControlFlow<()> {
        let did = match res {
            Res::Def(_, did) | Res::SelfCtor(did) | Res::SelfTyParam { trait_: did }
            | Res::SelfTyAlias { alias_to: did, .. } => did,
            Res::Err => return Break(()),
            _ => return Continue(()),
        };
        let role = if self.in_pattern {
            "pattern"
        } else if self.ignored_variants.contains(&did) {
            "matched-variant"
        } else {
            "path"
        };
        self.insert(role, did);
        Continue(())
    }

    fn variant(&mut self, id: hir::HirId, path: &hir::QPath<'_>) -> Option<&'tcx ty::VariantDef> {
        let ty::Adt(adt, _) = *self.types.node_type_opt(id)?.kind() else { return None };
        self.insert("record", adt.did());
        if !adt.is_enum() {
            return Some(adt.non_enum_variant());
        }
        let did = self.types.qpath_res(path, id).opt_def_id()?;
        adt.variants().iter().find(|v| v.def_id == did || v.ctor_def_id() == Some(did))
    }

    fn field(&mut self, variant: &ty::VariantDef, id: hir::HirId, role: &'static str) -> ControlFlow<()> {
        let Some(index) = self.types.opt_field_index(id) else { return Break(()) };
        let Some(field) = variant.fields.get(index) else { return Break(()) };
        self.insert(role, field.did);
        Continue(())
    }

    fn tables(&mut self) -> ControlFlow<()> {
        for (_, result) in self.types.type_dependent_defs().items_in_stable_order() {
            let Ok((_, did)) = *result else { return Break(()) };
            self.insert("dependent", did);
        }
        let mut seen = FxHashSet::default();
        for (_, &ty) in self.types.node_types().items_in_stable_order() {
            if !seen.insert(ty) {
                continue;
            }
            for inner in ty.walk().filter_map(|arg| arg.as_type()) {
                match *inner.kind() {
                    ty::Adt(adt, _) => self.insert("type", adt.did()),
                    ty::FnDef(did, _) | ty::Foreign(did) => self.insert("type", did),
                    ty::Closure(mut did, _) | ty::Coroutine(mut did, _)
                    | ty::CoroutineClosure(mut did, _) | ty::CoroutineWitness(mut did, _)
                        if did.is_local() =>
                    {
                        while self.tcx.def_kind(did) == DefKind::Closure {
                            did = self.tcx.parent(did);
                        }
                        self.insert("closure-owner", did);
                    }
                    _ => {}
                }
            }
        }
        Continue(())
    }
}

impl<'tcx> Visitor<'tcx> for LocalRefs<'tcx> {
    type Result = ControlFlow<()>;

    fn visit_nested_body(&mut self, id: hir::BodyId) -> Self::Result {
        // Closures share the owner's typeck tables. Never query another root
        // (for example, a separately checked anonymous const) on a pruned run.
        let owner = self.tcx.hir_body_owner_def_id(id);
        if id.hir_id.owner != self.types.hir_owner
            || self.tcx.typeck_root_def_id(owner.to_def_id()) != self.owner.to_def_id()
        {
            return Break(());
        }
        let was_pattern = std::mem::take(&mut self.in_pattern);
        self.visit_body(self.tcx.hir_body(id))?;
        self.in_pattern = was_pattern;
        Continue(())
    }

    fn visit_qpath(&mut self, path: &'tcx hir::QPath<'tcx>, id: hir::HirId, _: rustc_span::Span) -> Self::Result {
        if id.owner != self.types.hir_owner {
            return Break(());
        }
        self.resolution(self.types.qpath_res(path, id))?;
        intravisit::walk_qpath(self, path, id)
    }

    fn visit_path(&mut self, path: &hir::Path<'tcx>, _: hir::HirId) -> Self::Result {
        self.resolution(path.res)?;
        intravisit::walk_path(self, path)
    }

    fn visit_trait_ref(&mut self, tr: &'tcx hir::TraitRef<'tcx>) -> Self::Result {
        if tr.trait_def_id().is_some_and(|d| d.is_local())
            && tr.path.segments.iter().any(|s| s.args.is_some_and(|a| !a.constraints.is_empty()))
        {
            // Associated constraints can add liveness edges beyond path resolution.
            return Break(());
        }
        intravisit::walk_trait_ref(self, tr)
    }

    fn visit_arm(&mut self, arm: &'tcx hir::Arm<'tcx>) -> Self::Result {
        let n = self.ignored_variants.len();
        self.ignored_variants.extend(arm.pat.necessary_variants());
        intravisit::walk_arm(self, arm)?;
        self.ignored_variants.truncate(n);
        Continue(())
    }

    fn visit_expr(&mut self, expr: &'tcx hir::Expr<'tcx>) -> Self::Result {
        let id = expr.hir_id;
        if id.owner != self.types.hir_owner {
            return Break(());
        }
        match expr.kind {
            hir::ExprKind::MethodCall(..) => {
                let Some(did) = self.types.type_dependent_def_id(id) else { return Break(()) };
                self.insert("method", did);
            }
            hir::ExprKind::Assign(mut lhs, ..) => {
                // Writes stop at a dereference. The pointer itself is read.
                while let hir::ExprKind::Field(base, _) = lhs.kind {
                    if self.types.expr_adjustments(lhs).iter()
                        .any(|a| matches!(a.kind, ty::adjustment::Adjust::Deref(_)))
                    {
                        break;
                    }
                    self.writes.insert(lhs.hir_id);
                    lhs = base;
                }
            }
            hir::ExprKind::Field(base, _) => {
                let Some(ty) = self.types.expr_ty_adjusted_opt(base) else { return Break(()) };
                match *ty.kind() {
                    ty::Adt(adt, _) if !adt.is_enum() => {
                        if self.types.opt_field_index(id).is_none() {
                            return Break(());
                        }
                        // Same-module field reads/writes cannot alter dead-code reachability
                        // of untouched sibling modules (`tables()` still records the field's type).
                        let same_mod = adt.did().as_local().is_some_and(|local| {
                            self.tcx.parent_module_from_def_id(local)
                                == self.tcx.parent_module_from_def_id(self.owner)
                        });
                        if !same_mod {
                            self.insert("projection", adt.did());
                            let role = if self.writes.contains(&id) { "write" } else { "read" };
                            self.field(adt.non_enum_variant(), id, role)?;
                        }
                    }
                    ty::Tuple(..) => {}
                    _ => return Break(()),
                }
            }
            hir::ExprKind::Struct(path, fields, _) => {
                let Some(variant) = self.variant(id, path) else { return Break(()) };
                for field in fields {
                    self.field(variant, field.hir_id, "construct")?;
                }
            }
            hir::ExprKind::OffsetOf(..) => {
                let Some(indices) = self.types.offset_of_data().get(id) else { return Break(()) };
                for &(ty, variant, field) in indices {
                    if let ty::Adt(adt, _) = *ty.kind() {
                        self.insert("offset", adt.variant(variant).fields[field].did);
                    }
                }
            }
            _ => {}
        }
        intravisit::walk_expr(self, expr)
    }

    fn visit_pat(&mut self, pat: &'tcx hir::Pat<'tcx>) -> Self::Result {
        if pat.hir_id.owner != self.types.hir_owner {
            return Break(());
        }
        let was_pattern = std::mem::replace(&mut self.in_pattern, true);
        match pat.kind {
            hir::PatKind::Struct(ref path, fields, _) => {
                let Some(variant) = self.variant(pat.hir_id, path) else { return Break(()) };
                for field in fields {
                    let role = if matches!(field.pat.kind, hir::PatKind::Wild) { "wild" } else { "bind" };
                    self.field(variant, field.hir_id, role)?;
                }
            }
            hir::PatKind::TupleStruct(ref path, pats, rest) => {
                let Some(variant) = self.variant(pat.hir_id, path) else { return Break(()) };
                let Some(skip) = variant.fields.len().checked_sub(pats.len()) else { return Break(()) };
                for (i, p) in pats.iter().enumerate() {
                    let index = if rest.as_opt_usize().is_some_and(|n| i >= n) { i + skip } else { i };
                    let role = if matches!(p.kind, hir::PatKind::Wild) { "wild" } else { "bind" };
                    self.insert(role, variant.fields.raw[index].did);
                }
            }
            _ => {}
        }
        intravisit::walk_pat(self, pat)?;
        self.in_pattern = was_pattern;
        Continue(())
    }

    fn visit_pat_expr(&mut self, expr: &'tcx hir::PatExpr<'tcx>) -> Self::Result {
        if matches!(expr.kind, hir::PatExprKind::Path(_)) {
            let Some(ty) = self.types.node_type_opt(expr.hir_id) else { return Break(()) };
            if let ty::Adt(adt, _) = *ty.kind() {
                self.insert("pattern-type", adt.did());
            }
        }
        intravisit::walk_pat_expr(self, expr)
    }
}

fn hash_body_local_refs<'tcx>(
    tcx: TyCtxt<'tcx>,
    local_def_id: LocalDefId,
    body: &'tcx hir::Body<'tcx>,
) -> Option<String> {
    if !tcx.has_typeck_results(local_def_id) {
        return None;
    }
    let types = tcx.typeck(local_def_id);
    if types.tainted_by_errors.is_some() || types.hir_owner.def_id != local_def_id {
        return None;
    }
    let mut refs = LocalRefs {
        tcx, owner: local_def_id, types, edges: FxHashSet::default(),
        in_pattern: false, ignored_variants: Vec::new(), writes: FxHashSet::default(),
    };
    if refs.tables().is_break() || refs.visit_body(body).is_break() {
        return None;
    }
    // Include explicit parameter/result paths too. Even a new uncalled helper
    // can seed dead-code traversal via allow(dead_code) and a local signature.
    if refs.visit_fn_decl(tcx.hir_node_by_def_id(local_def_id).fn_decl()?).is_break() {
        return None;
    }
    let mut keys = ty::print::with_no_trimmed_paths!({
        refs.edges.into_iter().map(|(role, id)| (role, canonical_item_key(tcx, id))).collect::<Vec<_>>()
    });
    keys.sort_unstable();
    let mut h = blake3::Hasher::new();
    for (role, key) in keys {
        update_tagged_str(&mut h, b"ROLE:", role);
        update_tagged_str(&mut h, b"DEF:", &key);
    }
    Some(h.finalize().to_hex().to_string())
}

fn digest(tcx: TyCtxt<'_>, id: LocalDefId) -> Option<String> {
    hash_body_local_refs(tcx, id, tcx.hir_maybe_body_owned_by(id)?)
}

// Called only for a full fingerprint after analysis.
pub(super) fn collect(
    tcx: TyCtxt<'_>,
    bodies: &BTreeMap<String, String>,
    defs: &FxHashMap<String, LocalDefId>,
) -> BTreeMap<String, String> {
    bodies.keys().filter_map(|key| {
        Some((key.clone(), digest(tcx, *defs.get(key)?)?))
    }).collect()
}

pub(super) fn verify(
    tcx: TyCtxt<'_>,
    baseline: &DeltaAbiFingerprint,
    id: LocalDefId,
    key: &str,
) -> Result<(), DeltaFallbackReason> {
    if let Some(expected) = baseline.body_local_refs.get(key)
        && digest(tcx, id).as_ref() == Some(expected)
    {
        return Ok(());
    }
    Err(DeltaFallbackReason::LocalRefsUnverified(key.into()))
}

pub(super) fn verify_new_leaf(
    tcx: TyCtxt<'_>,
    id: LocalDefId,
    key: &str,
) -> Result<(), DeltaFallbackReason> {
    // No baseline exists for new helpers. Only an isolated free function
    // with an empty edge set can safely take the zero-root shortcut.
    if let hir::Node::Item(item) = tcx.hir_node_by_def_id(id)
        && let hir::ItemKind::Fn { generics, .. } = item.kind
        && generics.params.is_empty() && generics.predicates.is_empty()
        && digest(tcx, id) == Some(blake3::hash(b"").to_hex().to_string())
    {
        return Ok(());
    }
    Err(DeltaFallbackReason::LocalRefsUnverified(key.into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delta_compile::tests::{scratch_dir, test_rustc_sysroot};
    use rustc_driver::{Callbacks, Compilation};
    use rustc_interface::interface;

    #[test]
    fn staging_errors_preserve_both_outputs() {
        let dir = scratch_dir("pair");
        let obj = dir.join("delta.o");
        let roots = dir.join("delta.roots");
        fs::write(&obj, b"old obj").unwrap();
        fs::write(&roots, b"old roots").unwrap();
        for fail in [b"new obj".as_slice(), b"new roots".as_slice()] {
            let err = save_delta_pair_with((&obj, b"new obj"), (&roots, b"new roots"), |f, bytes| {
                f.write_all(&bytes[..2])?;
                if bytes == fail {
                    return Err(std::io::Error::other("short write"));
                }
                f.write_all(&bytes[2..])
            }).unwrap_err();
            assert!(err.contains("short write"));
            assert_eq!(fs::read(&obj).unwrap(), b"old obj");
            assert_eq!(fs::read(&roots).unwrap(), b"old roots");
            assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
        }
        let blocked = dir.join("directory");
        fs::create_dir(&blocked).unwrap();
        let save = |a: &Path, b: &Path| {
            save_delta_pair_with((a, b"new obj"), (b, b"new roots"), |f, bytes| f.write_all(bytes))
        };
        assert!(save(&blocked, &roots).is_err());
        assert!(blocked.is_dir());
        assert_eq!(fs::read(&roots).unwrap(), b"old roots");
        assert!(save(&obj, &blocked).is_err());
        assert!(!obj.exists());
        save(&obj, &roots).unwrap();
        assert_eq!(fs::read(&obj).unwrap(), b"new obj");
        assert_eq!(fs::read(&roots).unwrap(), b"new roots");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 3);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn visibility_alone_invalidates_the_abi_and_zero_root_delta() {
        struct Probe {
            source: PathBuf,
            base: Option<DeltaAbiFingerprint>,
            checked: usize,
        }
        impl Callbacks for Probe {
            fn after_analysis<'tcx>(&mut self, _: &interface::Compiler, tcx: TyCtxt<'tcx>) -> Compilation {
                let fp = compute_crate_abi_fingerprint(tcx);
                if let Some(base) = &self.base {
                    assert_eq!(base.body_hashes, fp.body_hashes);
                    assert!(verify_abi_fingerprint(base, &fp).is_err());
                    let changed = canonicalize_changed_set(std::slice::from_ref(&self.source));
                    assert!(matches!(
                        collect_changed_file_delta(tcx, base, &changed, true, None, None),
                        Err(DeltaFallbackReason::SignatureChanged(_) | DeltaFallbackReason::LayoutChanged(_))
                    ));
                    self.checked += 1;
                } else {
                    self.base = Some(fp);
                }
                Compilation::Stop
            }
        }
        let dir = scratch_dir("visibility");
        let source = dir.join("lib.rs");
        let args = vec![
            "rustc".into(), "--crate-type=lib".into(), "--crate-name=vis".into(),
            "--edition=2024".into(), "--sysroot".into(), test_rustc_sysroot(),
            source.to_str().unwrap().into(), "-o".into(), dir.join("lib.rlib").to_str().unwrap().into(),
        ];
        let mut probe = Probe { source, base: None, checked: 0 };
        let src = "#![allow(dead_code)] pub fn f() -> i32 { 1 } pub struct S { pub x: i32 }";
        for text in [src.into(), src.replace("pub fn", "pub(crate) fn"), src.replace("pub x", "x")] {
            fs::write(&probe.source, text).unwrap();
            let status = rustc_driver::catch_with_exit_code(|| {
                crate::rustc_compat::run_rustc_driver_with_callbacks(&args, &mut probe);
            });
            assert_eq!(status, std::process::ExitCode::SUCCESS);
        }
        assert_eq!(probe.checked, 2);
        fs::remove_dir_all(dir).unwrap();
    }
}
