//! A complete set of independent entry edits needs no application definitions.
//! Keep this proof deliberately small. Every path in either body must be a
//! parameter or an explicit registry import. Never infer a dependency from
//! the spelling of an argument, method, or field elsewhere in the workspace.
use super::{
    Files, Layout, Names, Patch, Slot, Source, append_guest, bindings::References, enclosed::name,
    identifiers, rust, tokens,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
    path::{Path, PathBuf},
};
use syn::{
    Block, Expr, FnArg, Item, ItemFn, Lit, Pat, Stmt, UseTree, punctuated::Punctuated,
    spanned::Spanned,
};

#[derive(Default)]
pub(super) struct Imports {
    root: PathBuf,
    pub(super) registry: Names,
    pub(super) macros: BTreeMap<String, PathBuf>,
}

impl Layout {
    pub(in super::super) fn imports(
        &mut self,
        unit: usize,
        root: &Path,
        flags: &[String],
        macros: &BTreeMap<String, PathBuf>,
    ) {
        // Recipes only emit --extern for an exact rlib from the private
        // registry inventory, using this unit's real Cargo alias.
        let registry = flags
            .windows(2)
            .filter(|p| p[0] == "--extern")
            .filter_map(|p| p[1].split_once('=').map(|(name, _)| name.to_owned()))
            .collect();
        self.imports.insert(
            unit,
            Imports {
                root: root.to_owned(),
                registry,
                macros: macros.clone(),
            },
        );
    }

    pub(super) fn leaves(
        &self,
        base: &Files,
        next: &Files,
        sources: &BTreeMap<&PathBuf, Source>,
        changed: &BTreeSet<usize>,
        key: &str,
    ) -> io::Result<Option<Patch>> {
        let mut patch = Patch::default();
        for (&path, src) in sources {
            let original = &self.originals[path];
            let unit = original.unit;
            let Some(imports) = self.imports.get(&unit) else {
                return Ok(None);
            };
            let before = rust(base, path)?;
            let after = rust(next, path)?;
            let file = syn::parse_str::<syn::File>(&after).map_err(io::Error::other)?;
            let Some(scope) = Scope::inspect(&file) else {
                return Ok(None);
            };
            let mut references = References::default();
            for (full, slot) in &src.slots {
                if !changed.contains(&slot.id) {
                    continue;
                }
                if original.record_entries.contains(full) {
                    return Ok(None);
                }
                // Only file-level declarations. An inline module has its
                // own lexical imports and cannot use this file's scope.
                let Some(f) = scope.functions.get(&slot.body.start) else {
                    return Ok(None);
                };
                let body = &before[original.slots[full].body.clone()];
                let Some(proof) = Proof::inspect(f, body) else {
                    return Ok(None);
                };
                let allowed = patch.registry_only.entry(unit).or_default();
                let Some(mut code) = scope.resolve(imports, &proof, f, &after, allowed)? else {
                    return Ok(None);
                };
                export(&mut code, slot, key, f, &after, &mut references)?;
                if !patch.files.contains_key(&imports.root) {
                    patch.files.insert(imports.root.clone(), Vec::new());
                }
                patch
                    .files
                    .edit(&imports.root)?
                    .extend_from_slice(code.as_bytes());
                patch.groups.entry(unit).or_default().push(slot.id);
            }
            self.verify_bindings(next, path, "", &references)?;
        }
        Ok(Some(patch))
    }
}

fn export(
    code: &mut String,
    slot: &Slot,
    key: &str,
    f: &ItemFn,
    text: &str,
    refs: &mut References,
) -> io::Result<()> {
    let name = f.sig.ident.to_string();
    // A module per slot preserves same-named functions from different files.
    // Drop the old visibility path (e.g. pub(in crate::nested)).
    let start = f.sig.fn_token.span.byte_range().start;
    let declaration = text
        .get(start..slot.body.end)
        .ok_or_else(|| io::Error::other("invalid native function span"))?;
    append_guest(code, &name, declaration, refs)?;
    code.push_str(&slot.bridge.export(key, slot.id, &name));
    *code = format!("mod __wz_leaf_{} {{\n{code}\n}}\n", slot.id);
    Ok(())
}

#[derive(Default)]
struct Proof {
    args: Names,
    str_args: Names,
    receivers: Names,
}

impl Proof {
    fn inspect(f: &ItemFn, before: &str) -> Option<Self> {
        if f.sig.asyncness.is_some() {
            return None;
        }
        let mut proof = Self::default();
        for arg in &f.sig.inputs {
            let FnArg::Typed(t) = arg else { return None };
            let Pat::Ident(p) = &*t.pat else { return None };
            proof.args.insert(name(&p.ident));
            if let syn::Type::Reference(r) = &*t.ty
                && r.mutability.is_none()
                && matches!(&*r.elem, syn::Type::Path(p) if p.qself.is_none() && p.path.is_ident("str"))
            {
                proof.str_args.insert(name(&p.ident));
            }
        }
        let old = syn::parse_str::<Block>(before).ok()?;
        for block in [&old, &*f.block] {
            let [Stmt::Expr(e, None)] = block.stmts.as_slice() else {
                return None;
            };
            if !proof.expr(e) {
                return None;
            }
        }
        Some(proof)
    }

    fn expr(&mut self, e: &Expr) -> bool {
        match e {
            Expr::Lit(l) => l.attrs.is_empty(),
            Expr::Paren(p) => p.attrs.is_empty() && self.expr(&p.expr),
            Expr::Binary(b) => b.attrs.is_empty() && self.expr(&b.left) && self.expr(&b.right),
            Expr::Unary(u) => u.attrs.is_empty() && self.expr(&u.expr),
            Expr::Reference(r) => {
                r.attrs.is_empty() && r.mutability.is_none() && self.expr(&r.expr)
            }
            Expr::Path(p) => {
                p.attrs.is_empty()
                    && p.qself.is_none()
                    && p.path
                        .get_ident()
                        .is_some_and(|id| self.args.contains(&name(id)))
            }
            // Only inherent methods with an exact &str receiver. Autoderef
            // (e.g. from String), chains and extension traits can depend on
            // imports. Scope::resolve also rejects a shadowed str type.
            Expr::MethodCall(c) => {
                let Expr::Path(p) = &*c.receiver else {
                    return false;
                };
                c.attrs.is_empty()
                    && c.turbofish.is_none()
                    && c.args.is_empty()
                    && p.attrs.is_empty()
                    && p.qself.is_none()
                    && p.path
                        .get_ident()
                        .is_some_and(|id| self.str_args.contains(&name(id)))
                    && matches!(
                        name(&c.method).as_str(),
                        "trim"
                            | "trim_start"
                            | "trim_end"
                            | "len"
                            | "is_empty"
                            | "as_bytes"
                            | "is_ascii"
                            | "to_ascii_uppercase"
                            | "to_ascii_lowercase"
                            | "to_uppercase"
                            | "to_lowercase"
                    )
            }
            Expr::Call(c) if c.attrs.is_empty() => {
                let Expr::Path(p) = &*c.func else {
                    return false;
                };
                if p.qself.is_some()
                    || !p.attrs.is_empty()
                    || p.path.leading_colon.is_some()
                    || p.path.segments.len() != 2
                    || p.path.segments.iter().any(|s| !s.arguments.is_none())
                {
                    return false;
                }
                self.receivers.insert(name(&p.path.segments[0].ident));
                c.args.iter().all(|arg| self.expr(arg))
            }
            Expr::Macro(m) if m.attrs.is_empty() && m.mac.path.is_ident("format") => {
                let Ok(args) = m
                    .mac
                    .parse_body_with(Punctuated::<Expr, syn::Token![,]>::parse_terminated)
                else {
                    return false;
                };
                let Some(Expr::Lit(l)) = args.first() else {
                    return false;
                };
                let Lit::Str(s) = &l.lit else { return false };
                // Rust can capture a name from inside a literal, including
                // named width/precision arguments. Accept positional uses.
                let fmt = s.value();
                l.attrs.is_empty()
                    && !fmt.contains('$')
                    && fmt.split('{').skip(1).all(|part| {
                        part.starts_with([':', '}'])
                            || part.starts_with(|c: char| c.is_ascii_digit())
                    })
                    && args.iter().skip(1).all(|e| self.expr(e))
            }
            _ => false,
        }
    }
}

// Syntax in a different file cannot supply a path binding here. Index the
// local namespace once, including inactive declarations that may shadow an
// extern alias. Leave glob imports and possible generated bindings to the
// original, whole-application recognizer.
#[derive(Default)]
struct Scope<'a> {
    functions: BTreeMap<usize, &'a ItemFn>,
    names: Names,
    bindings: BTreeMap<String, String>,
    uses: Vec<(String, &'a syn::ItemUse)>,
}

impl<'a> Scope<'a> {
    fn inspect(file: &'a syn::File) -> Option<Self> {
        let mut scope = Self::default();
        for item in &file.items {
            let id = match item {
                Item::Use(u) => {
                    let UseTree::Path(p) = &u.tree else {
                        return None;
                    };
                    let root = name(&p.ident);
                    let mut bound = Vec::new();
                    bindings_of(&p.tree, &root, &mut bound)?;
                    for id in bound {
                        if !scope.names.insert(id.clone()) {
                            return None;
                        }
                        scope.bindings.insert(id, root.clone());
                    }
                    scope.uses.push((root, u));
                    continue;
                }
                Item::Struct(s) => &s.ident,
                Item::Enum(s) => &s.ident,
                Item::Union(s) => &s.ident,
                Item::Const(s) => &s.ident,
                Item::Static(s) => &s.ident,
                Item::Type(s) => &s.ident,
                Item::Mod(s) => &s.ident,
                Item::Fn(s) => {
                    scope
                        .functions
                        .insert(s.block.brace_token.span.open().byte_range().start, s);
                    &s.sig.ident
                }
                Item::ExternCrate(c) => c.rename.as_ref().map_or(&c.ident, |(_, id)| id),
                Item::Macro(s) if s.ident.is_some() => continue,
                Item::Impl(_) => continue,
                _ => return None,
            };
            if !scope.names.insert(name(id)) {
                return None;
            }
        }

        Some(scope)
    }

    fn resolve(
        &self,
        imports: &Imports,
        proof: &Proof,
        f: &ItemFn,
        text: &str,
        allowed: &mut Names,
    ) -> io::Result<Option<String>> {
        let slice = |s: std::ops::Range<usize>| {
            text.get(s)
                .ok_or_else(|| io::Error::other("invalid native import or signature"))
        };
        let mut signature = Names::new();
        for arg in &f.sig.inputs {
            let FnArg::Typed(t) = arg else {
                return Ok(None);
            };
            identifiers(tokens(slice(t.ty.span().byte_range())?)?, &mut signature);
        }
        identifiers(
            tokens(slice(f.sig.output.span().byte_range())?)?,
            &mut signature,
        );
        if !signature.is_disjoint(&self.names) {
            return Ok(None);
        }
        let mut selected = Names::new();
        for ty in &proof.receivers {
            let Some(root) = self.bindings.get(ty) else {
                return Ok(None);
            };
            if !imports.registry.contains(root) {
                return Ok(None);
            }
            if self.names.contains(root) {
                return Err(io::Error::other(format!(
                    "registry name {root} is shadowed"
                )));
            }
            selected.insert(root.clone());
        }
        // A trait providing an associated function need not appear in its
        // spelling. Keep direct imports from the same proven registry root.
        let mut code = String::new();
        for (root, u) in &self.uses {
            if selected.contains(root) {
                if !u.attrs.is_empty() {
                    return Ok(None);
                }
                code.push_str("use ::");
                code.push_str(slice(u.tree.span().byte_range())?);
                code.push_str(";\n");
            }
        }
        allowed.extend(selected);
        Ok(Some(code))
    }
}

pub(super) fn bindings_of(tree: &UseTree, parent: &str, names: &mut Vec<String>) -> Option<()> {
    match tree {
        UseTree::Name(n) if n.ident == "self" => names.push(parent.to_owned()),
        UseTree::Name(n) => names.push(name(&n.ident)),
        UseTree::Rename(r) => names.push(name(&r.rename)),
        UseTree::Path(p) => bindings_of(&p.tree, &name(&p.ident), names)?,
        UseTree::Group(g) => {
            let mut explicit = true;
            for tree in &g.items {
                explicit &= bindings_of(tree, parent, names).is_some();
            }
            explicit.then_some(())?;
        }
        UseTree::Glob(_) => return None,
    }
    Some(())
}
