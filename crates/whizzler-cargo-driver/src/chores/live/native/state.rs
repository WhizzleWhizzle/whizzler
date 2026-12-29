//! A single private, exclusively managed record in the binary. Discover
//! the same declarations and all their users in both source snapshots.
//! Only the field width is removed from the normal outline comparison.

use super::{Bridge, Names, Slots, enclosed, identifiers, tokens};
use proc_macro2::{TokenStream, TokenTree};
use std::{collections::BTreeMap, ops::Range};
use syn::{Expr, Item, Lit, Pat, Stmt, UseTree, spanned::Spanned};

#[cfg(test)]
#[path = "state/tests.rs"]
mod tests;

pub(super) struct Record {
    pub width: Range<usize>,
    pub wide: bool,
    variable: String,
    field: String,
    ty: String,
    entries: BTreeMap<String, Operation>,
}

struct Operation {
    guard: String,
    update: String,
    output: String,
}

fn same(text: &str, expected: &str) -> bool {
    let (Ok(a), Ok(b)) = (tokens(text), tokens(expected)) else {
        return false;
    };
    a.to_string() == b.to_string()
}

fn integer(expr: &Expr) -> Option<&syn::LitInt> {
    let Expr::Lit(literal) = expr else {
        return None;
    };
    let Lit::Int(n) = &literal.lit else {
        return None;
    };
    Some(n)
}

fn plain_import(tree: &UseTree) -> bool {
    match tree {
        UseTree::Path(p) => plain_import(&p.tree),
        UseTree::Group(g) => g.items.iter().all(plain_import),
        UseTree::Name(_) => true,
        _ => false,
    }
}

// The proof must cover all readers, including generated callers. Restrict
// imports and macro resolution as well as use of the record's identifiers.
// A format string can also capture an identifier absent from the token tree.
fn transparent(stream: TokenStream, capture: &str) -> bool {
    let mut tokens = stream.into_iter().peekable();
    let mut colon = false;
    while let Some(token) = tokens.next() {
        match &token {
            TokenTree::Ident(id) => {
                let name = enclosed::name(id);
                if !name.is_ascii()
                    || name.starts_with("__wz")
                    || matches!(
                        name.as_str(),
                        "mod" | "extern" | "unsafe" | "use" | "type" | "wz_native_gate"
                    )
                    || (colon
                        && matches!(tokens.peek(), Some(TokenTree::Punct(p)) if p.as_char() == '!'))
                {
                    return false;
                }
            }
            TokenTree::Punct(p) if p.as_char() == '#' => return false,
            TokenTree::Literal(l) => {
                let s = l.to_string();
                if s.contains(capture) || s.contains("\\u{") || s.contains("\\x") {
                    return false;
                }
            }
            TokenTree::Group(g) if !transparent(g.stream(), capture) => return false,
            _ => (),
        }
        colon = matches!(token, TokenTree::Punct(p) if p.as_char() == ':');
    }
    true
}

impl Record {
    pub fn inspect(text: &str, file: &syn::File, slots: &Slots) -> Option<Self> {
        if !text.contains("Mutex") || !file.attrs.is_empty() {
            return None;
        }
        let mut candidates = file.items.iter().filter_map(|item| {
            let Item::Static(s) = item else { return None };
            let Expr::Call(init) = &*s.expr else { return None };
            let Expr::Struct(literal) = init.args.first()? else { return None };
            let ty = literal.path.get_ident()?.to_string();
            let first = literal.fields.first()?;
            let syn::Member::Named(field) = &first.member else { return None };
            let n = integer(&first.expr)?;
            n.base10_parse::<u32>().ok()?;
            let variable = s.ident.to_string();
            let expected = format!(
                "static {variable}: std::sync::Mutex<{ty}> = std::sync::Mutex::new({ty} {{ {field}: {n} }});"
            );
            let actual = text.get(s.span().byte_range())?;
            same(actual, &expected).then_some((s, variable, ty, field.to_string()))
        });
        let (declaration, variable, ty, field) = candidates.next()?;
        if candidates.next().is_some() || variable.starts_with("r#") || ty.starts_with("r#") {
            return None;
        }
        let Item::Struct(definition) = file
            .items
            .iter()
            .find(|i| matches!(i, Item::Struct(s) if s.ident == ty))?
        else {
            return None;
        };
        let width = definition.fields.iter().next()?.ty.span().byte_range();
        let scalar = text.get(width.clone())?;
        if !matches!(scalar, "u32" | "u64") {
            return None;
        }
        let decl = text.get(definition.span().byte_range())?;
        if !["", ","]
            .iter()
            .any(|comma| same(decl, &format!("struct {ty} {{ {field}: {scalar}{comma} }}")))
        {
            return None;
        }
        let mut record = Self {
            width,
            wide: scalar == "u64",
            variable,
            field,
            ty,
            entries: BTreeMap::new(),
        };
        let capture = format!("{{{}", record.variable);
        for item in &file.items {
            match item {
                Item::Use(u)
                    if matches!(&u.tree, UseTree::Path(p) if p.ident == "std" && plain_import(&p.tree))
                        && u.attrs.is_empty() =>
                {
                    continue;
                }
                Item::Struct(s) if std::ptr::eq(s, definition) => continue,
                Item::Static(s) if std::ptr::eq(s, declaration) => continue,
                Item::Fn(_) | Item::Static(_) => (),
                _ => return None,
            }
            let stream = tokens(text.get(item.span().byte_range())?).ok()?;
            if !transparent(stream.clone(), &capture) || enclosed::opaque(stream.clone()) {
                return None;
            }
            let mut names = Names::new();
            identifiers(stream, &mut names);
            if names.contains(&record.ty) {
                return None;
            }
            if names.contains(&record.variable) {
                let Item::Fn(f) = item else { return None };
                let name = f.sig.ident.to_string();
                if !slots.contains_key(&name)
                    || !same(
                        text.get(f.sig.span().byte_range())?,
                        &format!("fn {name}() -> u64"),
                    )
                    || !matches!(f.vis, syn::Visibility::Inherited)
                {
                    return None;
                }
                let op = record.operation(text, &f.block)?;
                record.entries.insert(name, op);
            }
        }
        (!record.entries.is_empty()).then_some(record)
    }

    fn operation(&self, text: &str, block: &syn::Block) -> Option<Operation> {
        let lock = format!("{}.lock().unwrap()", self.variable);
        let field = &self.field;
        let (guard, update, tail, receiver) = match block.stmts.as_slice() {
            [Stmt::Expr(tail, None)] => ("__wz_guard".into(), String::new(), tail, lock),
            [Stmt::Local(local), ops @ .., Stmt::Expr(tail, None)] => {
                let Pat::Ident(pat) = &local.pat else {
                    return None;
                };
                let guard = pat.ident.to_string();
                let mutable = if pat.mutability.is_some() { "mut" } else { "" };
                if !same(
                    text.get(local.span().byte_range())?,
                    &format!("let {mutable} {guard} = {lock};"),
                ) {
                    return None;
                }
                let update = match ops {
                    [] => String::new(),
                    [stmt @ Stmt::Expr(expr, Some(_))] => {
                        let (op, rhs) = match expr {
                            Expr::Binary(b) if matches!(b.op, syn::BinOp::AddAssign(_)) => {
                                ("+=", &b.right)
                            }
                            Expr::Assign(a) => ("=", &a.right),
                            _ => return None,
                        };
                        let n = integer(rhs)?;
                        let amount = n.base10_parse::<u64>().ok()?;
                        if !self.wide {
                            u32::try_from(amount).ok()?;
                        }
                        let actual = text.get(stmt.span().byte_range())?;
                        if !same(actual, &format!("{guard}.{field} {op} {n};")) {
                            return None;
                        }
                        actual.to_owned()
                    }
                    _ => return None,
                };
                (guard.clone(), update, tail, guard)
            }
            _ => return None,
        };
        let tail = text.get(tail.span().byte_range())?;
        let output = if same(tail, &format!("{receiver}.{field} as u64")) {
            format!("{guard}.{field} as u64")
        } else if same(tail, &format!("u64::from({receiver}.{field})")) {
            format!("u64::from({guard}.{field})")
        } else {
            return None;
        };
        Some(Operation {
            guard,
            update,
            output,
        })
    }

    pub fn names(&self) -> Names {
        self.entries.keys().cloned().collect()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn root(&self) -> String {
        format!("{}.{}", self.variable, self.field)
    }

    pub fn registration(&self, slots: &Slots, converter: Option<&str>) -> String {
        let ids: Vec<_> = self.entries.keys().map(|n| slots[n].id).collect();
        let args = format!(
            "&self::{}, |__wz_s| &mut __wz_s.{}, &{ids:?}",
            self.variable, self.field
        );
        match converter {
            None => format!("::wz_native_gate::migration::register({args});"),
            Some(code) => format!(
                "{code} ::wz_native_gate::migration::register_with({args}, __wz_convert::forward, __wz_convert::reverse);"
            ),
        }
    }

    pub fn host(id: usize) -> String {
        format!(
            r#"
            let __wz_guard = ::wz_native_gate::enter();
            if let ::std::option::Option::Some(__wz_entry) = ::wz_native_gate::lookup({id}) {{
                return ::wz_native_gate::migration::access(__wz_entry);
            }}
            "#
        )
    }

    // The guest receives a value copy for this call only. Its only entry
    // point has a generated name. An edited guest caller of the user-facing
    // accessor must be rejected, since it would bypass the host's mutex.
    pub fn export(&self, key: &str, id: usize, name: &str) -> String {
        let Operation {
            guard,
            update,
            output,
        } = &self.entries[name];
        let ty = &self.ty;
        let field = &self.field;
        let scalar = if self.wide { "u64" } else { "u32" };
        let helper = format!("__wz_access_{id}");
        let mut body = format!(
            r#"fn {helper}(__wz_input: u64) -> (u64,u64) {{
                struct {ty} {{ {field}: {scalar} }}
                let mut {guard} = {ty} {{
                    {field}: <{scalar} as ::std::convert::TryFrom<u64>>::try_from(__wz_input).unwrap()
                }};
                {update}
                (u64::from({guard}.{field}), {output})
            }}"#
        );
        let signature = syn::parse_str("fn edit(input: u64) -> (u64, u64) {}").unwrap();
        let bridge = Bridge::inspect(&signature).unwrap();
        body.push_str(&bridge.export(key, id, &helper));
        body
    }
}
