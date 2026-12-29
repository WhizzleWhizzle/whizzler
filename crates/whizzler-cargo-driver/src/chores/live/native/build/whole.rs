//! Keep the input loop and resource owners in the original binary. Rebuild
//! a trusted line renderer or a compiler-checked synchronous action and
//! its local dependencies in a single image.

mod analysis;
mod listener;
mod tools;
use super::{Commands, Files, Patch, ToolchainPick, Unit, array};
use proc_macro2::{TokenStream, TokenTree};
use serde_json::Value;
use std::process::Command;
use std::{
    collections::BTreeSet,
    io,
    ops::Range,
    path::{Path, PathBuf},
};
use syn::{Expr, Item, Pat, Stmt, Type, spanned::Spanned};
use toml_edit::DocumentMut;

pub(super) struct Whole {
    boundary: Option<analysis::Boundary>,
    tools: Option<tools::Tools>,
    frozen_dependencies: bool,
    owner: String,
    sources: BTreeSet<PathBuf>,
}

impl Whole {
    pub(super) fn prepare(
        files: &Files,
        host: &mut Files,
        units: &[Unit],
        metadata: &Value,
        tc: &ToolchainPick,
        commands: &Commands<'_>,
        check: &mut Command,
    ) -> io::Result<Self> {
        let tools = tools::Tools::select(metadata, units, &commands.root.join("check"))?;
        let root = &units[0].root;
        // Libraries containing runtime, window or file state can stay
        // entirely in the host. In that case freeze their sources and
        // generator inputs. The compiler must prove that the selected
        // action has no calls into those libraries.
        let (sources, file, frozen_dependencies) = match program(files, units, tools.is_some()) {
            Ok((sources, file)) => (sources, file, false),
            Err(original) if tools.is_some() && units.len() > 1 => {
                let (sources, file) = program(files, &units[..1], true)?;
                let text = String::from_utf8(sources.read(root)?).map_err(io::Error::other)?;
                if Action::inspect(&file, &text).is_ok() {
                    return Err(original);
                }
                (sources, file, true)
            }
            Err(e) => return Err(e),
        };
        let units = if frozen_dependencies {
            &units[..1]
        } else {
            units
        };
        let mut text = String::from_utf8(sources.read(root)?).map_err(io::Error::other)?;
        let (owner, boundary) = match Action::inspect(&file, &text) {
            Ok(action) => {
                action.instrument(&mut text);
                (action.owner, None)
            }
            Err(e) if e.kind() != io::ErrorKind::Unsupported => return Err(e),
            Err(_) => {
                let (boundary, owner) = analysis::Boundary::launch(
                    tc,
                    commands,
                    check,
                    units,
                    &file,
                    &mut text,
                    tools.is_some(),
                )?;
                (owner, Some(boundary))
            }
        };
        if tools.is_some() {
            tools::Tools::prepare(tc, commands)?;
        }
        host.insert(root.clone(), text.into_bytes());
        Ok(Self {
            owner,
            boundary,
            tools,
            frozen_dependencies,
            sources: sources.keys().cloned().collect(),
        })
    }

    pub(super) fn cargo_image(&self) -> bool {
        self.tools.is_some()
    }
    pub(super) fn listener(&self) -> bool {
        self.boundary.as_ref().is_some_and(|b| b.listener)
    }
    pub(super) fn slots(&self) -> Option<usize> {
        self.boundary.as_ref().map(|b| b.names.len())
    }
    pub(super) fn configure(&self, cmd: &mut Command) {
        if let Some(b) = &self.boundary {
            b.configure(cmd);
        }
    }
    pub(super) fn verify(&self, messages: &[u8]) -> io::Result<()> {
        if let Some(b) = &self.boundary {
            b.verify(messages)?;
        }
        Ok(())
    }

    pub(super) fn diff(
        &self,
        base: &Files,
        next: &Files,
        units: &[Unit],
        key: &str,
    ) -> io::Result<(Patch, bool)> {
        if base == next {
            return Ok((Patch::default(), false));
        }
        let app = &units[0];
        let editable = self.tools.as_ref().filter(|_| !self.frozen_dependencies);
        if !base.matches_except(next, |path| {
            (path == app.manifest && !self.frozen_dependencies)
                || self.sources.contains(path)
                || editable.is_some_and(|t| t.editable(path))
        }) {
            return Err(io::Error::other(
                "whole-crate file set or dependency inputs changed",
            ));
        }
        let old = base.read(&app.manifest)?;
        let new = next.read(&app.manifest)?;
        if old != new && without_default(&old)? != without_default(&new)? {
            return Err(io::Error::other(
                "only the app's default feature selection can change",
            ));
        }
        let units = if self.frozen_dependencies {
            &units[..1]
        } else {
            units
        };
        let (mut sources, file) = program(next, units, self.tools.is_some())?;
        if sources.keys().ne(self.sources.iter()) {
            return Err(io::Error::other("the set of Rust modules changed"));
        }
        if let Some(tools) = editable {
            // Sync back to the launch bytes on undo too. A failed build
            // may have left different inputs in the private tree.
            for path in next
                .keys()
                .filter(|p| tools.editable(p) && !self.sources.contains(*p))
            {
                if next.regular(path) {
                    sources.insert(path.clone(), next.read(path)?);
                }
            }
        }
        let text = String::from_utf8(sources.read(&app.root)?).map_err(io::Error::other)?;
        if let Some(boundary) = &self.boundary {
            let exports = boundary.exports(&file, &text, &self.owner, key)?;
            sources
                .edit(&app.root)?
                .extend_from_slice(exports.as_bytes());
            let mut patch = Patch {
                files: sources,
                ..Patch::default()
            };
            patch.groups.insert(0, (1..=boundary.names.len()).collect());
            return Ok((patch, old != new));
        }
        let action = Action::inspect(&file, &text)?;
        if action.owner != self.owner {
            return Err(io::Error::other(
                "the live input owner or update loop changed",
            ));
        }
        sources
            .edit(&app.root)?
            .extend_from_slice(action.export(key).as_bytes());
        let mut patch = Patch {
            files: sources,
            ..Patch::default()
        };
        // Only the outer binary exports an entry. The entire dependency
        // closure is linked through its normal aliases, never leaf patches.
        patch.groups.insert(0, vec![1]);
        Ok((patch, old != new))
    }
}

// Include ordinary submodules even when a feature currently disables them.
// A flag change can make them reachable without changing any Rust bytes.
fn modules(
    files: &Files,
    sources: &mut Files,
    dir: &Path,
    items: &[Item],
    generated: bool,
) -> io::Result<()> {
    for item in items {
        let Item::Mod(module) = item else { continue };
        if module
            .attrs
            .iter()
            .any(|a| a.path().is_ident("path") || a.path().is_ident("cfg_attr"))
        {
            return Err(io::Error::other(
                "whole-crate modules need ordinary Rust paths",
            ));
        }
        let child = dir.join(module.ident.to_string().trim_start_matches("r#"));
        if let Some((_, inline)) = &module.content {
            modules(files, sources, &child, inline, generated)?;
        } else {
            let flat = child.with_extension("rs");
            let path = if files.contains_key(&flat) {
                flat
            } else {
                child.join("mod.rs")
            };
            if sources.contains_key(&path) {
                continue;
            }
            let (text, file) = source(files, &path, generated, false)?;
            sources.insert(path, text.into_bytes());
            modules(files, sources, &child, &file.items, generated)?;
        }
    }
    Ok(())
}

fn program(files: &Files, units: &[Unit], generated: bool) -> io::Result<(Files, syn::File)> {
    let mut sources = Files::new();
    let mut action = None;
    for (index, unit) in units.iter().enumerate() {
        let (text, file) = source(files, &unit.root, generated, index == 0)?;
        sources.insert(unit.root.clone(), text.into_bytes());
        let dir = unit
            .root
            .parent()
            .ok_or_else(|| io::Error::other("missing Rust source directory"))?;
        modules(files, &mut sources, dir, &file.items, generated)?;
        if index == 0 {
            action = Some(file);
        }
    }
    Ok((
        sources,
        action.ok_or_else(|| io::Error::other("missing native binary"))?,
    ))
}

// Cargo decides which features are enabled. This check only bounds what the
// user can change. Never reuse the old link graph for a dependency change.
fn without_default(bytes: &[u8]) -> io::Result<String> {
    let mut doc = std::str::from_utf8(bytes)
        .map_err(io::Error::other)?
        .parse::<DocumentMut>()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let table = doc
        .get_mut("features")
        .and_then(|f| f.as_table_mut())
        .ok_or_else(|| io::Error::other("expected a features table"))?;
    let selected = table.remove("default");
    if let Some(defaults) = selected {
        let simple = defaults.as_array().is_some_and(|values| {
            values.iter().all(|value| {
                value
                    .as_str()
                    .and_then(|name| table.get(name))
                    .and_then(|feature| feature.as_array())
                    .is_some_and(|a| a.is_empty())
            })
        });
        if !simple {
            return Err(io::Error::other(
                "only independent, declared app features can be switched",
            ));
        }
    }
    Ok(doc.to_string())
}

fn tokens(text: &str) -> io::Result<TokenStream> {
    text.parse()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid whole-crate source"))
}

fn same(text: &str, expected: &str) -> bool {
    matches!((tokens(text), tokens(expected)), (Ok(a), Ok(b)) if a.to_string() == b.to_string())
}

fn inspect_tokens(stream: TokenStream, generated: bool) -> io::Result<()> {
    let mut lifetime = false;
    for token in stream {
        let apostrophe = matches!(&token, TokenTree::Punct(p) if p.as_char() == '\'');
        match token {
            TokenTree::Group(group) => inspect_tokens(group.stream(), generated)?,
            TokenTree::Ident(id) if !lifetime => {
                let name = id.to_string();
                let name = name.trim_start_matches("r#");
                if generated && matches!(name, "include" | "include_str" | "include_bytes") {
                    continue;
                }
                if name.starts_with("__wz")
                    || matches!(
                        name,
                        "static"
                            | "thread_local"
                            | "unsafe"
                            | "extern"
                            | "macro_rules"
                            | "include"
                            | "include_str"
                            | "include_bytes"
                            | "link_section"
                            | "export_name"
                            | "no_mangle"
                            | "global_allocator"
                    )
                {
                    return Err(io::Error::other(format!(
                        "unsupported whole-crate item: {name}"
                    )));
                }
            }
            _ => {}
        }
        lifetime = apostrophe;
    }
    Ok(())
}

fn source(
    files: &Files,
    path: &Path,
    generated: bool,
    binary: bool,
) -> io::Result<(String, syn::File)> {
    let text = String::from_utf8(files.read(path)?)
        .map_err(io::Error::other)?
        .replace("\r\n", "\n");
    let stream = tokens(&text)?;
    let file: syn::File = syn::parse2(stream.clone())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    if binary
        && matches!(Action::inspect(&file,&text),Err(e) if e.kind()==io::ErrorKind::Unsupported)
    {
        if !file.items.iter().any(|item| matches!(item,Item::Fn(f) if f.sig.asyncness.is_none() && super::super::bridge::Bridge::inspect(f).is_some())) {
            return Err(io::Error::other("native action: no synchronous value function at the binary root"));
        }
        // This body stays in the original executable, and the compiler
        // verifies that an action can never call main. Never relax the
        // lexical checks on a renderer or a replaceable function.
        let mut retained = text.clone();
        for item in file.items.iter().rev() {
            if let Item::Fn(f) = item
                && f.sig.ident == "main"
            {
                retained.replace_range(f.block.span().byte_range(), "{}");
            }
        }
        inspect_tokens(tokens(&retained)?, generated)?;
    } else {
        inspect_tokens(stream, generated)?;
    }
    Ok((text, file))
}

struct Action {
    owner: String,
    input: String,
    sequence: String,
    derived: String,
    arguments: String,
    start: usize,
    output: Range<usize>,
}

fn binding(pat: &Pat) -> Option<String> {
    let Pat::Ident(id) = pat else { return None };
    (id.attrs.is_empty() && id.by_ref.is_none() && id.subpat.is_none())
        .then(|| id.ident.to_string())
}

// Only values that can be evaluated afresh without replaying initialization.
// In particular, calls that happen to return a primitive are not accepted.
fn derived(expr: &Expr) -> bool {
    match expr {
        Expr::Lit(_) => true,
        Expr::Macro(m) => m.mac.path.is_ident("cfg"),
        Expr::If(i) => {
            derived(&i.cond)
                && simple_block(&i.then_branch)
                && i.else_branch
                    .as_ref()
                    .is_some_and(|(_, branch)| derived(branch))
        }
        Expr::Block(b) => simple_block(&b.block),
        _ => false,
    }
}

fn simple_block(block: &syn::Block) -> bool {
    matches!(block.stmts.as_slice(), [Stmt::Expr(e, None)] if derived(e))
}

fn owns_text(expr: &Expr, text: &str) -> bool {
    let Expr::Call(call) = expr else { return false };
    let func = &text[call.func.span().byte_range()];
    (same(func, "String::from")
        && call.args.len() == 1
        && matches!(
            &call.args[0],
            Expr::Lit(syn::ExprLit {
                lit: syn::Lit::Str(_),
                ..
            })
        ))
        || (same(func, "String::new") && call.args.is_empty())
        || (same(func, "String::with_capacity")
            && call.args.len() == 1
            && matches!(
                &call.args[0],
                Expr::Lit(syn::ExprLit {
                    lit: syn::Lit::Int(_),
                    ..
                })
            ))
}

impl Action {
    fn inspect(file: &syn::File, text: &str) -> io::Result<Self> {
        let unsupported = || {
            io::Error::new(
                io::ErrorKind::Unsupported,
                "--whole-crate needs a host String, pure startup values and an enumerated stdin loop ending in println!",
            )
        };
        let mut mains = file.items.iter().filter_map(|item| match item {
            Item::Fn(f) if f.sig.ident == "main" => Some(f),
            _ => None,
        });
        let main = mains.next().ok_or_else(unsupported)?;
        if mains.next().is_some()
            || !main.attrs.is_empty()
            || !same(&text[main.sig.span().byte_range()], "fn main()")
        {
            return Err(unsupported());
        }
        let Some((Stmt::Expr(Expr::ForLoop(lines), _), setup)) = main.block.stmts.split_last()
        else {
            return Err(unsupported());
        };
        let Pat::Tuple(pair) = &*lines.pat else {
            return Err(unsupported());
        };
        if !lines.attrs.is_empty()
            || lines.label.is_some()
            || pair.elems.len() != 2
            || !same(
                &text[lines.expr.span().byte_range()],
                "std::io::stdin().lines().enumerate()",
            )
        {
            return Err(unsupported());
        }
        let sequence = binding(&pair.elems[0]).ok_or_else(unsupported)?;
        let line = binding(&pair.elems[1]).ok_or_else(unsupported)?;
        let mut names = std::collections::BTreeSet::from([line.clone(), sequence.clone()]);
        let mut owned = None;
        let mut values = String::new();
        for statement in setup {
            let Stmt::Local(local) = statement else {
                return Err(unsupported());
            };
            let init = local.init.as_ref().ok_or_else(unsupported)?;
            let (pat, callback) = match &local.pat {
                Pat::Type(ty) => (&*ty.pat, matches!(&*ty.ty, Type::FnPtr(_))),
                pat => (pat, false),
            };
            let name = binding(pat).ok_or_else(unsupported)?;
            if !names.insert(name.clone()) || !local.attrs.is_empty() || init.diverge.is_some() {
                return Err(unsupported());
            }
            let code = &text[statement.span().byte_range()];
            if owns_text(&init.expr, text) && owned.is_none() {
                owned = Some((name, code));
            } else if matches!(pat, Pat::Ident(id) if id.mutability.is_none())
                && (derived(&init.expr) || (callback && matches!(&*init.expr, Expr::Path(_))))
            {
                values.push_str(code);
                values.push('\n');
            } else {
                return Err(io::Error::other(
                    "cannot replay effectful startup or additional state",
                ));
            }
        }
        let (input, init) = owned.ok_or_else(unsupported)?;
        let (last, ingress) = lines.body.stmts.split_last().ok_or_else(unsupported)?;
        let print = match last {
            Stmt::Macro(m) if m.attrs.is_empty() => &m.mac,
            Stmt::Expr(Expr::Macro(m), None) if m.attrs.is_empty() => &m.mac,
            _ => return Err(unsupported()),
        };
        if !print.path.is_ident("println") {
            return Err(unsupported());
        }
        let [update] = ingress else {
            return Err(unsupported());
        };
        let update = &text[update.span().byte_range()];
        if !same(update, &format!("{line}.unwrap();"))
            && !same(update, &format!("{input}.push_str(&{line}.unwrap());"))
        {
            return Err(io::Error::other("unsupported live input mutation"));
        }
        let owner = tokens(&format!(
            "{init} for ({sequence}, {line}) in () {{ {update} }}"
        ))?
        .to_string();
        Ok(Self {
            owner,
            input,
            sequence,
            derived: values,
            arguments: print.tokens.to_string(),
            start: main.block.brace_token.span.open().byte_range().end,
            output: last.span().byte_range(),
        })
    }

    fn instrument(&self, text: &mut String) {
        let Self {
            input,
            sequence,
            output,
            ..
        } = self;
        let original = &text[output.clone()];
        let dispatch = format!(
            r#"
            if !::wz_native_gate::render(::std::string::String::as_str(&{input}), {sequence})
            {{ {original} }}
        "#
        );
        text.replace_range(output.clone(), &dispatch);
        text.insert_str(self.start, "::wz_native_gate::start();");
    }

    fn export(&self, key: &str) -> String {
        let Self {
            input,
            sequence,
            derived,
            arguments,
            ..
        } = self;
        format!(
            r#"
fn __wz_action({input}: &::std::primitive::str, {sequence}: ::std::primitive::usize) -> ::std::string::String {{
    {derived}
    ::std::format!({arguments})
}}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wz_{key}_render(
    p: *const ::std::primitive::u8, n: ::std::primitive::usize,
    seq: ::std::primitive::usize, output: crate::__wz::abi::Output,
) -> ::std::primitive::bool {{
    // SAFETY: host lends its live string and output for this call only.
    unsafe {{ crate::__wz::guest::render(::std::slice::from_raw_parts(p,n), seq, output, __wz_action) }}
}}
const _: crate::__wz::abi::Render = wz_{key}_render;
"#
        )
    }
}
