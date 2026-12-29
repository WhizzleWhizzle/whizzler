//! Identify slots from the original build. Reparse every candidate against
//! that baseline (never against the last edit). Keep all state outside
//! reloadable bodies in the host. No linker guesses about Rust type layout.

use super::{bridge::Bridge, tree::Files};
use proc_macro2::{TokenStream, TokenTree};
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
    ops::Range,
    path::{Path, PathBuf},
};
use syn::{Item, spanned::Spanned};

mod actions;
mod bindings;
mod enclosed;
mod leaf;
mod rules;
pub(super) use rules::RULES;
#[path = "state.rs"]
mod state;
#[cfg(test)]
mod tests;
use enclosed::{Context, ordinary};
use state::Record;

type Names = BTreeSet<String>;
type Slots = BTreeMap<String, Slot>;

struct Slot {
    id: usize,
    body: Range<usize>,
    bridge: Bridge,
}

enum Part {
    Syntax(String),
    Import(String),
    Static {
        id: usize,
        name: String,
        vis: String,
    },
    Function {
        name: String,
        full: String,
        text: String,
    },
    Definition {
        name: String,
        scope: String,
        text: String,
    },
}

#[derive(Default)]
struct Source {
    parts: Vec<Part>,
    slots: Slots,
    record: Option<Record>,
    actions: actions::Plan,
    depth_at: Option<usize>,
    main: Option<usize>,
    children: Vec<(PathBuf, PathBuf)>,
    added: Vec<(String, Range<usize>)>,
    next_static: usize,
    collectors: Vec<(usize, String)>,
    context: Context,
}

fn tokens(s: &str) -> io::Result<TokenStream> {
    s.parse()
        .map_err(|_| io::Error::other("invalid Rust tokens"))
}

fn identifiers(tokens: TokenStream, names: &mut Names) {
    for t in tokens {
        match t {
            TokenTree::Ident(s) => {
                names.insert(enclosed::name(&s));
            }
            TokenTree::Group(g) => identifiers(g.stream(), names),
            _ => (),
        }
    }
}

fn rust(files: &Files, path: &Path) -> io::Result<String> {
    let raw = files.read(path)?;
    let text = std::str::from_utf8(&raw).map_err(io::Error::other)?;
    Ok(text.replace("\r\n", "\n"))
}

impl Source {
    fn parse(
        files: &Files,
        path: &Path,
        dir: &Path,
        base: Option<&Slots>,
        first_static: usize,
        check_record: bool,
    ) -> io::Result<Self> {
        let text = rust(files, path)?;
        let file = syn::parse_str::<syn::File>(&text)
            .map_err(|e| io::Error::other(format!("{}: {e}", path.display())))?;
        let mut src = Self {
            next_static: first_static,
            ..Self::default()
        };
        // The additional futures in the private host can push an otherwise
        // valid chain of Send obligations past rustc's default recursion depth.
        // Respect explicit crate limits (including ones set via cfg_attr).
        if base.is_none() && !text.contains("recursion_limit") {
            let bom = text.len() - text.trim_start_matches('\u{feff}').len();
            src.depth_at = Some(if file.shebang.is_some() {
                text.find('\n').map_or(text.len(), |offset| offset + 1)
            } else {
                bom
            });
        }
        let collect = src.items(&text, &file.items, files, dir, "", base)?;
        if base.is_none() {
            src.actions = actions::Plan::inspect(&file, &text, &src.slots);
        }
        if check_record {
            src.record =
                Record::inspect(&text, &file, &src.slots).filter(|r| !r.wide || base.is_some());
        }
        src.collectors.push((text.len(), collect));
        Ok(src)
    }

    fn items(
        &mut self,
        text: &str,
        items: &[Item],
        files: &Files,
        dir: &Path,
        prefix: &str,
        base: Option<&Slots>,
    ) -> io::Result<String> {
        let mut collect = String::new();
        for item in items {
            let bytes = item.span().byte_range();
            let original = text
                .get(bytes.clone())
                .ok_or_else(|| io::Error::other("invalid Rust source span"))?;
            match item {
                Item::Mod(m) if m.attrs.iter().all(|a| a.path().is_ident("doc")) => {
                    let name = m.ident.to_string();
                    let child = dir.join(name.trim_start_matches("r#"));
                    if let Some((brace, items)) = &m.content {
                        self.parts.push(Part::Syntax(
                            text[bytes.start..brace.span.open().byte_range().end].to_owned(),
                        ));
                        let nested = self.items(
                            text,
                            items,
                            files,
                            &child,
                            &format!("{prefix}{name}::"),
                            base,
                        )?;
                        self.collectors
                            .push((brace.span.close().byte_range().start, nested));
                        self.parts.push(Part::Syntax("}".into()));
                    } else {
                        let first = child.with_extension("rs");
                        let file = if files.contains_key(&first) {
                            first
                        } else {
                            child.join("mod.rs")
                        };
                        self.children.push((file, child));
                        self.parts.push(Part::Syntax(original.to_owned()));
                    }
                    collect.push_str(&format!("self::{name}::__wz_collect(__sink);\n"));
                }
                Item::Use(u) => {
                    self.context.import(&u.tree);
                    self.parts.push(Part::Import(original.to_owned()));
                }
                Item::Static(s)
                    if matches!(s.mutability, syn::StaticMutability::None)
                        && s.attrs
                            .iter()
                            .all(|a| a.path().is_ident("doc") || a.path().is_ident("allow")) =>
                {
                    // The original declaration, including its initializer, stays
                    // in the outline and in the host. Only the guest gets a view.
                    self.context.host.push(bytes);
                    let id = self.next_static;
                    self.next_static += 1;
                    let name = s.ident.to_string();
                    let vis = match s.vis {
                        syn::Visibility::Inherited => "",
                        _ => text
                            .get(s.vis.span().byte_range())
                            .ok_or_else(|| io::Error::other("invalid static visibility"))?,
                    };
                    collect.push_str(&format!("__sink.add({id}, &self::{name});\n"));
                    self.parts.push(Part::Static {
                        id,
                        name,
                        vis: vis.to_owned(),
                    });
                }
                Item::Fn(f) => {
                    let name = f.sig.ident.to_string();
                    let full = format!("{prefix}{name}");
                    let span = f.block.brace_token.span;
                    let start = span.open().byte_range().start;
                    let end = span.close().byte_range().end;
                    if text.as_bytes().get(start) != Some(&b'{')
                        || text.as_bytes().get(end - 1) != Some(&b'}')
                    {
                        return Err(io::Error::other("unsupported Rust source offsets"));
                    }
                    if name == "main" && prefix.is_empty() {
                        self.context.host.push(bytes);
                        self.main = Some(
                            f.attrs
                                .iter()
                                .filter(|a| matches!(a.style, syn::AttrStyle::Inner(_)))
                                .map(|a| a.span().byte_range().end)
                                .max()
                                .unwrap_or(start + 1),
                        );
                        continue;
                    }
                    let ordinary = ordinary(&f.attrs);
                    if let Some(bridge) =
                        Bridge::inspect(f).filter(|_| !actions::is_service(&f.block))
                    {
                        let prev = base.and_then(|b| b.get(&full));
                        if base.is_some() && prev.is_none() {
                            if !matches!(f.vis, syn::Visibility::Inherited) || !f.attrs.is_empty() {
                                return Err(io::Error::other(
                                    "new functions must be private helpers",
                                ));
                            }
                            self.added.push((name.clone(), bytes));
                        } else {
                            let id = prev.map_or(0, |slot| slot.id);
                            if self
                                .slots
                                .insert(
                                    full.clone(),
                                    Slot {
                                        id,
                                        body: start..end,
                                        bridge,
                                    },
                                )
                                .is_some()
                            {
                                return Err(io::Error::other(format!("ambiguous function {full}")));
                            }
                        }
                    } else {
                        self.context
                            .function(&f.attrs, &f.sig, bytes, start..end, None);
                    }
                    if ordinary {
                        self.parts.push(Part::Function {
                            name,
                            full,
                            text: original.to_owned(),
                        });
                    }
                }
                _ => {
                    if let Some(name) = self.context.definition(item) {
                        self.parts.push(Part::Definition {
                            name,
                            scope: prefix.trim_end_matches("::").to_owned(),
                            text: original.to_owned(),
                        });
                    } else {
                        self.context.host.push(bytes);
                    }
                }
            }
        }
        Ok(collect)
    }

    fn outline(&self, mut text: String) -> io::Result<String> {
        let slots = self.slots.values().map(|s| (&s.body, "{}"));
        let mut edits = slots
            .chain(self.context.functions.iter().map(|f| (&f.body, "{}")))
            .chain(self.added.iter().map(|(_, span)| (span, "")))
            .chain(self.record.iter().map(|r| (&r.width, "__wz_width")))
            .collect::<Vec<_>>();
        edits.sort_by_key(|(range, _)| range.start);
        for (range, replacement) in edits.into_iter().rev() {
            text.replace_range(range.clone(), replacement)
        }
        Ok(tokens(&text)?.to_string())
    }

    fn host(
        &self,
        mut text: String,
        bin: bool,
        collect: bool,
        converter: Option<&str>,
    ) -> io::Result<String> {
        let mut edits = Vec::new();
        if collect {
            // Collect inside each declaring module so private names never
            // need wider visibility. Rust checks the actual type and lifetime.
            for (at, body) in &self.collectors {
                edits.push((*at..*at, format!(
                    "\n#[doc(hidden)] pub(crate) fn __wz_collect(__sink: &mut ::wz_native_gate::Statics) {{\n{body}}}\n"
                )));
            }
        }
        if bin {
            let i = self
                .main
                .ok_or_else(|| io::Error::other("native reload needs an ordinary fn main"))?;
            let start = if collect {
                "::wz_native_gate::start_with_counters(crate::__wz_collect_all);"
            } else {
                "::wz_native_gate::start();"
            };
            let registration = self
                .record
                .as_ref()
                .map(|r| r.registration(&self.slots, converter));
            edits.push((i..i, registration.unwrap_or_default() + start));
        }
        // Insert the dispatch before the original body, preserving the
        // offsets of any nested worker or callback instrumentation.
        let mut suffixes = Vec::new();
        for (name, slot) in &self.slots {
            let b = &slot.body;
            let (start, end) = (b.start + 1, b.end - 1);
            let (open, close) = if self.record.as_ref().is_some_and(|r| r.contains(name)) {
                (Record::host(slot.id), "")
            } else {
                slot.bridge.host(slot.id)
            };
            edits.push((start..start, open));
            if !close.is_empty() {
                suffixes.push((end..end, close.to_owned()));
            }
        }
        edits.extend_from_slice(&self.actions.edits);
        edits.extend(suffixes);
        edits.sort_by_key(|(span, _)| span.start);
        for (span, new) in edits.into_iter().rev() {
            text.replace_range(span, &new);
        }
        Ok(text)
    }
}

struct Original {
    unit: usize,
    parent: Option<PathBuf>,
    dir: PathBuf,
    outline: String,
    slots: Slots,
    record_entries: Names,
    statics: Range<usize>,
    functions: Vec<Range<usize>>,
}

impl Original {
    fn check(&self, files: &Files, path: &Path, after: &str) -> io::Result<Source> {
        // Counter IDs follow declaration order within the unchanged
        // outline, independent of body length, names or map iteration.
        let src = Source::parse(
            files,
            path,
            &self.dir,
            Some(&self.slots),
            self.statics.start,
            !self.record_entries.is_empty(),
        )?;
        if !self.record_entries.is_empty()
            && src
                .record
                .as_ref()
                .is_none_or(|r| r.names() != self.record_entries)
        {
            return Err(io::Error::other(
                "cannot prove exclusive access to the live record",
            ));
        }
        if src.next_static != self.statics.end
            || src.context.functions.len() != self.functions.len()
            || src.slots.keys().ne(self.slots.keys())
            || src.outline(after.to_owned())? != self.outline
        {
            return Err(io::Error::other(format!(
                "{} changed a signature, host code or data layout. Restart to apply it",
                path.display()
            )));
        }
        Ok(src)
    }
}

#[derive(Default)]
pub(super) struct Layout {
    originals: BTreeMap<PathBuf, Original>,
    imports: BTreeMap<usize, leaf::Imports>,
    uncertain: BTreeSet<usize>,
    pub count: usize,
    pub static_count: usize,
    pub counters: BTreeMap<usize, usize>,
}

#[derive(Clone, PartialEq)]
pub(super) struct FeatureChange {
    pub launch: Vec<String>,
    pub selected: Vec<String>,
}

#[derive(Default)]
pub(super) struct Patch {
    pub app_features: Option<FeatureChange>,
    pub files: Files,
    pub groups: BTreeMap<usize, Vec<usize>>,
    pub wide: bool,
    pub registry_only: BTreeMap<usize, Names>,
}

impl Layout {
    pub fn renderer() -> Self {
        Self {
            count: 1,
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub fn prepare(files: &Files, host: &mut Files, roots: &[PathBuf]) -> io::Result<Self> {
        let deps = vec![(0..roots.len()).collect(); roots.len()];
        Self::prepare_with_deps(files, host, roots, &deps, false)
    }

    pub fn prepare_with_deps(
        files: &Files,
        host: &mut Files,
        roots: &[PathBuf],
        deps: &[Vec<usize>],
        managed: bool,
    ) -> io::Result<Self> {
        let mut layout = Layout::default();
        let mut workers = actions::Graph::default();
        let mut sources = BTreeMap::new();
        for (unit, root) in roots.iter().enumerate() {
            let mut todo = vec![(root.clone(), root.parent().unwrap().to_owned(), None)];
            while let Some((path, dir, parent)) = todo.pop() {
                if sources.contains_key(&path) {
                    return Err(io::Error::other(format!(
                        "shared module {} has multiple owners",
                        path.display()
                    )));
                }
                let first_static = layout.static_count;
                let bin = unit == 0 && path == roots[0];
                let mut src = Source::parse(files, &path, &dir, None, first_static, bin)?;
                layout.static_count = src.next_static;
                todo.extend(
                    src.children
                        .drain(..)
                        .map(|(p, d)| (p, d, Some(path.clone()))),
                );
                for slot in src.slots.values_mut() {
                    layout.count += 1;
                    slot.id = layout.count;
                }
                workers.add(
                    unit,
                    &dir,
                    &mut src.actions,
                    &src.slots,
                    &src.context.aliases,
                );
                src.parts.clear();
                sources.insert(path, (unit, dir, parent, first_static, src));
            }
        }
        // A worker that cannot be scoped must not see a partial update.
        // Its call graph starts in the immutable host. Compute it once and
        // apply the same check to all paths that produce replacement slots.
        layout.uncertain = workers.affected(deps);
        let scoped_units = sources
            .values()
            .filter_map(|(unit, _, _, _, src)| src.actions.futures.then_some(*unit))
            .collect::<BTreeSet<_>>();
        for (path, (unit, dir, parent, first_static, src)) in sources {
            let text = rust(files, &path)?;
            let outline = src.outline(text.clone())?;
            let bin = unit == 0 && path == roots[0];
            let depth_at = src
                .depth_at
                .filter(|_| path == roots[unit] && scoped_units.contains(&unit));
            if bin
                || !src.slots.is_empty()
                || !src.actions.edits.is_empty()
                || depth_at.is_some()
                || layout.static_count != 0
            {
                let converter = (bin && managed)
                    .then(|| rules::conversion(files, src.record.as_ref()))
                    .transpose()?;
                let mut code =
                    src.host(text, bin, layout.static_count != 0, converter.as_deref())?;
                if let Some(at) = depth_at {
                    code.insert_str(at, "#![recursion_limit=\"256\"]\n");
                }
                host.insert(path.clone(), code.into_bytes());
            }
            layout.originals.insert(
                path,
                Original {
                    unit,
                    parent,
                    dir,
                    outline,
                    slots: src.slots,
                    record_entries: src.record.as_ref().map(Record::names).unwrap_or_default(),
                    statics: first_static..src.next_static,
                    functions: src.context.functions.into_iter().map(|f| f.body).collect(),
                },
            );
        }
        Ok(layout)
    }

    // Rust resolves imports, aliases and shadowed names in the actual host.
    // Only a presence byte per declaration crosses the control socket. The
    // addresses and the counter values stay inside the app.
    pub fn identify_counters(&mut self, mut input: impl io::Read) -> io::Result<()> {
        let mut mask = vec![0; self.static_count];
        input.read_exact(&mut mask)?;
        let mut counters = BTreeMap::new();
        for (id, byte) in mask.into_iter().enumerate() {
            match byte {
                0 => (),
                1 => {
                    counters.insert(id, counters.len());
                }
                _ => return Err(io::Error::other("invalid native counter map")),
            }
        }
        self.counters = counters;
        Ok(())
    }

    pub(super) fn verify_actions(&self, changed: &BTreeSet<usize>) -> io::Result<()> {
        if self.uncertain.is_disjoint(changed) {
            return Ok(());
        }
        for src in self.originals.values() {
            for (full, slot) in &src.slots {
                let name = full.rsplit("::").next().unwrap().trim_start_matches("r#");
                if changed.contains(&slot.id) && self.uncertain.contains(&slot.id) {
                    return Err(io::Error::other(format!(
                        "{name} has a worker without a verified action boundary"
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn diff(&self, base: &Files, next: &Files, key: &str) -> io::Result<Patch> {
        // No guest is needed to restore the original dispatch table. At
        // launch Record::inspect only registers narrow, host-owned records.
        if base == next {
            return Ok(Patch::default());
        }
        if !base.matches_except(next, |path| self.originals.contains_key(path)) {
            return Err(io::Error::other(
                "file set, manifest or host input changed. Restart to apply it",
            ));
        }
        let mut sources = BTreeMap::new();
        let mut changed = BTreeSet::new();
        let mut inner_edits = Names::new();
        let mut names = Names::new();
        let mut new_helpers = Names::new();
        let mut wide = false;
        for (path, original) in &self.originals {
            let before = rust(base, path)?;
            let after = rust(next, path)?;
            if before == after {
                continue;
            }
            let src = original.check(next, path, &after)?;
            wide |= src.record.as_ref().is_some_and(|r| r.wide);
            for (f, old) in src.context.functions.iter().zip(&original.functions) {
                let (a, b) = (&before[old.clone()], &after[f.body.clone()]);
                if a != b && tokens(a)?.to_string() != tokens(b)?.to_string() {
                    inner_edits.insert(f.name.clone());
                }
            }
            for (name, _) in &src.added {
                new_helpers.insert(name.trim_start_matches("r#").to_owned());
            }
            for (full, slot) in &src.slots {
                let edited = before[original.slots[full].body.clone()] != after[slot.body.clone()];
                if original.record_entries.contains(full) {
                    // A widened record needs a matching entry even for an
                    // unchanged reader. The host fallback still reads u32.
                    if wide || edited {
                        changed.insert(slot.id);
                    }
                } else if edited {
                    changed.insert(slot.id);
                    identifiers(tokens(&after[slot.body.clone()])?, &mut names);
                }
            }
            sources.insert(path, src);
        }
        if !wide && inner_edits.is_empty() && new_helpers.is_empty() {
            if changed.is_empty() {
                return Ok(Patch::default());
            }
            if let Some(patch) = self.leaves(base, next, &sources, &changed, key)? {
                self.verify_actions(&changed)?;
                return Ok(patch);
            }
        }
        // Only the general path needs all definitions and possible callers.
        for (path, original) in &self.originals {
            if !sources.contains_key(path) {
                sources.insert(path, original.check(next, path, &rust(next, path)?)?);
            }
        }
        if !new_helpers.is_empty() {
            // A new local function must not shadow an existing binding and
            // silently change an unchanged caller in the running program.
            let mut original_names = Names::new();
            for path in self.originals.keys() {
                identifiers(tokens(&rust(base, path)?)?, &mut original_names);
            }
            if let Some(name) = new_helpers.intersection(&original_names).next() {
                return Err(io::Error::other(format!(
                    "new helper {name} overlaps an existing name"
                )));
            }
        }
        // Follow actual body references before seeding the imports. An import
        // alone is insufficient reason to include application data.
        let mut definitions = BTreeMap::<&str, Vec<&str>>::new();
        for src in sources.values() {
            for (alias, original) in &src.context.aliases {
                definitions.entry(alias).or_default().push(original);
            }
            for p in &src.parts {
                if let Part::Function { name, text, .. } = p {
                    definitions
                        .entry(name.trim_start_matches("r#"))
                        .or_default()
                        .push(text);
                }
            }
        }
        follow(&mut definitions, &mut names)?;
        let enclosed =
            !inner_edits.is_empty() || sources.values().any(|src| src.context.needed(&names));
        let mut excluded = Names::new();
        if enclosed {
            excluded = enclosed::callers(next, &sources, &inner_edits, &mut changed, &mut names)?;
        }
        self.verify_actions(&changed)?;
        for src in sources.values() {
            for p in &src.parts {
                match p {
                    Part::Import(text) => identifiers(tokens(text)?, &mut names),
                    Part::Definition { name, text, .. } if enclosed => {
                        definitions.entry(name).or_default().push(text);
                    }
                    Part::Static { id, name, .. }
                        if enclosed && !self.counters.contains_key(id) =>
                    {
                        excluded.insert(name.trim_start_matches("r#").to_owned());
                    }
                    _ => (),
                }
            }
        }
        follow(&mut definitions, &mut names)?;
        if let Some(name) = excluded.intersection(&names).next() {
            return Err(io::Error::other(format!(
                "{name} requires host-only state or code"
            )));
        }
        if let Some(name) = new_helpers.difference(&names).next() {
            return Err(io::Error::other(format!(
                "new helper {name} is outside the changed functions"
            )));
        }
        let mut patch = Patch {
            wide,
            ..Patch::default()
        };
        for (path, src) in sources {
            let mut code = String::new();
            let mut references = BTreeMap::<String, bindings::References>::new();
            let unit = self.originals[path].unit;
            for p in src.parts {
                match p {
                    Part::Syntax(s) | Part::Import(s) => code.push_str(&s),
                    Part::Static { id, name, vis } => {
                        if let Some(index) = self.counters.get(&id) {
                            code.push_str(&format!(
                                "{vis} static {name}: crate::__wz::counters::Counter = crate::__wz::counters::Counter::new({index});"
                            ));
                        }
                    }
                    Part::Definition { name, scope, text } => {
                        if enclosed && names.contains(&name) {
                            append_guest(
                                &mut code,
                                &name,
                                &text,
                                references.entry(scope).or_default(),
                            )?;
                        }
                    }
                    Part::Function { name, full, text } => {
                        let slot = src.slots.get(&full).filter(|s| changed.contains(&s.id));
                        if let Some(record) = src.record.as_ref().filter(|r| r.contains(&full)) {
                            if names.contains(name.trim_start_matches("r#")) {
                                return Err(io::Error::other(format!(
                                    "{name} must enter the live record through the host"
                                )));
                            }
                            if let Some(slot) = slot {
                                code.push_str(&record.export(key, slot.id, &name));
                                patch.groups.entry(unit).or_default().push(slot.id);
                            }
                            continue;
                        }
                        if slot.is_none() && !names.contains(name.trim_start_matches("r#")) {
                            continue;
                        }
                        let scope = full.rsplit_once("::").map_or("", |(prefix, _)| prefix);
                        append_guest(
                            &mut code,
                            &name,
                            &text,
                            references.entry(scope.to_owned()).or_default(),
                        )?;
                        if let Some(slot) = slot {
                            code.push_str(&slot.bridge.export(key, slot.id, &name));
                            patch.groups.entry(unit).or_default().push(slot.id);
                        }
                    }
                }
                code.push('\n');
            }
            for (scope, used) in references {
                self.verify_bindings(next, path, &scope, &used)?;
            }
            patch.files.insert(path.clone(), code.into_bytes());
        }
        Ok(patch)
    }

    pub fn paths(&self) -> impl Iterator<Item = &PathBuf> {
        self.originals.keys()
    }
}

// Visit every referenced definition at most once, even for recursion and
// large families of generic helpers. rustc resolves the possible matches.
fn follow(definitions: &mut BTreeMap<&str, Vec<&str>>, names: &mut Names) -> io::Result<()> {
    let mut todo = names.clone();
    while let Some(name) = todo.pop_first() {
        if let Some(items) = definitions.remove(name.as_str()) {
            let mut used = Names::new();
            for item in items {
                identifiers(tokens(item)?, &mut used);
            }
            for n in used {
                if names.insert(n.clone()) {
                    todo.insert(n);
                }
            }
        }
    }
    Ok(())
}

fn append_guest(
    code: &mut String,
    name: &str,
    text: &str,
    refs: &mut bindings::References,
) -> io::Result<()> {
    let mut used = Names::new();
    let stream = tokens(text)?;
    identifiers(stream.clone(), &mut used);
    if [
        "static",
        "unsafe",
        "thread_local",
        "include",
        "include_bytes",
        "include_str",
        "extern",
        "macro_rules",
        "env",
        "option_env",
        "module_path",
        "global_asm",
        "__wz",
    ]
    .iter()
    .any(|n| used.contains(*n))
    {
        return Err(io::Error::other(format!(
            "{name} requires host-only state or code"
        )));
    }
    refs.record(stream, used);
    code.push_str(text);
    Ok(())
}
