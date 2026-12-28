use super::{Files, Layout, Patch};
use std::{io, path::PathBuf};

fn diff(base: &str, next: &str) -> io::Result<Patch> {
    let root = PathBuf::from("src/main.rs");
    let files = |text: &str| Files::from([(root.clone(), text.as_bytes().to_vec())]);
    let base = files(base);
    let layout = Layout::prepare(&base, &mut base.clone(), std::slice::from_ref(&root))?;
    layout.diff(&base, &files(next), "test")
}

#[test]
fn only_images_export_entries_and_only_async_bodies_need_their_own_future() {
    let base = r#"
        fn now(n: u32) -> u32 { n + 1 }
        async fn later(n: u32) -> u32 { n + 1 }
        fn main() {}
    "#;
    let patch = diff(base, &base.replace("n + 1", "n + 2")).unwrap();
    let code = String::from_utf8(patch.files.read(&PathBuf::from("src/main.rs")).unwrap()).unwrap();
    syn::parse_str::<syn::File>(&code).unwrap();
    assert_eq!(code.matches("#[cfg(wz_image_test)]").count(), 2);
    assert_eq!(code.matches("guest::start_sync(").count(), 1);
    assert_eq!(code.matches("guest::start(async move").count(), 1);
    assert!(code.contains("self::later(__wz_arg0).await"));
}

#[test]
fn selected_context_preserves_inherent_aliases_and_rebuilds_each_entry_once() {
    let base = r#"
        mod plan {
            const SCALE: u64 = 3;
            enum Choice { Amount(u64) }
            type Alias = Choice;
            impl Alias {
                fn r#move(&self) -> u64 {
                    match self { Self::Amount(n) => n * SCALE }
                }
            }
            fn pick(n: u64) -> Choice { Choice::Amount(n) }
            pub fn first(n: u64) -> u64 { pick(n).r#move() + pick(n).r#move() }
            pub fn second(n: u64) -> u64 { pick(n).r#move() }
            pub fn unrelated(n: u64) -> u64 { n }
        }
        fn main() { println!("{} {}", plan::first(1), plan::second(2)); }
    "#;
    let patch = diff(base, &base.replace("n * SCALE", "n + SCALE")).unwrap();
    assert_eq!(patch.groups[&0].len(), 2);
    let code = String::from_utf8(patch.files.read(&PathBuf::from("src/main.rs")).unwrap()).unwrap();
    syn::parse_str::<syn::File>(&code).unwrap();
    for expected in [
        "type Alias",
        "impl Alias",
        "enum Choice",
        "n + SCALE",
        "const SCALE",
    ] {
        assert!(code.contains(expected), "{code}");
    }
    assert!(!code.contains("unrelated"));
    assert!(!code.contains("fn main"));
    // Changing just the bridge body still needs its unedited private context.
    let patch = diff(
        base,
        &base.replace("pick(n).r#move() }", "pick(n).r#move() + 1 }"),
    )
    .unwrap();
    let code = String::from_utf8(patch.files.read(&PathBuf::from("src/main.rs")).unwrap()).unwrap();
    assert!(code.contains("impl Alias"));
}

#[test]
fn every_path_to_an_edited_helper_must_pass_through_a_live_entry() {
    let base = r#"
        struct Record(u32);
        type Alias = Record;
        impl Alias {
            fn value(&self) -> u32 { self.0 + 1 }
        }
        fn build(n: u32) -> Record { Record(n) }
        fn show(n: u32) -> u32 { build(n).value() }
        fn main() { println!("{}", show(1)); EXTRA }
    "#;
    for (decl, extra) in [
        ("", "let _saved = Alias::value;"),
        ("", "let _stored = build(4);"),
        ("", "let _stored = Record(2);"),
        ("static ACTIVE: Record = Record(3);", ""),
        ("impl Drop for Record { fn drop(&mut self) {} }", ""),
        (
            "mod other { use super::*; pub fn save() -> Record { build(1) } }",
            "let _ = other::save();",
        ),
        (
            "fn callback() -> impl Fn(&Record) -> u32 { Record::value }",
            "let _f = callback();",
        ),
        (
            "macro_rules! run { () => { build(2).value() } }",
            "let _ = run!();",
        ),
        ("#[path=\"other.rs\"] mod other;", ""),
    ] {
        let before = format!("{decl}\n{}", base.replace("EXTRA", extra));
        let after = before.replace("self.0 + 1", "self.0 + 2");
        assert!(diff(&before, &after).is_err(), "accepted {before}");
    }
}

#[test]
fn hidden_aliases_globals_and_unreachable_changes_do_not_become_exports() {
    let base = r#"
        pub fn r#type<T: Into<u32>>(n: T) -> u32 { n.into() + 1 }
        mod other { pub use super::r#type as exported; }
        use other::{exported as invoke};
        static STATE: u32 = 7;
        fn detached<T>(n: T) -> T { n }
        fn show(n: u32) -> u32 { invoke(n) }
        fn main() { println!("{}", show(1)); }
    "#;
    let edit = |text: &str| text.replace("n.into() + 1", "n.into() + 2");
    assert_eq!(diff(base, &edit(base)).unwrap().groups[&0].len(), 1);
    let escape = base.replace("fn main() {", "fn main() { let _saved = invoke::<u32>;");
    assert!(diff(&escape, &edit(&escape)).is_err());
    for bad in [
        base.replace("n.into() + 1", "STATE"),
        base.replace("n.into() + 1", "unsafe { n.into() }"),
        base.replace("n.into() + 1", "include!(\"generated.rs\")"),
        base.replace("-> T { n }", "-> T { return n }"),
        base.replace("n: T", "n: &T"),
    ] {
        assert!(diff(base, &bad).is_err(), "accepted {bad}");
    }
}

#[test]
fn undo_returns_no_guest_even_with_unrelated_host_imports_or_a_wide_field() {
    for text in [
        r#"
            mod host {
                pub fn remembered() -> usize { static DATA: usize = 5; DATA }
            }
            use host::remembered;
            fn main() { let _ = remembered(); }
        "#,
        r#"
            struct State { count: u64 }
            static TOTAL: std::sync::Mutex<State> = std::sync::Mutex::new(State { count: 7 });
            fn show() -> u64 { TOTAL.lock().unwrap().count as u64 }
            fn main() { println!("{}", show()); }
        "#,
    ] {
        let patch = diff(text, text).unwrap();
        assert!(patch.groups.is_empty());
        assert!(patch.registry_only.is_empty());
        assert_eq!(patch.files.len(), 0);
        assert!(!patch.wide);
    }
}

const LEAF: &str = r#"
    use hashes::{Digest, Sha256 as Sum};
    fn revision(bytes: &[u8]) -> String { format!("{:x}", Sum::digest(bytes)) }
"#;

fn leaf_diff(root: &str, before: &str, after: &str) -> io::Result<Patch> {
    let main = PathBuf::from("src/main.rs");
    let module = PathBuf::from("src/compute.rs");
    let files = |source: &str| {
        Files::from([
            (main.clone(), root.as_bytes().to_vec()),
            (module.clone(), source.as_bytes().to_vec()),
        ])
    };
    let base = files(before);
    let mut layout = Layout::prepare(&base, &mut base.clone(), std::slice::from_ref(&main))?;
    layout.imports(
        0,
        &main,
        &[
            "--extern".into(),
            "hashes=/private/libsha2.rlib".into(),
            "--extern".into(),
            "unused=/private/libother.rlib".into(),
        ],
        &Default::default(),
    );
    layout.diff(&base, &files(after), "test")
}

#[test]
fn independent_string_methods_drop_unused_imports_only_for_exact_receivers() {
    let root = "mod compute; fn main() {}";
    let before = r#"
        use labels::metric as distance;
        pub fn query(s: &str) -> String { format!("old:{}", s.trim()) }
    "#;
    let after = before
        .replace("old:{}", "new:{}")
        .replace("trim()", "to_uppercase()");
    let patch = leaf_diff(root, before, &after).unwrap();
    assert!(patch.registry_only[&0].is_empty());
    let code = String::from_utf8(patch.files.read(&PathBuf::from("src/main.rs")).unwrap()).unwrap();
    assert!(code.contains("s.to_uppercase()"));
    assert!(!code.contains("labels"));

    // Either body may depend on a local trait or a shadowed type. These
    // changes must use normal dependency analysis or be refused.
    for other in [
        before.replace("s.trim()", "s.extension()"),
        before.replace("s.trim()", "s.trim().len()"),
        before.replace("s.trim()", "s.trim(0)"),
        before.replace("&str", "&String"),
        format!("use local::Text as str; {before}"),
    ] {
        let changed = other
            .replace("old:", "new:")
            .replace("s.extension()", "s.trim()");
        for (a, b) in [(&other, &changed), (&changed, &other)] {
            if let Ok(patch) = leaf_diff(root, a, b) {
                assert!(patch.registry_only.is_empty(), "accepted {a} -> {b}");
            }
        }
    }
}

#[test]
fn independent_guest_has_only_the_edited_entry_and_its_proven_registry_imports() {
    let root = r#"
        mod compute;
        macro_rules! fields { () => { 1 }; }
        struct Local(u32);
        fn bytes() -> Local { Local(fields!()) }
        fn earlier() -> u32 { 10 }
        fn main() {}
    "#;
    let patch = leaf_diff(root, LEAF, &LEAF.replace(":x", ":X")).unwrap();
    assert_eq!(patch.groups[&0], [2]);
    assert_eq!(patch.registry_only[&0], ["hashes".to_owned()].into());
    assert_eq!(patch.files.len(), 1);
    let code = String::from_utf8(patch.files.read(&PathBuf::from("src/main.rs")).unwrap()).unwrap();
    assert!(code.contains("use ::hashes::{Digest, Sha256 as Sum}"));
    assert!(code.contains("fn wz_test_2"));
    assert!(!code.contains("Local") && !code.contains("earlier"));
    syn::parse_str::<syn::File>(&code).unwrap();

    // The same entry in an unverified asynchronous worker still needs
    // the ordinary publication guard, even if the body is independent.
    let worker = format!(
        "{root} async fn serve(rx: Rx) {{ while let Some(x)=rx.recv().await {{ compute::revision(x); }} }}"
    );
    // The parent worker may call only an entry visible outside compute.
    let visible = LEAF.replace("fn revision", "pub(super) fn revision");
    let reason = leaf_diff(&worker, &visible, &visible.replace(":x", ":X"))
        .err()
        .unwrap();
    assert!(reason.to_string().contains("verified action boundary"));
}

#[test]
fn shadowed_macros_and_ambiguous_imports_cannot_become_registry_calls() {
    let root = r#"
        mod compute;
        macro_rules! output { () => { 1 }; }
        struct Other(u32);
        fn bytes() -> Other { Other(output!()) }
        fn main() {}
    "#;
    for decl in [
        "macro_rules! format { ($($tt:tt)*) => { String::from(\"shadow\") }; }",
        "use crate::output as format;",
        "use super::*;",
        "use crate::replacement as hashes;",
        "#[cfg(debug_assertions)] mod hashes { pub use super::replacement::*; }",
        "#[cfg(any())] use crate::replacement::Type as Sum;",
    ] {
        let before = format!("{decl}\n{LEAF}");
        assert!(
            leaf_diff(root, &before, &before.replace(":x", ":X")).is_err(),
            "accepted {decl}"
        );
    }
    for parent in [
        "macro_rules! format { ($($tt:tt)*) => { String::new() }; }",
        "#[macro_use] extern crate unknown;",
        "#[macro_use] mod macros {}",
    ] {
        let root = format!("{parent}\n{root}");
        assert!(
            leaf_diff(&root, LEAF, &LEAF.replace(":x", ":X")).is_err(),
            "accepted {parent}"
        );
    }
}

#[test]
fn simultaneous_helper_edits_and_hidden_state_require_the_full_caller_check() {
    let root = r#"
        mod compute;
        macro_rules! other { () => { 1 }; }
        struct Value(u32);
        fn bytes() -> Value { Value(other!()) }
        fn main() {}
    "#;
    let before = format!(
        r#"
        static SECRET: u32 = 1;
        fn hidden<T>(value: T) -> T {{ value }}
        {LEAF}
    "#
    );
    let edit = before.replace(":x", ":X");
    for bad in [
        edit.replace("{ value }", "{ return value }"),
        edit.replace("{:X}", "{SECRET}:{:X}"),
        edit.replace("{:X}", "{:SECRET$X}"),
        edit.replace("digest(bytes)", "digest(hidden(bytes))"),
        edit.replace("Sum::digest(bytes)", "Sum::digest(bytes) + SECRET"),
    ] {
        assert!(leaf_diff(root, &before, &bad).is_err(), "accepted {bad}");
    }
}

#[test]
fn a_fallback_or_mixed_save_checks_the_same_lexical_bindings() {
    let custom = r#"macro_rules! format { ($($a:tt)*) => {
        ::std::format!("local/{}", ::std::format!($($a)*))
    } }"#;
    let caller = "mod compute; fn main() { let _ = compute::label(4); }";
    let child = r#"
        pub fn label(n: u32) -> String { format!("A{}", n) }
        pub fn count(n: u32) -> u32 { n+2 }
    "#;
    let changed = child.replace("A{}", "B{}");
    for (before, after) in [
        (child.to_owned(), changed.clone()),
        (
            child.replace(", n)", ", { n })"),
            changed.replace(", n)", ", { n })"),
        ),
        (child.to_owned(), changed.replace("n+2", "let x=n; x+3")),
    ] {
        let parent = format!("{custom}\n{caller}");
        let err = leaf_diff(&parent, &before, &after).err().unwrap();
        assert!(err.to_string().contains("macro bindings"));
        let sibling = format!("mod unrelated {{ {custom} }}\n{caller}");
        assert!(leaf_diff(&sibling, &before, &after).is_ok());
    }

    let shadow = format!(
        r#"
        #[allow(dead_code)]
        mod hashes {{
            pub use ::hashes::Digest;
            pub struct Sha256;
            impl Sha256 {{ pub fn digest(_: &[u8]) -> u32 {{ 47 }} }}
        }}
        {LEAF}
    "#
    );
    for before in [
        shadow.clone(),
        shadow.replace("digest(bytes)", "digest({{ bytes }})"),
    ] {
        let err = leaf_diff(
            "mod compute; fn main() {}",
            &before,
            &before.replace(":x", ":X"),
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("registry name hashes is shadowed"));
    }
}

// These checks inspect the worker graph directly. A function that cannot
// safely move must remain guarded on both guest extraction paths.
fn worker_reaches_right(definitions: &str, job: &str) -> bool {
    let main = PathBuf::from("src/main.rs");
    let source = format!(
        "mod calc {{ pub fn right() -> u32 {{ 2 }} }}
         struct Pool;
         impl Pool {{ fn spawn<F>(&self, _: F) {{}} }}
         {definitions}
         fn main() {{ Pool.spawn({job}); }}"
    );
    let files = Files::from([(main.clone(), source.into_bytes())]);
    let layout = Layout::prepare(&files, &mut files.clone(), std::slice::from_ref(&main)).unwrap();
    let right = layout.originals[&main].slots["calc::right"].id;
    layout.uncertain.contains(&right)
}

#[test]
fn a_proven_module_or_different_signature_excludes_a_worker_namesake() {
    for (items, job) in [
        (
            "mod other { pub fn right() -> u32 { 10 } }",
            "|| crate::other::right()",
        ),
        (
            "mod other { pub fn right() -> u32 { 10 } }",
            "|| other::right()",
        ),
        (
            "mod other { fn right() -> u32 { 10 } pub fn value() -> u32 { right() } }",
            "|| crate::other::value()",
        ),
        (
            "struct Data; impl Data { fn right(&self) -> u32 { 10 } }",
            "|| Data::right(&Data)",
        ),
        (
            "mod x { pub fn right(_:u32) {} } use x as other;",
            "|| other::right(3)",
        ),
        ("", "|| { for right in [1] { let _ = right; } }"),
        ("", "|| [1].map(|right| right)"),
        ("", "|| match Some(1) { Some(right) => right, _ => 0 }"),
    ] {
        assert!(!worker_reaches_right(items, job), "{job}");
    }
}

#[test]
fn unknown_or_reexported_workers_keep_all_possible_targets() {
    for (items, job) in [
        (
            "mod other { pub use crate::calc::right; }",
            "|| crate::other::right()",
        ),
        (
            "mod other { pub use crate::calc::right as read; }",
            "crate::other::read",
        ),
        (
            "mod other { #[cfg(any())] pub fn right() {} pub use crate::calc::right; }",
            "|| other::right()",
        ),
        (
            "#[cfg(any())] mod other { pub fn right() {} } use calc as other;",
            "|| other::right()",
        ),
        (
            "mod other { pub fn right() {} }",
            "|| { use crate::calc as other; other::right() }",
        ),
        ("use calc as other;", "|| other::right(#[cfg(any())] 1)"),
        (
            "struct Data; impl Data { fn right(&self) -> u32 { calc::right() } }",
            "|| Data::right(&Data)",
        ),
        (
            "mod other { pub fn right() -> u32 { crate::calc::right() } }",
            "crate::other::right",
        ),
        ("", "|| { for job in [calc::right] { job(); } }"),
        ("", "|| match Some(calc::right) { Some(f) => f(), _ => 0 }"),
    ] {
        assert!(worker_reaches_right(items, job), "{job}");
    }
}

#[test]
fn a_parent_visible_method_remains_reachable_from_descendants() {
    let definitions = r#"
        struct Public;
        impl Public { fn read(&self) -> u32 { 10 } }
        mod outer {
            mod details {
                pub(super) struct Local;
                impl Local { pub(super) fn read(&self) -> u32 { crate::calc::right() } }
            }
            pub mod child { pub fn show() -> u32 { super::details::Local.read() } }
        }
    "#;
    assert!(!worker_reaches_right(definitions, "|| Public.read()"));
    assert!(worker_reaches_right(definitions, "|| outer::child::show()"));
}

#[test]
fn method_handoffs_compare_argument_counts_including_the_receiver() {
    let methods = r#"
        struct Window;
        impl Window { fn run(&self, f: impl FnOnce() -> u32) { f(); } }
        struct Runner;
        impl Runner {
            fn run(&self, callback: fn() -> u32, _: u32, _: u32, _: u32, _: u32) {
                Pool.spawn(callback)
            }
        }
        fn start() { Window.run(|| calc::right()); }
    "#;
    assert!(!worker_reaches_right(methods, "|| ()"));
    for call in [
        "Runner.run(calc::right, 0, 1, 2, 3)",
        "Runner::run(&Runner, calc::right, 0, 1, 2, 3)",
        "Runner.run(#[cfg(any())] 0, calc::right, 0, 1, 2, 3)",
    ] {
        let items = format!("{methods} fn submit() {{ {call}; }}");
        assert!(worker_reaches_right(&items, "|| ()"), "{call}");
    }
}

#[test]
fn conditional_arguments_or_parameters_can_shift_the_callback_index() {
    for (parameters, arguments) in [
        ("", "#[cfg(any())] 0,"),
        ("#[cfg(any())] _disabled: u32,", ""),
    ] {
        let items = format!(
            "fn submit(pool: &Pool, {parameters} cb: fn() -> u32) {{ pool.spawn(cb) }}
             fn start() {{ submit(&Pool, {arguments} calc::right); }}"
        );
        assert!(worker_reaches_right(&items, "|| ()"), "{items}");
    }
}

#[test]
fn submission_setup_must_have_a_single_proven_future_tail() {
    assert!(!worker_reaches_right(
        "",
        "{ let local = x.clone(); async move { calc::right() } }"
    ));
    for job in [
        "'job: { if flag { break 'job other; } async { calc::right() } }",
        "{ let n = if flag { return; } else { x }; async { calc::right() } }",
        "{ let n = loop { break 1 }; async { calc::right() } }",
        "{ let n = unsafe { x }; async { calc::right() } }",
        "{ let n = prepare!(); async { calc::right() } }",
        "{ #[cfg(unix)] let n = x; async { calc::right() } }",
        "{ #[cfg(unix)] async { calc::right() } }",
    ] {
        assert!(worker_reaches_right("", job), "{job}");
    }
}
