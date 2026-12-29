extern crate rustc_interface;

use std::fs;
use std::path::Path;
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicUsize, Ordering};

use rustc_driver::{Callbacks, Compilation};
use rustc_hir::def::DefKind;
use rustc_middle::mono::MonoItem;
use rustc_middle::ty::{self, Instance, TyCtxt};

use super::closed_group::{ClosedGroup, tests::edit_with};
use super::deps::{BaseCodeSymbols, GroupDepSelector};
use crate::delta_compile::DeltaFallbackReason;

const OLD: &str = r#"
use std::{future::Future, pin::Pin, sync::mpsc::{self, Sender}};
struct Stamp<const N: usize>(Sender<usize>, [u8; N]);
impl<const N: usize> Drop for Stamp<N> { fn drop(&mut self) { let _ = self.0.send(N); } }
struct Guard(Sender<usize>);
impl Drop for Guard { fn drop(&mut self) { let _ = self.0.send(0); } }
#[inline(never)] fn helper(tx: &Sender<usize>, v: usize) -> u64 { let _ = tx.send(v); v as u64 }
async fn work(tx: Sender<usize>) -> u64 {
    let s = Stamp(tx.clone(), [1; 17]);
    let _g = Guard(tx.clone());
    let _ = tx.send(s.1.len());
    let n = std::future::ready(17_u64).await;
    helper(&tx, s.1.len()) + n + u64::from(s.1[0])
}
fn boxed(tx: Sender<usize>) -> Pin<Box<dyn Future<Output = u64> + Send>> { Box::pin(work(tx)) }
fn main() {
    let (tx, rx) = mpsc::channel();
    let _ = tx.send(0); let _ = helper(&tx, 0);
    drop(Guard(tx.clone())); drop(boxed(tx)); let _ = rx.try_recv();
}
"#;

fn build_base(src: &str) -> Vec<u8> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "wz_deps_{}_{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    let (rs, bin) = (dir.join("main.rs"), dir.join("out"));
    fs::write(&rs, src).unwrap();
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let out = Command::new(&rustc)
        .args([
            "--edition=2024",
            "--crate-name=fixture",
            "--crate-type=bin",
            "-Copt-level=0",
            "-Ccodegen-units=1",
        ])
        .arg(&rs)
        .arg("-o")
        .arg(&bin)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bytes = fs::read(&bin).unwrap();
    let _ = fs::remove_dir_all(&dir);
    bytes
}

fn has_local_ty(ty: ty::Ty<'_>) -> bool {
    ty.walk()
        .filter_map(|a| a.as_type())
        .any(|t| match *t.kind() {
            ty::Adt(d, _) => d.did().is_local(),
            ty::Closure(id, ..)
            | ty::Coroutine(id, ..)
            | ty::CoroutineWitness(id, ..)
            | ty::CoroutineClosure(id, ..)
            | ty::FnDef(id, ..) => id.is_local(),
            _ => false,
        })
}

fn is_mpsc_send(tcx: TyCtxt<'_>, inst: Instance<'_>) -> bool {
    let ty::InstanceKind::Item(id) = inst.def else {
        return false;
    };
    if id.is_local() || tcx.crate_name(id.krate).as_str() != "std" {
        return false;
    }
    let p = ty::print::with_no_trimmed_paths!(tcx.def_path_str(id));
    p.contains("mpsc::")
        && p.contains("Sender")
        && !p.contains("SyncSender")
        && p.ends_with("::send")
        && inst
            .args
            .types()
            .any(|t| matches!(t.kind(), ty::Uint(ty::UintTy::Usize)))
}

fn verify_deps<'tcx>(
    tcx: TyCtxt<'tcx>,
    group: &ClosedGroup<'tcx>,
) -> Result<(), DeltaFallbackReason> {
    let base_bytes = build_base(OLD);
    let base_symbols = BaseCodeSymbols::from_binary_bytes(&base_bytes);
    let mut sel =
        GroupDepSelector::new(tcx, &group.boundaries, &group.private, Some(&base_symbols));
    let mut none = GroupDepSelector::new(tcx, &group.boundaries, &group.private, None);
    let empty_syms = BaseCodeSymbols::from_binary_bytes(&[]);
    let mut empty =
        GroupDepSelector::new(tcx, &group.boundaries, &group.private, Some(&empty_syms));

    let fns: Vec<_> = tcx
        .collect_and_partition_mono_items(())
        .codegen_units
        .iter()
        .flat_map(|c| c.items().keys())
        .filter_map(|i| match *i {
            MonoItem::Fn(inst) => Some(inst),
            _ => None,
        })
        .collect();
    let send = fns
        .iter()
        .copied()
        .find(|&i| is_mpsc_send(tcx, i))
        .expect("mpsc Sender::send");
    assert!(sel.can_route_to_base(send), "reuse base: {send}");
    assert!(!empty.can_route_to_base(send), "empty base: {send}");
    for &inst in &fns {
        assert!(!none.can_route_to_base(inst), "no base: {inst}");
    }
    for &inst in group.boundaries.iter().chain(&group.private) {
        assert!(!sel.can_route_to_base(inst), "group: {inst}");
    }

    let (mut helper, mut stamp_drop, mut guard_drop) = (false, false, false);
    let (mut stamp_glue, mut guard_glue, mut coro_glue) = (false, false, false);
    for &inst in &fns {
        if let ty::InstanceKind::Item(id) = inst.def
            && id.is_local()
        {
            let p = ty::print::with_no_trimmed_paths!(tcx.def_path_str(id));
            helper |= p == "helper" || p.ends_with("::helper");
            stamp_drop |= p.ends_with("::drop") && p.contains("Stamp");
            guard_drop |= p.ends_with("::drop") && p.contains("Guard");
            assert!(!sel.can_route_to_base(inst), "local: {inst}");
        } else if inst.args.types().any(has_local_ty) {
            if matches!(inst.def, ty::InstanceKind::Shim(ty::ShimKind::DropGlue(..)))
                && let Some(ty) = inst.args.types().next()
            {
                match *ty.kind() {
                    ty::Adt(d, _) if d.did().is_local() => {
                        let n = tcx.item_name(d.did());
                        stamp_glue |= n.as_str() == "Stamp";
                        guard_glue |= n.as_str() == "Guard";
                    }
                    ty::Coroutine(id, ..) if id.is_local() => coro_glue = true,
                    _ => {}
                }
            }
            assert!(!sel.can_route_to_base(inst), "local/private: {inst}");
        }
    }
    assert!(
        helper && stamp_drop && guard_drop && stamp_glue && guard_glue && coro_glue,
        "{helper} {stamp_drop} {guard_drop} {stamp_glue} {guard_glue} {coro_glue}"
    );
    Ok(())
}

#[test]
fn group_dep_selector_reuses_stable_mpsc_and_fails_closed() {
    let (boundaries, inner) = edit_with(OLD, &OLD.replace("17", "49"), verify_deps).unwrap();
    assert_eq!(boundaries, ["boxed"]);
    assert!(inner >= 2);
}

const MOCK_TOKIO: &str = r#"
use std::cell::Cell;
use std::marker::PhantomData;

pub struct Ctx(pub Cell<u64>);
impl Drop for Ctx {
    fn drop(&mut self) {}
}

std::thread_local! {
    pub static CONTEXT: Ctx = const { Ctx(Cell::new(7)) };
}

pub const DIRECT: fn() -> u64 = || 11;
pub const INLINE_CONST: fn() -> u64 = const { || 13 };
pub const ONLY_IN_PATCH: fn() -> u64 = || 37;
pub const CAPTURED: &'static (dyn Fn(u64) -> u64 + Sync) = &{
    let bias = 9_u64;
    move |x: u64| x + bias
};

pub struct ConstHolder<T>(pub PhantomData<T>);
impl<T> ConstHolder<T> {
    pub const SIZE: fn() -> usize = || core::mem::size_of::<T>();
}

#[inline(never)]
pub fn fn_closure<T>(x: u64) -> u64 {
    let _ = core::mem::size_of::<T>();
    let f: fn(u64) -> u64 = |v| v + 1;
    f(x)
}

#[inline(never)]
pub fn inline_const_in_fn<T>() -> usize {
    let f: fn() -> usize = const { || core::mem::size_of::<T>() };
    f()
}

pub async fn yield_once<T>() -> usize {
    core::mem::size_of::<T>()
}
"#;

const MOCK_OTHER: &str = r#"
use std::cell::Cell;

std::thread_local! {
    pub static CONTEXT: Cell<u64> = const { Cell::new(5) };
}

pub const DIRECT: fn() -> u64 = || 29;
"#;

const CLOSURE_BASE_MAIN: &str = r#"
use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;

std::thread_local! {
    static LOCAL_CONTEXT: Cell<u64> = const { Cell::new(3) };
}

const LOCAL_DIRECT: fn() -> u64 = || 31;
struct LocalTag;

fn main() {
    let mut acc = 0_u64;
    acc += tokio::CONTEXT.with(|c| c.0.get());
    acc += (tokio::DIRECT)();
    acc += (tokio::INLINE_CONST)();
    acc += (tokio::CAPTURED)(1);
    acc += (tokio::ConstHolder::<u64>::SIZE)() as u64;
    acc += (tokio::ConstHolder::<LocalTag>::SIZE)() as u64;
    acc += tokio::fn_closure::<u64>(5);
    acc += tokio::inline_const_in_fn::<u64>() as u64;
    acc += other::CONTEXT.with(|c| c.get());
    acc += (other::DIRECT)();
    acc += LOCAL_CONTEXT.with(|c| c.get());
    acc += LOCAL_DIRECT();
    // PATCH_EXTRA
    let fut: Pin<Box<dyn Future<Output = usize>>> = Box::pin(tokio::yield_once::<u64>());
    drop(std::hint::black_box((acc, fut)));
}
"#;

fn build_rlib(rustc: &std::ffi::OsStr, crate_name: &str, src: &Path, out: &Path) {
    let res = Command::new(rustc)
        .args([
            "--edition=2024",
            "--crate-type=rlib",
            "-Copt-level=0",
            "--crate-name",
            crate_name,
        ])
        .arg(src)
        .arg("-o")
        .arg(out)
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "{}",
        String::from_utf8_lossy(&res.stderr)
    );
}

struct ConstClosureProbe<'a> {
    base_symbols: BaseCodeSymbols<'a>,
    checked: bool,
}

impl Callbacks for ConstClosureProbe<'_> {
    fn after_analysis<'tcx>(
        &mut self,
        _: &rustc_interface::interface::Compiler,
        tcx: TyCtxt<'tcx>,
    ) -> Compilation {
        let mut sel = GroupDepSelector::new(tcx, &[], &[], Some(&self.base_symbols));
        let mut none = GroupDepSelector::new(tcx, &[], &[], None);
        let empty_syms = BaseCodeSymbols::from_binary_bytes(&[]);
        let mut empty = GroupDepSelector::new(tcx, &[], &[], Some(&empty_syms));

        let fns: Vec<_> = tcx
            .collect_and_partition_mono_items(())
            .codegen_units
            .iter()
            .flat_map(|c| c.items().keys())
            .filter_map(|i| match *i {
                MonoItem::Fn(inst) => Some(inst),
                _ => None,
            })
            .collect();

        let (mut seen_ctx, mut seen_direct, mut seen_inline) = (false, false, false);
        let (mut seen_only_patch, mut seen_captured) = (false, false);
        let (mut seen_holder_u64, mut seen_holder_local) = (false, false);
        let (mut seen_fn_closure, mut seen_inline_in_fn, mut seen_coro) = (false, false, false);
        let (mut seen_other_ctx, mut seen_other_direct) = (false, false);
        let (mut seen_local_ctx, mut seen_local_direct) = (false, false);
        let mut seen_tokio_closure_shim = false;

        for &inst in &fns {
            assert!(!none.can_route_to_base(inst), "no base: {inst}");
            if matches!(inst.def, ty::InstanceKind::Shim(..)) {
                assert!(!sel.can_route_to_base(inst), "shim: {inst}");
                seen_tokio_closure_shim |= (!inst.def_id().is_local()
                    && tcx.crate_name(inst.def_id().krate).as_str() == "tokio")
                    || inst.args.types().any(|t| {
                        matches!(
                            *t.kind(),
                            ty::Closure(cid, _)
                                if !cid.is_local()
                                    && tcx.crate_name(cid.krate).as_str() == "tokio"
                        )
                    });
                continue;
            }
            let ty::InstanceKind::Item(id) = inst.def else {
                continue;
            };
            if tcx.def_kind(id) != DefKind::Closure {
                continue;
            }
            let p = ty::print::with_no_trimmed_paths!(tcx.def_path_str(id));
            let sym = tcx.symbol_name(inst).name;
            if id.is_local() {
                if p.contains("LOCAL_CONTEXT::") {
                    seen_local_ctx = true;
                    assert!(self.base_symbols.contains_symbol(sym), "base missing: {p}");
                } else if p.contains("LOCAL_DIRECT::") {
                    seen_local_direct = true;
                    assert!(self.base_symbols.contains_symbol(sym), "base missing: {p}");
                }
                assert!(!sel.can_route_to_base(inst), "local closure: {p}");
                continue;
            }
            match tcx.crate_name(id.krate).as_str() {
                "tokio" => {
                    if p.contains("::CONTEXT::") {
                        seen_ctx = true;
                        assert!(sel.can_route_to_base(inst), "reuse tokio CONTEXT: {p}");
                        assert!(!empty.can_route_to_base(inst), "empty base: {p}");
                    } else if p.contains("::DIRECT::") {
                        seen_direct = true;
                        assert!(sel.can_route_to_base(inst), "reuse tokio DIRECT: {p}");
                        assert!(!empty.can_route_to_base(inst), "empty base: {p}");
                        let mut in_group =
                            GroupDepSelector::new(tcx, &[], &[inst], Some(&self.base_symbols));
                        assert!(!in_group.can_route_to_base(inst), "group closure: {p}");
                    } else if p.contains("::INLINE_CONST::") {
                        seen_inline = true;
                        assert!(sel.can_route_to_base(inst), "reuse tokio INLINE_CONST: {p}");
                        assert!(!empty.can_route_to_base(inst), "empty base: {p}");
                    } else if p.contains("::ONLY_IN_PATCH::") {
                        seen_only_patch = true;
                        assert!(
                            !self.base_symbols.contains_symbol(sym),
                            "unexpected in base: {p}"
                        );
                        assert!(!sel.can_route_to_base(inst), "missing from base: {p}");
                    } else if p.contains("::CAPTURED::") {
                        seen_captured = true;
                        assert!(self.base_symbols.contains_symbol(sym), "base missing: {p}");
                        assert!(!sel.can_route_to_base(inst), "captured state: {p}");
                    } else if p.contains("::SIZE::") {
                        assert!(self.base_symbols.contains_symbol(sym), "base missing: {p}");
                        if inst.args.types().any(has_local_ty) {
                            seen_holder_local = true;
                            assert!(!sel.can_route_to_base(inst), "local type arg: {p}");
                        } else {
                            seen_holder_u64 = true;
                            assert!(sel.can_route_to_base(inst), "stable assoc const: {p}");
                            assert!(!empty.can_route_to_base(inst), "empty base: {p}");
                        }
                    } else if p.contains("::fn_closure::") {
                        seen_fn_closure = true;
                        assert!(self.base_symbols.contains_symbol(sym), "base missing: {p}");
                        assert!(!sel.can_route_to_base(inst), "fn-owned closure: {p}");
                    } else if p.contains("::inline_const_in_fn::") {
                        seen_inline_in_fn = true;
                        assert!(self.base_symbols.contains_symbol(sym), "base missing: {p}");
                        assert!(!sel.can_route_to_base(inst), "fn inline-const closure: {p}");
                    } else if p.contains("::yield_once::") {
                        seen_coro = true;
                        assert!(tcx.coroutine_kind(id).is_some());
                        assert!(self.base_symbols.contains_symbol(sym), "base missing: {p}");
                        assert!(!sel.can_route_to_base(inst), "coroutine: {p}");
                    }
                }
                "other" => {
                    if p.contains("::CONTEXT::") {
                        seen_other_ctx = true;
                        assert!(self.base_symbols.contains_symbol(sym), "base missing: {p}");
                    } else if p.contains("::DIRECT::") {
                        seen_other_direct = true;
                        assert!(self.base_symbols.contains_symbol(sym), "base missing: {p}");
                    }
                    assert!(!sel.can_route_to_base(inst), "non-runtime crate: {p}");
                }
                _ => {}
            }
        }
        assert!(
            seen_ctx
                && seen_direct
                && seen_inline
                && seen_only_patch
                && seen_captured
                && seen_holder_u64
                && seen_holder_local
                && seen_fn_closure
                && seen_inline_in_fn
                && seen_coro
                && seen_other_ctx
                && seen_other_direct
                && seen_local_ctx
                && seen_local_direct
                && seen_tokio_closure_shim,
            "missing coverage: ctx={seen_ctx} direct={seen_direct} inline={seen_inline} \
             only_patch={seen_only_patch} captured={seen_captured} \
             holder_u64={seen_holder_u64} holder_local={seen_holder_local} \
             fn_closure={seen_fn_closure} inline_in_fn={seen_inline_in_fn} coro={seen_coro} \
             other_ctx={seen_other_ctx} other_direct={seen_other_direct} \
             local_ctx={seen_local_ctx} local_direct={seen_local_direct} \
             shim={seen_tokio_closure_shim}"
        );
        self.checked = true;
        Compilation::Stop
    }
}

#[test]
fn group_dep_selector_reuses_runtime_const_closures_only() {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let root = std::env::temp_dir().join(format!(
        "wz_deps_const_closures_{}_{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    let root = root.canonicalize().unwrap();

    let tokio_dir = root
        .join("registry")
        .join("src")
        .join("index.crates.io-test")
        .join("tokio-1.0.0")
        .join("src");
    let other_dir = root.join("other");
    fs::create_dir_all(&tokio_dir).unwrap();
    fs::create_dir_all(&other_dir).unwrap();

    let tokio_rs = tokio_dir.join("lib.rs");
    let other_rs = other_dir.join("lib.rs");
    let tokio_rlib = root.join("libtokio.rlib");
    let other_rlib = root.join("libother.rlib");
    fs::write(&tokio_rs, MOCK_TOKIO).unwrap();
    fs::write(&other_rs, MOCK_OTHER).unwrap();

    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    build_rlib(&rustc, "tokio", &tokio_rs, &tokio_rlib);
    build_rlib(&rustc, "other", &other_rs, &other_rlib);

    let base_rs = root.join("base.rs");
    let base_bin = root.join("base_out");
    fs::write(&base_rs, CLOSURE_BASE_MAIN).unwrap();
    let base_out = Command::new(&rustc)
        .args([
            "--edition=2024",
            "--crate-name=fixture",
            "--crate-type=bin",
            "-Copt-level=0",
            "-Ccodegen-units=1",
        ])
        .arg(format!("--extern=tokio={}", tokio_rlib.display()))
        .arg(format!("--extern=other={}", other_rlib.display()))
        .arg(&base_rs)
        .arg("-o")
        .arg(&base_bin)
        .output()
        .unwrap();
    assert!(
        base_out.status.success(),
        "{}",
        String::from_utf8_lossy(&base_out.stderr)
    );
    let base_bytes = fs::read(&base_bin).unwrap();

    let sysroot = Command::new(&rustc)
        .args(["--print", "sysroot"])
        .output()
        .unwrap();
    assert!(sysroot.status.success());

    let patch_rs = root.join("patch.rs");
    fs::write(
        &patch_rs,
        CLOSURE_BASE_MAIN.replace("// PATCH_EXTRA", "acc += (tokio::ONLY_IN_PATCH)();"),
    )
    .unwrap();
    let args = vec![
        "rustc".into(),
        "--edition=2024".into(),
        "--crate-name=fixture".into(),
        "--crate-type=bin".into(),
        "-Copt-level=0".into(),
        "--sysroot".into(),
        String::from_utf8(sysroot.stdout).unwrap().trim().into(),
        format!("--extern=tokio={}", tokio_rlib.display()),
        format!("--extern=other={}", other_rlib.display()),
        patch_rs.to_str().unwrap().into(),
        "-o".into(),
        root.join("patch_out").display().to_string(),
    ];
    let mut probe = ConstClosureProbe {
        base_symbols: BaseCodeSymbols::from_binary_bytes(&base_bytes),
        checked: false,
    };
    let status = rustc_driver::catch_with_exit_code(|| {
        rustc_driver::compiler_entrypoint(&args, &mut probe);
    });
    assert_eq!(status, ExitCode::SUCCESS);
    assert!(probe.checked);
    let _ = fs::remove_dir_all(&root);
}

struct DependencyProbe<'a>(&'a [u8], bool);
impl Callbacks for DependencyProbe<'_> {
    fn after_analysis<'tcx>(
        &mut self, _: &rustc_interface::interface::Compiler, tcx: TyCtxt<'tcx>,
    ) -> Compilation {
        let base = BaseCodeSymbols::from_binary_bytes(self.0);
        let graph = super::deps::graph(tcx);
        let mut stale = graph.clone();
        stale[0].push('!');
        let independent = super::closed_group::tests::independent(tcx);
        let selector = || GroupDepSelector::new(tcx, &[], &[], Some(&base));
        let mut pinned = selector().with_graph(Some(&graph), Some(&independent));
        let mut changed = selector().with_graph(Some(&stale), Some(&independent));
        let mut missing = selector().with_graph(None, Some(&independent));
        let empty = BaseCodeSymbols::from_binary_bytes(&[]);
        let mut absent = GroupDepSelector::new(tcx, &[], &[], Some(&empty))
            .with_graph(Some(&graph), Some(&independent));
        let mut unproven = selector().with_graph(Some(&graph), None);
        let mut seen = Vec::new();
        for cgu in tcx.collect_and_partition_mono_items(()).codegen_units {
            for item in cgu.items().keys() {
                let MonoItem::Fn(inst) = *item else { continue };
                let ty::InstanceKind::Item(id) = inst.def else { continue };
                if id.is_local() || tcx.crate_name(id.krate).as_str() != "packet"
                    || tcx.def_kind(id) != DefKind::AssocFn || inst.args.len() != 1
                {
                    continue;
                }
                let method = tcx.item_name(id).to_string();
                let ty::Adt(d, _) = *inst.args.type_at(0).kind() else { continue };
                let case = format!("{method}-{}", tcx.item_name(d.did()));
                assert!(base.contains_unique(tcx.symbol_name(inst).name), "{case}");
                assert!(!missing.can_route_to_base(inst) && !changed.can_route_to_base(inst));
                assert!(!absent.can_route_to_base(inst));
                assert!(!unproven.can_route_to_base(inst));
                let allowed = matches!(case.as_str(),
                    "split-Body" | "join-Body" | "split-Data" | "copy_body-Data");
                assert_eq!(pinned.can_route_to_base(inst), allowed, "{case}");
                let mut group = GroupDepSelector::new(tcx, &[inst], &[], Some(&base))
                    .with_graph(Some(&graph), Some(&independent));
                assert!(!group.can_route_to_base(inst));
                seen.push(case);
            }
        }
        seen.sort();
        assert_eq!(seen, [
            "copy_body-Data", "discard-Guard", "extract-Data", "invoke-Data", "join-Body",
            "local_copy-Data",
            "split-Body", "split-Callback", "split-Data",
        ]);
        self.1 = true;
        Compilation::Stop
    }
}

#[test]
fn framework_dependencies_require_matching_graph_and_no_local_code() {
    let dir = std::env::temp_dir().join(format!("wz_packet_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let (src, lib) = (dir.join("lib.rs"), dir.join("libpacket.rlib"));
    fs::write(&src, r#"
        pub struct Parts(pub String);
        pub struct Body(pub String);
        pub struct Packet<T>(pub Parts, pub T);
        pub struct Slot(pub fn() -> u32);
        pub struct CopyBody(fn() -> CopyBody);
        fn construct() -> CopyBody { CopyBody(construct) }
        impl Clone for CopyBody {
            #[inline] fn clone(&self) -> Self { (self.0)() }
        }
        pub struct LocalCopy(pub fn() -> LocalCopy);
        impl Clone for LocalCopy {
            #[inline] fn clone(&self) -> Self { (self.0)() }
        }
        impl<T> Packet<T> {
            #[inline(never)] pub fn copy_body() -> CopyBody { construct().clone() }
            #[inline(never)] pub fn local_copy(slot: LocalCopy) -> LocalCopy { slot.clone() }
            #[inline(never)] pub fn invoke(slot: Slot) -> u32 { (slot.0)() }
            #[inline(never)] pub fn extract(slot: Slot) -> u32 { Self::invoke(slot) }
            #[inline] pub fn split(self) -> (Parts, T) { (self.0, self.1) }
            #[inline] pub fn join(p: Parts, b: T) -> Self { Self(p, b) }
            pub fn discard(self) { drop(self) }
        }
    "#).unwrap();
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    build_rlib(&rustc, "packet", &src, &lib);
    let main = dir.join("main.rs");
    fs::write(&main, r#"
        use packet::*;
        struct Data;
        struct Callback(#[allow(dead_code)] Option<fn()>);
        struct Guard;
        impl Drop for Guard { fn drop(&mut self) { std::hint::black_box(7); } }
        fn main() {
            let p = || Parts(String::new());
            let v = Packet::join(p(), Body(String::new()));
            drop(v.split());
            drop(Packet(p(), Data).split());
            drop(Packet(p(), Callback(None)).split());
            Packet(p(), Guard).discard();
            fn local_callback() -> u32 { 7 }
            std::hint::black_box(Packet::<Data>::extract(Slot(local_callback)));
            fn make_copy() -> LocalCopy { LocalCopy(make_copy) }
            std::hint::black_box(Packet::<Data>::local_copy(LocalCopy(make_copy)));
            std::hint::black_box(Packet::<Data>::copy_body());
        }
    "#).unwrap();
    let sysroot = Command::new(&rustc).args(["--print", "sysroot"]).output().unwrap();
    let bin = dir.join("out");
    let args = vec![
        "rustc".into(), "--crate-name=fixture".into(), "--edition=2024".into(),
        "-Ccodegen-units=1".into(), "-Clto=off".into(), "--sysroot".into(),
        String::from_utf8(sysroot.stdout).unwrap().trim().into(),
        format!("--extern=packet={}", lib.display()), main.display().to_string(),
        "-o".into(), bin.display().to_string(),
    ];
    assert!(Command::new(&rustc).args(&args[1..]).status().unwrap().success());
    let bytes = fs::read(&bin).unwrap();
    let mut probe = DependencyProbe(&bytes, false);
    let status = rustc_driver::catch_with_exit_code(|| {
        rustc_driver::compiler_entrypoint(&args, &mut probe);
    });
    assert_eq!(status, ExitCode::SUCCESS);
    assert!(probe.1);
    fs::remove_dir_all(dir).unwrap();
}
