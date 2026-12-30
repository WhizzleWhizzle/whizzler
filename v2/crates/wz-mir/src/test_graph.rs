//! Post-monomorphization `tcx` test call-graph extraction (`TS-1909`).
//! Emits `<test_binary_path>.whizzler-testgraph` (JSON v1) for `--test` executables.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use rustc_ast::LitKind;
use rustc_hash::{FxHashMap, FxHashSet};
use rustc_hir::{
    self as hir,
    def::{DefKind, Res},
    def_id::{CrateNum, DefId, LOCAL_CRATE, LocalDefId},
    intravisit::{self, Visitor},
};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::mir::TerminatorKind;
use rustc_middle::mir::interpret::{AllocId, ConstAllocation, GlobalAlloc};
use rustc_middle::mono::{CollectionMode, MonoItem};
use rustc_middle::ty::{
    self, Instance, InstanceKind, TyCtxt, TypingEnv,
    adjustment::{Adjust, DerefAdjustKind},
};
use rustc_session::{config::{Lto, OptLevel, OutFileName, OutputType}, output::out_filename};
use rustc_span::{BytePos, FileName, RemapPathScopeComponents, Span};

use crate::delta_compile::save_sidecar_bytes_with;
use crate::rustc_compat::CrateType;

pub const TEST_GRAPH_VERSION: u32 = 1;
pub const TEST_GRAPH_SUFFIX: &str = ".whizzler-testgraph";

/// Deterministic reverse reachability index for one `--test` harness executable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestGraph {
    pub version: u32,
    pub crate_name: String,
    pub all_tests: Vec<String>,
    pub always_run: Vec<String>,
    pub file_to_tests: BTreeMap<String, Vec<String>>,
    pub def_to_tests: BTreeMap<String, Vec<String>>,
    pub global_fallback_reason: Option<String>,
}

impl TestGraph {
    pub fn to_json_bytes(&self) -> Result<Vec<u8>, String> {
        let v = serde_json::json!({
            "version": self.version,
            "crate_name": self.crate_name,
            "all_tests": self.all_tests,
            "always_run": self.always_run,
            "file_to_tests": self.file_to_tests,
            "def_to_tests": self.def_to_tests,
            "global_fallback_reason": self.global_fallback_reason,
        });
        serde_json::to_vec(&v).map_err(|e| format!("test graph JSON encode failed: {e}"))
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let v: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|e| format!("invalid test graph JSON: {e}"))?;
        let o = v.as_object().ok_or_else(|| "test graph root must be object".to_owned())?;
        let version = o
            .get("version")
            .and_then(serde_json::Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| "missing `version`".to_owned())?;
        if version != TEST_GRAPH_VERSION {
            return Err(format!("unsupported test graph version {version}"));
        }
        let crate_name = o
            .get("crate_name")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| "missing `crate_name`".to_owned())?
            .to_owned();
        let global_fallback_reason = match o.get("global_fallback_reason") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(s)) => Some(s.clone()),
            Some(_) => return Err("invalid `global_fallback_reason`".to_owned()),
        };
        Ok(Self {
            version,
            crate_name,
            all_tests: parse_str_list(o.get("all_tests"), "all_tests")?,
            always_run: parse_str_list(o.get("always_run"), "always_run")?,
            file_to_tests: parse_str_map(o.get("file_to_tests"), "file_to_tests")?,
            def_to_tests: parse_str_map(o.get("def_to_tests"), "def_to_tests")?,
            global_fallback_reason,
        })
    }

    pub fn save_atomic(&self, path: &Path) -> Result<(), String> {
        let bytes = self.to_json_bytes()?;
        save_sidecar_bytes_with(path, &bytes, |f, b| f.write_all(b))
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("read `{}`: {e}", path.display()))?;
        Self::from_json_bytes(&bytes)
    }
}

fn parse_str_list(v: Option<&serde_json::Value>, f: &str) -> Result<Vec<String>, String> {
    let a = v.and_then(serde_json::Value::as_array).ok_or_else(|| format!("bad `{f}`"))?;
    a.iter().map(|x| x.as_str().map(str::to_owned).ok_or_else(|| format!("bad `{f}` item"))).collect()
}

fn parse_str_map(v: Option<&serde_json::Value>, f: &str) -> Result<BTreeMap<String, Vec<String>>, String> {
    let m = v.and_then(serde_json::Value::as_object).ok_or_else(|| format!("bad `{f}`"))?;
    m.iter().map(|(k, val)| Ok((k.clone(), parse_str_list(Some(val), f)?))).collect()
}

/// Appends `.whizzler-testgraph` verbatim to the test executable path (preserving `.exe`).
pub fn test_graph_path_for(binary_path: &Path) -> PathBuf {
    let mut os = binary_path.as_os_str().to_os_string();
    os.push(TEST_GRAPH_SUFFIX);
    PathBuf::from(os)
}

/// Derives the primary linked executable path for a `--test` crate, or `None` if no exe is emitted.
pub fn test_binary_output_path(tcx: TyCtxt<'_>) -> Option<PathBuf> {
    if !tcx.sess.opts.test {
        return None;
    }
    let outputs = tcx.output_filenames(());
    if !outputs.outputs.contains_key(&OutputType::Exe) {
        return None;
    }
    let krate = tcx.crate_name(LOCAL_CRATE);
    for &ct in tcx.crate_types() {
        if ct == CrateType::Executable
            && let OutFileName::Real(p) = out_filename(tcx.sess, ct, outputs, krate)
        {
            return Some(p);
        }
    }
    tcx.crate_types().iter().find_map(|&ct| match out_filename(tcx.sess, ct, outputs, krate) {
        OutFileName::Real(p) => Some(p),
        OutFileName::Stdout => None,
    })
}

/// Strictly gates `.whizzler-testgraph` extraction/emission to unoptimized (`-O0`),
/// non-LTO `--test` builds so release/bench/LTO builds have zero overhead and zero behavior change.
#[inline]
pub fn is_dev_test_graph_eligible(tcx: TyCtxt<'_>) -> bool {
    tcx.sess.opts.test
        && tcx.sess.opts.optimize == OptLevel::No
        && tcx.sess.lto() == Lto::No
        && !tcx.sess.opts.cg.linker_plugin_lto.enabled()
}

/// Emits `<test_binary_path>.whizzler-testgraph`; zero overhead on non-test, release, bench, or LTO builds.
/// For ineligible `--test` builds (e.g. `[profile.test] opt-level = 1` or LTO), purges any
/// stale `.whizzler-testgraph` left next to the output binary so scoped testing fails closed.
fn purge_test_graph_files(bin: &Path) {
    let _ = fs::remove_file(test_graph_path_for(bin));
    let _ = fs::remove_file(crate::delta_compile::driver_sidecar_path(
        bin,
        "whizzler-testgraph",
    ));
}

#[inline]
pub fn emit_test_graph_if_applicable(tcx: TyCtxt<'_>) {
    if !tcx.sess.opts.test {
        return;
    }
    if !is_dev_test_graph_eligible(tcx) {
        if let Some(bin) = test_binary_output_path(tcx) {
            purge_test_graph_files(&bin);
        }
        return;
    }
    emit_test_graph_slow(tcx);
}

fn emit_test_graph_slow(tcx: TyCtxt<'_>) {
    if tcx.sess.dcx().has_errors_or_delayed_bugs().is_some() {
        return;
    }
    let Some(bin) = test_binary_output_path(tcx) else { return };
    let path = test_graph_path_for(&bin);
    let _ = fs::remove_file(crate::delta_compile::driver_sidecar_path(
        &bin,
        "whizzler-testgraph",
    ));
    if extract_test_graph(tcx).save_atomic(&path).is_err() {
        purge_test_graph_files(&bin);
    }
}

/// Monotonically updates an existing `.whizzler-testgraph` on a warm delta hit without
/// running `collect_and_partition_mono_items`. Promotes impacted tests to `always_run`
/// if an edited body adds an unindexed non-stdlib callee, FFI, inline asm, or fn-ptr call.
#[inline]
pub fn update_test_graph_for_delta(
    tcx: TyCtxt<'_>,
    artifact_hint: Option<&Path>,
    changed_files: &[PathBuf],
) {
    if !is_dev_test_graph_eligible(tcx) || changed_files.is_empty() {
        return;
    }
    update_test_graph_for_delta_slow(tcx, artifact_hint, changed_files);
}

fn update_test_graph_for_delta_slow(
    tcx: TyCtxt<'_>,
    artifact_hint: Option<&Path>,
    changed_files: &[PathBuf],
) {
    if tcx.sess.dcx().has_errors_or_delayed_bugs().is_some() {
        return;
    }
    let Some(bin) = artifact_hint
        .map(Path::to_path_buf)
        .or_else(|| test_binary_output_path(tcx))
    else {
        return;
    };
    let path = test_graph_path_for(&bin);
    let Ok(mut graph) = TestGraph::load(&path) else {
        return;
    };
    if graph.global_fallback_reason.is_some() {
        return;
    }

    let cwd = std::env::current_dir().ok();
    let mut changed_set: FxHashSet<PathBuf> = FxHashSet::default();
    for p in changed_files {
        changed_set.insert(p.clone());
        changed_set.insert(resolve_session_path(cwd.as_deref(), p));
    }

    let mut sf_cache = SourceFileCache::new(tcx, cwd.as_deref());
    let mut seen_defs: FxHashSet<LocalDefId> = FxHashSet::default();
    let mut def_key_cache: FxHashMap<DefId, String> = FxHashMap::default();
    let mut observations: Vec<DeltaObservation> = Vec::new();

    for local_did in tcx
        .hir_crate_items(())
        .definitions()
        .chain(tcx.hir_body_owners())
    {
        if !seen_defs.insert(local_did) || !sf_cache.def_in_changed(local_did, &changed_set) {
            continue;
        }
        let Some(body) = tcx.hir_maybe_body_owned_by(local_did) else {
            continue;
        };
        let impacted_tests = impacted_tests_for_local(tcx, &graph, local_did, &mut def_key_cache);
        if impacted_tests.is_empty() {
            continue;
        }
        if !tcx.has_typeck_results(local_did) {
            observations.push(DeltaObservation {
                impacted_tests,
                callees: Vec::new(),
                force_always_run: true,
            });
            continue;
        }
        let types = tcx.typeck(local_did);
        if types.hir_owner != body.value.hir_id.owner {
            observations.push(DeltaObservation {
                impacted_tests,
                callees: Vec::new(),
                force_always_run: true,
            });
            continue;
        }

        let mut scan = DeltaBodyScan {
            tcx,
            types,
            owner: local_did.to_def_id(),
            callees: FxHashSet::default(),
            force_always_run: false,
        };
        scan.visit_body(body);

        let mut force_always_run = scan.force_always_run;
        let mut callees = Vec::new();
        for callee_did in scan.callees {
            if is_stdlib_crate(tcx, callee_did.krate) {
                continue;
            }
            if tcx.is_foreign_item(callee_did) {
                force_always_run = true;
                continue;
            }
            let key = cached_def_path(tcx, callee_did, &mut def_key_cache);
            let files = sf_cache.def_files(callee_did);
            callees.push((key, files));
        }
        observations.push(DeltaObservation {
            impacted_tests,
            callees,
            force_always_run,
        });
    }

    if apply_delta_observations(&mut graph, &observations) {
        let _ = fs::remove_file(crate::delta_compile::driver_sidecar_path(
            &bin,
            "whizzler-testgraph",
        ));
        if graph.save_atomic(&path).is_err() {
            purge_test_graph_files(&bin);
        }
    }
}

/// Extracts the post-monomorphization test reachability graph for a `--test` crate.
///
/// Fails closed (setting `global_fallback_reason`) on non-standard test harnesses,
/// dynamic test descriptors, `global_asm!`, `#[used]` items, or custom `#[link_section]`
/// registries (`inventory`, `linkme`, `ctor`).
pub fn extract_test_graph(tcx: TyCtxt<'_>) -> TestGraph {
    let crate_name = tcx
        .crate_name(rustc_hir::def_id::LOCAL_CRATE)
        .as_str()
        .to_owned();
    if !is_dev_test_graph_eligible(tcx) {
        return fallback_graph(crate_name, Vec::new(), "not an unoptimized --test crate");
    }

    let descriptors = match discover_test_descriptors(tcx) {
        Ok(descs) => descs,
        Err(reason) => return fallback_graph(crate_name, Vec::new(), reason),
    };

    let all_tests: Vec<String> = descriptors
        .iter()
        .map(|d| d.name.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    if let Some(reason) = check_crate_wide_hazards(tcx) {
        return fallback_graph(crate_name, all_tests, reason);
    }

    // Index every monomorphized function across all CGUs once.
    let mut nodes: Vec<Instance<'_>> = Vec::new();
    let mut inst_to_id: FxHashMap<Instance<'_>, usize> = FxHashMap::default();
    let mut by_def: FxHashMap<DefId, Vec<usize>> = FxHashMap::default();
    for cgu in tcx.collect_and_partition_mono_items(()).codegen_units {
        for &item in cgu.items().keys() {
            match item {
                MonoItem::GlobalAsm(_) => {
                    return fallback_graph(crate_name, all_tests, "crate contains global_asm!");
                }
                MonoItem::Fn(inst) => {
                    inst_to_id.entry(inst).or_insert_with(|| {
                        let idx = nodes.len();
                        nodes.push(inst);
                        by_def.entry(inst.def_id()).or_default().push(idx);
                        if matches!(inst.def, InstanceKind::Shim(..))
                            && let Some(first_ty) = inst.args.types().next()
                            && let ty::Closure(cid, _) = *first_ty.kind()
                        {
                            by_def.entry(cid).or_default().push(idx);
                        }
                        idx
                    });
                }
                MonoItem::Static(_) => {}
            }
        }
    }

    // Precompute outgoing edges once per mono node (O(N), avoiding O(T * N) tcx queries).
    let mut body_facts_cache: FxHashMap<LocalDefId, LocalBodyFacts> = FxHashMap::default();
    let mut node_edges: Vec<MonoNodeEdges> = Vec::with_capacity(nodes.len());
    for &inst in &nodes {
        let mut edge = MonoNodeEdges::default();
        let inst_did = inst.def_id();
        if tcx.is_foreign_item(inst_did) && !is_stdlib_crate(tcx, inst_did.krate) {
            edge.opaque_hazard = true;
        }
        if !edge.opaque_hazard && mir_has_dynamic_or_indirect_hazard(tcx, inst) {
            edge.opaque_hazard = true;
        }
        if let InstanceKind::Item(did) = inst.def
            && let Some(local) = did.as_local()
        {
            let facts = scan_local_body_cached(tcx, local, &mut body_facts_cache);
            if facts.has_inline_asm {
                edge.opaque_hazard = true;
            }
            edge.ext_defs.extend(facts.const_refs.iter().copied());
            edge.statics.extend(facts.static_refs.iter().copied());
        }
        match tcx.items_of_instance((inst, CollectionMode::UsedItems)) {
            Ok((used, _)) => {
                for item in used {
                    match item.node {
                        MonoItem::Fn(child) => {
                            if let Some(&v) = inst_to_id.get(&child) {
                                edge.fn_nodes.push(v);
                            } else {
                                let did = child.def_id();
                                edge.ext_defs.push(did);
                                // Fail closed across non-stdlib crate boundaries: a non-local
                                // `.rlib` function whose body is not monomorphized in this crate
                                // (or foreign item) can have transitive edges invisible here.
                                if !is_stdlib_crate(tcx, did.krate) {
                                    edge.opaque_hazard = true;
                                }
                            }
                        }
                        MonoItem::Static(sdid) => {
                            edge.statics.push(sdid);
                            if tcx.is_foreign_item(sdid) && !is_stdlib_crate(tcx, sdid.krate) {
                                edge.opaque_hazard = true;
                            }
                        }
                        MonoItem::GlobalAsm(_) => {
                            edge.opaque_hazard = true;
                        }
                    }
                }
            }
            Err(_) => {
                edge.opaque_hazard = true;
            }
        }
        node_edges.push(edge);
    }

    let cwd = std::env::current_dir().ok();
    let mut sf_cache = SourceFileCache::new(tcx, cwd.as_deref());
    let mut def_key_cache: FxHashMap<DefId, String> = FxHashMap::default();
    let mut static_edges_cache: FxHashMap<DefId, StaticEdges> = FxHashMap::default();
    let mut always_run_set: BTreeSet<String> = BTreeSet::new();
    let mut file_map: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut def_map: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    // Per-test BFS over precomputed integer adjacency lists using a generation stamp.
    let mut visit_stamp: Vec<u32> = vec![0; nodes.len()];
    let mut current_stamp: u32 = 0;
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut static_queue: VecDeque<DefId> = VecDeque::new();
    let mut visited_statics: FxHashSet<DefId> = FxHashSet::default();
    let mut recorded_defs: FxHashSet<DefId> = FxHashSet::default();

    for desc in &descriptors {
        current_stamp = current_stamp.wrapping_add(1);
        if current_stamp == 0 {
            visit_stamp.fill(0);
            current_stamp = 1;
        }
        queue.clear();
        static_queue.clear();
        visited_statics.clear();
        recorded_defs.clear();

        // Always map the test descriptor's callsite file to this test.
        for file in sf_cache.def_files(desc.desc_local.to_def_id()) {
            file_map.entry(file).or_default().insert(desc.name.clone());
        }

        let mut test_always_run = false;
        if let Some(seeds) = by_def.get(&desc.entry_def)
            && !seeds.is_empty()
        {
            for &seed in seeds {
                if visit_stamp[seed] != current_stamp {
                    visit_stamp[seed] = current_stamp;
                    queue.push_back(seed);
                }
            }
        } else {
            test_always_run = true;
        }

        let mut record_def = |did: DefId,
                              sf_cache: &mut SourceFileCache<'_>,
                              def_key_cache: &mut FxHashMap<DefId, String>| {
            if is_stdlib_crate(tcx, did.krate) || !recorded_defs.insert(did) {
                return;
            }
            let key = cached_def_path(tcx, did, def_key_cache);
            def_map.entry(key).or_default().insert(desc.name.clone());
            for file in sf_cache.def_files(did) {
                file_map.entry(file).or_default().insert(desc.name.clone());
            }
            // Link closures/coroutines to their enclosing local fn so body-level lookups match.
            if let Some(mut cur) = did.as_local()
                && matches!(
                    tcx.def_kind(cur),
                    DefKind::Closure | DefKind::SyntheticCoroutineBody
                )
            {
                while let Some(parent) = tcx.opt_local_parent(cur) {
                    let p_did = parent.to_def_id();
                    if recorded_defs.insert(p_did) {
                        let p_key = cached_def_path(tcx, p_did, def_key_cache);
                        def_map.entry(p_key).or_default().insert(desc.name.clone());
                        for file in sf_cache.def_files(p_did) {
                            file_map.entry(file).or_default().insert(desc.name.clone());
                        }
                    }
                    if !matches!(
                        tcx.def_kind(parent),
                        DefKind::Closure | DefKind::SyntheticCoroutineBody
                    ) {
                        break;
                    }
                    cur = parent;
                }
            }
        };

        while !queue.is_empty() || !static_queue.is_empty() {
            while let Some(u) = queue.pop_front() {
                let edges = &node_edges[u];
                if edges.opaque_hazard {
                    test_always_run = true;
                }
                if let InstanceKind::Item(did) = nodes[u].def {
                    record_def(did, &mut sf_cache, &mut def_key_cache);
                }
                for &ext_did in &edges.ext_defs {
                    record_def(ext_did, &mut sf_cache, &mut def_key_cache);
                }
                for &sdid in &edges.statics {
                    if visited_statics.insert(sdid) {
                        static_queue.push_back(sdid);
                    }
                }
                for &v in &edges.fn_nodes {
                    if visit_stamp[v] != current_stamp {
                        visit_stamp[v] = current_stamp;
                        queue.push_back(v);
                    }
                }
            }

            while let Some(sdid) = static_queue.pop_front() {
                record_def(sdid, &mut sf_cache, &mut def_key_cache);
                let se = static_edges_cache.entry(sdid).or_insert_with(|| {
                    compute_static_edges(tcx, sdid, &inst_to_id)
                });
                if se.opaque_hazard {
                    test_always_run = true;
                }
                for &ext_did in &se.ext_defs {
                    record_def(ext_did, &mut sf_cache, &mut def_key_cache);
                }
                for &next_s in &se.statics {
                    if visited_statics.insert(next_s) {
                        static_queue.push_back(next_s);
                    }
                }
                for &v in &se.fn_nodes {
                    if visit_stamp[v] != current_stamp {
                        visit_stamp[v] = current_stamp;
                        queue.push_back(v);
                    }
                }
            }
        }

        if test_always_run {
            always_run_set.insert(desc.name.clone());
        }
    }

    TestGraph {
        version: TEST_GRAPH_VERSION,
        crate_name,
        all_tests,
        always_run: always_run_set.into_iter().collect(),
        file_to_tests: file_map
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect(),
        def_to_tests: def_map
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect(),
        global_fallback_reason: None,
    }
}

fn fallback_graph(
    crate_name: String,
    all_tests: Vec<String>,
    reason: impl Into<String>,
) -> TestGraph {
    TestGraph {
        version: TEST_GRAPH_VERSION,
        crate_name,
        all_tests,
        always_run: Vec::new(),
        file_to_tests: BTreeMap::new(),
        def_to_tests: BTreeMap::new(),
        global_fallback_reason: Some(reason.into()),
    }
}

// ---------------------------------------------------------------------------
// Test harness & `TestDescAndFn` descriptor discovery
// ---------------------------------------------------------------------------

struct ParsedTestDesc {
    name: String,
    entry_def: DefId,
    desc_local: LocalDefId,
}

fn discover_test_descriptors(tcx: TyCtxt<'_>) -> Result<Vec<ParsedTestDesc>, String> {
    let Some((entry_did, _)) = tcx.entry_fn(()) else {
        return Err("missing test harness entry_fn".to_owned());
    };
    let Some(entry_local) = entry_did.as_local() else {
        return Err("non-local test harness entry_fn".to_owned());
    };
    let Some(entry_body) = tcx.hir_maybe_body_owned_by(entry_local) else {
        return Err("missing test harness entry_fn HIR body".to_owned());
    };
    if !tcx.has_typeck_results(entry_local) {
        return Err("missing test harness entry_fn typeck results".to_owned());
    }
    let entry_types = tcx.typeck(entry_local);
    if entry_types.hir_owner != entry_body.value.hir_id.owner {
        return Err("mismatched test harness typeck owner".to_owned());
    }

    let mut entry_scan = EntryHarnessVisitor {
        tcx,
        types: entry_types,
        saw_static_libtest_main: false,
        error: None,
        desc_locals: Vec::new(),
        seen_descs: FxHashSet::default(),
        seen_containers: FxHashSet::default(),
    };
    entry_scan.visit_body(entry_body);
    if let Some(err) = entry_scan.error {
        return Err(err);
    }
    if !entry_scan.saw_static_libtest_main {
        return Err("non-standard test harness (custom entry_fn)".to_owned());
    }

    // Fail closed if `TestDescAndFn` descriptors exist in the crate but were not
    // discovered directly from the harness entry (e.g. indirect registration).
    if entry_scan.desc_locals.is_empty() {
        for local_did in tcx.hir_crate_items(()).definitions() {
            if matches!(
                tcx.def_kind(local_did),
                DefKind::Const | DefKind::Static { .. }
            ) && is_test_desc_and_fn_type(tcx, local_did.to_def_id())
            {
                return Err("test descriptors not referenced directly by test harness".to_owned());
            }
        }
    }

    let mut parsed = Vec::with_capacity(entry_scan.desc_locals.len());
    for desc_local in entry_scan.desc_locals {
        parsed.push(parse_test_descriptor(tcx, desc_local)?);
    }
    Ok(parsed)
}

struct EntryHarnessVisitor<'tcx> {
    tcx: TyCtxt<'tcx>,
    types: &'tcx ty::TypeckResults<'tcx>,
    saw_static_libtest_main: bool,
    error: Option<String>,
    desc_locals: Vec<LocalDefId>,
    seen_descs: FxHashSet<LocalDefId>,
    seen_containers: FxHashSet<LocalDefId>,
}

impl<'tcx> EntryHarnessVisitor<'tcx> {
    fn visit_desc_container(&mut self, local: LocalDefId) {
        if !self.seen_containers.insert(local) {
            return;
        }
        let Some(body) = self.tcx.hir_maybe_body_owned_by(local) else {
            self.error = Some("missing test descriptor slice body".to_owned());
            return;
        };
        if !self.tcx.has_typeck_results(local) {
            self.error = Some("missing test descriptor slice typeck".to_owned());
            return;
        }
        let types = self.tcx.typeck(local);
        if types.hir_owner != body.value.hir_id.owner {
            self.error = Some("mismatched test descriptor slice typeck owner".to_owned());
            return;
        }
        let prev_types = std::mem::replace(&mut self.types, types);
        self.visit_body(body);
        self.types = prev_types;
    }
}

impl<'tcx> Visitor<'tcx> for EntryHarnessVisitor<'tcx> {
    fn visit_expr(&mut self, expr: &'tcx hir::Expr<'tcx>) {
        if self.error.is_some() {
            return;
        }
        match &expr.kind {
            hir::ExprKind::Call(callee, _) => {
                if let Some((krate, name)) = resolve_item_name(self.tcx, self.types, callee)
                    && krate == "test"
                {
                    match name.as_str() {
                        "test_main_static"
                        | "test_main_static_abort"
                        | "test_main_env_args"
                        | "test_main_env_args_abort" => {
                            self.saw_static_libtest_main = true;
                        }
                        "test_main" => {
                            self.error = Some("dynamic test::test_main harness".to_owned());
                            return;
                        }
                        _ => {
                            self.error =
                                Some(format!("unexpected call `test::{name}` in harness entry"));
                            return;
                        }
                    }
                } else {
                    self.error = Some("non-standard call in test harness entry_fn".to_owned());
                    return;
                }
            }
            hir::ExprKind::Path(qpath) => {
                if let Res::Def(DefKind::Const | DefKind::Static { .. }, did) =
                    self.types.qpath_res(qpath, expr.hir_id)
                {
                    if let Some(local) = did.as_local() {
                        if is_test_desc_and_fn_type(self.tcx, did) {
                            if self.seen_descs.insert(local) {
                                self.desc_locals.push(local);
                            }
                        } else if is_test_desc_container_type(self.tcx, did) {
                            self.visit_desc_container(local);
                        }
                    } else if is_test_desc_and_fn_type(self.tcx, did)
                        || is_test_desc_container_type(self.tcx, did)
                    {
                        self.error = Some("external TestDescAndFn in harness entry".to_owned());
                        return;
                    }
                }
            }
            _ => {}
        }
        intravisit::walk_expr(self, expr);
    }
}

fn parse_test_descriptor(
    tcx: TyCtxt<'_>,
    desc_local: LocalDefId,
) -> Result<ParsedTestDesc, String> {
    let Some(body) = tcx.hir_maybe_body_owned_by(desc_local) else {
        return Err(format!(
            "missing HIR body for test descriptor `{}`",
            qualified_def_path(tcx, desc_local.to_def_id())
        ));
    };
    if !tcx.has_typeck_results(desc_local) {
        return Err(format!(
            "missing typeck results for test descriptor `{}`",
            qualified_def_path(tcx, desc_local.to_def_id())
        ));
    }
    let types = tcx.typeck(desc_local);
    if types.hir_owner != body.value.hir_id.owner {
        return Err("mismatched typeck owner for test descriptor".to_owned());
    }
    let mut visitor = TestDescVisitor {
        tcx,
        types,
        name: None,
        entry_def: None,
        error: None,
    };
    visitor.visit_body(body);
    if let Some(err) = visitor.error {
        return Err(err);
    }
    let name = visitor
        .name
        .ok_or_else(|| "missing StaticTestName in test descriptor".to_owned())?;
    let entry_def = visitor
        .entry_def
        .ok_or_else(|| format!("missing StaticTestFn entry for test `{name}`"))?;
    Ok(ParsedTestDesc {
        name,
        entry_def,
        desc_local,
    })
}

struct TestDescVisitor<'tcx> {
    tcx: TyCtxt<'tcx>,
    types: &'tcx ty::TypeckResults<'tcx>,
    name: Option<String>,
    entry_def: Option<DefId>,
    error: Option<String>,
}

impl<'tcx> Visitor<'tcx> for TestDescVisitor<'tcx> {
    fn visit_expr(&mut self, expr: &'tcx hir::Expr<'tcx>) {
        if self.error.is_some() {
            return;
        }
        if let hir::ExprKind::Call(callee, args) = expr.kind
            && let Some((krate, ctor_name)) = resolve_item_name(self.tcx, self.types, callee)
            && krate == "test"
        {
            match ctor_name.as_str() {
                "StaticTestName" => {
                    if args.len() == 1
                        && let hir::ExprKind::Lit(lit) = peel_single_expr_block(&args[0]).kind
                        && let LitKind::Str(sym, _) = lit.node
                    {
                        self.name = Some(sym.as_str().to_owned());
                    } else {
                        self.error = Some("non-literal StaticTestName argument".to_owned());
                    }
                    return;
                }
                "StaticTestFn" | "StaticBenchFn" | "StaticBenchAsTestFn" => {
                    if args.len() == 1 {
                        let arg = peel_single_expr_block(&args[0]);
                        match &arg.kind {
                            hir::ExprKind::Closure(c) => {
                                self.entry_def = Some(c.def_id.to_def_id());
                            }
                            hir::ExprKind::Path(qpath) => {
                                if let Res::Def(DefKind::Fn | DefKind::AssocFn, fn_did) =
                                    self.types.qpath_res(qpath, arg.hir_id)
                                {
                                    self.entry_def = Some(fn_did);
                                } else {
                                    self.error = Some(format!(
                                        "unresolved `{ctor_name}` target path"
                                    ));
                                }
                            }
                            _ => {
                                self.error = Some(format!(
                                    "unsupported `{ctor_name}` argument expression"
                                ));
                            }
                        }
                    } else {
                        self.error = Some(format!("unexpected `{ctor_name}` arity"));
                    }
                    return;
                }
                other if other.starts_with("Dyn") => {
                    self.error = Some(format!("dynamic test descriptor `{other}`"));
                    return;
                }
                _ => {}
            }
        }
        intravisit::walk_expr(self, expr);
    }
}

fn peel_single_expr_block<'tcx>(mut expr: &'tcx hir::Expr<'tcx>) -> &'tcx hir::Expr<'tcx> {
    while let hir::ExprKind::Block(block, _) = expr.kind
        && block.stmts.is_empty()
        && let Some(tail) = block.expr
    {
        expr = tail;
    }
    expr
}

fn resolve_item_name<'tcx>(
    tcx: TyCtxt<'tcx>,
    types: &'tcx ty::TypeckResults<'tcx>,
    callee: &'tcx hir::Expr<'tcx>,
) -> Option<(String, String)> {
    let hir::ExprKind::Path(qpath) = &callee.kind else {
        return None;
    };
    let Res::Def(kind, did) = types.qpath_res(qpath, callee.hir_id) else {
        return None;
    };
    let item_did = match kind {
        DefKind::Ctor(..) => tcx.parent(did),
        _ => did,
    };
    let krate = tcx.crate_name(item_did.krate).as_str().to_owned();
    let name = tcx.opt_item_name(item_did)?.as_str().to_owned();
    Some((krate, name))
}

fn is_test_desc_and_fn_type(tcx: TyCtxt<'_>, did: DefId) -> bool {
    let ty = tcx.type_of(did).skip_binder().peel_refs();
    matches!(
        *ty.kind(),
        ty::Adt(adt, _)
            if tcx.crate_name(adt.did().krate).as_str() == "test"
                && tcx
                    .opt_item_name(adt.did())
                    .is_some_and(|s| s.as_str() == "TestDescAndFn")
    )
}

fn is_test_desc_container_type(tcx: TyCtxt<'_>, did: DefId) -> bool {
    let mut ty = tcx.type_of(did).skip_binder();
    loop {
        ty = ty.peel_refs();
        match *ty.kind() {
            ty::Slice(inner) | ty::Array(inner, _) => ty = inner,
            ty::Adt(adt, _) => {
                return tcx.crate_name(adt.did().krate).as_str() == "test"
                    && tcx
                        .opt_item_name(adt.did())
                        .is_some_and(|s| s.as_str() == "TestDescAndFn");
            }
            _ => return false,
        }
    }
}

// ---------------------------------------------------------------------------
// Crate-wide hazards, static/const allocation traversal, & local body scans
// ---------------------------------------------------------------------------

fn ty_contains_fnptr_or_dynamic<'tcx>(ty: ty::Ty<'tcx>, depth: usize) -> bool {
    if depth > 16 {
        return true;
    }
    match *ty.kind() {
        ty::FnPtr(..) | ty::Dynamic(..) => true,
        ty::Closure(_, args) => ty_contains_fnptr_or_dynamic(args.as_closure().tupled_upvars_ty(), depth + 1),
        ty::Coroutine(_, args) => {
            ty_contains_fnptr_or_dynamic(args.as_coroutine().tupled_upvars_ty(), depth + 1)
        }
        ty::CoroutineClosure(_, args) => {
            ty_contains_fnptr_or_dynamic(args.as_coroutine_closure().tupled_upvars_ty(), depth + 1)
        }
        ty::Ref(_, inner, _) | ty::RawPtr(inner, _) | ty::Slice(inner) | ty::Array(inner, _) => {
            ty_contains_fnptr_or_dynamic(inner, depth + 1)
        }
        ty::Tuple(elems) => elems.iter().any(|t| ty_contains_fnptr_or_dynamic(t, depth + 1)),
        ty::Adt(_, args) => args.types().any(|t| ty_contains_fnptr_or_dynamic(t, depth + 1)),
        _ => false,
    }
}

fn mir_has_dynamic_or_indirect_hazard<'tcx>(tcx: TyCtxt<'tcx>, inst: Instance<'tcx>) -> bool {
    match inst.def {
        InstanceKind::Virtual(..) => return true,
        InstanceKind::Shim(ty::ShimKind::FnPtr(_, ty)) => {
            return ty_contains_fnptr_or_dynamic(ty, 0);
        }
        InstanceKind::Shim(ty::ShimKind::DropGlue(_, Some(ty))) => {
            return ty_contains_fnptr_or_dynamic(ty, 0);
        }
        InstanceKind::Shim(..) => {
            if inst.args.types().any(|t| ty_contains_fnptr_or_dynamic(t, 0)) {
                return true;
            }
            return false;
        }
        InstanceKind::Item(did) => {
            if is_stdlib_crate(tcx, did.krate) {
                // Stdlib generics instantiated with `fn(...)` or `dyn Trait` (e.g.
                // `Option::map(f)`, `Iterator::map(&dyn Fn)`, `Argument::new_display::<&dyn Display>`)
                // execute the indirect/virtual dispatch inside stdlib MIR -> fail closed!
                return tcx.def_kind(did) != DefKind::Closure
                    && inst.args.types().any(|t| ty_contains_fnptr_or_dynamic(t, 0));
            }
            if !tcx.is_mir_available(did) {
                return false;
            }
        }
        _ => return false,
    }
    let body = tcx.instance_mir(inst.def);
    let env = TypingEnv::fully_monomorphized();
    for bb in body.basic_blocks.iter() {
        match &bb.terminator().kind {
            TerminatorKind::Call { func, .. } | TerminatorKind::TailCall { func, .. } => {
                let raw_ty = func.ty(&body.local_decls, tcx);
                let Ok(call_ty) = inst.try_instantiate_mir_and_normalize_erasing_regions(
                    tcx,
                    env,
                    ty::EarlyBinder::bind(tcx, raw_ty),
                ) else {
                    return true;
                };
                match *call_ty.kind() {
                    ty::FnPtr(..) => return true,
                    ty::FnDef(callee_did, callee_args) => {
                        let args = tcx.instantiate_bound_regions_with_erased(callee_args);
                        if let Ok(Some(resolved)) =
                            Instance::try_resolve(tcx, env, callee_did, args)
                        {
                            if matches!(resolved.def, InstanceKind::Virtual(..))
                                || matches!(
                                    resolved.def,
                                    InstanceKind::Shim(ty::ShimKind::FnPtr(_, ty))
                                        if ty_contains_fnptr_or_dynamic(ty, 0)
                                )
                            {
                                return true;
                            }
                        } else if !is_stdlib_crate(tcx, callee_did.krate) {
                            return true;
                        }
                    }
                    _ => return true,
                }
            }
            TerminatorKind::InlineAsm { .. } => return true,
            _ => {}
        }
    }
    false
}

fn check_crate_wide_hazards(tcx: TyCtxt<'_>) -> Option<String> {
    for &cnum in tcx.crates(()) {
        if is_stdlib_crate(tcx, cnum) {
            continue;
        }
        let name = tcx.crate_name(cnum);
        let s = name.as_str();
        if matches!(s, "ctor" | "dtor" | "inventory" | "linkme" | "typetag" | "static_init")
            || s.starts_with("ctor_")
            || s.starts_with("inventory_")
            || s.starts_with("linkme_")
            || s.starts_with("static_init_")
        {
            return Some(format!(
                "upstream dependency `{s}` uses linker-section registration"
            ));
        }
        for (sym, _) in tcx.exported_non_generic_symbols(cnum) {
            let did = match sym {
                rustc_middle::middle::exported_symbols::ExportedSymbol::NonGeneric(did) => *did,
                rustc_middle::middle::exported_symbols::ExportedSymbol::Generic(did, _) => *did,
                _ => continue,
            };
            if tcx.def_kind(did).has_codegen_attrs() {
                let attrs = tcx.codegen_fn_attrs(did);
                if attrs
                    .flags
                    .intersects(CodegenFnAttrFlags::USED_LINKER | CodegenFnAttrFlags::USED_COMPILER)
                    || attrs.link_section.is_some()
                {
                    return Some(format!(
                        "upstream dependency `{s}` exports #[used]/#[link_section] item"
                    ));
                }
            }
        }
    }
    for local_did in tcx.hir_crate_items(()).definitions() {
        let kind = tcx.def_kind(local_did);
        if kind == DefKind::GlobalAsm {
            return Some("crate contains global_asm!".to_owned());
        }
        if kind.has_codegen_attrs() {
            let attrs = tcx.codegen_fn_attrs(local_did);
            if attrs
                .flags
                .intersects(CodegenFnAttrFlags::USED_LINKER | CodegenFnAttrFlags::USED_COMPILER)
            {
                return Some(format!(
                    "crate contains #[used] item `{}`",
                    qualified_def_path(tcx, local_did.to_def_id())
                ));
            }
            if attrs.link_section.is_some() {
                return Some(format!(
                    "crate contains #[link_section] item `{}`",
                    qualified_def_path(tcx, local_did.to_def_id())
                ));
            }
        }
    }
    None
}

#[derive(Default)]
struct MonoNodeEdges {
    fn_nodes: Vec<usize>,
    ext_defs: Vec<DefId>,
    statics: Vec<DefId>,
    opaque_hazard: bool,
}

#[derive(Default)]
struct StaticEdges {
    fn_nodes: Vec<usize>,
    ext_defs: Vec<DefId>,
    statics: Vec<DefId>,
    opaque_hazard: bool,
}

fn compute_static_edges<'tcx>(
    tcx: TyCtxt<'tcx>,
    sdid: DefId,
    inst_to_id: &FxHashMap<Instance<'tcx>, usize>,
) -> StaticEdges {
    let mut out = StaticEdges::default();
    if tcx.is_foreign_item(sdid) {
        out.opaque_hazard = !is_stdlib_crate(tcx, sdid.krate);
        return out;
    }
    let Ok(alloc) = tcx.eval_static_initializer(sdid) else {
        if !is_stdlib_crate(tcx, sdid.krate) {
            out.opaque_hazard = true;
        }
        return out;
    };
    let mut visited_allocs: FxHashSet<AllocId> = FxHashSet::default();
    let mut alloc_fns: Vec<Instance<'tcx>> = Vec::new();
    let mut alloc_statics: Vec<DefId> = Vec::new();
    collect_alloc_targets(tcx, alloc, &mut visited_allocs, &mut alloc_fns, &mut alloc_statics);
    for inst in alloc_fns {
        if let Some(&v) = inst_to_id.get(&inst) {
            out.fn_nodes.push(v);
        } else {
            let did = inst.def_id();
            out.ext_defs.push(did);
            if !is_stdlib_crate(tcx, did.krate) {
                out.opaque_hazard = true;
            }
        }
    }
    out.statics = alloc_statics;
    out
}

fn collect_alloc_targets<'tcx>(
    tcx: TyCtxt<'tcx>,
    alloc: ConstAllocation<'tcx>,
    visited_allocs: &mut FxHashSet<AllocId>,
    out_fns: &mut Vec<Instance<'tcx>>,
    out_statics: &mut Vec<DefId>,
) {
    for &(_offset, prov) in alloc.inner().provenance().ptrs().iter() {
        let aid = prov.alloc_id();
        if !visited_allocs.insert(aid) {
            continue;
        }
        match tcx.global_alloc(aid) {
            GlobalAlloc::Function { instance } => out_fns.push(instance),
            GlobalAlloc::Static(did) => out_statics.push(did),
            GlobalAlloc::Memory(sub) => {
                collect_alloc_targets(tcx, sub, visited_allocs, out_fns, out_statics);
            }
            GlobalAlloc::VTable(ty, dyn_ty) => {
                let principal = dyn_ty
                    .principal()
                    .map(|p| tcx.instantiate_bound_regions_with_erased(p));
                let vtable_alloc_id = tcx.vtable_allocation((ty, principal));
                if visited_allocs.insert(vtable_alloc_id) {
                    let vtable_alloc = tcx.global_alloc(vtable_alloc_id).unwrap_memory();
                    collect_alloc_targets(tcx, vtable_alloc, visited_allocs, out_fns, out_statics);
                }
            }
            GlobalAlloc::TypeId { .. } => {}
        }
    }
}

#[derive(Clone, Default)]
struct LocalBodyFacts {
    has_inline_asm: bool,
    const_refs: Vec<DefId>,
    static_refs: Vec<DefId>,
}

fn scan_local_body_cached<'a>(
    tcx: TyCtxt<'_>,
    local_did: LocalDefId,
    cache: &'a mut FxHashMap<LocalDefId, LocalBodyFacts>,
) -> &'a LocalBodyFacts {
    cache.entry(local_did).or_insert_with(|| {
        let Some(body) = tcx.hir_maybe_body_owned_by(local_did) else {
            return LocalBodyFacts::default();
        };
        let types = tcx
            .has_typeck_results(local_did)
            .then(|| tcx.typeck(local_did))
            .filter(|t| t.hir_owner == body.value.hir_id.owner);
        let mut visitor = LocalBodyVisitor {
            types,
            has_inline_asm: false,
            const_refs: FxHashSet::default(),
            static_refs: FxHashSet::default(),
        };
        visitor.visit_body(body);
        LocalBodyFacts {
            has_inline_asm: visitor.has_inline_asm,
            const_refs: visitor.const_refs.into_iter().collect(),
            static_refs: visitor.static_refs.into_iter().collect(),
        }
    })
}

struct LocalBodyVisitor<'tcx> {
    types: Option<&'tcx ty::TypeckResults<'tcx>>,
    has_inline_asm: bool,
    const_refs: FxHashSet<DefId>,
    static_refs: FxHashSet<DefId>,
}

impl<'tcx> Visitor<'tcx> for LocalBodyVisitor<'tcx> {
    fn visit_expr(&mut self, expr: &'tcx hir::Expr<'tcx>) {
        match &expr.kind {
            hir::ExprKind::InlineAsm(..) => self.has_inline_asm = true,
            hir::ExprKind::Path(qpath) => {
                if let Some(types) = self.types {
                    match types.qpath_res(qpath, expr.hir_id) {
                        Res::Def(DefKind::Const | DefKind::AssocConst, did) => {
                            self.const_refs.insert(did);
                        }
                        Res::Def(DefKind::Static { .. }, did) => {
                            self.static_refs.insert(did);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        intravisit::walk_expr(self, expr);
    }

    fn visit_path(&mut self, path: &hir::Path<'tcx>, _id: hir::HirId) {
        match path.res {
            Res::Def(DefKind::Const | DefKind::AssocConst, did) => {
                self.const_refs.insert(did);
            }
            Res::Def(DefKind::Static { .. }, did) => {
                self.static_refs.insert(did);
            }
            _ => {}
        }
        intravisit::walk_path(self, path);
    }
}

// ---------------------------------------------------------------------------
// Warm delta HIR scanner & monotonic graph updater
// ---------------------------------------------------------------------------

struct DeltaObservation {
    impacted_tests: Vec<String>,
    callees: Vec<(String, Vec<String>)>,
    force_always_run: bool,
}

fn impacted_tests_for_local(
    tcx: TyCtxt<'_>,
    graph: &TestGraph,
    local_did: LocalDefId,
    def_key_cache: &mut FxHashMap<DefId, String>,
) -> Vec<String> {
    let mut tests: BTreeSet<String> = BTreeSet::new();
    let key = cached_def_path(tcx, local_did.to_def_id(), def_key_cache);
    if let Some(list) = graph.def_to_tests.get(&key) {
        tests.extend(list.iter().cloned());
    }
    if matches!(
        tcx.def_kind(local_did),
        DefKind::Closure | DefKind::SyntheticCoroutineBody
    ) {
        let mut cur = local_did;
        while let Some(parent) = tcx.opt_local_parent(cur) {
            let p_key = cached_def_path(tcx, parent.to_def_id(), def_key_cache);
            if let Some(list) = graph.def_to_tests.get(&p_key) {
                tests.extend(list.iter().cloned());
            }
            if !matches!(
                tcx.def_kind(parent),
                DefKind::Closure | DefKind::SyntheticCoroutineBody
            ) {
                break;
            }
            cur = parent;
        }
    }
    tests.into_iter().collect()
}

struct DeltaBodyScan<'tcx> {
    tcx: TyCtxt<'tcx>,
    types: &'tcx ty::TypeckResults<'tcx>,
    owner: DefId,
    callees: FxHashSet<DefId>,
    force_always_run: bool,
}

impl<'tcx> DeltaBodyScan<'tcx> {
    fn resolve_assoc_callee(&mut self, did: DefId, args: ty::GenericArgs<'tcx>) {
        let env = TypingEnv::post_analysis(self.tcx, self.owner);
        match Instance::try_resolve(self.tcx, env, did, args) {
            Ok(Some(inst)) => match inst.def {
                InstanceKind::Item(resolved) => {
                    self.callees.insert(resolved);
                }
                InstanceKind::Intrinsic(_) => {}
                InstanceKind::Virtual(..) => {
                    self.force_always_run = true;
                }
                _ => {
                    let rdid = inst.def_id();
                    if !is_stdlib_crate(self.tcx, rdid.krate) {
                        self.force_always_run = true;
                    }
                }
            },
            _ => {
                self.force_always_run = true;
            }
        }
    }
}

fn collect_non_stdlib_drop_dtors<'tcx>(
    tcx: TyCtxt<'tcx>,
    env: TypingEnv<'tcx>,
    ty: ty::Ty<'tcx>,
    out_callees: &mut FxHashSet<DefId>,
    force_always_run: &mut bool,
    seen_adts: &mut FxHashSet<DefId>,
    depth: usize,
) {
    if *force_always_run || depth > 12 {
        if depth > 12 {
            *force_always_run = true;
        }
        return;
    }
    if !ty.needs_drop(tcx, env) {
        return;
    }
    match *ty.kind() {
        ty::Dynamic(..) | ty::Param(..) | ty::Alias(..) => {
            *force_always_run = true;
        }
        ty::Adt(adt, args) => {
            if let Some(dtor) = adt.destructor(tcx)
                && !is_stdlib_crate(tcx, dtor.did.krate)
            {
                out_callees.insert(dtor.did);
            }
            for arg_ty in args.types() {
                collect_non_stdlib_drop_dtors(tcx, env, arg_ty, out_callees, force_always_run, seen_adts, depth + 1);
            }
            if !is_stdlib_crate(tcx, adt.did().krate) && seen_adts.insert(adt.did()) {
                for field in adt.all_fields() {
                    let fty = field.ty(tcx, args).skip_norm_wip();
                    collect_non_stdlib_drop_dtors(tcx, env, fty, out_callees, force_always_run, seen_adts, depth + 1);
                }
            }
        }
        ty::Tuple(elems) => {
            for elem in elems {
                collect_non_stdlib_drop_dtors(tcx, env, elem, out_callees, force_always_run, seen_adts, depth + 1);
            }
        }
        ty::Array(inner, _) | ty::Slice(inner) => {
            collect_non_stdlib_drop_dtors(tcx, env, inner, out_callees, force_always_run, seen_adts, depth + 1);
        }
        _ => {}
    }
}

impl<'tcx> Visitor<'tcx> for DeltaBodyScan<'tcx> {
    fn visit_expr(&mut self, expr: &'tcx hir::Expr<'tcx>) {
        if self.force_always_run {
            return;
        }
        // Fail closed on overloaded `Deref`/`DerefMut` coercions introduced in a warm edit.
        for adj in self.types.expr_adjustments(expr) {
            if matches!(adj.kind, Adjust::Deref(DerefAdjustKind::Overloaded(_))) {
                self.force_always_run = true;
                return;
            }
        }
        // Record any non-stdlib custom `Drop::drop` destructor reachable from constructed/referenced
        // values so a newly added `let _g = Guard;` promotes impacted tests to `always_run`.
        if let Some(expr_ty) = self.types.expr_ty_opt(expr) {
            let env = TypingEnv::post_analysis(self.tcx, self.owner);
            let mut seen_adts = FxHashSet::default();
            collect_non_stdlib_drop_dtors(
                self.tcx,
                env,
                expr_ty,
                &mut self.callees,
                &mut self.force_always_run,
                &mut seen_adts,
                0,
            );
            if self.force_always_run {
                return;
            }
        }
        match &expr.kind {
            hir::ExprKind::InlineAsm(..) => {
                self.force_always_run = true;
                return;
            }
            hir::ExprKind::Closure(c) => {
                self.callees.insert(c.def_id.to_def_id());
            }
            hir::ExprKind::Call(callee, _) => {
                match self.types.expr_ty_opt(callee).map(|t| t.peel_refs().kind()) {
                    Some(ty::FnDef(did, _)) => {
                        let did = *did;
                        match self.tcx.def_kind(did) {
                            DefKind::Ctor(..) => {}
                            DefKind::AssocFn => {
                                if let hir::ExprKind::Path(qpath) = &callee.kind
                                    && matches!(
                                        self.types.qpath_res(qpath, callee.hir_id),
                                        Res::Def(..)
                                    )
                                {
                                    self.resolve_assoc_callee(
                                        did,
                                        self.types.node_args(callee.hir_id),
                                    );
                                } else {
                                    self.force_always_run = true;
                                    return;
                                }
                            }
                            _ => {
                                self.callees.insert(did);
                            }
                        }
                    }
                    Some(ty::Closure(did, _)) => {
                        self.callees.insert(*did);
                    }
                    _ => {
                        self.force_always_run = true;
                        return;
                    }
                }
            }
            hir::ExprKind::MethodCall(..) => {
                if let Some(did) = self.types.type_dependent_def_id(expr.hir_id) {
                    self.resolve_assoc_callee(did, self.types.node_args(expr.hir_id));
                } else {
                    self.force_always_run = true;
                    return;
                }
            }
            hir::ExprKind::Path(qpath) => match self.types.qpath_res(qpath, expr.hir_id) {
                Res::Def(DefKind::AssocFn, did) => {
                    self.resolve_assoc_callee(did, self.types.node_args(expr.hir_id));
                }
                Res::Def(
                    DefKind::Fn
                    | DefKind::Static { .. }
                    | DefKind::Const
                    | DefKind::AssocConst,
                    did,
                ) => {
                    self.callees.insert(did);
                }
                Res::Err => {
                    self.force_always_run = true;
                    return;
                }
                _ => {}
            },
            _ => {
                if let Some(did) = self.types.type_dependent_def_id(expr.hir_id)
                    && self.tcx.def_kind(did) == DefKind::AssocFn
                {
                    self.resolve_assoc_callee(did, self.types.node_args(expr.hir_id));
                }
            }
        }
        intravisit::walk_expr(self, expr);
    }
}

fn apply_delta_observations(graph: &mut TestGraph, observations: &[DeltaObservation]) -> bool {
    let mut always_run: BTreeSet<String> = graph.always_run.iter().cloned().collect();
    let mut mutated = false;

    for obs in observations {
        let mut promote: BTreeSet<&str> = BTreeSet::new();
        if obs.force_always_run {
            promote.extend(obs.impacted_tests.iter().map(String::as_str));
        }
        for (callee_key, callee_files) in &obs.callees {
            let missing: Vec<&str> = {
                let existing = graph.def_to_tests.get(callee_key);
                obs.impacted_tests
                    .iter()
                    .map(String::as_str)
                    .filter(|t| {
                        existing.is_none_or(|list| list.binary_search_by(|s| s.as_str().cmp(t)).is_err())
                    })
                    .collect()
            };
            if missing.is_empty() {
                continue;
            }
            let def_entry = graph.def_to_tests.entry(callee_key.clone()).or_default();
            for &t in &missing {
                insert_sorted_unique(def_entry, t);
                promote.insert(t);
            }
            for file in callee_files {
                let file_entry = graph.file_to_tests.entry(file.clone()).or_default();
                for &t in &missing {
                    insert_sorted_unique(file_entry, t);
                }
            }
            mutated = true;
        }
        for t in promote {
            if always_run.insert(t.to_owned()) {
                mutated = true;
            }
        }
    }

    if mutated {
        graph.always_run = always_run.into_iter().collect();
    }
    mutated
}

fn insert_sorted_unique(vec: &mut Vec<String>, item: &str) {
    if let Err(pos) = vec.binary_search_by(|s| s.as_str().cmp(item)) {
        vec.insert(pos, item.to_owned());
    }
}

// ---------------------------------------------------------------------------
// Path, DefId, & stdlib classification helpers
// ---------------------------------------------------------------------------

fn is_stdlib_crate(tcx: TyCtxt<'_>, krate: CrateNum) -> bool {
    krate != rustc_hir::def_id::LOCAL_CRATE
        && is_stdlib_crate_name(tcx.crate_name(krate).as_str())
}

fn is_stdlib_crate_name(name: &str) -> bool {
    matches!(
        name,
        "core"
            | "alloc"
            | "std"
            | "test"
            | "proc_macro"
            | "panic_unwind"
            | "panic_abort"
            | "unwind"
            | "compiler_builtins"
            | "std_detect"
            | "rustc_demangle"
    ) || name.starts_with("rustc_std_workspace_")
}

fn qualified_def_path(tcx: TyCtxt<'_>, did: DefId) -> String {
    let path = rustc_middle::ty::print::with_no_trimmed_paths!(tcx.def_path_str(did));
    if did.is_local() {
        let crate_name = tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE);
        if path.is_empty() {
            crate_name.as_str().to_owned()
        } else {
            format!("{crate_name}::{path}")
        }
    } else {
        path
    }
}

fn cached_def_path(
    tcx: TyCtxt<'_>,
    did: DefId,
    cache: &mut FxHashMap<DefId, String>,
) -> String {
    cache
        .entry(did)
        .or_insert_with(|| qualified_def_path(tcx, did))
        .clone()
}

fn resolve_session_path(cwd: Option<&Path>, raw: &Path) -> PathBuf {
    let joined = if raw.is_absolute() {
        raw.to_path_buf()
    } else if let Some(base) = cwd {
        base.join(raw)
    } else {
        raw.to_path_buf()
    };
    fs::canonicalize(&joined).unwrap_or(joined)
}

struct SourceFileCache<'tcx> {
    tcx: TyCtxt<'tcx>,
    cwd: Option<PathBuf>,
    by_start_pos: FxHashMap<BytePos, Option<String>>,
    in_changed: FxHashMap<BytePos, bool>,
}

impl<'tcx> SourceFileCache<'tcx> {
    fn new(tcx: TyCtxt<'tcx>, cwd: Option<&Path>) -> Self {
        Self {
            tcx,
            cwd: cwd.map(Path::to_path_buf),
            by_start_pos: FxHashMap::default(),
            in_changed: FxHashMap::default(),
        }
    }

    fn span_file_string(&mut self, span: Span) -> Option<String> {
        if span.is_dummy() {
            return None;
        }
        let sf = self.tcx.sess.source_map().lookup_source_file(span.lo());
        let start = sf.start_pos;
        if let Some(cached) = self.by_start_pos.get(&start) {
            return cached.clone();
        }
        let resolved = if is_stdlib_crate(self.tcx, sf.cnum) {
            None
        } else if let FileName::Real(real) = &sf.name {
            let remapped = sf
                .name
                .display(RemapPathScopeComponents::DEBUGINFO)
                .to_string_lossy()
                .into_owned();
            if remapped == "/whizzler-workspace"
                || remapped.starts_with("/whizzler-workspace/")
                || remapped.starts_with("/whizzler-workspace\\")
            {
                Some(remapped)
            } else if let Some(local) = real.local_path() {
                Some(
                    resolve_session_path(self.cwd.as_deref(), local)
                        .to_string_lossy()
                        .into_owned(),
                )
            } else if !remapped.is_empty() {
                Some(remapped)
            } else {
                None
            }
        } else {
            None
        };
        self.by_start_pos.insert(start, resolved.clone());
        resolved
    }

    fn def_files(&mut self, did: DefId) -> Vec<String> {
        let raw = self.tcx.def_span(did);
        let callsite = raw.source_callsite();
        let mut out = Vec::new();
        if let Some(f) = self.span_file_string(callsite) {
            out.push(f);
        }
        if raw != callsite
            && let Some(f) = self.span_file_string(raw)
            && !out.contains(&f)
        {
            out.push(f);
        }
        out
    }

    fn def_in_changed(&mut self, local_did: LocalDefId, changed: &FxHashSet<PathBuf>) -> bool {
        let span = self.tcx.def_span(local_did).source_callsite();
        if span.is_dummy() {
            return false;
        }
        let sf = self.tcx.sess.source_map().lookup_source_file(span.lo());
        let start = sf.start_pos;
        if let Some(&hit) = self.in_changed.get(&start) {
            return hit;
        }
        let hit = match &sf.name {
            FileName::Real(real) => real.local_path().is_some_and(|p| {
                changed.contains(p) || changed.contains(&resolve_session_path(self.cwd.as_deref(), p))
            }),
            _ => false,
        };
        self.in_changed.insert(start, hit);
        hit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_graph_path_preserves_windows_exe_and_unix_leaf() {
        assert_eq!(
            test_graph_path_for(Path::new("/tmp/my_crate-abc123")),
            PathBuf::from("/tmp/my_crate-abc123.whizzler-testgraph")
        );
        assert_eq!(
            test_graph_path_for(Path::new("/tmp/my_crate-abc123.exe")),
            PathBuf::from("/tmp/my_crate-abc123.exe.whizzler-testgraph")
        );
    }

    #[test]
    fn test_graph_json_and_atomic_save_round_trip() {
        let dir = std::env::temp_dir().join(format!("wz-test-graph-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = test_graph_path_for(&dir.join("demo-123"));

        let mut file_to_tests = BTreeMap::new();
        file_to_tests.insert("/ws/src/lib.rs".to_owned(), vec!["a::t1".to_owned()]);
        let mut def_to_tests = BTreeMap::new();
        def_to_tests.insert("demo::helper".to_owned(), vec!["a::t1".to_owned()]);

        let graph = TestGraph {
            version: TEST_GRAPH_VERSION,
            crate_name: "demo".to_owned(),
            all_tests: vec!["a::t1".to_owned(), "b::t2".to_owned()],
            always_run: vec!["b::t2".to_owned()],
            file_to_tests,
            def_to_tests,
            global_fallback_reason: None,
        };
        graph.save_atomic(&path).unwrap();

        let loaded = TestGraph::load(&path).unwrap();
        assert_eq!(loaded.version, TEST_GRAPH_VERSION);
        assert_eq!(loaded.crate_name, "demo");
        assert_eq!(loaded.all_tests, vec!["a::t1", "b::t2"]);
        assert_eq!(loaded.always_run, vec!["b::t2"]);
        assert_eq!(loaded.file_to_tests["/ws/src/lib.rs"], vec!["a::t1"]);
        assert_eq!(loaded.def_to_tests["demo::helper"], vec!["a::t1"]);
        assert_eq!(loaded.global_fallback_reason, None);

        let fb = fallback_graph(
            "demo".to_owned(),
            vec!["a::t1".to_owned()],
            "crate contains global_asm!",
        );
        let fb_loaded = TestGraph::from_json_bytes(&fb.to_json_bytes().unwrap()).unwrap();
        assert_eq!(
            fb_loaded.global_fallback_reason.as_deref(),
            Some("crate contains global_asm!")
        );
        assert!(TestGraph::from_json_bytes(b"{not json").is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn delta_observations_keep_known_edges_and_promote_new_or_opaque_edges() {
        let mut def_to_tests = BTreeMap::new();
        def_to_tests.insert("demo::h1".to_owned(), vec!["t1".to_owned()]);
        def_to_tests.insert("demo::h2".to_owned(), vec!["t2".to_owned()]);
        let mut file_to_tests = BTreeMap::new();
        file_to_tests.insert("/ws/src/h1.rs".to_owned(), vec!["t1".to_owned()]);
        file_to_tests.insert("/ws/src/h2.rs".to_owned(), vec!["t2".to_owned()]);

        let mut graph = TestGraph {
            version: TEST_GRAPH_VERSION,
            crate_name: "demo".to_owned(),
            all_tests: vec!["t1".to_owned(), "t2".to_owned()],
            always_run: Vec::new(),
            file_to_tests,
            def_to_tests,
            global_fallback_reason: None,
        };

        // Calling an already-indexed callee for `t1` does not mutate or promote.
        let unchanged = apply_delta_observations(
            &mut graph,
            &[DeltaObservation {
                impacted_tests: vec!["t1".to_owned()],
                callees: vec![("demo::h1".to_owned(), vec!["/ws/src/h1.rs".to_owned()])],
                force_always_run: false,
            }],
        );
        assert!(!unchanged);
        assert!(graph.always_run.is_empty());

        // Adding a new call from `h1` to `h2` updates both maps and promotes `t1` to `always_run`.
        let added = apply_delta_observations(
            &mut graph,
            &[DeltaObservation {
                impacted_tests: vec!["t1".to_owned()],
                callees: vec![("demo::h2".to_owned(), vec!["/ws/src/h2.rs".to_owned()])],
                force_always_run: false,
            }],
        );
        assert!(added);
        assert_eq!(graph.def_to_tests["demo::h2"], vec!["t1", "t2"]);
        assert_eq!(graph.file_to_tests["/ws/src/h2.rs"], vec!["t1", "t2"]);
        assert_eq!(graph.always_run, vec!["t1"]);

        // Opaque FFI / inline asm / fn-ptr in `h2` promotes `t2` as well.
        let opaque = apply_delta_observations(
            &mut graph,
            &[DeltaObservation {
                impacted_tests: vec!["t2".to_owned()],
                callees: Vec::new(),
                force_always_run: true,
            }],
        );
        assert!(opaque);
        assert_eq!(graph.always_run, vec!["t1", "t2"]);
    }

    #[test]
    fn stdlib_crate_name_classification() {
        for std_name in ["core", "alloc", "std", "test", "rustc_std_workspace_core"] {
            assert!(is_stdlib_crate_name(std_name), "{std_name}");
        }
        for user_name in ["demo", "my_lib", "tokio", "serde"] {
            assert!(!is_stdlib_crate_name(user_name), "{user_name}");
        }
    }

    #[test]
    fn live_rustc_extract_test_graph_scopes_direct_and_fails_closed_on_dyn_fnptr_used_and_release() {
        use rustc_driver::{Callbacks, Compilation};
        use rustc_interface::interface;
        use std::sync::Mutex;

        static LIVE_LOCK: Mutex<()> = Mutex::new(());
        let _g = LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        struct CaptureCb {
            graph: Option<TestGraph>,
            eligible: bool,
        }
        impl Callbacks for CaptureCb {
            fn after_analysis<'tcx>(
                &mut self,
                _compiler: &interface::Compiler,
                tcx: TyCtxt<'tcx>,
            ) -> Compilation {
                self.eligible = is_dev_test_graph_eligible(tcx);
                self.graph = Some(extract_test_graph(tcx));
                Compilation::Stop
            }
        }

        let run_case = |tag: &str, src: &str, opt_flag: &str| -> (bool, TestGraph) {
            let dir = std::env::temp_dir().join(format!("wz-tg-live-{tag}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            let rs = dir.join("lib.rs");
            fs::write(&rs, src).unwrap();
            let mut args: Vec<String> = [
                "rustc",
                "--edition=2024",
                "--test",
                "--crate-name=tg_live",
                opt_flag,
                rs.to_str().unwrap(),
            ]
            .into_iter()
            .map(String::from)
            .collect();
            if let Some(sr) = option_env!("WZ_MIR_BUILD_SYSROOT").filter(|s| !s.is_empty()) {
                args.push("--sysroot".into());
                args.push(sr.into());
            }
            let mut cb = CaptureCb { graph: None, eligible: false };
            let code = rustc_driver::catch_with_exit_code(|| {
                crate::rustc_compat::run_rustc_driver_with_callbacks(&args, &mut cb);
            });
            assert_eq!(code, std::process::ExitCode::SUCCESS, "rustc failed on `{tag}`");
            let _ = fs::remove_dir_all(&dir);
            (cb.eligible, cb.graph.expect("captured graph"))
        };

        // 1. Direct calls (including assert_eq!) stay precisely scoped; dyn Trait & fn() fail closed to always_run.
        let src = r#"
pub fn helper_a(x: i32) -> i32 { x + 1 }
pub fn helper_b(x: i32) -> i32 { x * 2 }
pub trait Op { fn apply(&self, x: i32) -> i32; }
pub struct AddOne;
impl Op for AddOne { fn apply(&self, x: i32) -> i32 { helper_a(x) } }
#[inline(never)]
fn invoke_dyn(op: &dyn Op, x: i32) -> i32 { op.apply(x) }
#[inline(never)]
fn invoke_fnptr(f: fn(i32) -> i32, x: i32) -> i32 { f(x) }

#[test]
fn t_direct_a() { assert_eq!(helper_a(10), 11); }
#[test]
fn t_direct_b() { assert_eq!(helper_b(10), 20); }
#[test]
fn t_map_closure() { assert_eq!(Some(10).map(|x| helper_a(x)), Some(11)); }
#[test]
fn t_dyn() { let op = AddOne; assert_eq!(invoke_dyn(&op, 10), 11); }
#[test]
fn t_fnptr() { assert_eq!(invoke_fnptr(helper_b, 10), 20); }
#[test]
fn t_map_fnptr() { let f: fn(i32) -> i32 = helper_b; assert_eq!(Some(10).map(f), Some(20)); }
#[test]
fn t_dyn_display() { let d: &dyn std::fmt::Display = &10i32; assert_eq!(format!("{d}"), "10"); }
"#;
        let (elig, g) = run_case("mixed", src, "-Copt-level=0");
        assert!(elig);
        assert_eq!(g.global_fallback_reason, None);
        let ha = g.def_to_tests.get("tg_live::helper_a").expect("helper_a indexed");
        assert!(ha.contains(&"t_direct_a".to_string()), "helper_a missing t_direct_a: {ha:?}");
        assert!(ha.contains(&"t_map_closure".to_string()), "helper_a missing t_map_closure: {ha:?}");
        assert!(!ha.contains(&"t_direct_b".to_string()), "helper_a must not pull in unrelated t_direct_b: {ha:?}");
        let hb = g.def_to_tests.get("tg_live::helper_b").expect("helper_b indexed");
        assert!(hb.contains(&"t_direct_b".to_string()), "helper_b missing t_direct_b: {hb:?}");
        assert!(!hb.contains(&"t_direct_a".to_string()), "helper_b must not pull in unrelated t_direct_a: {hb:?}");
        assert!(!g.always_run.contains(&"t_direct_a".to_string()), "direct assert_eq! test must NOT be always_run: {:?}", g.always_run);
        assert!(!g.always_run.contains(&"t_direct_b".to_string()), "direct assert_eq! test must NOT be always_run: {:?}", g.always_run);
        assert!(!g.always_run.contains(&"t_map_closure".to_string()), "Option::map with concrete closure must NOT be always_run: {:?}", g.always_run);
        assert!(g.always_run.contains(&"t_dyn".to_string()), "dyn Trait test must be always_run: {:?}", g.always_run);
        assert!(g.always_run.contains(&"t_fnptr".to_string()), "fn() pointer test must be always_run: {:?}", g.always_run);
        assert!(g.always_run.contains(&"t_map_fnptr".to_string()), "Option::map(fn_ptr) via stdlib generic must be always_run: {:?}", g.always_run);
        assert!(g.always_run.contains(&"t_dyn_display".to_string()), "format!(&dyn Display) via stdlib generic must be always_run: {:?}", g.always_run);

        // 2. Crate with #[used] static sets global_fallback_reason.
        let (elig_used, g_used) = run_case(
            "used",
            "#[used]\nstatic REG: usize = 1;\n#[test]\nfn t1() { assert_eq!(REG, 1); }\n",
            "-Copt-level=0",
        );
        assert!(elig_used);
        assert!(g_used.global_fallback_reason.as_deref().is_some_and(|r| r.contains("#[used]")));

        // 3. Optimized (-Copt-level=2) --test is ineligible (strict release/bench isolation).
        let (elig_rel, g_rel) = run_case("release", "#[test]\nfn t1() { assert_eq!(1 + 1, 2); }\n", "-Copt-level=2");
        assert!(!elig_rel);
        assert!(g_rel.global_fallback_reason.is_some());
    }
}
