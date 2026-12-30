//! Demand-driven cross-crate LTO and lazy `.rlib` materialization engine (`materialize_cross_crate_lto_core`).

use std::collections::{HashSet, VecDeque};
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;

use rustc_hash::FxHashSet;
use wz_ir::{DataId, Linkage as IrLinkage, Module as IrModule};
use wz_target::OptLevel;

use crate::emit::artifacts::{CoreTargetMachine, run_opt_preserving_fn_meta_fields};
use crate::emit::{
    WzLtoMode, demote_available_externally_for_module, demote_available_externally_funcs_for_module,
};
use crate::lto::parallel_emit::{
    EmittedPartition, emit_native_object_bytes_cached, emit_partitions_parallel,
    should_use_whole_module_fat_lto, write_native_object_cached,
};
use crate::lto::rlib_scan::{
    BodySelection, PendingWzirMember, ScannedLazyArchive, add_standard_runtime_roots,
    collect_pure_exe_public_exports, format_temp_artifact_path, is_rust_mangled_symbol,
    scan_rlib_archive_lazy, select_rlib_definitions, write_native_only_rlib_archive,
};
use crate::lto::{
    LtoInputModule, ThinImportBudget, WzThinData, compute_cross_partition_refs,
    expand_root_name_variants, gc_dead_module_items,
    has_mixed_speed_and_size_modules, hide_non_exported_exe_symbols,
    import_immutable_rodata_into_partitions, mark_non_addr_taken_functions_unnamed_addr,
    mark_partition_non_addr_taken_unnamed_addr, merge_lto_modules,
    partition_modules_balanced_disambiguated, promote_thin_importable_private_data,
};
use crate::module::CoreModule as WzModule;
use crate::pre_lto::{
    ModuleSymbolSummary, WzModuleMeta, WzSymbolSummary, decode_wzlt_bundle_full,
};

/// Pure cross-crate LTO request passed from the thin `wz-mir` adapter into `libwhizzler_core`.
#[derive(Clone, Debug)]
pub struct CoreLtoRequest {
    pub crate_name: String,
    pub is_pure_exe: bool,
    /// True when the current crate also emits `CrateType::Rlib` alongside another linked
    /// crate type (`cdylib`/`staticlib`/`dylib`/`bin`). Upstream `.rlib`s must NEVER be
    /// merged into `compiled_modules` (which are archived into this crate's `.rlib` and
    /// would duplicate shared statics/TLS for downstream crates); instead, any lazy upstream
    /// `.rlib`s are materialized into standalone temp native archives in `replaced_rlibs`.
    pub preserve_rlib_isolation: bool,
    pub lto_mode: Option<WzLtoMode>,
    pub local_objects: Vec<(usize, String, PathBuf)>,
    pub allocator_object: Option<PathBuf>,
    pub rlibs: Vec<(u32, PathBuf)>,
    pub exported_symbols_for_lto: Vec<String>,
    pub exported_symbols: Vec<String>,
    pub linked_symbols: Vec<String>,
    pub obj_path_template: String,
    pub rlib_path_template: String,
}

/// Pure cross-crate LTO outcome returned to the thin `wz-mir` adapter.
#[derive(Clone, Debug, Default)]
pub struct CoreLtoResult {
    pub replaced_local_indices: Vec<usize>,
    pub emitted_partitions: Vec<EmittedPartition>,
    pub replaced_rlibs: Vec<(u32, Option<PathBuf>)>,
    pub temp_archives: Vec<PathBuf>,
}

pub fn materialize_cross_crate_lto_core(
    tm: &CoreTargetMachine,
    req: &CoreLtoRequest,
) -> Result<CoreLtoResult, String> {
    materialize_with_selection(tm, req, true)
}

fn materialize_with_selection(
    tm: &CoreTargetMachine,
    req: &CoreLtoRequest,
    select_bodies: bool,
) -> Result<CoreLtoResult, String> {
    let lto_mode_opt = req.lto_mode;
    let mut temp_archives: Vec<PathBuf> = Vec::new();
    let mut replaced_rlibs: Vec<(u32, Option<PathBuf>)> = Vec::new();
    let absorb_eager = !req.preserve_rlib_isolation
        && matches!(
            lto_mode_opt,
            Some(WzLtoMode::Auto | WzLtoMode::Thin | WzLtoMode::Fat)
        );
    let krate = req.crate_name.clone();

    // 1. Inspect local regular `.rcgu.o` objects for embedded `.wzir` / lazy stubs in one pass.
    let mut local_lazy_indices: Vec<usize> = Vec::new();
    let mut local_has_wzir = false;
    let mut local_objs: Vec<(usize, Option<Vec<u8>>, bool, Vec<String>)> = Vec::new();
    for &(idx, ref _name, ref path) in &req.local_objects {
        let bytes = fs::read(path)
            .map_err(|e| format!("failed to read local object `{}`: {e}", path.display()))?;
        let (wzir, is_lazy, undefs) = match wz_obj::inspect_wzir_member_borrowed(&bytes) {
            Ok(info) => {
                let lazy = info.wzir.is_some() && info.is_deferred;
                let owned_wzir = if lazy {
                    info.wzir.map(<[u8]>::to_vec)
                } else {
                    None
                };
                if info.wzir.is_some() {
                    local_has_wzir = true;
                }
                (owned_wzir, lazy, info.undefined_symbols)
            }
            Err(_) => (None, false, Vec::new()),
        };
        if is_lazy {
            local_lazy_indices.push(idx);
        }
        local_objs.push((idx, wzir, is_lazy, undefs));
    }

    // 2. Scan linked non-sysroot `.rlib` archives in parallel (prebuilt sysroot `.rlib`s
    //    under `lib/rustlib/` never carry `.wzir`, and their runtime hook references are
    //    already rooted by `add_standard_runtime_roots`).
    let is_prebuilt_sysroot_rlib = |path: &std::path::Path| -> bool {
        let mut saw_lib = false;
        for comp in path.components() {
            let s = comp.as_os_str().to_string_lossy();
            if s.eq_ignore_ascii_case("rustlib") && saw_lib {
                return true;
            }
            saw_lib = s.eq_ignore_ascii_case("lib");
        }
        false
    };
    let rlib_jobs: Vec<(u32, String, PathBuf)> = req
        .rlibs
        .iter()
        .filter_map(|(cnum, path)| {
            if is_prebuilt_sysroot_rlib(path) {
                return None;
            }
            let name = format!("c{cnum}");
            Some((*cnum, name, path.clone()))
        })
        .collect();

    let num_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let scanned_res: Vec<Result<ScannedLazyArchive, String>> = if rlib_jobs.len() <= 4 {
        rlib_jobs
            .into_iter()
            .map(|(cnum, cname, path)| scan_rlib_archive_lazy(cnum, cname, path, absorb_eager))
            .collect()
    } else {
        let workers = num_cpus.min(rlib_jobs.len()).clamp(1, 16);
        let chunk_size = rlib_jobs.len().div_ceil(workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in rlib_jobs.chunks(chunk_size) {
                handles.push(scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|(cnum, cname, path)| {
                            scan_rlib_archive_lazy(
                                *cnum,
                                cname.clone(),
                                path.clone(),
                                absorb_eager,
                            )
                        })
                        .collect::<Vec<_>>()
                }));
            }
            let mut out = Vec::new();
            for h in handles {
                out.extend(h.join().expect("rlib scan worker panicked"));
            }
            out
        })
    };

    let mut scanned = Vec::with_capacity(scanned_res.len());
    for r in scanned_res {
        scanned.push(r?);
    }

    if req.preserve_rlib_isolation {
        return materialize_isolated_lazy_rlibs(tm, req, scanned, num_cpus);
    }

    let any_upstream_absorbed = scanned
        .iter()
        .any(|s| s.has_wzir && (s.all_wzir_lazy || absorb_eager));
    if local_lazy_indices.is_empty() && !any_upstream_absorbed {
        // Nothing lazy and no `.wzir`-bearing upstream crates to absorb.
        let _ = local_has_wzir;
        return Ok(CoreLtoResult::default());
    }

    // 3. Collect exact roots from allocator module, non-absorbed local objects,
    //    sysroot/native `.rlib`s, and bundled C `.lib`/`.o` members of absorbed `.rlib`s.
    let mut external_roots: HashSet<String> = HashSet::new();
    add_standard_runtime_roots(&mut external_roots);

    if let Some(ref path) = req.allocator_object
        && let Ok(bytes) = fs::read(path)
        && let Some(undefs) = wz_obj::read_undefined_symbols(&bytes)
    {
        external_roots.extend(undefs);
    }

    let mut lto_inputs: Vec<LtoInputModule> = Vec::new();
    let mut replaced_local_indices: HashSet<usize> = HashSet::new();

    for (idx, wzir_opt, is_lazy, undefs) in local_objs {
        if is_lazy {
            let wzir_bytes = wzir_opt.expect("lazy local object must carry .wzir");
            let (ir, mut meta) = decode_wzlt_bundle_full(&wzir_bytes)?;
            if meta.module_name.is_empty() {
                meta.module_name = req.local_objects.iter().find(|(i, _, _)| *i == idx).map(|(_, n, _)| n.clone()).unwrap_or_else(|| format!("cgu{idx}"));
            }
            lto_inputs.push(LtoInputModule {
                crate_name: krate.clone(),
                is_local: true,
                ir,
                meta,
            });
            replaced_local_indices.insert(idx);
        } else {
            external_roots.extend(undefs);
        }
    }

    // Unconditionally preserve all crate-type exports (including `cdylib`/`dylib`/`staticlib`
    // re-exports of upstream `#[no_mangle]`/`#[export_name]` items) and LTO exports.
    let n_lto_exp = req.exported_symbols_for_lto.len();
    external_roots.extend(req.exported_symbols_for_lto.iter().cloned());
    let n_exports = req.exported_symbols.len();
    external_roots.extend(req.exported_symbols.iter().cloned());
    let n_linked = req.linked_symbols.len();
    external_roots.extend(req.linked_symbols.iter().cloned());

    let is_pure_exe = req.is_pure_exe;
    let public_exe_exports: Option<HashSet<String>> = if is_pure_exe {
        Some(collect_pure_exe_public_exports(
            &req.exported_symbols_for_lto,
            &req.exported_symbols,
            &lto_inputs,
        ))
    } else {
        None
    };

    if is_pure_exe {
        // Preserve any unmangled C-ABI local External definitions (`#[no_mangle]`/`#[export_name]`)
        // without rooting hundreds of internal Rust-mangled cross-CGU items.
        for im in &lto_inputs {
            if !im.is_local {
                continue;
            }
            for f in &im.ir.functions {
                if f.meta.linkage == IrLinkage::External && !is_rust_mangled_symbol(&f.name) {
                    external_roots.insert(f.name.clone());
                }
            }
            for a in &im.ir.aliases {
                if a.linkage == IrLinkage::External && !is_rust_mangled_symbol(&a.name) {
                    external_roots.insert(a.name.clone());
                }
            }
            for (di, d) in im.ir.data_objects.iter().enumerate() {
                let did = DataId::from_usize(di);
                if !im.meta.extern_data.contains(&did)
                    && d.linkage == IrLinkage::External
                    && !is_rust_mangled_symbol(&d.name)
                {
                    external_roots.insert(d.name.clone());
                }
            }
        }
    } else {
        // Non-executable outputs (`dylib`/`cdylib`/`staticlib`/`proc-macro`): keep all
        // `Linkage::External` definitions in local CGUs as roots.
        for im in &lto_inputs {
            if !im.is_local {
                continue;
            }
            for f in &im.ir.functions {
                if f.meta.linkage == IrLinkage::External {
                    external_roots.insert(f.name.clone());
                }
            }
            for a in &im.ir.aliases {
                if a.linkage == IrLinkage::External {
                    external_roots.insert(a.name.clone());
                }
            }
            for (di, d) in im.ir.data_objects.iter().enumerate() {
                let did = DataId::from_usize(di);
                if !im.meta.extern_data.contains(&did) && d.linkage == IrLinkage::External {
                    external_roots.insert(d.name.clone());
                }
            }
        }
    }
    for im in &lto_inputs {
        for &fid in &im.meta.dllexport_funcs {
            if let Some(f) = im.ir.defined_func(fid) {
                external_roots.insert(f.name.clone());
            }
        }
        for alias_name in &im.meta.dllexport_func_aliases {
            external_roots.insert(alias_name.clone());
        }
        for &did in &im.meta.dllexport_data {
            if let Some(d) = im.ir.data_objects.get(did.index()) {
                external_roots.insert(d.name.clone());
            }
        }
    }

    let mut n_native_undefs = 0usize;
    let mut pending_rlib_members: Vec<(String, PendingWzirMember)> = Vec::new();
    for mut arch in scanned {
        n_native_undefs += arch.native_undefs.len();
        external_roots.extend(arch.native_undefs.drain(..));
        let absorb = arch.has_wzir && (arch.all_wzir_lazy || absorb_eager);
        if absorb {
            if !arch.all_wzir_lazy {
                let native_opt = write_native_only_rlib_archive(
                    &tm.target,
                    &req.rlib_path_template,
                    &arch.crate_name,
                    &arch.native_members,
                    &mut temp_archives,
                )?;
                replaced_rlibs.push((arch.cnum, native_opt));
            }
            for pm in arch.pending_wzir {
                pending_rlib_members.push((arch.crate_name.clone(), pm));
            }
        }
    }
    expand_root_name_variants(&mut external_roots);

    // 3b. Lazy `.rlib` symbol-summary pruning: decode `WZLT` payloads in parallel ONLY
    //     for members reachable from local/external/used/link-section/global-asm roots.
    //     Any legacy member lacking `ReachSummary` is decoded first so its outgoing edges
    //     still participate soundly in reachability before pruning summarized members.
    let t_rlib = std::time::Instant::now();
    let rlib_total = pending_rlib_members.len();
    let mut skipped_bodies = Vec::new();
    let mut bodies_skipped = 0usize;
    let mut rlib_pruned = 0usize;
    if !pending_rlib_members.is_empty() {
        type Job = (usize, String, PendingWzirMember, BodySelection);
        type Decoded = (LtoInputModule, Vec<bool>);
        let decode_member =
            |crate_name: String, pm: PendingWzirMember, selection: BodySelection| -> Result<Decoded, String> {
                let (ir, mut meta, skipped) = selection.decode(&pm).map_err(|e| {
                    format!(
                        "failed to decode WZLT in `{crate_name}` member `{}`: {e}",
                        pm.member_name
                    )
                })?;
                if meta.module_name.is_empty() {
                    meta.module_name = format!("{crate_name}.{}", pm.member_name);
                }
                Ok((LtoInputModule {
                    crate_name,
                    is_local: false,
                    ir,
                    meta,
                }, skipped))
            };
        let decode_indexed_parallel =
            |jobs: Vec<Job>| -> Result<Vec<(usize, Decoded)>, String> {
                if jobs.is_empty() {
                    return Ok(Vec::new());
                }
                if jobs.len() <= 2 {
                    return jobs
                        .into_iter()
                        .map(|(i, cn, pm, plan)| decode_member(cn, pm, plan).map(|im| (i, im)))
                        .collect();
                }
                let workers = num_cpus.min(jobs.len()).clamp(1, 16);
                let first_err: Mutex<Option<String>> = Mutex::new(None);
                let queue: Mutex<VecDeque<Job>> =
                    Mutex::new(jobs.into_iter().collect());
                let done: Mutex<Vec<(usize, Decoded)>> = Mutex::new(Vec::new());
                std::thread::scope(|scope| {
                    for _ in 0..workers {
                        scope.spawn(|| loop {
                            if first_err.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                                break;
                            }
                            let next = queue
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .pop_front();
                            let Some((orig_i, cn, pm, plan)) = next else {
                                break;
                            };
                            match decode_member(cn, pm, plan) {
                                Ok(im) => {
                                    done.lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .push((orig_i, im));
                                }
                                Err(e) => {
                                    let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                                    if g.is_none() {
                                        *g = Some(e);
                                    }
                                    break;
                                }
                            }
                        });
                    }
                });
                if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    return Err(err);
                }
                Ok(done.into_inner().unwrap_or_else(|e| e.into_inner()))
            };

        let mut decoded_slots: Vec<Option<Decoded>> =
            (0..rlib_total).map(|_| None).collect();
        let mut legacy_jobs: Vec<Job> = Vec::new();
        let mut summarized_jobs: Vec<(usize, String, PendingWzirMember)> = Vec::new();
        for (idx, (cn, pm)) in pending_rlib_members.into_iter().enumerate() {
            if pm.summary.is_some() {
                summarized_jobs.push((idx, cn, pm));
            } else {
                legacy_jobs.push((idx, cn, pm, BodySelection::default()));
            }
        }

        let n_local = lto_inputs.len();
        let mut seed_summaries: Vec<(WzSymbolSummary, bool, usize)> = lto_inputs
            .iter()
            .enumerate()
            .map(|(i, im)| (WzSymbolSummary::from_ir_and_meta(&im.ir, &im.meta), im.is_local, i))
            .collect();
        for (orig_i, (im, skipped)) in decode_indexed_parallel(legacy_jobs)? {
            seed_summaries.push((
                WzSymbolSummary::from_ir_and_meta(&im.ir, &im.meta),
                false,
                n_local + orig_i,
            ));
            decoded_slots[orig_i] = Some((im, skipped));
        }

        if !summarized_jobs.is_empty() {
            let seed_refs: Vec<(&WzSymbolSummary, bool, usize)> = seed_summaries
                .iter()
                .map(|(s, is_local, order)| (s, *is_local, *order))
                .collect();
            let pending_summaries: Vec<(&WzSymbolSummary, bool, usize)> = summarized_jobs
                .iter()
                .map(|(orig_i, _, pm)| {
                    (
                        pm.summary.as_ref().expect("filtered to summarized"),
                        false,
                        n_local + *orig_i,
                    )
                })
                .collect();
            let (live_mask, mut plans) = select_rlib_definitions(
                &seed_refs,
                &pending_summaries,
                &external_roots,
                select_bodies,
            );
            drop(pending_summaries);
            drop(seed_refs);
            let live_jobs: Vec<Job> = summarized_jobs
                .into_iter()
                .zip(live_mask)
                .enumerate()
                .filter_map(|(i, ((idx, cn, pm), is_live))| {
                    if is_live {
                        let plan = plans.get_mut(i).map(std::mem::take).unwrap_or_default();
                        Some((idx, cn, pm, plan))
                    } else {
                        rlib_pruned += 1;
                        None
                    }
                })
                .collect();
            for (orig_i, im) in decode_indexed_parallel(live_jobs)? {
                decoded_slots[orig_i] = Some(im);
            }
        }

        // Append in original deterministic archive/member order so tie-breaking matches
        // eager archive decoding identically.
        if select_bodies {
            skipped_bodies.resize_with(lto_inputs.len(), Vec::new);
        }
        for (im, skipped) in decoded_slots.into_iter().flatten() {
            if select_bodies {
                bodies_skipped += skipped.iter().filter(|&&skip| skip).count();
                skipped_bodies.push(skipped);
            }
            lto_inputs.push(im);
        }
    }

    // 4. Demand-driven cross-crate reachability + dead-module pruning.
    let lto_log_path = std::env::var_os("WHIZZLER_LTO_LOG");
    let log_lto = |msg: String| {
        if let Some(ref p) = lto_log_path
            && let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p)
        {
            use std::io::Write;
            let _ = writeln!(f, "{msg}");
        }
    };
    let rlib_ms = t_rlib.elapsed().as_millis();
    let t_reach = std::time::Instant::now();
    let input_mods = lto_inputs.len();
    let input_funcs: usize = lto_inputs.iter().map(|m| m.ir.functions.len()).sum();
    let decoded_funcs = input_funcs.saturating_sub(bodies_skipped);
    let mode = lto_mode_opt.unwrap_or(WzLtoMode::Auto);
    let opts = tm.emit_options(tm.opt_level);
    // Skip pre-reachability dedup: at `-O0`, `dedup_internal_rust_symbols` already skips
    // `OptLevel::None` and selective body decoding leaves skipped bodies empty; at `-O1..O3`,
    // keep local copies until after `optimize_pre_lto` before running `dedup_identical_functions`.
    let Some(mut reachable) = super::merge::select_with_body_check(
        lto_inputs, &external_roots, false, &skipped_bodies,
    ) else {
        // The precise IR graph found a dependency missing from a summary. Inputs
        // are already dropped. Re-read once without skipping any function bodies.
        log_lto(format!("[wz-lto] krate={krate} retry=full_body_decode"));
        return materialize_with_selection(tm, req, false);
    };
    drop(skipped_bodies);
    let mut total_live_funcs: usize = reachable.iter().map(|m| m.ir.functions.len()).sum();
    let reachable_funcs = total_live_funcs;
    let select_dropped = decoded_funcs.saturating_sub(reachable_funcs);
    let reach_ms = t_reach.elapsed().as_millis();
    // Lazy `.rlib`s and deferred local CGUs skip pre-LTO canonicalization so unreachable
    // upstream functions incur zero optimizer work. Run lean pre-LTO canonicalization in
    // parallel strictly over live unoptimized modules (skipping modules that already set
    // `WZLT_FLAG_PRE_LTO_DONE` during rlib compilation).
    let mut pre_opt_skipped = 0usize;
    let mut pre_opt_gc_removed = 0usize;
    let mut pre_opt_ms = 0u128;
    let mut dedup_removed = 0usize;
    let mut dedup_ms = 0u128;
    if !reachable.is_empty() && tm.opt_level != OptLevel::None {
        let t_pre_opt = std::time::Instant::now();
        let mut already_done: Vec<(usize, crate::lto::LtoInputModule)> = Vec::new();
        let mut need_pre_opt: Vec<(usize, crate::lto::LtoInputModule)> = Vec::new();
        for (orig_i, im) in reachable.into_iter().enumerate() {
            if im.meta.pre_lto_optimized {
                pre_opt_skipped += 1;
                already_done.push((orig_i, im));
            } else {
                need_pre_opt.push((orig_i, im));
            }
        }
        if !need_pre_opt.is_empty() {
            let opt_ref = tm.optimizer.as_ref();
            let level = tm.opt_level;
            let max_threads = num_cpus.clamp(1, 16);
            // Sort by total instruction count ascending so `.pop()` dispatches the heaviest
            // modules first, eliminating straggler tails and overlapping giant CGUs with
            // regular CGUs under a shared deadlock-free thread-permit budget.
            need_pre_opt.sort_by_key(|(_, im)| {
                im.ir.functions.iter().map(|f| f.insts.len()).sum::<usize>()
            });
            let pre_threads = max_threads.min(need_pre_opt.len());
            let first_err: Mutex<Option<String>> = Mutex::new(None);
            let queue: Mutex<Vec<(usize, crate::lto::LtoInputModule)>> = Mutex::new(need_pre_opt);
            let done: Mutex<Vec<(usize, crate::lto::LtoInputModule)>> =
                Mutex::new(Vec::with_capacity(pre_threads));
            let permits: (Mutex<usize>, std::sync::Condvar) =
                (Mutex::new(max_threads), std::sync::Condvar::new());
            std::thread::scope(|scope| {
                for _ in 0..pre_threads {
                    scope.spawn(|| loop {
                        if first_err.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                            break;
                        }
                        let (next, q_empty) = {
                            let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
                            let item = q.pop();
                            (item, q.is_empty())
                        };
                        let Some((orig_i, mut im)) = next else {
                            break;
                        };
                        let want = if max_threads > 1 && im.ir.functions.len() >= 1000 {
                            if q_empty {
                                max_threads
                            } else {
                                (max_threads / 2).max(2).min(max_threads)
                            }
                        } else {
                            1
                        };
                        let granted = {
                            let (lock, cv) = &permits;
                            let mut avail = lock.lock().unwrap_or_else(|e| e.into_inner());
                            while *avail == 0 {
                                avail = cv.wait(avail).unwrap_or_else(|e| e.into_inner());
                            }
                            let g = (*avail).min(want).max(1);
                            *avail -= g;
                            g
                        };
                        let res = run_opt_preserving_fn_meta_fields(
                            &mut im.ir,
                            &im.meta.used_symbols,
                            &mut im.meta.fn_link_sections,
                            &mut im.meta.fn_aligns,
                            &mut im.meta.dllimport_funcs,
                            &mut im.meta.dllexport_funcs,
                            &mut im.meta.dllexport_func_aliases,
                            |ir| opt_ref.optimize_pre_lto_with_threads(ir, level, None, granted),
                        );
                        {
                            let (lock, cv) = &permits;
                            let mut avail = lock.lock().unwrap_or_else(|e| e.into_inner());
                            *avail += granted;
                            cv.notify_all();
                        }
                        if let Err(e) = res {
                            let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                            if g.is_none() {
                                *g = Some(format!(
                                    "LTO pre-canonicalization failed for `{}`: {e}",
                                    im.meta.module_name
                                ));
                            }
                            break;
                        }
                        im.meta.pre_lto_optimized = true;
                        gc_dead_module_items(&mut im.ir, &mut im.meta, None);
                        done.lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push((orig_i, im));
                    });
                }
            });
            if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
                return Err(err);
            }
            already_done.extend(done.into_inner().unwrap_or_else(|e| e.into_inner()));
        }
        already_done.sort_by_key(|(i, _)| *i);
        reachable = already_done.into_iter().map(|(_, im)| im).collect();
        let post_pre_opt_funcs: usize = reachable.iter().map(|m| m.ir.functions.len()).sum();
        pre_opt_gc_removed = reachable_funcs.saturating_sub(post_pre_opt_funcs);
        pre_opt_ms = t_pre_opt.elapsed().as_millis();
        let t_dedup = std::time::Instant::now();
        let ext_roots_fx: FxHashSet<String> = external_roots.iter().cloned().collect();
        let _unnamed_marked =
            mark_non_addr_taken_functions_unnamed_addr(&mut reachable, &ext_roots_fx);
        dedup_removed = super::dedup_pass::dedup_identical_functions_pre_partition(&mut reachable);
        dedup_ms = t_dedup.elapsed().as_millis();
        total_live_funcs = reachable.iter().map(|m| m.ir.functions.len()).sum();
    }
    let t_emit = std::time::Instant::now();
    log_lto(format!(
        "[wz-lto] krate={krate} pure_exe={is_pure_exe} mode={mode:?} rlib_total={rlib_total} rlib_pruned={rlib_pruned} pre_opt_skipped={pre_opt_skipped} pre_opt_ms={pre_opt_ms} input_mods={input_mods} input_funcs={input_funcs} decoded_funcs={decoded_funcs} select_dropped={select_dropped} pre_opt_gc_removed={pre_opt_gc_removed} live_mods={} live_funcs={total_live_funcs} dedup_removed={dedup_removed} dedup_ms={dedup_ms} roots={} (lto_exp={n_lto_exp} exports={n_exports} linked={n_linked} native_undefs={n_native_undefs}) reach_ms={reach_ms} rlib_ms={rlib_ms} bodies_skipped={bodies_skipped} reachable_funcs={reachable_funcs}",
        reachable.len(),
        external_roots.len(),
    ));

    // 5. Optimize and emit partitions in parallel across cores.
    let emitted_modules: Vec<EmittedPartition> = if reachable.is_empty() {
        Vec::new()
    } else if tm.opt_level == OptLevel::None {
        // Debug lazy materialization: keep local CGUs untouched and emit reachable lazy
        // upstream code in balanced parallel partitions without optimization.
        let target_parts = (total_live_funcs / 250).clamp(1, num_cpus.clamp(1, 16));
        let parts = partition_modules_balanced_disambiguated(reachable, target_parts)?;
        emit_partitions_parallel(
            &krate,
            "wz_lazy_p",
            tm,
            &opts,
            &req.obj_path_template,
            parts,
            None,
            None,
            false,
            public_exe_exports.as_ref(),
        )?
    } else if should_use_whole_module_fat_lto(mode, total_live_funcs)
        && !(tm.opt_level.optimize_for_size() && has_mixed_speed_and_size_modules(&reachable))
    {
        // Whole-program FatLTO for small-to-medium reachable graphs (e.g. serde_json).
        // Larger graphs (> 6_000 funcs in Fat, > 4_000 in Auto) automatically switch to
        // parallel partitioned cross-crate ThinLTO to saturate all cores, avoid single-module
        // cross-crate inlining bloat on `just`/`bat`/`helix`, and stay well below the 65,279
        // COFF section limit.
        let (merged_ir, merged_meta) =
            merge_lto_modules(reachable, Some(&external_roots))?;
        let mut wz_mod = WzModule::from_ir(format!("{krate}.wz_lto_p0"), merged_ir);
        let saved_name = wz_mod.name.clone();
        merged_meta.apply_to(&mut wz_mod);
        let fat_threads = num_cpus.clamp(1, 16);
        tm.optimize_module_post_lto_early_with_threads(&mut wz_mod, tm.opt_level, fat_threads)
            .map_err(|e| format!("FatLTO early optimization failed: {e}"))?;
        demote_available_externally_funcs_for_module(&mut wz_mod);
        let mut mid_meta = WzModuleMeta::take_from_module(&mut wz_mod);
        gc_dead_module_items(&mut wz_mod.ir, &mut mid_meta, Some(&external_roots));
        // Refresh `unnamed_addr` after `early` opt removes dead vtable/address-taking refs
        // so `late` ICF can fold additional identical functions.
        let fat_ext_roots_fx: FxHashSet<String> = external_roots.iter().cloned().collect();
        let mut single_part = [(
            std::mem::replace(&mut wz_mod.ir, IrModule::new(tm.target)),
            mid_meta,
        )];
        let _unnamed_fat =
            mark_partition_non_addr_taken_unnamed_addr(&mut single_part, &fat_ext_roots_fx);
        let [(fat_ir, fat_meta)] = single_part;
        wz_mod.ir = fat_ir;
        fat_meta.apply_to(&mut wz_mod);
        tm.optimize_module_post_lto_late_with_threads(&mut wz_mod, tm.opt_level, fat_threads)
            .map_err(|e| format!("FatLTO late optimization failed: {e}"))?;
        let mut post_meta = WzModuleMeta::take_from_module(&mut wz_mod);
        gc_dead_module_items(&mut wz_mod.ir, &mut post_meta, Some(&external_roots));
        post_meta.apply_to(&mut wz_mod);

        demote_available_externally_for_module(&mut wz_mod);
        if let Some(ref pub_exp) = public_exe_exports {
            let mut vis_meta = WzModuleMeta::take_from_module(&mut wz_mod);
            hide_non_exported_exe_symbols(&mut wz_mod.ir, &mut vis_meta, pub_exp);
            vis_meta.apply_to(&mut wz_mod);
        }
        let path = format_temp_artifact_path(&req.obj_path_template, &saved_name);
        write_native_object_cached(tm, &opts, &mut wz_mod, fat_threads, &path, true, None)
            .map_err(|e| format!("FatLTO emission failed: {e}"))?;
        drop(wz_mod);
        vec![EmittedPartition { name: saved_name, object_path: path }]
    } else {
        // Large reachable graph under Fat (codegen-units=1), Auto, or Thin: cross-crate
        // partitioned ThinLTO in parallel! Explicit `Fat` + `codegen-units = 1` scales
        // coarse fat partitions up to `num_cpus.clamp(4, 12)` to saturate all cores,
        // then merges post-late partitions (including Windows via COFF BigObj) for
        // whole-program ICF/outlining/codegen; Auto/Thin over-partitions (~2x cores)
        // with largest-first work-stealing.
        let target_parts = if mode == WzLtoMode::Fat && tm.codegen_units == 1 {
            (total_live_funcs / 1200).clamp(2, num_cpus.clamp(4, 12))
        } else {
            (total_live_funcs / 800).clamp(2, num_cpus.clamp(4, 12))
        };
        let merge_post_late = mode == WzLtoMode::Fat
            && tm.codegen_units == 1
            && total_live_funcs <= 40_000;
        let t_part = std::time::Instant::now();
        let mut partitions = partition_modules_balanced_disambiguated(reachable, target_parts)?;
        let part_ms = t_part.elapsed().as_millis();
        let t_ro = std::time::Instant::now();
        if partitions.len() >= 2 && tm.opt_level != OptLevel::MinSize {
            let _promoted_data = promote_thin_importable_private_data(&mut partitions);
            let _imported_ro = import_immutable_rodata_into_partitions(&mut partitions);
        }
        let ro_ms = t_ro.elapsed().as_millis();
        let t_devirt = std::time::Instant::now();
        for (ir, _) in &mut partitions {
            let _ = wz_opt::devirtualize_module(ir);
        }
        let devirt_ms = t_devirt.elapsed().as_millis();
        let t_xref = std::time::Instant::now();
        let cross_refs = compute_cross_partition_refs(&partitions);
        let xref_ms = t_xref.elapsed().as_millis();
        let t_sum = std::time::Instant::now();
        let summaries: Vec<ModuleSymbolSummary> = if partitions.len() >= 4 {
            let part_refs = &partitions;
            let krate_ref = krate.as_str();
            let workers = num_cpus.min(part_refs.len()).clamp(1, 16);
            let chunk_size = part_refs.len().div_ceil(workers);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for (chunk_idx, chunk) in part_refs.chunks(chunk_size).enumerate() {
                    let base = chunk_idx * chunk_size;
                    handles.push(scope.spawn(move || {
                        chunk
                            .iter()
                            .enumerate()
                            .map(|(offset, (ir, meta))| {
                                ModuleSymbolSummary::from_ir_with_used(
                                    &format!("{krate_ref}.wz_lto_p{}", base + offset),
                                    ir,
                                    &meta.used_symbols,
                                )
                            })
                            .collect::<Vec<_>>()
                    }));
                }
                let mut out = Vec::with_capacity(part_refs.len());
                for h in handles {
                    out.extend(h.join().expect("summary build worker panicked"));
                }
                out
            })
        } else {
            partitions
                .iter()
                .enumerate()
                .map(|(i, (ir, meta))| {
                    ModuleSymbolSummary::from_ir_with_used(
                        &format!("{krate}.wz_lto_p{i}"),
                        ir,
                        &meta.used_symbols,
                    )
                })
                .collect()
        };
        let sum_ms = t_sum.elapsed().as_millis();
        let roots_vec: Vec<String> = external_roots.iter().cloned().collect();
        let import_budget = if mode == WzLtoMode::Fat && tm.codegen_units == 1 {
            ThinImportBudget::for_fat_cgu1(tm.opt_level)
        } else if tm.opt_level == OptLevel::Aggressive {
            cross_crate_aggressive_budget()
        } else {
            ThinImportBudget::for_opt_level(tm.opt_level)
        };
        let t_plan = std::time::Instant::now();
        let thin_data = WzThinData::build_with_imports_budget(
            &roots_vec,
            summaries,
            |idx| {
                partitions
                    .get(idx)
                    .map(|(ir, meta)| (ir, &meta.extern_data, &meta.fn_link_sections, &meta.data_link_sections))
            },
            tm.opt_level,
            import_budget,
        );
        let plan_ms = t_plan.elapsed().as_millis();
        log_lto(format!(
            "[wz-lto] krate={krate} branch=thin-part parts={} merge_post_late={merge_post_late} part_ms={part_ms} ro_ms={ro_ms} devirt_ms={devirt_ms} xref_ms={xref_ms} sum_ms={sum_ms} plan_ms={plan_ms}",
            partitions.len(),
        ));
        emit_partitions_parallel(
            &krate,
            "wz_lto_p",
            tm,
            &opts,
            &req.obj_path_template,
            partitions,
            Some((&thin_data, &external_roots, &cross_refs)),
            None,
            merge_post_late,
            public_exe_exports.as_ref(),
        )?
    };
    log_lto(format!(
        "[wz-lto] krate={krate} done parts={} emit_ms={}",
        emitted_modules.len(),
        t_emit.elapsed().as_millis(),
    ));

    let mut replaced_local_vec: Vec<usize> = replaced_local_indices.into_iter().collect();
    replaced_local_vec.sort_unstable();
    Ok(CoreLtoResult {
        replaced_local_indices: replaced_local_vec,
        emitted_partitions: emitted_modules,
        replaced_rlibs,
        temp_archives,
    })
}

/// Materializes every lazy upstream `.rlib` (`all_wzir_lazy`) into its own standalone native
/// archive in `replaced_rlibs` without touching `compiled_modules` or internalizing external
/// symbols. Used when a crate emits both `rlib` and a linked output (`cdylib`/`staticlib`/etc.)
/// so its `.rlib` never embeds private copies of upstream statics or thread-locals (issue #12).
fn materialize_isolated_lazy_rlibs(
    tm: &CoreTargetMachine,
    req: &CoreLtoRequest,
    scanned: Vec<ScannedLazyArchive>,
    num_cpus: usize,
) -> Result<CoreLtoResult, String> {
    let mut lazy_archives: Vec<ScannedLazyArchive> = scanned
        .into_iter()
        .filter(|a| a.has_wzir && a.all_wzir_lazy && !a.pending_wzir.is_empty())
        .collect();
    if lazy_archives.is_empty() {
        return Ok(CoreLtoResult::default());
    }

    let opts = tm.emit_options(tm.opt_level);
    let mut jobs: Vec<(usize, usize, PendingWzirMember)> = Vec::new();
    let mut per_arch_counts: Vec<usize> = Vec::with_capacity(lazy_archives.len());
    for (ai, arch) in lazy_archives.iter_mut().enumerate() {
        let members = std::mem::take(&mut arch.pending_wzir);
        per_arch_counts.push(members.len());
        for (mi, pm) in members.into_iter().enumerate() {
            jobs.push((ai, mi, pm));
        }
    }

    let compile_member = |pm: PendingWzirMember| -> Result<(String, Vec<u8>), String> {
        let member_name = pm.member_name.clone();
        let wzir_bytes = pm.load_bytes()?;
        let (ir, meta) = decode_wzlt_bundle_full(&wzir_bytes)
            .map_err(|e| format!("failed to decode lazy WZLT member `{member_name}`: {e}"))?;
        let pre_lto_done = meta.pre_lto_optimized;
        let mod_name = if meta.module_name.is_empty() {
            member_name.clone()
        } else {
            meta.module_name.clone()
        };
        let mut wz_mod = WzModule::from_ir(mod_name, ir);
        meta.apply_to(&mut wz_mod);
        if tm.opt_level != OptLevel::None {
            if pre_lto_done {
                tm.optimize_module_post_lto_early_with_threads(&mut wz_mod, tm.opt_level, 1)
                    .map_err(|e| format!("isolated lazy rlib opt (early) failed for `{member_name}`: {e}"))?;
                demote_available_externally_funcs_for_module(&mut wz_mod);
                tm.optimize_module_post_lto_late_with_threads(&mut wz_mod, tm.opt_level, 1)
                    .map_err(|e| format!("isolated lazy rlib opt (late) failed for `{member_name}`: {e}"))?;
            } else {
                tm.optimize_module_with_threads(&mut wz_mod, tm.opt_level, 1)
                    .map_err(|e| format!("isolated lazy rlib opt failed for `{member_name}`: {e}"))?;
            }
        }
        demote_available_externally_for_module(&mut wz_mod);
        let obj_bytes = emit_native_object_bytes_cached(tm, &opts, &mut wz_mod, 1)
            .map_err(|e| format!("isolated lazy rlib emit failed for `{member_name}`: {e}"))?;
        Ok((member_name, obj_bytes))
    };

    let compiled: Vec<(usize, usize, (String, Vec<u8>))> = if jobs.len() <= 2 {
        let mut out = Vec::with_capacity(jobs.len());
        for (ai, mi, pm) in jobs {
            out.push((ai, mi, compile_member(pm)?));
        }
        out
    } else {
        let workers = num_cpus.min(jobs.len()).clamp(1, 16);
        let queue: Mutex<VecDeque<(usize, usize, PendingWzirMember)>> =
            Mutex::new(jobs.into_iter().collect());
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        let done: Mutex<Vec<(usize, usize, (String, Vec<u8>))>> = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    if first_err.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                        break;
                    }
                    let next = queue.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
                    let Some((ai, mi, pm)) = next else {
                        break;
                    };
                    match compile_member(pm) {
                        Ok(pair) => {
                            done.lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .push((ai, mi, pair));
                        }
                        Err(e) => {
                            let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                            if g.is_none() {
                                *g = Some(e);
                            }
                            break;
                        }
                    }
                });
            }
        });
        if let Some(err) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(err);
        }
        done.into_inner().unwrap_or_else(|e| e.into_inner())
    };

    let mut buckets: Vec<Vec<Option<(String, Vec<u8>)>>> = per_arch_counts
        .into_iter()
        .map(|n| vec![None; n])
        .collect();
    for (ai, mi, pair) in compiled {
        buckets[ai][mi] = Some(pair);
    }

    let mut temp_archives: Vec<PathBuf> = Vec::new();
    let mut replaced_rlibs: Vec<(u32, Option<PathBuf>)> = Vec::with_capacity(lazy_archives.len());
    for (arch, emitted) in lazy_archives.into_iter().zip(buckets) {
        let mut members = arch.native_members;
        for pair in emitted.into_iter().flatten() {
            members.push(pair);
        }
        let native_opt = write_native_only_rlib_archive(
            &tm.target,
            &req.rlib_path_template,
            &arch.crate_name,
            &members,
            &mut temp_archives,
        )?;
        replaced_rlibs.push((arch.cnum, native_opt));
    }

    Ok(CoreLtoResult {
        replaced_local_indices: Vec::new(),
        emitted_partitions: Vec::new(),
        replaced_rlibs,
        temp_archives,
    })
}

/// Widened cross-crate `-O3` ThinLTO import budget so hot cross-crate helpers
/// (Tokio runtime/coop, `HeaderMap`, `DuplexStream`, `VecDeque`, parsers, and tiny
/// wrappers) inline across partition cuts while leaving `-O2` budgets untouched.
pub(crate) const fn cross_crate_aggressive_budget() -> ThinImportBudget {
    ThinImportBudget {
        max_always: 900,
        max_hint: 300,
        max_normal: 160,
        max_single_caller_insts: 520,
        max_funcs_per_cgu: 720,
        max_insts_per_cgu: 56_000,
        max_depth: 5,
        max_nounwind_rounds: 6,
        prioritize_single_caller: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustc_hash::FxHashMap;
    use wz_ir::{CallingConv, ICmpPred, ModuleBuilder, Signature, TypeId, verify_module};
    use wz_target::TargetSpec;

    fn add_chain_fn(mb: &mut ModuleBuilder, name: &str, sig: Signature, n_adds: usize) {
        let id = mb.declare_function_sig(name, sig);
        let mut b = mb.build_function(id);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let mut acc = b.param(0);
        let one = b.const_int(TypeId::I64, 1);
        for _ in 0..n_adds {
            acc = b.add(acc, one);
        }
        b.ret(&[acc]);
        b.finish();
    }

    #[test]
    fn o3_tiny_wrapper_fast_lane_never_starved_by_large_single_caller_imports() {
        let agg = cross_crate_aggressive_budget();
        assert_eq!(agg.max_funcs_per_cgu, 720);
        assert_eq!(agg.max_insts_per_cgu, 56_000);
        let o2 = ThinImportBudget::for_opt_level(OptLevel::Default);
        assert_eq!((o2.max_normal, o2.max_funcs_per_cgu, o2.max_insts_per_cgu), (70, 110, 6_000));

        for triple in ["aarch64-apple-darwin", "x86_64-unknown-linux-gnu"] {
            let target = TargetSpec::parse(triple).unwrap();
            let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
            let mut src = ModuleBuilder::new(target);
            add_chain_fn(&mut src, "tiny_wrapper", sig.clone(), 12);
            for i in 0..3 {
                add_chain_fn(&mut src, &format!("big_sole_{i}"), sig.clone(), 450);
            }
            let src_ir = src.finish();
            verify_module(&src_ir).unwrap();

            let mut dst = ModuleBuilder::new(target);
            let ext_tiny = dst.declare_extern("tiny_wrapper", sig.clone());
            let ext_bigs: Vec<_> = (0..3)
                .map(|i| dst.declare_extern(format!("big_sole_{i}"), sig.clone()))
                .collect();
            let root = dst.declare_function_sig("caller", sig);
            {
                let mut b = dst.build_function(root);
                let entry = b.create_block();
                b.switch_to_block(entry);
                let mut acc = b.param(0);
                for eid in ext_bigs {
                    acc = b.call(eid, &[acc], TypeId::I64, None, None).unwrap();
                }
                acc = b.call(ext_tiny, &[acc], TypeId::I64, None, None).unwrap();
                b.ret(&[acc]);
                b.finish();
            }
            let dst_ir = dst.finish();
            verify_module(&dst_ir).unwrap();

            let modules = [src_ir, dst_ir];
            let summaries = ["src", "dst"]
                .into_iter()
                .zip(&modules)
                .map(|(n, ir)| ModuleSymbolSummary::from_ir(n, ir))
                .collect();
            let data = FxHashSet::default();
            let funcs = FxHashMap::default();
            let secs = FxHashMap::default();
            let plan = WzThinData::build_with_imports_budget(
                &["tiny_wrapper".into()],
                summaries,
                |i| Some((&modules[i], &data, &funcs, &secs)),
                OptLevel::Aggressive,
                ThinImportBudget { max_insts_per_cgu: 905, ..agg },
            );
            assert_eq!(plan.import_plans[1][0].1, "tiny_wrapper", "{triple}");
        }
    }

    #[test]
    fn o3_hot_200_inst_callee_imports_for_multi_site_or_loop_while_o2_stays_conservative() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let mut src = ModuleBuilder::new(target);
        for name in ["hot_multi_200", "hot_loop_200", "single_non_loop_200", "cold_200"] {
            add_chain_fn(&mut src, name, sig.clone(), 200);
        }
        let src_ir = src.finish();
        verify_module(&src_ir).unwrap();

        let mut dst = ModuleBuilder::new(target);
        let ext_multi = dst.declare_extern("hot_multi_200", sig.clone());
        let ext_loop = dst.declare_extern("hot_loop_200", sig.clone());
        let ext_single = dst.declare_extern("single_non_loop_200", sig.clone());
        let ext_cold = dst.declare_extern("cold_200", sig.clone());
        let root = dst.declare_function_sig("caller", sig);
        {
            let mut b = dst.build_function(root);
            let entry = b.create_block();
            let loop_bb = b.create_block();
            let cold_bb = b.create_block();
            let exit_bb = b.create_block();
            b.set_block_cold(cold_bb, true);

            b.switch_to_block(entry);
            let p = b.param(0);
            let zero = b.const_int(TypeId::I64, 0);
            let one = b.const_int(TypeId::I64, 1);
            let a = b.call(ext_multi, &[p], TypeId::I64, None, None).unwrap();
            let a = b.call(ext_multi, &[a], TypeId::I64, None, None).unwrap();
            let a = b.call(ext_single, &[a], TypeId::I64, None, None).unwrap();
            let is_zero = b.icmp(ICmpPred::Eq, a, zero);
            b.branch(is_zero, cold_bb, loop_bb);

            b.switch_to_block(cold_bb);
            let c1 = b.call(ext_cold, &[a], TypeId::I64, None, None).unwrap();
            let _ = b.call(ext_cold, &[c1], TypeId::I64, None, None);
            b.unreachable();

            b.switch_to_block(loop_bb);
            let (phi_inst, iv) = b.phi(TypeId::I64, &[(entry, a)]);
            let r = b.call(ext_loop, &[iv], TypeId::I64, None, None).unwrap();
            let next = b.sub(r, one);
            b.add_phi_incoming(phi_inst, loop_bb, next);
            let keep = b.icmp(ICmpPred::Ne, next, zero);
            b.branch(keep, loop_bb, exit_bb);

            b.switch_to_block(exit_bb);
            b.ret(&[next]);
            b.finish();
        }
        let dst_ir = dst.finish();
        verify_module(&dst_ir).unwrap();

        let modules = [src_ir, dst_ir];
        let exported: Vec<String> = ["hot_multi_200", "hot_loop_200", "single_non_loop_200", "cold_200"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let data = FxHashSet::default();
        let funcs = FxHashMap::default();
        let secs = FxHashMap::default();
        let plan_for = |level: OptLevel, budget: ThinImportBudget| -> Vec<String> {
            let summaries = ["src", "dst"]
                .into_iter()
                .zip(&modules)
                .map(|(n, ir)| ModuleSymbolSummary::from_ir(n, ir))
                .collect();
            WzThinData::build_with_imports_budget(
                &exported,
                summaries,
                |i| Some((&modules[i], &data, &funcs, &secs)),
                level,
                budget,
            )
            .import_plans[1]
                .iter()
                .map(|(_, name)| name.clone())
                .collect()
        };

        let o3 = plan_for(OptLevel::Aggressive, cross_crate_aggressive_budget());
        assert!(o3.iter().any(|n| n == "hot_multi_200"));
        assert!(o3.iter().any(|n| n == "hot_loop_200"));
        assert!(!o3.iter().any(|n| n == "single_non_loop_200"));
        assert!(!o3.iter().any(|n| n == "cold_200"));

        assert!(plan_for(OptLevel::Default, ThinImportBudget::for_opt_level(OptLevel::Default)).is_empty());
        assert!(plan_for(OptLevel::Default, cross_crate_aggressive_budget()).is_empty());
    }
}
