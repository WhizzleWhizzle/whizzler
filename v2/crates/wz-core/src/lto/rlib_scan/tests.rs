use super::*;
use crate::emit::emit_lazy_stub_object;
use crate::lto::{merge::select_with_body_check, select_reachable_modules_with_dedup};
use crate::pre_lto::{WzModuleMeta, encode_wzlt_bundle_with_meta};
use wz_ir::{
    DataSection, FuncId, GlobalRef, Module, Signature, TypeId, Visibility, builder::ModuleBuilder,
};
use wz_target::{CallingConv, OptLevel};

fn define(m: &mut ModuleBuilder, name: &str, linkage: IrLinkage, calls: &[FuncId]) -> FuncId {
    let id = m.declare_function(name, vec![], vec![], CallingConv::Aapcs64);
    m.module_mut().defined_func_mut(id).unwrap().meta.linkage = linkage;
    let mut b = m.build_function(id);
    let entry = b.create_block();
    b.switch_to_block(entry);
    for &callee in calls {
        b.call(callee, &[], TypeId::VOID, None, None);
    }
    b.ret(&[]);
    b.finish();
    id
}

fn member(module: Module, meta: WzModuleMeta) -> PendingWzirMember {
    let bytes = encode_wzlt_bundle_with_meta(&module, &meta, false).unwrap();
    PendingWzirMember {
        member_name: "fixture".into(),
        summary: Some(decode_wzlt_reach_summary(&bytes).unwrap()),
        payload: PendingWzirPayload::Owned(bytes),
    }
}

fn input(ir: Module, meta: WzModuleMeta) -> LtoInputModule {
    LtoInputModule {
        is_local: false,
        crate_name: "fixture".into(),
        ir,
        meta,
    }
}

fn builder() -> ModuleBuilder {
    ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap())
}

fn pending_entries(members: &[PendingWzirMember]) -> Vec<(&WzSymbolSummary, bool, usize)> {
    members
        .iter()
        .enumerate()
        .map(|(i, m)| (m.summary.as_ref().unwrap(), false, i))
        .collect()
}

#[test]
fn selective_decode_matches_eager_after_exact_reachability() {
    let mut m = builder();
    define(&mut m, "unused_global", IrLinkage::External, &[]);
    let ext = m.declare_extern(
        "other",
        Signature::new(vec![], vec![], CallingConv::Aapcs64),
    );
    define(&mut m, "unused_local", IrLinkage::Internal, &[]);
    let nested = define(&mut m, "nested", IrLinkage::Private, &[ext]);
    let entry = define(&mut m, "entry", IrLinkage::External, &[nested]);
    m.add_alias("exported", entry, IrLinkage::External, Visibility::Default);
    let target = define(&mut m, "callback", IrLinkage::Internal, &[]);
    let table = m.add_data("vtable", 8, DataSection::Rodata, vec![0; 8]);
    m.add_data_reloc(table, 0, GlobalRef::Func(target), 0);
    let init = define(&mut m, "init", IrLinkage::Private, &[]);
    let mut meta = WzModuleMeta::default();
    meta.used_symbols.push("vtable".into());
    meta.fn_link_sections.insert(init, ".init_array".into());
    let first = member(m.finish(), meta);
    let mut other = builder();
    define(&mut other, "other", IrLinkage::External, &[]);
    define(&mut other, "nested", IrLinkage::Private, &[]);
    let second = member(other.finish(), WzModuleMeta::default());
    let members = [first, second];
    let roots = HashSet::from(["_exported".to_string()]);
    let summaries = pending_entries(&members);
    let (live, plans) = select_rlib_definitions(&[], &summaries, &roots, true);
    assert_eq!(live, [true, true]);
    let mut eager = vec![];
    let mut selective = vec![];
    let mut masks = vec![];
    for (member, plan) in members.iter().zip(plans) {
        let raw = member.load_bytes().unwrap();
        let (full, full_meta) = decode_wzlt_bundle_full(&raw).unwrap();
        let (ir, meta, mask) = plan.decode(member).unwrap();
        assert_eq!(meta, full_meta);
        assert_eq!(ir.func_index, full.func_index);
        for ((f, original), &skipped) in ir.functions.iter().zip(&full.functions).zip(&mask) {
            if skipped {
                assert!(f.blocks.is_empty() && f.insts.is_empty());
                assert_eq!(f.id, original.id);
            } else {
                assert_eq!(f, original);
            }
        }
        masks.push(mask);
        eager.push(input(full, full_meta));
        selective.push(input(ir, meta));
    }
    assert_eq!(masks[0], [true, true, false, false, false, false]);
    assert_eq!(masks[1], [false, true]);
    let expected = select_reachable_modules_with_dedup(eager, &roots, false);
    let got = select_with_body_check(selective, &roots, false, &masks).unwrap();
    assert_eq!(got.len(), 2);
    assert_eq!(got.len(), expected.len());
    for (a, b) in got.iter().zip(expected) {
        assert_eq!(a.ir, b.ir);
        assert_eq!(a.meta, b.meta);
    }
}

#[test]
fn stale_summary_cannot_send_a_placeholder_to_the_optimizer() {
    let mut m = builder();
    let hidden = define(&mut m, "hidden", IrLinkage::Private, &[]);
    define(&mut m, "entry", IrLinkage::External, &[hidden]);
    let mut pm = member(m.finish(), WzModuleMeta::default());
    pm.summary.as_mut().unwrap().def_local_refs.clear();
    let roots = HashSet::from(["entry".to_string()]);
    let (_, plans) =
        select_rlib_definitions(&[], &[(pm.summary.as_ref().unwrap(), false, 0)], &roots, true);
    let (ir, meta, mask) = plans[0].decode(&pm).unwrap();
    assert_eq!(mask, [true, false]);
    assert!(select_with_body_check(vec![input(ir, meta)], &roots, false, &[mask]).is_none());
    let (ir, meta, mask) = BodySelection::default().decode(&pm).unwrap();
    assert!(mask.is_empty());
    let live = select_reachable_modules_with_dedup(vec![input(ir, meta)], &roots, false);
    assert_eq!(live[0].ir.functions.len(), 2);
}

#[test]
fn assembly_and_legacy_members_stay_eager_and_envelope_is_verified() {
    let mut m = builder();
    m.add_global_asm(".text");
    define(&mut m, "unreferenced", IrLinkage::Private, &[]);
    let mut pm = member(m.finish(), WzModuleMeta::default());
    let (live, plans) = select_rlib_definitions(
        &[],
        &[(pm.summary.as_ref().unwrap(), false, 0)],
        &HashSet::new(),
        true,
    );
    assert_eq!(live, [true]);
    let (ir, _, mask) = plans[0].decode(&pm).unwrap();
    assert!(mask.is_empty());
    assert!(!ir.functions[0].blocks.is_empty());
    pm.summary = None;
    assert_eq!(BodySelection::default().decode(&pm).unwrap().0, ir);
    if let PendingWzirPayload::Owned(ref mut bytes) = pm.payload {
        let mid = bytes.len() / 2;
        bytes[mid] ^= 1;
    }
    assert!(plans[0].decode(&pm).is_err());
}

#[test]
fn scan_rlib_archive_lazy_defers_wzir_bytes_and_prunes_dead_members_zero_clone() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let mut live_mb = builder();
    define(&mut live_mb, "live_entry", IrLinkage::External, &[]);
    let live_wzlt = encode_wzlt_bundle_with_meta(&live_mb.finish(), &WzModuleMeta::default(), false)
        .unwrap();
    let live_obj = emit_lazy_stub_object("live_cgu", &target, &live_wzlt).unwrap();

    let mut dead_mb = builder();
    define(&mut dead_mb, "dead_only", IrLinkage::External, &[]);
    let dead_wzlt = encode_wzlt_bundle_with_meta(&dead_mb.finish(), &WzModuleMeta::default(), false)
        .unwrap();
    let dead_obj = emit_lazy_stub_object("dead_cgu", &target, &dead_wzlt).unwrap();

    let dir = std::env::temp_dir().join(format!(
        "wz-rlib-scan-lazy-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    let tmpl = dir.join("__WZ_PART__.rlib").to_string_lossy().into_owned();
    let mut temps = Vec::new();
    let archive_path = write_native_only_rlib_archive(
        &target,
        &tmpl,
        "lazy_dep",
        &[
            ("live.rcgu.o".to_owned(), live_obj),
            ("dead.rcgu.o".to_owned(), dead_obj),
        ],
        &mut temps,
    )
    .unwrap()
    .expect("archive written");

    assert!(rlib_contains_wzir(&archive_path));
    assert!(rlib_contains_lazy_stub(&archive_path));

    let scanned = scan_rlib_archive_lazy(1, "lazy_dep".into(), archive_path.clone(), false).unwrap();
    assert!(scanned.has_wzir);
    assert!(scanned.all_wzir_lazy);
    assert_eq!(scanned.pending_wzir.len(), 2);
    for pm in &scanned.pending_wzir {
        assert!(
            matches!(pm.payload, PendingWzirPayload::ArchiveRange { .. }),
            "expected ArchiveRange (zero-clone scan), got {:?}",
            pm.payload
        );
        assert!(pm.summary.is_some());
    }

    let entries = pending_entries(&scanned.pending_wzir);
    let roots = HashSet::from(["live_entry".to_string()]);
    let (live_mask, plans) = select_rlib_definitions(&[], &entries, &roots, true);
    assert_eq!(live_mask, [true, false]);

    // Surviving member reads exact WZLT slice from the archive on demand.
    let loaded = scanned.pending_wzir[0].load_bytes().unwrap();
    assert_eq!(&*loaded, live_wzlt.as_slice());
    let (ir, _, skipped) = plans[0].decode(&scanned.pending_wzir[0]).unwrap();
    assert_eq!(skipped, [false]);
    assert_eq!(ir.functions.len(), 1);
    assert_eq!(ir.functions[0].name, "live_entry");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn canonical_owner_priority_matches_merge_and_falls_back_on_legacy_and_alias() {
    // 1. External in order=1 beats LinkOnceOdr in order=0 (so order=0 is pruned completely!).
    let mut weak_mb = builder();
    define(&mut weak_mb, "shared_fn", IrLinkage::LinkOnceOdr, &[]);
    let weak_m = member(weak_mb.finish(), WzModuleMeta::default());

    let mut strong_mb = builder();
    define(&mut strong_mb, "shared_fn", IrLinkage::External, &[]);
    let strong_m = member(strong_mb.finish(), WzModuleMeta::default());

    let roots = HashSet::from(["shared_fn".to_string()]);
    let (live, plans) = select_rlib_definitions(
        &[],
        &[
            (weak_m.summary.as_ref().unwrap(), false, 0),
            (strong_m.summary.as_ref().unwrap(), false, 1),
        ],
        &roots,
        true,
    );
    assert_eq!(live, [false, true], "External winner must prune weaker candidate");
    let (ir, meta, mask) = plans[1].decode(&strong_m).unwrap();
    assert_eq!(mask, [false]);
    let selected = select_with_body_check(vec![input(ir, meta)], &roots, false, &[mask]).unwrap();
    assert_eq!(selected.len(), 1);
    assert_eq!(selected[0].ir.functions[0].meta.linkage, IrLinkage::External);

    // 2. Local seed (is_local=true, LinkOnceOdr) beats pending rlib (is_local=false, External).
    let mut local_mb = builder();
    define(&mut local_mb, "shared_fn", IrLinkage::LinkOnceOdr, &[]);
    let local_ir = local_mb.finish();
    let local_sum = WzSymbolSummary::from_ir_and_meta(&local_ir, &WzModuleMeta::default());
    let (live_vs_local, _) = select_rlib_definitions(
        &[(&local_sum, true, 0)],
        &[(strong_m.summary.as_ref().unwrap(), false, 1)],
        &roots,
        true,
    );
    assert_eq!(live_vs_local, [false], "local owner must beat non-local rlib External");

    // 3. Equal priority ties break by smallest deterministic `order`, even if passed out of order.
    let mut weak2_mb = builder();
    define(&mut weak2_mb, "shared_fn", IrLinkage::LinkOnceOdr, &[]);
    let weak2_m = member(weak2_mb.finish(), WzModuleMeta::default());
    let (live_tie, _) = select_rlib_definitions(
        &[],
        &[
            (weak_m.summary.as_ref().unwrap(), false, 10),
            (weak2_m.summary.as_ref().unwrap(), false, 3),
        ],
        &roots,
        true,
    );
    assert_eq!(live_tie, [false, true], "smaller deterministic order must win tie");

    // 4. Legacy summary lacking priority bits falls back to conservative union (both live).
    let mut legacy_weak = weak_m.summary.clone().unwrap();
    legacy_weak.func_prios.clear();
    legacy_weak.data_prios.clear();
    let (live_legacy, _) = select_rlib_definitions(
        &[],
        &[
            (&legacy_weak, false, 0),
            (strong_m.summary.as_ref().unwrap(), false, 1),
        ],
        &roots,
        true,
    );
    assert_eq!(live_legacy, [true, true], "legacy summary without prio must fall back to union");

    // 5. Alias candidate falls back to conservative union (both live).
    let mut alias_mb = builder();
    let inner = define(&mut alias_mb, "inner_impl", IrLinkage::Internal, &[]);
    alias_mb.add_alias("shared_fn", inner, IrLinkage::External, Visibility::Default);
    let alias_m = member(alias_mb.finish(), WzModuleMeta::default());
    let (live_alias, _) = select_rlib_definitions(
        &[],
        &[
            (strong_m.summary.as_ref().unwrap(), false, 0),
            (alias_m.summary.as_ref().unwrap(), false, 1),
        ],
        &roots,
        true,
    );
    assert_eq!(live_alias, [true, true], "alias candidate must fall back to union");
}

#[test]
fn init_array_data_section_is_rooted_in_wzrs_and_merge_without_link_section_meta() {
    let mut mb = builder();
    let ctor = define(&mut mb, "ctor_fn", IrLinkage::Internal, &[]);
    define(&mut mb, "dead_fn", IrLinkage::External, &[]);
    let slot = mb.add_data("ctor_slot", 8, DataSection::InitArray, vec![0; 8]);
    mb.module_mut().data_objects[slot.index()].linkage = IrLinkage::Internal;
    mb.add_data_reloc(slot, 0, GlobalRef::Func(ctor), 0);

    let pm = member(mb.finish(), WzModuleMeta::default());
    let empty_roots = HashSet::new();
    let (live, plans) = select_rlib_definitions(
        &[],
        &[(pm.summary.as_ref().unwrap(), false, 0)],
        &empty_roots,
        true,
    );
    assert_eq!(live, [true], "DataSection::InitArray must root its module in WZRS");
    let (ir, meta, mask) = plans[0].decode(&pm).unwrap();
    // ctor_fn (idx 0) kept, dead_fn (idx 1) skipped.
    assert_eq!(mask, [false, true]);
    let selected = select_with_body_check(vec![input(ir, meta)], &empty_roots, false, &[mask])
        .expect("select_with_body_check must succeed with zero retries");
    assert_eq!(selected.len(), 1);
    assert_eq!(selected[0].ir.functions.len(), 1);
    assert_eq!(selected[0].ir.functions[0].name, "ctor_fn");
    assert_eq!(selected[0].ir.data_objects.len(), 1);
}

#[test]
fn o0_selective_bodies_handles_upstream_o2_rlib_without_dedup_panic_or_retry() {
    // Simulates a `-O0` binary linking against `-O2` upstream `.rlib` CGUs containing
    // duplicate Rust-mangled internal functions plus dead/live functions.
    let mk_o2_cgu = |extra_name: &str| {
        let mut mb = builder();
        let helper = define(
            &mut mb,
            "_ZN4core3ptr13drop_in_place17h0123456789abcdefE",
            IrLinkage::Internal,
            &[],
        );
        let dead_internal = define(
            &mut mb,
            "_ZN4core3fmt5write17hfedcba9876543210E",
            IrLinkage::Internal,
            &[],
        );
        let live_fn = define(&mut mb, extra_name, IrLinkage::External, &[helper]);
        let dead_fn = define(&mut mb, "unused_o2_fn", IrLinkage::External, &[dead_internal]);
        for fid in [helper, dead_internal, live_fn, dead_fn] {
            mb.module_mut().defined_func_mut(fid).unwrap().meta.opt_level = OptLevel::Default;
        }
        member(mb.finish(), WzModuleMeta::default())
    };
    let cgu0 = mk_o2_cgu("needed_a");
    let cgu1 = mk_o2_cgu("needed_b");
    let members = [cgu0, cgu1];
    let entries = pending_entries(&members);
    let roots = HashSet::from(["needed_a".to_string(), "needed_b".to_string()]);

    let (live, plans) = select_rlib_definitions(&[], &entries, &roots, true);
    assert_eq!(live, [true, true]);

    let mut inputs = Vec::new();
    let mut masks = Vec::new();
    for (pm, plan) in members.iter().zip(plans) {
        let (ir, meta, mask) = plan.decode(pm).unwrap();
        // helper kept, dead_internal skipped, needed_* kept, unused_o2_fn skipped.
        assert_eq!(mask, [false, true, false, true]);
        masks.push(mask);
        inputs.push(input(ir, meta));
    }

    // `run_dedup = false` matches cross_crate.rs at -O0: no debug_assert panic, no retry!
    let kept = select_with_body_check(inputs, &roots, false, &masks)
        .expect("O0 selective decode with upstream -O2 rlibs must not retry");
    let kept_names: HashSet<String> = kept
        .iter()
        .flat_map(|m| m.ir.functions.iter().map(|f| f.name.clone()))
        .collect();
    assert!(kept_names.contains("needed_a"));
    assert!(kept_names.contains("needed_b"));
    assert!(!kept_names.contains("unused_o2_fn"));
}

#[test]
fn native_only_rlib_archive_aligns_macho_members_to_8_bytes() {
    let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
    let dir = std::env::temp_dir().join(format!(
        "wz_rlib_align_test_{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&dir);
    let tmpl = dir.join("libfoo.rlib");
    let members = vec![
        ("lib.rmeta-link".to_string(), vec![0xCF, 0xFA, 0xED, 0xFE, 1, 2, 3, 4, 5]),
        ("short.o".to_string(), vec![0xCF, 0xFA, 0xED, 0xFE, 9, 8, 7, 6]),
        (
            "very_long_member_name_exceeding_sixteen_bytes.o".to_string(),
            vec![0xCF, 0xFA, 0xED, 0xFE, 1, 2, 3],
        ),
    ];
    let mut temps = Vec::new();
    let out = write_native_only_rlib_archive(
        &target,
        tmpl.to_str().unwrap(),
        "foo",
        &members,
        &mut temps,
    )
    .unwrap()
    .unwrap();
    let data = std::fs::read(&out).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(data.starts_with(b"!<arch>\n"));
    let mut pos = 8usize;
    let mut seen = Vec::new();
    while pos + 60 <= data.len() {
        let hdr = std::str::from_utf8(&data[pos..pos + 60]).unwrap();
        let raw_name = hdr[0..16].trim_end();
        let total_size: usize = hdr[48..58].trim().parse().unwrap();
        let body_start = pos + 60;
        let (name, payload_start) = if let Some(rest) = raw_name.strip_prefix("#1/") {
            let nlen: usize = rest.parse().unwrap();
            let raw = &data[body_start..body_start + nlen];
            let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            (std::str::from_utf8(&raw[..end]).unwrap().to_string(), body_start + nlen)
        } else {
            (raw_name.to_string(), body_start)
        };
        assert_eq!(payload_start % 8, 0, "Mach-O member `{name}` payload at offset {payload_start} is not 8-byte aligned");
        seen.push(name);
        pos = body_start + total_size + (total_size % 2);
    }
    assert_eq!(
        seen,
        vec![
            "lib.rmeta-link",
            "short.o",
            "very_long_member_name_exceeding_sixteen_bytes.o"
        ]
    );
}

#[test]
fn an_elf_archive_of_link_metadata_alone_is_written_empty() {
    let dir = std::env::temp_dir().join(format!("wz-rmeta-link-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let template = dir.join("__WZ_PART__.rlib").to_string_lossy().into_owned();
    let metadata = ("lib.rmeta-link".to_owned(), b"for rustc's own link step".to_vec());
    let object = ("native.o".to_owned(), b"object".to_vec());
    let written = |triple: &str, name: &str, members: &[(String, Vec<u8>)]| {
        let target = TargetSpec::parse(triple).unwrap();
        let path = write_native_only_rlib_archive(&target, &template, name, members, &mut Vec::new())
            .unwrap()
            .unwrap();
        std::fs::read(path).unwrap()
    };
    let linux = "x86_64-unknown-linux-gnu";
    assert_eq!(written(linux, "metadata", std::slice::from_ref(&metadata)), b"!<arch>\n");
    assert!(written(linux, "mixed", &[metadata.clone(), object]).len() > 8);
    assert!(written("aarch64-apple-darwin", "mac", &[metadata]).len() > 8);
    std::fs::remove_dir_all(&dir).unwrap();
}
