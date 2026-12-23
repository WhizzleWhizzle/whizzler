//! External public-API integration tests for `wz-runtime`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use wz_runtime::content_cache::{
    ContentCache, ContentCacheConfig, ContentCacheError, MAX_SNAPSHOT_BYTES, WFC6_HEADER_SIZE,
    Wfc6Snapshot, publish_entries, with_function_cache, with_function_cache_at,
};
use wz_runtime::deferred_symbols::{
    DEFERRED_SYMBOL_PREFIX, DefinedSymbol, SymbolBinding, SymbolInventory, SymbolVisibility,
    encode_symbol_summary, find_all_deferred_native_code_symbols,
    find_deferred_native_code_symbol, is_deferred_native_code_symbol, scan_symbols,
};
use wz_runtime::driver_contract::{
    hashed_delta_dir_for, path_hash64, pruned_incremental_dir, wants_parallel_frontend_with_env,
};
use wz_runtime::env_registry::{
    ChildEnv, EnvCategory, EnvClass, EnvRegistry, EnvSource, affects_codegen, class_of,
    disables_lto_object_cache, keyword_env_flag_default_on, keyword_flag_is_on, lookup,
};
use wz_runtime::hash::{self, Blake3Hasher, Sha256Hasher};
use wz_runtime::lto_envelope::{
    LtoEnvelopeBuilder, LtoEnvelopeError, LtoEnvelopeRef, RecordKind, WZLT_PREFIX_V1,
};
use wz_runtime::worker_pool::{JobserverKind, WorkerPool};
use wz_runtime::{RmetaCache, RmetaCacheError};

fn scratch_dir(label: &str) -> PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "wz-runtime-integ-{label}-{}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn end_to_end_compiler_pipeline_runtime_contracts() {
    let dir = scratch_dir("pipeline");

    // 1. Build immutable ChildEnv from EnvSource via allow-list EnvRegistry.
    let reg = EnvRegistry::global();
    let src = EnvSource::from_pairs([
        ("WHIZZLER_OPT_LEVEL", "2"),
        ("WHIZZLER_FAST_DEPS", "1"),
        ("WHIZZLER_RMETA_CACHE_MB", "64"),
        ("UNRELATED_HOST_VAR", "ignored"),
    ]);
    let child_env = ChildEnv::from_source(&src, reg);
    assert_eq!(class_of("WHIZZLER_OPT_LEVEL"), Some(EnvCategory::CodegenAffecting));
    assert_eq!(lookup("WHIZZLER_FAST_DEPS").unwrap().class, EnvClass::CacheKeyNeutral);
    assert!(affects_codegen("WHIZZLER_OPT_LEVEL"));
    assert!(disables_lto_object_cache("WHIZZLER_OPT_LEVEL"));
    assert!(keyword_flag_is_on("yes"));
    assert!(keyword_env_flag_default_on("WHIZZLER_UNSET_INTEGRATION_VAR_42"));

    // 2. Driver incremental path derivation + parallel frontend check.
    let pool = WorkerPool::local(4);
    let raw_args: Vec<String> = vec![
        "--crate-name".into(),
        "demo".into(),
        "-C".into(),
        "incremental=/tmp/old".into(),
        "-Cincremental=/tmp/old2".into(),
        "src/lib.rs".into(),
    ];
    let pruned = pruned_incremental_dir(&raw_args);
    assert_eq!(pruned, vec!["--crate-name", "demo", "src/lib.rs"]);
    assert!(wants_parallel_frontend_with_env(&pruned, &child_env, pool.limit()));

    let delta = hashed_delta_dir_for(&dir, Path::new("/repo/crates/demo/src/lib.rs"));
    let expected_suffix = format!("delta-{:016x}", path_hash64(Path::new("/repo/crates/demo/src/lib.rs")));
    assert_eq!(delta.file_name().unwrap().to_str().unwrap(), expected_suffix);

    // 3. Produce WZLT v1 LTO bundles in parallel via WorkerPool and cache them in WFC6.
    let snap_path = dir.join("mono.wfc6");
    let cache = ContentCache::open(ContentCacheConfig {
        snapshot_path: Some(snap_path.clone()),
        ram_lru_bytes: 1024 * 1024,
        max_snapshot_bytes: MAX_SNAPSHOT_BYTES,
    })
    .unwrap();

    let env_fp = child_env.codegen_fingerprint();
    let work: Vec<u32> = (0..8).collect();
    let compiled: Vec<(u32, [u8; 32], Vec<u8>)> = pool.run_exactly(work, |cgu_id| {
        let mut key_h = Blake3Hasher::new_domain("wz.cgu.key.v1");
        key_h
            .field_digest("env_fp", &env_fp)
            .field_u32("cgu_id", cgu_id);
        let key = key_h.finalize();

        let sym_name = format!("{DEFERRED_SYMBOL_PREFIX}cgu_{cgu_id}");
        assert!(is_deferred_native_code_symbol(&sym_name));
        let inv = SymbolInventory {
            defined: vec![DefinedSymbol {
                name: sym_name,
                binding: SymbolBinding::Global,
                visibility: SymbolVisibility::Default,
            }],
            undefined: vec!["core_panic".into()],
            address_significant: vec![],
            inline_asm_refs: vec![],
        };
        let mut lto = LtoEnvelopeBuilder::new();
        lto.add_record(RecordKind::TargetMeta, 0, b"aarch64-apple-darwin".to_vec())
            .add_record(RecordKind::SymbolSummary, 0, encode_symbol_summary(&inv))
            .add_record(RecordKind::WzirBitcode, 0, vec![cgu_id as u8; 32]);
        let bundle = lto.encode().unwrap();
        assert_eq!(&bundle[0..8], &WZLT_PREFIX_V1);

        (cgu_id, key, bundle)
    });

    for (cgu_id, key, bundle) in &compiled {
        assert!(cache.put(*cgu_id, *key, bundle.clone()));
    }
    let stats = cache.publish().unwrap();
    assert_eq!(stats.entries_written, 8);
    assert_eq!(stats.entries_evicted, 0);

    // 4. Re-open WFC6 snapshot zero-copy, decode WZLT bundles, and scan deferred symbols.
    let snap = Wfc6Snapshot::open(&snap_path).unwrap();
    for (cgu_id, key, expected_bundle) in &compiled {
        let raw = snap.get(*cgu_id, *key).expect("WFC6 hit");
        assert_eq!(raw, expected_bundle.as_slice());

        let decoded = LtoEnvelopeRef::decode(raw).unwrap();
        assert_eq!(decoded.records().len(), 3);
        let found = find_deferred_native_code_symbol(raw).unwrap();
        assert_eq!(found, Some(format!("{DEFERRED_SYMBOL_PREFIX}cgu_{cgu_id}")));
        let all = find_all_deferred_native_code_symbols(raw).unwrap();
        assert_eq!(all.len(), 1);
        let scanned = scan_symbols(raw).unwrap();
        assert_eq!(scanned.undefined, vec!["core_panic"]);
    }

    // 5. Verify SHA-256 and BLAKE3 file hashing helpers against the published snapshot file.
    let file_b3 = hash::blake3_file(&snap_path).unwrap();
    let mem_b3 = hash::blake3_bytes(&fs::read(&snap_path).unwrap());
    assert!(hash::matches(&file_b3, &mem_b3));

    let file_sha = hash::sha256_file(&snap_path).unwrap();
    let mut sha_h = Sha256Hasher::new();
    sha_h.update(&fs::read(&snap_path).unwrap());
    assert!(hash::matches(&file_sha, &sha_h.finalize()));
    assert_eq!(hash::hex(&file_sha), hash::hex_of(&file_sha));

    // 6. Verify with_function_cache & with_function_cache_at ergonomics.
    let _ = with_function_cache(|c| c.ram_stats());
    let loaded_via_helper = with_function_cache_at(&snap_path, |c| {
        c.get(compiled[0].0, compiled[0].1).map(|v| v.len())
    })
    .unwrap();
    assert_eq!(loaded_via_helper, Some(compiled[0].2.len()));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wfc6_empty_snapshot_and_republish_overwrite_semantics() {
    let dir = scratch_dir("wfc6-repub");
    let snap_path = dir.join("empty_then_updated.wfc6");

    // Empty 0-entry snapshot is valid and exactly WFC6_HEADER_SIZE (44) bytes.
    let empty_stats =
        publish_entries::<&[u8]>(&snap_path, &[], MAX_SNAPSHOT_BYTES).unwrap();
    assert_eq!(empty_stats.entries_written, 0);
    assert_eq!(empty_stats.total_bytes as usize, WFC6_HEADER_SIZE);
    let empty_snap = Wfc6Snapshot::open(&snap_path).unwrap();
    assert_eq!(empty_snap.entry_count(), 0);
    assert!(empty_snap.get(0, [0u8; 32]).is_none());

    // Stage v1, publish, then overwrite same key with v2 in RAM and republish: v2 MUST win.
    let key = hash::blake3_bytes(b"hot_fn");
    let cache = ContentCache::open_at(&snap_path).unwrap();
    assert!(cache.put(7, key, b"code-v1".to_vec()));
    cache.publish().unwrap();
    assert_eq!(cache.get(7, key).unwrap().as_bytes(), b"code-v1");

    assert!(cache.put(7, key, b"code-v2-faster".to_vec()));
    let repub = cache.publish().unwrap();
    assert_eq!(repub.entries_written, 1);
    let snap2 = Wfc6Snapshot::open(&snap_path).unwrap();
    assert_eq!(snap2.get(7, key), Some(&b"code-v2-faster"[..]));

    // Reject invalid max_snapshot_bytes (< 44 or > 256 MiB).
    assert!(matches!(
        publish_entries::<&[u8]>(&snap_path, &[], 12),
        Err(ContentCacheError::InvalidMaxSnapshotBytes(12))
    ));
    assert!(matches!(
        publish_entries::<&[u8]>(&snap_path, &[], MAX_SNAPSHOT_BYTES + 1),
        Err(ContentCacheError::InvalidMaxSnapshotBytes(_))
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rmeta_cache_zero_byte_file_and_multithreaded_invalidation_stress() {
    let dir = scratch_dir("rmeta-stress");

    // 0-byte regular file must map cleanly without Unix EINVAL on mmap(len=0).
    let empty_file = dir.join("empty.rmeta");
    fs::write(&empty_file, b"").unwrap();
    let cache = Arc::new(RmetaCache::with_max_bytes(512));
    let empty_slice = cache.get_or_load(&empty_file).unwrap();
    assert!(empty_slice.is_empty());
    assert_eq!(empty_slice.as_bytes(), b"");

    // Missing file returns typed Io error.
    assert!(matches!(
        cache.get_or_load(&dir.join("missing.rmeta")),
        Err(RmetaCacheError::Io(_))
    ));

    // Concurrent readers + atomic file replacements must never return corrupted bytes or panic.
    let files: Vec<PathBuf> = (0..6)
        .map(|i| {
            let p = dir.join(format!("crate_{i}.rmeta"));
            fs::write(&p, vec![b'A' + i as u8; 128]).unwrap();
            p
        })
        .collect();

    let handles: Vec<_> = (0..4)
        .map(|tid| {
            let cache = Arc::clone(&cache);
            let files = files.clone();
            let dir = dir.clone();
            std::thread::spawn(move || {
                for step in 0..25usize {
                    let target = &files[(tid + step) % files.len()];
                    if tid == 0 && step % 5 == 0 {
                        let tmp = dir.join(format!("swap_{step}.tmp"));
                        let byte = b'0' + (step % 10) as u8;
                        fs::write(&tmp, vec![byte; 128]).unwrap();
                        fs::rename(&tmp, target).unwrap();
                    }
                    if let Ok(slice) = cache.get_or_load(target) {
                        assert_eq!(slice.len(), 128);
                        // Every slice must be completely uniform (no torn half-written reads).
                        let first = slice[0];
                        assert!(slice.iter().all(|&b| b == first));
                    }
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }

    assert!(cache.stats().mapped_bytes <= 512);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn lto_envelope_trailing_bytes_and_makeflags_quoted_fallback() {
    // Trailing garbage byte with matching payload_len & digest still fails closed.
    let mut builder = LtoEnvelopeBuilder::new();
    builder.add_record(RecordKind::TargetMeta, 0, b"x86_64-unknown-linux-gnu".to_vec());
    let mut valid = builder.encode().unwrap();
    valid.push(0xAA);
    let new_payload_len = (valid.len() - 52) as u64;
    valid[12..20].copy_from_slice(&new_payload_len.to_le_bytes());
    let digest = hash::blake3_bytes(&valid[52..]);
    valid[20..52].copy_from_slice(&digest);
    assert!(matches!(
        LtoEnvelopeRef::decode(&valid),
        Err(LtoEnvelopeError::TrailingBytes { .. })
    ));

    // Quoted nonexistent FIFO path with spaces falls back safely to CallerOnlyFallback.
    let pool = WorkerPool::from_makeflags(
        Some(r#"--jobserver-auth="fifo:/tmp/no such wz fifo path""#),
        Some(8),
    );
    assert_eq!(pool.jobserver_kind(), JobserverKind::CallerOnlyFallback);
    assert_eq!(pool.limit(), 1);
}
