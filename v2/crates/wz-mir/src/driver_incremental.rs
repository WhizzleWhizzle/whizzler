use super::{WzBackendEnv, WzLtoMode, backend_image_digest};
use std::fs;
use std::path::{Path, PathBuf};

fn hash_field(h: &mut blake3::Hasher, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// Deterministic tag (`wz-<16hex>`) identifying the active backend image digest and
/// EVERY `WzBackendEnv` mode flag that affects emitted artifacts — including PGO mode
/// and the BLAKE3 content digest of the active `.wzpgo` profile (`TS-1602`).
pub fn incremental_mode_tag(env: &WzBackendEnv) -> Option<String> {
    let image = backend_image_digest()?;
    let mut h = blake3::Hasher::new();
    hash_field(&mut h, b"wz-incr-mode-v5");
    hash_field(&mut h, &image);
    hash_field(&mut h, &[u8::from(env.dev_lazy)]);
    hash_field(&mut h, &[u8::from(env.live_dispatch)]);
    hash_field(&mut h, &[u8::from(env.lazy_libs)]);
    hash_field(&mut h, &[u8::from(env.dev_early_cutoff)]);
    hash_field(&mut h, &[u8::from(env.fast_deps_skip)]);
    let lto_byte = match env.lto_mode {
        None => 0u8,
        Some(WzLtoMode::Off) => 1u8,
        Some(WzLtoMode::Auto) => 2u8,
        Some(WzLtoMode::Thin) => 3u8,
        Some(WzLtoMode::Fat) => 4u8,
    };
    hash_field(&mut h, &[lto_byte]);
    hash_field(&mut h, &[u8::from(env.ir_only_emitter)]);
    hash_field(&mut h, &[u8::from(env.arm64_emitter)]);
    hash_field(&mut h, &[u8::from(env.x86_64_emitter)]);
    hash_field(&mut h, &[u8::from(env.wasm_emitter)]);

    // Fold PGO mode tag and active `.wzpgo` content digest so `-C incremental` never
    // reuses stale `.rcgu.o` WorkProducts across PGO mode/profile changes.
    let pgo_mode_byte = match env.pgo_mode {
        wz_runtime::WzPgoMode::Off => 0u8,
        wz_runtime::WzPgoMode::Record => 1u8,
        wz_runtime::WzPgoMode::Sample => 2u8,
        wz_runtime::WzPgoMode::Use => 3u8,
        wz_runtime::WzPgoMode::Auto => 4u8,
    };
    hash_field(&mut h, &[pgo_mode_byte]);
    if let Some(ref prof_path) = env.pgo_profile {
        hash_field(&mut h, b"pgo-profile");
        if let Ok(raw) = fs::read(prof_path) {
            let digest = blake3::hash(&raw);
            hash_field(&mut h, digest.as_bytes());
        } else {
            // File absent/unreadable: fold its path string so missing vs present still differs.
            hash_field(&mut h, b"missing");
            hash_field(&mut h, prof_path.to_string_lossy().as_bytes());
        }
    } else {
        hash_field(&mut h, b"no-pgo-profile");
    }

    let hex = h.finalize().to_hex();
    Some(format!("wz-{}", &hex[..16]))
}

pub fn scope_incremental_dir(dir: &Path, env: &WzBackendEnv) -> Option<PathBuf> {
    let tag = incremental_mode_tag(env)?;
    if dir.file_name().and_then(|n| n.to_str()) == Some(tag.as_str()) {
        Some(dir.to_path_buf())
    } else {
        Some(dir.join(tag))
    }
}

pub fn incremental_dir_matches_mode(dir: &Path, env: &WzBackendEnv) -> bool {
    let Some(tag) = incremental_mode_tag(env) else {
        return false;
    };
    dir.file_name().and_then(|n| n.to_str()) == Some(tag.as_str())
}

#[test]
fn incremental_mode_tag_isolates_live_dispatch() {
    let parse = |value: Option<&str>| {
        WzBackendEnv::parse(|key| match key {
            "WHIZZLER_LIVE_DISPATCH" => value.map(str::to_owned),
            _ => None,
        })
        .unwrap()
    };
    let root = Path::new("incremental");
    let ordinary = parse(None);
    let live = parse(Some("1"));
    let a = scope_incremental_dir(root, &ordinary).unwrap();
    let b = scope_incremental_dir(root, &live).unwrap();
    assert_ne!(a, b);
    assert!(incremental_dir_matches_mode(&a, &parse(Some("0"))));
    assert!(incremental_dir_matches_mode(&b, &parse(Some("TrUe"))));
    assert!(!incremental_dir_matches_mode(&a, &live));
    assert!(!incremental_dir_matches_mode(&b, &ordinary));
    assert_eq!(scope_incremental_dir(&b, &live).unwrap(), b);
}

#[test]
fn incremental_mode_tag_isolates_dev_early_cutoff() {
    let parse = |value: Option<&str>| {
        WzBackendEnv::parse(|key| match key {
            "WHIZZLER_DEV_EARLY_CUTOFF" => value.map(str::to_owned),
            _ => None,
        })
        .unwrap()
    };
    let root = Path::new("incremental");
    let default_on = parse(None);
    let off = parse(Some("0"));
    assert_eq!(scope_incremental_dir(root, &default_on), scope_incremental_dir(root, &parse(Some("1"))));
    assert_ne!(scope_incremental_dir(root, &default_on), scope_incremental_dir(root, &off));
    assert_eq!(scope_incremental_dir(root, &off), scope_incremental_dir(root, &parse(Some("false"))));
}

#[test]
fn incremental_mode_tag_isolates_fast_deps_skip() {
    let parse = |value: Option<&str>| {
        WzBackendEnv::parse(|key| match key {
            "WHIZZLER_FAST_DEPS_SKIP" => value.map(str::to_owned),
            _ => None,
        })
        .unwrap()
    };
    let root = Path::new("incremental");
    let default_off = parse(None);
    let on = parse(Some("1"));
    assert_eq!(scope_incremental_dir(root, &default_off), scope_incremental_dir(root, &parse(Some("0"))));
    assert_eq!(scope_incremental_dir(root, &default_off), scope_incremental_dir(root, &parse(Some("false"))));
    assert_ne!(scope_incremental_dir(root, &default_off), scope_incremental_dir(root, &on));
    assert_eq!(scope_incremental_dir(root, &on), scope_incremental_dir(root, &parse(Some("TrUe"))));
}
