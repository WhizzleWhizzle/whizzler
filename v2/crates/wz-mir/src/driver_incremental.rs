use super::{WzBackendEnv, incremental_mode_tag};
use std::path::{Path, PathBuf};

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
