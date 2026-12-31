use std::fs;
use std::time::{Duration, Instant, SystemTime};

use super::super::fixture::{Scene, git, scene};
use super::super::{CastRecording, CastTry};
use super::verify_noop_seal;

fn with_gitlink(tag: &str) -> Scene {
    let s = scene(tag);
    fs::create_dir_all(s.repo.join("assets/sub")).unwrap();
    git(
        &s.repo,
        &[
            "update-index",
            "--add",
            "--cacheinfo",
            "160000,1111111111111111111111111111111111111111,assets/sub",
        ],
    );
    git(&s.repo, &["commit", "-qm", "empty submodule"]);
    s
}

fn record(s: &Scene) {
    let plan = s.plan().unwrap();
    let listing = s.fake_build(plan.shelf(), b"app");
    let done = SystemTime::now() + Duration::from_secs(3);
    let names = s
        .depot
        .seal_captured_noop(&plan, &listing, done, done)
        .unwrap();
    assert_eq!(verify_noop_seal(&plan), Some(1));
    assert!(matches!(
        s.depot
            .record_cast_with_env_names(&plan, &listing, Some(&names)),
        CastRecording::Recorded { artifacts: 1 }
    ));
}

#[test]
fn empty_gitlink_allows_clean_target_replay() {
    let s = with_gitlink("gitlink-replay");
    record(&s);
    fs::remove_dir_all(s.plan().unwrap().yard()).unwrap();
    let replay = s.plan().unwrap();
    assert!(matches!(
        s.depot.try_cast(&replay, Instant::now(), true),
        CastTry::Restored { artifacts: 1, .. }
    ));
    assert_eq!(fs::read(replay.shelf().join("app")).unwrap(), b"app");
}

#[test]
fn populated_gitlink_invalidates_seal_and_cold_replay() {
    let s = with_gitlink("gitlink-populated");
    record(&s);
    let plan = s.plan().unwrap();
    fs::write(s.repo.join("assets/sub/new"), b"changed").unwrap();
    assert_eq!(verify_noop_seal(&plan), None);
    assert!(s.plan().is_none());
    fs::remove_dir_all(plan.yard()).unwrap();
    assert!(s.plan().is_none());
}

#[test]
fn staged_gitlink_change_cannot_seed_a_cold_replay() {
    let s = with_gitlink("gitlink-staged");
    record(&s);
    fs::remove_dir_all(s.plan().unwrap().yard()).unwrap();
    git(
        &s.repo,
        &[
            "update-index",
            "--cacheinfo",
            "160000,2222222222222222222222222222222222222222,assets/sub",
        ],
    );
    assert!(s.plan().is_none());
}

#[test]
fn replaced_gitlink_cannot_be_sealed_as_an_ordinary_file() {
    let s = with_gitlink("gitlink-replaced");
    let plan = s.plan().unwrap();
    let listing = s.fake_build(plan.shelf(), b"app");
    let sub = s.repo.join("assets/sub");
    fs::remove_dir(&sub).unwrap();
    fs::write(sub, b"replacement").unwrap();
    let done = SystemTime::now() + Duration::from_secs(3);
    assert!(
        s.depot
            .seal_captured_noop(&plan, &listing, done, done)
            .is_none()
    );
}
