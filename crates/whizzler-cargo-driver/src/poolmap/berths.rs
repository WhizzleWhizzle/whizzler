//! Crew directory layout (design D5): `$WHIZZLER_HOME/crew/` with `one-NN.*` and
//! `many-NN.*` files, and the `/tmp` / `$TMPDIR` fallbacks for long socket paths.

use std::path::{Path, PathBuf};

use wz_runtime::conductor::sha256::hex_of;

/// The pool directory under the whizzler home.
pub const CREW_DIR: &str = "crew";
/// Berths per lane are numbered `00..=31`.
pub const BERTH_LIMIT_COUNT: u8 = 32;
/// Fallback socket directories are `<base>/wz-crew-<uid>/<16 hex>/`.
const FALLBACK_PREFIX: &str = "wz-crew-";
/// Socket names longer than this do not fit in `sun_path` (103 usable bytes on macOS, 107 on Linux).
pub const SOCKET_PATH_LIMIT_BYTES: usize = if cfg!(target_os = "linux") || cfg!(target_os = "android") { 107 } else { 103 };

/// The two pool lanes: serial and parallel frontend workers never mix (§3.3.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Lane {
    One,
    Many,
}

impl Lane {
    /// The file-name word: `one` or `many`.
    pub fn file_word(self) -> &'static str {
        match self {
            Lane::One => "one",
            Lane::Many => "many",
        }
    }

    /// The word `pool list` shows: `serial` or `parallel`.
    pub fn shown(self) -> &'static str {
        match self {
            Lane::One => "serial",
            Lane::Many => "parallel",
        }
    }
}

/// The files of one berth: socket (or Windows endpoint file), lock and identity badge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BerthFiles {
    pub lane: Lane,
    pub berth: u8,
    pub rendezvous: PathBuf,
    pub hold: PathBuf,
    pub badge: PathBuf,
}

/// `<home>/crew`.
pub fn crew_quarters(home: &Path) -> PathBuf {
    home.join(CREW_DIR)
}

/// `<lane>-NN.<ext>`.
pub fn berth_leaf(lane: Lane, berth: u8, ext: &str) -> String {
    format!("{}-{berth:02}.{ext}", lane.file_word())
}

/// Parses a rendezvous file name `<lane>-NN.rv`.
pub fn parse_rendezvous_leaf(name: &str) -> Option<(Lane, u8)> {
    let stem = name.strip_suffix(".rv")?;
    let (word, number) = stem.split_once('-')?;
    let lane = match word {
        "one" => Lane::One,
        "many" => Lane::Many,
        _ => return None,
    };
    if number.len() != 2 || !number.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let berth: u8 = number.parse().ok()?;
    (berth < BERTH_LIMIT_COUNT).then_some((lane, berth))
}

/// Every candidate socket directory, in preference order, existing or not.
fn rendezvous_candidates(home: &Path) -> Vec<PathBuf> {
    let crew = crew_quarters(home);
    let mut dirs = vec![crew.clone()];
    if cfg!(unix) {
        let tag = fallback_tag(&crew);
        let user_dir = format!("{FALLBACK_PREFIX}{}", crew_owner_uid());
        dirs.push(Path::new("/tmp").join(&user_dir).join(&tag));
        if let Some(tmp) = std::env::var_os("TMPDIR").filter(|v| !v.is_empty()) {
            let alt = PathBuf::from(tmp).join(&user_dir).join(&tag);
            if !dirs.contains(&alt) {
                dirs.push(alt);
            }
        }
    }
    dirs
}

/// First 16 hex of `sha256(absolute crew dir)`.
fn fallback_tag(crew: &Path) -> String {
    let absolute = if crew.is_absolute() {
        crew.to_path_buf()
    } else {
        std::env::current_dir().map(|cwd| cwd.join(crew)).unwrap_or_else(|_| crew.to_path_buf())
    };
    hex_of(absolute.as_os_str().as_encoded_bytes())[..16].to_string()
}

pub fn crew_owner_uid() -> u32 {
    #[cfg(unix)]
    {
        // SAFETY: geteuid has no preconditions and cannot fail.
        unsafe { libc::geteuid() }
    }
    #[cfg(not(unix))]
    {
        0
    }
}

/// Crew dir, `/tmp` fallback, `$TMPDIR` fallback (existing only).
/// A directory reached without following a symlink: neither it nor (for the `/tmp`
/// fallbacks) its per-user parent may be a symlink (§12.23).
pub fn real_dir_unfollowed(dir: &Path) -> bool {
    std::fs::symlink_metadata(dir).is_ok_and(|m| m.is_dir())
}

pub fn rendezvous_dirs(home: &Path) -> Vec<PathBuf> {
    let crew = crew_quarters(home);
    rendezvous_candidates(home)
        .into_iter()
        .filter(|dir| real_dir_unfollowed(dir))
        .filter(|dir| *dir == crew || dir.parent().is_some_and(real_dir_unfollowed))
        .collect()
}

/// The directory sockets of this home use: the first candidate where the longest
/// socket name fits in `sun_path` (always the crew dir on Windows).
pub fn rendezvous_dir(home: &Path) -> PathBuf {
    let longest = berth_leaf(Lane::Many, BERTH_LIMIT_COUNT - 1, "rv");
    let candidates = rendezvous_candidates(home);
    if cfg!(windows) {
        return candidates[0].clone();
    }
    candidates
        .iter()
        .find(|dir| dir.join(&longest).as_os_str().len() <= SOCKET_PATH_LIMIT_BYTES)
        .unwrap_or(&candidates[0])
        .clone()
}

/// True when the longest socket path of `dir` fits in `sun_path`.
pub fn socket_paths_fit(dir: &Path) -> bool {
    cfg!(windows) || dir.join(berth_leaf(Lane::Many, BERTH_LIMIT_COUNT - 1, "rv")).as_os_str().len() <= SOCKET_PATH_LIMIT_BYTES
}

/// The files of one berth; the rendezvous dir is chosen by `sun_path` length.
pub fn berth_files(home: &Path, lane: Lane, berth: u8) -> BerthFiles {
    let crew = crew_quarters(home);
    BerthFiles {
        lane,
        berth,
        rendezvous: rendezvous_dir(home).join(berth_leaf(lane, berth, "rv")),
        hold: crew.join(berth_leaf(lane, berth, "hold")),
        badge: crew.join(berth_leaf(lane, berth, "badge")),
    }
}

/// The pid recorded in a badge (`crew-badge 1\n<fingerprint>\npid <n>\n`).
pub fn badge_pid(badge: &Path) -> Option<u32> {
    let text = std::fs::read_to_string(badge).ok()?;
    let mut lines = text.lines();
    if lines.next()? != "crew-badge 1" {
        return None;
    }
    lines.find_map(|line| line.strip_prefix("pid ")).and_then(|pid| pid.trim().parse().ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn berths_name_files_by_lane_and_number() {
        let files = berth_files(Path::new("/h"), Lane::Many, 7);
        assert_eq!(files.hold, Path::new("/h/crew/many-07.hold"));
        assert_eq!(files.badge, Path::new("/h/crew/many-07.badge"));
        assert_eq!(files.rendezvous, Path::new("/h/crew/many-07.rv"), "short homes keep sockets in the crew dir");
        assert_eq!(parse_rendezvous_leaf("one-03.rv"), Some((Lane::One, 3)));
        assert_eq!(parse_rendezvous_leaf("many-31.rv"), Some((Lane::Many, 31)));
        for bad in ["many-32.rv", "one-3.rv", "two-01.rv", "one-01.hold", "one-0x.rv"] {
            assert_eq!(parse_rendezvous_leaf(bad), None, "{bad}");
        }
        assert_eq!(crew_quarters(Path::new("/h")), Path::new("/h/crew"));
    }

    #[cfg(unix)]
    #[test]
    fn berths_long_homes_fall_back_to_a_private_tmp_dir() {
        let long_home = PathBuf::from(format!("/{}", "x".repeat(120)));
        let files = berth_files(&long_home, Lane::One, 0);
        let dir = files.rendezvous.parent().unwrap();
        assert!(dir.starts_with("/tmp") || dir.starts_with(std::env::var("TMPDIR").unwrap_or_default()), "{dir:?}");
        assert!(dir.parent().unwrap().file_name().unwrap().to_string_lossy().starts_with("wz-crew-"));
        assert_eq!(dir.file_name().unwrap().len(), 16);
        assert_eq!(files.hold.parent().unwrap(), long_home.join("crew"), "locks and badges stay home");
    }

    #[cfg(unix)]
    #[test]
    fn berths_symlinked_crew_dir_is_never_used() {
        let dir = crate::chores::burrow::scratch_den_in(Path::new("/tmp"), "berth-link");
        let (elsewhere, home) = (dir.join("elsewhere"), dir.join("home"));
        for made in [&elsewhere, &home] {
            std::fs::create_dir(made).unwrap();
        }
        std::os::unix::fs::symlink(&elsewhere, home.join("crew")).unwrap();
        assert!(!rendezvous_dirs(&dir.join("home")).contains(&dir.join("home/crew")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn berths_badge_pid_reads_the_third_line() {
        let dir = crate::chores::burrow::scratch_den("badge");
        let badge = dir.join("one-00.badge");
        let pid_after_writing = |text: &str| {
            std::fs::write(&badge, text).unwrap();
            badge_pid(&badge)
        };
        assert_eq!(pid_after_writing("crew-badge 1\nabcdef\npid 4242\n"), Some(4242));
        assert_eq!(pid_after_writing("other 1\npid 1\n"), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
