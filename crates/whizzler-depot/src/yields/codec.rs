//! The yield card text format (D3.7): the facts of one build-script entry.

use crate::cast::codec::{escape_field, unescape_text};
use crate::hexkey::HexKey;
use crate::ledger::rel_path_is_safe;

const CARD_HEADER: &str = "whizzler-yield 1";
/// Files inside one `yields/<sss>/<key>/` entry.
pub(crate) const CARD_LEAF: &str = "card";
pub(crate) const PRINTOUT_LEAF: &str = "printout";
pub(crate) const OUTDIR_LEAF: &str = "outdir";
/// Cards larger than this are rejected unread.
pub(crate) const CARD_LIMIT_BYTES: u64 = 16 << 20;

/// One rerun-if-changed fingerprint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Watch {
    File { path: String, sha: HexKey },
    Link { path: String, target: String },
    Gone { path: String },
    Dir { path: String, sha: HexKey },
}

/// One entry of the `OUT_DIR` snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SnapItem {
    /// `sha` is the hash of the stored bytes (after token substitution).
    File { rel: String, mode: u32, size: u64, sha: HexKey, tokens: bool },
    Link { rel: String, target: String },
    Dir { rel: String, mode: u32 },
}

impl SnapItem {
    pub(crate) fn rel(&self) -> &str {
        match self {
            SnapItem::File { rel, .. } | SnapItem::Link { rel, .. } | SnapItem::Dir { rel, .. } => rel,
        }
    }
}

/// The facts of one build-script entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct YieldCard {
    pub package: String,
    pub watches: Vec<Watch>,
    /// Manifest-dir fingerprint, only when the script declared no rerun-if-changed.
    pub watch_all: Option<HexKey>,
    pub env_watches: Vec<(String, Option<String>)>,
    pub printout_size: u64,
    pub printout_sha: HexKey,
    pub items: Vec<SnapItem>,
}

fn octal(text: &str) -> Option<u32> {
    if text.is_empty() || !text.bytes().all(|b| (b'0'..=b'7').contains(&b)) {
        return None;
    }
    u32::from_str_radix(text, 8).ok().filter(|m| *m <= 0o7777)
}

fn decimal(text: &str) -> Option<u64> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

impl YieldCard {
    pub(crate) fn encode(&self) -> String {
        let esc = |s: &str| escape_field(s.as_bytes());
        let mut lines = vec![format!("package {}", esc(&self.package))];
        for watch in &self.watches {
            lines.push(match watch {
                Watch::File { path, sha } => format!("watch file {sha} {}", esc(path)),
                Watch::Link { path, target } => format!("watch link - {} {}", esc(path), esc(target)),
                Watch::Gone { path } => format!("watch gone - {}", esc(path)),
                Watch::Dir { path, sha } => format!("watch dir {sha} {}", esc(path)),
            });
        }
        if let Some(sha) = &self.watch_all {
            lines.push(format!("watchall {sha}"));
        }
        for (name, value) in &self.env_watches {
            lines.push(match value {
                Some(value) => format!("envwatch set {} {}", esc(name), esc(value)),
                None => format!("envwatch unset {}", esc(name)),
            });
        }
        lines.push(format!("printout {} {}", self.printout_size, self.printout_sha));
        for item in &self.items {
            lines.push(match item {
                SnapItem::File { rel, mode, size, sha, tokens } => {
                    let how = if *tokens { "tokens" } else { "plain" };
                    format!("item file {mode:o} {size} {sha} {how} {}", esc(rel))
                }
                SnapItem::Link { rel, target } => format!("item link - - {} {}", esc(target), esc(rel)),
                SnapItem::Dir { rel, mode } => format!("item dir {mode:o} - - {}", esc(rel)),
            });
        }
        let count = lines.len();
        let mut out = format!("{CARD_HEADER}\n");
        for line in lines {
            out.push_str(&line);
            out.push('\n');
        }
        out.push_str(&format!("end {count}\n"));
        out
    }

    /// Strict decoder: unknown lines, wrong order, bad hashes, unsafe paths or a wrong
    /// count reject the card.
    pub(crate) fn decode(bytes: &[u8]) -> Option<YieldCard> {
        if bytes.len() as u64 > CARD_LIMIT_BYTES {
            return None;
        }
        let text = std::str::from_utf8(bytes).ok()?;
        let lines: Vec<&str> = text.strip_suffix('\n')?.split('\n').collect();
        let (last, middle) = lines.split_last()?;
        let (first, middle) = middle.split_first()?;
        if *first != CARD_HEADER {
            return None;
        }
        let count = decimal(last.strip_prefix("end ")?)?;
        if count != middle.len() as u64 {
            return None;
        }
        let mut rest = middle.iter();
        let package = unescape_text(rest.next()?.strip_prefix("package ")?)?;
        let mut card = YieldCard {
            package,
            watches: Vec::new(),
            watch_all: None,
            env_watches: Vec::new(),
            printout_size: 0,
            printout_sha: HexKey::from_digest(&[0; 32]),
            items: Vec::new(),
        };
        // 0 watch, 1 watchall, 2 envwatch, 3 printout seen, 4 items
        let mut phase = 0u8;
        for line in rest {
            let f: Vec<&str> = line.split(' ').collect();
            match f.as_slice() {
                ["watch", kind, a, path] if phase == 0 => card.watches.push(match *kind {
                    "file" => Watch::File { path: nonempty(unescape_text(path)?)?, sha: HexKey::parse(a)? },
                    "dir" => Watch::Dir { path: nonempty(unescape_text(path)?)?, sha: HexKey::parse(a)? },
                    "gone" if *a == "-" => Watch::Gone { path: nonempty(unescape_text(path)?)? },
                    _ => return None,
                }),
                ["watch", "link", "-", path, target] if phase == 0 => {
                    card.watches.push(Watch::Link { path: nonempty(unescape_text(path)?)?, target: unescape_text(target)? });
                }
                ["watchall", sha] if phase == 0 && card.watches.is_empty() => {
                    phase = 1;
                    card.watch_all = Some(HexKey::parse(sha)?);
                }
                ["envwatch", "set", name, value] if phase <= 2 => {
                    phase = 2;
                    card.env_watches.push((nonempty(unescape_text(name)?)?, Some(unescape_text(value)?)));
                }
                ["envwatch", "unset", name] if phase <= 2 => {
                    phase = 2;
                    card.env_watches.push((nonempty(unescape_text(name)?)?, None));
                }
                ["printout", size, sha] if phase <= 2 => {
                    phase = 3;
                    card.printout_size = decimal(size)?;
                    card.printout_sha = HexKey::parse(sha)?;
                }
                ["item", "file", mode, size, sha, how, rel] if phase >= 3 => {
                    phase = 4;
                    let tokens = match *how {
                        "tokens" => true,
                        "plain" => false,
                        _ => return None,
                    };
                    card.items.push(SnapItem::File {
                        rel: safe_rel(unescape_text(rel)?)?,
                        mode: octal(mode)?,
                        size: decimal(size)?,
                        sha: HexKey::parse(sha)?,
                        tokens,
                    });
                }
                ["item", "link", "-", "-", target, rel] if phase >= 3 => {
                    phase = 4;
                    card.items.push(SnapItem::Link { rel: safe_rel(unescape_text(rel)?)?, target: nonempty(unescape_text(target)?)? });
                }
                ["item", "dir", mode, "-", "-", rel] if phase >= 3 => {
                    phase = 4;
                    card.items.push(SnapItem::Dir { rel: safe_rel(unescape_text(rel)?)?, mode: octal(mode)? });
                }
                _ => return None,
            }
        }
        if phase < 3 {
            return None;
        }
        Some(card)
    }
}

fn nonempty(s: String) -> Option<String> {
    (!s.is_empty()).then_some(s)
}

fn safe_rel(s: String) -> Option<String> {
    rel_path_is_safe(&s).then_some(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hexkey::hash_of_bytes;

    fn sample() -> YieldCard {
        YieldCard {
            package: "openssl-sys".into(),
            watches: vec![
                Watch::File { path: "/src/build.rs".into(), sha: hash_of_bytes(b"b") },
                Watch::Link { path: "/src/link".into(), target: "../x y".into() },
                Watch::Gone { path: "/src/missing".into() },
                Watch::Dir { path: "/src/vendor".into(), sha: hash_of_bytes(b"v") },
            ],
            watch_all: None,
            env_watches: vec![("OPENSSL_DIR".into(), Some("/opt/ssl".into())), ("EMPTY".into(), Some(String::new())), ("NOPE".into(), None)],
            printout_size: 42,
            printout_sha: hash_of_bytes(b"p"),
            items: vec![
                SnapItem::Dir { rel: "include".into(), mode: 0o700 },
                SnapItem::File { rel: "include/a.h".into(), mode: 0o600, size: 3, sha: hash_of_bytes(b"a.h"), tokens: true },
                SnapItem::Link { rel: "lib.so".into(), target: "lib.so.1".into() },
            ],
        }
    }

    #[test]
    fn yield_card_round_trip() {
        let card = sample();
        let text = card.encode();
        assert!(text.starts_with("whizzler-yield 1\npackage openssl-sys\n"));
        assert!(text.contains("item dir 700 - - include\n"));
        assert!(text.ends_with("end 12\n"));
        assert_eq!(YieldCard::decode(text.as_bytes()), Some(card));
        let all = YieldCard { watches: vec![], watch_all: Some(hash_of_bytes(b"m")), ..sample() };
        assert_eq!(YieldCard::decode(all.encode().as_bytes()), Some(all));
    }

    #[test]
    fn yield_card_rejects_strictly() {
        let good = sample().encode();
        for bad in [
            good.replace("end 12", "end 11"),
            good.replace("whizzler-yield 1", "whizzler-yield 2"),
            good.replace("item file 600", "item file 900"),
            good.replace("include/a.h", "../a.h"),
            good.replace(" tokens ", " maybe "),
            good.replace("printout 42", "printout x"),
            format!("{good}x\n"),
        ] {
            assert!(YieldCard::decode(bad.as_bytes()).is_none(), "{bad}");
        }
        let both = good.replace("printout 42", &format!("watchall {}\nprintout 42", hash_of_bytes(b"m"))).replace("end 12", "end 13");
        assert!(YieldCard::decode(both.as_bytes()).is_none(), "watchall excludes watch lines");
    }
}
