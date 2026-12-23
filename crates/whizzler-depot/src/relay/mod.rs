//! Sharing and upstream (§11.11, D3.13): the [`Upstream`] choice from
//! `WHIZZLER_UPSTREAM_STORE`, the HTTP mirror client, and the read-only server.

mod curl;
mod http;
pub(crate) mod routes;
mod serve;

use std::path::{Path, PathBuf};

pub use serve::ShareServer;

use crate::fsguard::dock_leaf;
use crate::layout::{Depot, DepotOptions, AREA_DOCK};
use crate::edition::EDITION_AREA;

/// `WHIZZLER_UPSTREAM_STORE`: read-only upstream (HTTP mirror or another depot root).
pub(crate) const ENV_UPSTREAM_STORE: &str = "WHIZZLER_UPSTREAM_STORE";

pub const SHARE_DEFAULT_BIND: &str = "127.0.0.1:7171";
pub const RELAY_SLOT_LIMIT: usize = 32;

/// Body caps for fetched listings and unit entries, and for objects.
pub(crate) const LISTING_FETCH_CAP_BYTES: u64 = 16 << 20;
pub(crate) const ENTRY_FETCH_CAP_BYTES: u64 = 16 << 20;
pub(crate) const OBJECT_FETCH_CAP_BYTES: u64 = 512 << 20;

/// Where reads fall through to after the local depot.
pub enum Upstream {
    Depot(Depot),
    Http(HttpMirror),
}

/// An `http://` or `https://` mirror of a depot root.
pub struct HttpMirror {
    secure: bool,
    host: String,
    port: u16,
    base: String,
    spool: Option<PathBuf>,
}

/// The answer to one GET.
pub enum Fetched {
    Body(Vec<u8>),
    NotFound,
}

impl HttpMirror {
    /// `http[s]://host[:port][/base]`; IPv6 hosts in brackets. Trailing slashes are ignored.
    pub fn parse(url: &str) -> Result<HttpMirror, String> {
        let (secure, rest) = if let Some(rest) = url.strip_prefix("http://") {
            (false, rest)
        } else if let Some(rest) = url.strip_prefix("https://") {
            (true, rest)
        } else {
            return Err(format!("{url} is not an http:// or https:// URL"));
        };
        let (authority, path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, ""),
        };
        if authority.contains('@') || path.contains(['?', '#']) || authority.contains(['?', '#']) {
            return Err(format!("{url} has parts a mirror URL cannot have"));
        }
        let (host, port_text) = if let Some(inner) = authority.strip_prefix('[') {
            let close = inner.find(']').ok_or_else(|| format!("{url} has an unclosed IPv6 bracket"))?;
            let host = &inner[..close];
            let after = &inner[close + 1..];
            let port = match after {
                "" => None,
                p => Some(p.strip_prefix(':').ok_or_else(|| format!("{url} has junk after the IPv6 address"))?),
            };
            (host, port)
        } else {
            match authority.split_once(':') {
                Some((host, port)) => (host, Some(port)),
                None => (authority, None),
            }
        };
        if host.is_empty() {
            return Err(format!("{url} has an empty host"));
        }
        let port = match port_text {
            None => {
                if secure {
                    443
                } else {
                    80
                }
            }
            Some(p) => p.parse::<u16>().map_err(|_| format!("{url} has a bad port {p:?}"))?,
        };
        let base = path.trim_end_matches('/').to_string();
        Ok(HttpMirror { secure, host: host.to_string(), port, base, spool: None })
    }

    /// GET a route relative to the mirror base. 200 → body, 404 → not found, else error.
    pub fn get(&self, route: &str, cap: u64) -> Result<Fetched, String> {
        let path = format!("{}/{}", self.base, route.trim_start_matches('/'));
        if self.secure {
            let host = if self.host.contains(':') { format!("[{}]", self.host) } else { self.host.clone() };
            let url = format!("https://{host}:{}{path}", self.port);
            let dir = self.spool.clone().filter(|d| d.is_dir()).unwrap_or_else(std::env::temp_dir);
            curl::fetch(&url, cap, &dir.join(dock_leaf("fetch")))
        } else {
            http::fetch(&self.host, self.port, &path, cap)
        }
    }
}

/// The upstream named by `WHIZZLER_UPSTREAM_STORE`, if any (§11.4.8).
pub fn upstream_from_env(local_root: &Path) -> Option<Upstream> {
    let value = std::env::var_os(ENV_UPSTREAM_STORE)?;
    let text = value.to_string_lossy();
    if text.trim().is_empty() {
        return None;
    }
    if text.starts_with("http://") || text.starts_with("https://") {
        let mut mirror = HttpMirror::parse(text.trim()).ok()?;
        mirror.spool = Some(local_root.join(EDITION_AREA).join(AREA_DOCK));
        return Some(Upstream::Http(mirror));
    }
    let path = PathBuf::from(&value);
    let same = match (std::fs::canonicalize(&path), std::fs::canonicalize(local_root)) {
        (Ok(a), Ok(b)) => a == b,
        _ => path == local_root,
    };
    if same {
        return None;
    }
    let opts = DepotOptions { verify_reads: None, session_note: false, upstream: false };
    Some(Upstream::Depot(Depot::at(path).with_options(opts)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{scratch_dir, EnvGuard};

    #[test]
    fn relay_mirror_urls_parse_and_reject_bad_shapes() {
        let m = HttpMirror::parse("http://cache.lan:8080/depots/main//").unwrap();
        assert_eq!((m.host.as_str(), m.port, m.base.as_str(), m.secure), ("cache.lan", 8080, "/depots/main", false));
        let v6 = HttpMirror::parse("http://[::1]:7171").unwrap();
        assert_eq!((v6.host.as_str(), v6.port), ("::1", 7171));
        let tls = HttpMirror::parse("https://example.org").unwrap();
        assert_eq!((tls.port, tls.secure, tls.base.as_str()), (443, true, ""));
        for bad in ["http://", "http://:80", "http://[]:80", "http://host:port", "http://[::1", "ftp://x", "http://a:1:2"] {
            assert!(HttpMirror::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn relay_upstream_from_env_rules() {
        let local = scratch_dir("relay-env-local");
        let mut env = EnvGuard::set(ENV_UPSTREAM_STORE, None);
        assert!(upstream_from_env(&local).is_none());
        env.put(ENV_UPSTREAM_STORE, Some("   "));
        assert!(upstream_from_env(&local).is_none());
        env.put(ENV_UPSTREAM_STORE, Some(local.to_str().unwrap()));
        assert!(upstream_from_env(&local).is_none(), "the local depot itself is ignored");
        env.put(ENV_UPSTREAM_STORE, Some("http://[]"));
        assert!(upstream_from_env(&local).is_none(), "an invalid URL is not a local path");
        env.put(ENV_UPSTREAM_STORE, Some("http://127.0.0.1:9/"));
        assert!(matches!(upstream_from_env(&local), Some(Upstream::Http(_))));
        let other = scratch_dir("relay-env-other");
        env.put(ENV_UPSTREAM_STORE, Some(other.to_str().unwrap()));
        assert!(matches!(upstream_from_env(&local), Some(Upstream::Depot(_))));
    }
}
