//! HTTP paths that mirror the on-disk layout (D3.13). One table, used by the server
//! (absolute request paths) and the client (paths relative to the mirror base).

use crate::edition::{EDITION_AREA, EDITION_MARKER};
use crate::hexkey::HexKey;
use crate::layout::{AREA_BARE, AREA_LEDGER, AREA_SQUEEZED, ROSTER_LEAF};

/// One served resource.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    Health,
    Listing(HexKey),
    Roster(HexKey),
    Entry(HexKey, HexKey),
    Object(&'static str, HexKey),
}

/// Why a request path is refused (the `why` of the share-refused note).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    InvalidName,
    Outside,
    NotServed,
}

impl Refusal {
    pub(crate) fn why(self) -> &'static str {
        match self {
            Refusal::InvalidName => "invalid name",
            Refusal::Outside => "outside the depot",
            Refusal::NotServed => "not served",
        }
    }
}

#[cfg(test)]
pub(crate) fn health_route() -> String {
    EDITION_MARKER.to_string()
}

pub(crate) fn object_route(area: &str, key: &HexKey) -> String {
    format!("{EDITION_AREA}/{area}/{}/{key}", key.shard())
}

pub(crate) fn listing_route(primary: &HexKey) -> String {
    format!("{EDITION_AREA}/{AREA_LEDGER}/{}/{primary}/", primary.shard())
}

pub(crate) fn roster_route(primary: &HexKey) -> String {
    format!("{EDITION_AREA}/{AREA_LEDGER}/{}/{primary}/{ROSTER_LEAF}", primary.shard())
}

pub(crate) fn entry_route(primary: &HexKey, variant: &HexKey) -> String {
    format!("{EDITION_AREA}/{AREA_LEDGER}/{}/{primary}/{variant}", primary.shard())
}

/// A key in its shard, or `InvalidName`.
fn keyed(shard: &str, name: &str) -> Result<HexKey, Refusal> {
    let key = HexKey::parse(name).ok_or(Refusal::InvalidName)?;
    if key.shard() != shard {
        return Err(Refusal::InvalidName);
    }
    Ok(key)
}

/// Routes an absolute request path (query already cut off). Never percent-decodes.
pub(crate) fn parse_route(path: &str) -> Result<Route, Refusal> {
    if path.contains('%') || path.contains('\\') || path.contains('\0') {
        return Err(Refusal::Outside);
    }
    let Some(rest) = path.strip_prefix('/') else { return Err(Refusal::Outside) };
    let parts: Vec<&str> = rest.split('/').collect();
    if parts.iter().any(|p| *p == ".." || *p == ".") {
        return Err(Refusal::Outside);
    }
    match parts.as_slice() {
        [marker] if *marker == EDITION_MARKER => Ok(Route::Health),
        [ed, area, shard, name] if *ed == EDITION_AREA && (*area == AREA_BARE || *area == AREA_SQUEEZED) => {
            let area = if *area == AREA_BARE { AREA_BARE } else { AREA_SQUEEZED };
            Ok(Route::Object(area, keyed(shard, name)?))
        }
        [ed, area, shard, pk, leaf] if *ed == EDITION_AREA && *area == AREA_LEDGER => {
            let primary = keyed(shard, pk)?;
            match *leaf {
                "" => Ok(Route::Listing(primary)),
                ROSTER_LEAF => Ok(Route::Roster(primary)),
                vk => Ok(Route::Entry(primary, HexKey::parse(vk).ok_or(Refusal::InvalidName)?)),
            }
        }
        [ed, area, ..] if *ed == EDITION_AREA && (*area == AREA_BARE || *area == AREA_SQUEEZED || *area == AREA_LEDGER) => {
            Err(Refusal::InvalidName)
        }
        _ => Err(Refusal::NotServed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(prefix: &str) -> HexKey {
        HexKey::parse(&format!("{prefix}{}", "0".repeat(64 - prefix.len()))).unwrap()
    }

    #[test]
    fn routes_round_trip_between_client_and_server() {
        let pk = key("abc");
        let vk = key("def");
        assert_eq!(parse_route(&format!("/{}", health_route())), Ok(Route::Health));
        assert_eq!(parse_route(&format!("/{}", listing_route(&pk))), Ok(Route::Listing(pk)));
        assert_eq!(parse_route(&format!("/{}", roster_route(&pk))), Ok(Route::Roster(pk)));
        assert_eq!(parse_route(&format!("/{}", entry_route(&pk, &vk))), Ok(Route::Entry(pk, vk)));
        assert_eq!(parse_route(&format!("/{}", object_route("bare", &vk))), Ok(Route::Object("bare", vk)));
        assert_eq!(parse_route(&format!("/{}", object_route("squeezed", &vk))), Ok(Route::Object("squeezed", vk)));
    }

    #[test]
    fn routes_refuse_everything_else() {
        let pk = key("abc");
        assert_eq!(parse_route(&format!("/ed1/bare/abd/{pk}")), Err(Refusal::InvalidName));
        assert_eq!(parse_route("/ed1/bare/abc/XYZ"), Err(Refusal::InvalidName));
        assert_eq!(parse_route(&format!("/ed1/casts/abc/{pk}")), Err(Refusal::NotServed));
        assert_eq!(parse_route(&format!("/ed1/natives/bare/abc/{pk}")), Err(Refusal::NotServed));
        assert_eq!(parse_route("/ed1/fusion/x.o"), Err(Refusal::NotServed));
        assert_eq!(parse_route("/depot-pins.json"), Err(Refusal::NotServed));
        assert_eq!(parse_route("/ed1/../.depot-edition"), Err(Refusal::Outside));
        assert_eq!(parse_route("/ed1/bare/%2e%2e"), Err(Refusal::Outside));
        assert_eq!(parse_route("relative"), Err(Refusal::Outside));
    }
}
