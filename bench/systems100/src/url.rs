use crate::fixture::{Event, digest, events};
use ::url::{Url, form_urlencoded};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};

pub struct Input {
    rows: Vec<Event>,
    base: Url,
    links: Vec<String>,
    queries: Vec<String>,
    hosts: Vec<String>,
    endpoints: Vec<String>,
}

pub fn prepare(seed: u32) -> Input {
    let rows = events(seed);
    let base = Url::parse("https://shop.test/v1/search/").unwrap();
    let mut links = Vec::new();
    let mut queries = Vec::new();
    let mut hosts = Vec::new();
    let mut endpoints = Vec::new();
    for r in &rows {
        links.push(format!(
            "https://node-{}.test:8443{}?id={}#detail",
            r.tenant, r.path, r.id
        ));
        queries.push(
            form_urlencoded::Serializer::new(String::new())
                .append_pair("q", &r.note)
                .append_pair("next", &r.path)
                .finish(),
        );
        hosts.push(format!("https://café-{}.例え.test{}", r.tenant, r.path));
        endpoints.push(if r.tenant % 2 == 0 {
            format!(
                "10.{}.{}.{}:{}",
                r.tenant,
                r.bytes / 256 % 256,
                r.bytes % 256,
                8000 + r.tenant
            )
        } else {
            format!("[2001:db8::{:x}]:{}", r.bytes % 65536, 8000 + r.tenant)
        });
    }
    Input {
        rows,
        base,
        links,
        queries,
        hosts,
        endpoints,
    }
}

pub fn components(data: &Input) -> u64 {
    let mut parts = Vec::new();
    for link in &data.links {
        let url = Url::parse(link).unwrap();
        assert_eq!(url.port(), Some(8443));
        parts.push(digest((
            url.host_str(),
            url.path(),
            url.query(),
            url.fragment(),
        )));
    }
    digest(parts)
}

pub fn resolve(data: &Input) -> u64 {
    let mut resolved = Vec::new();
    for row in &data.rows {
        let url = data
            .base
            .join(&format!("../{}?ref={}", &row.path[4..], row.id))
            .unwrap();
        assert_eq!(url.path(), row.path);
        resolved.push(url);
    }
    digest(resolved)
}

pub fn encode_form(data: &Input) -> u64 {
    let mut forms = Vec::new();
    for r in &data.rows {
        let mut url = data.base.clone();
        url.query_pairs_mut()
            .append_pair("q", &r.note)
            .append_pair("next", &r.path);
        forms.push(url.query().unwrap().to_owned());
    }
    assert_eq!(forms, data.queries);
    digest(forms)
}

pub fn decode_query(data: &Input) -> u64 {
    let mut params = Vec::new();
    for (query, r) in data.queries.iter().zip(&data.rows) {
        let fields: Vec<_> = form_urlencoded::parse(query.as_bytes()).collect();
        assert_eq!(fields[0].1, r.note);
        assert_eq!(fields[1].1, r.path);
        params.push(fields);
    }
    digest(params)
}

pub fn route_params(data: &Input) -> u64 {
    let mut ids = Vec::new();
    for row in &data.rows {
        let (resource, id) = row
            .path
            .strip_prefix("/v1/")
            .unwrap()
            .split_once('/')
            .unwrap();
        let route = match resource {
            "items" => 1,
            "orders" => 2,
            "users" => 3,
            "carts" => 4,
            _ => panic!("unknown route"),
        };
        ids.push((route, id.parse::<u32>().unwrap()));
    }
    digest(ids)
}

pub fn international_host(data: &Input) -> u64 {
    let mut hosts = Vec::new();
    for text in &data.hosts {
        let url = Url::parse(text).unwrap();
        let host = url.host_str().unwrap();
        assert!(host.is_ascii() && host.starts_with("xn--"));
        hosts.push(host.to_owned());
    }
    digest(hosts)
}

pub fn redirects(data: &Input) -> u64 {
    let origin = data.base.origin();
    let mut accepted = Vec::new();
    for (r, link) in data.rows.iter().zip(&data.links) {
        let local = r.status < 400;
        let target = data.base.join(if local { &r.path } else { link }).unwrap();
        assert_eq!(target.origin() == origin, local);
        if target.origin() == origin {
            accepted.push(target);
        }
    }
    digest(accepted)
}

pub fn path_segments(data: &Input) -> u64 {
    let mut urls = Vec::new();
    for row in &data.rows {
        let mut url = data.base.clone();
        url.path_segments_mut()
            .unwrap()
            .pop_if_empty()
            .push(&row.tenant.to_string())
            .push(&row.path);
        assert!(url.path().contains("%2F"));
        urls.push(url);
    }
    digest(urls)
}

pub fn subnet(data: &Input) -> u64 {
    let mut counts = [0u32; 24];
    let mut v6 = 0;
    for addr in &data.endpoints {
        let ip = addr.parse::<SocketAddr>().unwrap().ip();
        if let IpAddr::V4(v4) = ip {
            let network = u32::from(v4) & 0xffff0000;
            assert_eq!(network >> 24, 10);
            counts[Ipv4Addr::from(network).octets()[1] as usize] += 1;
        } else {
            v6 += 1;
        }
    }
    assert_eq!(counts.iter().sum::<u32>() + v6, data.rows.len() as u32);
    digest((counts, v6))
}

pub fn socket_addr(data: &Input) -> u64 {
    let mut endpoints = Vec::new();
    for text in &data.endpoints {
        let addr: SocketAddr = text.parse().unwrap();
        assert_eq!(addr.to_string().parse::<SocketAddr>().unwrap(), addr);
        endpoints.push((addr.ip(), addr.port()));
    }
    digest(endpoints)
}
