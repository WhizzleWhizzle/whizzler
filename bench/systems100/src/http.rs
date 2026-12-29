use crate::fixture::{Event, digest, events};
use http::{HeaderMap, HeaderValue, header};
use httparse::{EMPTY_HEADER, Request, Response, Status};
use reqwest::Client;

pub struct Input {
    rows: Vec<Event>,
    requests: Vec<String>,
    responses: Vec<String>,
    headers: Vec<HeaderMap>,
    chunks: Vec<u8>,
    client: Client,
}

pub fn prepare(seed: u32) -> Input {
    let rows = events(seed);
    let mut requests = Vec::new();
    let mut responses = Vec::new();
    let mut headers = Vec::new();
    let mut chunks = Vec::new();
    for r in &rows {
        requests.push(format!(
            "GET {}?tenant={} HTTP/1.1\r\nHost: store.test\r\nX-Id: {}\r\nAccept: */*\r\n\r\n",
            r.path, r.tenant, r.id
        ));
        responses.push(format!(
            "HTTP/1.1 {} {}\r\nContent-Length: {}\r\nETag: \"{}\"\r\n\r\n",
            r.status,
            http::StatusCode::from_u16(r.status)
                .unwrap()
                .canonical_reason()
                .unwrap(),
            if r.status == 204 { 0 } else { r.bytes },
            r.id
        ));
        let mut h = HeaderMap::new();
        h.insert(header::HOST, HeaderValue::from_static("store.test"));
        h.insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
        h.insert(
            header::COOKIE,
            format!("lang=en; session={}; tenant={}", r.id, r.tenant)
                .parse()
                .unwrap(),
        );
        h.insert(
            header::IF_NONE_MATCH,
            format!("\"{}\", \"{}\"", r.id / 2, r.id).parse().unwrap(),
        );
        headers.push(h);
        chunks.extend_from_slice(format!("{:x}\r\n{}\r\n", r.path.len(), r.path).as_bytes());
    }
    chunks.extend_from_slice(b"0\r\n\r\n");
    let client = Client::builder().no_proxy().build().unwrap();
    Input {
        rows,
        requests,
        responses,
        headers,
        chunks,
        client,
    }
}

pub fn request_head(data: &Input) -> u64 {
    let mut targets = Vec::new();
    for text in &data.requests {
        let mut headers = [EMPTY_HEADER; 8];
        let mut req = Request::new(&mut headers);
        assert_eq!(
            req.parse(text.as_bytes()).unwrap(),
            Status::Complete(text.len())
        );
        assert_eq!(req.method, Some("GET"));
        targets.push((req.path.unwrap(), req.headers[1].value));
    }
    digest(targets)
}

pub fn response_head(data: &Input) -> u64 {
    let mut replies = Vec::new();
    for (text, row) in data.responses.iter().zip(&data.rows) {
        let mut headers = [EMPTY_HEADER; 8];
        let mut res = Response::new(&mut headers);
        assert!(res.parse(text.as_bytes()).unwrap().is_complete());
        assert_eq!(res.code, Some(row.status));
        replies.push((res.code, res.headers[0].value, res.headers[1].value));
    }
    digest(replies)
}

pub fn incremental(data: &Input) -> u64 {
    let mut parsed = Vec::new();
    for text in &data.requests {
        for end in (13..text.len()).step_by(13).chain([text.len()]) {
            let mut headers = [EMPTY_HEADER; 8];
            let mut req = Request::new(&mut headers);
            match req.parse(&text.as_bytes()[..end]).unwrap() {
                Status::Partial => assert!(end < text.len()),
                Status::Complete(n) => {
                    assert_eq!(n, text.len());
                    parsed.push((n, req.path.unwrap()));
                }
            }
        }
    }
    assert_eq!(parsed.len(), data.rows.len());
    digest(parsed)
}

pub fn proxy_headers(data: &Input) -> u64 {
    let mut forwarded = Vec::new();
    for (headers, row) in data.headers.iter().zip(&data.rows) {
        let mut h = headers.clone();
        h.remove(header::CONNECTION).unwrap();
        let host = h.remove(header::HOST).unwrap();
        h.insert("x-forwarded-host", host);
        h.insert("x-request-id", row.id.into());
        assert_eq!(h.len(), 4);
        forwarded.push((h["x-forwarded-host"].clone(), h["x-request-id"].clone()));
    }
    digest(forwarded)
}

pub fn query(data: &Input) -> u64 {
    let mut urls = Vec::new();
    for row in &data.rows {
        let req = data
            .client
            .get("http://store.test/search")
            .query(&[("q", &row.note), ("path", &row.path)])
            .build()
            .unwrap();
        assert_eq!(req.method(), "GET");
        urls.push(req.url().as_str().to_owned());
    }
    digest(urls)
}

pub fn post_json(data: &Input) -> u64 {
    let mut bodies = Vec::new();
    for row in &data.rows {
        let req = data
            .client
            .post("http://store.test/events")
            .json(row)
            .build()
            .unwrap();
        assert_eq!(req.headers()[header::CONTENT_TYPE], "application/json");
        bodies.push(digest(req.body().unwrap().as_bytes().unwrap()));
    }
    digest(bodies)
}

pub fn form(data: &Input) -> u64 {
    let mut forms = Vec::new();
    for row in &data.rows {
        let req = data
            .client
            .post("http://store.test/submit")
            .form(row)
            .build()
            .unwrap();
        assert_eq!(
            req.headers()[header::CONTENT_TYPE],
            "application/x-www-form-urlencoded"
        );
        forms.push(digest(req.body().unwrap().as_bytes().unwrap()));
    }
    digest(forms)
}

pub fn chunks(data: &Input) -> u64 {
    let mut buf = data.chunks.as_slice();
    let mut body = Vec::new();
    loop {
        let Status::Complete((start, size)) = httparse::parse_chunk_size(buf).unwrap() else {
            panic!("partial chunk header");
        };
        let end = start + size as usize;
        body.extend_from_slice(&buf[start..end]);
        assert_eq!(&buf[end..end + 2], b"\r\n");
        buf = &buf[end + 2..];
        if size == 0 {
            break;
        }
    }
    assert!(buf.is_empty());
    assert_eq!(
        body.len(),
        data.rows.iter().map(|r| r.path.len()).sum::<usize>()
    );
    digest(body)
}

pub fn cookies(data: &Input) -> u64 {
    let sessions: Vec<u64> = data
        .headers
        .iter()
        .map(|h| {
            h[header::COOKIE]
                .to_str()
                .unwrap()
                .split(';')
                .find_map(|pair| pair.trim().strip_prefix("session="))
                .unwrap()
                .parse()
                .unwrap()
        })
        .collect();
    assert!(sessions.iter().copied().eq(data.rows.iter().map(|r| r.id)));
    digest(sessions)
}

pub fn conditional_get(data: &Input) -> u64 {
    let mut outcomes = Vec::new();
    for (h, row) in data.headers.iter().zip(&data.rows) {
        let changed = row.tenant % 3 == 0;
        let etag = format!("\"{}\"", row.id + u64::from(changed));
        let hit = h[header::IF_NONE_MATCH]
            .to_str()
            .unwrap()
            .split(',')
            .any(|v| v.trim() == etag);
        assert_eq!(hit, !changed);
        outcomes.push(if hit { (304, 0) } else { (200, row.bytes) });
    }
    digest(outcomes)
}
