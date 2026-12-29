use crate::fixture::{digest, events};
use ::base64::Engine;
use ::base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use std::io::{Read, Write};

pub struct Input {
    text: String,
    gzip: Vec<u8>,
    lz4: Vec<u8>,
    base64: String,
    ids: Vec<[u8; 8]>,
    wide: Vec<u16>,
    damaged: Vec<u8>,
}

fn compress(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(bytes).unwrap();
    encoder.finish().unwrap()
}

pub fn prepare(seed: u32) -> Input {
    let rows = events(seed);
    let text = serde_json::to_string(&rows).unwrap();
    let gzip = compress(text.as_bytes());
    let lz4 = lz4_flex::compress_prepend_size(text.as_bytes());
    let base64 = STANDARD.encode(&text);
    let ids = rows.iter().map(|row| row.id.to_be_bytes()).collect();
    let wide = text.encode_utf16().collect();
    let mut damaged = text.as_bytes().to_owned();
    for byte in damaged.iter_mut().step_by(113) {
        *byte = 0xff;
    }
    Input {
        text,
        gzip,
        lz4,
        base64,
        ids,
        wide,
        damaged,
    }
}

pub fn gzip(data: &Input) -> u64 {
    let output = compress(data.text.as_bytes());
    assert_eq!(output, data.gzip);
    digest(output)
}

pub fn gunzip(data: &Input) -> u64 {
    let mut output = Vec::new();
    GzDecoder::new(data.gzip.as_slice())
        .read_to_end(&mut output)
        .unwrap();
    assert_eq!(output, data.text.as_bytes());
    digest(output)
}

pub fn lz4(data: &Input) -> u64 {
    let output = lz4_flex::compress_prepend_size(data.text.as_bytes());
    assert_eq!(output, data.lz4);
    digest(output)
}

pub fn unlz4(data: &Input) -> u64 {
    let output = lz4_flex::decompress_size_prepended(&data.lz4).unwrap();
    assert_eq!(output, data.text.as_bytes());
    digest(output)
}

pub fn base64(data: &Input) -> u64 {
    let output = STANDARD.encode(&data.text);
    assert_eq!(output, data.base64);
    digest(output)
}

pub fn unbase64(data: &Input) -> u64 {
    let output = STANDARD.decode(&data.base64).unwrap();
    assert_eq!(output, data.text.as_bytes());
    digest(output)
}

pub fn url_token(data: &Input) -> u64 {
    let mut tokens = Vec::new();
    for id in &data.ids {
        let token = URL_SAFE_NO_PAD.encode(id);
        assert_eq!(token.len(), 11);
        assert_eq!(URL_SAFE_NO_PAD.decode(&token).unwrap(), id);
        tokens.push(token);
    }
    digest(tokens)
}

pub fn hex(data: &Input) -> u64 {
    const HEX: &[u8] = b"0123456789abcdef";
    let mut out = Vec::with_capacity(data.ids.len() * 16);
    for id in &data.ids {
        for &byte in id {
            out.push(HEX[(byte >> 4) as usize]);
            out.push(HEX[(byte & 15) as usize]);
        }
    }
    assert_eq!(
        &out[..16],
        format!("{:016x}", u64::from_be_bytes(data.ids[0])).as_bytes()
    );
    digest(out)
}

pub fn utf16(data: &Input) -> u64 {
    let output = String::from_utf16(&data.wide).unwrap();
    assert_eq!(output, data.text);
    digest(output)
}

pub fn lossy_utf8(data: &Input) -> u64 {
    let repaired = String::from_utf8_lossy(&data.damaged);
    assert!(repaired.starts_with('\u{fffd}'));
    digest(repaired)
}
