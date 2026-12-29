use crate::fixture::{digest, events};
use bytes::{Buf, BufMut, Bytes, BytesMut};
use prost::Message;

#[derive(Clone, PartialEq, Eq, Hash, Message)]
struct Record {
    #[prost(uint64, tag = "1")]
    id: u64,
    #[prost(string, tag = "2")]
    path: String,
    #[prost(uint32, tag = "3")]
    bytes: u32,
}

pub struct Input {
    records: Vec<Record>,
    encoded: Vec<Vec<u8>>,
    stream: Vec<u8>,
    frames: Bytes,
    tags: Vec<u8>,
    replies: Vec<u8>,
    names: Vec<u8>,
    numbers: Vec<u8>,
}

pub fn prepare(seed: u32) -> Input {
    let records: Vec<_> = events(seed)
        .into_iter()
        .map(|r| Record {
            id: r.id,
            path: r.path,
            bytes: r.bytes,
        })
        .collect();
    let encoded = records.iter().map(Record::encode_to_vec).collect();
    let mut stream = Vec::new();
    let mut frames = BytesMut::new();
    let mut tags = Vec::new();
    let mut replies = Vec::new();
    let mut names = Vec::new();
    let mut numbers = Vec::new();
    for row in &records {
        row.encode_length_delimited(&mut stream).unwrap();
        frames.put_u32(row.path.len() as u32);
        frames.put_slice(row.path.as_bytes());
        // Each path is preceded by an unknown field that older readers skip.
        tags.extend_from_slice(&[99, 4]);
        tags.put_u32(row.bytes);
        tags.extend_from_slice(&[1, row.path.len() as u8]);
        tags.put_slice(row.path.as_bytes());
        replies.put_u8(b'$');
        replies.put_slice(format!("{}\r\n{}\r\n", row.path.len(), row.path).as_bytes());
        for label in [format!("node-{}", row.bytes), "svc".into(), "test".into()] {
            names.put_u8(label.len() as u8);
            names.put_slice(label.as_bytes());
        }
        names.put_u8(0);
        prost::encoding::encode_varint(row.id, &mut numbers);
        prost::encoding::encode_varint(u64::from(row.bytes), &mut numbers);
    }
    Input {
        records,
        encoded,
        stream,
        frames: frames.freeze(),
        tags,
        replies,
        names,
        numbers,
    }
}

pub fn protobuf_encode(data: &Input) -> u64 {
    let output: Vec<_> = data.records.iter().map(Record::encode_to_vec).collect();
    assert_eq!(output, data.encoded);
    digest(output)
}

pub fn protobuf_decode(data: &Input) -> u64 {
    let rows: Vec<_> = data
        .encoded
        .iter()
        .map(|buf| Record::decode(buf.as_slice()).unwrap())
        .collect();
    assert_eq!(rows, data.records);
    digest(rows)
}

pub fn protobuf_stream(data: &Input) -> u64 {
    let mut stream = data.stream.as_slice();
    let mut rows = Vec::new();
    while stream.has_remaining() {
        rows.push(Record::decode_length_delimited(&mut stream).unwrap());
    }
    assert_eq!(rows, data.records);
    digest(rows)
}

pub fn frame_encode(data: &Input) -> u64 {
    let mut frames = BytesMut::with_capacity(data.frames.len());
    for row in &data.records {
        frames.put_u32(row.path.len() as u32);
        frames.put_slice(row.path.as_bytes());
    }
    assert_eq!(frames, data.frames);
    digest(frames)
}

pub fn frame_split(data: &Input) -> u64 {
    let mut buffer = BytesMut::new();
    let mut frames = Vec::new();
    for chunk in data.frames.chunks(23) {
        buffer.extend_from_slice(chunk);
        while buffer.len() >= 4 {
            let len = (&buffer[..]).get_u32() as usize;
            if buffer.len() < len + 4 {
                break;
            }
            buffer.advance(4);
            frames.push(buffer.split_to(len).freeze());
        }
    }
    assert!(buffer.is_empty());
    assert!(
        frames
            .iter()
            .map(Bytes::as_ref)
            .eq(data.records.iter().map(|r| r.path.as_bytes()))
    );
    digest(frames)
}

pub fn shared_slices(data: &Input) -> u64 {
    let mut buffer = data.frames.clone();
    let mut parts = Vec::new();
    while buffer.has_remaining() {
        let len = buffer.get_u32() as usize;
        let path = buffer.split_to(len);
        let slash = memchr::memrchr(b'/', &path).unwrap();
        parts.push((path.slice(..slash), path.slice(slash + 1..)));
    }
    assert_eq!(parts.len(), data.records.len());
    digest(parts)
}

pub fn tagged_fields(data: &Input) -> u64 {
    let mut fields = data.tags.as_slice();
    let mut paths = Vec::new();
    while fields.has_remaining() {
        let tag = fields.get_u8();
        let len = fields.get_u8() as usize;
        if tag == 1 {
            paths.push(&fields[..len]);
        }
        fields.advance(len);
    }
    assert!(
        paths
            .iter()
            .copied()
            .eq(data.records.iter().map(|r| r.path.as_bytes()))
    );
    digest(paths)
}

pub fn redis_reply(data: &Input) -> u64 {
    let mut replies = data.replies.as_slice();
    let mut values = Vec::new();
    while !replies.is_empty() {
        let end = memchr::memchr(b'\r', replies).unwrap();
        assert_eq!(replies[0], b'$');
        let size: usize = std::str::from_utf8(&replies[1..end])
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(&replies[end..end + 2], b"\r\n");
        replies.advance(end + 2);
        values.push(&replies[..size]);
        assert_eq!(&replies[size..size + 2], b"\r\n");
        replies.advance(size + 2);
    }
    assert!(
        values
            .iter()
            .copied()
            .eq(data.records.iter().map(|r| r.path.as_bytes()))
    );
    digest(values)
}

pub fn dns_names(data: &Input) -> u64 {
    let mut buf = data.names.as_slice();
    let mut names = Vec::new();
    while buf.has_remaining() {
        let mut labels = Vec::new();
        loop {
            let len = buf.get_u8() as usize;
            if len == 0 {
                break;
            }
            assert!(len <= 63);
            labels.push(std::str::from_utf8(&buf[..len]).unwrap());
            buf.advance(len);
        }
        assert_eq!(labels.len(), 3);
        names.push(labels.join("."));
    }
    assert_eq!(names.len(), data.records.len());
    digest(names)
}

pub fn varints(data: &Input) -> u64 {
    let mut buf = data.numbers.as_slice();
    let mut values = Vec::new();
    while buf.has_remaining() {
        let id = prost::encoding::decode_varint(&mut buf).unwrap();
        let bytes = prost::encoding::decode_varint(&mut buf).unwrap();
        values.push((id, bytes));
    }
    assert!(
        values
            .iter()
            .copied()
            .eq(data.records.iter().map(|r| (r.id, u64::from(r.bytes))))
    );
    digest(values)
}
