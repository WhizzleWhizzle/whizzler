use crate::fixture::{Event, digest, events};
use serde::Deserialize;
use serde_json::{Value, value::RawValue};

pub struct Input {
    rows: Vec<Event>,
    array: Vec<u8>,
    lines: String,
    envelopes: Vec<String>,
    notes: String,
    malformed: Vec<String>,
}

pub fn prepare(seed: u32) -> Input {
    let rows = events(seed);
    let array = serde_json::to_vec(&rows).unwrap();
    let mut lines = String::new();
    let mut envelopes = Vec::new();
    let mut malformed = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let json = serde_json::to_string(row).unwrap();
        lines.push_str(&json);
        lines.push('\n');
        envelopes.push(format!(r#"{{"topic":{},"payload":{json}}}"#, row.tenant));
        malformed.push(match i % 4 {
            0 => json[..json.len() - 1].to_owned(),
            1 => json.replace("\"bytes\":", "\"bytes\":null,\"extra\":"),
            2 => format!("{json} trailing"),
            _ => json,
        });
    }
    let notes = serde_json::to_string(&rows.iter().map(|r| &r.note).collect::<Vec<_>>())
        .unwrap()
        .replace('☕', "\\u2615");
    Input {
        rows,
        array,
        lines,
        envelopes,
        notes,
        malformed,
    }
}

pub fn typed(data: &Input) -> u64 {
    let parsed: Vec<Event> = serde_json::from_slice(&data.array).unwrap();
    assert_eq!(parsed, data.rows);
    digest(parsed)
}

pub fn pointer(data: &Input) -> u64 {
    let doc: Value = serde_json::from_slice(&data.array).unwrap();
    let mut paths = Vec::new();
    for (i, row) in data.rows.iter().enumerate() {
        let path = doc
            .pointer(&format!("/{i}/path"))
            .unwrap()
            .as_str()
            .unwrap();
        assert_eq!(path, row.path);
        paths.push(path);
    }
    digest(paths)
}

pub fn projection(data: &Input) -> u64 {
    #[derive(Deserialize, Hash)]
    struct Access<'a> {
        path: &'a str,
        status: u16,
        bytes: u32,
    }
    let fields: Vec<Access> = serde_json::from_slice(&data.array).unwrap();
    assert_eq!(fields.len(), data.rows.len());
    digest(fields)
}

pub fn ndjson(data: &Input) -> u64 {
    let stream = serde_json::Deserializer::from_str(&data.lines).into_iter::<Event>();
    let mut totals = [0u64; 24];
    for row in stream {
        let row = row.unwrap();
        totals[row.tenant as usize] += u64::from(row.bytes);
    }
    assert_eq!(
        totals.iter().sum::<u64>(),
        data.rows.iter().map(|r| u64::from(r.bytes)).sum::<u64>()
    );
    digest(totals)
}

pub fn raw_envelope(data: &Input) -> u64 {
    #[derive(Deserialize)]
    struct Envelope<'a> {
        topic: u32,
        #[serde(borrow)]
        payload: &'a RawValue,
    }
    let mut out = Vec::new();
    for text in &data.envelopes {
        let msg: Envelope = serde_json::from_str(text).unwrap();
        if msg.topic % 3 == 0 {
            out.push(msg.payload.get());
        }
    }
    assert_eq!(
        out.len(),
        data.rows.iter().filter(|r| r.tenant % 3 == 0).count()
    );
    digest(out)
}

pub fn update(data: &Input) -> u64 {
    let mut doc: Value = serde_json::from_slice(&data.array).unwrap();
    for row in doc.as_array_mut().unwrap() {
        let obj = row.as_object_mut().unwrap();
        obj.remove("note").unwrap();
        obj.insert(
            "retry".into(),
            Value::Bool(matches!(obj["status"].as_u64(), Some(429 | 503))),
        );
    }
    digest(serde_json::to_vec(&doc).unwrap())
}

pub fn compact(data: &Input) -> u64 {
    let bytes = serde_json::to_vec(&data.rows).unwrap();
    assert_eq!(bytes, data.array);
    digest(bytes)
}

pub fn line_writer(data: &Input) -> u64 {
    let mut buf = Vec::with_capacity(data.lines.len());
    for row in &data.rows {
        serde_json::to_writer(&mut buf, row).unwrap();
        buf.push(b'\n');
    }
    assert_eq!(buf, data.lines.as_bytes());
    digest(buf)
}

pub fn escapes(data: &Input) -> u64 {
    let notes: Vec<String> = serde_json::from_str(&data.notes).unwrap();
    assert!(notes.iter().eq(data.rows.iter().map(|r| &r.note)));
    digest(notes)
}

pub fn reject_bad_rows(data: &Input) -> u64 {
    use serde_json::error::Category;
    let mut outcomes = Vec::new();
    for (i, line) in data.malformed.iter().enumerate() {
        let parsed = serde_json::from_str::<Event>(line);
        if i % 4 == 3 {
            let row = parsed.unwrap();
            assert_eq!(row, data.rows[i]);
            outcomes.push(row.id);
        } else {
            let err = parsed.unwrap_err();
            assert_eq!(
                err.classify(),
                [Category::Eof, Category::Data, Category::Syntax][i % 4]
            );
            outcomes.push(err.column() as u64);
        }
    }
    digest(outcomes)
}
