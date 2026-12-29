use crate::fixture::{Event, digest, events};
use chrono::{DateTime, SecondsFormat, Utc};
use quick_xml::events::{BytesEnd, BytesStart, BytesText, Event as Xml};
use quick_xml::{Reader, Writer};
use serde::Deserialize;
use std::fmt::Write;
use uuid::Uuid;

pub struct Input {
    rows: Vec<Event>,
    csv: Vec<u8>,
    config: String,
    xml: String,
    times: Vec<DateTime<Utc>>,
    timestamps: Vec<String>,
    ids: Vec<String>,
}

pub fn prepare(seed: u32) -> Input {
    let rows = events(seed);
    let mut csv = csv::Writer::from_writer(Vec::new());
    let mut config = String::from("enabled = true\n");
    let mut xml = String::from("<events>");
    let mut times = Vec::new();
    let mut ids = Vec::new();
    for row in &rows {
        csv.serialize(row).unwrap();
        writeln!(
            config,
            "[[route]]\npath = {:?}\ntimeout = {}",
            row.path, row.latency
        )
        .unwrap();
        write!(
            xml,
            "<event id=\"{}\">{}</event>",
            row.id,
            quick_xml::escape::escape(&row.note)
        )
        .unwrap();
        times.push(
            DateTime::from_timestamp_millis(1_700_000_000_000 + (row.id % 1_000_000_000) as i64)
                .unwrap(),
        );
        ids.push(Uuid::from_u128((u128::from(row.id) << 64) | u128::from(row.bytes)).to_string());
    }
    xml.push_str("</events>");
    let timestamps = times
        .iter()
        .map(|t| t.to_rfc3339_opts(SecondsFormat::Millis, true))
        .collect();
    Input {
        rows,
        csv: csv.into_inner().unwrap(),
        config,
        xml,
        times,
        timestamps,
        ids,
    }
}

pub fn csv_typed(data: &Input) -> u64 {
    let mut reader = csv::Reader::from_reader(data.csv.as_slice());
    let records: Vec<Event> = reader.deserialize().collect::<Result<_, _>>().unwrap();
    assert_eq!(records, data.rows);
    digest(records)
}

pub fn csv_write(data: &Input) -> u64 {
    let mut writer = csv::Writer::from_writer(Vec::new());
    for row in &data.rows {
        writer.serialize(row).unwrap();
    }
    let output = writer.into_inner().unwrap();
    assert_eq!(output, data.csv);
    digest(output)
}

pub fn csv_filter(data: &Input) -> u64 {
    let mut reader = csv::Reader::from_reader(data.csv.as_slice());
    let mut record = csv::ByteRecord::new();
    let mut failed = Vec::new();
    while reader.read_byte_record(&mut record).unwrap() {
        if record[3][0] >= b'4' {
            failed.push(record[2].to_vec());
        }
    }
    assert!(
        failed.iter().map(Vec::as_slice).eq(data
            .rows
            .iter()
            .filter(|r| r.status >= 400)
            .map(|r| r.path.as_bytes()))
    );
    digest(failed)
}

pub fn toml_config(data: &Input) -> u64 {
    #[derive(Deserialize, Hash)]
    struct Route {
        path: String,
        timeout: u32,
    }
    #[derive(Deserialize)]
    struct Config {
        enabled: bool,
        route: Vec<Route>,
    }
    let config: Config = toml::from_str(&data.config).unwrap();
    assert!(config.enabled && config.route.len() == data.rows.len());
    digest(config.route)
}

pub fn toml_patch(data: &Input) -> u64 {
    let mut config: toml::Table = toml::from_str(&data.config).unwrap();
    for route in config.get_mut("route").unwrap().as_array_mut().unwrap() {
        let timeout = route["timeout"].as_integer().unwrap();
        route["timeout"] = toml::Value::Integer(timeout.clamp(50, 500));
    }
    digest(toml::to_string(&config).unwrap())
}

pub fn xml_read(data: &Input) -> u64 {
    let mut reader = Reader::from_str(&data.xml);
    let mut ids = Vec::new();
    loop {
        match reader.read_event().unwrap() {
            Xml::Start(element) if element.name().as_ref() == b"event" => {
                let id = element.try_get_attribute("id").unwrap().unwrap();
                ids.push(id.unescape_value().unwrap().parse::<u64>().unwrap());
            }
            Xml::Eof => break,
            _ => {}
        }
    }
    assert!(ids.iter().copied().eq(data.rows.iter().map(|r| r.id)));
    digest(ids)
}

pub fn xml_write(data: &Input) -> u64 {
    let mut writer = Writer::new(Vec::new());
    writer
        .write_event(Xml::Start(BytesStart::new("events")))
        .unwrap();
    for row in &data.rows {
        let mut tag = BytesStart::new("event");
        tag.push_attribute(("id", row.id.to_string().as_str()));
        writer.write_event(Xml::Start(tag)).unwrap();
        writer
            .write_event(Xml::Text(BytesText::new(&row.note)))
            .unwrap();
        writer
            .write_event(Xml::End(BytesEnd::new("event")))
            .unwrap();
    }
    writer
        .write_event(Xml::End(BytesEnd::new("events")))
        .unwrap();
    let output = writer.into_inner();
    assert_eq!(output, data.xml.as_bytes());
    digest(output)
}

pub fn parse_time(data: &Input) -> u64 {
    let parsed: Vec<_> = data
        .timestamps
        .iter()
        .map(|s| DateTime::parse_from_rfc3339(s).unwrap().timestamp_millis())
        .collect();
    assert!(
        parsed
            .iter()
            .copied()
            .eq(data.times.iter().map(DateTime::timestamp_millis))
    );
    digest(parsed)
}

pub fn format_time(data: &Input) -> u64 {
    let text: Vec<_> = data
        .times
        .iter()
        .map(|t| t.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string())
        .collect();
    assert_eq!(text, data.timestamps);
    digest(text)
}

pub fn uuid(data: &Input) -> u64 {
    let mut ids = Vec::new();
    for (text, row) in data.ids.iter().zip(&data.rows) {
        let id = Uuid::parse_str(text).unwrap();
        assert_eq!(id.as_u128() >> 64, u128::from(row.id));
        ids.push(id);
    }
    digest(ids)
}
