mod fixture;
#[path = "../../hw_counters.rs"]
mod hw_counters;

use std::hint::black_box;
use std::time::Instant;

type Runner = fn(u32, u32) -> (u64, u128);
type CounterRunner = fn(u32, u32) -> (u64, u128, hw_counters::CounterSnapshot);

// Keep fixture construction (including the async runtime) outside the clock.
// Fold consecutive results in order so an even repeat can't cancel identical values.
fn measure<T>(seed: u32, repeat: u32, prepare: fn(u32) -> T, work: fn(&T) -> u64) -> (u64, u128) {
    let mut checksum = 0u64;
    let mut ns = 0;
    for offset in 0..repeat {
        let input = prepare(seed.wrapping_add(offset));
        let start = Instant::now();
        let result = black_box(work(black_box(&input)));
        ns += start.elapsed().as_nanos();
        checksum = checksum.wrapping_mul(1_000_003) ^ result;
    }
    (checksum, ns)
}

fn measure_counters<T>(
    seed: u32,
    repeat: u32,
    prepare: fn(u32) -> T,
    work: fn(&T) -> u64,
) -> (u64, u128, hw_counters::CounterSnapshot) {
    let mut checksum = 0u64;
    let mut ns = 0;
    let mut acc = hw_counters::CounterAccumulator::new();
    for offset in 0..repeat {
        let input = prepare(seed.wrapping_add(offset));
        let guard = hw_counters::CounterGuard::start();
        let start = Instant::now();
        let result = black_box(work(black_box(&input)));
        ns += start.elapsed().as_nanos();
        acc.add(guard.stop());
        checksum = checksum.wrapping_mul(1_000_003) ^ result;
    }
    (checksum, ns, acc.finish())
}

// One registration supplies both the executable and a separately runnable Rust test.
macro_rules! suite {
    ($($group:ident { $($case:ident),+ $(,)? })+) => {
        $(mod $group;)+
        const CASES: &[(&str, Runner, CounterRunner)] = &[
            $($((
                concat!(stringify!($group), "_", stringify!($case)),
                |seed, repeat| measure(seed, repeat, $group::prepare, $group::$case),
                |seed, repeat| measure_counters(seed, repeat, $group::prepare, $group::$case),
            ),)+)+
        ];

        #[cfg(test)]
        mod tests {
            $(mod $group {
                $(#[test]
                fn $case() {
                    use crate::$group::{prepare, $case as run};
                    let a = run(&prepare(17));
                    assert_eq!(a, run(&prepare(17)), "unstable result");
                    assert_ne!(a, run(&prepare(97)), "seed did not affect result");
                })+
            })+
        }
    }
}

suite! {
    json {
        typed, pointer, projection, ndjson, raw_envelope, update,
        compact, line_writer, escapes, reject_bad_rows,
    }
    http {
        request_head, response_head, incremental, proxy_headers, query,
        post_json, form, chunks, cookies, conditional_get,
    }
    tokio {
        http_roundtrip, bounded_queue, actor_rpc, broadcast, config_watch,
        limited_tasks, shared_cache, framed_io, read_lines, fan_in,
    }
    url {
        components, resolve, encode_form, decode_query, route_params,
        international_host, redirects, path_segments, subnet, socket_addr,
    }
    formats {
        csv_typed, csv_write, csv_filter, toml_config, toml_patch,
        xml_read, xml_write, parse_time, format_time, uuid,
    }
    wire {
        protobuf_encode, protobuf_decode, protobuf_stream, frame_encode, frame_split,
        shared_slices, tagged_fields, redis_reply, dns_names, varints,
    }
    codec {
        gzip, gunzip, lz4, unlz4, base64, unbase64, url_token, hex, utf16, lossy_utf8,
    }
    logs {
        capture, redact, classify, line_scan, trace_context,
        group_errors, percentiles, slow_requests, sessionize, byte_search,
    }
    storage {
        range_scan, hash_join, ttl, lru, inverted_index, prefix,
        top_k, sorted_merge, latest_version, bitmap,
    }
    service {
        deadlines, token_bucket, retry, sliding_window, circuit_breaker,
        load_balance, shard_lookup, quota, invoice, inventory,
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let first = args.next().expect("expected --list, --counters, or a case name");
    if first == "--list" {
        for (name, _, _) in CASES {
            println!("{name}");
        }
        return;
    }
    let (counters_mode, name) = if first == "--counters" {
        (true, args.next().expect("expected a case name after --counters"))
    } else {
        (false, first)
    };
    let (_, run, run_counters) = CASES
        .iter()
        .find(|(n, _, _)| *n == name)
        .expect("unknown case");
    let seed = args.next().map_or(17, |s| s.parse().unwrap());
    let repeat = args.next().map_or(1, |s| s.parse().unwrap());
    assert!(repeat > 0 && args.next().is_none());
    if counters_mode {
        let (checksum, ns, snap) = run_counters(seed, repeat);
        println!(
            "{checksum} {ns} {} {} {} {}",
            hw_counters::format_opt_u64(snap.instructions),
            hw_counters::format_opt_u64(snap.cycles),
            hw_counters::format_opt_u64(snap.peak_rss_bytes),
            snap.source
        );
    } else {
        let (checksum, ns) = run(seed, repeat);
        println!("{checksum} {ns}");
    }
}
