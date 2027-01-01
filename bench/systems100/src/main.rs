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

#[unsafe(no_mangle)]
#[inline(never)]
extern "C" fn wz_s100_work_trampoline(ctx: *const u8, f: extern "C" fn(*const u8) -> u64) -> u64 {
    let result = f(ctx);
    black_box(result)
}

fn measure_callgrind<T>(
    seed: u32,
    repeat: u32,
    prepare: fn(u32) -> T,
    work: fn(&T) -> u64,
) -> (u64, u128) {
    struct Context<'a, T> {
        input: &'a T,
        work: fn(&T) -> u64,
    }

    extern "C" fn invoke<T>(ctx: *const u8) -> u64 {
        // SAFETY: the matching Context<T> lives through the synchronous call below.
        let ctx = unsafe { &*ctx.cast::<Context<'_, T>>() };
        (ctx.work)(black_box(ctx.input))
    }

    let mut checksum = 0u64;
    let mut ns = 0;
    for offset in 0..repeat {
        let input = prepare(seed.wrapping_add(offset));
        let ctx = Context { input: &input, work };
        let start = Instant::now();
        let result = black_box(wz_s100_work_trampoline(std::ptr::from_ref(&ctx).cast(), invoke::<T>));
        ns += start.elapsed().as_nanos();
        checksum = checksum.wrapping_mul(1_000_003) ^ result;
    }
    (checksum, ns)
}

// One registration supplies the three modes and a separately runnable Rust test.
macro_rules! suite {
    ($($group:ident { $($case:ident),+ $(,)? })+) => {
        $(mod $group;)+
        const CASES: &[(&str, Runner, CounterRunner, Runner)] = &[
            $($((
                concat!(stringify!($group), "_", stringify!($case)),
                |seed, repeat| measure(seed, repeat, $group::prepare, $group::$case),
                |seed, repeat| measure_counters(seed, repeat, $group::prepare, $group::$case),
                |seed, repeat| measure_callgrind(seed, repeat, $group::prepare, $group::$case),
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
    let first = args.next().expect("expected --list, --counters, --callgrind, or a case name");
    if first == "--list" {
        for (name, _, _, _) in CASES {
            println!("{name}");
        }
        return;
    }
    let callgrind_mode = first == "--callgrind";
    let (counters_mode, name) = if first == "--counters" || callgrind_mode {
        (!callgrind_mode, args.next().expect("expected a case name after mode"))
    } else {
        (false, first)
    };
    let (_, run, run_counters, run_callgrind) = CASES
        .iter()
        .find(|(n, _, _, _)| *n == name)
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
        let run = if callgrind_mode { run_callgrind } else { run };
        let (checksum, ns) = run(seed, repeat);
        println!("{checksum} {ns}");
    }
}
