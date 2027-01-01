# Systems 100

**78 of 100 Rust workloads ran faster with Whizzler than with LLVM.**
We built the same [Cargo project](Cargo.toml) in release mode with each backend.
The checksums matched in [all 900 comparisons](arm64-ts1968.csv). Whizzler
ran with LLVM fallback disabled.

| Sum of workload medians | Rust + LLVM | Rust + Whizzler | Speedup | Time saved |
| --- | ---: | ---: | ---: | ---: |
| 100 workloads | 4.897 ms | **4.613 ms** | **1.062×** | 5.80% |

Apple M4 Pro · macOS ARM64 · Rust 1.101.0 · Whizzler `TS-1968` working tree on `951db134` · 2027-01-01

Whizzler led on combined Tokio time in four of five seed groups.
HTTP roundtrip ran 18.650 µs faster with Whizzler. The other nine together
ran 7.809 µs slower with Whizzler.

[All 100 workloads](#all-100-workloads) · [Run the suite](#run-from-the-repository-root) · [Measurement method](#what-is-measured) · [Results CSV](arm64-ts1968.csv)

## Results by category

The geometric mean of the 100 workload speedups was **1.150×**.

Each category sums ten workload medians. Speedup is LLVM time divided by
Whizzler time. Values above 1× favor Whizzler.

| Category | LLVM (µs) | Whizzler (µs) | Speedup | Whizzler wins |
| --- | ---: | ---: | ---: | ---: |
| [JSON parsing and serialization](src/json.rs) | 743.858 | **643.559** | 1.156× | 10/10 |
| [HTTP headers and requests](src/http.rs) | 543.983 | **492.208** | 1.105× | 10/10 |
| [Tokio, Hyper and async I/O](src/tokio.rs) | 900.433 | **889.592** | 1.012× | 5/10 |
| [URLs, routing and addresses](src/url.rs) | 561.075 | **506.491** | 1.108× | 9/10 |
| [CSV, TOML, XML, dates and UUIDs](src/formats.rs) | **574.425** | 584.017 | 0.984× | 6/10 |
| [Protobuf and wire formats](src/wire.rs) | 116.143 | **90.150** | 1.288× | 9/10 |
| [Compression and text codecs](src/codec.rs) | 248.600 | **240.600** | 1.033× | 4/10 |
| [Log analysis and redaction](src/logs.rs) | 1,011.400 | **1,006.034** | 1.005× | 6/10 |
| [Indexes, caches and joins](src/storage.rs) | 147.766 | **120.767** | 1.224× | 9/10 |
| [Scheduling, rate limits and accounting](src/service.rs) | 49.550 | **39.649** | 1.250× | 10/10 |
| **Total** | 4,897.232 | **4,613.067** | **1.062×** | **78/100** |

## Run from the repository root

Use Python 3.10+, rustup with Rust `1.101.0`, and a [matching Whizzler build](../../README.md#build-from-source).
The first build may download crates. The workloads run locally.

```sh
python3 bench/systems100 --list
python3 bench/systems100 --case tokio_http_roundtrip --trials 6
python3 bench/systems100 --category json --seed 17 97 --repeat 3
```

The default run compares both engines on seed 17 with one repeat and six timed
trials. For stock Rust alone, add `--engines llvm`.

The runner prints the path to the Whizzler plugin. It looks under
`$WHIZZLER_HOME/backend` (default `~/.whizzler/backend`). To test a development
build, set `WHIZZLER_BACKEND_PLUGIN` to the plugin path. Keep the matching core
library beside it or set `WHIZZLER_CORE_LIB` to that library’s path.

### Reproduce the full comparison

```sh
python3 bench/systems100 --verify-only --seed 0 17 97 4294967295 --json bench/out/systems100-checks.json
python3 bench/systems100 --seed 101 202 303 404 505 --repeat 5 --trials 5 --json bench/out/systems100.json
```

The first command checks **400** case/seed pairs. The second checks and times
**500** case/seed groups. For example, the group starting at 101 runs seeds
101 through 105 in each trial. Each group produces one combined checksum
per workload.

The [results CSV](arm64-ts1968.csv) contains both sets of rows. Blank times
mark verification-only rows.

By default the runner collects [hardware counters](../../docs/runtime-hardware-counters.md)
in three extra passes per engine, separate from the timed trials. Use
`--hw-runs 0` to skip them. The JSON stores timings in `us` and counters in `hw`.

<details>
<summary>Run the Rust workload tests and Python runner tests</summary>

```sh
cargo +1.101.0 test --manifest-path bench/systems100/Cargo.toml --release --locked --target-dir target/systems100-tests
python3 -m unittest discover -s bench/systems100
```

Each Rust test checks that seed 17 produces a repeatable result and seed 97
changes it. The Python tests check the case index, engine order, checksum
validation and counter normalization.

</details>

## What is measured

- **Builds.** The [runner](__main__.py) compiles the suite in a fresh target
  directory for each backend with `cargo build --release --locked` and the same [dependencies](Cargo.lock).
  Whizzler compiles the target crate and its target dependencies with LLVM
  fallback forbidden. Both builds use stock rustc for build scripts and procedural macros.
- **Inputs.** Each seed generates [256 events](src/fixture.rs) with varied routes,
  tenants, status codes, sizes, latencies and escaped text. Reqwest builds
  requests locally. The Tokio HTTP case sends 256 JSON POSTs through one
  in-memory Hyper HTTP/1 connection, without DNS, TCP or TLS.
- **Timer.** Each sample runs in a fresh process. The [Rust timer](src/main.rs)
  starts after input preparation and single-threaded Tokio runtime setup.
  It includes workload logic, assertions and output hashing. The three regex
  cases include pattern compilation. Build time and process startup are excluded.
- **Correctness.** With seed 17 and one repeat, both binaries must match
  [recorded stock Rust checksums](checksums.txt). Other inputs use the first
  engine as the reference. The runner checks each pair before timing, alternates
  engine order between trials and checks every timed and counter sample.
  A crash, timeout or mismatch fails the run.
- **Aggregation.** For each workload and engine, the runner takes the median of
  five trials in each seed group and divides by five seeds. The JSON and CSV
  already report these per-seed times. We take the median across the five groups
  for each workload, then sum those 100 medians. Each win counts once, regardless
  of how much time the workload takes. We compare times before rounding.

## All 100 workloads

Whizzler won all five seed groups on **66** workloads and LLVM won all five
on **16**. Neither backend swept the remaining **18** workloads.
Small differences can vary between runs.

Bold marks the lower median time per seed. The last column counts the groups
where Whizzler was faster. Each workload links to its Rust source.

| Workload | LLVM (µs) | Whizzler (µs) | Speedup | Groups won |
| --- | ---: | ---: | ---: | ---: |
| [`json_typed`](src/json.rs) | 69.342 | **60.384** | 1.148× | 5/5 |
| [`json_pointer`](src/json.rs) | 173.692 | **139.083** | 1.249× | 5/5 |
| [`json_projection`](src/json.rs) | 44.258 | **39.517** | 1.120× | 5/5 |
| [`json_ndjson`](src/json.rs) | 49.542 | **48.267** | 1.026× | 5/5 |
| [`json_raw_envelope`](src/json.rs) | 82.375 | **80.658** | 1.021× | 5/5 |
| [`json_update`](src/json.rs) | 178.425 | **144.333** | 1.236× | 5/5 |
| [`json_compact`](src/json.rs) | 31.059 | **24.975** | 1.244× | 5/5 |
| [`json_line_writer`](src/json.rs) | 28.767 | **23.484** | 1.225× | 5/5 |
| [`json_escapes`](src/json.rs) | 18.642 | **17.467** | 1.067× | 5/5 |
| [`json_reject_bad_rows`](src/json.rs) | 67.758 | **65.392** | 1.036× | 5/5 |
| [`http_request_head`](src/http.rs) | 18.083 | **16.900** | 1.070× | 5/5 |
| [`http_response_head`](src/http.rs) | 21.183 | **17.042** | 1.243× | 5/5 |
| [`http_incremental`](src/http.rs) | 44.442 | **43.550** | 1.020× | 5/5 |
| [`http_proxy_headers`](src/http.rs) | 71.991 | **70.942** | 1.015× | 4/5 |
| [`http_query`](src/http.rs) | 102.375 | **95.125** | 1.076× | 5/5 |
| [`http_post_json`](src/http.rs) | 99.575 | **94.917** | 1.049× | 4/5 |
| [`http_form`](src/http.rs) | 148.866 | **133.467** | 1.115× | 5/5 |
| [`http_chunks`](src/http.rs) | 4.900 | **3.967** | 1.235× | 5/5 |
| [`http_cookies`](src/http.rs) | 10.684 | **8.100** | 1.319× | 5/5 |
| [`http_conditional_get`](src/http.rs) | 21.883 | **8.200** | 2.669× | 5/5 |
| [`tokio_http_roundtrip`](src/tokio.rs) | 606.375 | **587.725** | 1.032× | 5/5 |
| [`tokio_bounded_queue`](src/tokio.rs) | 17.767 | **17.383** | 1.022× | 5/5 |
| [`tokio_actor_rpc`](src/tokio.rs) | 44.617 | **44.608** | 1.000× | 2/5 |
| [`tokio_broadcast`](src/tokio.rs) | **23.525** | 24.566 | 0.958× | 0/5 |
| [`tokio_config_watch`](src/tokio.rs) | **14.508** | 15.825 | 0.917× | 0/5 |
| [`tokio_limited_tasks`](src/tokio.rs) | **86.391** | 92.791 | 0.931× | 0/5 |
| [`tokio_shared_cache`](src/tokio.rs) | **13.500** | 13.842 | 0.975× | 0/5 |
| [`tokio_framed_io`](src/tokio.rs) | 38.900 | **38.450** | 1.012× | 4/5 |
| [`tokio_read_lines`](src/tokio.rs) | 23.867 | **21.484** | 1.111× | 5/5 |
| [`tokio_fan_in`](src/tokio.rs) | **30.983** | 32.917 | 0.941× | 0/5 |
| [`url_components`](src/url.rs) | 68.608 | **63.000** | 1.089× | 5/5 |
| [`url_resolve`](src/url.rs) | 64.892 | **42.500** | 1.527× | 5/5 |
| [`url_encode_form`](src/url.rs) | 53.600 | **50.908** | 1.053× | 5/5 |
| [`url_decode_query`](src/url.rs) | 61.567 | **56.516** | 1.089× | 5/5 |
| [`url_route_params`](src/url.rs) | 5.150 | **4.175** | 1.233× | 5/5 |
| [`url_international_host`](src/url.rs) | **127.642** | 132.117 | 0.966× | 1/5 |
| [`url_redirects`](src/url.rs) | 75.367 | **71.583** | 1.053× | 5/5 |
| [`url_path_segments`](src/url.rs) | 45.692 | **45.583** | 1.002× | 2/5 |
| [`url_subnet`](src/url.rs) | 8.475 | **8.383** | 1.011× | 4/5 |
| [`url_socket_addr`](src/url.rs) | 50.083 | **31.725** | 1.579× | 5/5 |
| [`formats_csv_typed`](src/formats.rs) | 64.242 | **55.033** | 1.167× | 5/5 |
| [`formats_csv_write`](src/formats.rs) | 22.675 | **22.558** | 1.005× | 3/5 |
| [`formats_csv_filter`](src/formats.rs) | 31.542 | **27.084** | 1.165× | 5/5 |
| [`formats_toml_config`](src/formats.rs) | **103.758** | 121.233 | 0.856× | 0/5 |
| [`formats_toml_patch`](src/formats.rs) | **218.100** | 226.025 | 0.965× | 0/5 |
| [`formats_xml_read`](src/formats.rs) | 24.283 | **22.417** | 1.083× | 5/5 |
| [`formats_xml_write`](src/formats.rs) | 42.542 | **39.616** | 1.074× | 5/5 |
| [`formats_parse_time`](src/formats.rs) | **4.292** | 4.950 | 0.867× | 0/5 |
| [`formats_format_time`](src/formats.rs) | **59.192** | 62.634 | 0.945× | 0/5 |
| [`formats_uuid`](src/formats.rs) | 3.800 | **2.467** | 1.541× | 5/5 |
| [`wire_protobuf_encode`](src/wire.rs) | 11.333 | **9.492** | 1.194× | 5/5 |
| [`wire_protobuf_decode`](src/wire.rs) | 17.600 | **13.909** | 1.265× | 5/5 |
| [`wire_protobuf_stream`](src/wire.rs) | 18.600 | **15.200** | 1.224× | 5/5 |
| [`wire_frame_encode`](src/wire.rs) | 2.675 | **1.617** | 1.655× | 5/5 |
| [`wire_frame_split`](src/wire.rs) | 16.883 | **14.492** | 1.165× | 5/5 |
| [`wire_shared_slices`](src/wire.rs) | **9.775** | 10.025 | 0.975× | 0/5 |
| [`wire_tagged_fields`](src/wire.rs) | 5.825 | **4.850** | 1.201× | 5/5 |
| [`wire_redis_reply`](src/wire.rs) | 7.917 | **7.225** | 1.096× | 5/5 |
| [`wire_dns_names`](src/wire.rs) | 19.459 | **9.767** | 1.992× | 5/5 |
| [`wire_varints`](src/wire.rs) | 6.075 | **3.575** | 1.699× | 5/5 |
| [`codec_gzip`](src/codec.rs) | **56.392** | 64.842 | 0.870× | 0/5 |
| [`codec_gunzip`](src/codec.rs) | **63.250** | 68.575 | 0.922× | 0/5 |
| [`codec_lz4`](src/codec.rs) | **21.908** | 24.208 | 0.905× | 0/5 |
| [`codec_unlz4`](src/codec.rs) | **13.092** | 13.125 | 0.998× | 2/5 |
| [`codec_base64`](src/codec.rs) | **14.950** | 14.958 | 0.999× | 3/5 |
| [`codec_unbase64`](src/codec.rs) | 13.542 | **13.408** | 1.010× | 4/5 |
| [`codec_url_token`](src/codec.rs) | 17.367 | **13.725** | 1.265× | 5/5 |
| [`codec_hex`](src/codec.rs) | 2.983 | **1.617** | 1.845× | 5/5 |
| [`codec_utf16`](src/codec.rs) | 28.534 | **9.258** | 3.082× | 5/5 |
| [`codec_lossy_utf8`](src/codec.rs) | **16.583** | 16.883 | 0.982× | 1/5 |
| [`logs_capture`](src/logs.rs) | **183.208** | 196.075 | 0.934× | 0/5 |
| [`logs_redact`](src/logs.rs) | **475.142** | 482.850 | 0.984× | 2/5 |
| [`logs_classify`](src/logs.rs) | 304.617 | **282.592** | 1.078× | 5/5 |
| [`logs_line_scan`](src/logs.rs) | 5.275 | **4.342** | 1.215× | 5/5 |
| [`logs_trace_context`](src/logs.rs) | 14.692 | **12.659** | 1.161× | 5/5 |
| [`logs_group_errors`](src/logs.rs) | 4.759 | **4.758** | 1.000× | 3/5 |
| [`logs_percentiles`](src/logs.rs) | **8.083** | 8.991 | 0.899× | 0/5 |
| [`logs_slow_requests`](src/logs.rs) | 9.716 | **8.100** | 1.200× | 5/5 |
| [`logs_sessionize`](src/logs.rs) | 2.217 | **1.833** | 1.209× | 5/5 |
| [`logs_byte_search`](src/logs.rs) | **3.692** | 3.834 | 0.963× | 1/5 |
| [`storage_range_scan`](src/storage.rs) | 15.133 | **13.759** | 1.100× | 5/5 |
| [`storage_hash_join`](src/storage.rs) | 2.717 | **2.275** | 1.194× | 5/5 |
| [`storage_ttl`](src/storage.rs) | 16.867 | **14.558** | 1.159× | 5/5 |
| [`storage_lru`](src/storage.rs) | 7.108 | **6.683** | 1.064× | 4/5 |
| [`storage_inverted_index`](src/storage.rs) | 61.475 | **44.758** | 1.373× | 5/5 |
| [`storage_prefix`](src/storage.rs) | 23.125 | **17.608** | 1.313× | 5/5 |
| [`storage_top_k`](src/storage.rs) | 5.283 | **4.475** | 1.181× | 5/5 |
| [`storage_sorted_merge`](src/storage.rs) | 3.108 | **2.925** | 1.063× | 5/5 |
| [`storage_latest_version`](src/storage.rs) | 11.250 | **11.192** | 1.005× | 3/5 |
| [`storage_bitmap`](src/storage.rs) | **1.700** | 2.534 | 0.671× | 0/5 |
| [`service_deadlines`](src/service.rs) | 10.742 | **10.058** | 1.068× | 4/5 |
| [`service_token_bucket`](src/service.rs) | 2.316 | **1.500** | 1.544× | 5/5 |
| [`service_retry`](src/service.rs) | 4.242 | **2.666** | 1.591× | 5/5 |
| [`service_sliding_window`](src/service.rs) | 5.608 | **3.917** | 1.432× | 5/5 |
| [`service_circuit_breaker`](src/service.rs) | 3.533 | **1.725** | 2.048× | 5/5 |
| [`service_load_balance`](src/service.rs) | 5.917 | **4.234** | 1.398× | 5/5 |
| [`service_shard_lookup`](src/service.rs) | 11.775 | **11.250** | 1.047× | 5/5 |
| [`service_quota`](src/service.rs) | 2.325 | **1.608** | 1.446× | 5/5 |
| [`service_invoice`](src/service.rs) | 1.192 | **0.983** | 1.212× | 5/5 |
| [`service_inventory`](src/service.rs) | 1.900 | **1.708** | 1.112× | 5/5 |
