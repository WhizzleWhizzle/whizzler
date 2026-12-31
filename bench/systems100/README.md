# Systems 100

**73 of 100 Rust workloads ran faster with Whizzler than with LLVM.**
We built the same [Cargo project](Cargo.toml) in release mode with each backend.
The checksums matched in [all 900 comparisons](arm64-ts1951.csv). Whizzler
ran with LLVM fallback disabled.

| Sum of workload medians | Rust + LLVM | Rust + Whizzler | Speedup | Time saved |
| --- | ---: | ---: | ---: | ---: |
| 100 workloads | 4.697 ms | **4.539 ms** | **1.035×** | 3.37% |

Apple M4 Pro · macOS ARM64 · Rust 1.101.0 · Whizzler working tree · 2026-12-31

[All 100 workloads](#all-100-workloads) · [Run the suite](#run-from-the-repository-root) · [Measurement method](#what-is-measured) · [Results CSV](arm64-ts1951.csv)

## Results by category

The geometric mean of the 100 workload speedups was **1.131×**.

Each category sums ten workload medians. Speedup is LLVM time divided by
Whizzler time. Values above 1× favor Whizzler.

| Category | LLVM (µs) | Whizzler (µs) | Speedup | Whizzler wins |
| --- | ---: | ---: | ---: | ---: |
| [JSON parsing and serialization](src/json.rs) | 723.991 | **629.625** | 1.150× | 10/10 |
| [HTTP headers and requests](src/http.rs) | 526.275 | **483.700** | 1.088× | 9/10 |
| [Tokio, Hyper and async I/O](src/tokio.rs) | **835.585** | 921.342 | 0.907× | 2/10 |
| [URLs, routing and addresses](src/url.rs) | 546.442 | **501.117** | 1.090× | 7/10 |
| [CSV, TOML, XML, dates and UUIDs](src/formats.rs) | **549.382** | 571.692 | 0.961× | 5/10 |
| [Protobuf and wire formats](src/wire.rs) | 113.850 | **89.209** | 1.276× | 9/10 |
| [Compression and text codecs](src/codec.rs) | 243.967 | **233.733** | 1.044× | 6/10 |
| [Log analysis and redaction](src/logs.rs) | 965.884 | **950.667** | 1.016× | 6/10 |
| [Indexes, caches and joins](src/storage.rs) | 141.567 | **117.509** | 1.205× | 9/10 |
| [Scheduling, rate limits and accounting](src/service.rs) | 50.217 | **40.325** | 1.245× | 10/10 |
| **Total** | 4,697.160 | **4,538.918** | **1.035×** | **73/100** |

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

The [results CSV](arm64-ts1951.csv) contains both sets of rows. Blank times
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

Whizzler won all five seed groups on **62** workloads and LLVM won all five
on **19**. The winner varied by seed group on the remaining **19**.
Small differences can vary between runs.

Bold marks the lower median time per seed. The last column counts the groups
where Whizzler was faster. Each workload links to its Rust source.

| Workload | LLVM (µs) | Whizzler (µs) | Speedup | Groups won |
| --- | ---: | ---: | ---: | ---: |
| [`json_typed`](src/json.rs) | 68.475 | **59.408** | 1.153× | 5/5 |
| [`json_pointer`](src/json.rs) | 171.667 | **142.550** | 1.204× | 5/5 |
| [`json_projection`](src/json.rs) | 42.575 | **39.875** | 1.068× | 5/5 |
| [`json_ndjson`](src/json.rs) | 48.667 | **48.383** | 1.006× | 3/5 |
| [`json_raw_envelope`](src/json.rs) | 80.325 | **72.308** | 1.111× | 5/5 |
| [`json_update`](src/json.rs) | 169.775 | **139.850** | 1.214× | 5/5 |
| [`json_compact`](src/json.rs) | 29.783 | **23.875** | 1.247× | 5/5 |
| [`json_line_writer`](src/json.rs) | 28.033 | **21.891** | 1.281× | 5/5 |
| [`json_escapes`](src/json.rs) | 17.717 | **16.967** | 1.044× | 5/5 |
| [`json_reject_bad_rows`](src/json.rs) | 66.975 | **64.517** | 1.038× | 5/5 |
| [`http_request_head`](src/http.rs) | 17.600 | **15.175** | 1.160× | 5/5 |
| [`http_response_head`](src/http.rs) | 20.892 | **17.200** | 1.215× | 5/5 |
| [`http_incremental`](src/http.rs) | 43.792 | **41.850** | 1.046× | 5/5 |
| [`http_proxy_headers`](src/http.rs) | **70.858** | 72.483 | 0.978× | 2/5 |
| [`http_query`](src/http.rs) | 99.858 | **92.533** | 1.079× | 5/5 |
| [`http_post_json`](src/http.rs) | 93.567 | **93.217** | 1.004× | 2/5 |
| [`http_form`](src/http.rs) | 142.984 | **131.075** | 1.091× | 5/5 |
| [`http_chunks`](src/http.rs) | 4.658 | **3.709** | 1.256× | 5/5 |
| [`http_cookies`](src/http.rs) | 10.092 | **8.283** | 1.218× | 5/5 |
| [`http_conditional_get`](src/http.rs) | 21.975 | **8.175** | 2.688× | 5/5 |
| [`tokio_http_roundtrip`](src/tokio.rs) | **565.425** | 629.158 | 0.899× | 0/5 |
| [`tokio_bounded_queue`](src/tokio.rs) | **15.300** | 16.242 | 0.942× | 0/5 |
| [`tokio_actor_rpc`](src/tokio.rs) | **40.092** | 45.225 | 0.886× | 0/5 |
| [`tokio_broadcast`](src/tokio.rs) | **20.767** | 21.409 | 0.970× | 0/5 |
| [`tokio_config_watch`](src/tokio.rs) | **13.000** | 15.050 | 0.864× | 0/5 |
| [`tokio_limited_tasks`](src/tokio.rs) | **83.500** | 94.858 | 0.880× | 0/5 |
| [`tokio_shared_cache`](src/tokio.rs) | **11.300** | 12.350 | 0.915× | 0/5 |
| [`tokio_framed_io`](src/tokio.rs) | 36.042 | **34.950** | 1.031× | 5/5 |
| [`tokio_read_lines`](src/tokio.rs) | 21.817 | **21.100** | 1.034× | 4/5 |
| [`tokio_fan_in`](src/tokio.rs) | **28.342** | 31.000 | 0.914× | 0/5 |
| [`url_components`](src/url.rs) | 67.133 | **61.867** | 1.085× | 5/5 |
| [`url_resolve`](src/url.rs) | 63.467 | **41.467** | 1.531× | 5/5 |
| [`url_encode_form`](src/url.rs) | 52.442 | **51.642** | 1.015× | 4/5 |
| [`url_decode_query`](src/url.rs) | 59.867 | **56.917** | 1.052× | 5/5 |
| [`url_route_params`](src/url.rs) | 5.142 | **4.008** | 1.283× | 5/5 |
| [`url_international_host`](src/url.rs) | **122.100** | 129.250 | 0.945× | 1/5 |
| [`url_redirects`](src/url.rs) | 72.217 | **70.017** | 1.031× | 5/5 |
| [`url_path_segments`](src/url.rs) | **44.883** | 45.658 | 0.983× | 0/5 |
| [`url_subnet`](src/url.rs) | **8.250** | 8.283 | 0.996× | 3/5 |
| [`url_socket_addr`](src/url.rs) | 50.942 | **32.008** | 1.592× | 5/5 |
| [`formats_csv_typed`](src/formats.rs) | 62.117 | **56.108** | 1.107× | 5/5 |
| [`formats_csv_write`](src/formats.rs) | 22.517 | **21.808** | 1.032× | 4/5 |
| [`formats_csv_filter`](src/formats.rs) | 31.317 | **26.600** | 1.177× | 5/5 |
| [`formats_toml_config`](src/formats.rs) | **99.433** | 116.417 | 0.854× | 0/5 |
| [`formats_toml_patch`](src/formats.rs) | **204.842** | 218.825 | 0.936× | 0/5 |
| [`formats_xml_read`](src/formats.rs) | **21.008** | 22.366 | 0.939× | 1/5 |
| [`formats_xml_write`](src/formats.rs) | 41.158 | **38.842** | 1.060× | 4/5 |
| [`formats_parse_time`](src/formats.rs) | **4.533** | 4.858 | 0.933× | 0/5 |
| [`formats_format_time`](src/formats.rs) | **58.608** | 63.408 | 0.924× | 0/5 |
| [`formats_uuid`](src/formats.rs) | 3.850 | **2.458** | 1.566× | 5/5 |
| [`wire_protobuf_encode`](src/wire.rs) | 11.067 | **9.933** | 1.114× | 5/5 |
| [`wire_protobuf_decode`](src/wire.rs) | 18.159 | **13.675** | 1.328× | 5/5 |
| [`wire_protobuf_stream`](src/wire.rs) | 18.958 | **15.200** | 1.247× | 5/5 |
| [`wire_frame_encode`](src/wire.rs) | 2.800 | **1.892** | 1.480× | 5/5 |
| [`wire_frame_split`](src/wire.rs) | 16.642 | **14.425** | 1.154× | 5/5 |
| [`wire_shared_slices`](src/wire.rs) | **9.350** | 9.400 | 0.995× | 1/5 |
| [`wire_tagged_fields`](src/wire.rs) | 5.158 | **4.550** | 1.134× | 5/5 |
| [`wire_redis_reply`](src/wire.rs) | 7.358 | **6.642** | 1.108× | 5/5 |
| [`wire_dns_names`](src/wire.rs) | 18.642 | **9.700** | 1.922× | 5/5 |
| [`wire_varints`](src/wire.rs) | 5.716 | **3.792** | 1.508× | 5/5 |
| [`codec_gzip`](src/codec.rs) | **56.850** | 62.592 | 0.908× | 0/5 |
| [`codec_gunzip`](src/codec.rs) | **61.308** | 67.275 | 0.911× | 0/5 |
| [`codec_lz4`](src/codec.rs) | **22.167** | 23.300 | 0.951× | 0/5 |
| [`codec_unlz4`](src/codec.rs) | 12.825 | **12.608** | 1.017× | 5/5 |
| [`codec_base64`](src/codec.rs) | 15.275 | **14.858** | 1.028× | 5/5 |
| [`codec_unbase64`](src/codec.rs) | 13.008 | **12.917** | 1.007× | 4/5 |
| [`codec_url_token`](src/codec.rs) | 16.825 | **14.033** | 1.199× | 5/5 |
| [`codec_hex`](src/codec.rs) | 2.817 | **1.467** | 1.920× | 5/5 |
| [`codec_utf16`](src/codec.rs) | 27.008 | **8.666** | 3.116× | 5/5 |
| [`codec_lossy_utf8`](src/codec.rs) | **15.884** | 16.017 | 0.992× | 1/5 |
| [`logs_capture`](src/logs.rs) | **173.250** | 177.783 | 0.975× | 0/5 |
| [`logs_redact`](src/logs.rs) | **453.658** | 458.316 | 0.990× | 1/5 |
| [`logs_classify`](src/logs.rs) | 292.967 | **270.833** | 1.082× | 5/5 |
| [`logs_line_scan`](src/logs.rs) | 4.583 | **4.150** | 1.104× | 5/5 |
| [`logs_trace_context`](src/logs.rs) | 14.033 | **12.175** | 1.153× | 5/5 |
| [`logs_group_errors`](src/logs.rs) | 4.825 | **4.609** | 1.047× | 5/5 |
| [`logs_percentiles`](src/logs.rs) | **7.859** | 8.975 | 0.876× | 0/5 |
| [`logs_slow_requests`](src/logs.rs) | 8.767 | **8.000** | 1.096× | 5/5 |
| [`logs_sessionize`](src/logs.rs) | 2.317 | **2.000** | 1.158× | 5/5 |
| [`logs_byte_search`](src/logs.rs) | **3.625** | 3.825 | 0.948× | 1/5 |
| [`storage_range_scan`](src/storage.rs) | 14.383 | **13.242** | 1.086× | 5/5 |
| [`storage_hash_join`](src/storage.rs) | 2.325 | **1.825** | 1.274× | 5/5 |
| [`storage_ttl`](src/storage.rs) | 16.108 | **13.608** | 1.184× | 5/5 |
| [`storage_lru`](src/storage.rs) | 6.309 | **6.183** | 1.020× | 2/5 |
| [`storage_inverted_index`](src/storage.rs) | 59.175 | **44.117** | 1.341× | 5/5 |
| [`storage_prefix`](src/storage.rs) | 22.383 | **17.425** | 1.285× | 5/5 |
| [`storage_top_k`](src/storage.rs) | 4.917 | **4.575** | 1.075× | 5/5 |
| [`storage_sorted_merge`](src/storage.rs) | 3.067 | **2.958** | 1.037× | 4/5 |
| [`storage_latest_version`](src/storage.rs) | 11.167 | **10.866** | 1.028× | 3/5 |
| [`storage_bitmap`](src/storage.rs) | **1.733** | 2.708 | 0.640× | 0/5 |
| [`service_deadlines`](src/service.rs) | 10.750 | **10.250** | 1.049× | 5/5 |
| [`service_token_bucket`](src/service.rs) | 2.175 | **1.542** | 1.411× | 5/5 |
| [`service_retry`](src/service.rs) | 4.242 | **2.700** | 1.571× | 5/5 |
| [`service_sliding_window`](src/service.rs) | 5.533 | **3.925** | 1.410× | 5/5 |
| [`service_circuit_breaker`](src/service.rs) | 3.567 | **1.833** | 1.945× | 5/5 |
| [`service_load_balance`](src/service.rs) | 6.300 | **4.325** | 1.457× | 5/5 |
| [`service_shard_lookup`](src/service.rs) | 12.433 | **11.617** | 1.070× | 5/5 |
| [`service_quota`](src/service.rs) | 2.317 | **1.608** | 1.440× | 5/5 |
| [`service_invoice`](src/service.rs) | 1.075 | **1.033** | 1.041× | 4/5 |
| [`service_inventory`](src/service.rs) | 1.825 | **1.491** | 1.224× | 5/5 |
