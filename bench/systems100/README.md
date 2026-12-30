# Systems 100

**70 of 100 Rust workloads ran faster with Whizzler than with LLVM.**
We built the same [Cargo project](Cargo.toml) in release mode with each backend.
The checksums matched in [all 900 comparisons](arm64-c3531921.csv). Whizzler
ran with LLVM fallback disabled.

| Sum of workload medians | Rust + LLVM | Rust + Whizzler | Speedup | Time saved |
| --- | ---: | ---: | ---: | ---: |
| 100 workloads | 4.822 ms | **4.660 ms** | **1.035×** | 3.37% |

Apple M4 Pro · macOS 27.2.1 (ARM64) · Rust 1.101.0 · [Whizzler `c3531921`](https://github.com/WhizzleWhizzle/whizzler/tree/c35319210992a54fd0acba725e1de30e5868a1ea)

[All 100 workloads](#all-100-workloads) · [Run the suite](#run-from-the-repository-root) · [Measurement method](#what-is-measured) · [Results CSV](arm64-c3531921.csv)

## Results by category

UTF-16 decoding had the largest speedup (**3.10×**). Building HTTP form
requests saved the most time (**39.30 µs** per seed). The largest gap in
LLVM’s favor was the Tokio HTTP round trip (**67.12 µs** per seed).

Each category sums ten workload medians. Speedup is LLVM time divided by
Whizzler time. Values above 1× favor Whizzler.

| Category | LLVM (µs) | Whizzler (µs) | Speedup | Whizzler wins |
| --- | ---: | ---: | ---: | ---: |
| [JSON parsing and serialization](src/json.rs) | 744.884 | **653.924** | 1.139× | 9/10 |
| [HTTP headers and requests](src/http.rs) | 539.883 | **476.608** | 1.133× | 8/10 |
| [Tokio, Hyper and async I/O](src/tokio.rs) | **870.792** | 951.650 | 0.915× | 3/10 |
| [URLs, routing and addresses](src/url.rs) | 562.699 | **522.941** | 1.076× | 7/10 |
| [CSV, TOML, XML, dates and UUIDs](src/formats.rs) | 548.742 | **540.709** | 1.015× | 7/10 |
| [Protobuf and wire formats](src/wire.rs) | 114.433 | **94.792** | 1.207× | 9/10 |
| [Compression and text codecs](src/codec.rs) | 248.191 | **237.809** | 1.044× | 6/10 |
| [Log analysis and redaction](src/logs.rs) | **993.458** | 1,008.309 | 0.985× | 4/10 |
| [Indexes, caches and joins](src/storage.rs) | 146.909 | **128.575** | 1.143× | 7/10 |
| [Scheduling, rate limits and accounting](src/service.rs) | 52.357 | **44.334** | 1.181× | 10/10 |
| **Total** | 4,822.347 | **4,659.651** | **1.035×** | **70/100** |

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

The [results CSV](arm64-c3531921.csv) contains both sets of rows. Blank times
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

Whizzler won all five seed groups on **55** workloads and LLVM won all five
on **25**. The winner varied by seed group on the remaining **20**.
Small differences can vary between runs.

Bold marks the lower median time per seed. The last column counts the groups
where Whizzler was faster. Each workload links to its Rust source.

| Workload | LLVM (µs) | Whizzler (µs) | Speedup | Groups won |
| --- | ---: | ---: | ---: | ---: |
| [`json_typed`](src/json.rs) | 69.825 | **63.867** | 1.093× | 5/5 |
| [`json_pointer`](src/json.rs) | 176.067 | **150.000** | 1.174× | 5/5 |
| [`json_projection`](src/json.rs) | 44.508 | **40.100** | 1.110× | 5/5 |
| [`json_ndjson`](src/json.rs) | **49.325** | 49.658 | 0.993× | 2/5 |
| [`json_raw_envelope`](src/json.rs) | 83.142 | **75.192** | 1.106× | 5/5 |
| [`json_update`](src/json.rs) | 176.867 | **148.525** | 1.191× | 5/5 |
| [`json_compact`](src/json.rs) | 31.392 | **22.775** | 1.378× | 5/5 |
| [`json_line_writer`](src/json.rs) | 29.083 | **22.050** | 1.319× | 5/5 |
| [`json_escapes`](src/json.rs) | 17.417 | **17.191** | 1.013× | 4/5 |
| [`json_reject_bad_rows`](src/json.rs) | 67.259 | **64.566** | 1.042× | 4/5 |
| [`http_request_head`](src/http.rs) | 18.142 | **16.042** | 1.131× | 5/5 |
| [`http_response_head`](src/http.rs) | 21.350 | **18.108** | 1.179× | 5/5 |
| [`http_incremental`](src/http.rs) | 46.058 | **43.617** | 1.056× | 5/5 |
| [`http_proxy_headers`](src/http.rs) | **73.275** | 74.108 | 0.989× | 0/5 |
| [`http_query`](src/http.rs) | 102.900 | **99.525** | 1.034× | 5/5 |
| [`http_post_json`](src/http.rs) | **96.058** | 99.833 | 0.962× | 0/5 |
| [`http_form`](src/http.rs) | 144.300 | **105.000** | 1.374× | 5/5 |
| [`http_chunks`](src/http.rs) | 4.725 | **3.350** | 1.410× | 5/5 |
| [`http_cookies`](src/http.rs) | 10.792 | **7.441** | 1.450× | 5/5 |
| [`http_conditional_get`](src/http.rs) | 22.283 | **9.584** | 2.325× | 5/5 |
| [`tokio_http_roundtrip`](src/tokio.rs) | **591.783** | 658.900 | 0.898× | 0/5 |
| [`tokio_bounded_queue`](src/tokio.rs) | 15.883 | **15.858** | 1.002× | 2/5 |
| [`tokio_actor_rpc`](src/tokio.rs) | **41.692** | 46.325 | 0.900× | 0/5 |
| [`tokio_broadcast`](src/tokio.rs) | **22.000** | 22.159 | 0.993× | 0/5 |
| [`tokio_config_watch`](src/tokio.rs) | **13.867** | 15.583 | 0.890× | 0/5 |
| [`tokio_limited_tasks`](src/tokio.rs) | **85.192** | 96.767 | 0.880× | 0/5 |
| [`tokio_shared_cache`](src/tokio.rs) | **11.925** | 12.633 | 0.944× | 0/5 |
| [`tokio_framed_io`](src/tokio.rs) | 37.300 | **35.833** | 1.041× | 5/5 |
| [`tokio_read_lines`](src/tokio.rs) | 21.517 | **15.517** | 1.387× | 5/5 |
| [`tokio_fan_in`](src/tokio.rs) | **29.633** | 32.075 | 0.924× | 0/5 |
| [`url_components`](src/url.rs) | 67.817 | **64.667** | 1.049× | 5/5 |
| [`url_resolve`](src/url.rs) | 64.050 | **44.100** | 1.452× | 5/5 |
| [`url_encode_form`](src/url.rs) | 54.400 | **53.458** | 1.018× | 4/5 |
| [`url_decode_query`](src/url.rs) | **62.683** | 66.833 | 0.938× | 0/5 |
| [`url_route_params`](src/url.rs) | **5.017** | 5.184 | 0.968× | 1/5 |
| [`url_international_host`](src/url.rs) | 128.075 | **126.033** | 1.016× | 5/5 |
| [`url_redirects`](src/url.rs) | 77.058 | **75.133** | 1.026× | 4/5 |
| [`url_path_segments`](src/url.rs) | **45.142** | 46.742 | 0.966× | 1/5 |
| [`url_subnet`](src/url.rs) | 8.467 | **8.417** | 1.006× | 3/5 |
| [`url_socket_addr`](src/url.rs) | 49.992 | **32.375** | 1.544× | 5/5 |
| [`formats_csv_typed`](src/formats.rs) | 63.492 | **60.650** | 1.047× | 5/5 |
| [`formats_csv_write`](src/formats.rs) | 22.350 | **21.566** | 1.036× | 5/5 |
| [`formats_csv_filter`](src/formats.rs) | 30.650 | **27.942** | 1.097× | 5/5 |
| [`formats_toml_config`](src/formats.rs) | **98.417** | 113.066 | 0.870× | 0/5 |
| [`formats_toml_patch`](src/formats.rs) | 205.867 | **198.442** | 1.037× | 5/5 |
| [`formats_xml_read`](src/formats.rs) | **21.100** | 23.442 | 0.900× | 0/5 |
| [`formats_xml_write`](src/formats.rs) | 40.442 | **38.725** | 1.044× | 5/5 |
| [`formats_parse_time`](src/formats.rs) | **4.508** | 4.742 | 0.951× | 0/5 |
| [`formats_format_time`](src/formats.rs) | 58.067 | **49.475** | 1.174× | 5/5 |
| [`formats_uuid`](src/formats.rs) | 3.850 | **2.658** | 1.448× | 5/5 |
| [`wire_protobuf_encode`](src/wire.rs) | 10.867 | **9.592** | 1.133× | 5/5 |
| [`wire_protobuf_decode`](src/wire.rs) | 17.558 | **14.642** | 1.199× | 5/5 |
| [`wire_protobuf_stream`](src/wire.rs) | 18.425 | **17.350** | 1.062× | 5/5 |
| [`wire_frame_encode`](src/wire.rs) | 2.892 | **1.842** | 1.570× | 5/5 |
| [`wire_frame_split`](src/wire.rs) | 16.942 | **14.525** | 1.166× | 5/5 |
| [`wire_shared_slices`](src/wire.rs) | **9.483** | 10.292 | 0.921× | 0/5 |
| [`wire_tagged_fields`](src/wire.rs) | 5.442 | **4.983** | 1.092× | 5/5 |
| [`wire_redis_reply`](src/wire.rs) | 7.725 | **7.042** | 1.097× | 5/5 |
| [`wire_dns_names`](src/wire.rs) | 19.341 | **10.250** | 1.887× | 5/5 |
| [`wire_varints`](src/wire.rs) | 5.758 | **4.275** | 1.347× | 5/5 |
| [`codec_gzip`](src/codec.rs) | **57.133** | 63.208 | 0.904× | 0/5 |
| [`codec_gunzip`](src/codec.rs) | **62.042** | 67.116 | 0.924× | 0/5 |
| [`codec_lz4`](src/codec.rs) | **22.650** | 24.800 | 0.913× | 0/5 |
| [`codec_unlz4`](src/codec.rs) | 13.100 | **12.733** | 1.029× | 5/5 |
| [`codec_base64`](src/codec.rs) | 15.142 | **14.833** | 1.021× | 5/5 |
| [`codec_unbase64`](src/codec.rs) | 13.558 | **13.258** | 1.023× | 4/5 |
| [`codec_url_token`](src/codec.rs) | 17.150 | **14.575** | 1.177× | 5/5 |
| [`codec_hex`](src/codec.rs) | 2.983 | **1.583** | 1.885× | 5/5 |
| [`codec_utf16`](src/codec.rs) | 28.259 | **9.117** | 3.100× | 5/5 |
| [`codec_lossy_utf8`](src/codec.rs) | **16.175** | 16.583 | 0.975× | 0/5 |
| [`logs_capture`](src/logs.rs) | **178.608** | 190.342 | 0.938× | 0/5 |
| [`logs_redact`](src/logs.rs) | **466.209** | 476.392 | 0.979× | 0/5 |
| [`logs_classify`](src/logs.rs) | 301.467 | **293.808** | 1.026× | 4/5 |
| [`logs_line_scan`](src/logs.rs) | **4.883** | 5.050 | 0.967× | 1/5 |
| [`logs_trace_context`](src/logs.rs) | 14.516 | **14.067** | 1.032× | 4/5 |
| [`logs_group_errors`](src/logs.rs) | **4.958** | 5.009 | 0.990× | 2/5 |
| [`logs_percentiles`](src/logs.rs) | **8.250** | 9.400 | 0.878× | 0/5 |
| [`logs_slow_requests`](src/logs.rs) | 9.067 | **8.434** | 1.075× | 5/5 |
| [`logs_sessionize`](src/logs.rs) | 2.117 | **2.050** | 1.033× | 5/5 |
| [`logs_byte_search`](src/logs.rs) | **3.383** | 3.758 | 0.900× | 0/5 |
| [`storage_range_scan`](src/storage.rs) | 15.267 | **14.492** | 1.053× | 4/5 |
| [`storage_hash_join`](src/storage.rs) | **2.433** | 2.716 | 0.896× | 0/5 |
| [`storage_ttl`](src/storage.rs) | 16.392 | **16.342** | 1.003× | 3/5 |
| [`storage_lru`](src/storage.rs) | 6.608 | **6.375** | 1.037× | 4/5 |
| [`storage_inverted_index`](src/storage.rs) | 61.709 | **47.842** | 1.290× | 5/5 |
| [`storage_prefix`](src/storage.rs) | 22.942 | **18.833** | 1.218× | 5/5 |
| [`storage_top_k`](src/storage.rs) | 5.200 | **4.792** | 1.085× | 4/5 |
| [`storage_sorted_merge`](src/storage.rs) | **3.016** | 3.525 | 0.856× | 0/5 |
| [`storage_latest_version`](src/storage.rs) | 11.600 | **11.017** | 1.053× | 5/5 |
| [`storage_bitmap`](src/storage.rs) | **1.742** | 2.641 | 0.659× | 0/5 |
| [`service_deadlines`](src/service.rs) | 11.241 | **10.825** | 1.038× | 4/5 |
| [`service_token_bucket`](src/service.rs) | 2.408 | **1.458** | 1.651× | 5/5 |
| [`service_retry`](src/service.rs) | 4.400 | **3.875** | 1.135× | 5/5 |
| [`service_sliding_window`](src/service.rs) | 5.700 | **4.383** | 1.300× | 5/5 |
| [`service_circuit_breaker`](src/service.rs) | 3.933 | **2.584** | 1.522× | 5/5 |
| [`service_load_balance`](src/service.rs) | 6.467 | **5.491** | 1.178× | 5/5 |
| [`service_shard_lookup`](src/service.rs) | 12.333 | **11.458** | 1.076× | 5/5 |
| [`service_quota`](src/service.rs) | 2.542 | **1.750** | 1.452× | 5/5 |
| [`service_invoice`](src/service.rs) | 1.100 | **1.092** | 1.008× | 4/5 |
| [`service_inventory`](src/service.rs) | 2.233 | **1.417** | 1.576× | 5/5 |
