# Systems 100

**69 of 100 Rust workloads ran faster with Whizzler than with LLVM.**
We built the same [Cargo project](Cargo.toml) in release mode with each backend.
The checksums matched in [all 900 comparisons](arm64-00193707.csv). Whizzler
ran with LLVM fallback disabled.

| Sum of workload medians | Rust + LLVM | Rust + Whizzler | Speedup | Time saved |
| --- | ---: | ---: | ---: | ---: |
| 100 workloads | 4.894 ms | **4.704 ms** | **1.040×** | 3.87% |

Apple M4 Pro · macOS 27.2.1 (ARM64) · Rust 1.101.0 · [Whizzler `00193707`](https://github.com/WhizzleWhizzle/whizzler/tree/001937079259afc35d6c42ff3086d8705c75ca65)

[All 100 workloads](#all-100-workloads) · [Run the suite](#run-from-the-repository-root) · [Measurement method](#what-is-measured) · [Results CSV](arm64-00193707.csv)

## Results by category

UTF-16 decoding had the largest speedup (**3.04×**). Updating JSON documents saved the most time (**34.72 µs** per seed). The largest gap in LLVM’s favor was the Tokio HTTP round trip (**51.40 µs** per seed).

Each category sums ten workload medians. Speedup is LLVM time divided by
Whizzler time. Values above 1× favor Whizzler.

| Category | LLVM (µs) | Whizzler (µs) | Speedup | Whizzler wins |
| --- | ---: | ---: | ---: | ---: |
| [JSON parsing and serialization](src/json.rs) | 755.084 | **653.158** | 1.156× | 10/10 |
| [HTTP headers and requests](src/http.rs) | 546.951 | **503.500** | 1.086× | 9/10 |
| [Tokio, Hyper and async I/O](src/tokio.rs) | **887.850** | 960.825 | 0.924× | 2/10 |
| [URLs, routing and addresses](src/url.rs) | 570.892 | **517.799** | 1.103× | 7/10 |
| [CSV, TOML, XML, dates and UUIDs](src/formats.rs) | **559.025** | 575.783 | 0.971× | 5/10 |
| [Protobuf and wire formats](src/wire.rs) | 115.608 | **89.575** | 1.291× | 9/10 |
| [Compression and text codecs](src/codec.rs) | 246.725 | **238.092** | 1.036× | 5/10 |
| [Log analysis and redaction](src/logs.rs) | 1,009.366 | **997.541** | 1.012× | 5/10 |
| [Indexes, caches and joins](src/storage.rs) | 148.350 | **125.325** | 1.184× | 7/10 |
| [Scheduling, rate limits and accounting](src/service.rs) | 53.817 | **42.766** | 1.258× | 10/10 |
| **Total** | 4,893.668 | **4,704.366** | **1.040×** | **69/100** |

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

The [results CSV](arm64-00193707.csv) contains both sets of rows. Blank times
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

Whizzler won all five seed groups on **63** workloads and LLVM won all five
on **19**. The winner varied by seed group on the remaining **18**.
Small differences can vary between runs.

Bold marks the lower median time per seed. The last column counts the groups
where Whizzler was faster. Each workload links to its Rust source.

| Workload | LLVM (µs) | Whizzler (µs) | Speedup | Groups won |
| --- | ---: | ---: | ---: | ---: |
| [`json_typed`](src/json.rs) | 71.325 | **60.166** | 1.185× | 5/5 |
| [`json_pointer`](src/json.rs) | 176.242 | **150.058** | 1.174× | 5/5 |
| [`json_projection`](src/json.rs) | 43.900 | **40.275** | 1.090× | 5/5 |
| [`json_ndjson`](src/json.rs) | 50.325 | **49.217** | 1.023× | 5/5 |
| [`json_raw_envelope`](src/json.rs) | 82.883 | **75.409** | 1.099× | 5/5 |
| [`json_update`](src/json.rs) | 181.125 | **146.408** | 1.237× | 5/5 |
| [`json_compact`](src/json.rs) | 31.242 | **23.950** | 1.304× | 5/5 |
| [`json_line_writer`](src/json.rs) | 29.975 | **22.258** | 1.347× | 5/5 |
| [`json_escapes`](src/json.rs) | 18.767 | **17.925** | 1.047× | 5/5 |
| [`json_reject_bad_rows`](src/json.rs) | 69.300 | **67.492** | 1.027× | 4/5 |
| [`http_request_head`](src/http.rs) | 18.825 | **15.609** | 1.206× | 5/5 |
| [`http_response_head`](src/http.rs) | 21.767 | **17.642** | 1.234× | 5/5 |
| [`http_incremental`](src/http.rs) | 44.925 | **42.692** | 1.052× | 5/5 |
| [`http_proxy_headers`](src/http.rs) | 74.292 | **74.133** | 1.002× | 3/5 |
| [`http_query`](src/http.rs) | 103.817 | **96.692** | 1.074× | 5/5 |
| [`http_post_json`](src/http.rs) | **97.100** | 98.233 | 0.988× | 2/5 |
| [`http_form`](src/http.rs) | 148.316 | **137.425** | 1.079× | 5/5 |
| [`http_chunks`](src/http.rs) | 4.983 | **4.008** | 1.243× | 5/5 |
| [`http_cookies`](src/http.rs) | 10.409 | **8.650** | 1.203× | 5/5 |
| [`http_conditional_get`](src/http.rs) | 22.517 | **8.417** | 2.675× | 5/5 |
| [`tokio_http_roundtrip`](src/tokio.rs) | **596.225** | 647.625 | 0.921× | 0/5 |
| [`tokio_bounded_queue`](src/tokio.rs) | **16.683** | 18.000 | 0.927× | 0/5 |
| [`tokio_actor_rpc`](src/tokio.rs) | **43.867** | 48.858 | 0.898× | 0/5 |
| [`tokio_broadcast`](src/tokio.rs) | **22.275** | 23.975 | 0.929× | 0/5 |
| [`tokio_config_watch`](src/tokio.rs) | **14.000** | 16.425 | 0.852× | 0/5 |
| [`tokio_limited_tasks`](src/tokio.rs) | **88.733** | 99.208 | 0.894× | 0/5 |
| [`tokio_shared_cache`](src/tokio.rs) | **12.675** | 13.783 | 0.920× | 0/5 |
| [`tokio_framed_io`](src/tokio.rs) | 39.000 | **37.725** | 1.034× | 5/5 |
| [`tokio_read_lines`](src/tokio.rs) | 23.600 | **21.908** | 1.077× | 5/5 |
| [`tokio_fan_in`](src/tokio.rs) | **30.792** | 33.316 | 0.924× | 0/5 |
| [`url_components`](src/url.rs) | 69.317 | **65.233** | 1.063× | 5/5 |
| [`url_resolve`](src/url.rs) | 66.675 | **43.442** | 1.535× | 5/5 |
| [`url_encode_form`](src/url.rs) | 55.692 | **52.666** | 1.057× | 5/5 |
| [`url_decode_query`](src/url.rs) | 63.308 | **59.825** | 1.058× | 5/5 |
| [`url_route_params`](src/url.rs) | 5.475 | **4.175** | 1.311× | 5/5 |
| [`url_international_host`](src/url.rs) | **129.675** | 134.733 | 0.962× | 0/5 |
| [`url_redirects`](src/url.rs) | 76.391 | **71.983** | 1.061× | 5/5 |
| [`url_path_segments`](src/url.rs) | **45.825** | 45.908 | 0.998× | 3/5 |
| [`url_subnet`](src/url.rs) | **8.458** | 8.467 | 0.999× | 1/5 |
| [`url_socket_addr`](src/url.rs) | 50.075 | **31.367** | 1.596× | 5/5 |
| [`formats_csv_typed`](src/formats.rs) | 62.858 | **55.458** | 1.133× | 5/5 |
| [`formats_csv_write`](src/formats.rs) | 22.309 | **22.009** | 1.014× | 3/5 |
| [`formats_csv_filter`](src/formats.rs) | 30.817 | **27.233** | 1.132× | 5/5 |
| [`formats_toml_config`](src/formats.rs) | **98.425** | 114.967 | 0.856× | 0/5 |
| [`formats_toml_patch`](src/formats.rs) | **213.483** | 223.575 | 0.955× | 0/5 |
| [`formats_xml_read`](src/formats.rs) | **21.808** | 22.975 | 0.949× | 0/5 |
| [`formats_xml_write`](src/formats.rs) | 41.000 | **40.258** | 1.018× | 4/5 |
| [`formats_parse_time`](src/formats.rs) | **4.592** | 4.791 | 0.958× | 1/5 |
| [`formats_format_time`](src/formats.rs) | **59.867** | 62.017 | 0.965× | 0/5 |
| [`formats_uuid`](src/formats.rs) | 3.866 | **2.500** | 1.547× | 5/5 |
| [`wire_protobuf_encode`](src/wire.rs) | 10.875 | **9.783** | 1.112× | 5/5 |
| [`wire_protobuf_decode`](src/wire.rs) | 18.266 | **13.108** | 1.394× | 5/5 |
| [`wire_protobuf_stream`](src/wire.rs) | 19.125 | **14.808** | 1.291× | 5/5 |
| [`wire_frame_encode`](src/wire.rs) | 2.792 | **2.017** | 1.384× | 5/5 |
| [`wire_frame_split`](src/wire.rs) | 16.575 | **14.750** | 1.124× | 5/5 |
| [`wire_shared_slices`](src/wire.rs) | **9.467** | 9.625 | 0.984× | 1/5 |
| [`wire_tagged_fields`](src/wire.rs) | 5.767 | **4.734** | 1.218× | 5/5 |
| [`wire_redis_reply`](src/wire.rs) | 7.642 | **7.025** | 1.088× | 5/5 |
| [`wire_dns_names`](src/wire.rs) | 19.217 | **9.708** | 1.979× | 5/5 |
| [`wire_varints`](src/wire.rs) | 5.883 | **4.017** | 1.465× | 5/5 |
| [`codec_gzip`](src/codec.rs) | **55.583** | 64.250 | 0.865× | 0/5 |
| [`codec_gunzip`](src/codec.rs) | **62.933** | 66.450 | 0.947× | 0/5 |
| [`codec_lz4`](src/codec.rs) | **22.475** | 24.367 | 0.922× | 0/5 |
| [`codec_unlz4`](src/codec.rs) | 13.358 | **12.834** | 1.041× | 5/5 |
| [`codec_base64`](src/codec.rs) | **15.208** | 15.250 | 0.997× | 3/5 |
| [`codec_unbase64`](src/codec.rs) | 13.292 | **13.283** | 1.001× | 3/5 |
| [`codec_url_token`](src/codec.rs) | 16.775 | **14.400** | 1.165× | 5/5 |
| [`codec_hex`](src/codec.rs) | 3.000 | **1.625** | 1.846× | 5/5 |
| [`codec_utf16`](src/codec.rs) | 27.700 | **9.117** | 3.038× | 5/5 |
| [`codec_lossy_utf8`](src/codec.rs) | **16.400** | 16.516 | 0.993× | 1/5 |
| [`logs_capture`](src/logs.rs) | **183.592** | 193.333 | 0.950× | 0/5 |
| [`logs_redact`](src/logs.rs) | **468.858** | 476.325 | 0.984× | 2/5 |
| [`logs_classify`](src/logs.rs) | 308.292 | **281.208** | 1.096× | 5/5 |
| [`logs_line_scan`](src/logs.rs) | 4.817 | **4.175** | 1.154× | 5/5 |
| [`logs_trace_context`](src/logs.rs) | 14.567 | **12.750** | 1.142× | 5/5 |
| [`logs_group_errors`](src/logs.rs) | **5.150** | 5.250 | 0.981× | 1/5 |
| [`logs_percentiles`](src/logs.rs) | **8.758** | 10.192 | 0.859× | 0/5 |
| [`logs_slow_requests`](src/logs.rs) | 9.292 | **8.341** | 1.114× | 5/5 |
| [`logs_sessionize`](src/logs.rs) | 2.300 | **2.025** | 1.136× | 5/5 |
| [`logs_byte_search`](src/logs.rs) | **3.742** | 3.942 | 0.949× | 1/5 |
| [`storage_range_scan`](src/storage.rs) | 14.967 | **13.967** | 1.072× | 5/5 |
| [`storage_hash_join`](src/storage.rs) | 2.675 | **2.108** | 1.269× | 5/5 |
| [`storage_ttl`](src/storage.rs) | 16.817 | **14.542** | 1.156× | 5/5 |
| [`storage_lru`](src/storage.rs) | **6.717** | 6.858 | 0.979× | 3/5 |
| [`storage_inverted_index`](src/storage.rs) | 61.917 | **47.650** | 1.299× | 5/5 |
| [`storage_prefix`](src/storage.rs) | 23.533 | **18.033** | 1.305× | 5/5 |
| [`storage_top_k`](src/storage.rs) | 5.025 | **4.917** | 1.022× | 5/5 |
| [`storage_sorted_merge`](src/storage.rs) | **3.142** | 3.175 | 0.990× | 2/5 |
| [`storage_latest_version`](src/storage.rs) | 11.758 | **11.267** | 1.044× | 4/5 |
| [`storage_bitmap`](src/storage.rs) | **1.800** | 2.808 | 0.641× | 0/5 |
| [`service_deadlines`](src/service.rs) | 11.675 | **10.725** | 1.089× | 5/5 |
| [`service_token_bucket`](src/service.rs) | 2.458 | **1.742** | 1.411× | 5/5 |
| [`service_retry`](src/service.rs) | 4.700 | **3.042** | 1.545× | 5/5 |
| [`service_sliding_window`](src/service.rs) | 6.067 | **4.250** | 1.427× | 5/5 |
| [`service_circuit_breaker`](src/service.rs) | 3.967 | **2.066** | 1.920× | 5/5 |
| [`service_load_balance`](src/service.rs) | 6.642 | **4.533** | 1.465× | 5/5 |
| [`service_shard_lookup`](src/service.rs) | 12.717 | **11.917** | 1.067× | 5/5 |
| [`service_quota`](src/service.rs) | 2.484 | **1.842** | 1.348× | 5/5 |
| [`service_invoice`](src/service.rs) | 1.133 | **1.016** | 1.115× | 5/5 |
| [`service_inventory`](src/service.rs) | 1.975 | **1.633** | 1.209× | 5/5 |
