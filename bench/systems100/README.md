# Systems 100

**75 of 100 Rust workloads ran faster with Whizzler than with LLVM.**
We built the same [Cargo project](Cargo.toml) in release mode with each backend.
The checksums matched in [all 900 comparisons](arm64-6ca45154.csv). Whizzler
ran with LLVM fallback disabled.

| Sum of workload medians | Rust + LLVM | Rust + Whizzler | Speedup | Time saved |
| --- | ---: | ---: | ---: | ---: |
| 100 workloads | 5.036 ms | **4.766 ms** | **1.057×** | 5.36% |

Apple M4 Pro · macOS ARM64 · Rust 1.101.0 · Whizzler `6ca45154` · 2027-01-01

[All 100 workloads](#all-100-workloads) · [Run the suite](#run-from-the-repository-root) · [Measurement method](#what-is-measured) · [Results CSV](arm64-6ca45154.csv)

## Results by category

The geometric mean of the 100 workload speedups was **1.144×**.

Each category sums ten workload medians. Speedup is LLVM time divided by
Whizzler time. Values above 1× favor Whizzler.

| Category | LLVM (µs) | Whizzler (µs) | Speedup | Whizzler wins |
| --- | ---: | ---: | ---: | ---: |
| [JSON parsing and serialization](src/json.rs) | 754.150 | **650.976** | 1.158× | 10/10 |
| [HTTP headers and requests](src/http.rs) | 561.232 | **509.301** | 1.102× | 9/10 |
| [Tokio, Hyper and async I/O](src/tokio.rs) | **917.984** | 926.100 | 0.991× | 4/10 |
| [URLs, routing and addresses](src/url.rs) | 588.409 | **538.191** | 1.093× | 7/10 |
| [CSV, TOML, XML, dates and UUIDs](src/formats.rs) | 586.392 | **585.776** | 1.001× | 5/10 |
| [Protobuf and wire formats](src/wire.rs) | 119.451 | **93.207** | 1.282× | 10/10 |
| [Compression and text codecs](src/codec.rs) | 256.375 | **244.025** | 1.051× | 6/10 |
| [Log analysis and redaction](src/logs.rs) | **1,056.892** | 1,060.834 | 0.996× | 6/10 |
| [Indexes, caches and joins](src/storage.rs) | 142.425 | **117.249** | 1.215× | 8/10 |
| [Scheduling, rate limits and accounting](src/service.rs) | 52.292 | **39.966** | 1.308× | 10/10 |
| **Total** | 5,035.601 | **4,765.625** | **1.057×** | **75/100** |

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

The [results CSV](arm64-6ca45154.csv) contains both sets of rows. Blank times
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

Whizzler won all five seed groups on **60** workloads and LLVM won all five
on **14**. The winner varied by seed group on the remaining **26**.
Small differences can vary between runs.

Bold marks the lower median time per seed. The last column counts the groups
where Whizzler was faster. Each workload links to its Rust source.

| Workload | LLVM (µs) | Whizzler (µs) | Speedup | Groups won |
| --- | ---: | ---: | ---: | ---: |
| [`json_typed`](src/json.rs) | 69.808 | **59.175** | 1.180× | 5/5 |
| [`json_pointer`](src/json.rs) | 175.700 | **142.575** | 1.232× | 5/5 |
| [`json_projection`](src/json.rs) | 43.900 | **38.742** | 1.133× | 5/5 |
| [`json_ndjson`](src/json.rs) | 50.367 | **48.375** | 1.041× | 5/5 |
| [`json_raw_envelope`](src/json.rs) | 82.225 | **79.509** | 1.034× | 5/5 |
| [`json_update`](src/json.rs) | 181.858 | **147.384** | 1.234× | 5/5 |
| [`json_compact`](src/json.rs) | 33.700 | **25.508** | 1.321× | 5/5 |
| [`json_line_writer`](src/json.rs) | 29.000 | **23.259** | 1.247× | 5/5 |
| [`json_escapes`](src/json.rs) | 18.575 | **17.725** | 1.048× | 3/5 |
| [`json_reject_bad_rows`](src/json.rs) | 69.016 | **68.725** | 1.004× | 3/5 |
| [`http_request_head`](src/http.rs) | 17.925 | **17.650** | 1.016× | 4/5 |
| [`http_response_head`](src/http.rs) | 22.075 | **17.858** | 1.236× | 5/5 |
| [`http_incremental`](src/http.rs) | 46.850 | **45.308** | 1.034× | 4/5 |
| [`http_proxy_headers`](src/http.rs) | **74.867** | 76.342 | 0.981× | 2/5 |
| [`http_query`](src/http.rs) | 104.475 | **96.333** | 1.085× | 5/5 |
| [`http_post_json`](src/http.rs) | 103.684 | **95.975** | 1.080× | 5/5 |
| [`http_form`](src/http.rs) | 152.275 | **138.975** | 1.096× | 5/5 |
| [`http_chunks`](src/http.rs) | 4.991 | **4.117** | 1.213× | 5/5 |
| [`http_cookies`](src/http.rs) | 10.850 | **8.150** | 1.331× | 5/5 |
| [`http_conditional_get`](src/http.rs) | 23.241 | **8.592** | 2.705× | 5/5 |
| [`tokio_http_roundtrip`](src/tokio.rs) | 627.517 | **618.450** | 1.015× | 4/5 |
| [`tokio_bounded_queue`](src/tokio.rs) | 17.383 | **17.208** | 1.010× | 3/5 |
| [`tokio_actor_rpc`](src/tokio.rs) | 44.175 | **42.350** | 1.043× | 5/5 |
| [`tokio_broadcast`](src/tokio.rs) | **22.408** | 23.533 | 0.952× | 0/5 |
| [`tokio_config_watch`](src/tokio.rs) | **14.033** | 16.250 | 0.864× | 0/5 |
| [`tokio_limited_tasks`](src/tokio.rs) | **88.692** | 97.434 | 0.910× | 0/5 |
| [`tokio_shared_cache`](src/tokio.rs) | **12.650** | 14.300 | 0.885× | 0/5 |
| [`tokio_framed_io`](src/tokio.rs) | **38.267** | 39.583 | 0.967× | 1/5 |
| [`tokio_read_lines`](src/tokio.rs) | 21.916 | **21.833** | 1.004× | 4/5 |
| [`tokio_fan_in`](src/tokio.rs) | **30.942** | 35.158 | 0.880× | 0/5 |
| [`url_components`](src/url.rs) | 72.933 | **66.117** | 1.103× | 5/5 |
| [`url_resolve`](src/url.rs) | 69.008 | **46.517** | 1.484× | 5/5 |
| [`url_encode_form`](src/url.rs) | 57.300 | **54.867** | 1.044× | 4/5 |
| [`url_decode_query`](src/url.rs) | 65.133 | **61.750** | 1.055× | 4/5 |
| [`url_route_params`](src/url.rs) | 5.458 | **4.158** | 1.313× | 5/5 |
| [`url_international_host`](src/url.rs) | **133.725** | 141.791 | 0.943× | 0/5 |
| [`url_redirects`](src/url.rs) | 77.458 | **73.725** | 1.051× | 5/5 |
| [`url_path_segments`](src/url.rs) | **46.967** | 48.267 | 0.973× | 2/5 |
| [`url_subnet`](src/url.rs) | **8.625** | 8.700 | 0.991× | 1/5 |
| [`url_socket_addr`](src/url.rs) | 51.800 | **32.300** | 1.604× | 5/5 |
| [`formats_csv_typed`](src/formats.rs) | 64.300 | **57.700** | 1.114× | 5/5 |
| [`formats_csv_write`](src/formats.rs) | 24.250 | **22.159** | 1.094× | 5/5 |
| [`formats_csv_filter`](src/formats.rs) | 31.600 | **28.000** | 1.129× | 5/5 |
| [`formats_toml_config`](src/formats.rs) | **104.542** | 112.550 | 0.929× | 0/5 |
| [`formats_toml_patch`](src/formats.rs) | **225.142** | 227.408 | 0.990× | 1/5 |
| [`formats_xml_read`](src/formats.rs) | **21.992** | 22.967 | 0.958× | 1/5 |
| [`formats_xml_write`](src/formats.rs) | 44.133 | **40.225** | 1.097× | 5/5 |
| [`formats_parse_time`](src/formats.rs) | **4.683** | 5.425 | 0.863× | 0/5 |
| [`formats_format_time`](src/formats.rs) | **61.717** | 66.867 | 0.923× | 0/5 |
| [`formats_uuid`](src/formats.rs) | 4.033 | **2.475** | 1.630× | 5/5 |
| [`wire_protobuf_encode`](src/wire.rs) | 11.483 | **10.233** | 1.122× | 5/5 |
| [`wire_protobuf_decode`](src/wire.rs) | 19.092 | **14.191** | 1.345× | 5/5 |
| [`wire_protobuf_stream`](src/wire.rs) | 19.708 | **15.983** | 1.233× | 5/5 |
| [`wire_frame_encode`](src/wire.rs) | 2.833 | **2.059** | 1.376× | 5/5 |
| [`wire_frame_split`](src/wire.rs) | 17.792 | **15.383** | 1.157× | 5/5 |
| [`wire_shared_slices`](src/wire.rs) | 10.067 | **10.050** | 1.002× | 2/5 |
| [`wire_tagged_fields`](src/wire.rs) | 5.708 | **4.883** | 1.169× | 5/5 |
| [`wire_redis_reply`](src/wire.rs) | 7.833 | **6.825** | 1.148× | 5/5 |
| [`wire_dns_names`](src/wire.rs) | 19.275 | **10.033** | 1.921× | 5/5 |
| [`wire_varints`](src/wire.rs) | 5.659 | **3.566** | 1.587× | 5/5 |
| [`codec_gzip`](src/codec.rs) | **56.408** | 62.192 | 0.907× | 0/5 |
| [`codec_gunzip`](src/codec.rs) | **67.434** | 71.675 | 0.941× | 0/5 |
| [`codec_lz4`](src/codec.rs) | **25.183** | 26.417 | 0.953× | 1/5 |
| [`codec_unlz4`](src/codec.rs) | 14.050 | **13.091** | 1.073× | 4/5 |
| [`codec_base64`](src/codec.rs) | 15.092 | **14.925** | 1.011× | 2/5 |
| [`codec_unbase64`](src/codec.rs) | 14.009 | **13.967** | 1.003× | 3/5 |
| [`codec_url_token`](src/codec.rs) | 16.408 | **13.717** | 1.196× | 5/5 |
| [`codec_hex`](src/codec.rs) | 3.075 | **1.683** | 1.827× | 5/5 |
| [`codec_utf16`](src/codec.rs) | 28.242 | **9.092** | 3.106× | 5/5 |
| [`codec_lossy_utf8`](src/codec.rs) | **16.475** | 17.267 | 0.954× | 2/5 |
| [`logs_capture`](src/logs.rs) | **193.700** | 203.433 | 0.952× | 1/5 |
| [`logs_redact`](src/logs.rs) | **491.708** | 510.333 | 0.964× | 2/5 |
| [`logs_classify`](src/logs.rs) | 322.058 | **298.875** | 1.078× | 5/5 |
| [`logs_line_scan`](src/logs.rs) | 5.475 | **4.733** | 1.157× | 5/5 |
| [`logs_trace_context`](src/logs.rs) | 14.925 | **13.850** | 1.078× | 5/5 |
| [`logs_group_errors`](src/logs.rs) | 5.492 | **5.450** | 1.008× | 3/5 |
| [`logs_percentiles`](src/logs.rs) | **8.850** | 10.033 | 0.882× | 0/5 |
| [`logs_slow_requests`](src/logs.rs) | 9.142 | **8.517** | 1.073× | 5/5 |
| [`logs_sessionize`](src/logs.rs) | 2.125 | **1.867** | 1.139× | 5/5 |
| [`logs_byte_search`](src/logs.rs) | **3.417** | 3.742 | 0.913× | 0/5 |
| [`storage_range_scan`](src/storage.rs) | 15.133 | **13.667** | 1.107× | 5/5 |
| [`storage_hash_join`](src/storage.rs) | 2.458 | **1.867** | 1.317× | 5/5 |
| [`storage_ttl`](src/storage.rs) | 16.242 | **13.692** | 1.186× | 5/5 |
| [`storage_lru`](src/storage.rs) | 6.675 | **6.283** | 1.062× | 5/5 |
| [`storage_inverted_index`](src/storage.rs) | 59.342 | **44.408** | 1.336× | 5/5 |
| [`storage_prefix`](src/storage.rs) | 21.692 | **16.566** | 1.309× | 5/5 |
| [`storage_top_k`](src/storage.rs) | 5.075 | **4.517** | 1.124× | 5/5 |
| [`storage_sorted_merge`](src/storage.rs) | **3.009** | 3.050 | 0.986× | 1/5 |
| [`storage_latest_version`](src/storage.rs) | 11.008 | **10.583** | 1.040× | 4/5 |
| [`storage_bitmap`](src/storage.rs) | **1.792** | 2.617 | 0.685× | 0/5 |
| [`service_deadlines`](src/service.rs) | 11.200 | **10.367** | 1.080× | 5/5 |
| [`service_token_bucket`](src/service.rs) | 2.508 | **1.583** | 1.584× | 5/5 |
| [`service_retry`](src/service.rs) | 4.533 | **2.775** | 1.634× | 5/5 |
| [`service_sliding_window`](src/service.rs) | 5.516 | **3.600** | 1.532× | 5/5 |
| [`service_circuit_breaker`](src/service.rs) | 3.908 | **1.884** | 2.075× | 5/5 |
| [`service_load_balance`](src/service.rs) | 6.825 | **4.325** | 1.578× | 5/5 |
| [`service_shard_lookup`](src/service.rs) | 12.300 | **11.117** | 1.106× | 5/5 |
| [`service_quota`](src/service.rs) | 2.425 | **1.692** | 1.434× | 5/5 |
| [`service_invoice`](src/service.rs) | 1.067 | **0.942** | 1.133× | 5/5 |
| [`service_inventory`](src/service.rs) | 2.008 | **1.683** | 1.193× | 5/5 |
