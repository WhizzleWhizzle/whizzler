# Systems 100

100 Rust workloads using the seed, checksum and alternating timing approach of
[paired200](../paired200/). This suite builds a single [Cargo project](Cargo.toml)
with two backends. Each workload runs in its own process and has its own Rust test.

## Run from the repository root

Use Python 3.10+, rustup with Rust 1.101.0, and a matching Whizzler v2 installation.
The runner prints the backend path. It uses `$WHIZZLER_HOME` (default
`~/.whizzler`) or an explicit `WHIZZLER_BACKEND_PLUGIN`. When testing a development
build, keep its core beside the plugin or set `WHIZZLER_CORE_LIB` to the matching
library. The repo's [source build instructions](../../README.md#3-reproduce-every-chart-in-this-readme-bench-harnesses)
cover the toolchain and compiler.

```sh
python3 bench/systems100 --list
python3 bench/systems100 --case tokio_http_roundtrip --trials 6
python3 bench/systems100 --category json --seed 17 97 --repeat 3
python3 bench/systems100 --verify-only --seed 0 17 97 4294967295
python3 bench/systems100 --trials 6
```

Use `--engines llvm` to run just stock Rust. The first build may fetch crates.
All workloads run locally. Reqwest constructs requests, and the Tokio round trip
sends 256 JSON POSTs over a persistent Hyper HTTP/1 connection using an in-memory
duplex stream. This exercises both protocol endpoints without DNS, TCP or TLS.

```sh
cargo +1.101.0 test --manifest-path bench/systems100/Cargo.toml --release --locked
python3 -m unittest discover -s bench/systems100
```

## What is measured

- Both builds use `cargo build --release --locked` in fresh target directories.
  Whizzler compiles the target crate and its target dependencies with LLVM fallback
  forbidden. Build scripts and procedural macros use stock rustc in both builds.
- Each seed generates [256 events](src/fixture.rs) with varied routes, tenants,
  status codes, sizes, latencies and escaped text. Each case returns a checksum
  of its outputs. The Rust tests exercise repeatability and sensitivity to seed changes.
- Each process prepares its input before starting the timer. The timer includes
  workload logic, assertions and checksum computation. The three regex cases include
  pattern compilation. Tokio uses a single-thread runtime created before timing.
- Seed 17 with one repeat also checks [recorded stock Rust outputs](checksums.txt).
  The file doubles as the case index and must match each binary's registry.
  These reference hashes depend on the pinned toolchain and crate versions.
  For other inputs the first engine supplies the reference. Use both engines for parity.
- The runner checks each pair before timing, rotates engine order between trials,
  and checks every timed result for drift. A crash, timeout or mismatch fails the
  run after the other cases finish. `--repeat N` combines consecutive 32-bit seeds
  with wraparound and reports the median time per seed.

## ARM64 early returns, byte membership and short loops

The [100-case run](arm64-guards.csv) measured **0.883× stock throughput**
on an Apple M4 Pro with Rust 1.101.0. Whizzler beat stock on **24/100**
medians and in all three groups on 16 cases. Only `wire_frame_encode`
reached 1.5× by median (1.544×). The previous compiler won 25 cases on
these inputs. Total time fell 1.51% from the midpoint of the two previous
compiler measurements. A 1.5× overall result would require 3,114.49 µs
or less on this run.

| Release binary | Sum of medians (µs) | Tokio HTTP (µs) | Frame encoding (µs) |
| --- | ---: | ---: | ---: |
| Stock Rust | 4,671.74 | 575.58 | 2.36 |
| Previous Whizzler | 5,377.64 | 782.21 | 1.65 |
| Identical copy of previous Whizzler | 5,365.65 | 781.00 | 1.64 |
| Whizzler candidate | 5,290.70 | 770.72 | 1.53 |

The candidate beat both previous copies in all three groups on 16 cases
and lost to both on eight. A [longer check](arm64-guard-checks.csv) covered
those eight losses and eight comparison cases. Four cases beat both copies
in all five longer groups. Relative to the midpoint of their medians, TOML
parsing took 15.2% less time, TOML patching 9.7% less, Tokio shared cache
9.3% less and Tokio HTTP 1.4% less. All four still trailed stock. Frame
splitting lost to both copies in every longer group (+1.6%) and beat
stock in all five.

Each group used consecutive seeds starting at the number in its
`vs_stock_` column, 13 seeds for the full run and 39 for the longer check.
The runner shuffled cases with `random.Random(seed ^ 810819)` and rotated
the table order through 16 timed trials per binary after one untimed
check. Each row reports the median of group medians per seed. All 20,400
full-run and 5,440 follow-up outputs matched with LLVM fallback forbidden.
The nested-loop PHI correction and a rebuild with per-pass verification
both reproduced the timed executable byte for byte.

The [repeat comparison](arm64-guard-repeat.csv) combines the full run
above with two more runs of the same stock and Whizzler executables.
Across nine groups of 13 distinct seeds, Whizzler won 22 of 100 cases by
median and 14 in every group. It trailed stock in every group on 66 cases.
Only `wire_frame_encode` reached 1.5× by median (1.503×, six of nine
groups at or above 1.5×). Summing the per-case medians gives 5,208.30 µs
for Whizzler and 4,614.56 µs for stock, or **0.886× stock throughput**.
The largest gap was Tokio HTTP at 749.46 µs versus 566.24 µs.

The later runs each timed two byte-identical copies of this Whizzler
binary alongside stock and a separate experiment. The repeat comparison
uses the midpoint of the two copies in each of those groups and excludes
the experimental binaries. Each group has equal weight. The `vs_stock_`
columns give the starting seeds and the stock time divided by Whizzler
time in each group.

## Cumulative ARM64 results

The [comparison with the original compiler](arm64-cumulative.csv) measures
all changes together on 39 fresh seeds. Whizzler took **6.55% less time**
than its starting point and beat stock on **23/100** cases, up from 18
on the same inputs. Overall throughput was **0.868× stock** on an Apple M4 Pro
with Rust 1.101.0. No case reached 1.5× by median in this full run.

| Release binary | Sum of medians (µs) | Tokio HTTP (µs) | Compact JSON (µs) | Gzip (µs) |
| --- | ---: | ---: | ---: | ---: |
| Stock Rust | 4,366.74 | 546.22 | 29.12 | 50.98 |
| Original Whizzler at `1a7b9546` | 5,384.40 | 832.75 | 34.21 | 108.69 |
| Copy of candidate | 5,035.98 | 748.00 | 24.92 | 62.98 |
| Whizzler candidate | 5,031.95 | 746.73 | 25.18 | 62.73 |

The candidate beat the original Whizzler on 61 cases. In every group, both
copies of the candidate beat the original on 40 cases and lost to it on 13.
The two copies differed by 0.08% overall and 0.65% on the median case.
Across this run and the two full runs below on the same candidate, 21 cases
beat stock by median in all three runs and 17 won in all nine groups.

The original backend rebuilt its archived executable byte for byte. Each
group combined 13 consecutive seeds starting at 627951340, 2107851786 or
367644561. The runner checked each binary once and rotated the table order
through 16 timed trials per binary. Python shuffled cases with
`random.Random(seed ^ 810819)`. Times are per seed, taking the median of
the three group medians. All 20,400 outputs matched with fallback forbidden
for the Whizzler builds.

### Regression check on paired200

The [paired200 results](arm64-paired200.csv) cover a separate suite of
200 standalone Rust programs. The two builds immediately before and after
the word-reversal, scan and import changes produced byte-identical executables
for all 200. With the current build, 178 cases beat stock by median, 175 did
so in all three groups and 54 reached 1.5× by median. The sum of case medians
was 48.58 ms against 63.03 ms for stock (1.297× throughput). The identical
pairs differed by 0.12% overall and 0.81% on the median case.

The paired200 runner built each program with Rust 1.101.0 at `-Copt-level=3`.
Each group rotated stock, previous and current through nine trials after
an untimed check, starting at 351098, 7294023 or 218641537. The timer could
report zero for the shortest cases, so Ackermann and N-Queens combined 256
consecutive seeds per trial. The others combined five. All 18,000 outputs
matched. The Whizzler columns share the executable hash in the CSV.

Against the original systems100 baseline compiler at `1a7b9546`, 199 of
200 files were identical. For the one exception, `diamond_square`, a longer
retest took 158.22 µs on the original and 156.81 µs on the current build.
The identical copy took 158.43 µs, so the difference was inconclusive.
The four binaries rotated for 24 trials after an untimed check. They matched
on all 500 outputs over five groups of 31 consecutive seeds starting at
180331, 913112, 60588163, 320571478 and 154368293.

## ARM64 frame encoding, byte scans and cross-unit inlining

In the [39-seed comparison](arm64-imports.csv), Whizzler beat stock Rust on
**25 of 100** workloads by median time, including **21 in all three groups**.
The previous build won 22 on the same inputs. No workload reached 1.5× by
median in this full run. A complete pass through the suite ran at **0.874×**
stock throughput. It took 0.49% less time than the previous build and 14.42%
more time than stock. Reaching 1.5× would require 3,102.13 µs or less here.

| Build in rotation order | Sum of medians (µs) | Compact JSON (µs) | JSON lines (µs) | Frame encoding (µs) | Tokio HTTP (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock Rust | 4,653.20 | 30.41 | 29.46 | 2.436 | 571.09 |
| Previous Whizzler | 5,350.77 | 35.56 | 34.19 | 1.739 | 766.75 |
| Identical copy of previous Whizzler | 5,345.16 | 35.39 | 34.41 | 1.720 | 762.82 |
| Word reversals and byte scans | 5,368.74 | 35.42 | 34.20 | 1.683 | 773.35 |
| Both changes plus import prioritization | 5,324.35 | 25.90 | 24.80 | 1.649 | 772.63 |

ARM64 now skips an unnecessary zero extension before a 32-bit reversal.
A guarded loop expansion checks up to eight successive bytes, stopping at
the first difference. When the ThinLTO import budget is tight, small helpers
used at least three times can compete with single-caller functions. This
removed 38 calls to `Vec::extend_from_slice` in the JSON serializer. Both
JSON writers took about 27% less time than in the previous build.

The [longer retest](arm64-import-checks.csv) covers all 18 cases that lost
to both controls in all three groups and six additional cases. Ten were
slower than both controls in all five new groups. Tokio HTTP remained the
largest gap at 771.83 µs against 568.34 µs for stock and 761.88 µs for the
previous build. Frame encoding reached 1.521× stock by median in this retest
and cleared 1.5× in four of five groups. Its full-suite median was 1.477×.

On an Apple M4 Pro with Rust 1.101.0, each full group combined 13 consecutive
seeds starting at 313547923, 1507031541 or 3981257714. The retest combined
25 at a time starting at 4203616187, 2031143118, 4085999574, 1425599481 or
2091574813. Python shuffled workloads with `random.Random(seed ^ 810819)`.
The unchanged `compare` function checked each binary once, then rotated the
five binaries for 20 trials each, checking every output. Whizzler ran with
LLVM fallback forbidden. Times are per seed, taking the median of group
medians. Overall throughput is stock's sum of case medians divided by the
candidate's. The identical builds differed by 0.105% overall and 0.60% on
the median case in the full run. Treat small differences as uncertain on
this shared machine.

### Recheck of the signed builds

A [second full run](arm64-stages.csv) used 39 fresh seeds on the same machine.
The same Whizzler release beat stock on **23/100** cases and reached **0.867×**
stock throughput. It won 22 cases in both full runs and 18 in all six groups.
No case reached 1.5× stock in any of the three new groups. The previous
Whizzler build won 24 on these inputs.

| Cumulative compiler changes | Sum of case medians (µs) | Wins over stock |
| --- | ---: | ---: |
| Stock Rust | 4,404.22 | — |
| Previous Whizzler | 5,109.19 | 24 |
| Skip redundant extension before word reversal | 5,095.26 | 21 |
| Add guarded byte scans | 5,105.19 | 21 |
| Add import prioritization | 5,079.85 | 23 |
| Byte-identical copy of the final build | 5,055.50 | 22 |

Frame encoding fell from 1.615 to 1.539 µs with the reversal change. Log
classification fell from 284.09 to 263.04 µs with the scan change. The final
build took 24.97 µs for compact JSON and 23.90 µs for JSON lines, down from
34.01 and 32.76 µs before the import change. The final build took 0.57% less
time than the previous build. The two identical copies differed by 0.48%
overall. Log redaction alone differed by 24.17 µs between copies.

The full run used 18 timed trials per binary and 13 consecutive seeds starting
at 893855507, 3607452354 or 2631514180. The initial order was stock, final,
previous, reversal, identical copy, then scan. Each trial rotated the order.
All timings and checks used the same runner and aggregation as above.

The [reversed-order retest](arm64-stage-checks.csv) covered all 14 workloads
that lost to the previous build in every group of both runs, requiring
agreement from the duplicate control in each group. It also covered both
JSON writers, frame encoding, log classification, TOML patching and Tokio
HTTP. Each group used 24 trials per binary and 25 consecutive seeds starting
at 3818702926, 990330510, 3205503024, 3613603592 or 3045599659.

Ten of those 14 cases lost to the previous build in all five retest groups.
TOML patching also lost in all five. The two copies took 445.32 and 446.20 µs
on log redaction, so the large difference in the full run did not repeat.
Tokio HTTP improved from 754.57 to 736.70 µs but stock took 548.11 µs.
Frame encoding reached 1.506× stock by median and cleared 1.5× in three of
five groups. All checksum comparisons passed across both runs.

## Earlier ARM64 loop and branch comparison

The [33-seed results](arm64-branches.csv) cover all 100 unchanged workloads on
an Apple M4 Pro with Rust 1.101.0. Whizzler beat stock in **21 cases** by median
time, including **18 in all three seed groups**. No case reached 1.5×. Stock
time divided by candidate time was **0.870×** for a complete pass through the
suite. The candidate took 14.94% longer than stock and 1.07% less time than
the preceding Whizzler build.

| Build in rotation order | Sum of medians per seed (µs) | Log classification (µs) | Tokio HTTP (µs) |
| --- | ---: | ---: | ---: |
| Stock Rust | 4,789.94 | 299.05 | 578.00 |
| Before the two changes | 5,565.41 | 354.36 | 787.13 |
| Byte-identical copy of the preceding build | 5,586.66 | 356.16 | 783.25 |
| With guarded loop peeling | 5,542.77 | 318.61 | 789.94 |
| With loop peeling and ARM64 constant reuse | 5,505.67 | 324.70 | 773.91 |

Loop peeling moves a flag test out of the repeated part of the Aho-Corasick
table builder. Reusing a constant on a forward branch removes four instructions
from each of three copies of the HTTP header hash. The combined build took less
time than the preceding build in two of three groups. The two identical copies
differed by 0.38% overall and 0.88% on the median case. Small differences are
uncertain on this shared Mac.

Each group combined 11 consecutive seeds starting at 239041108, 1934857710 or
3085921113. The runner's `compare` function checked each binary once before 15
timed trials, rotating the five binaries each trial. Python shuffled the case
list with `random.Random(810819)` for each group. Each time is the median of
the three group medians. The total sums those times. The CSV also reports
stock time divided by candidate time separately for each group. All checksums
matched, including 600 single-seed checks on both new builds. Whizzler builds
used strict mode with LLVM fallback forbidden.

The [longer checks](arm64-branch-checks.csv) used five further groups per case
and 30 trials per group in the same rotation. Eight cases used 21 consecutive
seeds per sample. Relative to the preceding build, log classification took
9.8% less time, gzip 2.4% less and Tokio HTTP 0.9% less. The other six cases
were slower in all three initial groups and were retested with 31 consecutive
seeds per sample. Only `wire_frame_encode` was slower than both controls in all
five retests. It rose from 1.466 to 1.560 µs (+6.4%), still ahead of stock at
2.275 µs. Its instructions matched after normalizing addresses, but its location
shifted by 48 bytes. The cause of the regression remains open.

## Earlier ARM64 comparison with multiplication folding

The [nine-seed measurements for all 100 cases](arm64-runtime.csv) compare four
release binaries on the same Apple M4 Pro with Rust 1.101.0. The candidate took
**5.0% less time than the original Whizzler** and **15.7% more than stock Rust**.
It beat stock in 22 cases. No case reached 1.5× stock throughput.

| Build | Sum of medians per seed (µs) | Tokio HTTP round trip (µs) | UUID parsing (µs) |
| --- | ---: | ---: | ---: |
| Stock Rust | 4,768.77 | 577.45 | 3.62 |
| Original Whizzler at `1a7b9546` | 5,812.20 | 879.99 | 10.98 |
| With checksum, byte-loop and copy changes plus the SlotId fix | 5,585.48 | 808.85 | 3.77 |
| Candidate including cleanup after loop unrolling and multiplication folding | 5,519.71 | 774.20 | 3.76 |

The runner used its unchanged `compare` function with seeds 59026017–59026025
combined in every sample, one untimed check and 20 measured trials per binary.
It rotated the four builds in table order and shuffled cases with Python seed
594713. All timed checksums matched. Both newer builds include the stack-slot
fix from `3e1686d5`. The candidate was faster than the original Whizzler in
67 cases and faster than the preceding build in 55. The CSV reports stock
time divided by candidate time, so a value above one favors Whizzler.
Other builds were running on the Mac, making small differences uncertain.

## Earlier ARM64 comparison before multiplication folding

The [100 per-case comparisons](arm64-comparison.csv) cover stock Rust 1.101.0,
Whizzler at `1a7b9546` (original) and that revision with the ARM64 checksum,
byte vectorization and copy optimizations (candidate). The builds used the same
locked sources on an Apple M4 Pro. This comparison isolates the optimizer changes
from other changes on `main`. LLVM fallback was forbidden in both Whizzler builds.

| Inputs | Stock µs | Original µs | Candidate µs | Candidate faster than original | Candidate faster than stock | Stock time / candidate time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed 17 | 6,453.98 | 7,788.06 | 7,562.14 | 67/100 | 15/100 | 0.853× |
| Seeds 4075311–4075315 | 5,227.95 | 6,340.00 | 6,098.36 | 60/100 | 17/100 | 0.857× |

Each total sums the 100 median times per seed. Each case used the runner's
`compare` function with one untimed check, then 24 trials rotating the three
engines. Case order was shuffled with Python seed 471311 and reversed for the
second set. The second set combined five consecutive seeds per trial. The Mac
was shared with other builds, so small differences may reflect system load.
All three binaries also matched on 600 individual checks across seeds 0, 17,
97, 4294967295, 183725 and 771943.

On the five-seed run, UUID parsing took 57% less time than the original
Whizzler build, gzip took 41% less and the Tokio HTTP round trip took 9% less.
That round trip still accounted for the largest gap to stock Rust at 841 µs
versus 611 µs. Thirteen workloads beat stock in both sets. None reached
1.5× stock throughput in either set.

## Original Apple M4 Pro results

Measured on macOS 27.2.1 (arm64) with rustc 1.101.0 and Whizzler built from
`1a7b9546`. All 400 case/seed comparisons matched across seeds 0, 17, 97 and
4294967295. Timings below use seed 17, one repeat and six trials per engine.
Small differences in these short runs can be noise. Totals sum the individual
medians and exclude build time, process startup and input preparation.

| Group | Rust (LLVM) µs | Whizzler µs | Whizzler faster |
| --- | ---: | ---: | ---: |
| [JSON parsing, editing and serialization](src/json.rs) | 890.518 | 903.581 | 4/10 |
| [HTTP heads, headers and Reqwest builders](src/http.rs) | 669.706 | 800.270 | 0/10 |
| [Async HTTP, channels, tasks and streams](src/tokio.rs) | 1,110.104 | 1,515.253 | 1/10 |
| [URLs, routing and network addresses](src/url.rs) | 663.875 | 772.271 | 1/10 |
| [CSV, TOML, XML, time and UUIDs](src/formats.rs) | 720.352 | 892.749 | 0/10 |
| [Protobuf, framing and wire protocols](src/wire.rs) | 157.855 | 169.145 | 1/10 |
| [Compression, Base64 and text conversion](src/codec.rs) | 297.728 | 435.481 | 5/10 |
| [Log analysis, redaction and metrics](src/logs.rs) | 1,389.627 | 1,592.272 | 0/10 |
| [Indexes, caching and joins](src/storage.rs) | 178.250 | 188.812 | 2/10 |
| [Scheduling, rate limits and accounting](src/service.rs) | 71.561 | 88.044 | 0/10 |
| **Total** | 6,149.576 | 7,357.878 | 14/100 |

## Original per-case medians

| Case | Rust (LLVM) µs | Whizzler µs |
| --- | ---: | ---: |
| [`json_typed`](src/json.rs) | **85.895** | 87.478 |
| [`json_pointer`](src/json.rs) | **210.667** | 216.083 |
| [`json_projection`](src/json.rs) | 55.895 | **52.521** |
| [`json_ndjson`](src/json.rs) | 59.520 | **56.583** |
| [`json_raw_envelope`](src/json.rs) | **89.583** | 90.771 |
| [`json_update`](src/json.rs) | 209.167 | **204.167** |
| [`json_compact`](src/json.rs) | **34.229** | 41.166 |
| [`json_line_writer`](src/json.rs) | **32.896** | 36.708 |
| [`json_escapes`](src/json.rs) | 29.146 | **28.188** |
| [`json_reject_bad_rows`](src/json.rs) | **83.520** | 89.916 |
| [`http_request_head`](src/http.rs) | **22.604** | 25.521 |
| [`http_response_head`](src/http.rs) | **29.021** | 29.979 |
| [`http_incremental`](src/http.rs) | **52.041** | 67.688 |
| [`http_proxy_headers`](src/http.rs) | **95.541** | 112.354 |
| [`http_query`](src/http.rs) | **126.541** | 152.479 |
| [`http_post_json`](src/http.rs) | **116.520** | 139.479 |
| [`http_form`](src/http.rs) | **185.355** | 209.062 |
| [`http_chunks`](src/http.rs) | **5.812** | 6.208 |
| [`http_cookies`](src/http.rs) | **11.146** | 23.084 |
| [`http_conditional_get`](src/http.rs) | **25.125** | 34.416 |
| [`tokio_http_roundtrip`](src/tokio.rs) | **674.792** | 972.542 |
| [`tokio_bounded_queue`](src/tokio.rs) | **31.771** | 43.917 |
| [`tokio_actor_rpc`](src/tokio.rs) | **61.729** | 80.125 |
| [`tokio_broadcast`](src/tokio.rs) | **38.791** | 47.084 |
| [`tokio_config_watch`](src/tokio.rs) | **24.375** | 31.000 |
| [`tokio_limited_tasks`](src/tokio.rs) | **113.479** | 139.770 |
| [`tokio_shared_cache`](src/tokio.rs) | **22.354** | 37.605 |
| [`tokio_framed_io`](src/tokio.rs) | **51.459** | 61.459 |
| [`tokio_read_lines`](src/tokio.rs) | 35.292 | **34.730** |
| [`tokio_fan_in`](src/tokio.rs) | **56.062** | 67.021 |
| [`url_components`](src/url.rs) | **72.604** | 101.270 |
| [`url_resolve`](src/url.rs) | 78.396 | **77.208** |
| [`url_encode_form`](src/url.rs) | **65.667** | 71.959 |
| [`url_decode_query`](src/url.rs) | **78.291** | 86.084 |
| [`url_route_params`](src/url.rs) | **7.562** | 10.813 |
| [`url_international_host`](src/url.rs) | **146.145** | 181.500 |
| [`url_redirects`](src/url.rs) | **91.271** | 101.916 |
| [`url_path_segments`](src/url.rs) | **54.834** | 63.729 |
| [`url_subnet`](src/url.rs) | **10.334** | 12.166 |
| [`url_socket_addr`](src/url.rs) | **58.771** | 65.626 |
| [`formats_csv_typed`](src/formats.rs) | **74.146** | 83.437 |
| [`formats_csv_write`](src/formats.rs) | **25.020** | 25.355 |
| [`formats_csv_filter`](src/formats.rs) | **38.000** | 38.271 |
| [`formats_toml_config`](src/formats.rs) | **147.438** | 207.583 |
| [`formats_toml_patch`](src/formats.rs) | **278.354** | 345.229 |
| [`formats_xml_read`](src/formats.rs) | **26.208** | 31.750 |
| [`formats_xml_write`](src/formats.rs) | **50.041** | 53.562 |
| [`formats_parse_time`](src/formats.rs) | **6.708** | 6.771 |
| [`formats_format_time`](src/formats.rs) | **68.083** | 85.479 |
| [`formats_uuid`](src/formats.rs) | **6.354** | 15.312 |
| [`wire_protobuf_encode`](src/wire.rs) | **14.751** | 15.354 |
| [`wire_protobuf_decode`](src/wire.rs) | **21.146** | 23.895 |
| [`wire_protobuf_stream`](src/wire.rs) | **24.041** | 26.541 |
| [`wire_frame_encode`](src/wire.rs) | **4.562** | 4.646 |
| [`wire_frame_split`](src/wire.rs) | 26.292 | **24.438** |
| [`wire_shared_slices`](src/wire.rs) | **15.083** | 19.209 |
| [`wire_tagged_fields`](src/wire.rs) | **7.854** | 8.542 |
| [`wire_redis_reply`](src/wire.rs) | **10.209** | 11.125 |
| [`wire_dns_names`](src/wire.rs) | **26.334** | 26.833 |
| [`wire_varints`](src/wire.rs) | **7.583** | 8.562 |
| [`codec_gzip`](src/codec.rs) | **71.979** | 142.104 |
| [`codec_gunzip`](src/codec.rs) | **77.771** | 134.500 |
| [`codec_lz4`](src/codec.rs) | **25.958** | 34.438 |
| [`codec_unlz4`](src/codec.rs) | 15.687 | **15.292** |
| [`codec_base64`](src/codec.rs) | 16.833 | **14.771** |
| [`codec_unbase64`](src/codec.rs) | 16.375 | **15.979** |
| [`codec_url_token`](src/codec.rs) | **17.791** | 24.584 |
| [`codec_hex`](src/codec.rs) | **4.458** | 5.667 |
| [`codec_utf16`](src/codec.rs) | 30.459 | **28.812** |
| [`codec_lossy_utf8`](src/codec.rs) | 20.417 | **19.334** |
| [`logs_capture`](src/logs.rs) | **298.354** | 351.812 |
| [`logs_redact`](src/logs.rs) | **616.167** | 681.146 |
| [`logs_classify`](src/logs.rs) | **403.229** | 465.771 |
| [`logs_line_scan`](src/logs.rs) | **6.417** | 9.084 |
| [`logs_trace_context`](src/logs.rs) | **18.459** | 22.209 |
| [`logs_group_errors`](src/logs.rs) | **8.896** | 10.146 |
| [`logs_percentiles`](src/logs.rs) | **14.333** | 19.438 |
| [`logs_slow_requests`](src/logs.rs) | **12.396** | 17.916 |
| [`logs_sessionize`](src/logs.rs) | **3.938** | 4.896 |
| [`logs_byte_search`](src/logs.rs) | **7.438** | 9.854 |
| [`storage_range_scan`](src/storage.rs) | **18.771** | 21.479 |
| [`storage_hash_join`](src/storage.rs) | **5.354** | 7.042 |
| [`storage_ttl`](src/storage.rs) | **19.229** | 24.646 |
| [`storage_lru`](src/storage.rs) | **9.876** | 13.916 |
| [`storage_inverted_index`](src/storage.rs) | 69.750 | **61.688** |
| [`storage_prefix`](src/storage.rs) | 27.166 | **23.395** |
| [`storage_top_k`](src/storage.rs) | **6.750** | 7.667 |
| [`storage_sorted_merge`](src/storage.rs) | **4.750** | 6.854 |
| [`storage_latest_version`](src/storage.rs) | **13.958** | 16.833 |
| [`storage_bitmap`](src/storage.rs) | **2.646** | 5.292 |
| [`service_deadlines`](src/service.rs) | **13.541** | 14.479 |
| [`service_token_bucket`](src/service.rs) | **3.438** | 4.625 |
| [`service_retry`](src/service.rs) | **5.562** | 7.417 |
| [`service_sliding_window`](src/service.rs) | **8.271** | 12.084 |
| [`service_circuit_breaker`](src/service.rs) | **5.667** | 7.063 |
| [`service_load_balance`](src/service.rs) | **10.312** | 11.209 |
| [`service_shard_lookup`](src/service.rs) | **15.541** | 19.000 |
| [`service_quota`](src/service.rs) | **3.542** | 5.188 |
| [`service_invoice`](src/service.rs) | **2.833** | 2.958 |
| [`service_inventory`](src/service.rs) | **2.854** | 4.021 |
