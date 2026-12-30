# Usage, Depot & Replay Guide

> New to Whizzler? Start with the plain-English **[Beginner's Guide, Fast Dev Loop & Testing README](README.md)** for cheat sheets, diagrams, and a glossary.

`whizzler` wraps `cargo` transparently. Workspaces, `-p`, `--features`, profiles, `build.rs`, proc-macros, and `Cargo.lock` behave identically to Cargo.

---

## Cargo Commands & Whizzler Flags

| Commands | Behavior |
|---|---|
| `build`, `run`, `rustc`, `install` | LLVM-free backend (`rustc_codegen_whizzler_v2`), the depot (shared build store), `whizzlerd-v2` daemon pool, parallel frontend (`-Zthreads`), and replay. |
| `test`, `bench` | Same as `build`, with unwinding enabled so test harnesses catch panics; doctests included. |
| `check`, `clippy` | Depot and parallel frontend (metadata only; no machine codegen). |
| `doc`, `rustdoc`, `fix`, `package`, `publish` | Depot and parallel frontend (`rustdoc` HTML is not cached). |
| All other Cargo commands (`clean`, `fmt`, `tree`, `metadata`, `cargo-*`) | Passed to `cargo` unchanged. |

### Switching between checks and tests

With the native backend installed and bundled Cargo 1.91 or newer, ordinary
host `check` and `clippy` commands in the dev profile keep intermediate files
under `<target-dir>/.whizzler-check`. This costs some disk space and keeps
build scripts and procedural macros warm when you switch to `build` or `test`.
Cargo still tracks source, environment and compiler changes. A full
`whizzler clean` removes both sets of files. A package-only clean can leave
the separate check files behind.

Whizzler respects a configured `build.build-dir`. It also leaves the layout
to Cargo for explicit targets, configuration includes, `--config`, separately
pinned Cargo binaries and `--uncached`.

### Fast edits

Whizzler accelerates everyday `check`, `clippy`, `test`, and `build` loops across five fail-closed layers:

- **Targeted `whizzler check` & dirty-crate `whizzler clippy`:** Across both stable (`1.101.0`, zero `-Z` flags) and nightly toolchains—and across `--lib`, `--bins`, `--tests`, and `--workspace`—warm body-only edits run through the resident `whizzlerd-v2` daemon (`after_expansion` targeted check, zero `.rmeta`/`.o` writes, pruning unchanged files in RAM) while `whizzler clippy` runs `clippy-driver` only on dirty crate(s) and replays cached warnings for untouched targets. Signature, struct, macro, `Cargo.toml`, custom `RUSTFLAGS`, or `-D`/`forbid` lint ambiguities fail closed to full Cargo. Set `WHIZZLER_HOTEDIT_EXPLAIN=1` to inspect routing or `WHIZZLER_HOTEDIT_OFF=1` to disable.
- **Zero-Cargo fast-patch & direct `whizzler test`:** `whizzler build` (`hot-state.json`) and `whizzler test` (`hot-state-test.json`) maintain separate hot state so alternating builds and tests never wipe caches. Unchanged test runs and filter switches execute the compiled test harness directly without Cargo or `.cargo-lock`; body-only edits patch the executable or test harness in place (including Apple Silicon ARM64 `__TEXT,__unwind_info` slack for functions with `Drop`/`String`/`Vec`/`catch_unwind`/growing bodies, plus Linux ELF and Windows PE64 patchers) and preserve hot state even on exit `101`. Set `WHIZZLER_FAST_TEST_OFF=1` to disable direct test execution.
- **Default-on call-graph scoped tests:** `--test` builds emit a compiler (`tcx`) reverse call graph (`<exe>.whizzler-testgraph`) alongside the test binary. On warm body edits, plain `whizzler test` runs only impacted tests plus `always_run` and persisted prior failures (`test-failures.json`) via `--exact`, failing closed to the full suite on >80% impact or ambiguous state. Pass `--all-tests` or set `WHIZZLER_SCOPED_TESTS=0` to run every test.
- **Automatic cold AST test slicing:** For targeted `--lib` unit tests in heavy crates (`build.rs`, `>= 20` direct deps, or `>= 25` files), `whizzler test` slices only items reachable from matched `#[test]` functions (recursing across heavy workspace crates), drops unused heavy deps/features, compiles a minimal synthetic workspace using your exact `Cargo.lock` and depot, and runs with your original `cwd` and `CARGO_MANIFEST_DIR`. Any soundness hazard (`OUT_DIR`, FFI, `#[ctor]`, custom `#[cfg]`, >4 files) or compile error fails closed to a full test build. Configure with `WHIZZLER_TEST_SLICE=auto|1|0` and `WHIZZLER_TEST_SLICE_EXPLAIN=1`.
- **Lock-free concurrent target slots:** When another process holds `.cargo-lock`, `.cargo-build-lock`, or `.cargo-artifact-lock` on `target/`, `test`, `check`, and `clippy` automatically lease an unlocked depot-backed slot under `$WHIZZLER_HOME/slots/` (up to 16 slots, 24h idle GC). Configure with `WHIZZLER_LOCK_SLOTS=0` or `WHIZZLER_LOCK_SLOTS=all` (skipped when `--target-dir` or `CARGO_TARGET_DIR` is explicitly set).
- **Dev-only `.rmeta` early cutoff:** In `-O0` dev/test `rlib` builds only (`WHIZZLER_DEV_EARLY_CUTOFF`, default on; `0` disables), Whizzler hashes only public interfaces (`<lib>.rmeta.wz-iface` + `-Zcross-crate-inline-threshold=never`) so body-only edits let downstream crates hit the depot while binaries relink cleanly and `--release`/LTO/proc-macros remain completely untouched.

### Build Flags

whizzler removes these before `cargo` runs. They are recognized anywhere before `--`, and each value can be written `--flag value` or `--flag=value`. Every other argument is forwarded to Cargo unchanged, in order. Put `+toolchain` first to pick a rustup toolchain (`whizzler +nightly build`).

| Flag | Effect |
|---|---|
| `--codegen whizzler\|whizzler-v2\|llvm` | Backend for every unit (default `whizzler`). `--codegen whizzler` uses the clean-room v2 backend (`rustc_codegen_whizzler_v2`) by default, and `whizzler-v2` is a compatible alias (explicitly requiring the v2 plugin). Set `WHIZZLER_PLUGIN` / `WHIZZLER_V2_PLUGIN` or install it beside the executable, in the sibling lib directory, or in a backend slot. `llvm` uses rustc's LLVM backend while keeping the depot, replay and the parallel frontend. |
| `--macros whizzler\|llvm` | Backend for proc-macros and their host-side dependencies (default `whizzler` on Apple Silicon and Linux glibc, `llvm` elsewhere; a plugin that cannot be loaded falls back to LLVM). Overrides `WHIZZLER_MACRO_FORCE` / `WHIZZLER_MACRO_OFF`. |
| `--landing-pads` | Explicitly enables unwinding landing pads (handled natively by Whizzler v2 across all supported targets including `x86_64-pc-windows-msvc`; retained as a compatible flag). |
| `--uncached` | Bypass the depot (shared build store) entirely: no reuse, no whole-build replay, no fast edit and no C/C++ cache. |
| `--on-demand` | Demand-driven dev codegen (same as `WHIZZLER_DEV_LAZY=1`). |
| `--cpu adaptive\|quiet\|full\|N` | CPU budget. `adaptive` (the default) leaves cores free for interactive use, uses half the cores at normal priority on battery (honoring `-j N`), and uses every core when unattended (`CI` set or no display; SSH counts as attended); `quiet` uses a quarter of the cores at background priority; `full` uses every core; `N` uses N cores. Overrides `WHIZZLER_CPU_BUDGET`. |
| `--jobs-frontend N` | Override parallel `rustc` frontend threads (`-Zthreads`). |
| `--linker auto\|ld64\|wild\|mold\|lld\|system` | Fast linker selection (`auto` preserves splice patching on dev builds and uses detected fast linkers for cold/release links). |
| `--no-dev-dylib` | Disable automatic dev-dylib linking for third-party `-O0` crates. |
| `--explain-misses` | Explain why unit cache keys missed after a build. |
| `--all-tests` | Run the full test suite on `whizzler test` (bypass default-on call-graph test scoping). |

Help (`whizzler help [COMMAND]` or `whizzler COMMAND --help`) prints to stdout and exits `0`; `whizzler help env` lists every environment variable. A usage error prints a `[wz error] …` line and a `[wz hint] …` line to stderr and exits `2`. A failed whizzler command exits `1`, a missing tool `127`, and Cargo's or `rustc`'s own exit codes pass through unchanged. `whizzler --version` (or `-V`) prints the version; `whizzler -vV` also lists the commit, channel, supported toolchains and host.

### Environment Variables

On/off `WHIZZLER_*` variables follow one rule: a value that is empty or `0` means off, and any other value means on. A variable that is off by default stays off when unset. Features that are on by default are turned off either with a `*_OFF` variable (`WHIZZLER_POOL_OFF`, `WHIZZLER_HOTEDIT_OFF`, `WHIZZLER_SPLICE_OFF`, `WHIZZLER_REMAP_OFF`, `WHIZZLER_CPU_SHARING_OFF`, `WHIZZLER_CC_OFF`) or by setting their own variable to `0` (`WHIZZLER_REPLAY`, `WHIZZLER_BUILD_SCRIPT_CACHE`, `WHIZZLER_FAST_DEPS`, `WHIZZLER_CC_METAL`). Note that `WHIZZLER_FAST_DEPS` is parsed strictly by `wz-mir` (`0` or `false` disables; `1`, `true`, empty, or unset enables) and controls `wz-mir`'s `fast_deps` policy hook backed by `CachingMetadataLoader` + `RmetaCache` stat-validated metadata caching. Flags on the command line win over variables.

### Fail-Closed LLVM Fallback

By default, `whizzler` automatically falls back to LLVM when a target is unsupported, the plugin is missing/mismatched, a crate is a build script or proc-macro (with host macros off), or the plugin crashes (signal, ICE, panic, or assembler error). **Unsupported backend constructs and backend fatal errors fail closed by default** instead of silently switching to LLVM, so backend gaps stay visible and reproducible.

Set `WHIZZLER_FALLBACK=llvm` (or `WHIZZLER_FALLBACK=1`) to opt into per-crate LLVM fallback for unsupported backend constructs and other Whizzler backend errors: `whizzler` retries only the failing crate(s) with LLVM (and records them so future `WHIZZLER_FALLBACK=llvm` builds skip straight to LLVM) while keeping the rest of the workspace on Whizzler. Every fallback diagnostic contains `LLVM fallback`, for example ``[wz warn] LLVM fallback for `<crate>`: unsupported by the whizzler plugin (…)`` or ``[wz warn] LLVM fallback for `<crate>`: the whizzler plugin crashed (…)``.

With `WHIZZLER_STRICT=1` or `WHIZZLER_FALLBACK=forbid`, all LLVM fallbacks are refused (`[wz error] LLVM fallback refused for <crate>: …`, exit `1`); `WHIZZLER_STRICT=1` always overrides `WHIZZLER_FALLBACK=llvm`.

---

## Built-In Commands

### `whizzler timeline`

Runs a build and reports where the time went, crate by crate: depot hits, per-crate frontend (`fe`), backend (`be`), `lto`, and `link` phase timings, C/C++ cache hits, parallelism, and critical path. Options come first; the Cargo command (default `build`) and its arguments follow. `--render` reports from a kept log instead of building, and `--keep-log FILE` saves a TSV log that can also be joined into `whizzler budget --timeline FILE`.

```sh
whizzler timeline [--format text|json|html] [-o FILE] [--limit N] [--keep-log FILE | --render FILE] [CARGO-CMD [ARGS...]]
```

`--format html` writes a self-contained timeline report (to stdout unless `-o FILE` is given), for example `whizzler timeline --format html -o timeline.html build --release`.

### `whizzler budget`

Scans workspace crate graphs and Rust ASTs in parallel (with a stat-stamped AST cache) to rank compile-speed hotspots (`monolith`, `pub_fanout`, `rmeta_leak`, `alloc_in_loop`, `unfinished`) and enforce zero-regression CI compile budgets.

```sh
whizzler budget [report] [--dir DIR] [--timeline FILE] [--limit N] [--format text|json|html] [-o FILE]
whizzler budget lock [--dir DIR] [--file FILE] [--check|--update] [--timeline FILE] [--format text|json]
```

`whizzler budget lock --update` writes or tightens a sorted, line-number-free `.whizzler/budget.lock` baseline; `whizzler budget lock --check` fails with exit `1` in CI if any new finding appears.

### `whizzler depot`

Manages the content-addressed machine-wide build store, the depot. Depot path precedence:
1. `WHIZZLER_STORE`
2. The project pin with the longest matching directory prefix (`by_project` in the pin book `$WHIZZLER_HOME/depot-pins.json`)
3. The global pin (`everywhere` in the pin book)
4. Default `$WHIZZLER_HOME/depot` (`~/.whizzler/depot`)

Pins are written by `whizzler depot pin` and read only from `$WHIZZLER_HOME/depot-pins.json`. A `config.toml` left in `$WHIZZLER_HOME` by an older whizzler is never read: whizzler prints one warning per run saying its depot settings and pins are ignored, and `whizzler checkup` reports it. Pin again with `whizzler depot pin`.

The depot root holds an edition marker, `.depot-edition`, and an `ed1/` area: `bare/` and `squeezed/` (plain and LZ4-packed objects), `ledger/` (unit entries), `casts/` (whole-build replay records), `yields/` (build-script outputs), `natives/` (the C/C++ cache), `fusion/` (the plugin's LTO cache), `mono/` (the cross-crate generics cache), `wz/` (LLVM-only markers and eager-build notes), `dock/` (staging), `latches/` (entry locks) and `sickbay/` (quarantine). Whizzler writes into an empty or new directory only after creating the marker; a non-empty directory without a valid marker is not a depot, and builds then run without one (with a warning).

Upgrading from an older whizzler: the new binary never reads or deletes the previous system's data. Once nothing uses them any more, you may delete the old default depot `$WHIZZLER_HOME/store`, the old pool directory `$WHIZZLER_HOME/pool/` (workers started by an old install exit on their own after their idle timeout) and the old `$WHIZZLER_HOME/config.toml`.

| Command | Purpose |
|---|---|
| `whizzler depot [info] [--format text\|json]` | Resolved root and where it came from (`WHIZZLER_STORE`, project pin, global pin, default), object, packed and unit sizes, C/C++ cache size, quarantine count, and whether clones are supported. Read-only. |
| `whizzler depot where [--dir DIR]` | Print the resolved depot root and nothing else (for `$(whizzler depot where)`). `--dir` resolves as if run in `DIR` (default: the nearest Cargo workspace root, otherwise the current directory). |
| `whizzler depot trim (--unused-for AGE \| --shrink-to SIZE \| --all)` | Remove entries from the depot, the C/C++ cache, build-script outputs and `$WHIZZLER_HOME/cache/`. At least one selector is required. `--unused-for` and `--shrink-to` can be combined (age first, then least-recently-used entries until the total fits); `--all` empties the depot and must be used alone. Anything used within the last hour is kept. `--shrink-to` counts everything under the depot root (shared blocks once) but not `$WHIZZLER_HOME/cache/`. `AGE` takes `s`, `m`, `h`, `d` or `w` (for example `30d`); `SIZE` takes `K`, `M`, `G` or `T` (binary units; bytes without a suffix, for example `20G`). |
| `whizzler depot cap [<SIZE\|auto\|off>] [--format text\|json]` | Show or persist the automatic depot size cap in `$WHIZZLER_HOME/depot-pins.json` (default `auto`: 5% of volume clamped to 5–50 GiB, enforced asynchronously after builds under `LatchKind::Trim`). Overridden by `WHIZZLER_STORE_MAX_SIZE`. |
| `whizzler depot sweep [--dir DIR] [--profile PROFILE] [--unused-for AGE] [--dry-run] [--format text\|json]` | Prune superseded hashed test binaries, stale deps, and orphaned `.fingerprint/` dirs older than 1 hour from a `target/<profile>/` directory while pinning newest hashes, `hot-state.json`, and `.wz-noop-seal` (skips if Cargo holds `.cargo-lock`). Runs automatically in the background unless `WHIZZLER_TARGET_SWEEP=0`. |
| `whizzler depot audit [--report-only]` | Re-hash every object and check every unit entry, replay record and build-script entry, in the main depot and the C/C++ cache; move corrupt entries to `<depot>/ed1/sickbay/` and print a summary per area (exits `1` if anything was corrupt). `--report-only` lists them and moves nothing. |
| `whizzler depot share [--bind ADDR:PORT]` | Share the local depot's unit entries and objects read-only over HTTP/1.1 for `WHIZZLER_UPSTREAM_STORE` (default `127.0.0.1:7171`; `0.0.0.0:<port>` for the LAN). Runs until Ctrl-C. |
| `whizzler depot pin [--dir DIR \| --global] PATH` | Pin the depot root for this project (`by_project`) or, with `--global`, for every project (`everywhere`) in the pin book `$WHIZZLER_HOME/depot-pins.json`. `WHIZZLER_STORE` still overrides it. |
| `whizzler depot unpin [--dir DIR \| --global]` | Remove the pin that `depot pin` would write for the same scope. |

### `whizzler pool`, `footprint`, `install`, `kit`, `checkup`, `live`

- `whizzler pool [list] [--format text|json]` / `whizzler pool shutdown`: list or shut down resident `whizzlerd-v2` workers (workers start on demand and exit after 300 s idle). `list` pings each worker with a 2 s timeout, prints lane, slot, state (`ready`/`stale`/`dead`), pid and socket, and creates nothing on disk.
- `whizzler footprint [DIR] [--format text|json]`: report the real disk footprint of `DIR` (default: the current directory) next to its apparent size, counting blocks shared through copy-on-write clones or hard links once (APFS, btrfs, XFS reflinks), where the Unix du tool overcounts cloned depot blobs.
- `whizzler install --path DIR`: release-builds via `whizzler`, reuses the workspace depot/target, installs binaries, and keeps Cargo's `.crates.toml`/`.crates2.json` in sync (`WHIZZLER_FAST_INSTALL_OFF=1` always goes through Cargo).
- `whizzler kit [--format text|json]`: shows the installed version and channel, `$WHIZZLER_HOME`, the `whizzlerd-v2` path, every plugin slot with its toolchain, and whether `bin/` is on `PATH`. Read-only.
- `whizzler kit deploy [--plugin FILE]... [--whizzlerd FILE] [--toolchain NAME]`: installs `whizzler`, `whizzlerd-v2`, and the backend plugin under `$WHIZZLER_HOME` (repeat `--plugin` for several toolchains), writes toolchain markers, halts stale workers and warns if `bin/` is not on `PATH`. Files are staged and swapped in atomically.
- `whizzler kit upgrade [stable|nightly|TAG] [--preview] [--force]`: downloads a release, verifies it against `SHA256SUMS.txt`, installs every toolchain the release lists through rustup, then atomically installs `whizzler`, `whizzlerd-v2` and the backend plugins and halts running workers. Without a release it follows the installed channel. `--preview` only reports what would be installed; `--force` reinstalls the same release. `WHIZZLER_KIT_REPO` selects another GitHub `owner/repo`.
- `whizzler checkup [--format text|json]`: checks `PATH`, host, toolchain, plugin presence/trust/match, version skew, `whizzlerd-v2`, socket directory, linker, C/C++ cache, the pin book, a leftover `config.toml`, and a depot write probe with a filesystem check (exits `1` on any failure). It never changes cached data; the write probe creates and deletes one file in the depot's staging area.
- `whizzler live` works like `cargo run` on Unix. By default it polls the workspace members, `Cargo.toml` and `Cargo.lock` every 200 ms, skipping `target/` and `.git/`. After a save settles it rebuilds using fast edit when possible and restarts the program. `--no-restart` only rebuilds. `--debounce` overrides `WHIZZLER_LIVE_DEBOUNCE`, with defaults of 150 ms for rebuilds and 3 ms for hot reload.

### Keeping a dev app running with `whizzler live --patch`

Run `whizzler live --patch --bin my-app` from a Cargo workspace, replacing
`my-app` with the binary name. Use the default dev profile. No application
hooks or manifest changes are needed. Save a function body and trigger the
action again. A patch takes effect on the next call. It does not replay
startup, redraw an idle view or change a request already suspended in a handler.

| Terminal message | What to expect |
|---|---|
| `Patched` with `PID … kept` | The same process handles the next call. Existing state stays in memory. |
| `Escalating to True Restart` | Whizzler explains why the whole edit needs a rebuild. The `Rebuilding` line identifies the old process if it is still running. |
| `Switched` | A replacement process took over. Ordinary in-memory state can reset. `readiness unverified` means the process survived startup without confirming it could handle an action. |
| `build failed` or `rejected cutover` | The previous app stays active if it was running. Fix the edit and save again. |

Add `--ask-restart` to review a replacement before it takes over. In-process
patches still apply automatically. Other profiles use True Restart.

For a small example, run `whizzler live --patch --bin live-cli` in a copy of
[the quote workspace](../bench/workloads/live-apps/README.md). Enter `2` to
get a total of `4703`. Change `2301` to `2302` in `cli/src/price.rs`, save,
and enter `2` after `Patched`. The total becomes `4704` with the same PID
and the next sequence number. Undo and save to restore `4703`.

### Native development with `whizzler live --native`

Run `whizzler live --native` in a trusted Cargo project on macOS or Linux.
Select one binary with `-p PACKAGE` and `--bin NAME` when needed. The command
also accepts Cargo features (`--features` or `-F`), `--offline`,
`--debounce` (150 ms by default) and app arguments
after `--`. For example, `whizzler live --native -p editor --bin editor -- notes.txt`
opens the document once. Save a compatible Rust edit and trigger the action
again in the same app. Startup code and already rendered views don't rerun.

Whizzler uses Cargo and the selected Rust toolchain to prepare a private
development build. It inserts dispatch code into the binary and reachable
local libraries. The original project needs no dependency, annotation,
configuration, or registration call. Its sources, manifest, lockfile and
build directory stay in place. On an edit, Cargo checks the complete app
while Whizzler builds replacements in a separate directory. Once shared
dependencies are ready, up to two replacement libraries can link at once.
The driver waits for the full check, validates all libraries and rechecks
the workspace before activation. The running process switches the affected
entries together. Restoring the launch sources selects the original code.
The normal build and release profiles have no live runtime.

The private build keeps Cargo's dependency artifacts and a separate rustc
incremental directory per replacement crate and output kind. Repeated saves
can reuse object files within a changed crate and whole libraries from
unchanged neighbors. Whizzler checks the selected features, compiler inputs
and dependency artifacts, including files read by build scripts. Reuse ends
when the session ends. For an independent edit such as changing a formatting
expression that calls a registry dependency, Whizzler can build just the
edited entries with their original imports. Unrelated macros elsewhere in
the workspace then stay out of the replacement.

| Edit or action | Behavior |
| --- | --- |
| Change the body of a supported free function | Calls through its original entry, including a saved function pointer, pick up the implementation on the next invocation. A closure saved in the app keeps its captures. |
| Edit several local crates or add a private helper used by an edited body | All replacements must compile and load together. A later edit to a dependency also rebuilds prior replacements that use it. |
| Change a method, generic helper or private result behind an unchanged entry | Whizzler rebuilds the affected callers together when it can account for every use. A saved callback to the outer entry stays valid. |
| Read or update an existing static `AtomicUsize` | The app, saved callbacks and replacements share the original counter. Undo restores code and keeps the current value. |
| Suspend a task, save and resume on another thread | An instrumented async function keeps the generation from its first poll through completion or cancellation. Fresh tasks see the new code. Synchronous calls nested inside an instrumented call share its version. |
| Break compilation | The last working version keeps running. Fix the source or undo to retry. |
| Change the entry's signature, add a dependency or edit startup code | Whizzler explains why it kept the current version and prepares a fresh executable in the background. A successful build offers a restart. |

**Approving a restart**

Keep working while the replacement builds. When Whizzler prints `Ready`,
save any in-memory work you want to keep. Run the exact printed command
in a second terminal within five minutes.

```sh
whizzler live --native --restart <ticket>
```

The ticket applies once to that build and session. A newer save or undo
invalidates it. The running app keeps its standard input. An approved
restart starts a new process with the same arguments, so unsaved state
can be lost. The watcher stays attached for subsequent saves.

Some apps execute their own binary again during startup. Whizzler allows
one reconnect under the same process ID before the first live change.
The original connection must close within 90 seconds of launch. The app
then has up to five minutes to finish loading. If Whizzler reports that
reload is unavailable after a startup timeout, save your work before
starting another session.

For example, if the local dependency `labels` already exposes a counter and
a formatter, an edited body can use both directly.

```rust
fn title(name: &str) -> String {
    use std::sync::atomic::Ordering;
    let previous = labels::CALLS.fetch_add(1, Ordering::Relaxed);
    format!("{} {}", previous + 1, labels::decorate(name))
}
```

Whizzler binds each loaded library to the original counter before switching
functions. A suspended task keeps its original code and sees the current
counter when it resumes. A rejected save leaves the previous code active.

**A narrow case for changing live data**

Whizzler can also recognize a private, single-field record owned by a
binary with simple reads and updates. For example, in the
[conversion fixture](../crates/whizzler-cargo-driver/tests/native_live/conversion.rs)
changing `value: u32` to `value: u64` preserves the count.

```rust
struct Count { value: u32 }
static COUNT: std::sync::Mutex<Count> = std::sync::Mutex::new(Count { value: 10 });

fn add() -> u64 {
    let mut count = COUNT.lock().unwrap();
    count.value += 1;
    u64::from(count.value)
}
```

This proof covers one private record declared in a binary root with no
submodules. The initializer must be a literal. Each accessor must be a
private synchronous `fn() -> u64` that reads the field through
`lock().unwrap()`, optionally assigning or adding an integer literal.
The rest of the workspace can contain other crates.

The host must account for every use and have exclusive access at the
switch. A pending action holding any old version prevents conversion.
Undo keeps writes made after the edit. If the current count exceeds
`u32::MAX`, undo leaves the wider version active. Arbitrary structs, shared locks and escaped
references are outside this conversion.

**Current limits**

- The supported boundary is an ordinary safe, non-generic Rust function
  with named parameters and an explicit, owned return type. Values can be
  numbers, booleans, characters, strings, vectors, options, results, unit
  and tuples up to four elements. Shared inputs such as `&str`, `&[T]` and
  `&T` are copied by value. Pointer identity and spare capacity of those
  copies are outside the contract. Mutable references and application
  objects stay in the host. Replacement futures must be `Send`.
- Replacements can call extracted local functions and use Rust libraries
  from a package registry that Cargo already built for this target. Whizzler
  uses the dependency names and compiled artifacts from that build. Use
  registry dependencies for stateless work such as formatting. Their own
  globals can be separate in each library. New dependencies, procedural
  macros and extra native link inputs can require a restart.
- Shared counters must be immutable `static` declarations of `AtomicUsize`
  in the app or its local libraries. Use ordinary shared atomic operations
  such as `load` and `fetch_add`. The replacement uses a view of the original
  storage. Changing the declaration or initializer requires a restart.
  Other statics, locks and thread-local values stay in the host.
- Discovery follows ordinary `mod` declarations. The
  entry point, methods, generic or macro-generated functions, conditionally
  declared items, registry libraries and data declarations aren't standalone
  reloadable entries. For example, a saved `fn(u32) -> String` can pick up
  changes to a private calculation using a generic type and an inherent
  method. A saved pointer directly to the changed generic function, an
  ambiguous caller or an instance of the changed type held by the host can
  prevent that update. Host statics stay in the original process.
- Version pinning starts at an instrumented action. Nested calls, polls,
  cancellation and recognized worker submissions keep that action's
  version. Separate top-level calls can see different saves. A long-lived
  task can hold an older version indefinitely. Arbitrary executors and
  queue implementations may establish separate actions. A saved callback
  in the host works through the original entry.
- The private workspace streams and verifies inputs on disk, including
  generated assets and executable scripts. The limits are 16 GiB and
  524,288 entries. Keep symbolic links inside the workspace and avoid
  cycles and special files. Git metadata and Cargo build output are
  excluded. Changes to other inputs, including files written by the app
  inside the workspace, may require a restart. Build scripts and compile-time
  paths see a temporary copy. Native reload needs a host build with
  unwinding enabled.
- Native code runs with the app's privileges. Passing the build checks
  cannot prevent logic errors, panics, aborts or side effects in the new
  code. Undo cannot reverse those effects. To protect pending work the
  host keeps loaded images until exit. After 128 batches or 512 MiB
  of library files, further loads require an approved restart.
  A partially loaded batch counts toward the limit.

The [native integration test](../crates/whizzler-cargo-driver/tests/native_live.rs)
creates a two-package workspace with a [plain Rust binary](../crates/whizzler-cargo-driver/tests/native_live/notebook.rs).
It verifies that the process ID, string allocation and counters survive
reload, invalid edits, recovery and undo. It saves a callback, wakes a
pending task on another thread, and checks that cancellation releases
its saved waker. A second test holds a build open while another save
arrives and verifies that the superseded code never reaches the callback.
The [caller tests](../crates/whizzler-cargo-driver/tests/native_live/broad.rs)
exercise binary and library changes. The [incremental tests](../crates/whizzler-cargo-driver/tests/native_live/reuse.rs)
check object reuse and invalidate changed inputs even when timestamps match.
The [action tests](../crates/whizzler-cargo-driver/tests/native_live/actions.rs)
cover callbacks and worker handoffs. The [restart tests](../crates/whizzler-cargo-driver/tests/native_live/restart.rs)
exercise explicit approval, canceled builds and startup reattachment.
Run the native suite with
`cargo test --locked -p whizzler-conductor --test native_live -- --nocapture`.

### In-process hot reload

The native app keeps its process ID, windows, connections and state. Run one hot mode from the host package directory. `--bin` selects a binary and `--` forwards app arguments. Start the app through Whizzler once per session. Calls already in progress finish with their original code. Subsequent calls can use the updated logic.

| Flag | Watched code | Example |
|---|---|---|
| `--hot-file PATH` | One standalone Rust source file | [Keyboard shortcut lookup](../bench/workloads/live-shortcuts/src/keys.rs) |
| `--hot-file PATH --hot-fn NAME` | One self-contained function body in a file that can also contain native code | `--hot-file src/keys.rs --hot-fn shortcut` |
| `--hot-crate DIR` | Rust files under a local library's `src/`, with its entry point in `src/lib.rs` | [Multi-file panel](../bench/workloads/live-panel/panel/src/lib.rs) |
| `--hot` | Marked scalar functions in `src/hot.rs` | [Counter](../bench/workloads/live-counter) |

#### Try a file or crate without adding a dependency

The file and crate modes require the `wasm32-unknown-unknown` Rust standard library. Whizzler checks the selected toolchain, then stable Rust. If needed, install the target with `rustup target add --toolchain stable wasm32-unknown-unknown`. The [shortcuts demo](../bench/workloads/live-shortcuts) is an ordinary Rust package.

```sh
cd bench/workloads/live-shortcuts
whizzler live --hot-file src/keys.rs
```

Change `Some(42)` in `src/keys.rs` and save. The displayed shortcut changes while the counter continues. To work across the whole library, start a session with `whizzler live --hot-crate .`. Edits to `src/lib.rs` and its helper `src/keys.rs` can then take effect together.

For a package without a `whizzler-live` dependency, Whizzler inserts a call into a private dev copy of the selected source and adds a runtime dependency to a private manifest. It builds into a temporary target directory and removes the temporary files on normal exit. The original files and lockfile stay in place. This costs an initial build and requires the runtime dependencies to be available to Cargo. The host and selected package must be in the same Cargo workspace. Select the host package or a direct local dependency, with source under `src/`. Packages relying on paths outside that workspace or custom build layouts may need the explicit integration below.

The automatic adapter chooses a top-level `render` function or the only compatible function. It accepts one named `&str` and returns `String`, `bool`, a fixed-width integer through 64 bits, or `Option` of one of those boolean or integer types. Keep its Rust signature fixed. Other functions inside the module can use their own structs, collections, algorithms and signatures. The running host must call the selected function again to observe the change. For a view, the host still owns redraws.

In file mode, `--hot-fn NAME` isolates the named function. Its body must compile with the standard library alone. Imports, native bindings and other functions in the file stay in the host. Changing anything outside the body requires a restart. In crate mode, `--hot-fn NAME` chooses a function in `src/lib.rs` and the rest of the library remains editable. Omit `--hot-fn` for the explicit integration below.

#### What can run in a reloadable library

Whizzler compiles a portable Rust module to WebAssembly and evaluates it in the host process using Wasmi. The module can exchange text, including JSON. State that must survive edits belongs in the host. Keep native windows, system calls, filesystem access, sockets, background jobs and ownership of native handles there. Each new module starts with fresh guest memory. The runtime allows no host imports and limits each call to 4 MiB of input and output apiece, 64 MiB of guest memory and a 50-million-unit execution budget. A bad compilation or incompatible interface leaves the previous version active. A runtime failure rolls back to the most recent version that returned successfully, with native code as fallback.

File mode compiles the single file independently. Crate mode supports WebAssembly-compatible dependencies with the library's default features. It can reuse compiled registry libraries within a session. More complex dependencies and build scripts go through Cargo. Restart after host, manifest, asset, feature or dependency changes. The timings for a reload exclude the initial dev build.

#### Explicit integration and output validation

The [panel example](../bench/workloads/live-panel) adds `whizzler-live = { path = "/path/to/whizzler/crates/whizzler-live", features = ["modules"] }` to the host's dependencies. This mode gives the host control over how to validate output. Its [renderer](../bench/workloads/live-panel/panel/src/cards.rs) sorts and formats a list of cards.

```rust
static PANEL: whizzler_live::LiveModule =
    whizzler_live::live_module!("panel", panel::render);
let view = PANEL.render(&state_as_text);
```

Use `PANEL.render_checked(&state_as_text, decode)` when invalid output should roll back the change. The decoder returns `Some(value)` on success and `None` on rejection. The selected library exposes `pub fn render(input: &str) -> String`. The path in the macro is relative to the host package directory and must match the selected file or crate. Regular runs use the native renderer.

#### Marked scalar functions

`whizzler live --hot` runs a native dev application once. The first call to a marked function connects the app to the driver over a private Unix socket. Saving `src/hot.rs` compiles just that file with the matching Whizzler backend. The app checks the resulting intermediate representation and switches all functions together. A call already in progress finishes with its original code. The caller keeps its variables, open connections and process ID.

The [counter example](../bench/workloads/live-counter) works with a driver and backend built from this checkout.

```sh
cd bench/workloads/live-counter
whizzler live --hot
```

Change `n + 1` to `n + 10` in [src/hot.rs](../bench/workloads/live-counter/src/hot.rs). The process ID stays fixed and the counter advances while the computed value changes. Ctrl-C stops the session and its app.

For your own app, add `whizzler-live = { path = "/path/to/whizzler/crates/whizzler-live" }` under `[dependencies]` in `Cargo.toml`. Declare `mod hot;` in `src/main.rs` and call `hot::step(counter)` from the running loop. Put all reloadable functions in one block in `src/hot.rs`.

```rust
whizzler_live::hot! {
    pub fn step(n: i64) -> i64 { n + 1 }
}
```

- Run from the package directory on a supported Unix host with a matching backend and dev debug assertions enabled. `--bin` selects a binary and `--` forwards application arguments.
- Use short, self-contained Rust functions with primitive integer types through 64 bits, `usize`, `isize`, `bool`, `f32` or `f64`. Keep persistent state and side effects in the host. The edited module compiles in isolation using the package's Rust edition and `core`. It has no access to the rest of your application, Cargo features or external libraries.
- The driver only watches `src/hot.rs`. Restart manually for host, dependency, visibility or signature changes. A failed compile or incompatible module leaves the current version active. A trap, a checked arithmetic failure or an execution limit rolls the module back one version, with the original native functions as fallback. Restoring the original file selects the native functions again.
- Edited functions run in Whizzler’s interpreter with a limit of 100,000 instructions and 64 call frames per invocation. This favors quick iteration on small functions. Ordinary builds run native code and builds without debug assertions omit dispatch.

#### Benchmark

From the repository root, `python3 bench/live_reload.py --compare --modules --automatic --large` measures saves through the first changed output on temporary copies of the examples. It checks process identity, state continuity, rejection, rollback and clean source trees. It exercises a selected function next to Unix-only code and edits 1,024 generated lookup rules across eight Rust files with and without the explicit integration. The timed edits exclude startup.

---

## Whole-Build Replay & Caches

- **Whole-build replay** ([cast/](../crates/whizzler-depot/src/cast/)) checks a clean checkout against a recorded build, including its configuration, toolchain, environment and input files. On a hit, Whizzler clones or copies the recorded top-level artifacts into the profile directory, such as `target/debug/` or `target/release/`. A detached recorder process normally records successful builds into `<depot>/ed1/casts/`. Set `WHIZZLER_REPLAY=0` to disable replay or `WHIZZLER_REPLAY_SYNC=1` to record synchronously.
- **Per-unit reuse** ([depot_route.rs](../crates/whizzler-cargo-driver/src/rustcwrap/depot_route.rs), [hoard.rs](../crates/whizzler-depot/src/hoard.rs), [restock.rs](../crates/whizzler-depot/src/restock.rs)) lets Cargo builds reuse cached files. Eligible executable build scripts and dynamic libraries use hard links; on same-device non-CoW Unix filesystems (such as Linux `ext4`), immutable `.rlib`, `.rmeta`, and `.a` artifacts are stored bare (`0o444`) and hard-linked across worktrees in both unit restore and whole-build replay (`WHIZZLER_STORE_HARDLINK=0` disables), while `rustcwrap` unlinks existing `0o444`/shared outputs before recompiling. On CoW filesystems (APFS, btrfs, XFS, ReFS), the depot uses copy-on-write reflinks; executables and cross-device/Windows NTFS outputs fall back to copy (with LZ4 depot packing). On a Rust unit miss, the wrapper tries `whizzlerd-v2` and can launch `rustc` directly if the daemon is unavailable.
- **Workspace relocation:** Workspace roots are remapped to `/whizzler-workspace` in keys and debug info so separate git worktrees share compiled crates (`WHIZZLER_REMAP_OFF=1` disables).
- **Build-script & native C/C++ caches:** on Unix, `build.rs` `OUT_DIR` outputs and `cargo:` directives are cached automatically under `<depot>/ed1/yields/` (`WHIZZLER_BUILD_SCRIPT_CACHE=0` disables). C/C++ objects compiled by build scripts are cached under `<depot>/ed1/natives/` (following `WHIZZLER_STORE` and the pins like the main depot) or delegated to `ccache` when it qualifies (`WHIZZLER_CC_OFF=1` or `--uncached` disables; `WHIZZLER_CC_BUILTIN=1` forces the built-in cache). On Apple Silicon macOS, generated `tree-sitter` `parser.c` files (ABI v13–v15) are accelerated automatically on the Metal GPU via the resident `metal-tscc` daemon, failing closed transparently to `clang` on all other C/C++ files or unsupported flags (`WHIZZLER_CC_METAL=0` disables; `WHIZZLER_CC_METAL_BIN` overrides the helper binary path).
- **Multi-build CPU scheduler (`crates/whizzler-cargo-driver/src/budget/seats.rs`):** Coordinates `-j` and `-Zthreads` across concurrent `whizzler` builds on the same machine via lock slots in `$WHIZZLER_HOME/coord/lanes/` (`WHIZZLER_CPU_SHARING_OFF=1` disables).
