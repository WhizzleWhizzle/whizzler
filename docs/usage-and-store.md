# Usage, Depot & Replay Guide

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

### Build Flags

whizzler removes these before `cargo` runs. They are recognized anywhere before `--`, and each value can be written `--flag value` or `--flag=value`. Every other argument is forwarded to Cargo unchanged, in order. Put `+toolchain` first to pick a rustup toolchain (`whizzler +nightly build`).

| Flag | Effect |
|---|---|
| `--codegen whizzler\|whizzler-v2\|llvm` | Backend for every unit (default `whizzler`). `--codegen whizzler` uses the clean-room v2 backend (`rustc_codegen_whizzler_v2`) by default, and `whizzler-v2` is a compatible alias (explicitly requiring the v2 plugin). Set `WHIZZLER_PLUGIN` / `WHIZZLER_V2_PLUGIN` or install it beside the executable, in the sibling lib directory, or in a backend slot. `llvm` uses rustc's LLVM backend while keeping the depot, replay and the parallel frontend. |
| `--macros whizzler\|llvm` | Backend for proc-macros and their host-side dependencies (default `whizzler` on Apple Silicon and Linux glibc, `llvm` elsewhere; a plugin that cannot be loaded falls back to LLVM). Overrides `WHIZZLER_MACRO_FORCE` / `WHIZZLER_MACRO_OFF`. |
| `--landing-pads` | Explicitly enables unwinding landing pads (handled natively by Whizzler v2 across all supported targets including `x86_64-pc-windows-msvc`; retained as a compatible flag). |
| `--uncached` | Bypass the depot (shared build store) entirely: no reuse, no whole-build replay, no fast edit and no C/C++ cache. |
| `--on-demand` | Demand-driven dev codegen (same as `WHIZZLER_DEV_LAZY=1`). |
| `--cpu adaptive\|quiet\|full\|N` | CPU budget. `adaptive` (the default) leaves cores free for interactive use, drops to `quiet` on battery, and uses every core when unattended (`CI` set or no display; SSH counts as attended); `quiet` uses a quarter of the cores at background priority; `full` uses every core; `N` uses N cores. Overrides `WHIZZLER_CPU_BUDGET`. |

Help (`whizzler help [COMMAND]` or `whizzler COMMAND --help`) prints to stdout and exits `0`; `whizzler help env` lists every environment variable. A usage error prints a `[wz error] …` line and a `[wz hint] …` line to stderr and exits `2`. A failed whizzler command exits `1`, a missing tool `127`, and Cargo's or `rustc`'s own exit codes pass through unchanged. `whizzler --version` (or `-V`) prints the version; `whizzler -vV` also lists the commit, channel, supported toolchains and host.

### Environment Variables

On/off `WHIZZLER_*` variables follow one rule: a value that is empty or `0` means off, and any other value means on. A variable that is off by default stays off when unset. Features that are on by default are turned off either with a `*_OFF` variable (`WHIZZLER_POOL_OFF`, `WHIZZLER_HOTEDIT_OFF`, `WHIZZLER_SPLICE_OFF`, `WHIZZLER_REMAP_OFF`, `WHIZZLER_CPU_SHARING_OFF`, `WHIZZLER_CC_OFF`) or by setting their own variable to `0` (`WHIZZLER_REPLAY`, `WHIZZLER_BUILD_SCRIPT_CACHE`, `WHIZZLER_FAST_DEPS`). Note that `WHIZZLER_FAST_DEPS` is parsed strictly by `wz-mir` (`0` or `false` disables; `1`, `true`, empty, or unset enables) and controls `wz-mir`'s `fast_deps` policy hook backed by `CachingMetadataLoader` + `RmetaCache` stat-validated metadata caching. Flags on the command line win over variables.

### Fail-Closed LLVM Fallback

`whizzler` automatically retries a crate with LLVM (and records it so future builds go straight to LLVM) when a target is unsupported, the plugin is missing/mismatched, a crate is a build script or proc-macro (with host macros off), or a crate hits an unsupported construct. Every such diagnostic contains `LLVM fallback`, for example ``[wz warn] LLVM fallback for `<crate>`: the whizzler plugin crashed (…)``. With `WHIZZLER_STRICT=1` the build fails instead of falling back (`[wz error] LLVM fallback refused for <crate>: …`, exit `1`).

---

## Built-In Commands

### `whizzler timeline`

Runs a build and reports where the time went, crate by crate: depot hits, frontend/opt/codegen/link phases, C/C++ cache hits, parallelism, and critical path. Options come first; the Cargo command (default `build`) and its arguments follow. `--render` reports from a kept log instead of building.

```sh
whizzler timeline [--format text|json|html] [-o FILE] [--limit N] [--keep-log FILE | --render FILE] [CARGO-CMD [ARGS...]]
```

`--format html` writes a self-contained timeline report (to stdout unless `-o FILE` is given), for example `whizzler timeline --format html -o timeline.html build --release`.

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
- `whizzler live [--debounce DURATION] [--no-restart] [RUN-ARGS...] [-- APP-ARGS...]`: works like `cargo run` with the same arguments, then reruns it after each saved change settles (`--debounce` or `WHIZZLER_LIVE_DEBOUNCE`, default `150ms`), so fast edit applies whenever it can, and restarts the program. `--no-restart` only rebuilds. It polls the workspace member directories, `Cargo.toml` and `Cargo.lock` every 200 ms, skipping `target/` and `.git/`. Running processes are restarted, not patched in place. Unix only.

---

## Whole-Build Replay & Caches

- **Whole-build replay** ([cast/](../crates/whizzler-depot/src/cast/)) checks a clean checkout against a recorded build, including its configuration, toolchain, environment and input files. On a hit, Whizzler clones or copies the recorded top-level artifacts into the profile directory, such as `target/debug/` or `target/release/`. A detached recorder process normally records successful builds into `<depot>/ed1/casts/`. Set `WHIZZLER_REPLAY=0` to disable replay or `WHIZZLER_REPLAY_SYNC=1` to record synchronously.
- **Per-unit reuse** ([depot_route.rs](../crates/whizzler-cargo-driver/src/rustcwrap/depot_route.rs), [hoard.rs](../crates/whizzler-depot/src/hoard.rs), [restock.rs](../crates/whizzler-depot/src/restock.rs)) lets Cargo builds reuse cached files. On macOS, eligible executable build scripts and dynamic libraries can use hard links. The depot otherwise tries a filesystem clone and falls back to a regular copy. On a Rust unit miss, the wrapper tries `whizzlerd-v2` and can launch `rustc` directly if the daemon is unavailable.
- **Workspace relocation:** Workspace roots are remapped to `/whizzler-workspace` in keys and debug info so separate git worktrees share compiled crates (`WHIZZLER_REMAP_OFF=1` disables).
- **Build-script & native C/C++ caches:** on Unix, `build.rs` `OUT_DIR` outputs and `cargo:` directives are cached automatically under `<depot>/ed1/yields/` (`WHIZZLER_BUILD_SCRIPT_CACHE=0` disables). C/C++ objects compiled by build scripts are cached under `<depot>/ed1/natives/` (following `WHIZZLER_STORE` and the pins like the main depot) or delegated to `ccache` when it qualifies (`WHIZZLER_CC_OFF=1` or `--uncached` disables; `WHIZZLER_CC_BUILTIN=1` forces the built-in cache).
- **Multi-build CPU scheduler (`crates/whizzler-cargo-driver/src/budget/seats.rs`):** Coordinates `-j` and `-Zthreads` across concurrent `whizzler` builds on the same machine via lock slots in `$WHIZZLER_HOME/coord/lanes/` (`WHIZZLER_CPU_SHARING_OFF=1` disables).
