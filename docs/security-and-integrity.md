# Security & Integrity

`whizzler` shares compiled artifacts across workspaces, optionally fetches units from upstream mirrors, and loads a native codegen plugin into `rustc`. Every caching and patching layer is designed to **fail closed**—a damaged, tampered, or untrusted artifact is rejected and compiled fresh.

---

## Shared Store Integrity

Artifacts live in a content-addressed depot (`ed1/bare/<shard>/<sha256>`, or LZ4-compressed under `ed1/squeezed/<shard>/<sha256>` on copy-only filesystems; `<shard>` is the first three hex digits). Each unit entry (`ed1/ledger/`) records exact SHA-256 digests and byte sizes of its outputs and ends in a SHA-256 seal over the whole entry; an entry with a bad seal, unknown records or trailing bytes is ignored.

- **Checked before restore:** Every restored output must be a regular file of the recorded size. Copies (and every restore on non-Unix hosts) are also re-hashed; copy-on-write clones and hard links on Unix are checked by size only unless `WHIZZLER_STORE_VERIFY=1` is set, which re-hashes every object read and quarantines damaged ones. Missing, truncated, or modified entries fail closed as cache misses.
- **Copy-on-write isolation:** Artifacts enter and leave `target/` via APFS `clonefile` (macOS), reflinks (`FICLONE` on Linux), or copies—post-build tools (`strip`, `codesign`, `chmod`) never mutate shared depot objects, which are stored read-only (`0444`, or `0555` for executables). Immutable macOS build-time executables (`build-script-*`, `*.dylib`) are hardlinked read-only (`0555`) to preserve `syspolicyd` scan caches (`WHIZZLER_STORE_NO_CLONE=1` copies instead).
- **Generic cache verification:** Entries under `ed1/mono/` carry a 32-byte `blake3` integrity header and are written atomically via temp-file + rename; corrupt entries fall back to fresh codegen.
- **Auditing & quarantine:** `whizzler depot audit` re-hashes every object and checks every unit entry, replay record and build-script entry (including each build-script snapshot file's hash) in the main depot and the C/C++ cache, moving damaged entries, symlinks, or stray files to `<depot>/ed1/sickbay/` (`--report-only` reports without moving).

### Filesystem & Path Hardening

- Directories the depot creates are `0700` (owner-private); entries, records and lock files are created `0600` with `O_EXCL` and `O_NOFOLLOW`. New entries are staged under a temporary name (mostly in `ed1/dock/`) and atomically renamed (or, for objects, hard-linked) into place, so readers never see a partial entry.
- The configured depot root may itself be a symlink and is resolved once; below it, no path component is ever followed as a symlink (on Unix every walk descends with `openat(O_NOFOLLOW)`, and clones use `CLONE_NOFOLLOW` on macOS).
- Every entry writer takes an exclusive, non-blocking per-entry lock in `ed1/latches/`; if another build holds it, that entry is simply not cached this time.
- Unit keys and object digests must be strictly lowercase hex and sit in the right shard, preventing path traversal outside shard directories.

### Depot Config Trust Boundary

Depot pins (`everywhere` and `by_project`) are loaded **only** from the pin book `$WHIZZLER_HOME/depot-pins.json`—never from repository-local files. Ignoring repo-local config prevents an untrusted checkout from redirecting builds to a poisoned depot or pointing `depot trim` at arbitrary paths. A `config.toml` from an older whizzler is never parsed.

The pin book is ignored (falling back to `$WHIZZLER_HOME/depot` with a warning) unless:
- `WHIZZLER_HOME` is an absolute path.
- The pin book opens with `O_NOFOLLOW` as a regular file of at most 1 MiB that is valid UTF-8 and valid JSON.
- On Unix: the file has one link (`nlink == 1`), is owned by `geteuid()` and is not group/world-writable (`mode & 0o022 == 0`), and its directory is owned by `geteuid()` and not group/world-writable.

### Upstream Mirrors (`WHIZZLER_UPSTREAM_STORE`)

Every object fetched from another depot directory or an HTTP/HTTPS server (`whizzler depot share`) is SHA-256 verified against its name before ingest, and every fetched unit entry must carry a valid seal. Because entries are not cryptographically signed, only point `WHIZZLER_UPSTREAM_STORE` at mirrors you control. `whizzler depot share` serves only regular files inside the depot, never follows symlinks, and serves only unit entries and objects.

---

## Store Key Closure

A unit's key hashes every input that affects `rustc`'s output:
- `rustc` identity (`rustc -vV` output and path) and the backend ID (a content hash of `librustc_codegen_whizzler_v2`), or `llvm`.
- Compiler flags, `RUSTFLAGS`, and tracked Cargo environment variables.
- Content hashes of every source file `rustc` read and every `env!` variable queried.
- A tree hash of `OUT_DIR` with the build script's `cargo:` directives, and content-derived identities of every `--extern` dependency across the transitive graph.

A link unit is stored only when every dependency has a known unit identity, and units with untracked build inputs are never stored. As with Cargo fingerprints, keys cannot observe undeclared filesystem reads, network calls, or wall-clock reads inside `build.rs` or proc-macros.

---

## Plugin & Daemon Trust

- **Backend plugin ownership:** `whizzler` loads `librustc_codegen_whizzler_v2` only if the dylib and every parent directory are owned by the current user or `root` and are not group/world-writable (sticky directories such as `/tmp` are allowed, and so is group write for group `0`). `WHIZZLER_PLUGIN_ALLOW_UNTRUSTED=1` overrides the check with a warning. `whizzler checkup` reports an untrusted plugin as `fail` (`warn` with the override).
- **Daemon isolation:** `whizzlerd-v2` sockets, lockfiles, token files and identity stamps live in owner-private `$WHIZZLER_HOME/crew/` (sockets move to `/tmp/wz-crew-<uid>/` or under `$TMPDIR` when paths exceed Unix socket limits). On Unix, each worker binds an `AF_UNIX` `0600` socket under `umask(0o077)` paired with a `0600` `<socket>.token` file; on Windows, each worker binds loopback TCP (`127.0.0.1:<port>`) paired with a `<port> <token>` endpoint file holding a 256-bit OS CSPRNG hex token. Every connection must authenticate with `AUTH <token>` within a 5 s deadline before control or compile requests are accepted. The launcher marks every inherited FD `> 2` close-on-exec before starting a worker, so workers never hold Cargo's jobserver pipes or scheduler locks. Clients check each worker's identity (which includes the claimed depot root) before use, connects and control probes time out after 2 s, and `whizzler kit deploy`, `whizzler kit upgrade` and `whizzler pool shutdown` stop running workers and remove their sockets, token files and identity stamps.

---

## Binary Mitigations & Debug Info
| Hardening Control | Implementation |
| :--- | :--- |
| Non-executable stack | ELF objects emit an empty `.note.GNU-stack` section. |
| PIE, RELRO, `/NXCOMPAT`, `/DYNAMICBASE` | Applied by `rustc`'s link step identically to LLVM. |
| Integer overflow & debug assertions | Lowered from `rustc` MIR as usual. |
| `-Z stack-protector=strong` / `all`, `-C control-flow-guard`, `-Z cf-protection`, `-Z branch-protection`, `-Z sanitizer` | Not yet implemented in the clean-room v2 backend; use `whizzler build --codegen llvm`. |

### Debug Info (DWARF v4/v5 & CodeView C13)

With `-Cdebuginfo`, [`v2/crates/wz-mir/src/debuginfo.rs`](../v2/crates/wz-mir/src/debuginfo.rs) records deduplicated source files, lexical scopes, instruction source locations, debug variables, and variable bindings in a per-CGU side table consumed by `wz-obj`. For ELF and Mach-O (`__DWARF`), `wz-obj` ([`v2/crates/wz-obj/src/dwarf.rs`](../v2/crates/wz-obj/src/dwarf.rs)) emits DWARF v4/v5 `.debug_line`, `.debug_info`, `.debug_abbrev`, `.debug_str`, and `.debug_ranges`/`.debug_rnglists`; for PE/COFF, `wz-obj` ([`v2/crates/wz-obj/src/codeview.rs`](../v2/crates/wz-obj/src/codeview.rs)) emits Microsoft CodeView C13 `.debug$T` and `.debug$S` streams. Both cover subprogram, formal parameter, local variable, type, and line/scope metadata.
