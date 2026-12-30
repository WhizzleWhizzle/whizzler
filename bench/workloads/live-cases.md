# Warm live edit cases

Use Rust 1.101.0 and standard dev `whizzler live --patch --locked --offline`.
Copy each fixture to a fresh directory with its lockfile, fetch dependencies
once and launch with the indicated binary. Keep that target warm through the
case. Never edit a running developer's checkout. Alternate the two source
values for 100 saves after warm-up, including undo. When comparing distinct
revisions use the previous acknowledged result as the starting point.

| Case | Workload and input | Change | Required observation |
| --- | --- | --- | --- |
| CLI | live-apps, live-cli, send `2` | cli/src/price.rs, 2301 ↔ 2302 | Same PID, next sequence, 4703 ↔ 4704 |
| Library | live-apps, live-cli, send `2` | rates/src/lib.rs, 1201 ↔ 1202 | Same PID, next sequence, 4703 ↔ 4705 |
| Async | live-apps, live-http, GET /quote/2 | http/src/delivery.rs, 3401 ↔ 3402 | Same PID and address, next sequence, 5803 ↔ 5804 |
| Mounted action | live-egui, pass `-- --headless`, send `click` | src/action.rs, count + 1 ↔ count + 2 | Same PID and retained count, add 1 ↔ 2 |
| Completed command | live-apps, live-cli, pass `-- --once 2` | Same CLI change | New run, sequence 1, 4703 ↔ 4704, successful exit |
| Desktop restart | live-egui, pass `-- --headless` | src/main.rs, initial count 0 ↔ 10, change `let mut count = 0;` | New PID, expected initial title, responsive click |

The desktop restart must require startup work. Also change a watched
non-Rust input in the same save batch to force the restart route, since the
mounted closure can outlive its constructor. Use the eframe desktop build on
both platforms as the portable comparison. Record its cold build graph,
executable size and warm edit cost alongside Pulse before treating them as
comparable. A headless response establishes egui behavior only.

On macOS also copy NSH Pulse with its sibling nsh dependency at
`a746da596ba0c857ee81d74063a0c0f957e10adf`. The Pulse lockfile SHA-256 is
`7944c709a98c3330963f4d507c3d0fc1da9bc38ccd3495479b22ed729e7e6158`.
Use `nsh-pulse` and change the interval in src/cadence.rs from 120 to 90 and
back. Check the next tick on stderr and keep the PID. Allow an in-flight
tick to finish. For restart, change the watched README and exercise Pause
in the replacement window. Record unobservable readiness as a missed target.
Keep external GitHub request time outside the local response measurement.

For each platform and case, time from save to the first correct invocation
or externally observed replacement behavior. Report the 95th sorted time,
with timeouts and unverified readiness at infinity. Require every result
to be correct. Unexpected restarts fail patch cases. Report command reruns,
bursts, concurrent requests, failed edits and optional warm modes separately.
For the concurrent HTTP case, follow the held-request sequence in
[live-apps](live-apps/README.md).

## Running the measurements

Run from the repository root with a matching driver, daemon, backend and core.
Set `WHIZZLER_HOME` to an isolated directory for the run. The harness creates a
new worktree copy for each case and keeps the same target through both warm-up
edits and all measured saves. It emits one JSON object per case on stdout.

```sh
python3 bench/live_warm.py --trace --samples 3 --case cli
python3 bench/live_warm.py --case pulse --case pulse-restart --pulse-root /path/to/pinned/copies
python3 bench/live_warm.py
python3 bench/test_live_recovery.py
python3 bench/test_live_http.py
python3 bench/test_live_egui.py
```

On POSIX, `test_live_recovery.py` checks that a successor sending EOF
after `HELLO` but before `READY` leaves the active CLI's PID and sequence
intact through the next edit and undo.

For an optional cooperative restart diagnostic, first cache the dependencies
of `live-egui` and `whizzler-live` for offline use. Run
`WZ_LIVE_EGUI_HANDOFF=1 python3 bench/test_live_egui.py LiveEguiTests.test_cooperative_restart`.
Only the disposable copy adds `whizzler-live` and signals `READY` after a
successful click. Set `WZ_LIVE_EGUI_HANDOFF_SAVES=100` (and optionally
`WZ_LIVE_EGUI_HANDOFF_OUT=<path>`) to time 100 warm alternating restarts after
two warm-ups with verified `handoff READY`, old-PID retirement, and a real
post-cutover stdin `click` inside a single shared save deadline. The diagnostic
unsets `DISPLAY`/`WAYLAND_DISPLAY`, runs strictly `-- --headless`, records
case `restart-cooperative` (rejected by `bench/live_report.py`), and never
modifies the frozen noncooperative acceptance workload.

The headless restart probe waits for the old PID to exit before sending
exactly one `click` because both processes share stdin. The wait and response
count toward `ms` within the original save deadline. An unverified switch
remains a readiness miss even when the click succeeds.

The default cases are CLI, library, HTTP, headless egui and egui restart.
The optional macOS Pulse root contains sibling `nsh-pulse/` and `nsh/` trees
at the versions above. Pulse runs with a temporary HOME, opens its own window
and can fetch public releases. Its first changed tick is a conservative bound
on when the new cadence became callable. The timer can delay that observation.
The macOS restart probe uses existing Accessibility access to press Pause
once in the disposable successor. It checks the session, staged path, PID,
window, button and Paused label. It never requests permission. A missing
transition or an unverified driver handoff counts as a readiness miss.

`status_ms` ends at the driver's acknowledgement or switch. `ms` includes the
first correct response. For Pulse, `visible_ms` records receipt of the tick
and `interactive_ms` records the observed Pause response on restart.
Nested `stages_us` overlap, so do not sum them. The trace run checks stage
coverage independently of gate timing. A null percentile means the run was
incomplete or the requested rank landed on a miss. Wrong responses or an
unexpected restart, including during warm-up, invalidate the whole run.
The summary separates `diagnostics` for measured saves from `warmup_diagnostics`.
Each shows route counts, refusal reasons and observations for each available
clock. These observations include unverified switches, so use the top-level
`p95_ms` and `passed` in the summary to judge the gate.
Inspect `before` and `after` for per-process RSS and accumulated CPU time.
These snapshots exclude compiler workers and identify replacements by PID.
`startup_ms` includes the initial build and first response in the fresh copy.
`workspace_packages` counts distinct normal and build dependencies including
workspace roots from Cargo's resolved tree. Executable sizes are in bytes.

## Comparing hosts

Keep the untraced 100-save JSONL output from the same build on each native
host. Include the two Pulse cases on macOS. Run the following from the root
with the files from the two hosts, omitting traced or emulated runs.

```sh
python3 bench/live_report.py macos.jsonl pulse.jsonl linux.jsonl
```

The report checks the two warm-ups, revision order, PID continuity, route,
readiness and per-case latency from the rows. It lists missing cases when
given a partial run. Exit 0 means every required case passed, 1 means failed
or missing evidence, and 2 means invalid input such as duplicate cases.
Host labels come from the OS. Confirm native execution and matching builds
separately. Keep the burst, failure and overlapping-request tests separate.

The report shows how many of the 100 planned saves produced the expected
response through the expected route within five and ten seconds. A Pulse
restart needs a confirmed Pause action after both the switch and the startup
tick. A tick alone earns no credit.

Observed p50 and p95 use the 50th and 95th fastest correct responses out of
100 planned saves, including responses after an unverified switch. A dash
means too few responses reached that rank. For an interrupted run, compare
coverage with the recorded count. For example, 98 confirmed actions and
one failed save give 98/100 coverage and 99/100 recorded. The individual
clock summaries describe only the available samples for each clock.

The strict comparison still requires a complete run and a p95 below one
second for patches or three seconds for verified restarts. An unverified
switch counts as a miss here even if the replacement responds to a click.
