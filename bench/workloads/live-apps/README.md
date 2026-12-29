# Live quote workloads

From a disposable copy of this directory run `cargo fetch --locked` then
`whizzler live --patch --locked --offline --bin live-cli` or substitute
`live-http`. Both use dev defaults. Prices are integer cents.

CLI prints `ready PID`. Send unsigned units per line, then `quit`.
`cargo run --locked --bin live-cli -- --once 2` emits only `frame PID 1 4703`.
HTTP prints `ready PID 127.0.0.1:PORT`. GET /quote/2 returns `frame PID 1 5803`.
Sequence numbers count accepted quotes per process, starting at 1.

Edit one literal from baseline. Expected totals for two units are below.

| File | Function | Edit | CLI | HTTP |
| --- | --- | --- | --- | --- |
| cli/src/price.rs | pickup | 2301 → 2302 | 4704 | — |
| http/src/delivery.rs | quote | 3401 → 3402 | — | 5804 |
| rates/src/lib.rs | subtotal | 1201 → 1202 | 4705 | 5805 |

For the handler edit start GET /hold/2 on a fresh server. Wait for stdout
`held PID 1`, save, then GET /quote/2 on another connection after publication.
Expect `frame PID 2 5804`. POST /release returns `released` and the first
request must finish with `frame PID 1 5803`. A changed PID, new address or
reset sequence indicates a restart.
