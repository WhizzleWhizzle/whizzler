# Hot-Reloading Rust in Debug (`whizzler live --patch`)

[← Back to main README](../README.md) · [Technical reference](usage-and-store.md#keeping-a-dev-app-running-with-whizzler-live---patch)

Edit your Rust code, hit **Save**, and see the new behavior in your running app—without restarting the process, losing in-memory state, or editing `Cargo.toml`.

---

## What is hot reload? (The 30-second version)

Normally in Rust, when you tweak a line of code in a web server, CLI, or desktop app, you have to:

1. Hit `Ctrl+C` to kill your running app.
2. Wait for `cargo run` to rebuild and relink.
3. Start the app again and get back to the screen, request, or state you were testing.

With **`whizzler live --patch`**, you start your app **once**:

- **Small code edits (function bodies) — ~0.2–0.5 seconds:** Whizzler compiles just what changed and updates your running app in place. Your process stays alive (same PID), your in-memory variables stay intact, and open connections stay connected.
- **Bigger edits (struct layouts, signatures, `Cargo.toml`, or startup code) — ~2–3 seconds (not minutes):** Whizzler tells you it needs a full restart, incrementally rebuilds the new binary in the background while the old app keeps running (reusing cached dependencies, so even a 117–195 crate desktop app rebuilds in ~2 seconds instead of a cold build), and swaps it in once the new binary is ready.
- **Typos and compile errors:** Your running app does **not** crash. Whizzler shows the compiler error, keeps the last working version running, and tries again the next time you save.

You do **not** need to add any crate, macro, or config to your project. Normal `cargo build` and `--release` builds are completely unaffected.

### How fast is it? (Measured warm saves)

Measured across 100 warm saves per app on macOS Apple Silicon (Rust `1.101.0`, dev profile, build 22; native Linux x86-64 measurements pending):

| What you edited | Route | Typical (median) | 95th percentile (p95) | Keeps state? |
|---|---|---:|---:|---|
| CLI function (`live-cli`, 40 crates) | In-place patch | **215 ms** | 249 ms | Yes |
| Shared workspace library (`rates`) | In-place patch | **211 ms** | 248 ms | Yes |
| Tokio/Axum HTTP handler (`live-http`, 40 crates) | In-place patch | **361 ms** | 548 ms* | Yes |
| `egui` desktop UI button (`live-egui`, 117 crates) | In-place patch | **421 ms** | 616 ms | Yes |
| Large native desktop app (NSH Pulse, 195 crates) | In-place patch | **534 ms** (driver patch) | 793 ms | Yes |
| Bigger edit on `egui` desktop app (117 crates, 199 MiB) | Background restart | **1.85–2.69 s** | 2.97 s† | Resets on swap |
| Bigger edit on NSH Pulse (195 crates, 475 MiB) | Background restart | **2.20 s** to Pause (`1.04 s` switch) | 3.00 s‡ | Resets on swap |

<sub>*Quiet repeat (`1.14 s` p95 on a heavily shared host; `100/100` under 5 s in both). †`1.85 s` median / `2.97 s` p95 (`100/100` under 5 s) with cooperative `READY` handoff; `2.69 s` median (`93/100` under 10 s) without app handoff hooks. ‡`98/100` confirmed interactive within 5 s before interruption at revision 102.</sub>

---

## 1. Setup

Hot reload runs on **macOS** and **Linux** for local development (`dev`) builds.

### Install Whizzler

```bash
curl -fsSL https://github.com/WhizzleWhizzle/whizzler/releases/latest/download/install.sh | sh
```

Check that your installation is healthy:

```bash
whizzler checkup
```

> [!NOTE]
> `whizzler live --patch` is part of the **`v1.0.6` preview on `main`**. If you installed an earlier release and `--patch` is not yet in `whizzler live --help`, build and deploy from `main` using [Build from Source](../README.md#build-from-source) (takes ~2 minutes with Rust `1.101.0`).

---

## 2. Real-World Use Case: Editing a Live Web API Without Losing State

Imagine you are building a local Axum/Tokio HTTP service that calculates order quotes and keeps an in-memory request counter (`seq`). Every time you tweak pricing logic, restarting the server resets the counter and drops active clients.

You can try this right now using the tiny runnable workspace included in this repo ([`bench/workloads/live-apps`](../bench/workloads/live-apps/README.md)).

### Step 1: Copy the example to a scratch folder

```bash
cp -R bench/workloads/live-apps /tmp/my-live-demo
cd /tmp/my-live-demo
```

### Step 2: Start the server once with hot reload

```bash
whizzler live --patch --bin live-http
```

Wait a few seconds for the initial build. When it is ready, you will see something like:

```text
Running live-http (revision 1)
ready 48210 127.0.0.1:54321
```

Write down the port (`54321` in this example) and the process ID (`48210`).

### Step 3: Call the running server

In a **second terminal**, send a request for 2 units:

```bash
curl http://127.0.0.1:54321/quote/2
```

Output:

```text
frame 48210 1 5803
```

That reads: **PID `48210`**, **request #`1`**, **total `5803` cents**.

### Step 4: Change the Rust code and save

Open `http/src/delivery.rs` in your editor and change the delivery fee from `3401` to `3402`:

```rust
// http/src/delivery.rs
let total = subtotal + 3402; // was 3401
```

Hit **Save**. Watch your first terminal—Whizzler patches the running process in place:

```text
Patched live-http (1 boundaries, 0 widened, gen 1, PID 48210 kept, 180 ms)
```

### Step 5: Call the server again (no restart!)

```bash
curl http://127.0.0.1:54321/quote/2
```

Output:

```text
frame 48210 2 5804
```

Look at all three numbers:
- **`48210`** — exact same process ID (never restarted).
- **`2`** — the in-memory request counter kept counting (`1 → 2`).
- **`5804`** — your new Rust code ran immediately.

### Step 6: Try a typo, then undo

Break `http/src/delivery.rs` on purpose (for example, delete a semicolon) and save. Whizzler prints the compiler error and leaves the app running—`curl` still returns `frame 48210 3 5804`. Now undo back to `3401` and save; the next `curl` returns `frame 48210 4 5803`.

> [!TIP]
> **Workspace libraries work the same way.** Try editing `rates/src/lib.rs` (changing `1201` to `1202`) while `live-http` is still running—Whizzler patches the library change into the same running server without restarting.

---

## 3. How to Use It on Your Own Project

Go to any existing Cargo project or workspace and replace `cargo run` with `whizzler live --patch`:

```bash
# Single-binary crate
whizzler live --patch

# Workspace or multi-binary crate
whizzler live --patch --bin my-server

# Passing arguments to your app (put them after `--`)
whizzler live --patch --bin my-server -- --port 3000 --verbose
```

### Helpful flags for everyday work

| What you want | Command |
|---|---|
| Standard hot reload (auto-restarts when needed) | `whizzler live --patch --bin my-app` |
| Ask before restarting so you don't lose unsaved state | `whizzler live --patch --ask-restart --bin my-app` |
| Approve a pending restart from a second terminal | `whizzler live --approve <TICKET>` |
| Keep a fixed port alive during full restarts (zero code changes) | `whizzler live --patch --proxy 127.0.0.1:8080 --bin my-server` |
| Pass a pre-bound socket to your server (`LISTEN_FDS`) | `whizzler live --patch --listen 127.0.0.1:8080 --bin my-server` |
| Rebuild on save without running the app | `whizzler live --no-restart` |

> [!TIP]
> When using `--proxy 127.0.0.1:8080`, Whizzler owns port `8080`, passes an ephemeral `PORT` (and `WHIZZLER_BACKEND_ADDR`) to each new server revision, waits until the new server accepts connections, and cuts traffic over with zero dropped requests.

---

## 4. What Happens When You Hit Save?

| Edit you make | What Whizzler does | Keeps in-memory state? |
|---|---|---|
| Change code inside a function (CLI, library crate, HTTP handler, or UI callback) | **Patches in place** (~210–530 ms median; `Patched ... PID kept`) | Yes |
| Edit a shared workspace library crate used by your binary | **Patches in place** across the workspace (~210 ms median) | Yes |
| Introduce a typo / compile error | Prints error; **keeps last working version running** | Yes |
| Change a `struct` layout, function signature, `Cargo.toml`, or non-Rust asset | **Escalates to True Restart** (~1.9–2.7 s median incremental rebuild in background, then swaps) | Resets on swap (unless checkpointed) |
| Edit startup code inside `main()` | **Escalates to True Restart** (~1.9–2.7 s median rebuild to re-run startup) | Resets on swap |

### Reading the terminal messages

| Message | Plain-English meaning |
|---|---|
| `Running my-app (revision 1)` | Your app built and started for the first time. |
| `Patched my-app (... PID 12345 kept, ...)` | Your edit is live in the same process. Trigger the action or request again to see it. |
| `Escalating to True Restart: <reason>` | This change can't be patched in place (Whizzler prints why). A full build is running in the background while your old app stays usable. |
| `Switched my-app to revision N ...` | The rebuilt app started and replaced the old process. |
| `build failed` / `rejected cutover` | The new build failed to compile or start. Your previous working process is still running—fix the code and save again. |

---

## 5. Three Things That Trip Up Beginners

1. **Patches take effect on the *next* call.**
   Hot reload swaps the function for future calls—it does **not** re-run `main()`, re-render an idle GUI frame until you click/interact, or rewrite an async request that is already halfway through executing.
2. **It is for debug / dev only.**
   `whizzler live --patch` runs with the dev profile. Your `--release` builds stay 100% standard native code with zero hot-reload runtime.
3. **Need to protect in-memory state during big refactors?**
   Add `--ask-restart`. Small function edits still hot-patch automatically, while bigger edits pause after building and print a one-time `whizzler live --approve <TICKET>` command so you can save your work before swapping.

---

## 6. Other `whizzler live` Modes (Quick Comparison)

If you run `whizzler live --help`, you will see a few flags. Here is when to use each one:

| Mode | Best for |
|---|---|
| `whizzler live --patch` | **Start here.** Day-to-day Rust development on CLIs, Tokio/Axum servers, workspaces, and UI apps with automatic restart fallback. |
| `whizzler live` | Always doing a background rebuild + clean restart on every save (no in-place patching). |
| `whizzler live --native` | Native function/crate reload where restarts are always manually approved via `whizzler live --native --restart <ticket>`. |
| `whizzler live --hot-file <FILE>` / `--hot-crate <DIR>` | Lightweight Wasm-sandboxed hot reload for a single standalone Rust file or portable library crate (see [`bench/workloads/live-shortcuts`](../bench/workloads/live-shortcuts)). |

For deep technical details, cooperative handoff (`whizzler-live` `HandoffSession` / `WZC1` checkpoints), and `--native` internals, see [docs/usage-and-store.md](usage-and-store.md#keeping-a-dev-app-running-with-whizzler-live---patch).
