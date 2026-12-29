# Mounted egui counter

Run `cargo run --locked` for the native window. Click **Increment** or press
Space. Both inputs use the action that was mounted at startup. The title
contains the current count and process ID.

For repeatable checks, run the following in a disposable copy of this crate.

```sh
whizzler live --patch --locked --offline --bin live-egui -- --headless
```

The headless path sends real pointer and key events through the same egui
view and reads its title after each frame. It does not open a native window.
Send one command per line. Wait for each response before the next command.

| Action | Frame | Expected count |
| --- | ---: | ---: |
| Start | 0 | 0 |
| `click` | 1 | 1 |
| `space` | 2 | 2 |
| Change `count + 1` to `count + 2` in `src/action.rs`, then send `idle` | 3 | 2 |
| `click` | 4 | 4 |
| `space` | 5 | 6 |

Every response must carry the original PID in the frame and title.
A reset count or a replacement process fails the patch case.
