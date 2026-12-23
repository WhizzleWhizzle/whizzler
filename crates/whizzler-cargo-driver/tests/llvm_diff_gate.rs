//! End-to-end differential parity gate comparing LLVM (`-O2`) against the
//! whizzler codegen backend (`-Zcodegen-backend=...`) with per-pass IR
//! verification (`WHIZZLER_VERIFY_EACH_PASS=1`) enabled across opt levels.
use std::{
    env,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    process::{self, Command},
    sync::atomic::{AtomicUsize, Ordering},
    thread,
};
/// Captured process result from executing a compiled test binary.
struct RunOutcome {
    exit_code: i32,
    stdout: String,
    stderr: String,
} // RunOutcome
/// Resolves the `rustc` driver executable, respecting `RUSTC` if configured.
fn rustc_driver() -> String {
    env::var("RUSTC").unwrap_or_else(|_| String::from("rustc"))
} // rustc_driver
/// Returns whether `driver` reports a nightly/dev `rustc` release.
fn rustc_is_nightly(driver: &str) -> (bool, String) {
    let Ok(out) = Command::new(driver).arg("-vV").output() else {
        return (false, format!("{driver} (unavailable)"));
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let release = text
        .lines()
        .find_map(|l| l.strip_prefix("release: "))
        .unwrap_or("unknown")
        .trim()
        .to_string();
    let is_nightly = out.status.success() && (release.contains("nightly") || release.contains("-dev"));
    (is_nightly, release)
} // rustc_is_nightly
/// Finds the compiled `librustc_codegen_whizzler_v2` shared library next to the CLI binary,
/// under `CARGO_TARGET_DIR` / `v2/crates/wz-mir/target`, or via `WHIZZLER_BACKEND_PLUGIN` /
/// `WHIZZLER_PLUGIN` / `WZ_GATE_PLUGIN`. Returns `None` when unset and not staged alongside
/// `whizzler` or when running under a non-nightly default `rustc` (e.g. during a default
/// stable `cargo test --workspace`).
fn find_backend_plugin(driver: &str) -> Option<PathBuf> {
    for var in ["WHIZZLER_BACKEND_PLUGIN", "WHIZZLER_PLUGIN", "WZ_GATE_PLUGIN"] {
        if let Ok(path) = env::var(var)
            && !path.is_empty()
        {
            let explicit = PathBuf::from(path);
            assert!(
                explicit.is_file(),
                "{var}={} does not exist",
                explicit.display()
            );
            return Some(explicit);
        }
    }
    let (is_nightly, release) = rustc_is_nightly(driver);
    if !is_nightly {
        eprintln!(
            "skipping llvm_diff_gate: active rustc ({release}) is not nightly; \
             run with cargo +nightly-2026-11-13 test -p whizzler-conductor --test llvm_diff_gate"
        );
        return None;
    }
    let bin_path = PathBuf::from(env!("CARGO_BIN_EXE_whizzler"));
    let profile_root = bin_path.parent().expect("whizzler binary lacks parent directory");
    let dylib = format!("{}rustc_codegen_whizzler_v2.{}", env::consts::DLL_PREFIX, env::consts::DLL_EXTENSION);
    let mut candidates = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !candidates.contains(&p) {
            candidates.push(p);
        }
    };
    push_unique(profile_root.join(&dylib));
    if let Ok(custom_target) = env::var("CARGO_TARGET_DIR")
        && !custom_target.is_empty()
    {
        let base = PathBuf::from(custom_target);
        push_unique(base.join("release").join(&dylib));
        push_unique(base.join("debug").join(&dylib));
    }
    if let Some(target_dir) = profile_root.parent() {
        push_unique(target_dir.join("release").join(&dylib));
        push_unique(target_dir.join("debug").join(&dylib));
    } // if target_dir
    if let Some(repo_root) = Path::new(env!("CARGO_MANIFEST_DIR")).parent().and_then(Path::parent) {
        let v2_target = repo_root.join("v2").join("crates").join("wz-mir").join("target");
        push_unique(v2_target.join("release").join(&dylib));
        push_unique(v2_target.join("debug").join(&dylib));
    }
    let found = candidates.iter().find(|candidate| candidate.is_file()).cloned();
    if found.is_none() {
        eprintln!(
            "skipping llvm_diff_gate: missing whizzler backend plugin (looked in {}; \
             compile `v2/crates/wz-mir` or set WHIZZLER_BACKEND_PLUGIN)",
            candidates.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
        );
    }
    found
} // find_backend_plugin
/// Runs a compiled binary and captures exit status together with stdout/stderr text.
fn exec_binary(exe: &Path) -> RunOutcome {
    let res = Command::new(exe)
        .output()
        .unwrap_or_else(|e| panic!("could not launch {}: {e}", exe.display()));
    RunOutcome {
        exit_code: res.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&res.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&res.stderr).into_owned(),
    } // RunOutcome
} // exec_binary
/// Temporary workspace driver for compiling and diffing standalone Rust programs.
struct ParityRunner {
    driver: String,
    plugin: PathBuf,
    scratch_dir: PathBuf,
} // ParityRunner
impl ParityRunner {
    fn open(prefix: &str) -> Option<Self> {
        let driver = rustc_driver();
        let plugin = find_backend_plugin(&driver)?;
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let scratch_dir = env::temp_dir().join(format!(
            "whz-diff-gate-{prefix}-{}-{seq}",
            process::id()
        ));
        let _ = fs::remove_dir_all(&scratch_dir);
        fs::create_dir_all(&scratch_dir).expect("create parity gate scratch directory");
        Some(Self { driver, plugin, scratch_dir })
    } // open
    fn build_bin(&self, rs_path: &Path, bin_path: &Path, opt_level: &str, whizzler: bool) -> Result<(), String> {
        let mut proc_cmd = Command::new(&self.driver);
        proc_cmd.args(["--edition", "2024", "-C", &format!("opt-level={opt_level}")]);
        // x86_64-pc-windows-msvc whizzler omits __CxxFrameHandler3 unwind pads;
        // build both sides with panic=abort so panic parity compares cleanly.
        if cfg!(all(windows, target_env = "msvc")) {
            proc_cmd.args(["-C", "panic=abort"]);
        }
        if whizzler {
            proc_cmd.env("WHIZZLER_VERIFY_EACH_PASS", "1");
            proc_cmd.arg(format!("-Zcodegen-backend={}", self.plugin.display()));
        } // if whizzler
        proc_cmd.arg(rs_path).arg("-o").arg(bin_path);
        let out = proc_cmd.output().expect("invoke rustc driver");
        if out.status.success() {
            Ok(())
        } else {
            Err(String::from_utf8_lossy(&out.stderr).into_owned())
        } // if success
    } // build_bin
    fn check_case(&self, label: &str, src: &str, opt_levels: &[&str]) {
        let rs_path = self.scratch_dir.join(format!("{label}.rs"));
        fs::write(&rs_path, src).expect("write parity test source");
        let ref_bin = self.scratch_dir.join(format!("{label}_ref{}", env::consts::EXE_SUFFIX));
        if let Err(err_log) = self.build_bin(&rs_path, &ref_bin, "2", false) {
            panic!("{label}: reference LLVM -O2 build failed:\n{err_log}\n=== source ===\n{src}");
        } // if ref err
        let expected = exec_binary(&ref_bin);
        for &lvl in opt_levels {
            let cand_bin = self.scratch_dir.join(format!("{label}_whz_o{lvl}{}", env::consts::EXE_SUFFIX));
            if let Err(err_log) = self.build_bin(&rs_path, &cand_bin, lvl, true) {
                panic!("{label} (-O{lvl}): whizzler build failed:\n{err_log}\n=== source ===\n{src}");
            } // if whz err
            let actual = exec_binary(&cand_bin);
            assert_eq!(
                (actual.exit_code, &actual.stdout),
                (expected.exit_code, &expected.stdout),
                "{label} (-O{lvl}): differential mismatch vs LLVM -O2\n  LLVM     code={} out={:?} err={:?}\n  whizzler code={} out={:?} err={:?}\n=== source ===\n{src}",
                expected.exit_code, expected.stdout, expected.stderr,
                actual.exit_code, actual.stdout, actual.stderr
            );
        } // for lvl
    } // check_case
} // impl ParityRunner
impl Drop for ParityRunner {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.scratch_dir);
    } // drop
} // impl Drop
#[test] fn llvm_regression_parity() {
    let Some(runner) = ParityRunner::open("regressions") else { return };
    let suite: &[(&str, &str, &[&str])] = &[
        (
            "small_switch_membership",
            r#"
#[inline(never)]
fn classify(x: u8, hits: &mut usize) -> [bool; 9] {
    [
        matches!(x, 213),
        matches!(x, 0 | 2 | 1),
        matches!(x, 255 | 253 | 254),
        matches!(x, 129 | 128 | 127),
        matches!(x, b'a' | b'A'),
        matches!(x, 0 | 255),
        matches!(x, 19 | 122 | 241),
        !matches!(x, 2 | 59 | 254),
        match x { 4 | 15 | 242 => { *hits += 1; true }, _ => false },
    ]
}
#[inline(never)]
fn count(bytes: &[u8]) -> usize {
    bytes.iter().filter(|&&x| matches!(x, 5 | 80 | 255)).count()
}
#[inline(never)]
fn reductions(bytes: &[u8], seed: u64, key: u8) -> (u64, usize, usize, usize) {
    let sum = bytes.iter().fold(seed, |s, &x| s.wrapping_add(u64::from(x)));
    let digits = bytes.iter().filter(|x| x.is_ascii_digit()).count();
    let unequal = bytes.iter().filter(|&&x| !matches!(x, 5 | 80 | 255)).count();
    let signed = bytes.iter().filter(|&&x| (x as i8) < key as i8).count();
    (sum, digits, unequal, signed)
}
#[inline(never)]
fn xor_bit_distance(bytes: &[u8], pattern: u64) -> u64 {
    let mut bits = 0u64;
    for chunk in bytes.chunks_exact(8) {
        let word = u64::from_le_bytes(chunk.try_into().unwrap());
        bits += u64::from((word ^ pattern).count_ones());
    }
    bits
}
#[inline(never)]
fn raw_popcnt(bytes: &[u8]) -> u64 {
    let mut bits = 0u64;
    for chunk in bytes.chunks_exact(8) {
        let word = u64::from_le_bytes(chunk.try_into().unwrap());
        bits += u64::from(word.count_ones());
    }
    bits
}
fn main() {
    let input: Vec<u8> = (0..=255).collect();
    let fill = vec![255; 65537];
    let mut hits = 0;
    for &x in &input {
        let answers = classify(std::hint::black_box(x), &mut hits);
        let prefix = &input[..=x as usize];
        let suffix = &input[x as usize..];
        println!("{answers:?} {hits} {} {:?} {:?}", count(prefix),
                 reductions(prefix, 0, x), reductions(suffix, u64::MAX - 7, x));
    }
    for len in [
        0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 72, 127, 128, 129, 255, 256, 257,
        2032, 2047, 2048, 2049, 2064,
        4031, 4032, 4033, 4064, 4079, 4080, 4081, 4095, 4096, 4097,
        8064, 8160, 8176, 32760, 32768, 32776, 65535, 65536, 65537,
    ] {
        println!("{} {:?} {} {}", count(&fill[..len]), reductions(&fill[..len], u64::MAX - 1, 253),
                 xor_bit_distance(&fill[..len], 0x0f0f_5555_aaaa_f0f0), raw_popcnt(&fill[..len]));
        if len >= 3 {
            println!("{} {:?} {} {}", count(&fill[3..len]), reductions(&fill[3..len], 0, 0),
                     xor_bit_distance(&fill[3..len], 0), raw_popcnt(&fill[3..len]));
        }
    }
}
"#,
            &["1", "2", "3"],
        ),
        ("wide_bound_narrow_overflow", r##"
            #[inline(never)] pub fn narrow_checked_inc(v: u8, cap: u64) -> Option<u8> {
                if u64::from(v) < cap { v.checked_add(1) } else { Some(11) }
            }
            #[inline(never)] pub fn narrow_wrap_cmp(v: u8, cap: u64) -> bool {
                if u64::from(v) < cap { v.wrapping_add(1) > v } else { false }
            }
            #[inline(never)] pub fn narrow_sat_inc(v: u16, cap: usize) -> u16 {
                if usize::from(v) < cap { v.saturating_add(1) } else { 0 }
            }
            fn main() {
                let a = narrow_checked_inc(std::hint::black_box(u8::MAX), std::hint::black_box(1024u64));
                let b = narrow_wrap_cmp(std::hint::black_box(u8::MAX), std::hint::black_box(1024u64));
                let c = narrow_sat_inc(std::hint::black_box(u16::MAX), std::hint::black_box(120_000usize));
                println!("{a:?} / {b} / {c}");
            }
        "##, &["0", "1", "2", "3"]),
        ("escaped_local_slot_phi", r##"
            #[inline(never)] fn write_external(slot: &mut u64) -> &mut u64 {
                *slot = 888;
                slot
            }
            #[inline(never)] fn read_slot(ptr: &u64) -> u64 {
                *ptr
            }
            #[inline(never)] fn join_stack_slot(use_local: bool, ext: &mut u64, pos: usize) -> (u64, u64) {
                let mut local_a: [u64; 1] = [111];
                let chosen: &mut u64 = if use_local { &mut local_a[0] } else { write_external(ext) };
                let local_b: [u64; 1] = [222];
                let observed = read_slot(&local_b[pos]);
                *chosen = 444;
                (local_a[pos], observed)
            }
            fn main() {
                let mut ext_one = 0u64;
                let (x0, y0) = join_stack_slot(std::hint::black_box(false), &mut ext_one, std::hint::black_box(0));
                let mut ext_two = 0u64;
                let (x1, y1) = join_stack_slot(std::hint::black_box(true), &mut ext_two, std::hint::black_box(0));
                println!("{x0},{y0},{ext_one};{x1},{y1},{ext_two}");
            }
        "##, &["0", "2", "3"]),
        ("licm_guarded_trait_call", r##"
            trait Weight {
                fn weight(&self) -> u64;
            }
            struct Node(u64);
            impl Weight for Node {
                fn weight(&self) -> u64 { self.0 }
            }
            #[inline(never)] fn loop_with_guarded_call(entry: Option<&dyn Weight>) -> u64 {
                let mut sum = 0u64;
                loop {
                    if let Some(w) = entry { sum = sum.wrapping_add(w.weight()); }
                    panic!("stopped at {sum}");
                } // loop
            }
            fn main() {
                let sample = Node(7);
                let _ = std::hint::black_box(sample.weight());
                let outcome = std::panic::catch_unwind(|| loop_with_guarded_call(std::hint::black_box(None)));
                println!("aborted={}", outcome.is_err());
            }
        "##, &["2", "3"]),
        ("large_boxed_option_phi", r##"
            #[inline(never)] fn select_boxed_array(make_box: bool, src: &[u64; 128]) -> u64 {
                let maybe: Option<Box<[u64; 128]>> = if make_box { Some(Box::new(*src)) } else { None };
                match maybe {
                    Some(arr) => arr[0].wrapping_add(arr[127]),
                    None => 99,
                } // match
            }
            fn main() {
                let table = [47u64; 128];
                let r0 = select_boxed_array(std::hint::black_box(false), std::hint::black_box(&table));
                let r1 = select_boxed_array(std::hint::black_box(true), std::hint::black_box(&table));
                println!("{r0},{r1}");
            }
        "##, &["2", "3"]),
        ("wrapping_half_space_ptr_alias", r##"
            #[inline(never)] fn stride_half_space(mut ptr: *mut u8, base: *mut u8, steps: usize) -> u64 {
                let mut acc = 0u64;
                let stride: usize = 1usize << (usize::BITS - 1);
                for step in 0..steps {
                    if step & 1 == 0 {
                        unsafe {
                            *ptr = (step as u8).wrapping_mul(11).wrapping_add(5);
                            acc += *base as u64;
                        } // unsafe
                    } // if
                    ptr = ptr.wrapping_byte_add(stride);
                } // for
                acc
            }
            fn main() {
                let mut backing = [9u8; 4];
                let raw = backing.as_mut_ptr();
                let res = stride_half_space(std::hint::black_box(raw), std::hint::black_box(raw), 6);
                println!("acc={res}");
            }
        "##, &["2", "3"]),
        ("bitwise_ptr_escape_capture", r##"
            #[inline(never)] fn rebuild_addr_bits(slot: &mut u64) -> usize {
                let raw = slot as *mut u64 as usize;
                let mut rebuilt = 0usize;
                for bit in 0..usize::BITS {
                    if (raw >> bit) & 1 != 0 { rebuilt |= 1usize << bit; }
                } // for
                rebuilt
            }
            #[inline(never)] fn exercise_bit_escape() -> u64 {
                let mut cell = 23u64;
                let addr = rebuild_addr_bits(&mut cell);
                unsafe { *(addr as *mut u64) = 99; }
                cell
            }
            fn main() {
                println!("cell={}", exercise_bit_escape());
            }
        "##, &["2", "3"]),
        ("u128_i128_arith_rotate_shift", r##"
            #[inline(never)] fn compute_wide(lhs: u128, rhs: u128, count: u32) -> (u128, i128, bool) {
                let sh = count & 127;
                let mul_rot = lhs.wrapping_mul(rhs).wrapping_add(lhs.rotate_left(sh));
                let ashr = (lhs as i128).wrapping_sub(rhs as i128) >> sh;
                let (_, wrapped) = lhs.overflowing_add(rhs);
                (mul_rot, ashr, wrapped)
            }
            fn main() {
                let ans = compute_wide(
                    std::hint::black_box(0x2132_4354_6576_8798_a9ba_cbdc_edfe_0f15),
                    std::hint::black_box(0xe0d1_c2b3_a495_8677_1625_3443_5261_7089),
                    std::hint::black_box(71),
                ); // compute_wide
                println!("{:x}/{:x}/{}", ans.0, ans.1, ans.2);
            }
        "##, &["0", "2", "3"]),
        (
            // carry_fwd: curr[i] forwarded from the store of curr[i + 1] the
            // turn before, and the min chain carrying curr[i] + 1.
            "carry_fwd_levenshtein_rows",
            r#"
use std::hint::black_box;
macro_rules! lev {
    ($name:ident, $t:ty) => {
        #[inline(never)]
        fn $name(s1: &[u8], s2: &[u8]) -> $t {
            let n = s1.len();
            let mut prev: Vec<$t> = (0..=n).map(|x| x as $t).collect();
            let mut curr: Vec<$t> = vec![0; n + 1];
            for (j, &ch2) in s2.iter().enumerate() {
                curr[0] = (j + 1) as $t;
                for (i, &ch1) in s1.iter().enumerate() {
                    let cost: $t = (ch1 != ch2).into();
                    curr[i + 1] = (prev[i + 1] + 1).min(curr[i] + 1).min(prev[i] + cost);
                }
                std::mem::swap(&mut prev, &mut curr);
            }
            prev[n]
        }
    };
}
lev!(lev_u32, u32);
lev!(lev_u16, u16);
lev!(lev_i32, i32);
fn main() {
    let words: [&str; 14] = [
        "", "a", "b", "ab", "ba", "kitten", "sitting", "saturday", "sunday", "flaw", "lawn",
        "intention", "the quick brown fox jumps over the lazy dog, twice over",
        "pack my box with five dozen liquor jugs and then some more",
    ];
    let mut total = 0u64;
    for a in words {
        let mut line = String::new();
        for b in words {
            let (x, y) = (black_box(a.as_bytes()), black_box(b.as_bytes()));
            let d = lev_u32(x, y);
            assert_eq!(d as u64, lev_u16(x, y) as u64);
            assert_eq!(d as i64, lev_i32(x, y) as i64);
            total += d as u64;
            line.push_str(&format!("{d} "));
        }
        println!("{line}");
    }
    println!("total {total}");
}
"#,
            &["2", "3"],
        ),
        (
            // carry_fwd: the rows of one buffer may overlap (the same row, or
            // one element apart): what a turn reads back must still be memory.
            "carry_fwd_overlapping_rows",
            r#"
use std::hint::black_box;
#[inline(never)]
unsafe fn lev_raw(buf: *mut u32, prev_off: usize, curr_off: usize, s1: &[u8], s2: &[u8]) -> u32 {
    unsafe {
        let n = s1.len();
        let mut prev = buf.add(prev_off);
        let mut curr = buf.add(curr_off);
        for i in 0..=n {
            *prev.add(i) = i as u32;
        }
        for (j, &ch2) in s2.iter().enumerate() {
            *curr = (j + 1) as u32;
            for (i, &ch1) in s1.iter().enumerate() {
                let cost = (ch1 != ch2) as u32;
                *curr.add(i + 1) = (*prev.add(i + 1) + 1).min(*curr.add(i) + 1).min(*prev.add(i) + cost);
            }
            std::mem::swap(&mut prev, &mut curr);
        }
        *prev.add(n)
    }
}
fn main() {
    let pairs = [
        ("kitten", "sitting"),
        ("saturday", "sunday"),
        ("", "abc"),
        ("abcdefghijklmnopqrstuvwxyz0123456789ABCDEF", "zyxwvutsrqponmlkjihgfedcba9876543210fedcba"),
    ];
    for (a, b) in pairs {
        let n = a.len();
        let mut out = String::new();
        for (po, co) in [(0, n + 1), (n + 1, 0), (0, 0), (0, 1), (1, 0), (2, 0)] {
            let mut buf = vec![0u32; 2 * n + 8];
            let d = unsafe {
                lev_raw(black_box(buf.as_mut_ptr()), black_box(po), black_box(co), black_box(a.as_bytes()), black_box(b.as_bytes()))
            };
            let sum: u64 = buf.iter().map(|&x| x as u64).sum();
            out.push_str(&format!("{d}/{sum} "));
        }
        println!("{a:?} {b:?}: {out}");
    }
}
"#,
            &["2", "3"],
        ),
        (
            // carry_fwd: a store that only some turns make is not forwarded.
            "carry_fwd_conditional_store",
            r#"
use std::hint::black_box;
#[inline(never)]
fn cond_store(v: &mut [u32], k: u32) -> u64 {
    for i in 0..v.len() - 1 {
        let a = v[i];
        if (a ^ k) & 1 == 0 {
            v[i + 1] = a.wrapping_mul(3) ^ k;
        }
    }
    v.iter().map(|&x| x as u64).sum()
}
#[inline(never)]
fn cond_min(v: &mut [i32], k: i32) -> i64 {
    for i in 0..v.len() - 1 {
        let m = (v[i] + 1).min(v[i + 1] + k);
        if m > 3 {
            v[i + 1] = m;
        }
    }
    v.iter().map(|&x| x as i64).sum()
}
fn main() {
    for k in 0..4u32 {
        let mut v: Vec<u32> = (0..37).map(|x| x * 7 + k).collect();
        let s = cond_store(black_box(&mut v), black_box(k));
        let mut w: Vec<i32> = (0..37).map(|x| (x * 13 % 11) as i32 - 2).collect();
        let t = cond_min(black_box(&mut w), black_box(k as i32));
        println!("{k}: {s} {:?} {t} {:?}", &v[..6], &w[..6]);
    }
}
"#,
            &["2", "3"],
        ),
        (
            // carry_fwd: loop-carried min/max chains with an offset.
            "carry_fwd_scalar_minmax_recurrence",
            r#"
use std::hint::black_box;
#[inline(never)]
fn min_rec(x: &[i32]) -> i32 {
    let mut c = 0i32;
    for &v in x {
        c = v.min(c.wrapping_add(3));
    }
    c
}
#[inline(never)]
fn max_rec(x: &[i32]) -> i32 {
    let mut c = 0i32;
    for &v in x {
        c = v.max(c.wrapping_sub(2));
    }
    c
}
#[inline(never)]
fn min_rec_out(x: &[i32], out: &mut [i32]) {
    let mut c = 7i32;
    for (o, &v) in out.iter_mut().zip(x) {
        c = v.min(c.wrapping_add(3));
        *o = c;
    }
}
#[inline(never)]
fn max3_out(x: &[i32], y: &[i32], out: &mut [i32]) {
    let mut c = -5i32;
    for ((o, &a), &b) in out.iter_mut().zip(x).zip(y) {
        c = c.wrapping_sub(2).max(a).max(b);
        *o = c;
    }
}
fn main() {
    let x: Vec<i32> = (0..50).map(|i| ((i * 37) % 23) as i32 - 9).collect();
    let y: Vec<i32> = (0..50).map(|i| ((i * 11) % 17) as i32 - 12).collect();
    let mut out = vec![0i32; 50];
    min_rec_out(black_box(&x), black_box(&mut out));
    let mut out2 = vec![0i32; 50];
    max3_out(black_box(&x), black_box(&y), black_box(&mut out2));
    println!("{} {} {:?}", min_rec(black_box(&x)), max_rec(black_box(&x)), &out[..10]);
    println!("{} {} {:?}", min_rec(black_box(&x[..0])), max_rec(black_box(&[i32::MIN, 5])), &out2[..10]);
    println!("{} {}", out.iter().map(|&v| v as i64).sum::<i64>(), out2.iter().map(|&v| v as i64).sum::<i64>());
}
"#,
            &["2", "3"],
        ),
        (
            // carry_fwd: the first turn's load reads A(P0) (slot a), which the
            // loop stores to before the load; only later turns read the
            // forwarded store to slot b. The entry value must not be forwarded.
            "carry_fwd_entry_object_clobbered",
            r#"
use std::hint::black_box;
#[inline(never)]
fn f1(n: usize, init: u32) -> u32 {
    let mut a = [0u32; 4];
    let mut b = [0u32; 4];
    let pa = a.as_mut_ptr();
    let pb = b.as_mut_ptr();
    let mut p = pa;
    let mut s = 0u32;
    unsafe {
        *pa = init;
        for i in 0..n {
            *pa = i as u32 + 10;
            let v = *p;
            s = s.wrapping_add(v);
            *pb = v.wrapping_mul(3) + 1;
            p = pb;
        }
        s.wrapping_add(*pa).wrapping_add(*pb.add(0) * 7)
    }
}
fn main() {
    for n in [0usize, 1, 2, 5] {
        let s = f1(black_box(n), black_box(1));
        println!("{n}: {s}");
    }
}
"#,
            &["2", "3"],
        ),
        (
            // carry_fwd: three min/max chains in one loop; carrying one
            // removes its param, and the next one must still be shortened.
            "carry_fwd_three_chains",
            r#"
use std::hint::black_box;
#[inline(never)]
fn two(x: &[i32], out: &mut [i32]) {
    let mut c = 7i32;
    let mut d = 9i32;
    let mut e = -4i32;
    for (o, &v) in out.iter_mut().zip(x) {
        c = v.min(c.wrapping_add(3));
        d = v.max(d.wrapping_sub(2));
        e = v.min(e.wrapping_add(1));
        *o = c ^ d ^ e;
    }
}
fn main() {
    let x: Vec<i32> = (0..50).map(|i| ((i * 37) % 23) as i32 - 9).collect();
    let mut out = vec![0i32; 50];
    two(black_box(&x), black_box(&mut out));
    println!("{:?}", &out[..12]);
    println!("{}", out.iter().map(|&v| v as i64).sum::<i64>());
}
"#,
            &["2", "3"],
        ),
        (
            // vectorize: widening narrow unit-stride loads (u8/i8/u16/i16) and
            // narrow compares into wider lanes (u32/i32/i64), plus overlapping
            // raw-pointer buffers where narrow and wide ranges share memory.
            "vectorize_widen_narrow_loads",
            r#"
use std::hint::black_box;
#[inline(never)]
fn cost_add(s1: &[u8], ch2: u8, prev: &[u32], out: &mut [u32]) {
    for i in 0..s1.len() {
        let cost = u32::from(s1[i] != ch2);
        out[i] = prev[i].wrapping_add(cost);
    }
}
#[inline(never)]
fn widen_signed(a: &[i8], b: &[i16], ch: i8, out: &mut [i32]) {
    for i in 0..a.len() {
        let pick = if a[i] < ch { 100i32 } else { -50i32 };
        out[i] = (a[i] as i32).wrapping_add(b[i] as i32).wrapping_add(pick);
    }
}
#[inline(never)]
fn widen_u8_to_i64(a: &[u8], out: &mut [i64]) {
    for i in 0..a.len() {
        out[i] = (a[i] as i64) * 3 - 7;
    }
}
#[inline(never)]
unsafe fn overlap_narrow_wide(buf: *mut u32, n: usize) {
    let bytes = buf as *const u8;
    for i in 0..n {
        let v = unsafe { *bytes.add(i) } as u32;
        unsafe { *buf.add(i) = v.wrapping_mul(5).wrapping_add(1) };
    }
}
fn main() {
    for n in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 33] {
        let s1: Vec<u8> = (0..n).map(|i| ((i * 7 + 3) % 13) as u8).collect();
        let prev: Vec<u32> = (0..n).map(|i| (i * 19 + 5) as u32).collect();
        let mut out = vec![0u32; n];
        cost_add(black_box(&s1), black_box(5u8), black_box(&prev), black_box(&mut out));
        let sum: u64 = out.iter().map(|&x| x as u64).sum();
        print!("{sum},");
    }
    println!();
    let a: Vec<i8> = (0..35).map(|i| ((i * 29) as i32 - 140) as i8).collect();
    let b: Vec<i16> = (0..35).map(|i| ((i * 1301) as i32 - 20000) as i16).collect();
    let mut out_s = vec![0i32; 35];
    widen_signed(black_box(&a), black_box(&b), black_box(-10i8), black_box(&mut out_s));
    println!("{:?}", &out_s[..12]);
    println!("{}", out_s.iter().map(|&v| v as i64).sum::<i64>());

    let u: Vec<u8> = (0..19).map(|i| (i * 17 + 120) as u8).collect();
    let mut out64 = vec![0i64; 19];
    widen_u8_to_i64(black_box(&u), black_box(&mut out64));
    println!("{:?}", &out64[..10]);

    let mut raw: Vec<u32> = (0..20).map(|i| 0x0102_0304u32.wrapping_mul(i + 1)).collect();
    unsafe { overlap_narrow_wide(black_box(raw.as_mut_ptr()), black_box(20)) };
    println!("{:?}", &raw[..10]);
}
"#,
            &["2", "3"],
        ),
        (
            // vectorize: min/max-plus prefix scan across u8/u16/u32/i32,
            // mid-loop overflow bail (values near top/bottom of lane), LCS max,
            // signed negative k, k = 0 prefix min, and overlapping raw rows.
            "vectorize_min_plus_scan",
            r#"
use std::hint::black_box;
#[inline(never)]
fn lev_u32(s1: &[u8], s2: &[u8]) -> u32 {
    let m = s1.len();
    let mut prev: Vec<u32> = (0..=m as u32).collect();
    let mut curr = vec![0u32; m + 1];
    for (j, &ch2) in s2.iter().enumerate() {
        curr[0] = (j + 1) as u32;
        for (i, &ch1) in s1.iter().enumerate() {
            let cost = u32::from(ch1 != ch2);
            curr[i + 1] = (prev[i + 1].wrapping_add(1))
                .min(curr[i].wrapping_add(1))
                .min(prev[i].wrapping_add(cost));
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}
#[inline(never)]
fn lev_u16(s1: &[u8], s2: &[u8]) -> u16 {
    let m = s1.len();
    let mut prev: Vec<u16> = (0..=m as u16).collect();
    let mut curr = vec![0u16; m + 1];
    for (j, &ch2) in s2.iter().enumerate() {
        curr[0] = (j + 1) as u16;
        for (i, &ch1) in s1.iter().enumerate() {
            let cost = u16::from(ch1 != ch2);
            curr[i + 1] = (prev[i + 1].wrapping_add(1))
                .min(curr[i].wrapping_add(1))
                .min(prev[i].wrapping_add(cost));
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}
#[inline(never)]
fn lev_u8(s1: &[u8], s2: &[u8]) -> u8 {
    let m = s1.len();
    let mut prev: Vec<u8> = (0..=m as u8).collect();
    let mut curr = vec![0u8; m + 1];
    for (j, &ch2) in s2.iter().enumerate() {
        curr[0] = (j + 1) as u8;
        for (i, &ch1) in s1.iter().enumerate() {
            let cost = u8::from(ch1 != ch2);
            curr[i + 1] = (prev[i + 1].wrapping_add(1))
                .min(curr[i].wrapping_add(1))
                .min(prev[i].wrapping_add(cost));
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}
#[inline(never)]
fn scan_u32_bail(src: &[u32], dst: &mut [u32], init: u32) -> u32 {
    let mut c = init;
    for i in 0..src.len() {
        c = src[i].min(c.wrapping_add(1));
        dst[i] = c;
    }
    c
}
#[inline(never)]
fn scan_u32_max_lcs(src: &[u32], dst: &mut [u32], init: u32) -> u32 {
    let mut c = init;
    for i in 0..src.len() {
        c = src[i].max(c.wrapping_add(2));
        dst[i] = c;
    }
    c
}
#[inline(never)]
fn scan_i32_neg_k(src: &[i32], dst: &mut [i32], init: i32) -> i32 {
    let mut c = init;
    for i in 0..src.len() {
        c = src[i].max(c.wrapping_sub(3));
        dst[i] = c;
    }
    c
}
#[inline(never)]
fn scan_u32_zero_k(src: &[u32], dst: &mut [u32], init: u32) -> u32 {
    let mut c = init;
    for i in 0..src.len() {
        c = src[i].min(c);
        dst[i] = c;
    }
    c
}
fn main() {
    let pairs: &[(&[u8], &[u8])] = &[
        (b"", b""),
        (b"a", b""),
        (b"", b"a"),
        (b"a", b"b"),
        (b"kitten", b"sitting"),
        (b"abcdefghijklmnopqrstuvwxyz0123456789", b"abxdefghijklmnpqrstuvwxyz01234999999"),
    ];
    for &(a, b) in pairs {
        println!(
            "{} {} {}",
            lev_u32(black_box(a), black_box(b)),
            lev_u16(black_box(a), black_box(b)),
            lev_u8(black_box(a), black_box(b)),
        );
    }
    // Mid-loop bail: normal values for first 16 lanes, then near u32::MAX / i32::MAX.
    let mut near_top: Vec<u32> = (0..40).map(|i| (i * 13 + 5) as u32).collect();
    near_top[19] = u32::MAX - 2;
    near_top[20] = 0x8000_0000;
    near_top[25] = 0x7FFF_FFFA;
    let mut out = vec![0u32; 40];
    let r1 = scan_u32_bail(black_box(&near_top), black_box(&mut out), black_box(10));
    println!("bail_u32: {r1} {:?}", &out[15..28]);

    let r2 = scan_u32_bail(black_box(&near_top), black_box(&mut out), black_box(u32::MAX - 1));
    println!("bail_init: {r2} {:?}", &out[..10]);

    let r3 = scan_u32_max_lcs(black_box(&near_top), black_box(&mut out), black_box(5));
    println!("lcs_max: {r3} {:?}", &out[15..28]);

    let mut signed_in: Vec<i32> = (0..37).map(|i| ((i * 29) % 50) as i32 - 20).collect();
    signed_in[18] = i32::MIN + 2;
    signed_in[27] = i32::MAX - 1;
    let mut out_i = vec![0i32; 37];
    let r4 = scan_i32_neg_k(black_box(&signed_in), black_box(&mut out_i), black_box(100));
    println!("signed_neg: {r4} {:?}", &out_i[14..30]);

    let r5 = scan_u32_zero_k(black_box(&near_top), black_box(&mut out), black_box(1000));
    println!("zero_k: {r5} {:?}", &out[..12]);

    // Store followed by same-address reload in a non-scan loop (must stay ordered).
    let mut dst_rw: Vec<u32> = vec![999u32; 25];
    let mut out_rw: Vec<u32> = vec![0u32; 25];
    let src_rw: Vec<u32> = (0..25).map(|i| i * 3 + 1).collect();
    store_then_reload(black_box(&src_rw), black_box(&mut dst_rw), black_box(&mut out_rw));
    println!("rw: {:?}", &out_rw[..10]);
}
#[inline(never)]
fn store_then_reload(src: &[u32], dst: &mut [u32], out: &mut [u32]) {
    let dp = dst.as_mut_ptr();
    for i in 0..src.len() {
        unsafe {
            *dp.add(i) = src[i].wrapping_add(1);
            let t = std::ptr::read(dp.add(i));
            out[i] = t.wrapping_mul(2);
        }
    }
}
"#,
            &["2", "3"],
        ),
    ]; // end suite
    suite.iter().for_each(|&(label, src, opt_levels)| runner.check_case(label, src, opt_levels));
    if cfg!(target_os = "macos") {
        runner.check_case("macho_custom_section_symbols", r##"
            #[used] #[unsafe(link_section = "__DATA,__whz_tbl")]
            static SLOT_ONE: u64 = 0x1122_3344_5566_7788;
            #[used] #[unsafe(link_section = "__DATA,__whz_tbl")]
            static SLOT_TWO: u64 = 0x99aa_bbcc_ddee_ff03;
            #[unsafe(no_mangle)] #[unsafe(link_section = "__TEXT,__whz_fn")] #[inline(never)]
            pub extern "C" fn custom_section_fn(v: u32) -> u32 { v.wrapping_add(9) }
            unsafe extern "C" {
                #[link_name = "\x01section$start$__DATA$__whz_tbl"] static TBL_START: u64;
                #[link_name = "\x01section$end$__DATA$__whz_tbl"] static TBL_END: u64;
                #[link_name = "\x01section$start$__TEXT$__whz_fn"] static FN_START: u8;
                #[link_name = "\x01section$end$__TEXT$__whz_fn"] static FN_END: u8;
            }
            fn main() {
                let res = std::hint::black_box(custom_section_fn)(41);
                let mut vals: Vec<u64> = unsafe {
                    let lo = &raw const TBL_START;
                    let hi = &raw const TBL_END;
                    core::slice::from_raw_parts(lo, hi.offset_from(lo) as usize).to_vec()
                };
                vals.sort();
                let fn_len = (&raw const FN_END) as usize - (&raw const FN_START) as usize;
                println!("res={res} vals={vals:x?} fn_nonempty={}", fn_len > 0);
            }
        "##, &["0", "2"]);
    } // if macos
    if cfg!(target_os = "linux") {
        runner.check_case("elf_custom_section_symbols", r##"
            #[used] #[unsafe(link_section = "whz_tbl")]
            static SLOT_ONE: u64 = 0x1122_3344_5566_7788;
            #[used] #[unsafe(link_section = "whz_tbl")]
            static SLOT_TWO: u64 = 0x99aa_bbcc_ddee_ff03;
            #[unsafe(no_mangle)] #[unsafe(link_section = "whz_fn")] #[inline(never)]
            pub extern "C" fn custom_section_fn(v: u32) -> u32 { v.wrapping_add(9) }
            unsafe extern "C" {
                static __start_whz_tbl: u64;
                static __stop_whz_tbl: u64;
                static __start_whz_fn: u8;
                static __stop_whz_fn: u8;
            }
            fn main() {
                let res = std::hint::black_box(custom_section_fn)(41);
                let mut vals: Vec<u64> = unsafe {
                    let lo = &raw const __start_whz_tbl;
                    let hi = &raw const __stop_whz_tbl;
                    core::slice::from_raw_parts(lo, hi.offset_from(lo) as usize).to_vec()
                };
                vals.sort();
                let fn_len = (&raw const __stop_whz_fn) as usize - (&raw const __start_whz_fn) as usize;
                println!("res={res} vals={vals:x?} fn_nonempty={}", fn_len > 0);
            }
        "##, &["0", "2"]);
    } // if linux
} // llvm_regression_parity
/// Deterministic 64-bit xorshift* generator for fuzz program synthesis.
struct FuzzRng {
    state: u64,
} // FuzzRng
impl FuzzRng {
    fn from_seed(seed: u64) -> Self { Self { state: seed.wrapping_add(0x9e37_79b9_7f4a_7c15) | 1 } }
    fn next_word(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    } // next_word
    fn pick(&mut self, bound: usize) -> usize {
        (self.next_word() as usize) % bound
    } // pick
} // impl FuzzRng
/// Generates a self-contained Rust test exercising narrow bounds, stack merges,
/// wrapping ring loops, `u128` rotates, and conditional boxed array allocation.
fn build_fuzz_source(seed: u64) -> String {
    let mut rng = FuzzRng::from_seed(seed);
    let mut buf = String::with_capacity(2048);
    let _ = writeln!(buf, "#[inline(never)] fn mutate_ref(r: &mut u64, inc: u64) -> &mut u64 {{ *r = r.wrapping_add(inc); r }}");
    let _ = writeln!(buf, "#[inline(never)] fn read_ref(r: &u64) -> u64 {{ *r }}");
    let widths = [("u8", u8::MAX as u64), ("u16", u16::MAX as u64), ("u32", u32::MAX as u64)];
    let (ty_name, ty_max) = widths[rng.pick(widths.len())];
    let limit = ty_max.saturating_add((rng.next_word() % 400) + 1);
    let start_val = ty_max.saturating_sub(rng.next_word() % 4);
    let _ = writeln!(buf, "#[inline(never)] fn probe_narrow(v: {ty_name}, lim: u64) -> (Option<{ty_name}>, {ty_name}, bool) {{\n  if (v as u64) < lim {{ (v.checked_add(1), v.saturating_add(2), v.wrapping_add(1) > v) }} else {{ (Some(v), v, false) }}\n}}");
    let elem0 = rng.next_word() % 1000;
    let elem1 = rng.next_word() % 1000;
    let pick_local = rng.pick(2) == 0;
    let _ = writeln!(buf, "#[inline(never)] fn probe_slots(take_local: bool, ext: &mut u64, pos: usize) -> (u64, u64) {{\n  let mut arr: [u64; 2] = [{elem0}, {elem1}];\n  let target: &mut u64 = if take_local {{ &mut arr[0] }} else {{ mutate_ref(ext, 11) }};\n  let aux: [u64; 2] = [0x3579, 0x2468];\n  let obs = read_ref(&aux[pos & 1]);\n  *target = target.wrapping_mul(7).wrapping_add(13);\n  (arr[pos & 1].wrapping_add(arr[1]), obs)\n}}");
    let ops = ["wrapping_add", "wrapping_sub", "wrapping_mul"];
    let first_op = ops[rng.pick(ops.len())];
    let second_op = ops[rng.pick(ops.len())];
    let rounds = (rng.next_word() % 12) + 2;
    let mix = (rng.next_word() % 97) + 1;
    let shift = (rng.next_word() % 127) as u32;
    let _ = writeln!(buf, "#[inline(never)] fn probe_ring(steps: usize, init: u64, heap_alloc: bool) -> (u64, u128) {{\n  let mut table = [init; 16];\n  let mut state = init;\n  let mut wide_acc: u128 = ((init as u128) << 64) | {mix}u128;\n  for k in 0..steps {{\n    let idx = k & 15;\n    let cur = table[idx].{first_op}((k as u64) ^ {mix});\n    table[(idx + 5) & 15] = cur.{second_op}(state.rotate_left((k & 31) as u32));\n    state ^= table[idx];\n    wide_acc = wide_acc.wrapping_add((state as u128).rotate_left({shift}));\n  }}\n  let boxed: Option<Box<[u64; 128]>> = if heap_alloc {{ Some(Box::new([state; 128])) }} else {{ None }};\n  let end_val = match boxed {{ Some(b) => b[127], None => state.wrapping_add(23) }};\n  (end_val, wide_acc)\n}}");
    let init_arg = rng.next_word();
    let heap_flag = rng.pick(2) == 0;
    let _ = writeln!(buf, "fn main() {{\n  let a = probe_narrow(std::hint::black_box({start_val} as {ty_name}), std::hint::black_box({limit}u64));\n  let mut ext_val = std::hint::black_box({elem0}u64);\n  let b = probe_slots(std::hint::black_box({pick_local}), &mut ext_val, std::hint::black_box(0));\n  let c = probe_ring(std::hint::black_box({rounds}), std::hint::black_box({init_arg}u64), std::hint::black_box({heap_flag}));\n  println!(\"{{a:?}} {{b:?}} {{ext_val}} {{c:?}}\");\n}}");
    buf
} // build_fuzz_source
#[test] fn llvm_fuzz_parity() {
    let Some(runner) = ParityRunner::open("fuzz") else { return };
    let case_count: usize = env::var("WHIZZLER_DIFF_FUZZ_CASES").ok().and_then(|s| s.parse().ok()).unwrap_or(24);
    let root_seed: u64 = env::var("WHIZZLER_DIFF_FUZZ_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(0x2026_c0de);
    let next_case = AtomicUsize::new(0);
    let threads = thread::available_parallelism().map(|n| n.get().min(8)).unwrap_or(4);
    thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let case_idx = next_case.fetch_add(1, Ordering::Relaxed);
                if case_idx >= case_count { break; }
                let case_seed = root_seed.wrapping_add((case_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                let src = build_fuzz_source(case_seed);
                runner.check_case(&format!("fuzz_case_{case_idx}"), &src, &["2", "3"]);
            }); // spawn
        } // for
    }); // scope
} // llvm_fuzz_parity
