//! Differential Rust source fuzzing. Replay a failure with WZ_RUST_FUZZ_START=N,
//! WZ_RUST_FUZZ_SEEDS=1 and WZ_RUST_FUZZ_OPTS=LEVEL.
use std::{
    env,
    fmt::Write as _,
    fs, io,
    path::{Path, PathBuf},
    process::{self, Command, Output},
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn wide(&mut self) -> u128 {
        (u128::from(self.next()) << 64) | u128::from(self.next())
    }

    fn expression(&mut self) -> String {
        let mut expr = String::from("a");
        for _ in 0..(3 + self.next() % 5) {
            let rhs = ["b", "d", "a", "b.swap_bytes()"][(self.next() % 4) as usize];
            expr = match self.next() % 8 {
                0 => format!("{expr}.wrapping_add({rhs})"),
                1 => format!("{expr}.wrapping_sub({rhs})"),
                2 => format!("{expr}.wrapping_mul({rhs})"),
                3 => format!("{expr}.rotate_left({rhs} as u32)"),
                4 => format!("{expr}.saturating_add({rhs})"),
                5 => format!("({expr} ^ {rhs})"),
                6 => format!("({expr} & !{rhs})"),
                _ => format!("{expr}.rotate_right({rhs} as u32)"),
            };
        }
        expr
    }
}

const TYPES: [&str; 10] = [
    "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
];

fn generate(seed: u64) -> String {
    let mut rng = SplitMix64(seed);
    let unwind = rng.next() & 3 == 1;
    let mut src = String::from(PRELUDE);
    if unwind {
        src.push_str(UNWIND);
    }
    let mut main = String::from("\nfn main() {\n");
    for ty in TYPES {
        src.push_str(&INTEGER.replace("@T", ty).replace("@EXPR", &rng.expression()));
        let (a, b) = (rng.wide(), rng.wide());
        writeln!(main, "    test_{ty}(black_box({a}u128 as {ty}), black_box({b}u128 as {ty}));")
            .unwrap();
    }
    let (x, y) = (rng.next(), rng.next());
    let side = 4 + rng.next() % 6;
    let depth = 1 + rng.next() % 12;
    let shift = 1 + rng.next() % 63;
    let workload = WORKLOAD.replace("@SIDE", &side.to_string());
    src.push_str(&workload.replace("@SHIFT", &shift.to_string()));
    writeln!(main, "    workload(black_box({x}u64), black_box({y}u64), {depth});").unwrap();
    if unwind {
        main.push_str("    unwind_case();\n");
    }
    src.push_str(&main);
    src.push_str("}\n");
    src
}

const PRELUDE: &str = r#"#![allow(warnings)]
use std::{collections::BTreeMap, hint::black_box, num::NonZeroU64};

#[inline(never)]
fn digest(h: u128, v: u128) -> u128 {
    (h.rotate_left(29) ^ black_box(v)).wrapping_mul(0x9e3779b97f4a7c15)
}

fn canon_f32(x: f32) -> u32 {
    if x.is_nan() { 0x7fc0_0000 } else { x.to_bits() }
}

fn canon_f64(x: f64) -> u64 {
    if x.is_nan() { 0x7ff8_0000_0000_0000 } else { x.to_bits() }
}

macro_rules! floats {
    ($t:ty, $canon:ident, $bits:expr, $other:expr) => {{
        let values = black_box([
            -0.0, 0.0, <$t>::INFINITY, <$t>::NEG_INFINITY, <$t>::from_bits(1),
            -<$t>::from_bits(3), <$t>::NAN, 1.25, -9.5, <$t>::MAX,
            <$t>::from_bits($bits), <$t>::from_bits($other),
        ]);
        for (i, &x) in values.iter().enumerate() {
            let y = black_box(values[(i + 3) % values.len()]);
            // min/max may choose either sign on a tie between opposite zeros.
            let (lo, hi) = if x == y { (x, x) } else { (x.min(y), x.max(y)) };
            let row = [x, x+y, x-y, x*y, x/y, lo, hi, x.abs(), black_box(x.abs()).sqrt()];
            println!("{} {i} {:x?}", stringify!($t), row.map($canon));
        }
    }};
}
"#;

const INTEGER: &str = r#"
#[inline(never)]
fn test_@T(x: @T, y: @T) {
    let mut h = 0u128;
    let cases = black_box([
        (x, y), (y, x), (@T::MIN, !0), (@T::MAX, 2), (x, 0), (!x, 1), (0, 0),
    ]);
    for (a, b) in cases {
        let d = black_box(if b == 0 || (a == @T::MIN && b == !0) { 1 } else { b });
        let n = (b as u32) & (@T::BITS - 1);
        let mixed = black_box(@EXPR);
        for v in [
            a.wrapping_add(b), a.wrapping_sub(b), a.wrapping_mul(b), a.wrapping_neg(),
            a.saturating_add(b), a.saturating_sub(b), a.saturating_mul(b),
            a.rotate_left(n), a.rotate_right(n), a.swap_bytes(), a << n, a >> n,
            a & b, a | b, a ^ b, !a, a / d, a % d, a.div_euclid(d), a.rem_euclid(d), mixed,
        ] {
            h = digest(h, v as u128);
        }
        for v in [a.leading_zeros(), b.trailing_zeros(), mixed.count_ones(),
                  (a < b) as u32, (a >= d) as u32, (a == b) as u32] {
            h = digest(h, v as u128);
        }
        for result in [
            a.checked_add(b), a.checked_sub(b), a.checked_mul(b),
            a.checked_div(d), a.checked_rem(d),
        ] {
            h = digest(h, result.is_some() as u128);
            h = digest(h, result.unwrap_or_default() as u128);
        }
        for (v, carry) in [a.overflowing_add(b), a.overflowing_sub(b), a.overflowing_mul(b)] {
            h = digest(digest(h, v as u128), carry as u128);
        }
        println!("@T {mixed:x} {h:032x}");
    }
}
"#;

const WORKLOAD: &str = r#"
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Pair { a: u64, b: i32 }

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Block { pair: Pair, data: [u64; 6] }

#[inline(never)]
fn spill(mut p: Block, a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64,
         h: u64, tail: (u64, u64)) -> Block {
    let t = a.wrapping_mul(h) ^ b.wrapping_add(g) ^ c.rotate_left(f as u32);
    p.pair.a = p.pair.a.wrapping_add(d ^ e ^ tail.0);
    p.pair.b = p.pair.b.wrapping_sub((t ^ tail.1) as i32);
    for (slot, v) in p.data.iter_mut().zip([a ^ f, b ^ e, c ^ h, d ^ g, t, tail.1]) {
        *slot = slot.wrapping_mul(v | 1).rotate_left(@SHIFT) ^ p.pair.a;
    }
    p
}

enum Event {
    Number(u64),
    Maybe(Option<NonZeroU64>),
    Code { value: Result<NonZeroU64, ()>, tag: u8 },
    Both(Pair, (u64, u64)),
    Empty,
}

#[inline(never)]
fn decode(event: Event) -> u64 {
    match event {
        Event::Number(n @ 1..=31) => n * 7,
        Event::Number(n) if n & 1 == 0 => n.reverse_bits(),
        Event::Number(n) => n,
        Event::Maybe(Some(n)) => n.get().wrapping_neg(),
        Event::Code { value, tag } => match value {
            Ok(n) if tag < 4 => n.get() ^ 0xff,
            Ok(n) => n.get().swap_bytes(),
            Err(()) => tag as u64,
        },
        Event::Both(p, (x, y)) => (x ^ p.a).wrapping_add(y ^ p.b as u64),
        Event::Maybe(None) | Event::Empty => 17,
    }
}

trait Op { fn run(&self, x: u64) -> u64; }
struct Bias(u64);
struct Twist(u32);
impl Op for Bias {
    fn run(&self, x: u64) -> u64 { x.wrapping_add(self.0) }
}
impl Op for Twist {
    fn run(&self, x: u64) -> u64 { x.rotate_right(self.0) }
}

#[inline(never)]
fn dispatch(op: &dyn Op, x: u64) -> u64 { op.run(x) }

#[inline(always)]
fn twice<T, F: Fn(T) -> T>(x: T, f: F) -> T { f(f(x)) }

#[inline(never)]
fn transform<T: Copy, F: FnMut(T) -> T>(xs: &mut [T], mut f: F) {
    for x in xs { *x = f(*x); }
}

#[inline(never)]
fn recurse(x: u64, depth: u32) -> u64 {
    if depth == 0 { return x; }
    let child = recurse(x.rotate_left(depth).wrapping_add(3), depth - 1);
    child.wrapping_mul(x | 1) ^ depth as u64
}

fn workload(x: u64, y: u64, depth: u32) {
    floats!(f32, canon_f32, x as u32, y as u32);
    floats!(f64, canon_f64, x, y);
    const N: usize = @SIDE;
    let mut cells = Vec::with_capacity(N * N);
    let (bias, twist) = (Bias(y), Twist(x as u32));
    let ops: [&dyn Op; 2] = [&bias, &twist];
    let mut state = recurse(x, depth);
    for i in 0..N * N {
        state = dispatch(black_box(ops[i & 1]), state ^ i as u64);
        cells.push(twice(state, |z| z.wrapping_mul(31) ^ y));
    }
    let mut prefix = 0u64;
    transform(&mut cells, |v| {
        prefix = prefix.wrapping_add(v);
        prefix
    });
    let mut bytes = x.to_le_bytes();
    transform(&mut bytes, |b| twice(b, |v| v.wrapping_add(y as u8)));
    println!("scan {prefix:x} {bytes:x?} {cells:x?}");
    let pair = Pair { a: x, b: y as i32 };
    let block = Block { pair, data: [prefix, x, y, !x, !y, 7] };
    // N >= 4, so the first ten cells always exist.
    let p = spill(black_box(block), cells[0], cells[1], cells[2], cells[3], cells[4],
                  cells[5], cells[6], cells[7], (cells[8], cells[9]));
    println!("spill {p:x?}");

    let (left, right) = cells.split_at(cells.len() / 2);
    let dot = left.iter().zip(right.iter().rev())
        .fold(0u64, |s, (&a, &b)| s.wrapping_add(a.wrapping_mul(b)));
    let xor = cells.windows(3).fold(0u64, |v, w| v ^ w[0].wrapping_sub(w[2]));
    let mut map = BTreeMap::<u8, u64>::new();
    let mut text = String::new();
    for (i, row) in cells.chunks_exact(N).enumerate() {
        let sum = row.iter().copied().fold(0u64, u64::wrapping_add);
        let tag = (sum & 7) as u8;
        let nz = NonZeroU64::new(sum & 3);
        let event = match i % 5 {
            0 => Event::Number(sum & 63),
            1 => Event::Maybe(nz),
            2 => Event::Code { value: nz.ok_or(()), tag },
            3 => Event::Both(p.pair, (sum, dot)),
            _ => Event::Empty,
        };
        let v = decode(black_box(event));
        map.entry(tag).and_modify(|old| *old ^= v).or_insert(v);
        text.push(char::from(b'a' + tag));
        println!("row {sum:x} {:x?} {:x?} {v:x}", row.iter().min(), row.iter().max());
    }
    println!("reduce {dot:x} {xor:x} {map:x?} {text}");

    let mut grid = [[0u64; N]; N];
    for (row, src) in grid.iter_mut().zip(cells.chunks_exact(N)) {
        row.copy_from_slice(src);
    }
    let mut r = 1;
    while r < N - 1 {
        for c in 1..N - 1 {
            let vertical = grid[r-1][c].wrapping_add(grid[r+1][c]);
            let horizontal = grid[r][c-1].wrapping_add(grid[r][c+1]);
            grid[r][c] ^= vertical.wrapping_mul(horizontal);
        }
        r += 1;
    }
    let mut i = 0;
    let mut acc = 0u128;
    'outer: loop {
        if i == N { break 'outer; }
        let row = &grid[i];
        i += 1;
        for &v in row {
            if v & 15 == 0 { continue 'outer; }
            acc = digest(acc, v as u128);
        }
    }
    println!("grid {grid:x?} {acc:x}");
}
"#;

const UNWIND: &str = r#"
fn unwind_case() {
    use std::panic::{self, AssertUnwindSafe};
    use std::sync::{Arc, Mutex};
    struct Guard(u32, Arc<Mutex<Vec<u32>>>);
    impl Drop for Guard {
        fn drop(&mut self) { self.1.lock().unwrap().push(self.0); }
    }
    let log = Arc::new(Mutex::new(Vec::new()));
    panic::set_hook(Box::new(|_| {}));
    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        let _first = Guard(1, log.clone());
        { let _early = Guard(2, log.clone()); }
        let _last = Guard(3, log.clone());
        if black_box(true) { panic!("controlled unwind"); }
    }));
    let order = log.lock().unwrap();
    println!("unwind {} {:?}", result.is_err(), *order);
    assert!(result.is_err());
    assert_eq!(&order[..], &[2, 3, 1]);
}
"#;

fn library_name(stem: &str) -> String {
    format!("{}{stem}{}", env::consts::DLL_PREFIX, env::consts::DLL_SUFFIX)
}

fn find_backend_plugin(driver: &str) -> Option<PathBuf> {
    for var in ["WHIZZLER_BACKEND_PLUGIN", "WHIZZLER_PLUGIN", "WZ_GATE_PLUGIN"] {
        if let Some(path) = env::var_os(var).filter(|v| !v.is_empty()) {
            let path = PathBuf::from(path);
            assert!(path.is_file(), "{var}={} is not a file", path.display());
            return Some(path);
        }
    }
    let version = Command::new(driver).arg("-vV").output().ok()?;
    let text = String::from_utf8_lossy(&version.stdout);
    let release = text.lines().find_map(|s| s.strip_prefix("release: "))?;
    let nightly = release.contains("nightly") || release.contains("-dev");
    if !version.status.success() || !nightly {
        return None;
    }
    let profile = Path::new(env!("CARGO_BIN_EXE_whizzler")).parent()?;
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent()?.parent()?;
    let mut dirs = vec![profile.to_owned()];
    let custom = env::var_os("CARGO_TARGET_DIR").filter(|p| !p.is_empty());
    for target in custom.into_iter().map(PathBuf::from).chain([
        profile.parent()?.to_owned(),
        repo.join("v2/crates/wz-mir/target"),
    ]) {
        dirs.extend([target.join("release"), target.join("debug")]);
    }
    let name = library_name("rustc_codegen_whizzler_v2");
    dirs.into_iter().map(|p| p.join(&name)).find(|p| p.is_file())
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(seed: u64) -> Self {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = env::temp_dir().join(format!("wz-rust-{}-{seed}-{stamp}", process::id()));
        fs::create_dir(&dir).expect("create fuzz directory");
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// Files keep a full stdout or stderr pipe from blocking the child during polling.
fn execute(exe: &Path) -> io::Result<Output> {
    let stdout = exe.with_extension("stdout");
    let stderr = exe.with_extension("stderr");
    let mut child = Command::new(exe)
        .stdout(fs::File::create(&stdout)?)
        .stderr(fs::File::create(&stderr)?)
        .spawn()?;
    let start = Instant::now();
    loop {
        let error = match child.try_wait() {
            Ok(Some(status)) => {
                return Ok(Output { status, stdout: fs::read(stdout)?, stderr: fs::read(stderr)? });
            }
            Ok(None) if start.elapsed() < Duration::from_secs(15) => {
                thread::sleep(Duration::from_millis(10));
                continue;
            }
            Ok(None) => io::Error::new(io::ErrorKind::TimedOut, "execution exceeded 15s"),
            Err(e) => e,
        };
        let _ = child.kill();
        let _ = child.wait();
        return Err(error);
    }
}

struct Runner {
    driver: String,
    plugin: PathBuf,
    levels: Vec<String>,
    out_dir: Option<PathBuf>,
    collect: bool,
    stop: AtomicBool,
    failures: Mutex<Vec<Failure>>,
}

struct Failure {
    seed: u64,
    level: String,
    stage: &'static str,
    detail: String,
}

impl Runner {
    fn compile(&self, src: &Path, exe: &Path, level: &str, whizzler: bool) -> Result<(), String> {
        let mut cmd = Command::new(&self.driver);
        cmd.args(["--edition", "2024", "-C", &format!("opt-level={level}")]);
        if whizzler {
            cmd.env("RUSTC_BOOTSTRAP", "1")
                .env("WHIZZLER_VERIFY_EACH_PASS", "1")
                .arg(format!("-Zcodegen-backend={}", self.plugin.display()));
            // Command inherits an explicit WHIZZLER_CORE_LIB.
            if env::var_os("WHIZZLER_CORE_LIB").is_none() {
                let core = self.plugin.with_file_name(library_name("whizzler_core"));
                if core.is_file() {
                    cmd.env("WHIZZLER_CORE_LIB", core);
                }
            }
        }
        let out = cmd.arg(src).arg("-o").arg(exe).output().map_err(|e| e.to_string())?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let ice = "internal compiler error";
        if !out.status.success() || stderr.contains(ice) || stdout.contains(ice) {
            let status = out.status;
            return Err(format!("{status}: {stderr}\n{stdout}"));
        }
        Ok(())
    }

    fn fail(&self, seed: u64, level: &str, stage: &'static str, detail: String, src: &str) {
        if !self.collect {
            self.stop.store(true, Ordering::Relaxed);
        }
        if let Some(dir) = &self.out_dir {
            let base = dir.join(format!("seed_{seed}_O{level}"));
            fs::write(base.with_extension("rs"), src).expect("save failing source");
            let report = format!("seed={seed} opt={level} stage={stage}\n{detail}\n");
            fs::write(base.with_extension("txt"), report).expect("save failure report");
        }
        self.failures.lock().unwrap().push(Failure {
            seed,
            level: level.to_owned(),
            stage,
            detail,
        });
    }

    fn check(&self, seed: u64) {
        let scratch = Scratch::new(seed);
        let source = generate(seed);
        let src = scratch.0.join("case.rs");
        fs::write(&src, &source).expect("write fuzz source");
        let binary = |name: &str| scratch.0.join(format!("{name}{}", env::consts::EXE_SUFFIX));
        let reference = binary("llvm");
        if let Err(err) = self.compile(&src, &reference, "2", false) {
            return self.fail(seed, "2", "LLVM compile", err, &source);
        }
        let expected = match execute(&reference) {
            Ok(out) if out.status.success() => out,
            Ok(out) => return self.fail(seed, "2", "LLVM run", format!("{out:?}"), &source),
            Err(e) => return self.fail(seed, "2", "LLVM run", e.to_string(), &source),
        };
        for level in &self.levels {
            if self.stop.load(Ordering::Relaxed) {
                break;
            }
            let exe = binary(&format!("whizzler_{level}"));
            if let Err(err) = self.compile(&src, &exe, level, true) {
                self.fail(seed, level, "Whizzler compile", err, &source);
                continue;
            }
            let actual = match execute(&exe) {
                Ok(out) => out,
                Err(e) => {
                    self.fail(seed, level, "Whizzler run", e.to_string(), &source);
                    continue;
                }
            };
            let field = if actual.status.code() != expected.status.code() {
                "exit code"
            } else if actual.stdout != expected.stdout {
                "stdout"
            } else if actual.stderr != expected.stderr {
                "stderr"
            } else {
                continue;
            };
            let detail = format!("{field} differs\nLLVM: {expected:?}\nWhizzler: {actual:?}");
            self.fail(seed, level, "compare", detail, &source);
        }
    }
}

fn number<T: std::str::FromStr>(key: &str, default: T) -> T {
    match env::var(key) {
        Ok(value) => value.parse().unwrap_or_else(|_| panic!("invalid {key}={value}")),
        Err(env::VarError::NotPresent) => default,
        Err(e) => panic!("{key}: {e}"),
    }
}

#[test]
fn differential_rust_source_fuzz_matches_llvm() {
    let driver = env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let Some(plugin) = find_backend_plugin(&driver) else {
        eprintln!("skipping Rust source fuzzing; set WHIZZLER_BACKEND_PLUGIN to enable");
        return;
    };
    let count = number("WZ_RUST_FUZZ_SEEDS", 6usize);
    let start = number("WZ_RUST_FUZZ_START", 0u64);
    let jobs = number("WZ_RUST_FUZZ_JOBS", 4usize);
    assert!(jobs > 0, "WZ_RUST_FUZZ_JOBS must be positive");
    let opts = env::var("WZ_RUST_FUZZ_OPTS").unwrap_or_else(|_| "0,2,3".into());
    let mut levels = Vec::new();
    for opt in opts.split(',').map(str::trim) {
        assert!(matches!(opt, "0" | "1" | "2" | "3" | "s" | "z"), "invalid opt level {opt:?}");
        let opt = opt.to_owned();
        if !levels.contains(&opt) {
            levels.push(opt);
        }
    }
    let out_dir = env::var_os("WZ_RUST_FUZZ_OUT_DIR").filter(|s| !s.is_empty()).map(PathBuf::from);
    if let Some(dir) = &out_dir {
        fs::create_dir_all(dir).expect("create WZ_RUST_FUZZ_OUT_DIR");
    }
    let runner = Runner {
        driver,
        plugin,
        levels,
        out_dir,
        collect: env::var("WZ_RUST_FUZZ_COLLECT").as_deref() == Ok("1"),
        stop: AtomicBool::new(false),
        failures: Mutex::new(Vec::new()),
    };
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..jobs.min(count) {
            scope.spawn(|| {
                while !runner.stop.load(Ordering::Relaxed) {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= count {
                        break;
                    }
                    runner.check(start.wrapping_add(index as u64));
                }
            });
        }
    });
    let mut failures = runner.failures.into_inner().unwrap();
    if failures.is_empty() {
        return;
    }
    failures.sort_by(|a, b| (a.seed, &a.level).cmp(&(b.seed, &b.level)));
    eprintln!("seed\topt_level\tstage\tsummary");
    for f in &failures {
        let summary = f.detail.lines().next().unwrap_or_default();
        eprintln!("{}\t{}\t{}\t{summary}", f.seed, f.level, f.stage);
    }
    let first = &failures[0];
    panic!(
        "{} failures; seed {} O{} {}:\n{}",
        failures.len(), first.seed, first.level, first.stage, first.detail
    );
}

#[test]
fn rust_source_generator_is_deterministic_and_balanced() {
    let mut unwinds = 0;
    for seed in 0..16 {
        let src = generate(seed);
        assert_eq!(src, generate(seed));
        assert!(src.starts_with("#![allow(warnings)]"));
        for ty in TYPES {
            assert!(src.contains(&format!("fn test_{ty}(")));
        }
        for token in [
            "fn main()", "black_box(", "wrapping_add", "checked_div", "overflowing_mul",
            "canon_f32", "canon_f64", "#[repr(C)]", "fn spill(", "enum Event", "match ",
            "Option<", "Result<", "chunks_exact", "windows(", "split_at", ".iter().rev()",
            "BTreeMap", "Vec::", "String::", "'outer: loop", "fn recurse", "FnMut", "&dyn Op",
        ] {
            assert!(src.contains(token), "seed {seed} missing {token}");
        }
        unwinds += usize::from(src.contains("catch_unwind"));
        let mut balance = 0i32;
        for byte in src.bytes() {
            match byte {
                b'{' => balance += 1,
                b'}' => balance -= 1,
                _ => {}
            }
            assert!(balance >= 0, "seed {seed} has an unmatched closing brace");
        }
        assert_eq!(balance, 0, "seed {seed} has unclosed braces");
    }
    assert!((1..16).contains(&unwinds));
}
