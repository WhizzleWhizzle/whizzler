#![allow(dead_code, unused_variables)]

#[derive(Clone, Copy)]
pub struct Point<T> {
    pub x: T,
    pub y: T,
}

#[derive(Default)]
pub struct Inner {
    pub points: Vec<Point<f64>>,
}

#[derive(Default)]
pub struct State {
    pub inner: Inner,
}

impl State {
    fn new() -> Self {
        Self::default()
    }
    fn process(&mut self, p: &[Point<f64>]) -> Result<(), String> {
        if p.len() < 3 {
            return Err("few".into());
        }
        self.inner.points = p.to_vec();
        Ok(())
    }
}

struct Hasher {
    h: u64,
    n: usize,
    raw: Option<Vec<u8>>,
}

impl Hasher {
    fn new(keep_raw: bool) -> Self {
        Self {
            h: 0xcbf2_9ce4_8422_2325,
            n: 0,
            raw: keep_raw.then(Vec::new),
        }
    }
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.n += 1;
        }
    }
}

type Gen = fn(usize, u64) -> Vec<Point<f64>>;

fn gen_pts(n: usize, seed: u64) -> Vec<Point<f64>> {
    vec![Point { x: n as f64, y: seed as f64 }; n]
}

fn run_shapes(shapes: &[(&str, Gen)]) -> usize {
    let sizes = [3usize, 4];
    let seeds: [u64; 5] = [0, 1, 7, 9, 11];
    let mut state = State::new();
    let keep_raw = std::env::var_os("RAW").is_some();
    let mut total = 0usize;
    for &(_name, gen_fn) in shapes {
        for n in sizes {
            for seed in seeds {
                for _ in 0..2 {
                    let raw = gen_fn(n, seed);
                    let pts = raw;
                    let res = state.process(&pts);
                    let mut h = Hasher::new(keep_raw);
                    match res {
                        Ok(()) => {
                            h.bytes(b"OK");
                            total += h.n;
                        }
                        Err(_e) => {}
                    }
                }
            }
        }
    }
    total
}

fn main() {
    let empty: [(&str, Gen); 0] = [];
    let sizes = [3usize, 4];
    let seeds: [u64; 5] = [0, 1, 7, 9, 11];
    let mut state = State::new();
    let keep_raw = std::env::var_os("RAW").is_some();
    for (_name, gen_fn) in empty {
        for n in sizes {
            for seed in seeds {
                for _ in 0..2 {
                    let raw = gen_fn(n, seed);
                    let pts = raw;
                    let res = state.process(&pts);
                    let mut h = Hasher::new(keep_raw);
                    match res {
                        Ok(()) => h.bytes(b"OK"),
                        Err(_e) => {}
                    }
                    println!();
                }
            }
        }
    }
    let count = run_shapes(&[("poly", gen_pts)]);
    println!("issue24 ok {count}");
}
