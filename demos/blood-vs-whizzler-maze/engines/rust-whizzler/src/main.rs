use std::collections::VecDeque;
use std::env;
use std::fs;
use std::io::{self, Read};
use std::time::Instant;

// Identical BFS kernel to bench/workloads/bfs_race.rs, compiled unchanged by
// Whizzler v2, Forge, and Cargo (LLVM).
fn bfs(edges: &[Vec<usize>], start: usize, goal: usize, record: bool) -> Vec<usize> {
    let mut parent = vec![usize::MAX; edges.len()];
    let mut queue = VecDeque::new();
    queue.push_back(start);
    parent[start] = start;
    while let Some(u) = queue.pop_front() {
        if record {
            println!("{} {}", u, parent[u]);
        }
        if u == goal {
            let mut path = vec![goal];
            let mut at = goal;
            while at != start {
                at = parent[at];
                path.push(at);
            }
            path.reverse();
            return path;
        }
        for &v in &edges[u] {
            if parent[v] == usize::MAX {
                parent[v] = u;
                queue.push_back(v);
            }
        }
    }
    Vec::new()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let text = if args.len() > 1 {
        fs::read_to_string(&args[1]).expect("failed to read maze file")
    } else {
        let mut s = String::new();
        io::stdin().read_to_string(&mut s).expect("failed to read stdin");
        s
    };

    let mut input = text.split_whitespace().map(|s| s.parse::<usize>().unwrap());
    let count = input.next().unwrap();
    let start = input.next().unwrap();
    let goal = input.next().unwrap();
    let repeats = input.next().unwrap();

    let mut edges = Vec::with_capacity(count);
    for _ in 0..count {
        let degree = input.next().unwrap();
        let mut row = Vec::with_capacity(degree);
        for _ in 0..degree {
            row.push(input.next().unwrap());
        }
        edges.push(row);
    }

    let solution = bfs(&edges, start, goal, true);
    print!("path");
    for node in &solution {
        print!(" {}", node);
    }
    println!();

    let mut total: usize = 0;
    let begin = Instant::now();
    for _ in 0..repeats {
        let route = bfs(&edges, start, goal, false);
        total += route.len();
    }
    let elapsed_ns = begin.elapsed().as_nanos() as u64;
    assert_eq!(total, solution.len() * repeats);
    println!("result {} {}", total, elapsed_ns);
}
