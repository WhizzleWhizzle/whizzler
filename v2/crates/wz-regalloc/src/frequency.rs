//! Static estimate of how often each block runs per call of the function.

/// Share of a two-way branch that is assumed to go to a cold successor.
const COLD_SHARE: f64 = 1.0 / 64.0;
/// Flow through nested loops settles within a few sweeps; the estimate need not be exact.
const MAX_SWEEPS: usize = 8;

/// Runs of every block for one run of the entry, which is block 0.
///
/// Branches are taken evenly except towards cold blocks. Each loop level counts ten times, like
/// the spill weights.
pub(crate) fn estimate(succs: &[Vec<u32>], preds: &[Vec<u32>], depth: &[u32], cold: &[bool]) -> Vec<f64> {
    let share = |from: usize, to: usize| -> f64 {
        let weight = |block: u32| if cold[block as usize] && !cold[from] { COLD_SHARE } else { 1.0 };
        let total: f64 = succs[from].iter().map(|&succ| weight(succ)).sum();
        weight(to as u32) / total
    };
    let mut flow = vec![0.0f64; succs.len()];
    for _ in 0..MAX_SWEEPS {
        let mut settled = true;
        for block in 0..flow.len() {
            let entered = if block == 0 { 1.0 } else { 0.0 };
            let incoming: f64 = preds[block]
                .iter()
                .map(|&pred| flow[pred as usize] * share(pred as usize, block))
                .sum();
            let updated = entered + incoming;
            settled &= (updated - flow[block]).abs() <= updated * 0.01;
            flow[block] = updated;
        }
        if settled {
            break;
        }
    }
    for (runs, &level) in flow.iter_mut().zip(depth) {
        *runs *= 10f64.powi(level.min(5) as i32);
    }
    flow
}

#[cfg(test)]
mod tests {
    use super::*;

    fn estimate_edges(blocks: usize, edges: &[(u32, u32)], depth: &[u32], cold: &[usize]) -> Vec<f64> {
        let mut succs = vec![Vec::new(); blocks];
        let mut preds = vec![Vec::new(); blocks];
        for &(from, to) in edges {
            succs[from as usize].push(to);
            preds[to as usize].push(from);
        }
        let is_cold: Vec<bool> = (0..blocks).map(|block| cold.contains(&block)).collect();
        estimate(&succs, &preds, depth, &is_cold)
    }

    #[test]
    fn a_diamond_splits_and_joins() {
        let runs = estimate_edges(4, &[(0, 1), (0, 2), (1, 3), (2, 3)], &[0; 4], &[]);
        assert_eq!(runs, vec![1.0, 0.5, 0.5, 1.0]);
    }

    #[test]
    fn a_cold_side_is_rare() {
        let runs = estimate_edges(4, &[(0, 1), (0, 2), (1, 3), (2, 3)], &[0; 4], &[2]);
        assert!(runs[2] < 0.02 && runs[1] > 0.98, "{runs:?}");
        assert!((runs[3] - 1.0).abs() < 1e-9, "{runs:?}");
    }

    #[test]
    fn everything_that_enters_a_loop_leaves_it() {
        let runs = estimate_edges(3, &[(0, 1), (1, 1), (1, 2)], &[0, 1, 0], &[]);
        assert!(runs[1] > 10.0, "{runs:?}");
        assert!(runs[2] > 0.95, "{runs:?}");
    }
}
