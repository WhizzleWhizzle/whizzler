use super::MBlockInfo;

/// Appends all remaining unplaced (cold) blocks in fallthrough traces while preserving
/// dominator-first and valid RPO order in `O(B + E)` time via incremental `remaining_preds`.
pub(super) fn append_cold_traces(
    blocks: &[MBlockInfo],
    idom: &[u32],
    placed: &mut [bool],
    order: &mut Vec<usize>,
) {
    let mut remaining_preds: Vec<usize> = blocks
        .iter()
        .map(|b| b.preds.iter().filter(|&&p| !placed[p as usize]).count())
        .collect();
    for seed in 1..blocks.len() {
        let mut next = (!placed[seed]).then_some(seed);
        while let Some(cur) = next {
            placed[cur] = true;
            order.push(cur);
            for &s in &blocks[cur].succs {
                let rem = &mut remaining_preds[s as usize];
                *rem = rem.saturating_sub(1);
            }
            next = blocks[cur]
                .succs
                .iter()
                .map(|&s| s as usize)
                .filter(|&s| !placed[s] && placed[idom[s] as usize])
                .min_by_key(|&s| (remaining_preds[s], s));
        }
    }
}
