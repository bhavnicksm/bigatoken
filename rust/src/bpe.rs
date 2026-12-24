use crate::pair_table::PairRankTable;
use crate::types::NO_MERGE;

const SMALL_MERGE_MAX: usize = 32;

pub struct MergeScratch {
    next: Vec<u32>,
    prev: Vec<u32>,
    heap: Vec<u64>,
    ranks: Vec<u32>,
}

impl MergeScratch {
    pub fn new() -> Self {
        Self {
            next: Vec::new(),
            prev: Vec::new(),
            heap: Vec::new(),
            ranks: Vec::new(),
        }
    }
}

impl Default for MergeScratch {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn heap_push(h: &mut Vec<u64>, val: u64) {
    h.push(val);
    let mut i = h.len() - 1;
    while i > 0 {
        let parent = (i - 1) >> 1;
        if h[i] < h[parent] {
            h.swap(i, parent);
            i = parent;
        } else {
            break;
        }
    }
}

#[inline(always)]
fn heap_pop(h: &mut Vec<u64>) -> Option<u64> {
    if h.is_empty() {
        return None;
    }
    let top = h[0];
    let last = h.pop().unwrap();
    if !h.is_empty() {
        h[0] = last;
        let n = h.len();
        let mut i = 0usize;
        loop {
            let l = (i << 1) + 1;
            let r = l + 1;
            let mut smallest = i;
            if l < n && h[l] < h[smallest] {
                smallest = l;
            }
            if r < n && h[r] < h[smallest] {
                smallest = r;
            }
            if smallest == i {
                break;
            }
            h.swap(i, smallest);
            i = smallest;
        }
    }
    Some(top)
}

pub fn bpe_merge_small(table: &PairRankTable, symbols: &mut Vec<u32>, scratch: &mut MergeScratch) {
    let n = symbols.len();
    if n < 2 {
        return;
    }
    scratch.ranks.clear();
    scratch.ranks.reserve(n - 1);
    for i in 0..(n - 1) {
        scratch.ranks.push(table.rank(symbols[i], symbols[i + 1]));
    }
    let mut cur_len = n;
    while cur_len >= 2 {
        let mut best_rank = NO_MERGE;
        let mut best_pos = 0usize;
        for (i, &r) in scratch.ranks.iter().enumerate().take(cur_len - 1) {
            if r < best_rank {
                best_rank = r;
                best_pos = i;
            }
        }
        if best_rank == NO_MERGE {
            break;
        }
        symbols[best_pos] = table.merged_id(best_rank);
        let mut k = best_pos + 1;
        while k + 1 < cur_len {
            symbols[k] = symbols[k + 1];
            if k + 2 < cur_len {
                scratch.ranks[k] = scratch.ranks[k + 1];
            }
            k += 1;
        }
        cur_len -= 1;
        if best_pos > 0 {
            scratch.ranks[best_pos - 1] = table.rank(symbols[best_pos - 1], symbols[best_pos]);
        }
        if best_pos + 1 < cur_len {
            scratch.ranks[best_pos] = table.rank(symbols[best_pos], symbols[best_pos + 1]);
        }
    }
    symbols.truncate(cur_len);
}

pub fn bpe_merge_heap(table: &PairRankTable, symbols: &mut Vec<u32>, scratch: &mut MergeScratch) {
    let n = symbols.len();
    if n < 2 {
        return;
    }
    scratch.next.clear();
    scratch.prev.clear();
    scratch.heap.clear();
    scratch.next.reserve(n);
    scratch.prev.reserve(n);
    for i in 0..n {
        scratch.next.push(if i + 1 < n { (i + 1) as u32 } else { NO_MERGE });
        scratch.prev.push(if i == 0 { NO_MERGE } else { (i - 1) as u32 });
    }
    for i in 0..(n - 1) {
        let m = table.rank(symbols[i], symbols[i + 1]);
        if m != NO_MERGE {
            heap_push(&mut scratch.heap, ((m as u64) << 32) | (i as u64));
        }
    }
    while let Some(entry) = heap_pop(&mut scratch.heap) {
        let pos = (entry & 0xFFFF_FFFF) as usize;
        let expected = (entry >> 32) as u32;
        let right_u32 = scratch.next[pos];
        if right_u32 == NO_MERGE {
            continue;
        }
        let right = right_u32 as usize;
        let merged_rank = table.rank(symbols[pos], symbols[right]);
        if merged_rank == expected {
            symbols[pos] = table.merged_id(merged_rank);
            let rr = scratch.next[right];
            scratch.next[pos] = rr;
            if rr != NO_MERGE {
                scratch.prev[rr as usize] = pos as u32;
            }
            scratch.next[right] = NO_MERGE;

            let left = scratch.prev[pos];
            if left != NO_MERGE {
                let lm = table.rank(symbols[left as usize], symbols[pos]);
                if lm != NO_MERGE {
                    heap_push(&mut scratch.heap, ((lm as u64) << 32) | (left as u64));
                }
            }
            let nr = scratch.next[pos];
            if nr != NO_MERGE {
                let rm = table.rank(symbols[pos], symbols[nr as usize]);
                if rm != NO_MERGE {
                    heap_push(&mut scratch.heap, ((rm as u64) << 32) | (pos as u64));
                }
            }
        }
    }
    let mut write = 0usize;
    let mut idx = 0usize;
    loop {
        symbols[write] = symbols[idx];
        write += 1;
        let nxt = scratch.next[idx];
        if nxt == NO_MERGE {
            break;
        }
        idx = nxt as usize;
    }
    symbols.truncate(write);
}

#[inline]
pub fn bpe_merge(table: &PairRankTable, symbols: &mut Vec<u32>, scratch: &mut MergeScratch) {
    if symbols.len() <= SMALL_MERGE_MAX {
        bpe_merge_small(table, symbols, scratch);
    } else {
        bpe_merge_heap(table, symbols, scratch);
    }
}
