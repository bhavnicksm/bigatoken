use crate::types::NO_MERGE;

const PAIR_ID_MASK: u64 = 0x1F_FFFF; // 21 bits: up to 2,097,151
const PAIR_KEY_MASK: u64 = 0xFFFF_FFFF_FFC0_0000; // top 42 bits
const FIB_HASH_MULT: u64 = 11400714819323198485;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MergeRule {
    pub left: u32,
    pub right: u32,
    pub rank: u32,
    pub merged: u32,
}

pub struct PairRankTable {
    dense: Box<[u32; 65536]>,
    slots: Vec<u64>,
    rank_to_merged: Vec<u32>,
    mask: usize,
    shift: u32,
}

#[inline(always)]
fn pack_pair_slot(left: u32, right: u32, rank: u32) -> u64 {
    let l = (left as u64) & PAIR_ID_MASK;
    let r = (right as u64) & PAIR_ID_MASK;
    let m = (rank as u64) & PAIR_ID_MASK;
    (l << 43) | (r << 22) | (m << 1) | 1
}

#[inline(always)]
fn pair_hash(left: u32, right: u32, shift: u32) -> usize {
    let key = ((left as u64) << 32) | (right as u64);
    (key.wrapping_mul(FIB_HASH_MULT) >> shift) as usize
}

impl PairRankTable {
    pub fn build(rules: &[MergeRule]) -> Self {
        let mut dense = Box::new([NO_MERGE; 65536]);

        let mut sparse_count: usize = 0;
        let mut needs_indirection = false;
        let mut max_rank: usize = 0;
        for &r in rules {
            if r.left >= 256 || r.right >= 256 {
                sparse_count += 1;
            }
            if r.rank != r.merged {
                needs_indirection = true;
            }
            if (r.rank as usize) > max_rank {
                max_rank = r.rank as usize;
            }
        }

        let mut rank_to_merged = Vec::new();
        if needs_indirection && !rules.is_empty() {
            rank_to_merged.resize(max_rank + 1, NO_MERGE);
            for &r in rules {
                rank_to_merged[r.rank as usize] = r.merged;
            }
        }

        let mut log2_cap: u32 = 4;
        let mut cap: usize = 16;
        let min_cap = sparse_count * 2 + 16;
        while cap < min_cap {
            cap *= 2;
            log2_cap += 1;
        }
        let mask = cap - 1;
        let shift = 64 - log2_cap;
        let mut slots = vec![0u64; cap];

        for &r in rules {
            if r.left < 256 && r.right < 256 {
                let idx = (r.left as usize) * 256 + (r.right as usize);
                if dense[idx] == NO_MERGE || r.rank < dense[idx] {
                    dense[idx] = r.rank;
                }
            } else {
                let key_bits = (((r.left as u64) & PAIR_ID_MASK) << 43)
                    | (((r.right as u64) & PAIR_ID_MASK) << 22);
                let mut slot = pair_hash(r.left, r.right, shift) & mask;
                loop {
                    let cur = slots[slot];
                    if cur == 0 {
                        slots[slot] = pack_pair_slot(r.left, r.right, r.rank);
                        break;
                    }
                    if (cur & PAIR_KEY_MASK) == key_bits {
                        let prev_r = ((cur >> 1) & PAIR_ID_MASK) as u32;
                        if r.rank < prev_r {
                            slots[slot] = pack_pair_slot(r.left, r.right, r.rank);
                        }
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        }

        Self {
            dense,
            slots,
            rank_to_merged,
            mask,
            shift,
        }
    }

    #[inline(always)]
    pub fn rank(&self, left: u32, right: u32) -> u32 {
        if left < 256 && right < 256 {
            return self.dense[((left as usize) << 8) | (right as usize)];
        }
        let key_bits =
            (((left as u64) & PAIR_ID_MASK) << 43) | (((right as u64) & PAIR_ID_MASK) << 22);
        let mut slot = pair_hash(left, right, self.shift) & self.mask;
        let ptr = self.slots.as_ptr();
        loop {
            let cur = unsafe { *ptr.add(slot) };
            if cur == 0 {
                return NO_MERGE;
            }
            if (cur & PAIR_KEY_MASK) == key_bits {
                return ((cur >> 1) & PAIR_ID_MASK) as u32;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline(always)]
    pub fn merged_id(&self, rank: u32) -> u32 {
        if self.rank_to_merged.is_empty() {
            return rank;
        }
        self.rank_to_merged[rank as usize]
    }
}
