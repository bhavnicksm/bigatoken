const FIB_CACHE_MULT: u64 = 11400714819323198485;
pub const INLINE_ID_MASK: u64 = 0x3FFF_FFFF; // 30 bits

pub const SLOT_WORDS: usize = 4;
const FIRST_LOG2: u32 = 10;

pub const HOT_LOG2: u32 = 13;
const HOT_SHIFT: u32 = 52; // 65 - HOT_LOG2
pub const HOT_SLOTS: usize = 8192;
pub const HOT_WORDS: usize = HOT_SLOTS * SLOT_WORDS;
pub const HOT_LINES: usize = HOT_SLOTS / 2;

/// 64-byte cache-line aligned 2-way set (2 × 4 × u64 = 64 bytes).
/// Guarantees both ways of every hot-table set reside in the same single L1/L2 cache line.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct HotLine(pub [u64; 8]);

impl HotLine {
    pub const ZERO: Self = Self([0u64; 8]);
} // 32768 u64 = 256 KiB

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortKey {
    pub lo: u64,
    pub hi: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheHit {
    pub val: u64,
    pub ext: u64,
}

pub const MISS: CacheHit = CacheHit { val: 0, ext: 0 };

#[derive(Clone, Copy, Debug)]
pub struct ShortEntry {
    pub key: ShortKey,
    pub hit: CacheHit,
}

const KEEP_LO: [u64; 16] = [
    0x0,
    0xFF,
    0xFFFF,
    0xFF_FFFF,
    0xFFFF_FFFF,
    0xFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF,
    0xFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
];

const KEEP_HI: [u64; 16] = [
    0x0,
    0x0,
    0x0,
    0x0,
    0x0,
    0x0,
    0x0,
    0x0,
    0x0,
    0xFF,
    0xFFFF,
    0xFF_FFFF,
    0xFFFF_FFFF,
    0xFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF,
    0xFF_FFFF_FFFF_FFFF,
];

/// # Safety
/// Requires `n <= 15` and at least 16 readable bytes at `ptr`.
#[inline(always)]
pub unsafe fn pack_short_key_ptr(ptr: *const u8, n: usize) -> ShortKey {
    let lo = (ptr as *const u64).read_unaligned().to_le() & *KEEP_LO.get_unchecked(n);
    let hi = (ptr.add(8) as *const u64).read_unaligned().to_le() & *KEEP_HI.get_unchecked(n);
    ShortKey {
        lo,
        hi: hi | ((n as u64) << 56),
    }
}

#[inline(always)]
pub fn pack_short_key_words(b: &[u8], start: usize, n: usize) -> ShortKey {
    debug_assert!(n <= 15 && start + 16 <= b.len());
    unsafe { pack_short_key_ptr(b.as_ptr().add(start), n) }
}

#[cold]
fn pack_short_key_tail(b: &[u8], start: usize, end: usize) -> ShortKey {
    let n = end - start;
    let mut lo = 0u64;
    let mut hi = (n as u64) << 56;
    for i in 0..n {
        let c = b[start + i] as u64;
        if i < 8 {
            lo |= c << (i * 8);
        } else {
            hi |= c << ((i - 8) * 8);
        }
    }
    ShortKey { lo, hi }
}

#[inline(always)]
pub fn pack_short_key_bytes(b: &[u8], start: usize, end: usize) -> ShortKey {
    if b.len() - start >= 16 {
        return pack_short_key_words(b, start, end - start);
    }
    pack_short_key_tail(b, start, end)
}

pub fn pack_inline_hit(tokens: &[u32]) -> CacheHit {
    let n = tokens.len();
    let mut val = (n as u64) << 60;
    let mut ext = 0u64;
    if n >= 1 {
        val |= (tokens[0] as u64) & INLINE_ID_MASK;
    }
    if n >= 2 {
        val |= ((tokens[1] as u64) & INLINE_ID_MASK) << 30;
    }
    if n >= 3 {
        ext |= (tokens[2] as u64) & INLINE_ID_MASK;
    }
    if n >= 4 {
        ext |= ((tokens[3] as u64) & INLINE_ID_MASK) << 30;
    }
    CacheHit { val, ext }
}

#[inline(always)]
pub fn pack_arena_hit(offset: u32, len: u32) -> CacheHit {
    CacheHit {
        val: 0,
        ext: (offset as u64) | ((len as u64) << 32),
    }
}

/// # Safety
/// Caller must guarantee `dst` has room for at least 4 writable `u32` values.
#[inline(always)]
pub unsafe fn write_inline_hit_ptr(dst: *mut u32, hit: CacheHit) {
    *dst = (hit.val & INLINE_ID_MASK) as u32;
    *dst.add(1) = ((hit.val >> 30) & INLINE_ID_MASK) as u32;
    *dst.add(2) = (hit.ext & INLINE_ID_MASK) as u32;
    *dst.add(3) = ((hit.ext >> 30) & INLINE_ID_MASK) as u32;
}

#[inline(always)]
fn hash_short_key(k: ShortKey, shift: u32) -> usize {
    let mixed = (k.lo ^ k.hi.wrapping_mul(FIB_CACHE_MULT)).wrapping_mul(FIB_CACHE_MULT);
    (mixed >> shift) as usize
}

#[inline(always)]
pub fn hot_base(key: ShortKey) -> usize {
    hash_short_key(key, HOT_SHIFT) * (SLOT_WORDS * 2)
}

/// Lookup over raw slot pointer.
///
/// # Safety
/// Caller guarantees `slots` points to a non-empty power-of-2 table of size `(mask + 1) * SLOT_WORDS`
/// with at least one empty slot.
#[inline(always)]
pub unsafe fn probe_slots_ptr(slots: *const u64, mask: usize, shift: u32, key: ShortKey) -> CacheHit {
    let mut slot = hash_short_key(key, shift) & mask;
    loop {
        let base = slot * SLOT_WORDS;
        let hi = *slots.add(base + 1);
        if hi == key.hi && *slots.add(base) == key.lo {
            return CacheHit {
                val: *slots.add(base + 2),
                ext: *slots.add(base + 3),
            };
        }
        if hi == 0 {
            return MISS;
        }
        slot = (slot + 1) & mask;
    }
}

pub struct ShortPretokenCache {
    pub slots: Vec<u64>,
    pub count: usize,
    pub mask: usize,
    pub shift: u32,
    pub max_slots: usize,
    pub generations: usize,
}

impl ShortPretokenCache {
    pub fn new(initial_log2: u32) -> Self {
        let cap = 1usize << initial_log2;
        Self {
            slots: vec![0u64; cap * SLOT_WORDS],
            count: 0,
            mask: cap - 1,
            shift: 64 - initial_log2,
            max_slots: 0,
            generations: 0,
        }
    }

    pub fn empty() -> Self {
        Self {
            slots: Vec::new(),
            count: 0,
            mask: 0,
            shift: 0,
            max_slots: 0,
            generations: 0,
        }
    }

    pub fn clear(&mut self) {
        self.slots.fill(0);
        self.count = 0;
        self.generations += 1;
    }

    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.slots.len() / SLOT_WORDS
    }

    #[inline(always)]
    pub fn entry(&self, i: usize) -> Option<ShortEntry> {
        let base = i * SLOT_WORDS;
        let hi = self.slots[base + 1];
        if hi == 0 {
            return None;
        }
        Some(ShortEntry {
            key: ShortKey {
                lo: self.slots[base],
                hi,
            },
            hit: CacheHit {
                val: self.slots[base + 2],
                ext: self.slots[base + 3],
            },
        })
    }

    #[inline(always)]
    pub fn lookup(&self, key: ShortKey) -> Option<CacheHit> {
        if self.count == 0 {
            return None;
        }
        let hit = unsafe { probe_slots_ptr(self.slots.as_ptr(), self.mask, self.shift, key) };
        if hit == MISS {
            None
        } else {
            Some(hit)
        }
    }

    fn grow(&mut self) {
        let old_words = self.slots.len();
        let new_log2 = if old_words == 0 {
            FIRST_LOG2
        } else {
            65 - self.shift
        };
        let new_cap = 1usize << new_log2;
        let new_mask = new_cap - 1;
        let new_shift = 64 - new_log2;
        let mut grown = vec![0u64; new_cap * SLOT_WORDS];
        let mut at = 0usize;
        while at < old_words {
            let lo = self.slots[at];
            let hi = self.slots[at + 1];
            if hi != 0 {
                let mut s = hash_short_key(ShortKey { lo, hi }, new_shift) & new_mask;
                while grown[s * SLOT_WORDS + 1] != 0 {
                    s = (s + 1) & new_mask;
                }
                let base = s * SLOT_WORDS;
                grown[base] = lo;
                grown[base + 1] = hi;
                grown[base + 2] = self.slots[at + 2];
                grown[base + 3] = self.slots[at + 3];
            }
            at += SLOT_WORDS;
        }
        self.slots = grown;
        self.mask = new_mask;
        self.shift = new_shift;
    }

    pub fn insert(&mut self, key: ShortKey, hit: CacheHit) -> bool {
        let mut wiped = false;
        let cap = self.slots.len() / SLOT_WORDS;
        if self.max_slots > 0 && (self.count + 1) * 4 >= self.max_slots * 3 {
            self.clear();
            wiped = true;
        }
        if (self.count + 1) * 4 >= cap * 3 {
            self.grow();
        }
        let mut slot = hash_short_key(key, self.shift) & self.mask;
        loop {
            let base = slot * SLOT_WORDS;
            let kh = self.slots[base + 1];
            if kh == 0 || (kh == key.hi && self.slots[base] == key.lo) {
                if kh == 0 {
                    self.count += 1;
                }
                self.slots[base] = key.lo;
                self.slots[base + 1] = key.hi;
                self.slots[base + 2] = hit.val;
                self.slots[base + 3] = hit.ext;
                return wiped;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    pub fn slot_of(&self, key: ShortKey) -> Option<usize> {
        if self.count == 0 {
            return None;
        }
        let mut slot = hash_short_key(key, self.shift) & self.mask;
        while self.slots[slot * SLOT_WORDS + 1] != 0 {
            if self.slots[slot * SLOT_WORDS + 1] == key.hi
                && self.slots[slot * SLOT_WORDS] == key.lo
            {
                return Some(slot);
            }
            slot = (slot + 1) & self.mask;
        }
        None
    }

    pub fn build_hot(&self, weights: &[u32]) -> Vec<HotLine> {
        let mut hot = vec![HotLine::ZERO; HOT_LINES];
        let mut taken = vec![0u32; HOT_SLOTS];
        for (i, &w) in weights.iter().enumerate().take(self.capacity()) {
            let Some(e) = self.entry(i) else {
                continue;
            };
            let n = e.hit.val >> 60;
            if n == 0 || n > 3 {
                continue;
            }
            let weight = w + 1;
            let base = hot_base(e.key);
            let slot = base / SLOT_WORDS;
            let line = slot >> 1;
            if weight <= taken[slot + 1] {
                continue;
            }
            let dst_off = if weight > taken[slot] {
                for k in 0..SLOT_WORDS {
                    hot[line].0[SLOT_WORDS + k] = hot[line].0[k];
                }
                taken[slot + 1] = taken[slot];
                taken[slot] = weight;
                0
            } else {
                taken[slot + 1] = weight;
                SLOT_WORDS
            };
            hot[line].0[dst_off] = e.key.lo;
            hot[line].0[dst_off + 1] = e.key.hi;
            hot[line].0[dst_off + 2] =
                (e.hit.val & INLINE_ID_MASK) | (((e.hit.val >> 30) & INLINE_ID_MASK) << 32);
            hot[line].0[dst_off + 3] = (e.hit.ext & INLINE_ID_MASK) | (n << 32);
        }
        hot
    }
}
