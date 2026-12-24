use rustc_hash::FxHashMap;

use crate::bpe::MergeScratch;
use crate::cache::{
    pack_arena_hit, pack_inline_hit, pack_short_key_bytes, write_inline_hit_ptr, CacheHit,
    HotLine, ShortKey, ShortPretokenCache, HOT_LINES, HOT_SLOTS,
};
use crate::pretokenize::{advance_pretoken_fast, find_safe_split_point};
use crate::types::{PretokenizerType, Span};

const HOT_MIN_TEXT: usize = 65536;
const HOT_WINDOWS: usize = 16;
const HOT_WINDOW_BYTES: usize = 16384;

pub struct PretokenStore {
    pub short: ShortPretokenCache,
    pub hot: Vec<HotLine>,
    pub hot_basis: usize,
    pub long: FxHashMap<String, Span>,
    pub arena: Vec<u32>,
    pub max_long: usize,
    pub symbols: Vec<u32>,
    pub scratch: MergeScratch,
}

impl PretokenStore {
    pub fn new() -> Self {
        Self {
            short: ShortPretokenCache::new(10),
            hot: vec![HotLine::ZERO; HOT_LINES],
            hot_basis: 0,
            long: FxHashMap::default(),
            arena: Vec::new(),
            max_long: 0,
            symbols: Vec::new(),
            scratch: MergeScratch::new(),
        }
    }

    pub fn for_chunk(shared: &PretokenStore, parts: usize) -> Self {
        let mut short = ShortPretokenCache::empty();
        if shared.short.max_slots > 0 {
            short.max_slots = (shared.short.max_slots / parts).max(512);
        }
        Self {
            short,
            hot: Vec::new(),
            hot_basis: 0,
            long: FxHashMap::default(),
            arena: Vec::new(),
            max_long: if shared.max_long > 0 {
                (shared.max_long / parts).max(8)
            } else {
                0
            },
            symbols: Vec::new(),
            scratch: MergeScratch::new(),
        }
    }

    pub fn clear(&mut self) {
        self.short.clear();
        if self.hot_basis > 0 {
            self.hot.fill(HotLine::ZERO);
            self.hot_basis = 0;
        }
        self.drop_arena();
    }

    fn drop_arena(&mut self) {
        self.arena.clear();
        self.long.clear();
    }

    pub fn pack_symbols(&mut self) -> CacheHit {
        let len = self.symbols.len();
        if (1..=4).contains(&len) {
            return pack_inline_hit(&self.symbols);
        }
        self.spill_symbols()
    }

    fn spill_symbols(&mut self) -> CacheHit {
        let offset = self.arena.len();
        self.arena.extend_from_slice(&self.symbols);
        pack_arena_hit(offset as u32, self.symbols.len() as u32)
    }

    pub fn remember_short(&mut self, key: ShortKey, hit: CacheHit) -> CacheHit {
        if !self.short.insert(key, hit) {
            return hit;
        }
        self.drop_arena();
        let fresh = self.pack_symbols();
        let _ = self.short.insert(key, fresh);
        fresh
    }

    pub fn remember_long(&mut self, text: String) -> CacheHit {
        if self.max_long > 0
            && (self.long.len() >= self.max_long || self.arena.len() >= self.max_long * 4)
        {
            self.clear();
        }
        let hit = self.spill_symbols();
        self.long.insert(
            text,
            Span {
                start: (hit.ext & 0xFFFF_FFFF) as usize,
                end: (hit.ext >> 32) as usize,
            },
        );
        hit
    }

    #[inline]
    pub fn find_long(&self, text: &str) -> Option<CacheHit> {
        if self.long.is_empty() {
            return None;
        }
        self.long
            .get(text)
            .map(|span| pack_arena_hit(span.start as u32, span.end as u32))
    }

    fn load_symbols(&mut self, from: &PretokenStore, hit: CacheHit) {
        self.symbols.clear();
        let offset = (hit.ext & 0xFFFF_FFFF) as usize;
        let len = (hit.ext >> 32) as usize;
        self.symbols.extend_from_slice(&from.arena[offset..offset + len]);
    }

    pub fn absorb(&mut self, from: &PretokenStore) {
        for i in 0..from.short.capacity() {
            if let Some(e) = from.short.entry(i) {
                if self.short.lookup(e.key).is_some() {
                    continue;
                }
                if (e.hit.val >> 60) > 0 {
                    if self.short.insert(e.key, e.hit) {
                        self.drop_arena();
                    }
                } else {
                    self.load_symbols(from, e.hit);
                    let hit = self.spill_symbols();
                    let _ = self.remember_short(e.key, hit);
                }
            }
        }
        for (key, span) in &from.long {
            if self.find_long(key).is_none() {
                let hit = pack_arena_hit(span.start as u32, span.end as u32);
                self.load_symbols(from, hit);
                let _ = self.remember_long(key.clone());
            }
        }
    }

    pub fn refresh_hot(
        &mut self,
        scheme: PretokenizerType,
        text: &str,
        start: usize,
        end: usize,
    ) {
        let n = end - start;
        let tight = self.short.max_slots > 0 && self.short.max_slots < HOT_SLOTS * 4;
        if n < HOT_MIN_TEXT
            || n / 4 < self.hot_basis
            || tight
        {
            return;
        }
        let b = text.as_bytes();
        let mut weights = vec![0u32; self.short.capacity()];
        let mut done = start;
        for w in 0..HOT_WINDOWS {
            let from = done.max(start + (n / HOT_WINDOWS) * w);
            let mut at = if from == start {
                start
            } else {
                find_safe_split_point(b, from, end)
            };
            let stop = find_safe_split_point(b, (at + HOT_WINDOW_BYTES).min(end), end);
            while at < stop {
                let next = advance_pretoken_fast(scheme, text, b, at, stop);
                if next - at <= 15 {
                    if let Some(slot) = self.short.slot_of(pack_short_key_bytes(b, at, next)) {
                        weights[slot] += 1;
                    }
                }
                at = next;
            }
            done = at;
        }
        self.hot = self.short.build_hot(&weights);
        self.hot_basis = n;
    }
}

impl Default for PretokenStore {
    fn default() -> Self {
        Self::new()
    }
}

/// Output token buffer that writes directly into uninitialized spare capacity (no zero-fill pass).
pub struct TokenSink {
    pub buf: Vec<u32>,
}

impl TokenSink {
    #[inline]
    pub fn for_bytes(n: usize) -> Self {
        Self {
            buf: Vec::with_capacity(n / 3 + 256),
        }
    }

    #[inline(always)]
    pub fn reserve(&mut self, spare: usize) {
        self.buf.reserve(spare);
    }

    #[inline(always)]
    pub fn push(&mut self, id: u32) {
        self.buf.push(id);
    }

    #[inline(always)]
    pub fn append(&mut self, ids: &[u32]) {
        self.buf.extend_from_slice(ids);
    }

    #[inline(always)]
    pub fn append_hit(&mut self, hit: CacheHit, arena: &[u32]) {
        let n = (hit.val >> 60) as usize;
        if n == 0 {
            let offset = (hit.ext & 0xFFFF_FFFF) as usize;
            let len = (hit.ext >> 32) as usize;
            self.append(&arena[offset..offset + len]);
            return;
        }
        self.buf.reserve(4);
        let len = self.buf.len();
        unsafe {
            write_inline_hit_ptr(self.buf.as_mut_ptr().add(len), hit);
            self.buf.set_len(len + n);
        }
    }

    #[inline(always)]
    pub fn into_vec(self) -> Vec<u32> {
        self.buf
    }
}
