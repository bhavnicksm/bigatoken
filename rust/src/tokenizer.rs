use base64::Engine;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::Deserialize;

use crate::bpe::bpe_merge;
use crate::cache::{
    hot_base, pack_short_key_bytes, pack_short_key_ptr, probe_slots_ptr, write_inline_hit_ptr,
    HOT_LINES, SLOT_WORDS,
};
use crate::pair_table::{MergeRule, PairRankTable};
use crate::pretokenize::{
    advance_pretoken_fast, advance_sentencepiece_fast, block_starts, decode_utf8_char,
    find_safe_split_point, has_block_path, is_digit_at, scan_digit_run, scan_digits_n, BLOCK_SPAN,
};
use crate::store::{PretokenStore, TokenSink};
use crate::types::{AddedTokenDef, Error, PrependScheme, PretokenizerType, Span, NO_MERGE};

const BLOCK_ROOM: usize = 72;
const CHUNKS_PER_WORKER: usize = 4;
const WARM_BYTES: usize = 65_536;
const WAVE1_BYTES: usize = 1_572_864;
const MIN_CHUNK_BYTES: usize = 16_384;
const COUNT_WINDOW: usize = 65_536;

pub struct BigaTokenizer {
    pub scheme: PretokenizerType,
    table: PairRankTable,
    byte_to_id: [u32; 256],
    vocab_bytes: Vec<Vec<u8>>,
    vocab_defined: Vec<bool>,
    whole_word_vocab: FxHashMap<String, u32>,
    ignore_merges: bool,
    is_sentencepiece: bool,
    sp_split_metaspace: bool,
    nfc_normalize: bool,
    prepend_scheme: PrependScheme,
    unk_id: u32,
    sp_meta_id: u32,
    sp_ascii_id: [u32; 128],
    char_to_id: FxHashMap<String, u32>,
    store: PretokenStore,
    added_tokens: Vec<AddedTokenDef>,
    added_mask: [u64; 4],
    added_first_bytes: [u8; 4],
    added_unique_first: usize,
    added_by_first: Vec<Vec<usize>>,
    added_space_requires_double: bool,
    added_has_newline: bool,
    added_has_space: bool,
    chunk_bufs: Vec<Vec<u32>>,
}

#[inline(always)]
fn added_first_hit(m: &[u64; 4], b: u8) -> bool {
    let idx = b as usize;
    ((m[idx >> 6] >> (idx & 63)) & 1) != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_added_4_dblspace_avx2(
    b: &[u8],
    start: usize,
    end: usize,
    c0: u8,
    c1: u8,
    c2: u8,
) -> usize {
    use std::arch::x86_64::*;
    let v0 = _mm256_set1_epi8(c0 as i8);
    let v1 = _mm256_set1_epi8(c1 as i8);
    let v2 = _mm256_set1_epi8(c2 as i8);
    let vsp = _mm256_set1_epi8(b' ' as i8);
    let ptr = b.as_ptr();
    let mut at = start;
    while at + 33 <= end {
        let chunk = _mm256_loadu_si256(ptr.add(at) as *const __m256i);
        let m_non = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(chunk, v0), _mm256_cmpeq_epi8(chunk, v1)),
            _mm256_cmpeq_epi8(chunk, v2),
        );
        let m_sp = _mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, vsp)) as u32;
        let next_sp = ((*ptr.add(at + 32) == b' ') as u32) << 31;
        let m_dbl = m_sp & ((m_sp >> 1) | next_sp);
        let mask = (_mm256_movemask_epi8(m_non) as u32) | m_dbl;
        if mask != 0 {
            return at + mask.trailing_zeros() as usize;
        }
        at += 32;
    }
    while at < end {
        let ch = *ptr.add(at);
        if ch == c0 || ch == c1 || ch == c2 || (ch == b' ' && at + 1 < end && *ptr.add(at + 1) == b' ') {
            return at;
        }
        at += 1;
    }
    end
}

#[inline(always)]
fn find_next_added_candidate(
    b: &[u8],
    start: usize,
    end: usize,
    unique_count: usize,
    fb: &[u8; 4],
    space_requires_double: bool,
    m: &[u64; 4],
) -> usize {
    if unique_count == 1 {
        return match memchr::memchr(fb[0], &b[start..end]) {
            Some(off) => start + off,
            None => end,
        };
    }
    if unique_count == 2 {
        return match memchr::memchr2(fb[0], fb[1], &b[start..end]) {
            Some(off) => start + off,
            None => end,
        };
    }
    if unique_count == 3 {
        return match memchr::memchr3(fb[0], fb[1], fb[2], &b[start..end]) {
            Some(off) => start + off,
            None => end,
        };
    }
    #[cfg(target_arch = "x86_64")]
    if unique_count == 4 && space_requires_double && added_first_hit(m, b' ') {
        let mut non = [0u8; 3];
        let mut ni = 0usize;
        for &c in fb {
            if c != b' ' && ni < 3 {
                non[ni] = c;
                ni += 1;
            }
        }
        if ni == 3 {
            #[cfg(target_feature = "avx2")]
            {
                return unsafe { find_added_4_dblspace_avx2(b, start, end, non[0], non[1], non[2]) };
            }
            #[cfg(not(target_feature = "avx2"))]
            if std::arch::is_x86_feature_detected!("avx2") {
                return unsafe { find_added_4_dblspace_avx2(b, start, end, non[0], non[1], non[2]) };
            }
        }
    }
    let mut at = start;
    while at < end {
        if added_first_hit(m, b[at]) {
            return at;
        }
        at += 1;
    }
    end
}

fn compose_latin_nfc(base: u8, mark: u32) -> Option<u32> {
    match mark {
        768 => match base {
            b'A' => Some(192),
            b'E' => Some(200),
            b'I' => Some(204),
            b'O' => Some(210),
            b'U' => Some(217),
            b'a' => Some(224),
            b'e' => Some(232),
            b'i' => Some(236),
            b'o' => Some(242),
            b'u' => Some(249),
            _ => None,
        },
        769 => match base {
            b'A' => Some(193),
            b'E' => Some(201),
            b'I' => Some(205),
            b'O' => Some(211),
            b'U' => Some(218),
            b'Y' => Some(221),
            b'a' => Some(225),
            b'e' => Some(233),
            b'i' => Some(237),
            b'o' => Some(243),
            b'u' => Some(250),
            b'y' => Some(253),
            b'C' => Some(262),
            b'c' => Some(263),
            b'L' => Some(313),
            b'l' => Some(314),
            b'N' => Some(323),
            b'n' => Some(324),
            b'R' => Some(340),
            b'r' => Some(341),
            b'S' => Some(346),
            b's' => Some(347),
            b'Z' => Some(377),
            b'z' => Some(378),
            _ => None,
        },
        770 => match base {
            b'A' => Some(194),
            b'E' => Some(202),
            b'I' => Some(206),
            b'O' => Some(212),
            b'U' => Some(219),
            b'a' => Some(226),
            b'e' => Some(234),
            b'i' => Some(238),
            b'o' => Some(244),
            b'u' => Some(251),
            _ => None,
        },
        771 => match base {
            b'A' => Some(195),
            b'N' => Some(209),
            b'O' => Some(213),
            b'a' => Some(227),
            b'n' => Some(241),
            b'o' => Some(245),
            _ => None,
        },
        776 => match base {
            b'A' => Some(196),
            b'E' => Some(203),
            b'I' => Some(207),
            b'O' => Some(214),
            b'U' => Some(220),
            b'a' => Some(228),
            b'e' => Some(235),
            b'i' => Some(239),
            b'o' => Some(246),
            b'u' => Some(252),
            b'y' => Some(255),
            _ => None,
        },
        778 => match base {
            b'A' => Some(197),
            b'a' => Some(229),
            _ => None,
        },
        807 => match base {
            b'C' => Some(199),
            b'c' => Some(231),
            _ => None,
        },
        _ => None,
    }
}

#[inline]
fn has_combining_marks(b: &[u8], start: usize, end: usize) -> bool {
    memchr::memchr2(204, 205, &b[start..end]).is_some()
}

fn apply_nfc_slice(text: &str, start: usize, end: usize) -> String {
    let b = text.as_bytes();
    let mut out = Vec::with_capacity(end - start);
    let mut i = start;
    while i < end {
        let c = b[i];
        if c < 128 && i + 2 < end && (b[i + 1] == 204 || b[i + 1] == 205) {
            let (cp_mark, len) = decode_utf8_char(text, i + 1);
            if let Some(cp) = compose_latin_nfc(c, cp_mark) {
                out.push((192 | (cp >> 6)) as u8);
                out.push((128 | (cp & 63)) as u8);
                i += 1 + len;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| text[start..end].to_string())
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn is_unicode_ws_cp(cp: u32) -> bool {
    matches!(
        cp,
        32 | 9..=13 | 133 | 160 | 5760 | 8192..=8202 | 8232 | 8233 | 8239 | 8287 | 12288
    )
}

fn strip_ws_right(text: &str, seg_start: usize, limit: usize) -> usize {
    let b = text.as_bytes();
    let mut at = limit;
    while at > seg_start {
        let prev = at - 1;
        let c = b[prev];
        if c < 128 {
            if is_unicode_ws_cp(c as u32) {
                at = prev;
                continue;
            }
            break;
        }
        let mut p = prev;
        while p > seg_start && (b[p] & 192) == 128 {
            p -= 1;
        }
        let (cp, _) = decode_utf8_char(text, p);
        if is_unicode_ws_cp(cp) {
            at = p;
        } else {
            break;
        }
    }
    at
}

fn strip_ws_left(text: &str, start: usize, end: usize) -> usize {
    let b = text.as_bytes();
    let mut at = start;
    while at < end {
        let c = b[at];
        if c < 128 {
            if is_unicode_ws_cp(c as u32) {
                at += 1;
                continue;
            }
            break;
        }
        let (cp, len) = decode_utf8_char(text, at);
        if is_unicode_ws_cp(cp) {
            at += len;
        } else {
            break;
        }
    }
    at
}

fn match_added_at(
    added: &[AddedTokenDef],
    bucket: &[usize],
    b: &[u8],
    seg_start: usize,
    at: usize,
    end: usize,
) -> Option<Span> {
    let mut best_idx = 0usize;
    let mut best_len = 0usize;
    for &i in bucket {
        let def = &added[i];
        let pat = def.content.as_bytes();
        let plen = pat.len();
        if plen > best_len && at + plen <= end {
            if def.single_word {
                if at > seg_start && is_word_byte(b[at - 1]) {
                    continue;
                }
                if at + plen < end && is_word_byte(b[at + plen]) {
                    continue;
                }
            }
            if &b[at..at + plen] == pat {
                best_idx = i;
                best_len = plen;
            }
        }
    }
    if best_len > 0 {
        Some(Span {
            start: best_idx,
            end: at + best_len,
        })
    } else {
        None
    }
}

#[derive(Clone, Copy)]
struct BlockEnd {
    bytes: usize,
    tokens: usize,
    missed: usize,
}

#[inline(always)]
unsafe fn encode_block(
    w_ptr: *const u8,
    starts: u64,
    hot_ptr: *const u64,
    slots_ptr: *const u64,
    mask: usize,
    shift: u32,
    room_ptr: *mut u32,
) -> BlockEnd {
    let mut left = starts;
    let mut from = 0usize;
    let mut put = 0usize;
    while left != 0 {
        let to = left.trailing_zeros() as usize;
        let n = to - from;
        if n > 15 {
            return BlockEnd {
                bytes: from,
                tokens: put,
                missed: to,
            };
        }
        let key = pack_short_key_ptr(w_ptr.add(from), n);
        let mut slot = hot_base(key);
        if ((*hot_ptr.add(slot) ^ key.lo) | (*hot_ptr.add(slot + 1) ^ key.hi)) != 0 {
            slot += SLOT_WORDS;
        }
        if ((*hot_ptr.add(slot) ^ key.lo) | (*hot_ptr.add(slot + 1) ^ key.hi)) == 0 {
            let t01 = *hot_ptr.add(slot + 2);
            let t2n = *hot_ptr.add(slot + 3);
            let dst = room_ptr.add(put);
            (dst as *mut u64).write_unaligned(t01);
            *dst.add(2) = t2n as u32;
            put += (t2n >> 32) as usize;
        } else {
            let hit = probe_slots_ptr(slots_ptr, mask, shift, key);
            let inline_n = (hit.val >> 60) as usize;
            if inline_n == 0 {
                return BlockEnd {
                    bytes: from,
                    tokens: put,
                    missed: to,
                };
            }
            write_inline_hit_ptr(room_ptr.add(put), hit);
            put += inline_n;
        }
        from = to;
        left &= left - 1;
    }
    BlockEnd {
        bytes: from,
        tokens: put,
        missed: 0,
    }
}

#[inline(always)]
unsafe fn hit_loop_body<const SCHEME: u8>(
    text: &str,
    b: &[u8],
    start: usize,
    end: usize,
    cache: &PretokenStore,
    sink: &mut TokenSink,
) -> Span {
    let scheme = PretokenizerType::from_u8(SCHEME);
    let slots_ptr = cache.short.slots.as_ptr();
    let mask = cache.short.mask;
    let shift = cache.short.shift;
    let hot_ptr = cache.hot.as_ptr() as *const u64;
    debug_assert!(cache.hot.len() >= HOT_LINES);

    let mut len = sink.buf.len();
    let cap = sink.buf.capacity();
    let out_ptr = sink.buf.as_mut_ptr();
    let b_ptr = b.as_ptr();

    let mut stop = Span {
        start: end,
        end,
    };
    let mut at = start;
    let mut scalar_until = 0usize;

    while at < end {
        if has_block_path(scheme) && end - at >= BLOCK_SPAN && at >= scalar_until {
            if cap - len < BLOCK_ROOM {
                stop = Span { start: at, end: at };
                break;
            }
            let w = &b[at..at + BLOCK_SPAN];
            let starts = block_starts::<SCHEME>(w, b, at, end);
            let done = encode_block(
                b_ptr.add(at),
                starts,
                hot_ptr,
                slots_ptr,
                mask,
                shift,
                out_ptr.add(len),
            );
            len += done.tokens;
            if done.missed != 0 {
                stop = Span {
                    start: at + done.bytes,
                    end: at + done.missed,
                };
                break;
            }
            at += done.bytes;
            if done.bytes != 0 {
                continue;
            }
            scalar_until = at + 32;
        }
        let next = advance_pretoken_fast(scheme, text, b, at, end);
        let n = next - at;
        if n > 15 || b.len() - at < 16 || cap - len < 4 {
            stop = Span {
                start: at,
                end: next,
            };
            break;
        }
        let hit = probe_slots_ptr(slots_ptr, mask, shift, pack_short_key_ptr(b_ptr.add(at), n));
        let inline_n = (hit.val >> 60) as usize;
        if inline_n != 0 {
            write_inline_hit_ptr(out_ptr.add(len), hit);
            len += inline_n;
        } else {
            let spilled = (hit.ext >> 32) as usize;
            if spilled == 0 || cap - len < spilled {
                stop = Span {
                    start: at,
                    end: next,
                };
                break;
            }
            let offset = (hit.ext & 0xFFFF_FFFF) as usize;
            std::ptr::copy_nonoverlapping(
                cache.arena.as_ptr().add(offset),
                out_ptr.add(len),
                spilled,
            );
            len += spilled;
        }
        at = next;
    }
    sink.buf.set_len(len);
    stop
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2")]
#[inline(never)]
unsafe fn hit_loop_avx2<const SCHEME: u8>(
    text: &str,
    b: &[u8],
    start: usize,
    end: usize,
    cache: &PretokenStore,
    sink: &mut TokenSink,
) -> Span {
    hit_loop_body::<SCHEME>(text, b, start, end, cache, sink)
}

#[inline(never)]
fn hit_loop_fallback<const SCHEME: u8>(
    text: &str,
    b: &[u8],
    start: usize,
    end: usize,
    cache: &PretokenStore,
    sink: &mut TokenSink,
) -> Span {
    unsafe { hit_loop_body::<SCHEME>(text, b, start, end, cache, sink) }
}

#[inline(always)]
fn dispatch_hit_loop<const SCHEME: u8>(
    text: &str,
    b: &[u8],
    start: usize,
    end: usize,
    cache: &PretokenStore,
    sink: &mut TokenSink,
) -> Span {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "bmi1",
        target_feature = "bmi2"
    ))]
    {
        return unsafe { hit_loop_avx2::<SCHEME>(text, b, start, end, cache, sink) };
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "bmi1", target_feature = "bmi2"))
    ))]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
        {
            return unsafe { hit_loop_avx2::<SCHEME>(text, b, start, end, cache, sink) };
        }
    }
    #[allow(unreachable_code)]
    hit_loop_fallback::<SCHEME>(text, b, start, end, cache, sink)
}

fn run_hits(
    scheme: PretokenizerType,
    text: &str,
    b: &[u8],
    start: usize,
    end: usize,
    cache: &PretokenStore,
    sink: &mut TokenSink,
) -> Span {
    match scheme {
        PretokenizerType::Gpt2 => dispatch_hit_loop::<0>(text, b, start, end, cache, sink),
        PretokenizerType::Gpt4 => dispatch_hit_loop::<1>(text, b, start, end, cache, sink),
        PretokenizerType::Qwen2 => dispatch_hit_loop::<2>(text, b, start, end, cache, sink),
        PretokenizerType::Qwen35 => dispatch_hit_loop::<3>(text, b, start, end, cache, sink),
        PretokenizerType::Olmo3 => dispatch_hit_loop::<4>(text, b, start, end, cache, sink),
        PretokenizerType::DeepSeekV3 => dispatch_hit_loop::<5>(text, b, start, end, cache, sink),
        PretokenizerType::O200k => dispatch_hit_loop::<6>(text, b, start, end, cache, sink),
        PretokenizerType::Nemotron => dispatch_hit_loop::<7>(text, b, start, end, cache, sink),
        PretokenizerType::NemotronRightAligned => {
            dispatch_hit_loop::<8>(text, b, start, end, cache, sink)
        }
        PretokenizerType::Kimi => dispatch_hit_loop::<9>(text, b, start, end, cache, sink),
        PretokenizerType::SentencePiece => {
            dispatch_hit_loop::<10>(text, b, start, end, cache, sink)
        }
    }
}

impl BigaTokenizer {
    fn encode_symbols(
        &self,
        text: &str,
        b: &[u8],
        start: usize,
        end: usize,
        store: &mut PretokenStore,
    ) {
        store.symbols.clear();
        if self.ignore_merges {
            if let Some(&wid) = self.whole_word_vocab.get(&text[start..end]) {
                store.symbols.push(wid);
                return;
            }
        }
        store.symbols.reserve(end - start);
        for &byte in &b[start..end] {
            store.symbols.push(self.byte_to_id[byte as usize]);
        }
        bpe_merge(&self.table, &mut store.symbols, &mut store.scratch);
    }

    #[cold]
    #[allow(clippy::too_many_arguments)]
    fn encode_pretoken_slow(
        &self,
        text: &str,
        b: &[u8],
        start: usize,
        end: usize,
        in_chunk: bool,
        store: &mut PretokenStore,
        sink: &mut TokenSink,
    ) {
        if end - start <= 15 {
            let key = pack_short_key_bytes(b, start, end);
            if in_chunk {
                if let Some(shared) = self.store.short.lookup(key) {
                    sink.append_hit(shared, &self.store.arena);
                    return;
                }
            }
            if let Some(known) = store.short.lookup(key) {
                sink.append_hit(known, &store.arena);
                return;
            }
            if self.is_sentencepiece {
                self.encode_sp_symbols(text, b, start, end, false, store);
            } else {
                self.encode_symbols(text, b, start, end, store);
            }
            let packed = store.pack_symbols();
            let hit = store.remember_short(key, packed);
            sink.append_hit(hit, &store.arena);
            return;
        }
        let slice = &text[start..end];
        if in_chunk {
            if let Some(shared) = self.store.find_long(slice) {
                sink.append_hit(shared, &self.store.arena);
                return;
            }
        }
        if let Some(known) = store.find_long(slice) {
            sink.append_hit(known, &store.arena);
            return;
        }
        if self.is_sentencepiece {
            self.encode_sp_symbols(text, b, start, end, false, store);
        } else {
            self.encode_symbols(text, b, start, end, store);
        }
        let hit = store.remember_long(slice.to_string());
        sink.append_hit(hit, &store.arena);
    }

    fn encode_sp_symbols(
        &self,
        text: &str,
        b: &[u8],
        start: usize,
        end: usize,
        prepend_meta: bool,
        store: &mut PretokenStore,
    ) {
        store.symbols.clear();
        store.symbols.reserve(end - start + 1);
        if prepend_meta && self.sp_meta_id != NO_MERGE {
            store.symbols.push(self.sp_meta_id);
        }
        let mut at = start;
        while at < end {
            let c = b[at];
            if c < 128 {
                let id = self.sp_ascii_id[c as usize];
                if id != NO_MERGE {
                    store.symbols.push(id);
                }
                at += 1;
            } else {
                let (_, len) = decode_utf8_char(text, at);
                let ch = &text[at..at + len];
                if let Some(&cid) = self.char_to_id.get(ch) {
                    store.symbols.push(cid);
                } else {
                    let all_fb = b[at..at + len]
                        .iter()
                        .all(|&byte| self.byte_to_id[byte as usize] != NO_MERGE);
                    if all_fb {
                        for &byte in &b[at..at + len] {
                            store.symbols.push(self.byte_to_id[byte as usize]);
                        }
                    } else if self.unk_id != NO_MERGE {
                        store.symbols.push(self.unk_id);
                    }
                }
                at += len;
            }
        }
        bpe_merge(&self.table, &mut store.symbols, &mut store.scratch);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_sentencepiece_segment(
        &self,
        text: &str,
        b: &[u8],
        start: usize,
        end: usize,
        is_first: bool,
        in_chunk: bool,
        store: &mut PretokenStore,
        sink: &mut TokenSink,
    ) {
        if start >= end {
            return;
        }
        let first_prepend = is_first && self.prepend_scheme != PrependScheme::Never;
        if !self.sp_split_metaspace {
            self.encode_sp_symbols(text, b, start, end, first_prepend, store);
            sink.append(&store.symbols);
            return;
        }
        let mut at = start;
        if first_prepend {
            let next = advance_sentencepiece_fast(b, at, end);
            self.encode_sp_symbols(text, b, at, next, true, store);
            sink.append(&store.symbols);
            at = next;
        }
        while at < end {
            sink.reserve(256);
            let stop = if in_chunk {
                run_hits(PretokenizerType::SentencePiece, text, b, at, end, &self.store, sink)
            } else {
                run_hits(PretokenizerType::SentencePiece, text, b, at, end, store, sink)
            };
            at = stop.start;
            if at >= end {
                break;
            }
            if !in_chunk && store.hot_basis == 0 && at - start >= WARM_BYTES {
                store.refresh_hot(PretokenizerType::SentencePiece, text, start, at);
            }
            if stop.end == at {
                continue;
            }
            self.encode_pretoken_slow(text, b, at, stop.end, in_chunk, store, sink);
            at = stop.end;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_digit_groups(
        &self,
        text: &str,
        b: &[u8],
        start: usize,
        end: usize,
        in_chunk: bool,
        store: &mut PretokenStore,
        sink: &mut TokenSink,
    ) -> usize {
        let run = scan_digit_run(text, start, end);
        let rem = run.start % 3;
        let mut at = start;
        let mut take = if rem == 0 { 3 } else { rem };
        while at < run.end {
            let next = scan_digits_n(text, at, run.end, take);
            self.encode_pretoken_slow(text, b, at, next, in_chunk, store, sink);
            at = next;
            take = 3;
        }
        at
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_segment(
        &self,
        text: &str,
        b: &[u8],
        start: usize,
        end: usize,
        is_first: bool,
        in_chunk: bool,
        store: &mut PretokenStore,
        sink: &mut TokenSink,
    ) {
        if self.nfc_normalize && has_combining_marks(b, start, end) {
            let norm = apply_nfc_slice(text, start, end);
            let nb = norm.as_bytes();
            self.encode_normalized(&norm, nb, 0, norm.len(), is_first, in_chunk, store, sink);
            return;
        }
        self.encode_normalized(text, b, start, end, is_first, in_chunk, store, sink);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_normalized(
        &self,
        text: &str,
        b: &[u8],
        start: usize,
        end: usize,
        is_first: bool,
        in_chunk: bool,
        store: &mut PretokenStore,
        sink: &mut TokenSink,
    ) {
        if self.is_sentencepiece {
            self.encode_sentencepiece_segment(
                text, b, start, end, is_first, in_chunk, store, sink,
            );
            return;
        }
        let mut at = start;
        while at < end {
            sink.reserve(256);
            let stop = if in_chunk {
                run_hits(self.scheme, text, b, at, end, &self.store, sink)
            } else {
                run_hits(self.scheme, text, b, at, end, store, sink)
            };
            at = stop.start;
            if at >= end {
                break;
            }
            if !in_chunk && store.hot_basis == 0 && at - start >= WARM_BYTES {
                store.refresh_hot(self.scheme, text, start, at);
            }
            if stop.end == at {
                continue;
            }
            if self.scheme == PretokenizerType::NemotronRightAligned && is_digit_at(text, at) {
                at = self.encode_digit_groups(text, b, at, end, in_chunk, store, sink);
                continue;
            }
            self.encode_pretoken_slow(text, b, at, stop.end, in_chunk, store, sink);
            at = stop.end;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_span(
        &self,
        text: &str,
        start: usize,
        end: usize,
        is_first: bool,
        in_chunk: bool,
        store: &mut PretokenStore,
        sink: &mut TokenSink,
    ) {
        let b = text.as_bytes();
        if self.added_tokens.is_empty() {
            self.encode_segment(text, b, start, end, is_first, in_chunk, store, sink);
            return;
        }
        let mut seg_start = start;
        let mut at = start;
        let mut first_seg = is_first;
        while at < end {
            at = find_next_added_candidate(
                b,
                at,
                end,
                self.added_unique_first,
                &self.added_first_bytes,
                self.added_space_requires_double,
                &self.added_mask,
            );
            if at >= end {
                break;
            }
            let cur = b[at];
            if cur == 32
                && self.added_space_requires_double
                && (at + 1 >= end || b[at + 1] != 32)
            {
                at += 1;
                continue;
            }
            if let Some(m) = match_added_at(
                &self.added_tokens,
                &self.added_by_first[cur as usize],
                b,
                seg_start,
                at,
                end,
            ) {
                let def = &self.added_tokens[m.start];
                let left_end = if def.lstrip {
                    strip_ws_right(text, seg_start, at)
                } else {
                    at
                };
                if left_end > seg_start {
                    self.encode_segment(
                        text, b, seg_start, left_end, first_seg, in_chunk, store, sink,
                    );
                }
                sink.push(def.id);
                at = if def.rstrip {
                    strip_ws_left(text, m.end, end)
                } else {
                    m.end
                };
                seg_start = at;
                first_seg = self.prepend_scheme == PrependScheme::Always;
                continue;
            }
            at += 1;
        }
        if seg_start < end {
            self.encode_segment(text, b, seg_start, end, first_seg, in_chunk, store, sink);
        }
    }

    fn encode_range_into(&mut self, text: &str, start: usize, end: usize, sink: &mut TokenSink) {
        let placeholder = PretokenStore::for_chunk(&self.store, 1);
        let mut store = std::mem::replace(&mut self.store, placeholder);
        self.encode_span(text, start, end, true, false, &mut store, sink);
        store.refresh_hot(self.scheme, text, start, end);
        self.store = store;
    }

    pub fn encode_range(&mut self, text: &str, start: usize, end: usize) -> Vec<u32> {
        let mut sink = TokenSink::for_bytes(end - start);
        self.encode_range_into(text, start, end, &mut sink);
        sink.into_vec()
    }

    pub fn encode(&mut self, text: &str) -> Vec<u32> {
        self.encode_range(text, 0, text.len())
    }

    pub fn encode_batch(&mut self, texts: &[&str]) -> Vec<Vec<u32>> {
        texts.iter().map(|t| self.encode(t)).collect()
    }

    fn follows_rstrip_token(&self, b: &[u8], at: usize) -> bool {
        for def in &self.added_tokens {
            if def.rstrip && !def.content.is_empty() && b[..at].ends_with(def.content.as_bytes()) {
                return true;
            }
        }
        false
    }

    fn find_chunk_split(&self, b: &[u8], target: usize, end: usize) -> usize {
        let mut at = find_safe_split_point(b, target, end);
        while at < end && self.follows_rstrip_token(b, at) {
            at = find_safe_split_point(b, at + 1, end);
        }
        at
    }

    #[allow(clippy::too_many_arguments)]
    fn run_parallel_wave_into(
        &mut self,
        text: &str,
        b: &[u8],
        start: usize,
        end: usize,
        width: usize,
        chunks_per_worker: usize,
        bufs: &mut Vec<Vec<u32>>,
    ) -> (usize, bool) {
        let rem = end - start;
        let num_chunks = (rem / MIN_CHUNK_BYTES).clamp(1, width * chunks_per_worker);
        let step = rem / num_chunks;
        let mut spans = Vec::with_capacity(num_chunks);
        let mut cur = start;
        for ci in 0..num_chunks {
            if cur >= end {
                break;
            }
            let target = if ci + 1 == num_chunks { end } else { cur + step };
            let split = if target >= end {
                end
            } else {
                self.find_chunk_split(b, target, end)
            };
            if split > cur {
                spans.push(Span {
                    start: cur,
                    end: split,
                });
                cur = split;
            }
        }
        let n_spans = spans.len();
        if n_spans == 0 {
            return (0, false);
        }
        if bufs.len() < n_spans {
            bufs.resize_with(n_spans, Vec::new);
        }
        let learned_list: Vec<PretokenStore> = {
            let tok: &BigaTokenizer = &*self;
            spans
                .par_iter()
                .zip(bufs[..n_spans].par_iter_mut())
                .map(|(sp, buf)| {
                    buf.clear();
                    let need = (sp.end - sp.start) / 3 + 256;
                    if buf.capacity() < need {
                        buf.reserve(need - buf.len());
                    }
                    let mut learned = PretokenStore::for_chunk(&tok.store, width);
                    let mut sink = TokenSink {
                        buf: std::mem::take(buf),
                    };
                    tok.encode_span(
                        text,
                        sp.start,
                        sp.end,
                        sp.start == 0,
                        true,
                        &mut learned,
                        &mut sink,
                    );
                    *buf = sink.into_vec();
                    learned
                })
                .collect()
        };
        let mut absorbed_any = false;
        for learned in &learned_list {
            if learned.short.count > 0 || !learned.long.is_empty() {
                self.store.absorb(learned);
                absorbed_any = true;
            }
        }
        (n_spans, absorbed_any)
    }

    pub fn encode_parallel(&mut self, text: &str) -> Vec<u32> {
        let width = rayon::current_num_threads();
        let n = text.len();
        let can_split_sp = !self.is_sentencepiece || self.sp_split_metaspace;
        if width <= 1 || n < 65_536 || self.added_has_newline || self.added_has_space || !can_split_sp
        {
            return self.encode(text);
        }
        let b = text.as_bytes();
        let mut prefix_chunks: Vec<Vec<u32>> = Vec::new();
        let mut body_start = 0usize;

        let was_cold = self.store.short.count < 256;
        if was_cold && n >= WARM_BYTES * 2 {
            let warm_end = self.find_chunk_split(b, WARM_BYTES, n);
            if warm_end < n {
                prefix_chunks.push(self.encode_range(text, 0, warm_end));
                body_start = warm_end;
            }
            if n - body_start >= WAVE1_BYTES * 2 {
                let wave1_end = self.find_chunk_split(b, body_start + WAVE1_BYTES, n);
                if wave1_end > body_start && wave1_end < n {
                    let mut w1_bufs = Vec::new();
                    let (n1, _) = self.run_parallel_wave_into(
                        text,
                        b,
                        body_start,
                        wave1_end,
                        width,
                        1,
                        &mut w1_bufs,
                    );
                    w1_bufs.truncate(n1);
                    prefix_chunks.extend(w1_bufs);
                    self.store.refresh_hot(self.scheme, text, 0, wave1_end);
                    body_start = wave1_end;
                }
            }
        }

        let mut bufs = std::mem::take(&mut self.chunk_bufs);
        let main_cpw = if was_cold { 2 } else { CHUNKS_PER_WORKER };
        let n_main = if body_start < n {
            let (nm, absorbed) = self.run_parallel_wave_into(
                text,
                b,
                body_start,
                n,
                width,
                main_cpw,
                &mut bufs,
            );
            if absorbed || self.store.hot_basis == 0 {
                self.store.refresh_hot(self.scheme, text, 0, n);
            }
            nm
        } else {
            0
        };

        let mut total = 0usize;
        let mut prefix_offsets = Vec::with_capacity(prefix_chunks.len());
        for ids in &prefix_chunks {
            prefix_offsets.push(total);
            total += ids.len();
        }
        let mut main_offsets = Vec::with_capacity(n_main);
        for ids in &bufs[..n_main] {
            main_offsets.push(total);
            total += ids.len();
        }

        let mut out: Vec<u32> = Vec::with_capacity(total);
        let out_addr = out.as_mut_ptr() as usize;
        if !prefix_chunks.is_empty() {
            prefix_chunks
                .par_iter()
                .zip(prefix_offsets.par_iter())
                .for_each(|(ids, &off)| {
                    if !ids.is_empty() {
                        unsafe {
                            let dst = (out_addr as *mut u32).add(off);
                            std::ptr::copy_nonoverlapping(ids.as_ptr(), dst, ids.len());
                        }
                    }
                });
        }
        if n_main > 0 {
            bufs[..n_main]
                .par_iter()
                .zip(main_offsets.par_iter())
                .for_each(|(ids, &off)| {
                    if !ids.is_empty() {
                        unsafe {
                            let dst = (out_addr as *mut u32).add(off);
                            std::ptr::copy_nonoverlapping(ids.as_ptr(), dst, ids.len());
                        }
                    }
                });
        }
        unsafe {
            out.set_len(total);
        }
        self.chunk_bufs = bufs;
        out
    }

    pub fn count(&mut self, text: &str) -> usize {
        if !self.added_tokens.is_empty() || self.is_sentencepiece || self.nfc_normalize {
            return self.encode(text).len();
        }
        let b = text.as_bytes();
        let mut sink = TokenSink::for_bytes(COUNT_WINDOW);
        let mut total = 0usize;
        let mut at = 0usize;
        while at < text.len() {
            let next = find_safe_split_point(b, at + COUNT_WINDOW, text.len());
            self.encode_range_into(text, at, next, &mut sink);
            total += sink.buf.len();
            sink.buf.clear();
            at = next;
        }
        total
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>, Error> {
        let mut out = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let idx = id as usize;
            if idx >= self.vocab_bytes.len() || !self.vocab_defined[idx] {
                return Err(Error::Decode("token id out of vocabulary range".into()));
            }
            out.extend_from_slice(&self.vocab_bytes[idx]);
        }
        if self.is_sentencepiece {
            let mut sp = Vec::with_capacity(out.len());
            let mut i = 0usize;
            while i < out.len() {
                if i + 2 < out.len() && out[i] == 226 && out[i + 1] == 150 && out[i + 2] == 129 {
                    sp.push(b' ');
                    i += 3;
                } else {
                    sp.push(out[i]);
                    i += 1;
                }
            }
            if self.prepend_scheme != PrependScheme::Never && sp.first() == Some(&b' ') {
                sp.remove(0);
            }
            return Ok(sp);
        }
        Ok(out)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, Error> {
        let bs = self.decode_bytes(ids)?;
        String::from_utf8(bs).map_err(|_| Error::Decode("decoded bytes are not valid UTF-8".into()))
    }

    pub fn add_added_token(&mut self, def: AddedTokenDef) {
        let id_u = def.id as usize;
        if self.vocab_bytes.len() <= id_u {
            self.vocab_bytes.resize_with(id_u + 1, Vec::new);
            self.vocab_defined.resize(id_u + 1, false);
        }
        if !self.vocab_defined[id_u] {
            self.vocab_bytes[id_u] = def.content.as_bytes().to_vec();
            self.vocab_defined[id_u] = true;
        }
        let idx = self.added_tokens.len();
        if !def.content.is_empty() {
            let bytes = def.content.as_bytes();
            let fb = bytes[0] as usize;
            if self.added_by_first[fb].is_empty() {
                if self.added_unique_first < 4 {
                    self.added_first_bytes[self.added_unique_first] = fb as u8;
                }
                self.added_unique_first += 1;
            }
            self.added_mask[fb >> 6] |= 1u64 << (fb & 63);
            self.added_by_first[fb].push(idx);
            if fb == 32 && (bytes.len() < 2 || bytes[1] != 32) {
                self.added_space_requires_double = false;
            }
            let mut has_sp = false;
            let mut has_non_sp = false;
            for &cb in bytes {
                if cb == b'\n' {
                    self.added_has_newline = true;
                }
                if cb == b' ' {
                    has_sp = true;
                } else {
                    has_non_sp = true;
                }
            }
            if has_sp && has_non_sp {
                self.added_has_space = true;
            }
        }
        self.added_tokens.push(def);
    }

    pub fn add_special_token(&mut self, content: &str, id: u32) {
        self.add_added_token(AddedTokenDef {
            content: content.to_string(),
            id,
            special: true,
            lstrip: false,
            rstrip: false,
            single_word: false,
        });
    }

    pub fn set_max_cache_bytes(&mut self, max_bytes: usize) {
        let target = max_bytes / 32;
        let mut slots = 16usize;
        while slots * 2 <= target {
            slots *= 2;
        }
        self.store.short.max_slots = slots;
        self.store.max_long = (max_bytes / 128).max(8);
    }

    pub fn clear_cache(&mut self) {
        self.store.clear();
    }

    pub fn cache_entries(&self) -> usize {
        self.store.short.count
    }

    pub fn cache_generations(&self) -> usize {
        self.store.short.generations
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_bytes.len()
    }

    // -----------------------------------------------------------------------
    // .tiktoken loader
    // -----------------------------------------------------------------------

    pub fn from_tiktoken(content: &str, scheme: PretokenizerType) -> Result<Self, Error> {
        let engine = base64::engine::general_purpose::STANDARD;
        let mut entries_bytes = Vec::new();
        let mut entries_rank = Vec::new();
        let mut max_rank = 0usize;

        for line in content.lines() {
            let line = line.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            let Some((b64, rank_str)) = line.split_once(' ') else {
                return Err(Error::Vocab("malformed tiktoken line (missing space)".into()));
            };
            let raw = engine
                .decode(b64)
                .map_err(|_| Error::Vocab("invalid base64 in tiktoken line".into()))?;
            let rank: u32 = rank_str
                .parse()
                .map_err(|_| Error::Vocab("invalid rank integer in tiktoken line".into()))?;
            if rank == NO_MERGE {
                return Err(Error::Vocab("rank overflows u32".into()));
            }
            max_rank = max_rank.max(rank as usize);
            entries_bytes.push(raw);
            entries_rank.push(rank);
        }
        build_from_vocab_entries(entries_bytes, entries_rank, max_rank, scheme, Vec::new())
    }

    // -----------------------------------------------------------------------
    // HuggingFace tokenizer.json loader
    // -----------------------------------------------------------------------

    pub fn from_hf_json(content: &str, scheme: PretokenizerType) -> Result<Self, Error> {
        load_hf_json_inner(content, Some(scheme))
    }

    pub fn from_hf_json_auto(content: &str) -> Result<Self, Error> {
        load_hf_json_inner(content, None)
    }

    // -----------------------------------------------------------------------
    // Built-in GPT-2 starter vocabulary
    // -----------------------------------------------------------------------

    pub fn builtin_gpt2() -> Self {
        let merges: &[(&str, &str)] = &[
            (" ", "t"), (" ", "a"), ("h", "e"), ("i", "n"), ("r", "e"), ("o", "n"),
            (" t", "he"), ("e", "r"), (" ", "s"), ("a", "t"), (" ", "w"), (" ", "o"),
            ("e", "n"), (" ", "c"), ("i", "t"), ("i", "s"), ("a", "n"), ("o", "r"),
            ("e", "s"), (" ", "b"), ("e", "d"), (" ", "f"), ("in", "g"), (" ", "p"),
            ("o", "u"), ("a", "l"), ("a", "r"), (" t", "o"), (" ", "m"), (" o", "f"),
            (" ", "d"), (" ", "h"), ("an", "d"), (" ", "and"), ("i", "c"), ("a", "s"),
            ("l", "e"), (" t", "h"), ("i", "on"), ("o", "m"), ("l", "l"), ("en", "t"),
            (" ", "n"), (" ", "l"), ("s", "t"), (" ", "in"), ("v", "e"), (" ", "i"),
            ("r", "o"), ("l", "y"), (" ", "g"), (" ", "e"), ("o", "t"), ("c", "o"),
            (" ", "r"), ("u", "t"), ("t", "ion"), (" ", "is"), (" f", "or"), (" ", "u"),
            (" th", "at"), (" w", "it"), (" wit", "h"), (" o", "n"), (" a", "s"),
            (" ", "y"), ("i", "l"), ("a", "c"), ("c", "h"), ("u", "r"), ("s", "e"),
            (" b", "e"), (" a", "t"), (" b", "y"), (" f", "ro"), (" fro", "m"),
            (" o", "r"), (" a", "n"), (" th", "is"), (" a", "re"), (" w", "as"),
            (" h", "a"), (" ha", "ve"), (" n", "ot"), (" y", "ou"), (" w", "e"),
            (" c", "an"), (" w", "il"), (" wil", "l"), (" ", "v"), (" ", "k"),
            ("m", "ent"), ("n", "es"), ("nes", "s"), ("a", "b"), ("ab", "le"),
            ("'", "s"), ("'", "t"), ("'", "re"), ("'", "ve"), ("'", "ll"),
            ("\n", "\n"), (" ", " "), ("  ", "  "), ("\r", "\n"),
            ("he", "l"), ("hel", "l"), ("hell", "o"), (" ", "hello"),
            ("w", "or"), ("wor", "l"), ("worl", "d"), (" ", "world"),
            ("t", "o"), ("to", "k"), ("tok", "en"), (" ", "token"),
        ];
        let mut vocab_bytes = Vec::with_capacity(256 + merges.len());
        let mut vocab_defined = Vec::with_capacity(256 + merges.len());
        let mut byte_to_id = [NO_MERGE; 256];
        let mut vocab_inv: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
        for (b, slot) in byte_to_id.iter_mut().enumerate() {
            let one = vec![b as u8];
            vocab_inv.insert(one.clone(), b as u32);
            vocab_bytes.push(one);
            vocab_defined.push(true);
            *slot = b as u32;
        }
        let mut rules = Vec::new();
        for &(l, r) in merges {
            if let (Some(&lid), Some(&rid)) = (vocab_inv.get(l.as_bytes()), vocab_inv.get(r.as_bytes())) {
                let mut merged_bs = Vec::with_capacity(l.len() + r.len());
                merged_bs.extend_from_slice(l.as_bytes());
                merged_bs.extend_from_slice(r.as_bytes());
                if !vocab_inv.contains_key(&merged_bs) {
                    let id = vocab_bytes.len() as u32;
                    vocab_inv.insert(merged_bs.clone(), id);
                    vocab_bytes.push(merged_bs);
                    vocab_defined.push(true);
                    rules.push(MergeRule {
                        left: lid,
                        right: rid,
                        rank: id,
                        merged: id,
                    });
                }
            }
        }
        let table = PairRankTable::build(&rules);
        let mut tok = Self {
            scheme: PretokenizerType::Gpt2,
            table,
            byte_to_id,
            vocab_bytes,
            vocab_defined,
            whole_word_vocab: FxHashMap::default(),
            ignore_merges: false,
            is_sentencepiece: false,
            sp_split_metaspace: false,
            nfc_normalize: false,
            prepend_scheme: PrependScheme::Never,
            unk_id: NO_MERGE,
            sp_meta_id: NO_MERGE,
            sp_ascii_id: [NO_MERGE; 128],
            char_to_id: FxHashMap::default(),
            store: PretokenStore::new(),
            added_tokens: Vec::new(),
            added_mask: [0; 4],
            added_first_bytes: [0; 4],
            added_unique_first: 0,
            added_by_first: vec![Vec::new(); 256],
            added_space_requires_double: true,
            added_has_newline: false,
            added_has_space: false,
            chunk_bufs: Vec::new(),
        };
        let eot_id = tok.vocab_size() as u32;
        tok.add_special_token("<|endoftext|>", eot_id);
        tok
    }
}

fn build_from_vocab_entries(
    entries_bytes: Vec<Vec<u8>>,
    entries_rank: Vec<u32>,
    max_rank: usize,
    scheme: PretokenizerType,
    added: Vec<AddedTokenDef>,
) -> Result<BigaTokenizer, Error> {
    if entries_bytes.is_empty() {
        return Err(Error::Vocab("empty vocabulary".into()));
    }
    let vocab_len = max_rank + 1;
    let mut vocab_bytes = vec![Vec::new(); vocab_len];
    let mut vocab_defined = vec![false; vocab_len];
    let mut byte_to_id = [NO_MERGE; 256];
    let mut vocab_inv: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
    vocab_inv.reserve(entries_bytes.len());

    for (bs, r) in entries_bytes.into_iter().zip(entries_rank) {
        if bs.len() == 1 && byte_to_id[bs[0] as usize] == NO_MERGE {
            byte_to_id[bs[0] as usize] = r;
        }
        vocab_inv.insert(bs.clone(), r);
        vocab_bytes[r as usize] = bs;
        vocab_defined[r as usize] = true;
    }
    for &id in &byte_to_id {
        if id == NO_MERGE {
            return Err(Error::Vocab("vocabulary is missing a single-byte token".into()));
        }
    }
    let mut rules = Vec::new();
    for (id, bs) in vocab_bytes.iter().enumerate() {
        if bs.len() < 2 {
            continue;
        }
        for split in 1..bs.len() {
            if let (Some(&lid), Some(&rid)) = (vocab_inv.get(&bs[..split]), vocab_inv.get(&bs[split..])) {
                if (lid as usize) < id && (rid as usize) < id {
                    rules.push(MergeRule {
                        left: lid,
                        right: rid,
                        rank: id as u32,
                        merged: id as u32,
                    });
                }
            }
        }
    }
    let table = PairRankTable::build(&rules);
    let mut tok = BigaTokenizer {
        scheme,
        table,
        byte_to_id,
        vocab_bytes,
        vocab_defined,
        whole_word_vocab: FxHashMap::default(),
        ignore_merges: false,
        is_sentencepiece: false,
        sp_split_metaspace: false,
        nfc_normalize: false,
        prepend_scheme: PrependScheme::Never,
        unk_id: NO_MERGE,
        sp_meta_id: NO_MERGE,
        sp_ascii_id: [NO_MERGE; 128],
        char_to_id: FxHashMap::default(),
        store: PretokenStore::new(),
        added_tokens: Vec::new(),
        added_mask: [0; 4],
        added_first_bytes: [0; 4],
        added_unique_first: 0,
        added_by_first: vec![Vec::new(); 256],
        added_space_requires_double: true,
        added_has_newline: false,
        added_has_space: false,
        chunk_bufs: Vec::new(),
    };
    for def in added {
        tok.add_added_token(def);
    }
    Ok(tok)
}

// ---------------------------------------------------------------------------
// HuggingFace tokenizer.json deserialization
// ---------------------------------------------------------------------------

fn build_gpt2_unicode_to_byte() -> [u16; 324] {
    let mut map = [512u16; 324];
    for (b, slot) in map.iter_mut().enumerate().take(127).skip(33) {
        *slot = b as u16;
    }
    for (b, slot) in map.iter_mut().enumerate().take(173).skip(161) {
        *slot = b as u16;
    }
    for (b, slot) in map.iter_mut().enumerate().take(256).skip(174) {
        *slot = b as u16;
    }
    let mut next_cp = 256usize;
    for b in 0..256usize {
        if map[b] == 512 {
            map[next_cp] = b as u16;
            next_cp += 1;
        }
    }
    map
}

fn decode_gpt2_token_str(s: &str, u2b: &[u16; 324]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let cp = ch as usize;
        if cp >= u2b.len() || u2b[cp] == 512 {
            return None;
        }
        out.push(u2b[cp] as u8);
    }
    Some(out)
}

fn parse_byte_fallback(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.len() == 6 && b[0] == b'<' && b[1] == b'0' && b[2] == b'x' && b[5] == b'>' {
        u8::from_str_radix(&s[3..5], 16).ok()
    } else {
        None
    }
}

#[derive(Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
    #[serde(default)]
    single_word: bool,
}

#[derive(Default, Deserialize)]
struct HfPattern {
    #[serde(default, rename = "Regex")]
    regex: String,
}

#[derive(Default, Deserialize)]
struct HfPreTokenizerChild {
    #[serde(default, rename = "type")]
    r#type: String,
    #[serde(default)]
    pattern: HfPattern,
    #[serde(default)]
    prepend_scheme: String,
    #[serde(default = "default_true")]
    add_prefix_space: bool,
}

#[derive(Default, Deserialize)]
struct HfPreTokenizer {
    #[serde(default, rename = "type")]
    r#type: String,
    #[serde(default)]
    pattern: HfPattern,
    #[serde(default)]
    prepend_scheme: String,
    #[serde(default = "default_true")]
    add_prefix_space: bool,
    #[serde(default)]
    pretokenizers: Vec<HfPreTokenizerChild>,
}

fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct HfNormalizer {
    #[serde(default, rename = "type")]
    r#type: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum HfMergeEntry {
    Pair([String; 2]),
    Legacy(String),
}

#[derive(Deserialize)]
struct HfModel {
    vocab: FxHashMap<String, u32>,
    #[serde(default)]
    merges: Vec<HfMergeEntry>,
    #[serde(default)]
    byte_fallback: bool,
    #[serde(default)]
    ignore_merges: bool,
    #[serde(default)]
    unk_token: Option<String>,
}

#[derive(Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    #[serde(default)]
    normalizer: Option<HfNormalizer>,
    #[serde(default)]
    pre_tokenizer: Option<HfPreTokenizer>,
    model: HfModel,
}

fn parse_prepend_scheme(scheme_str: &str, add_prefix: bool) -> PrependScheme {
    match scheme_str {
        "never" => PrependScheme::Never,
        "first" => PrependScheme::First,
        "always" => PrependScheme::Always,
        _ => {
            if add_prefix {
                PrependScheme::Always
            } else {
                PrependScheme::Never
            }
        }
    }
}

fn detect_scheme_from_pretokenizer(
    pt: &HfPreTokenizer,
    byte_fallback: bool,
) -> Option<PretokenizerType> {
    if byte_fallback || pt.r#type == "Metaspace" {
        return Some(PretokenizerType::SentencePiece);
    }
    if pt.r#type == "Split" && !pt.pattern.regex.is_empty() {
        return PretokenizerType::from_split_regex(&pt.pattern.regex);
    }
    if pt.r#type == "Sequence" {
        let mut splits = Vec::new();
        let mut has_metaspace = false;
        for child in &pt.pretokenizers {
            if child.r#type == "Metaspace" {
                has_metaspace = true;
            }
            if child.r#type == "Split" && !child.pattern.regex.is_empty() {
                splits.push(child.pattern.regex.clone());
            }
        }
        if has_metaspace {
            return Some(PretokenizerType::SentencePiece);
        }
        if !splits.is_empty() {
            return PretokenizerType::from_split_regexes(&splits);
        }
    }
    None
}

fn detect_prepend_from_pretokenizer(pt: &HfPreTokenizer) -> PrependScheme {
    if pt.r#type == "Metaspace" {
        return parse_prepend_scheme(&pt.prepend_scheme, pt.add_prefix_space);
    }
    if pt.r#type == "Sequence" {
        for child in &pt.pretokenizers {
            if child.r#type == "Metaspace" {
                return parse_prepend_scheme(&child.prepend_scheme, child.add_prefix_space);
            }
        }
    }
    PrependScheme::Always
}

fn token_has_internal_metaspace(k: &str) -> bool {
    let b = k.as_bytes();
    let n = b.len();
    let mut seen_non_meta = false;
    let mut i = 0usize;
    while i < n {
        if i + 2 < n && b[i] == 226 && b[i + 1] == 150 && b[i + 2] == 129 {
            if seen_non_meta {
                return true;
            }
            i += 3;
            continue;
        }
        seen_non_meta = true;
        i += 1;
    }
    false
}

fn load_hf_json_inner(
    content: &str,
    scheme_override: Option<PretokenizerType>,
) -> Result<BigaTokenizer, Error> {
    let parsed: HfTokenizerJson = serde_json::from_str(content)
        .map_err(|e| Error::Vocab(format!("failed to parse HuggingFace tokenizer.json: {e}")))?;

    let pt = parsed.pre_tokenizer.unwrap_or_default();
    let detected = detect_scheme_from_pretokenizer(&pt, parsed.model.byte_fallback);
    let scheme = scheme_override
        .or(detected)
        .unwrap_or(PretokenizerType::Gpt2);
    let is_sp = scheme == PretokenizerType::SentencePiece || parsed.model.byte_fallback;
    let prepend = if is_sp {
        detect_prepend_from_pretokenizer(&pt)
    } else {
        PrependScheme::Never
    };

    let mut added_special_ids: FxHashMap<u32, bool> = FxHashMap::default();
    let mut added = Vec::with_capacity(parsed.added_tokens.len());
    for a in parsed.added_tokens {
        added_special_ids.insert(a.id, a.special);
        added.push(AddedTokenDef {
            content: a.content,
            id: a.id,
            special: a.special,
            lstrip: a.lstrip,
            rstrip: a.rstrip,
            single_word: a.single_word,
        });
    }

    let vocab = parsed.model.vocab;
    if vocab.is_empty() {
        return Err(Error::Vocab("empty HuggingFace vocabulary".into()));
    }
    let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
    let vocab_len = max_id + 1;
    let mut vocab_bytes = vec![Vec::new(); vocab_len];
    let mut vocab_defined = vec![false; vocab_len];
    let mut byte_to_id = [NO_MERGE; 256];
    let mut whole_word_vocab: FxHashMap<String, u32> = FxHashMap::default();
    let mut char_to_id: FxHashMap<String, u32> = FxHashMap::default();
    let u2b = build_gpt2_unicode_to_byte();

    let mut sp_split_metaspace = is_sp;
    for (k, &id) in &vocab {
        if is_sp {
            if sp_split_metaspace && token_has_internal_metaspace(k) {
                sp_split_metaspace = false;
            }
            if let Some(fb) = parse_byte_fallback(k) {
                if byte_to_id[fb as usize] == NO_MERGE {
                    byte_to_id[fb as usize] = id;
                }
                vocab_bytes[id as usize] = vec![fb];
                vocab_defined[id as usize] = true;
            } else {
                vocab_bytes[id as usize] = k.as_bytes().to_vec();
                vocab_defined[id as usize] = true;
                if !k.is_empty() && k.chars().count() == 1 {
                    char_to_id.insert(k.clone(), id);
                }
            }
        } else if let Some(raw) = decode_gpt2_token_str(k, &u2b) {
            if added_special_ids.get(&id) == Some(&true) && raw.len() != 1 {
                continue;
            }
            if raw.len() == 1 && byte_to_id[raw[0] as usize] == NO_MERGE {
                byte_to_id[raw[0] as usize] = id;
            }
            if parsed.model.ignore_merges {
                if let Ok(raw_s) = String::from_utf8(raw.clone()) {
                    whole_word_vocab.insert(raw_s, id);
                }
            }
            vocab_bytes[id as usize] = raw;
            vocab_defined[id as usize] = true;
        }
    }

    if !is_sp {
        for (b, &slot) in byte_to_id.iter().enumerate() {
            let valid_utf8_byte = b < 192 || (194..=244).contains(&b);
            if valid_utf8_byte && slot == NO_MERGE {
                return Err(Error::Vocab("vocabulary is missing a single-byte token".into()));
            }
        }
    }

    let mut rules = Vec::with_capacity(parsed.model.merges.len());
    let mut combined = String::with_capacity(64);
    for (i, entry) in parsed.model.merges.into_iter().enumerate() {
        let (a, b_str) = match entry {
            HfMergeEntry::Pair([l, r]) => (l, r),
            HfMergeEntry::Legacy(line) => {
                if let Some((l, r)) = line.split_once(' ') {
                    (l.to_string(), r.to_string())
                } else {
                    continue;
                }
            }
        };
        if let (Some(&lid), Some(&rid)) = (vocab.get(&a), vocab.get(&b_str)) {
            combined.clear();
            combined.push_str(&a);
            combined.push_str(&b_str);
            if let Some(&mid) = vocab.get(&combined) {
                rules.push(MergeRule {
                    left: lid,
                    right: rid,
                    rank: i as u32,
                    merged: mid,
                });
            }
        }
    }

    let unk_id = parsed
        .model
        .unk_token
        .as_deref()
        .and_then(|ut| vocab.get(ut).copied())
        .unwrap_or(NO_MERGE);
    let nfc_normalize = parsed
        .normalizer
        .as_ref()
        .is_some_and(|nr| nr.r#type == "NFC");

    let sp_meta_id = char_to_id.get("▁").copied().unwrap_or(unk_id);
    let mut sp_ascii_id = [NO_MERGE; 128];
    if is_sp {
        for c in 0u8..128 {
            if c == b' ' {
                sp_ascii_id[c as usize] = sp_meta_id;
            } else {
                let s = [c];
                let ch = std::str::from_utf8(&s).unwrap();
                sp_ascii_id[c as usize] = char_to_id
                    .get(ch)
                    .copied()
                    .unwrap_or_else(|| {
                        let fb = byte_to_id[c as usize];
                        if fb != NO_MERGE { fb } else { unk_id }
                    });
            }
        }
    }

    let table = PairRankTable::build(&rules);
    let mut tok = BigaTokenizer {
        scheme,
        table,
        byte_to_id,
        vocab_bytes,
        vocab_defined,
        whole_word_vocab,
        ignore_merges: parsed.model.ignore_merges,
        is_sentencepiece: is_sp,
        sp_split_metaspace,
        nfc_normalize,
        prepend_scheme: prepend,
        unk_id,
        sp_meta_id,
        sp_ascii_id,
        char_to_id,
        store: PretokenStore::new(),
        added_tokens: Vec::new(),
        added_mask: [0; 4],
        added_first_bytes: [0; 4],
        added_unique_first: 0,
        added_by_first: vec![Vec::new(); 256],
        added_space_requires_double: true,
        added_has_newline: false,
        added_has_space: false,
        chunk_bufs: Vec::new(),
    };
    for def in added {
        tok.add_added_token(def);
    }
    Ok(tok)
}

pub fn load_tokenizer(
    scheme_name: &str,
    vocab_path: &str,
    vocab_content: &str,
) -> Result<BigaTokenizer, Error> {
    let is_auto = scheme_name == "auto" || scheme_name.is_empty();
    if is_auto && !vocab_path.is_empty() && vocab_path.ends_with(".json") {
        return BigaTokenizer::from_hf_json_auto(vocab_content);
    }
    let resolved_name = if is_auto { "gpt2" } else { scheme_name };
    let scheme = PretokenizerType::from_name(resolved_name)
        .or_else(|| PretokenizerType::from_split_regex(resolved_name))
        .ok_or_else(|| {
            Error::Config(format!(
                "unknown scheme '{scheme_name}' (expected: auto, gpt2, cl100k, qwen2, qwen35, olmo3, deepseek_v3, o200k, nemotron, nemotron_right_aligned, kimi, sentencepiece)"
            ))
        })?;
    if vocab_path.is_empty() {
        let mut tok = BigaTokenizer::builtin_gpt2();
        tok.scheme = scheme;
        return Ok(tok);
    }
    if vocab_path.ends_with(".json") {
        return BigaTokenizer::from_hf_json(vocab_content, scheme);
    }
    BigaTokenizer::from_tiktoken(vocab_content, scheme)
}
