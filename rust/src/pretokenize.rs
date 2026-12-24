use crate::types::{PretokenizerType, Span};

// Character classes:
//   0 = Letter (\p{L})
//   1 = Number (\p{N})
//   2 = Whitespace (\s)
//   3 = Other / Punctuation / Symbol ([^\s\p{L}\p{N}])
//   4 = Multi-byte UTF-8 lead/continuation byte

const CLASS_WIDE: u8 = 4;

const BYTE_CLASS: [u8; 256] = [
    3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3,
    3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3,
    3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
];

#[inline(always)]
fn byte_class(b: u8) -> u8 {
    BYTE_CLASS[b as usize]
}

#[inline(always)]
pub fn decode_utf8_char(text: &str, at: usize) -> (u32, usize) {
    let ch = text[at..].chars().next().unwrap();
    (ch as u32, ch.len_utf8())
}

#[inline(always)]
fn is_ascii_letter(b: u8) -> bool {
    b.is_ascii_alphabetic()
}

#[inline(always)]
fn is_ascii_upper(b: u8) -> bool {
    b.is_ascii_uppercase()
}

#[inline(always)]
fn is_ascii_lower(b: u8) -> bool {
    b.is_ascii_lowercase()
}

#[inline(always)]
fn is_ascii_punct(b: u8) -> bool {
    (33..=47).contains(&b)
        || (58..=64).contains(&b)
        || (91..=96).contains(&b)
        || (123..=126).contains(&b)
}

#[inline]
fn is_unicode_ws(cp: u32) -> bool {
    cp == 160
        || cp == 5760
        || (8192..=8202).contains(&cp)
        || cp == 8232
        || cp == 8233
        || cp == 8239
        || cp == 8287
        || cp == 12288
}

#[inline]
fn is_unicode_number(cp: u32) -> bool {
    (178..=179).contains(&cp)
        || cp == 185
        || (188..=190).contains(&cp)
        || (1632..=1641).contains(&cp)
        || (1776..=1785).contains(&cp)
        || (2406..=2415).contains(&cp)
        || (65296..=65305).contains(&cp)
}

#[inline]
fn is_unicode_mark(cp: u32) -> bool {
    (768..=879).contains(&cp) || (65024..=65039).contains(&cp)
}

#[inline]
fn is_han(cp: u32) -> bool {
    (13312..=19903).contains(&cp)
        || (19968..=40959).contains(&cp)
        || (63744..=64255).contains(&cp)
        || (131072..=173791).contains(&cp)
}

#[inline]
fn is_deepseek_cjk(cp: u32) -> bool {
    (19968..=40869).contains(&cp) || (12352..=12543).contains(&cp)
}

#[inline]
fn is_unicode_letter(cp: u32) -> bool {
    (192..=214).contains(&cp)
        || (216..=246).contains(&cp)
        || (248..=687).contains(&cp)
        || (880..=1023).contains(&cp)
        || (1024..=1279).contains(&cp)
        || (1424..=1791).contains(&cp)
        || (2304..=2405).contains(&cp)
        || (3584..=3711).contains(&cp)
        || (7680..=8191).contains(&cp)
        || (12352..=12538).contains(&cp)
        || (12540..=12543).contains(&cp)
        || is_han(cp)
        || (44032..=55203).contains(&cp)
}

#[inline]
fn unicode_class(cp: u32) -> u8 {
    if is_unicode_ws(cp) {
        return 2;
    }
    if is_unicode_number(cp) {
        return 1;
    }
    if is_unicode_letter(cp) {
        return 0;
    }
    3
}

/// Returns Span { start: class (0..=3), end: byte_len }.
#[inline(always)]
fn class_at(text: &str, at: usize) -> Span {
    let c = byte_class(text.as_bytes()[at]);
    if c != CLASS_WIDE {
        return Span {
            start: c as usize,
            end: 1,
        };
    }
    wide_class_at(text, at)
}

#[inline(never)]
fn wide_class_at(text: &str, at: usize) -> Span {
    let (cp, len) = decode_utf8_char(text, at);
    Span {
        start: unicode_class(cp) as usize,
        end: len,
    }
}

#[inline(always)]
fn class_at_marks(text: &str, at: usize, include_marks: bool) -> Span {
    let c = byte_class(text.as_bytes()[at]);
    if c != CLASS_WIDE {
        return Span {
            start: c as usize,
            end: 1,
        };
    }
    if include_marks {
        let (cp, len) = decode_utf8_char(text, at);
        if is_unicode_mark(cp) {
            return Span { start: 0, end: len };
        }
    }
    wide_class_at(text, at)
}

fn is_han_at(text: &str, at: usize) -> Span {
    let b = text.as_bytes()[at];
    if b < 128 {
        return Span { start: 0, end: 1 };
    }
    let (cp, len) = decode_utf8_char(text, at);
    Span {
        start: usize::from(is_han(cp)),
        end: len,
    }
}

fn is_deepseek_cjk_at(text: &str, at: usize) -> Span {
    let b = text.as_bytes()[at];
    if b < 128 {
        return Span { start: 0, end: 1 };
    }
    let (cp, len) = decode_utf8_char(text, at);
    Span {
        start: usize::from(is_deepseek_cjk(cp)),
        end: len,
    }
}

fn scan_class(text: &str, start: usize, end: usize, want: usize) -> usize {
    let mut at = start;
    while at < end {
        let c = class_at(text, at);
        if c.start != want {
            break;
        }
        at += c.end;
    }
    at
}

fn scan_class_marks(text: &str, start: usize, end: usize, want: usize, include_marks: bool) -> usize {
    let mut at = start;
    while at < end {
        let c = class_at_marks(text, at, include_marks);
        if c.start != want {
            break;
        }
        at += c.end;
    }
    at
}

fn scan_digits_max(text: &str, start: usize, end: usize, max_n: usize) -> usize {
    let mut at = start;
    let mut count = 0usize;
    while at < end && count < max_n {
        let c = class_at(text, at);
        if c.start != 1 {
            break;
        }
        at += c.end;
        count += 1;
    }
    at
}

pub fn scan_digit_run(text: &str, start: usize, end: usize) -> Span {
    let mut at = start;
    let mut total = 0usize;
    while at < end {
        let c = class_at(text, at);
        if c.start != 1 {
            break;
        }
        at += c.end;
        total += 1;
    }
    Span {
        start: total,
        end: at,
    }
}

pub fn is_digit_at(text: &str, pos: usize) -> bool {
    class_at(text, pos).start == 1
}

pub fn scan_digits_n(text: &str, start: usize, end: usize, max_n: usize) -> usize {
    scan_digits_max(text, start, end, max_n)
}

fn scan_digits_right_aligned(text: &str, start: usize, end: usize) -> usize {
    let run = scan_digit_run(text, start, end);
    let rem = run.start % 3;
    let take = if rem == 0 { 3 } else { rem };
    scan_digits_max(text, start, end, take)
}

#[inline(always)]
fn to_ascii_lower(b: u8) -> u8 {
    if b.is_ascii_uppercase() {
        b + 32
    } else {
        b
    }
}

#[inline(always)]
fn try_contraction(b: &[u8], pos: usize, end: usize, case_insensitive: bool) -> usize {
    if pos + 1 >= end || b[pos] != b'\'' {
        return 0;
    }
    let raw1 = b[pos + 1];
    let b1 = if case_insensitive {
        to_ascii_lower(raw1)
    } else {
        raw1
    };
    if b1 == b's' || b1 == b't' || b1 == b'm' || b1 == b'd' {
        return pos + 2;
    }
    if pos + 2 < end {
        let raw2 = b[pos + 2];
        let b2 = if case_insensitive {
            to_ascii_lower(raw2)
        } else {
            raw2
        };
        if (b1 == b'r' && b2 == b'e') || (b1 == b'v' && b2 == b'e') || (b1 == b'l' && b2 == b'l') {
            return pos + 3;
        }
    }
    0
}

fn advance_ws_lookahead(text: &str, start: usize, end: usize) -> usize {
    let mut last_ws_start = start;
    let mut at = start;
    while at < end {
        let c = class_at(text, at);
        if c.start != 2 {
            if last_ws_start > start {
                return last_ws_start;
            }
            return at;
        }
        last_ws_start = at;
        at += c.end;
    }
    at
}

fn advance_ws_newline(text: &str, start: usize, end: usize, multi_newline: bool) -> usize {
    let bytes = text.as_bytes();
    let mut at = start;
    let mut last_nl_end = 0usize;
    while at < end {
        let b = bytes[at];
        if b == b'\r' || b == b'\n' {
            at += 1;
            last_nl_end = at;
            if !multi_newline {
                return at;
            }
            continue;
        }
        let c = class_at(text, at);
        if c.start != 2 {
            if last_nl_end > 0 {
                return last_nl_end;
            }
            return advance_ws_lookahead(text, start, end);
        }
        at += c.end;
    }
    if last_nl_end > 0 {
        return last_nl_end;
    }
    at
}

const LANES_80: u64 = 0x8080_8080_8080_8080;
const LANES_7F: u64 = 0x7F7F_7F7F_7F7F_7F7F;
const LANES_20: u64 = 0x2020_2020_2020_2020;
const LANES_1F: u64 = 0x1F1F_1F1F_1F1F_1F1F; // 0x80 - 'a'
const LANES_05: u64 = 0x0505_0505_0505_0505; // 0x80 - ('z' + 1)

#[inline(always)]
fn letter_lanes(x: u64) -> u64 {
    let t = (x | LANES_20) & LANES_7F;
    t.wrapping_add(LANES_1F) & (t.wrapping_add(LANES_05) ^ LANES_80) & (x ^ LANES_80) & LANES_80
}

#[inline(always)]
pub const fn splits_case(scheme: PretokenizerType) -> bool {
    matches!(
        scheme,
        PretokenizerType::O200k
            | PretokenizerType::Nemotron
            | PretokenizerType::NemotronRightAligned
            | PretokenizerType::Kimi
    )
}

#[inline(always)]
pub fn advance_sentencepiece_fast(b: &[u8], pos: usize, end: usize) -> usize {
    let mut next = pos + 1;
    while next < end {
        if let Some(off) = memchr::memchr(b' ', &b[next..end]) {
            let sp = next + off;
            if b[sp - 1] != b' ' {
                return sp;
            }
            next = sp + 1;
        } else {
            return end;
        }
    }
    end
}

#[inline(always)]
pub fn advance_pretoken_fast(
    scheme: PretokenizerType,
    text: &str,
    b: &[u8],
    pos: usize,
    end: usize,
) -> usize {
    if scheme == PretokenizerType::SentencePiece {
        return advance_sentencepiece_fast(b, pos, end);
    }
    let b0 = b[pos];
    let word = if b0 == b' ' { pos + 1 } else { pos };
    let mut at = word;
    let mut prev_lower = 0u64;
    while b.len() >= at + 8 {
        let x = unsafe { (b.as_ptr().add(at) as *const u64).read_unaligned().to_le() };
        let letters = letter_lanes(x);
        let mut stops = letters ^ LANES_80;
        if splits_case(scheme) {
            let lower = letters & (x << 2);
            stops |= (letters ^ lower) & ((lower << 8) | prev_lower);
            prev_lower = lower >> 56;
        }
        if stops == 0 {
            at += 8;
            continue;
        }
        let bit = stops.trailing_zeros() as usize;
        at += bit >> 3;
        if at == word {
            if at < end {
                let c = byte_class(b[at]);
                let next = b[at + 1];
                if c == 3 && next == b' ' {
                    return at + 1;
                }
                if b0 == b'\n' && byte_class(next) != 2 && next < 128 {
                    return at + 1;
                }
            }
            break;
        }
        if at >= end {
            return end;
        }
        if ((x >> bit) & 1) != 0 {
            break;
        }
        if matches!(scheme, PretokenizerType::O200k | PretokenizerType::Kimi) && b[at] == b'\'' {
            let c_end = try_contraction(b, at, end, true);
            if c_end > 0 {
                return c_end;
            }
        }
        return at;
    }
    advance_pretoken(scheme, text, pos, end)
}

// ---------------------------------------------------------------------------
// 64 bytes at a time (AVX2 SIMD fast path + scalar fallback)
// ---------------------------------------------------------------------------

pub const BLOCK: usize = 64;
pub const BLOCK_SPAN: usize = 80;

#[inline(always)]
pub const fn has_block_path(scheme: PretokenizerType) -> bool {
    !matches!(scheme, PretokenizerType::NemotronRightAligned)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn block_starts_avx2<const SCHEME: u8>(w: *const u8, b: &[u8], pos: usize, end: usize) -> u64 {
    use std::arch::x86_64::*;

    const fn scheme_of(s: u8) -> PretokenizerType {
        PretokenizerType::from_u8(s)
    }

    #[inline(always)]
    unsafe fn movemask64(v0: __m256i, v1: __m256i) -> u64 {
        let m0 = _mm256_movemask_epi8(v0) as u32 as u64;
        let m1 = _mm256_movemask_epi8(v1) as u32 as u64;
        m0 | (m1 << 32)
    }

    #[inline(always)]
    unsafe fn eq_mask(v0: __m256i, v1: __m256i, c: u8) -> u64 {
        let vc = _mm256_set1_epi8(c as i8);
        movemask64(_mm256_cmpeq_epi8(v0, vc), _mm256_cmpeq_epi8(v1, vc))
    }

    /// Unsigned byte range check `lo <= byte <= hi` (requires `hi - lo < 127`).
    #[inline(always)]
    unsafe fn range_mask(v0: __m256i, v1: __m256i, lo: u8, hi: u8) -> u64 {
        let off = _mm256_set1_epi8(lo.wrapping_add(128) as i8);
        let lim = _mm256_set1_epi8((hi - lo).wrapping_sub(128).wrapping_add(1) as i8);
        let r0 = _mm256_cmpgt_epi8(lim, _mm256_sub_epi8(v0, off));
        let r1 = _mm256_cmpgt_epi8(lim, _mm256_sub_epi8(v1, off));
        movemask64(r0, r1)
    }

    let scheme = scheme_of(SCHEME);
    let v0 = _mm256_loadu_si256(w as *const __m256i);
    let v1 = _mm256_loadu_si256(w.add(32) as *const __m256i);

    if scheme == PretokenizerType::SentencePiece {
        let sp = eq_mask(v0, v1, b' ');
        return sp & !(sp << 1) & !1u64;
    }

    let case_bit = _mm256_set1_epi8(32);
    let ascii_letter = range_mask(
        _mm256_or_si256(v0, case_bit),
        _mm256_or_si256(v1, case_bit),
        b'a',
        b'z',
    );
    let mut letter = ascii_letter;
    let digit = range_mask(v0, v1, b'0', b'9');
    let space = eq_mask(v0, v1, b' ');
    let ws = space | range_mask(v0, v1, 9, 13);
    // High bit set == bytes 128..=255 -> movemask directly!
    let mut cut = movemask64(v0, v1);
    if scheme == PretokenizerType::DeepSeekV3 {
        cut |= range_mask(v0, v1, 0, 8) | range_mask(v0, v1, 14, 31) | eq_mask(v0, v1, 127);
    }
    let mut upper = if splits_case(scheme) {
        range_mask(v0, v1, b'A', b'Z')
    } else {
        0u64
    };
    let mut wide_punct = 0u64;
    if cut != 0 {
        let mask223 = _mm256_set1_epi8(223u8 as i8);
        let val151 = _mm256_set1_epi8(151u8 as i8);
        let not_mul_div = movemask64(
            _mm256_cmpeq_epi8(_mm256_and_si256(v0, mask223), val151),
            _mm256_cmpeq_epi8(_mm256_and_si256(v1, mask223), val151),
        );
        let cont = cut & !not_mul_div;
        let latin = eq_mask(v0, v1, 195) & (cont >> 1);
        wide_punct = eq_mask(v0, v1, 226)
            & (eq_mask(v0, v1, 128) >> 1)
            & (range_mask(v0, v1, 144, 167) >> 2);
        letter |= latin | (latin << 1);
        if splits_case(scheme) {
            let latin_upper = latin & (range_mask(v0, v1, 128, 158) >> 1);
            upper |= latin_upper | (latin_upper << 1);
        }
        cut &= !(latin | (latin << 1) | wide_punct | (wide_punct << 1) | (wide_punct << 2));
    }
    let punct = !(letter | digit | ws | cut);
    let mut starts;
    let mut quote = eq_mask(v0, v1, b'\'');
    if scheme == PretokenizerType::Gpt2 {
        let same = (letter & (letter << 1)) | (digit & (digit << 1)) | (punct & (punct << 1));
        let inner_ws = ws & (ws << 1) & (ws >> 1);
        starts = !(same | (!ws & (space << 1)) | inner_ws);
        quote &= starts;
    } else {
        let newline = eq_mask(v0, v1, 10) | eq_mask(v0, v1, 13);
        let blank = ws & !newline;
        cut |= blank & (newline >> 1);
        if matches!(scheme, PretokenizerType::O200k | PretokenizerType::Nemotron) {
            cut |= eq_mask(v0, v1, b'/') & (newline << 1);
        }
        let punct_starts = punct & !((punct | space) << 1);
        let prefix = if scheme == PretokenizerType::DeepSeekV3 {
            (((punct_starts & !wide_punct) << 1) & ascii_letter) | (blank << 1)
        } else {
            ((punct_starts & !wide_punct) << 1)
                | ((punct_starts & wide_punct) << 3)
                | (blank << 1)
        };
        let mut word_goes_on = letter << 1;
        if splits_case(scheme) {
            word_goes_on &= !(upper & ((letter & !upper) << 1));
        }
        let mut digit_starts = digit;
        if matches!(
            scheme,
            PretokenizerType::Gpt4
                | PretokenizerType::Olmo3
                | PretokenizerType::DeepSeekV3
                | PretokenizerType::O200k
                | PretokenizerType::Kimi
        ) {
            digit_starts = digit & !(digit << 1);
            let third = digit & (digit << 1) & (digit << 2);
            let mut group = (digit_starts << 3) & third;
            while group != 0 {
                digit_starts |= group;
                group = (group << 3) & third;
            }
        }
        let blank_cont = if scheme == PretokenizerType::DeepSeekV3 {
            (blank << 1) & ((blank | digit) >> 1)
        } else {
            (blank << 1) & (blank >> 1)
        };
        starts = punct_starts
            | digit_starts
            | (letter & !(word_goes_on | prefix))
            | (newline & !((newline | punct) << 1))
            | (blank & !blank_cont);
        quote = if matches!(scheme, PretokenizerType::O200k | PretokenizerType::Kimi) {
            quote & (letter << 1)
        } else if matches!(
            scheme,
            PretokenizerType::Nemotron | PretokenizerType::DeepSeekV3
        ) {
            0
        } else {
            quote & punct_starts
        };
    }
    let seen = cut.isolate_lowest_one().wrapping_sub(1);
    let solid = seen & !ws;
    if solid == 0 {
        return 0;
    }
    let sure = seen & ((((1u64 << 63) >> solid.leading_zeros()).wrapping_shl(2)).wrapping_sub(1));
    starts = starts & sure & !1u64;
    if (quote & sure) != 0 {
        return split_contractions(scheme, b, pos, end, starts, quote & sure, seen);
    }
    starts
}

#[allow(dead_code)]
fn block_starts_scalar<const SCHEME: u8>(w: &[u8], b: &[u8], pos: usize, end: usize) -> u64 {
    let scheme = PretokenizerType::from_u8(SCHEME);
    let mut letter = 0u64;
    let mut digit = 0u64;
    let mut space = 0u64;
    let mut ws = 0u64;
    let mut cut = 0u64;
    let mut upper = 0u64;
    let mut quote = 0u64;
    let mut newline = 0u64;
    let mut slash = 0u64;
    for (i, &c) in w.iter().enumerate().take(64) {
        let bit = 1u64 << i;
        if c >= 128 {
            cut |= bit;
        } else if c.is_ascii_alphabetic() {
            letter |= bit;
            if c.is_ascii_uppercase() {
                upper |= bit;
            }
        } else if c.is_ascii_digit() {
            digit |= bit;
        } else if c == b' ' {
            space |= bit;
            ws |= bit;
        } else if (9..=13).contains(&c) {
            ws |= bit;
            if c == 10 || c == 13 {
                newline |= bit;
            }
        } else if c == b'\'' {
            quote |= bit;
        } else if c == b'/' {
            slash |= bit;
        }
    }
    let punct = !(letter | digit | ws | cut);
    let mut starts;
    if scheme == PretokenizerType::Gpt2 {
        let same = (letter & (letter << 1)) | (digit & (digit << 1)) | (punct & (punct << 1));
        let inner_ws = ws & (ws << 1) & (ws >> 1);
        starts = !(same | (!ws & (space << 1)) | inner_ws);
        quote &= starts;
    } else {
        let blank = ws & !newline;
        cut |= blank & (newline >> 1);
        if matches!(scheme, PretokenizerType::O200k | PretokenizerType::Nemotron) {
            cut |= slash & (newline << 1);
        }
        let punct_starts = punct & !((punct | space) << 1);
        let prefix = (punct_starts << 1) | (blank << 1);
        let mut word_goes_on = letter << 1;
        if splits_case(scheme) {
            word_goes_on &= !(upper & ((letter & !upper) << 1));
        }
        let mut digit_starts = digit;
        if matches!(
            scheme,
            PretokenizerType::Gpt4
                | PretokenizerType::Olmo3
                | PretokenizerType::O200k
                | PretokenizerType::Kimi
        ) {
            digit_starts = digit & !(digit << 1);
            let third = digit & (digit << 1) & (digit << 2);
            let mut group = (digit_starts << 3) & third;
            while group != 0 {
                digit_starts |= group;
                group = (group << 3) & third;
            }
        }
        let blank_cont = if scheme == PretokenizerType::DeepSeekV3 {
            (blank << 1) & ((blank | digit) >> 1)
        } else {
            (blank << 1) & (blank >> 1)
        };
        starts = punct_starts
            | digit_starts
            | (letter & !(word_goes_on | prefix))
            | (newline & !((newline | punct) << 1))
            | (blank & !blank_cont);
        quote = if matches!(scheme, PretokenizerType::O200k | PretokenizerType::Kimi) {
            quote & (letter << 1)
        } else if scheme == PretokenizerType::Nemotron {
            0
        } else {
            quote & punct_starts
        };
    }
    let seen = cut.isolate_lowest_one().wrapping_sub(1);
    let solid = seen & !ws;
    if solid == 0 {
        return 0;
    }
    let sure = seen & ((((1u64 << 63) >> solid.leading_zeros()).wrapping_shl(2)).wrapping_sub(1));
    starts = starts & sure & !1u64;
    if (quote & sure) != 0 {
        return split_contractions(scheme, b, pos, end, starts, quote & sure, seen);
    }
    starts
}

#[inline(always)]
pub fn block_starts<const SCHEME: u8>(w: &[u8], b: &[u8], pos: usize, end: usize) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        return unsafe { block_starts_avx2::<SCHEME>(w.as_ptr(), b, pos, end) };
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { block_starts_avx2::<SCHEME>(w.as_ptr(), b, pos, end) };
        }
    }
    #[allow(unreachable_code)]
    block_starts_scalar::<SCHEME>(w, b, pos, end)
}

#[inline(never)]
fn split_contractions(
    scheme: PretokenizerType,
    b: &[u8],
    pos: usize,
    end: usize,
    starts: u64,
    quotes: u64,
    seen: u64,
) -> u64 {
    let mut out = starts;
    let mut left = quotes;
    let joins_word = matches!(scheme, PretokenizerType::O200k | PretokenizerType::Kimi);
    let mut done = 0usize;
    while left != 0 {
        let i = left.trailing_zeros() as usize;
        left &= left - 1;
        if joins_word && i == done {
            continue;
        }
        if i + 3 >= BLOCK || ((seen >> (i + 3)) & 1) == 0 {
            return out & ((1u64 << i) - 1);
        }
        let c_end = try_contraction(b, pos + i, end, scheme != PretokenizerType::Gpt2);
        if c_end == 0 {
            continue;
        }
        done = c_end - pos;
        let first = if joins_word { i } else { i + 1 };
        out = (out & !((1u64 << done) - (1u64 << first))) | (1u64 << done);
    }
    out
}

#[inline(never)]
fn advance_gpt2(text: &str, pos: usize, end: usize) -> usize {
    let b = text.as_bytes();
    let b0 = b[pos];
    if b0 == b' ' {
        if pos + 1 < end {
            let next = class_at(text, pos + 1);
            if next.start != 2 {
                return scan_class(text, pos + 1 + next.end, end, next.start);
            }
        }
        return advance_ws_lookahead(text, pos, end);
    }
    if b0 == b'\'' {
        let c_end = try_contraction(b, pos, end, false);
        if c_end > 0 {
            return c_end;
        }
        return scan_class(text, pos + 1, end, 3);
    }
    let c0 = class_at(text, pos);
    if c0.start == 2 {
        return advance_ws_lookahead(text, pos, end);
    }
    scan_class(text, pos + c0.end, end, c0.start)
}

#[inline(never)]
fn advance_cl100k_family(
    text: &str,
    pos: usize,
    end: usize,
    max_digits: usize,
    include_marks: bool,
) -> usize {
    let b = text.as_bytes();
    let b0 = b[pos];
    if b0 == b'\'' {
        let c_end = try_contraction(b, pos, end, true);
        if c_end > 0 {
            return c_end;
        }
    }
    let c0 = class_at_marks(text, pos, include_marks);
    if c0.start == 0 {
        return scan_class_marks(text, pos + c0.end, end, 0, include_marks);
    }
    let after0 = pos + c0.end;
    if b0 != b'\r' && b0 != b'\n' && c0.start != 1 && after0 < end {
        let c1 = class_at_marks(text, after0, include_marks);
        if c1.start == 0 {
            return scan_class_marks(text, after0 + c1.end, end, 0, include_marks);
        }
    }
    advance_non_word(text, pos, end, c0, max_digits, false, include_marks, false)
}

#[allow(clippy::too_many_arguments)]
fn advance_non_word(
    text: &str,
    pos: usize,
    end: usize,
    c0: Span,
    max_digits: usize,
    punct_slash: bool,
    include_marks: bool,
    right_aligned_digits: bool,
) -> usize {
    if c0.start == 1 {
        if right_aligned_digits {
            return scan_digits_right_aligned(text, pos, end);
        }
        return scan_digits_max(text, pos, end, max_digits);
    }
    let bytes = text.as_bytes();
    let mut punct = pos;
    let mut c = c0;
    if bytes[pos] == b' ' && pos + 1 < end {
        punct = pos + 1;
        c = class_at_marks(text, punct, include_marks);
    }
    if c.start != 3 {
        return advance_ws_newline(text, pos, end, true);
    }
    let mut at = scan_class_marks(text, punct + c.end, end, 3, include_marks);
    while at < end {
        let nb = bytes[at];
        if nb != b'\r' && nb != b'\n' && !(punct_slash && nb == b'/') {
            break;
        }
        at += 1;
    }
    at
}

fn is_unicode_upper(cp: u32) -> bool {
    (192..=214).contains(&cp)
        || (216..=222).contains(&cp)
        || (913..=937).contains(&cp)
        || (1024..=1071).contains(&cp)
}

fn is_unicode_lower(cp: u32) -> bool {
    (223..=246).contains(&cp)
        || (248..=255).contains(&cp)
        || (945..=969).contains(&cp)
        || (1072..=1119).contains(&cp)
}

#[derive(Clone, Copy)]
struct CasedChar {
    in_upper: bool,
    in_lower: bool,
    len: usize,
}

fn cased_char_at(text: &str, at: usize, exclude_han: bool) -> CasedChar {
    let b = text.as_bytes()[at];
    if b < 128 {
        return CasedChar {
            in_upper: is_ascii_upper(b),
            in_lower: is_ascii_lower(b),
            len: 1,
        };
    }
    let (cp, len) = decode_utf8_char(text, at);
    let in_word = (is_unicode_mark(cp) || unicode_class(cp) == 0) && !(exclude_han && is_han(cp));
    CasedChar {
        in_upper: in_word && !is_unicode_lower(cp),
        in_lower: in_word && !is_unicode_upper(cp),
        len,
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn advance_o200k_family(
    text: &str,
    pos: usize,
    end: usize,
    allow_contractions: bool,
    max_digits: usize,
    right_aligned_digits: bool,
    punct_slash: bool,
    separate_han: bool,
) -> usize {
    if separate_han {
        let mut at = pos;
        while at < end {
            let h = is_han_at(text, at);
            if h.start != 1 {
                break;
            }
            at += h.end;
        }
        if at > pos {
            return at;
        }
    }
    let bytes = text.as_bytes();
    let b0 = bytes[pos];
    let c0 = class_at_marks(text, pos, true);
    let mut letter_start = pos;
    if c0.start > 1 && b0 != b'\r' && b0 != b'\n' {
        letter_start = pos + c0.end;
    }
    let mut at = letter_start;
    let mut in_upper = true;
    while at < end {
        let c = cased_char_at(text, at, separate_han);
        in_upper = in_upper && c.in_upper;
        if !in_upper && !c.in_lower {
            break;
        }
        at += c.len;
    }
    if at > letter_start {
        if allow_contractions {
            let c_end = try_contraction(bytes, at, end, true);
            if c_end > 0 {
                return c_end;
            }
        }
        return at;
    }
    advance_non_word(
        text,
        pos,
        end,
        c0,
        max_digits,
        punct_slash,
        false,
        right_aligned_digits,
    )
}

fn deepseek_in_region(text: &str, at: usize, in_cjk: bool) -> bool {
    if class_at(text, at).start == 1 {
        return false;
    }
    (is_deepseek_cjk_at(text, at).start == 1) == in_cjk
}

#[inline(never)]
fn advance_deepseek_v3(text: &str, pos: usize, end: usize) -> usize {
    let b = text.as_bytes();
    let b0 = b[pos];
    let c0 = class_at(text, pos);
    if c0.start == 1 {
        return scan_digits_max(text, pos, end, 3);
    }
    let in_cjk = is_deepseek_cjk_at(text, pos).start == 1;
    // Alt 1: `[ascii punct][A-Za-z]+`
    if is_ascii_punct(b0)
        && pos + 1 < end
        && deepseek_in_region(text, pos + 1, in_cjk)
        && is_ascii_letter(b[pos + 1])
    {
        let mut at = pos + 2;
        while at < end && deepseek_in_region(text, at, in_cjk) && is_ascii_letter(b[at]) {
            at += 1;
        }
        return at;
    }
    // Alt 2: `[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+`
    let cm0 = class_at_marks(text, pos, true);
    if cm0.start == 0 {
        let mut at = pos + cm0.end;
        while at < end && deepseek_in_region(text, at, in_cjk) {
            let cm = class_at_marks(text, at, true);
            if cm.start != 0 {
                break;
            }
            at += cm.end;
        }
        return at;
    }
    if b0 != b'\r' && b0 != b'\n' && cm0.start == 2 {
        let after0 = pos + cm0.end;
        if after0 < end
            && deepseek_in_region(text, after0, in_cjk)
            && class_at_marks(text, after0, true).start == 0
        {
            let mut at = after0;
            while at < end && deepseek_in_region(text, at, in_cjk) {
                let cm = class_at_marks(text, at, true);
                if cm.start != 0 {
                    break;
                }
                at += cm.end;
            }
            return at;
        }
    }
    // Alt 3: ` ?[\p{P}\p{S}]+[\r\n]*`
    if b0 == b' '
        && pos + 1 < end
        && deepseek_in_region(text, pos + 1, in_cjk)
        && class_at_marks(text, pos + 1, true).start == 3
    {
        let mut at = pos + 1;
        while at < end && deepseek_in_region(text, at, in_cjk) {
            let cm = class_at_marks(text, at, true);
            if cm.start != 3 {
                break;
            }
            at += cm.end;
        }
        while !in_cjk && at < end && (b[at] == b'\r' || b[at] == b'\n') {
            at += 1;
        }
        return at;
    }
    if cm0.start == 3 {
        let mut at = pos + cm0.end;
        while at < end && deepseek_in_region(text, at, in_cjk) {
            let cm = class_at_marks(text, at, true);
            if cm.start != 3 {
                break;
            }
            at += cm.end;
        }
        while !in_cjk && at < end && (b[at] == b'\r' || b[at] == b'\n') {
            at += 1;
        }
        return at;
    }
    // Alt 4-6: `\s*[\r\n]+|\s+(?!\S)|\s+` within region
    let mut ws_end = pos;
    while ws_end < end
        && deepseek_in_region(text, ws_end, in_cjk)
        && class_at(text, ws_end).start == 2
    {
        ws_end += class_at(text, ws_end).end;
    }
    if ws_end < end && deepseek_in_region(text, ws_end, in_cjk) {
        return advance_ws_newline(text, pos, end, true);
    }
    advance_ws_newline(text, pos, ws_end, true)
}

#[inline(always)]
pub fn advance_pretoken(scheme: PretokenizerType, text: &str, pos: usize, end: usize) -> usize {
    match scheme {
        PretokenizerType::Gpt2 => advance_gpt2(text, pos, end),
        PretokenizerType::Gpt4 => advance_cl100k_family(text, pos, end, 3, false),
        PretokenizerType::Qwen2 => advance_cl100k_family(text, pos, end, 1, false),
        PretokenizerType::Qwen35 => advance_cl100k_family(text, pos, end, 1, true),
        PretokenizerType::Olmo3 => advance_cl100k_family(text, pos, end, 3, false),
        PretokenizerType::DeepSeekV3 => advance_deepseek_v3(text, pos, end),
        PretokenizerType::O200k => {
            advance_o200k_family(text, pos, end, true, 3, false, true, false)
        }
        PretokenizerType::Nemotron => {
            advance_o200k_family(text, pos, end, false, 1, false, true, false)
        }
        PretokenizerType::NemotronRightAligned => {
            advance_o200k_family(text, pos, end, false, 3, true, true, false)
        }
        PretokenizerType::Kimi => {
            advance_o200k_family(text, pos, end, true, 3, false, false, true)
        }
        PretokenizerType::SentencePiece => end,
    }
}

pub fn pretokenize_spans(
    scheme: PretokenizerType,
    text: &str,
    start: usize,
    end: usize,
) -> Vec<Span> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut at = start;
    while at < end {
        if scheme == PretokenizerType::NemotronRightAligned && is_digit_at(text, at) {
            let run = scan_digit_run(text, at, end);
            let rem = run.start % 3;
            let first = if rem == 0 { 3 } else { rem };
            let next = scan_digits_n(text, at, run.end, first);
            out.push(Span {
                start: at,
                end: next,
            });
            at = next;
            while at < run.end {
                let g_end = scan_digits_n(text, at, run.end, 3);
                out.push(Span {
                    start: at,
                    end: g_end,
                });
                at = g_end;
            }
            continue;
        }
        let next = advance_pretoken_fast(scheme, text, b, at, end);
        out.push(Span {
            start: at,
            end: next,
        });
        at = next;
    }
    out
}

#[inline]
pub fn find_safe_split_point(b: &[u8], target: usize, end: usize) -> usize {
    let mut at = target.max(1);
    while at + 1 < end {
        if b[at] == b' ' && b[at - 1].is_ascii_alphabetic() && b[at + 1].is_ascii_alphabetic() {
            return at;
        }
        at += 1;
    }
    end
}
