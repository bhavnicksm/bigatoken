use bigatoken::{
    bpe_merge, bpe_merge_heap, bpe_merge_small, load_tokenizer, pretokenize_spans, AddedTokenDef,
    BigaTokenizer, Error, MergeRule, MergeScratch, PairRankTable, PretokenizerType, NO_MERGE,
};

#[test]
fn pretokenizers_cover_gpt2_cl100k_qwen2_o200k() {
    let s = "I'm don't  hello 12345!\r\n\r\nNext";
    let gpt2 = pretokenize_spans(PretokenizerType::Gpt2, s, 0, s.len());
    assert!(!gpt2.is_empty());
    assert_eq!(&s[gpt2[0].start..gpt2[0].end], "I");
    assert_eq!(&s[gpt2[1].start..gpt2[1].end], "'m");

    let cl100k = pretokenize_spans(PretokenizerType::Gpt4, s, 0, s.len());
    assert!(cl100k.iter().any(|sp| &s[sp.start..sp.end] == "123"));

    let qwen2 = pretokenize_spans(PretokenizerType::Qwen2, "123", 0, 3);
    assert_eq!(qwen2.len(), 3);

    let o200k_s = "HelloWorld's 12345";
    let o200k = pretokenize_spans(PretokenizerType::O200k, o200k_s, 0, o200k_s.len());
    assert_eq!(o200k.len(), 5);
    assert_eq!(&o200k_s[o200k[0].start..o200k[0].end], "Hello");
    assert_eq!(&o200k_s[o200k[1].start..o200k[1].end], "World's");

    assert_eq!(PretokenizerType::from_name("gpt2"), Some(PretokenizerType::Gpt2));
    assert_eq!(PretokenizerType::from_name("cl100k"), Some(PretokenizerType::Gpt4));
    assert_eq!(PretokenizerType::from_name("qwen2"), Some(PretokenizerType::Qwen2));
    assert_eq!(PretokenizerType::from_name("o200k"), Some(PretokenizerType::O200k));
    assert_eq!(PretokenizerType::from_name("nope"), None);
    assert_eq!(
        PretokenizerType::from_split_regex(
            r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
        ),
        Some(PretokenizerType::Gpt2)
    );
}

#[test]
fn pair_rank_table_dense_and_sparse() {
    let rules = vec![
        MergeRule { left: 97, right: 98, rank: 256, merged: 256 },
        MergeRule { left: 256, right: 99, rank: 257, merged: 257 },
        MergeRule { left: 257, right: 256, rank: 50000, merged: 50000 },
    ];
    let t = PairRankTable::build(&rules);
    assert_eq!(t.rank(97, 98), 256);
    assert_eq!(t.rank(256, 99), 257);
    assert_eq!(t.rank(257, 256), 50000);
    assert_eq!(t.rank(98, 97), NO_MERGE);
    assert_eq!(t.rank(256, 257), NO_MERGE);
}

#[test]
fn bpe_small_and_heap_identical() {
    let rules = vec![
        MergeRule { left: 97, right: 98, rank: 256, merged: 256 },
        MergeRule { left: 256, right: 99, rank: 257, merged: 257 },
        MergeRule { left: 257, right: 257, rank: 258, merged: 258 },
    ];
    let t = PairRankTable::build(&rules);
    let mut a = Vec::new();
    let mut b = Vec::new();
    for _ in 0..8 {
        a.extend_from_slice(&[97, 98, 99]);
        b.extend_from_slice(&[97, 98, 99]);
    }
    let mut scratch = MergeScratch::new();
    bpe_merge_small(&t, &mut a, &mut scratch);
    bpe_merge_heap(&t, &mut b, &mut scratch);
    assert_eq!(a, b);
    assert_eq!(a.len(), 4);
    assert_eq!(a[0], 258);
}

#[test]
fn cache_inline_spill_and_budget_wipe() {
    let mut tok = BigaTokenizer::builtin_gpt2();
    tok.set_max_cache_bytes(1024);
    let text = "hello world! the token in rust — 🦛🦀";
    let ids1 = tok.encode(text);
    let ids2 = tok.encode(text);
    assert_eq!(ids1, ids2);
    assert_eq!(tok.count(text), ids1.len());
    assert_eq!(tok.decode(&ids1).unwrap(), text);
    assert!(tok.cache_entries() > 0);

    for i in 0..40 {
        let _ = tok.encode(&format!("w{i}"));
    }
    assert!(tok.cache_generations() >= 1);
    let gens_before = tok.cache_generations();
    for i in 0..20 {
        let _ = tok.encode(&format!("verylongpretokenword{i}"));
    }
    assert!(tok.cache_generations() > gens_before);
    tok.clear_cache();
    assert_eq!(tok.cache_entries(), 0);
}

#[test]
fn regressions_scheme_override_unicode_and_vocab_gaps() {
    let q = load_tokenizer("qwen2", "", "").unwrap();
    assert_eq!(q.scheme, PretokenizerType::Qwen2);

    let jp_s = "テスト・テスト";
    let jp = pretokenize_spans(PretokenizerType::Gpt2, jp_s, 0, jp_s.len());
    assert_eq!(jp.len(), 3);

    let cyr_s = "ПриветМир";
    let cyr = pretokenize_spans(PretokenizerType::O200k, cyr_s, 0, cyr_s.len());
    assert_eq!(cyr.len(), 2);

    let mut tok = BigaTokenizer::builtin_gpt2();
    tok.add_special_token("<|gap_end|>", 500);
    assert!(matches!(tok.decode(&[450]), Err(Error::Decode(_))));
}

#[test]
fn all_10_pretokenizer_schemes() {
    let nr = pretokenize_spans(PretokenizerType::NemotronRightAligned, "1234567", 0, 7);
    assert_eq!(nr.len(), 3);
    assert_eq!(nr[0].end - nr[0].start, 1);
    assert_eq!(nr[1].end - nr[1].start, 3);
    assert_eq!(nr[2].end - nr[2].start, 3);

    let nm = pretokenize_spans(PretokenizerType::Nemotron, "don't 42", 0, 8);
    assert!(nm.len() >= 4);

    let km_s = "hello世界world";
    let km = pretokenize_spans(PretokenizerType::Kimi, km_s, 0, km_s.len());
    assert_eq!(km.len(), 3);

    let ds_s = "foo1234世界.bar";
    let ds = pretokenize_spans(PretokenizerType::DeepSeekV3, ds_s, 0, ds_s.len());
    assert!(ds.len() >= 4);

    let ol = pretokenize_spans(PretokenizerType::Olmo3, "2026", 0, 4);
    assert_eq!(ol.len(), 2);
    assert_eq!(ol[0].end - ol[0].start, 3);

    assert_eq!(PretokenizerType::from_name("qwen35"), Some(PretokenizerType::Qwen35));
    assert_eq!(PretokenizerType::from_name("olmo3"), Some(PretokenizerType::Olmo3));
    assert_eq!(PretokenizerType::from_name("deepseek_v3"), Some(PretokenizerType::DeepSeekV3));
    assert_eq!(PretokenizerType::from_name("nemotron"), Some(PretokenizerType::Nemotron));
    assert_eq!(
        PretokenizerType::from_name("nemotron_right_aligned"),
        Some(PretokenizerType::NemotronRightAligned)
    );
    assert_eq!(PretokenizerType::from_name("kimi"), Some(PretokenizerType::Kimi));
    assert_eq!(PretokenizerType::from_name("sentencepiece"), Some(PretokenizerType::SentencePiece));
}

#[test]
fn explicit_merges_and_added_token_flags() {
    let rules = vec![
        MergeRule { left: 97, right: 98, rank: 0, merged: 300 },
        MergeRule { left: 300, right: 99, rank: 1, merged: 301 },
    ];
    let t = PairRankTable::build(&rules);
    let mut syms = vec![97, 98, 99];
    let mut scratch = MergeScratch::new();
    bpe_merge(&t, &mut syms, &mut scratch);
    assert_eq!(syms, vec![301]);

    let mut tok = BigaTokenizer::builtin_gpt2();
    tok.add_added_token(AddedTokenDef {
        content: "cat".into(),
        id: 600,
        special: false,
        lstrip: true,
        rstrip: true,
        single_word: true,
    });
    let ids = tok.encode("the   cat   sat");
    assert!(ids.contains(&600));
    let ids_in_word = tok.encode("category");
    assert!(!ids_in_word.contains(&600));
}

#[test]
fn parallel_matches_serial_exactly() {
    let mut tok = BigaTokenizer::builtin_gpt2();
    let base = "The quick brown fox jumps over the lazy dog! 1234567890 — café naïve Привет 世界 🦀\r\n";
    let text = base.repeat(2000);
    let serial = tok.encode(&text);
    tok.clear_cache();
    let parallel_cold = tok.encode_parallel(&text);
    let parallel_warm = tok.encode_parallel(&text);
    assert_eq!(serial, parallel_cold);
    assert_eq!(serial, parallel_warm);
    assert_eq!(tok.decode(&parallel_warm).unwrap(), text);
}
