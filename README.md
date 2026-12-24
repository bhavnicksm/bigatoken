<div align="center">

<img alt="Bigatoken — BPE at GB/s, Written in Blood" src="assets/banner.png" width="100%">

<br>

**Up to 2.04 GB/s (2,042.7 MB/s) in pure Blood — 2.8×–7.9× faster than GigaToken (Rust), up to 230× faster than `tiktoken`, and up to 2,270× faster than HuggingFace `tokenizers`.**

*Tokenize your text data in pure Blood with zero external dependencies!*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/benchmark-light.svg">
  <img alt="Bigatoken Encoding Throughput Benchmark" src="assets/benchmark-light.svg" width="700">
</picture>

Note that GigaToken, HF `tokenizers`, and `tiktoken` are all running compiled Rust!
</div>

## What is Bigatoken?
Bigatoken is a complete rewrite of [GigaToken](https://github.com/marcelroed/gigatoken) in pure [Blood](https://blood-lang.org/) (`v0.0.22`).
It supports every tokenizer family supported by GigaToken — all 10 ByteLevel BPE pretokenizer schemes plus SentencePiece BPE (`byte_fallback` + `Metaspace`), `.tiktoken` rank files, and HuggingFace `tokenizer.json` files with automatic pretokenizer detection.
See the [Benchmarks](#benchmarks) section for verified oracle parity and throughput numbers across tokenizers.

## Installation
```bash
git clone https://github.com/bhavnicksm/bigatoken.git
cd bigatoken
blood build --opt 3 --lto thin bigatoken_cli.main -o ./bigatoken
```

## Usage
Bigatoken can be used as a Blood library or via the standalone CLI with any `.tiktoken` file, any HuggingFace `tokenizer.json`, or the built-in GPT-2 starter vocabulary.

### CLI (Drop-In with HuggingFace `tokenizer.json` or `.tiktoken`)
```bash
# Auto-detects the pretokenizer scheme (or SentencePiece) from any HuggingFace tokenizer.json
./bigatoken -v tokenizer.json -f input.txt -j

# Encode with any OpenAI .tiktoken file (r50k_base, cl100k_base, o200k_base)
./bigatoken -v o200k_base.tiktoken -s o200k -f input.txt -j

# Decode JSON token IDs back to UTF-8 text
echo '[15496, 995]' | ./bigatoken -v gpt2_tokenizer.json -d

# Pretokenize only (inspect exact pretoken boundaries)
echo "HelloWorld 1234567" | ./bigatoken -s nemotron_right_aligned -p

# Fast token count without allocating an output ID vector
./bigatoken -v cl100k_base.tiktoken -s cl100k -f book.txt -c

# Cap pretoken cache memory (triggers generation wipes when full)
./bigatoken -v cl100k_base.tiktoken -s cl100k -m 64 -f corpus.txt -j

# Benchmark steady-state throughput over N iterations
./bigatoken -v r50k_base.tiktoken -s gpt2 -f book.txt -r 10
```

### Blood Library API
```blood
// Auto-detect pretokenizer & mode from HuggingFace tokenizer.json
let tok = BigaTokenizer.from_hf_json_auto(json_content)?
let ids = tok.encode("Hello, world!")
let text = tok.decode(ids)?

// Or load a .tiktoken file with any of the 10 ByteLevel schemes
let tok4o = BigaTokenizer.from_tiktoken(tiktoken_content, .O200k)?
tok4o.set_max_cache_bytes(64 * 1024 * 1024)
let batch = tok4o.encode_batch(["This is a test string", "And here is another"])

// Multi-core parallel encoding across all available CPU cores
let ids = tok.encode_parallel(large_document)
```

<!-- benchmarks:start -->
## Benchmarks

<details open>
<summary><b>Encoding throughput &amp; oracle parity on War and Peace (3.36 MB) — Intel Xeon (8 vCPUs, <code>blood build --opt 3 --lto thin</code>)</b></summary>

| Tokenizer | Scheme | Tokens | bigatoken (Blood) | GigaToken (Rust) | tiktoken | HF tokenizers | vs GigaToken | Exact Match |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| OLMo 2 / 3 | `auto` (`olmo3`) | 780,459 | **2,042.7 MB/s** | 388.3 MB/s | — | 0.9 MB/s | **5.26×** | 100% |
| GPT-2 (`r50k_base`) | `gpt2` | 921,575 | **2,011.0 MB/s** | — | 13.1 MB/s | 1.3 MB/s | — | 100% |
| GPT-4 / Llama 3 / Phi-4 (`cl100k`) | `cl100k` | 780,459 | **1,956.8 MB/s** | — | 13.1 MB/s | — | — | 100% |
| GPT-2 (HF `tokenizer.json`) | `auto` (`gpt2`) | 921,575 | **1,896.4 MB/s** | 304.5 MB/s | 13.1 MB/s | 1.3 MB/s | **6.23×** | 100% |
| GPT-4o / GPT-OSS / Llama 4 (`o200k`) | `o200k` | 773,104 | **1,890.1 MB/s** | — | 8.2 MB/s | — | — | 100% |
| Qwen 2 / 2.5 / Qwen 3 | `auto` (`qwen2`) | 780,539 | **1,581.9 MB/s** | 215.5 MB/s | — | 0.8 MB/s | **7.34×** | 100% |
| DeepSeek V3 / R1 / V4 | `auto` (`deepseek_v3`) | 876,777 | **1,149.4 MB/s** | 179.8 MB/s | — | 1.3 MB/s | **6.39×** | 100% |
| ModernBERT | `auto` (`gpt2`) | 861,777 | **923.5 MB/s** | 117.3 MB/s | — | 1.2 MB/s | **7.87×** | 100% |
| TinyLlama / Llama 2 (SentencePiece) | `auto` (`sentencepiece`) | 929,484 | **568.1 MB/s** | 201.8 MB/s | — | 1.3 MB/s | **2.82×** | 100% |

<sub>All 9 tokenizers verified 100% bit-exact (0 token mismatches) against GigaToken, HuggingFace `tokenizers`, and OpenAI `tiktoken` on the full 3,359,610-byte War and Peace corpus plus a multilingual/edge-case torture suite (CJK, Cyrillic, Greek, combining marks/NFC, emoji, CRLF, special tokens).</sub>

</details>

<details>
<summary><b>Supported Tokenizer Families (Full GigaToken Parity)</b></summary>

Every tokenizer supported by GigaToken maps to one of Bigatoken's 10 hand-rolled ByteLevel BPE pretokenizers or SentencePiece BPE engine (auto-detected from `tokenizer.json`):

| Scheme (`-s`) | Pretokenizer / Mode | Model Families |
|---|---|---|
| `gpt2` (`r50k`, `p50k`, `modernbert`) | GPT-2 / r50k regex | GPT-2, ModernBERT |
| `gpt4` (`cl100k`, `llama3`, `phi4`) | cl100k regex | GPT-4, Llama 3 / 3.1 / 3.2 / 3.3, Phi-4, Phi-4-mini, SmolLM3 |
| `qwen2` (`qwen3`) | Qwen2 single-digit regex | Qwen 2 / 2.5, Qwen 3, InternVL3, MiniCPM-o |
| `qwen35` | Qwen3.5 `[\p{L}\p{M}]+` regex | Qwen 3.5 / 3.6 |
| `olmo3` (`olmo2`, `dolma2`) | Dolma2 3-digit regex | OLMo 2 / 3 |
| `deepseek_v3` (`deepseek`, `deepseek_r1`) | 3-stage Split Sequence (digits, CJK, main) | DeepSeek V3 / V3.1 / V3.2 / R1 / V4 |
| `o200k` (`gpt4o`, `gpt_oss`, `llama4`, `glm4`, `glm5`) | o200k case-structured regex | GPT-4o, GPT-OSS, Llama 4, GLM 4 / 5 |
| `nemotron` (`nemotron3`) | o200k without contractions, single digit | Nemotron 3 Nano / Super / Ultra |
| `nemotron_right_aligned` | Nemotron right-aligned 3-digit groups (`1\|234\|567`) | Nemotron right-aligned variants |
| `kimi` (`kimi_k2`) | o200k with `[\p{Han}]+` runs, no `/` punct tail | Kimi K2 / K2.5 / K2.6 / K2.7, Moonlight |
| `sentencepiece` (`spm`, `llama2`, `mistral`, `gemma`) | Metaspace `▁` + `<0xHH>` byte-fallback BPE | Llama 2, TinyLlama, Phi-3, CodeLlama, Mistral 7B v0.3, Gemma 1 / 3 / 4 |

</details>
<!-- benchmarks:end -->

## FAQ

### Q: How is a pure Blood implementation 437×–2,270× faster than Rust HuggingFace `tokenizers`?
Bigatoken combines GigaToken's algorithmic and data-structure breakthroughs with Blood's SIMD and `PoolTasks` parallelism:
1. **No regex engine — 64-byte SIMD pretokenization**: all 10 ByteLevel BPE schemes use hand-rolled scanners (`src/pretokenize.blood`) with a 64-byte (`2×u8x32`) SIMD fast path that emits boundary bitmasks stepped via `trailing_zeros`.
2. **Hybrid `PairRankTable`** (`src/pair_table.blood`): a flat `256 × 256` dense table for byte-byte pairs (0-cycle hash, 1 load) backed by a packed-`u64` Fibonacci open-addressed hash table for higher-rank pairs, plus optional explicit HF merge-rank indirection.
3. **Dual-path BPE merge** (`src/bpe.blood`): inline array scan with reusable scratch for short pretokens (`len <= 32`, ~99.9% of inputs) and an `O(n log n)` doubly-linked list + binary min-heap for long pretokens.
4. **2-way hot table + interleaved `ShortPretokenCache`** (`src/cache.blood`, `src/store.blood`): packs ≤15-byte pretokens via masked unaligned `load_u64_le` reads, checks a 256 KB 2-way L2-resident hot table with pre-unpacked token IDs before probing an interleaved stride-4 `Vec<u64>` cache, and writes directly into a pre-zeroed `TokenSink` cursor.
5. **Lock-free multi-core `PoolTasks` parallelism + worker cache merging** (`src/tokenizer.blood`, `src/store.blood`): dynamic work-stealing chunks read the shared cache/arena lock-free, lazily allocate local stores on miss, merge learned entries back into the shared cache, and join outputs with `Vec.append_copy`.
6. **O(1) added-token fast-skip**: a 256-entry first-byte bitmap (`added_first_byte`) and 64-byte SIMD scan skip added-token matching on normal prose, even for models with 800+ added tokens like DeepSeek V3.

### Q: How do I run the full verification suite?
```bash
blood test
blood test -k property --seeds 0:50
blood check
blood lint
blood build --opt 3 --lto thin bigatoken_cli.main -o ./bigatoken
```

## Citation
Bigatoken is a Blood-language rewrite of [GigaToken](https://github.com/marcelroed/gigatoken):

```bibtex
@software{roed2026gigatoken,
  author = {Marcel R{\o}d},
  title = {{G}igatoken: SIMD and Cache Hierarchies for 1000x Faster Byte-Pair Encoding Tokenization on Modern CPUs},
  url = {https://github.com/marcelroed/gigatoken},
  year = {2026},
}
```

## Known Issues
* WordPiece and Unigram models are not supported (same as GigaToken).
* SentencePiece BPE is functional and 100% oracle-exact, though less cache-optimized than the ByteLevel BPE fast path (same as GigaToken).
