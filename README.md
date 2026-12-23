# bigatoken

Fast byte-level BPE tokenizer rewritten from [GigaToken](https://github.com/marcelroed/gigatoken) in [Blood](https://blood-lang.org/).

## Architecture

- **Hybrid `PairRankTable`** (`src/pair_table.blood`): dense `256×256` flat array for byte-byte pairs (zero-hash single load) + packed-`u64` Fibonacci open-addressed hash table for higher-rank pairs (supports vocab IDs up to 2,097,151).
- **Dual-path BPE merge engine** (`src/bpe.blood`): inline array scan for short pretokens (`len <= 32`) + `O(n log n)` doubly-linked list and binary min-heap with reusable `MergeScratch` for longer pretokens.
- **15-byte `ShortPretokenCache`** (`src/cache.blood`): open-addressed table storing 15-byte packed keys and up to 4 token IDs **inline** (avoiding `token_arena` indirection for >99% of hits), plus generation-based `set_max_cache_bytes` memory budgeting.
- **Hand-rolled pretokenizers** (`src/pretokenize.blood`): `gpt2` (`r50k`/`p50k`), `cl100k` (`gpt4`), `qwen2`, and `o200k` (`gpt4o`).
- **Loaders & special tokens** (`src/tokenizer.blood`): `.tiktoken` (`<base64> <rank>`), HuggingFace `tokenizer.json` (GPT-2 byte-to-unicode vocab + `added_tokens`), atomic special-token matching, and a built-in GPT-2 starter vocab.

## Oracle Verification (War and Peace — 3.36 MB)

Verified 100% token-for-token exact match against OpenAI `tiktoken` and HuggingFace `tokenizers`:

| Encoding | Scheme | Tokens | `tiktoken` | HF `tokenizers` | `bigatoken` (incl. vocab load + JSON) | Match |
| --- | --- | --- | --- | --- | --- | --- |
| `r50k_base` (GPT-2) | `gpt2` | 921,575 | 253.4 ms | 2,286.9 ms | 120.4 ms | 100% |
| `cl100k_base` (GPT-4) | `cl100k` | 780,459 | 230.5 ms | — | 160.6 ms | 100% |
| `o200k_base` (GPT-4o) | `o200k` | 773,104 | 166.5 ms | — | 302.3 ms | 100% |

Also verified 100% exact match on Moby Dick (354,334 tokens), Les Misérables FR (278,407 tokens), and a multilingual/edge-case torture corpus (CJK, Cyrillic, Greek, Arabic, emoji, contractions, whitespace) for both `.tiktoken` and HuggingFace `tokenizer.json`.

## Quickstart

Requires [Blood](https://github.com/anomalyco/blood) (`v0.0.19`) and Clang 16+.

```sh
blood test
blood check
blood lint
blood build bigatoken.main -o ./bigatoken
```

### CLI

```sh
# Encode with built-in GPT-2 starter vocab
printf "I'm bigatoken, running in Blood!" | ./bigatoken

# Encode with a full .tiktoken or HuggingFace tokenizer.json vocab
./bigatoken --scheme gpt2 --vocab gpt2_tokenizer.json --json -f document.txt
./bigatoken --scheme cl100k --vocab cl100k_base.tiktoken --count -f document.txt

# Decode JSON token IDs back to UTF-8
printf "[73, 39, 109]" | ./bigatoken --decode --vocab gpt2.tiktoken
```
