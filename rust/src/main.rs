use std::env;
use std::fs;
use std::io::{self, Read, Write};
use std::process;
use std::time::Instant;

use bigatoken::{load_tokenizer, pretokenize_spans};

struct CliOptions {
    vocab: String,
    scheme: String,
    file: String,
    json: bool,
    count: bool,
    decode: bool,
    pretokenize: bool,
    max_cache_mb: usize,
    batch: bool,
    bench_iters: usize,
    cold: bool,
}

fn parse_args() -> Result<CliOptions, String> {
    let mut opts = CliOptions {
        vocab: String::new(),
        scheme: "auto".to_string(),
        file: String::new(),
        json: false,
        count: false,
        decode: false,
        pretokenize: false,
        max_cache_mb: 0,
        batch: false,
        bench_iters: 0,
        cold: false,
    };
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-v" | "--vocab" => {
                opts.vocab = args.next().ok_or("missing value for -v")?;
            }
            "-s" | "--scheme" => {
                opts.scheme = args.next().ok_or("missing value for -s")?;
            }
            "-f" | "--file" => {
                opts.file = args.next().ok_or("missing value for -f")?;
            }
            "-j" | "--json" => opts.json = true,
            "-c" | "--count" => opts.count = true,
            "-d" | "--decode" => opts.decode = true,
            "-p" | "--pretokenize" => opts.pretokenize = true,
            "-m" | "--max-cache-mb" => {
                let v = args.next().ok_or("missing value for -m")?;
                opts.max_cache_mb = v.parse().map_err(|_| "invalid integer for -m")?;
            }
            "-b" | "--batch" => opts.batch = true,
            "-r" | "--bench-iters" => {
                let v = args.next().ok_or("missing value for -r")?;
                opts.bench_iters = v.parse().map_err(|_| "invalid integer for -r")?;
            }
            "--cold" => opts.cold = true,
            "-h" | "--help" => {
                println!(
                    "bigatoken (Rust)\n\
                     Usage: bigatoken [-v VOCAB] [-s SCHEME] [-f FILE] [-j|-c|-d|-p|-b|-r N] [-m MB] [--cold]"
                );
                process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(opts)
}

fn read_input(file: &str) -> io::Result<String> {
    if !file.is_empty() {
        return fs::read_to_string(file);
    }
    let mut s = String::new();
    io::stdin().read_to_string(&mut s)?;
    Ok(s)
}

fn main() {
    let opts = match parse_args() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("bigatoken: {e}");
            process::exit(2);
        }
    };
    let text = match read_input(&opts.file) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("bigatoken: io error: {e}");
            process::exit(1);
        }
    };
    let vocab_content = if !opts.vocab.is_empty() {
        match fs::read_to_string(&opts.vocab) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("bigatoken: io error reading vocab: {e}");
                process::exit(1);
            }
        }
    } else {
        String::new()
    };
    let mut tok = match load_tokenizer(&opts.scheme, &opts.vocab, &vocab_content) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("bigatoken: {e}");
            process::exit(2);
        }
    };
    if opts.max_cache_mb > 0 {
        tok.set_max_cache_bytes(opts.max_cache_mb * 1024 * 1024);
    }
    if opts.bench_iters > 0 {
        if opts.cold {
            let t0 = Instant::now();
            let ids = tok.encode_parallel(&text);
            let elapsed_ns = t0.elapsed().as_nanos();
            println!(
                "cold bytes={} tokens={} ns={} mb_s={:.1}",
                text.len(),
                ids.len(),
                elapsed_ns,
                (text.len() as f64) / (elapsed_ns as f64 / 1e9) / 1e6
            );
            return;
        }
        let _ = tok.encode_parallel(&text);
        let t0 = Instant::now();
        let mut total_tokens = 0usize;
        for _ in 0..opts.bench_iters {
            let ids = tok.encode_parallel(&text);
            total_tokens += ids.len();
            std::hint::black_box(ids);
        }
        let elapsed_ns = t0.elapsed().as_nanos();
        let total_bytes = text.len() * opts.bench_iters;
        let mb_s = (total_bytes as f64) / (elapsed_ns as f64 / 1e9) / 1e6;
        println!(
            "bytes={} tokens={} iters={} ns={} mb_s={:.1}",
            total_bytes, total_tokens, opts.bench_iters, elapsed_ns, mb_s
        );
        return;
    }
    if opts.pretokenize {
        let spans = pretokenize_spans(tok.scheme, &text, 0, text.len());
        let pieces: Vec<&str> = spans.iter().map(|sp| &text[sp.start..sp.end]).collect();
        println!("{}", serde_json::to_string(&pieces).unwrap());
        return;
    }
    if opts.decode {
        let ids: Vec<u32> = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("bigatoken: invalid JSON input: {e}");
                process::exit(1);
            }
        };
        match tok.decode(&ids) {
            Ok(out) => {
                let _ = io::stdout().write_all(out.as_bytes());
            }
            Err(e) => {
                eprintln!("bigatoken: {e}");
                process::exit(2);
            }
        }
        return;
    }
    if opts.count {
        println!("{}", tok.count(&text));
        return;
    }
    if opts.batch {
        let lines: Vec<&str> = text.split('\n').collect();
        let batch_ids = tok.encode_batch(&lines);
        println!("{}", serde_json::to_string(&batch_ids).unwrap());
        tok.clear_cache();
        return;
    }
    let ids = tok.encode_parallel(&text);
    if opts.json {
        println!("{}", serde_json::to_string(&ids).unwrap());
        return;
    }
    println!(
        "vocab={} tokens={} cache_entries={} cache_gens={}",
        tok.vocab_size(),
        ids.len(),
        tok.cache_entries(),
        tok.cache_generations()
    );
    println!("{:?}", ids);
}
