use std::fmt;

pub const NO_MERGE: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PretokenizerType {
    Gpt2 = 0,
    Gpt4 = 1,
    Qwen2 = 2,
    Qwen35 = 3,
    Olmo3 = 4,
    DeepSeekV3 = 5,
    O200k = 6,
    Nemotron = 7,
    NemotronRightAligned = 8,
    Kimi = 9,
    SentencePiece = 10,
}

impl PretokenizerType {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "gpt2" | "r50k" | "p50k" | "modernbert" => Some(Self::Gpt2),
            "gpt4" | "cl100k" | "llama3" | "phi4" => Some(Self::Gpt4),
            "qwen2" | "qwen3" => Some(Self::Qwen2),
            "qwen35" | "qwen3.5" | "qwen3.6" => Some(Self::Qwen35),
            "olmo3" | "olmo2" | "dolma2" => Some(Self::Olmo3),
            "deepseek_v3" | "deepseek" | "deepseek_r1" => Some(Self::DeepSeekV3),
            "o200k" | "gpt4o" | "gpt_oss" | "llama4" | "glm4" | "glm5" => Some(Self::O200k),
            "nemotron" | "nemotron3" => Some(Self::Nemotron),
            "nemotron_right_aligned" => Some(Self::NemotronRightAligned),
            "kimi" | "kimi_k2" => Some(Self::Kimi),
            "sentencepiece" | "spm" | "llama2" | "mistral" | "gemma" => Some(Self::SentencePiece),
            _ => None,
        }
    }

    pub fn from_split_regex(pattern: &str) -> Option<Self> {
        match pattern {
            r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
            | r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+" => {
                Some(Self::Gpt2)
            }
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
            | r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s+" => {
                Some(Self::Gpt4)
            }
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+" => {
                Some(Self::Qwen2)
            }
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+" => {
                Some(Self::Qwen35)
            }
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+" => {
                Some(Self::Olmo3)
            }
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+" => {
                Some(Self::O200k)
            }
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+" => {
                Some(Self::Nemotron)
            }
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+" => {
                Some(Self::NemotronRightAligned)
            }
            r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+" => {
                Some(Self::Kimi)
            }
            _ => None,
        }
    }

    pub fn from_split_regexes(patterns: &[String]) -> Option<Self> {
        if patterns.len() == 1 {
            return Self::from_split_regex(&patterns[0]);
        }
        if patterns.len() == 3
            && patterns[0] == r"\p{N}{1,3}"
            && patterns[1].len() >= 10
            && patterns[2].len() >= 40
        {
            return Some(Self::DeepSeekV3);
        }
        None
    }

    #[inline(always)]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Gpt2,
            1 => Self::Gpt4,
            2 => Self::Qwen2,
            3 => Self::Qwen35,
            4 => Self::Olmo3,
            5 => Self::DeepSeekV3,
            6 => Self::O200k,
            7 => Self::Nemotron,
            8 => Self::NemotronRightAligned,
            9 => Self::Kimi,
            _ => Self::SentencePiece,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrependScheme {
    Always,
    First,
    Never,
}

#[derive(Clone, Debug)]
pub struct AddedTokenDef {
    pub content: String,
    pub id: u32,
    pub special: bool,
    pub lstrip: bool,
    pub rstrip: bool,
    pub single_word: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Vocab(String),
    Decode(String),
    Config(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Vocab(m) => write!(f, "vocab error: {m}"),
            Error::Decode(m) => write!(f, "decode error: {m}"),
            Error::Config(m) => write!(f, "config error: {m}"),
        }
    }
}

impl std::error::Error for Error {}
