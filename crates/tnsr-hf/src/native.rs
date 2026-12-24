//! Translate the Rust agent v1 byte-pair vocabulary to a fast HF tokenizer.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use tokenizers::{
    Tokenizer,
    models::bpe::{BPE, Vocab},
    pre_tokenizers::byte_level::ByteLevel,
};

const CONTROLS: [&str; 12] = [
    "pad",
    "bos",
    "eos",
    "repo",
    "file",
    "fim_prefix",
    "fim_suffix",
    "fim_middle",
    "user",
    "assistant",
    "tool_call",
    "tool_result",
];
const BASE: usize = 256 + CONTROLS.len();

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Native {
    version: usize,
    vocab_size: usize,
    special: BTreeMap<String, usize>,
    merges: Vec<[usize; 2]>,
}

// ByteLevel preserves printable Latin-1 and remaps the other bytes to
// consecutive code points starting at U+0100. The IDs remain byte values.
fn alphabet() -> Result<Vec<String>> {
    let mut next = 256;
    (0..=255u8)
        .map(|byte| {
            let ch = match byte {
                b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff => char::from(byte),
                _ => {
                    let ch = char::from_u32(next).context("invalid byte alphabet")?;
                    next += 1;
                    ch
                }
            };
            Ok(ch.to_string())
        })
        .collect()
}

pub(super) fn convert(bytes: &[u8]) -> Result<(Vec<u8>, Value)> {
    let native: Native = serde_json::from_slice(bytes).context("read native tokenizer")?;
    ensure!(
        native.version == 1
            && native.vocab_size <= 16384
            && native.vocab_size == BASE + native.merges.len()
            && native.special.len() == CONTROLS.len(),
        "incompatible Rust agent vocabulary"
    );
    let mut pieces = alphabet()?;
    for name in CONTROLS {
        ensure!(
            native.special.get(name) == Some(&pieces.len()),
            "incorrect control ID for {name}"
        );
        // Controls are explicit IDs in the native format. Do not intercept
        // literal control spellings inside user text during BPE.
        pieces.push(format!("<|tnsr_{name}|>"));
    }
    let mut merges = Vec::with_capacity(native.merges.len());
    for [left, right] in native.merges {
        let piece = |i: usize| -> Result<&String> {
            ensure!(!(256..BASE).contains(&i), "control ID in native merge");
            pieces
                .get(i)
                .with_context(|| format!("invalid BPE dependency {i}"))
        };
        let (a, b) = (piece(left)?, piece(right)?);
        let combined = format!("{a}{b}");
        ensure!(combined.chars().count() <= 4096, "oversized BPE piece");
        merges.push((a.clone(), b.clone()));
        pieces.push(combined);
    }
    let mut vocab = Vocab::default();
    for (id, piece) in pieces.into_iter().enumerate() {
        ensure!(
            vocab.insert(piece, u32::try_from(id)?).is_none(),
            "ambiguous BPE piece at ID {id}"
        );
    }
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .build()
        .map_err(|e| anyhow::anyhow!("construct byte BPE: {e}"))?;
    let level = ByteLevel::new(false, false, false);
    let mut tokenizer = Tokenizer::new(bpe);
    tokenizer
        .with_pre_tokenizer(Some(level))
        .with_decoder(Some(level));
    let config = json!({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "pad_token": "<|tnsr_pad|>", "bos_token": "<|tnsr_bos|>", "eos_token": "<|tnsr_eos|>",
        "additional_special_tokens": CONTROLS[3..].iter().map(|s| format!("<|tnsr_{s}|>")).collect::<Vec<_>>(),
        "split_special_tokens": true, "clean_up_tokenization_spaces": false,
        "add_bos_token": false, "add_eos_token": false,
    });
    Ok((serde_json::to_vec(&tokenizer)?, config))
}

#[cfg(test)]
mod tests {
    use super::*;
    const FIXTURE: &[u8] =
        include_bytes!("../../../integrations/rust_agent/fixtures/tokenizer.json");

    #[test]
    fn byte_ids_whitespace_merges_and_explicit_controls() -> Result<()> {
        let mut native: Value = serde_json::from_slice(FIXTURE)?;
        native["merges"] = json!([[102, 110], [32, 268], [32, 32], [270, 270], [10, 271]]);
        native["vocab_size"] = json!(273);
        let (bytes, config) = convert(&serde_json::to_vec(&native)?)?;
        let tok = Tokenizer::from_bytes(bytes).unwrap();
        assert_eq!(tok.get_vocab_size(true), 273);
        assert_eq!(
            tok.token_to_id(config["eos_token"].as_str().unwrap()),
            Some(258)
        );
        assert_eq!(
            tok.token_to_id(config["bos_token"].as_str().unwrap()),
            Some(257)
        );
        assert!(config.get("chat_template").is_none());
        let text = "fn fn\n    🦀\0λ";
        let ids = tok.encode(text, true).unwrap();
        assert_eq!(
            ids.get_ids(),
            &[268, 269, 272, 240, 159, 166, 128, 0, 206, 187]
        );
        assert_eq!(tok.decode(ids.get_ids(), false).unwrap(), text);
        let literal = "<|tnsr_bos|>";
        assert_eq!(
            tok.encode(literal, false).unwrap().get_ids(),
            literal.bytes().map(u32::from).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_pair_ranks_and_control_ids() -> Result<()> {
        let mut native: Value = serde_json::from_slice(FIXTURE)?;
        for merges in [
            json!([[268, 3]]),
            json!([[1, 257]]),
            json!([[1, 2], [1, 2]]),
            json!([[1, 2], [2, 3], [268, 3], [1, 269]]),
        ] {
            native["vocab_size"] = json!(BASE + merges.as_array().unwrap().len());
            native["merges"] = merges;
            assert!(convert(&serde_json::to_vec(&native)?).is_err());
        }
        let mut native: Value = serde_json::from_slice(FIXTURE)?;
        native["special"]["repo"] = json!(2);
        assert!(convert(&serde_json::to_vec(&native)?).is_err());
        Ok(())
    }
}
