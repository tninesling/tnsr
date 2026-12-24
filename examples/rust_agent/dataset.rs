use anyhow::{Context, Result, ensure};
use ring::digest::{self, SHA256};
use serde::Deserialize;
use std::{
    collections::HashSet,
    fs::{self, File},
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
};

pub(super) const PAD: u32 = 256;
const BOS: u32 = 257;
const EOS: u32 = 258;
const BASE: usize = 268;

fn hex(hash: digest::Digest) -> String {
    hash.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}

pub fn split_hash() -> String {
    hex(digest::digest(
        &SHA256,
        include_bytes!("../../integrations/rust_agent/router-split.json"),
    ))
}

pub fn sha256(path: &Path) -> Result<String> {
    let mut reader = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut buf = [0; 65536];
    let mut hash = digest::Context::new(&SHA256);
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(hex(hash.finish()))
}

#[derive(Deserialize)]
struct Tokenizer {
    version: u32,
    vocab_size: usize,
    special: serde_json::Value,
    merges: Vec<[usize; 2]>,
}

pub fn check_tokenizer(path: &Path, expected: &str, vocab: usize) -> Result<()> {
    ensure!(sha256(path)? == expected, "tokenizer digest mismatch");
    let codec: Tokenizer = serde_json::from_slice(&fs::read(path)?)?;
    let reference: Tokenizer = serde_json::from_str(include_str!(
        "../../integrations/rust_agent/fixtures/tokenizer.json"
    ))?;
    ensure!(
        codec.version == 1
            && codec.special == reference.special
            && (BASE..=16384).contains(&vocab)
            && codec.vocab_size == vocab
            && codec.merges.len() + BASE == vocab,
        "incompatible vocabulary"
    );
    let mut sizes = vec![1usize; 256];
    sizes.resize(BASE, 0);
    let mut seen = HashSet::new();
    for [a, b] in codec.merges {
        let size = |i: usize| {
            sizes
                .get(i)
                .copied()
                .filter(|&x| x != 0)
                .context("invalid BPE component")
        };
        let len = size(a)? + size(b)?;
        ensure!(len <= 4096 && seen.insert((a, b)), "invalid BPE merge");
        sizes.push(len);
    }
    Ok(())
}

#[derive(Deserialize)]
pub struct Dataset {
    version: u32,
    pub sequence: usize,
    pub vocab_size: usize,
    pub tokenizer_sha256: String,
    split_sha256: String,
    provenance_sha256: Option<String>,
    shards: Vec<Shard>,
    #[serde(skip)]
    root: PathBuf,
    #[cfg(feature = "cuda")]
    #[serde(skip)]
    pub digest: String,
}

#[derive(Deserialize)]
struct Shard {
    split: String,
    file: String,
    sha256: String,
    valid_tokens: u64,
    rows: usize,
}

#[derive(Deserialize)]
pub struct Row {
    version: u32,
    id: String,
    tokens: Vec<u32>,
    loss_mask: Vec<u8>,
    starts: Vec<usize>,
}

impl Dataset {
    pub fn open(root: &Path) -> Result<Self> {
        let manifest = fs::read(root.join("dataset.json"))?;
        let mut data: Self = serde_json::from_slice(&manifest)?;
        ensure!(
            data.version == 1
                && data.split_sha256 == split_hash()
                && (2..=8192).contains(&data.sequence),
            "incompatible dataset or split"
        );
        check_tokenizer(
            &root.join("tokenizer.json"),
            &data.tokenizer_sha256,
            data.vocab_size,
        )?;
        if let Some(hash) = &data.provenance_sha256 {
            ensure!(
                sha256(&root.join("provenance.jsonl"))? == *hash,
                "provenance digest mismatch"
            );
        }
        data.root = root.to_owned();
        #[cfg(feature = "cuda")]
        {
            data.digest = hex(digest::digest(&SHA256, &manifest));
        }
        let mut ids = HashSet::new();
        for shard in &data.shards {
            ensure!(
                matches!(shard.split.as_str(), "train" | "validation")
                    && Path::new(&shard.file).file_name() == Some(shard.file.as_ref()),
                "bad shard"
            );
            let path = root.join(&shard.file);
            ensure!(
                sha256(&path)? == shard.sha256,
                "shard digest mismatch for {}",
                shard.file
            );
            let mut count = 0;
            let mut valid = 0;
            for row in data.read(shard) {
                let row = row.with_context(|| format!("{} row {}", shard.file, count + 1))?;
                valid += row.targets();
                count += 1;
                ensure!(ids.insert(row.id), "duplicate row");
            }
            ensure!(
                count == shard.rows && valid == shard.valid_tokens,
                "shard counts disagree for {}",
                shard.file
            );
        }
        ensure!(data.rows("train") > 0, "empty training split");
        Ok(data)
    }

    fn read(&self, shard: &Shard) -> impl Iterator<Item = Result<Row>> {
        std::iter::once_with(|| File::open(self.root.join(&shard.file)))
            .flat_map(|file| match file {
                Ok(f) => itertools::Either::Left(BufReader::new(f).lines()),
                Err(e) => itertools::Either::Right(std::iter::once(Err(e))),
            })
            .map(|line| {
                let row: Row = serde_json::from_str(&line?)?;
                row.validate(self.sequence, self.vocab_size)?;
                Ok(row)
            })
    }

    pub fn rows(&self, split: &str) -> usize {
        self.shards
            .iter()
            .filter(|s| s.split == split)
            .map(|s| s.rows)
            .sum()
    }

    pub fn train_targets(&self) -> u64 {
        self.shards
            .iter()
            .filter(|s| s.split == "train")
            .map(|s| s.valid_tokens)
            .sum()
    }

    #[cfg(feature = "cuda")]
    pub fn iter<'a>(&'a self, split: &'a str) -> impl Iterator<Item = Result<Row>> + 'a {
        self.shards
            .iter()
            .filter(move |s| s.split == split)
            .flat_map(|s| self.read(s))
    }
}

impl Row {
    fn validate(&self, sequence: usize, vocab: usize) -> Result<()> {
        let ids = &self.tokens;
        ensure!(
            self.version == 1
                && !self.id.is_empty()
                && ids.len() == sequence + 1
                && self.loss_mask.len() == sequence
                && ids.iter().all(|&v| (v as usize) < vocab),
            "invalid identity, shape or token"
        );
        let positions = |id| {
            ids.iter()
                .enumerate()
                .filter_map(move |(i, &v)| (v == id).then_some(i))
        };
        let end = positions(PAD).next().unwrap_or(ids.len());
        ensure!(
            self.starts.first() == Some(&0)
                && positions(BOS).eq(self.starts.iter().copied())
                && ids[end..].iter().all(|&v| v == PAD)
                && positions(EOS).map(|i| i + 1).eq(self
                    .starts
                    .iter()
                    .skip(1)
                    .copied()
                    .chain([end])),
            "invalid framing"
        );
        ensure!(
            self.loss_mask
                .iter()
                .zip(&ids[1..])
                .all(|(&m, &t)| m == 0 || (m == 1 && t != BOS && t != PAD)),
            "invalid supervision"
        );
        for range in self.ranges() {
            ensure!(self.loss_mask[range].contains(&1), "empty segment");
        }
        Ok(())
    }

    fn ranges(&self) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        self.starts
            .iter()
            .copied()
            .zip(
                self.tokens
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &v)| (v == EOS).then_some(i)),
            )
            .map(|(a, b)| a..b)
    }

    /// Independent sequence lengths in the same order as segments(). The last
    /// position in each segment predicts EOS, including for masked prompts.
    #[cfg(any(feature = "cuda", test))]
    pub fn segment_lengths(&self) -> impl Iterator<Item = usize> + '_ {
        self.ranges().map(|r| r.len())
    }

    #[cfg(feature = "cuda")]
    pub fn padding(&self) -> u64 {
        self.segment_lengths()
            .map(|n| (self.loss_mask.len() - n) as u64)
            .sum()
    }

    pub fn targets(&self) -> u64 {
        self.loss_mask.iter().map(|&x| u64::from(x)).sum()
    }

    #[cfg(any(feature = "cuda", test))]
    pub fn segments(
        &self,
        total: u64,
    ) -> impl Iterator<Item = (Vec<u32>, Vec<u32>, Vec<f32>)> + '_ {
        self.ranges().map(move |r| {
            let s = self.loss_mask.len();
            let mut tokens = vec![PAD; s];
            let mut targets = vec![PAD; s];
            let mut weights = vec![0.; s];
            for (i, j) in r.enumerate() {
                tokens[i] = self.tokens[j];
                targets[i] = self.tokens[j + 1];
                weights[i] = f32::from(self.loss_mask[j]) / total as f32;
            }
            (tokens, targets, weights)
        })
    }
}

#[cfg(test)]
#[test]
fn packed_rows_restart_positions_and_mask_targets() -> Result<()> {
    let sample = include_str!("../../integrations/rust_agent/fixtures/rows.jsonl");
    let mut row: Row = serde_json::from_str(sample.lines().nth(1).context("packed fixture")?)?;
    row.validate(8, 269)?;
    let chunks: Vec<_> = row.segments(row.targets()).collect();
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].0[..3], [BOS, 97, PAD]);
    assert_eq!(chunks[1].0[..4], [BOS, 265, 98, PAD]);
    assert_eq!(chunks[1].1[..4], [265, 98, EOS, PAD]);
    assert_eq!(chunks[1].2[..4], [0., 0.25, 0.25, 0.]);
    row.loss_mask[2] = 1;
    assert!(row.validate(8, 269).is_err());
    Ok(())
}

#[cfg(test)]
#[test]
fn bucketed_packed_segments_preserve_masked_prompts_and_eos() -> Result<()> {
    let sample = include_str!("../../integrations/rust_agent/fixtures/rows.jsonl");
    let rows: Vec<Row> = sample
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let total = rows.iter().map(Row::targets).sum();
    let lengths: Vec<_> = rows.iter().flat_map(Row::segment_lengths).collect();
    assert_eq!(lengths, [4, 2, 3]);
    let buckets = tnsr_training::SequenceBuckets::new(&[2, 4, 8])?;
    let plan = buckets.plan(&lengths, 1)?;
    let segments: Vec<_> = rows.iter().flat_map(|r| r.segments(total)).collect();
    let mut active = 0;
    for batch in plan {
        for i in batch.segments {
            let (tokens, targets, weights) = &segments[i];
            let width = batch.sequence;
            assert_eq!(tokens[0], BOS);
            assert_eq!(targets[lengths[i] - 1], EOS);
            assert!(tokens[width..].iter().all(|&t| t == PAD));
            assert!(targets[width..].iter().all(|&t| t == PAD));
            assert!(weights[width..].iter().all(|&w| w == 0.));
            active += weights[..width].iter().filter(|&&w| w > 0.).count();
        }
    }
    assert_eq!(u64::try_from(active)?, total);
    assert_eq!(segments[2].2[..4], [0., 0.125, 0.125, 0.]);
    Ok(())
}
