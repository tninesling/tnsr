use anyhow::{Context, Result, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::{
    collections::HashMap,
    fs,
    hash::{DefaultHasher, Hasher},
    path::Path,
};

pub const LEN: usize = 256;
pub const VOCAB: usize = 260;
const PREFIX: u16 = 256;
const SUFFIX: u16 = 257;
const MIDDLE: u16 = 258;
pub const END: u16 = 259;

pub fn prompt(left: &[u8], right: &[u8]) -> Vec<u16> {
    let mut ids = vec![PREFIX];
    ids.extend(left.iter().copied().map(u16::from));
    ids.push(SUFFIX);
    ids.extend(right.iter().copied().map(u16::from));
    ids.push(MIDDLE);
    ids
}

pub struct Corpus(Vec<u8>);
impl Corpus {
    pub fn read(path: &Path) -> Result<Self> {
        let data = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        ensure!(
            data.split(|&b| b == 0).any(|f| f.len() >= LEN),
            "no source file fits a window"
        );
        Ok(Self(data))
    }

    pub fn fingerprint(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        hasher.write(&self.0);
        hasher.finish()
    }

    // Deterministic per-update sampling lets a checkpoint reproduce the next
    // batch without serializing an implementation-specific generator state.
    pub fn batch(
        &self,
        batch: usize,
        step: u64,
        validation: bool,
    ) -> Result<HashMap<String, Vec<f32>>> {
        let mut rng = StdRng::seed_from_u64(step ^ 0xdec0_de42);
        let mut tokens = Vec::with_capacity(batch * LEN);
        let mut targets = Vec::with_capacity(batch * LEN);
        let mut weights = Vec::with_capacity(batch * LEN);
        for _ in 0..batch {
            let window = (0..1000)
                .find_map(|_| {
                    let start = rng.random_range(0..=self.0.len() - LEN);
                    let bytes = &self.0[start..start + LEN];
                    (!bytes.contains(&0)).then_some(bytes)
                })
                .context("cannot sample a complete source window")?;
            let context = if rng.random_bool(0.8) {
                rng.random_range(144..=188)
            } else {
                rng.random_range(32..144)
            };
            let mut left = rng.random_range(8..=context - 8);
            let mut missing = if rng.random_bool(0.5) {
                rng.random_range(1..=12)
            } else {
                rng.random_range(13..=64)
            };
            // Include whole identifiers as well as arbitrary byte spans.
            if rng.random_bool(0.35) {
                let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
                if let Some(begin) =
                    (left..context - 4).find(|&i| word(window[i]) && !word(window[i - 1]))
                {
                    let length = window[begin..].iter().take_while(|&&b| word(b)).count();
                    if length <= 64 {
                        left = begin;
                        missing = length;
                    }
                }
            }
            let mut ids = prompt(&window[..left], &window[left + missing..context + missing]);
            let first = ids.len() - 1;
            ids.extend(window[left..left + missing].iter().copied().map(u16::from));
            let last = ids.len() - 1;
            ids.push(END);
            ids.resize(LEN + 1, 0);
            tokens.extend(ids[..LEN].iter().copied().map(f32::from));
            targets.extend(ids[1..].iter().copied().map(f32::from));
            // Learn ordinary Rust continuations as an auxiliary task. Score
            // only the missing bytes and terminator during validation.
            weights.extend((0..LEN).map(|i| {
                if (first..=last).contains(&i) {
                    1.0
                } else if !validation && i < first && ids[i + 1] < 256 {
                    0.25
                } else {
                    0.0
                }
            }));
        }
        Ok(HashMap::from([
            ("tokens".into(), tokens),
            ("targets".into(), targets),
            ("weights".into(), weights),
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn held_out_targets_reconstruct_one_file_and_stop() -> Result<()> {
        let corpus = Corpus(
            (0..2)
                .flat_map(|_| (1..=128).chain(1..=128).chain([0]))
                .collect(),
        );
        let feeds = corpus.batch(8, 42, true)?;
        assert_eq!(feeds, corpus.batch(8, 42, true)?);
        for i in 0..8 {
            let r = i * LEN..(i + 1) * LEN;
            let x = &feeds["tokens"][r.clone()];
            let y = &feeds["targets"][r.clone()];
            let mask = &feeds["weights"][r];
            let pos = |id| x.iter().position(|&v| v == f32::from(id)).unwrap();
            let (s, m, e) = (pos(SUFFIX), pos(MIDDLE), pos(END));
            assert_eq!(&x[1..], &y[..LEN - 1]);
            let rebuilt = [&x[1..s], &x[m + 1..e], &x[s + 1..m]].concat();
            assert!(
                rebuilt
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| v == (i % 128 + 1) as f32)
            );
            assert!(
                mask.iter()
                    .enumerate()
                    .all(|(i, &v)| v == f32::from((m..e).contains(&i)))
            );
        }
        Ok(())
    }
}
