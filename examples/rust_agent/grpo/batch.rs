use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};
use tnsr::tensor::IndexInputs;

#[derive(Deserialize)]
pub(super) struct Candidate {
    pub response_ids: Vec<u32>,
    reward: f32,
    old_logprobs: Vec<f32>,
    ref_logprobs: Option<Vec<f32>>,
    #[serde(skip)]
    advantage: f32,
}

#[derive(Deserialize)]
pub(super) struct Group {
    version: u32,
    id: String,
    prompt_ids: Vec<u32>,
    temperature: f32,
    pub candidates: Vec<Candidate>,
}

pub(super) struct Batch {
    pub groups: Vec<Group>,
    pub tied: usize,
    pub width: usize,
}

type Inputs = (HashMap<String, Vec<f32>>, IndexInputs);

impl Group {
    pub(super) fn prepare(&mut self, sequence: usize, vocab: usize, beta: f32) -> Result<bool> {
        let valid = |ids: &[u32]| !ids.is_empty() && ids.iter().all(|&i| (i as usize) < vocab);
        ensure!(
            self.version == 1
                && !self.id.is_empty()
                && self.temperature > 0.
                && self.temperature.is_finite()
                && self.temperature.recip().is_finite()
                && valid(&self.prompt_ids)
                && self.candidates.len() >= 2,
            "invalid group"
        );
        for c in &self.candidates {
            let n = c.response_ids.len();
            let ok =
                |logs: &[f32]| logs.len() == n && logs.iter().all(|&v| v <= 0. && v.is_finite());
            ensure!(
                valid(&c.response_ids)
                    && self.prompt_ids.len() + n <= sequence
                    && c.reward.is_finite()
                    && ok(&c.old_logprobs)
                    && c.ref_logprobs.as_deref().map_or(beta == 0., ok),
                "invalid actions, reward, context or log probabilities in {}",
                self.id
            );
        }
        let count = self.candidates.len() as f64;
        let mean = self
            .candidates
            .iter()
            .map(|c| f64::from(c.reward))
            .sum::<f64>()
            / count;
        let variance = self
            .candidates
            .iter()
            .map(|c| (f64::from(c.reward) - mean).powi(2))
            .sum::<f64>()
            / count;
        if variance == 0. {
            return Ok(false);
        }
        for c in &mut self.candidates {
            c.advantage = ((f64::from(c.reward) - mean) / variance.sqrt()) as f32;
        }
        Ok(true)
    }

    fn inputs(&self, c: &Candidate, width: usize, groups: usize, beta: f32) -> Inputs {
        let n = c.response_ids.len();
        // Logits at the final prompt position predict the first action.
        let start = self.prompt_ids.len() - 1;
        let active = start..start + n;
        let mut sequence = self.prompt_ids.clone();
        sequence.extend_from_slice(&c.response_ids);
        sequence.resize(width + 1, 0);
        let indices = HashMap::from([
            ("tokens".into(), sequence[..width].to_vec()),
            ("targets".into(), sequence[1..].to_vec()),
        ]);
        let padded = |v: &[f32]| {
            let mut data = vec![0.; width];
            data[active.clone()].copy_from_slice(v);
            data
        };
        // Equal group weight, equal completion weight within group, then token mean.
        let mut weights = vec![0.; width];
        weights[active.clone()].fill(1. / (groups * self.candidates.len() * n) as f32);
        let mut feeds = HashMap::from([
            ("inv_temperature".into(), vec![self.temperature.recip()]),
            ("weight".into(), weights),
            ("advantage".into(), vec![c.advantage; width]),
            ("old".into(), padded(&c.old_logprobs)),
        ]);
        if beta > 0.
            && let Some(refs) = &c.ref_logprobs
        {
            feeds.insert("reference".into(), padded(refs));
        }
        (feeds, indices)
    }
}

impl Batch {
    pub fn read(path: &Path, sequence: usize, vocab: usize, beta: f32) -> Result<Self> {
        let mut ids = HashSet::new();
        let mut groups = Vec::new();
        let mut width = 0;
        let mut tied = 0;
        for (i, line) in BufReader::new(File::open(path)?).lines().enumerate() {
            let mut group: Group = serde_json::from_str(&line?)
                .with_context(|| format!("bad group on line {}", i + 1))?;
            ensure!(ids.insert(group.id.clone()), "duplicate group ID");
            if group.prepare(sequence, vocab, beta)? {
                for c in &group.candidates {
                    width = width.max(group.prompt_ids.len() + c.response_ids.len() - 1);
                }
                groups.push(group);
            } else {
                tied += 1;
            }
        }
        ensure!(!ids.is_empty(), "empty batch");
        Ok(Self {
            groups,
            tied,
            width,
        })
    }
    pub fn padding(&self, width: usize) -> usize {
        self.groups
            .iter()
            .flat_map(|g| {
                g.candidates
                    .iter()
                    .map(move |c| width + 1 - g.prompt_ids.len() - c.response_ids.len())
            })
            .sum()
    }
    pub fn rows(&self, width: usize, beta: f32) -> impl Iterator<Item = Inputs> {
        self.groups.iter().flat_map(move |g| {
            g.candidates
                .iter()
                .map(move |c| g.inputs(c, width, self.groups.len(), beta))
        })
    }
}
