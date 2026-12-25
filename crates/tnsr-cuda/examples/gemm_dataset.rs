//! CPU-only dataset exporter for benches/gemm-discovery.sh.
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, io::Write, path::Path, process::Command};

const HEADER: &str = "case,rank,incumbent,tile_m,tile_n,tile_k,warps_m,warps_n,stages,async_a,async_b,stride_a,stride_b,xor_a,xor_b,column_a,column_b,shared_per_block,peak_words,global_bytes,shared_bytes";
type Plan = BTreeMap<(String, usize), (bool, Value)>;

// The discovery runner emits unquoted identifiers, integers and booleans only.
fn plan(csv: &str) -> Result<Plan> {
    let mut lines = csv.lines();
    ensure!(lines.next() == Some(HEADER), "unknown plan format");
    let mut plan = Plan::new();
    let mut counts = BTreeMap::<_, (usize, usize, usize)>::new();
    for line in lines {
        let fields: Vec<_> = line.split(',').collect();
        ensure!(
            fields.len() == HEADER.split(',').count() && !fields[0].is_empty(),
            "invalid plan row"
        );
        let case = fields[0];
        let rank = fields[1].parse::<usize>()?;
        let baseline = fields[2].parse::<bool>()?;
        let mut features = json!({});
        for (key, v) in HEADER.split(',').zip(fields).skip(3) {
            features[key] = match key {
                "async_a" | "async_b" | "column_a" | "column_b" => json!(v.parse::<bool>()?),
                _ => json!(v.parse::<u64>()?),
            };
        }
        let (count, max_rank, incumbents) = counts.entry(case).or_default();
        *count += 1;
        *max_rank = (*max_rank).max(rank);
        *incumbents += usize::from(baseline);
        ensure!(
            rank > 0
                && plan
                    .insert((case.to_owned(), rank), (baseline, features))
                    .is_none(),
            "duplicate or invalid rank for {case}"
        );
    }
    ensure!(
        !plan.is_empty() && counts.values().all(|(n, m, b)| n == m && *b == 1),
        "need contiguous ranks and one incumbent per case"
    );
    Ok(plan)
}

#[derive(Deserialize)]
struct Report {
    device: String,
    target: String,
    input_dtype: String,
    output_dtype: String,
    rounds: usize,
    launches_per_graph: usize,
    verified: usize,
    candidates: Vec<Trial>,
}
#[derive(Deserialize)]
struct Trial {
    case: String,
    rank: usize,
    name: String,
    incumbent: bool,
    shape: [usize; 3],
    split: usize,
    transpose_lhs: bool,
    transpose_rhs: bool,
    timing: Value,
    #[serde(default)]
    compiled: Value,
    #[serde(flatten)]
    estimates: Value,
}
fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) * 0.5
}

fn samples(t: &Trial, rounds: usize) -> Result<Option<Vec<f64>>> {
    match t.timing["status"].as_str() {
        Some("verified") => {
            let v: Vec<f64> = serde_json::from_value(t.timing["samples_us"].clone())?;
            ensure!(
                v.len() == rounds && v.iter().all(|x| x.is_finite() && *x > 0.),
                "invalid rounds for {}",
                t.name
            );
            Ok(Some(v))
        }
        Some("compile_rejected" | "output_mismatch" | "no_incumbent") => Ok(None),
        _ => anyhow::bail!("unknown timing status for {}", t.name),
    }
}

fn dataset(mut plan: Plan, r: Report, source: Value) -> Result<Vec<u8>> {
    ensure!(
        r.rounds > 0
            && r.launches_per_graph > 0
            && r.input_dtype == "bf16"
            && r.output_dtype == "bf16"
            && r.candidates.len() == plan.len(),
        "incomplete or incompatible sweep"
    );
    let mut baselines = BTreeMap::new();
    for t in r.candidates.iter().filter(|t| t.incumbent) {
        baselines.insert(&t.case, (t, samples(t, r.rounds)?));
    }
    let mut out = vec![];
    let mut verified = 0;
    for t in &r.candidates {
        let (incumbent, mut features) = plan
            .remove(&(t.case.clone(), t.rank))
            .context("unexpected or duplicate trial")?;
        ensure!(
            incumbent == t.incumbent && t.name == format!("{}-{:02}", t.case, t.rank),
            "trial identity mismatch"
        );
        for key in [
            "shared_per_block",
            "peak_words",
            "global_bytes",
            "shared_bytes",
        ] {
            ensure!(
                features[key] == t.estimates[key],
                "{} changed for {}",
                key,
                t.name
            );
        }
        let (b, base) = baselines.get(&t.case).context("missing incumbent")?;
        let [m, k, n] = t.shape;
        ensure!(
            !t.shape.contains(&0)
                && t.split > 0
                && k.is_multiple_of(t.split)
                && t.shape == b.shape
                && t.split == b.split
                && t.transpose_lhs == b.transpose_lhs
                && t.transpose_rhs == b.transpose_rhs,
            "invalid or inconsistent shape"
        );
        for (key, value) in [("m", m), ("k", k), ("n", n), ("split", t.split)] {
            features[key] = json!(value);
        }
        features["transpose_lhs"] = json!(t.transpose_lhs);
        features["transpose_rhs"] = json!(t.transpose_rhs);
        let label = if let Some(mut times) = samples(t, r.rounds)? {
            verified += 1;
            let base = base
                .as_ref()
                .context("verified trial without valid incumbent")?;
            let mut paired: Vec<_> = base.iter().zip(&times).map(|(b, t)| b / t).collect();
            let speed = median(&mut paired);
            let latency = median(&mut times);
            ensure!(
                speed.is_finite() && speed > 0. && latency.is_finite(),
                "invalid timing ratios"
            );
            json!({"paired_speedup":speed,"median_us":latency,"p10_us":times[r.rounds/10],"p90_us":times[9*r.rounds/10]})
        } else {
            Value::Null
        };
        let row = json!({"schema":"tnsr.gemm.bf16.v1","source":source,"device":r.device,"target":r.target,"rounds":r.rounds,"launches_per_graph":r.launches_per_graph,
 "case":t.case,"trial":t.name,"incumbent":incumbent,"features":features,"label":label,
 "diagnostics":{"compiled":t.compiled,"timing":t.timing}});
        serde_json::to_writer(&mut out, &row)?;
        out.push(b'\n');
    }
    ensure!(verified == r.verified, "verified count mismatch");
    Ok(out)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().collect();
    ensure!(
        args.len() == 3,
        "usage: gemm_dataset PREPARED_DIR (--check-plan | NEW.jsonl)"
    );
    let dir = Path::new(&args[1]);
    ensure!(
        Command::new("sha256sum")
            .args(["--check", "checksums"])
            .current_dir(dir)
            .status()?
            .success(),
        "benchmark checksum mismatch"
    );
    let read = |file: &str| fs::read_to_string(dir.join(file));
    let p = plan(&read("plan.csv")?)?;
    println!(
        "{} candidates, {} workloads",
        p.len(),
        p.values().filter(|v| v.0).count()
    );
    if args[2] == "--check-plan" {
        return Ok(());
    }
    let r: Report = serde_json::from_str(&read("results/report.json")?)?;
    let device = read("device.csv")?;
    let devices: Vec<_> = device
        .lines()
        .skip(1)
        .map(|line| line.split(',').map(str::trim).collect::<Vec<_>>())
        .filter(|v| v.first() == Some(&r.device.as_str()))
        .collect();
    ensure!(
        devices.len() == 1 && devices[0].len() == 6,
        "need one matching device"
    );
    let source = json!({"revision":read("revision")?.trim(),"dirty":!read("worktree")?.is_empty(),"driver":devices[0][2],"device_uuid":devices[0][1],"checksums":read("checksums")?});
    let bytes = dataset(p, r, source)?;
    fs::File::create_new(&args[2])?.write_all(&bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (Plan, Value) {
        let mut csv = HEADER.to_owned();
        let mut trials = vec![];
        for rank in 1..=3 {
            let incumbent = rank == 2;
            csv.push_str(&format!("\nmm,{rank},{incumbent},64,64,32,2,2,1,false,false,32,64,0,0,false,false,24576,48,51904512,157286400"));
            let timing = match rank {
                1 => json!({"status":"verified","samples_us":[2.,20.,80.,4.]}),
                2 => json!({"status":"verified","samples_us":[4.,40.,80.,16.]}),
                _ => json!({"status":"output_mismatch"}),
            };
            trials.push(json!({"case":"mm","rank":rank,"incumbent":incumbent,"name":format!("mm-{rank:02}"),"shape":[1,8,2],"split":1,"transpose_lhs":false,"transpose_rhs":true,"shared_per_block":24576,"peak_words":48,"global_bytes":51904512,"shared_bytes":157286400,"timing":timing}));
        }
        (
            plan(&csv).unwrap(),
            json!({"candidates":trials,"device":"gpu","target":"sm","input_dtype":"bf16","output_dtype":"bf16","rounds":4,"launches_per_graph":8,"verified":2}),
        )
    }
    #[test]
    fn pair_before_sorting_and_keep_failures_unlabelled() {
        let (p, r) = fixture();
        let bytes = dataset(p, serde_json::from_value(r).unwrap(), Value::Null).unwrap();
        let rows: Vec<Value> = serde_json::Deserializer::from_slice(&bytes)
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(rows[0]["label"]["paired_speedup"], 2.);
        assert_eq!(rows[1]["label"]["paired_speedup"], 1.);
        assert!(rows[2]["label"].is_null());
        assert!(rows[0]["features"].get("rank").is_none());
        assert_eq!(rows[0]["features"]["tile_m"], 64);
    }
    #[test]
    fn reject_drift_partial_duplicate_or_bad_rounds() {
        for mutation in 0..5 {
            let (p, mut r) = fixture();
            let t = &mut r["candidates"];
            match mutation {
                0 => {
                    t[0]["peak_words"] = json!(47);
                }
                1 => {
                    t.as_array_mut().unwrap().pop();
                }
                2 => t[2] = t[1].clone(),
                3 => t[0]["timing"]["samples_us"][1] = json!(0.),
                _ => t[1]["timing"]["samples_us"] = json!([1.]),
            }
            assert!(dataset(p, serde_json::from_value(r).unwrap(), Value::Null).is_err());
        }
    }
}
