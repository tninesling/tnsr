//! Offline migration only. Embed each example's original schema checks and
//! converter so training and recovery cannot disagree about a valid archive.
#![cfg(not(test))]
#[allow(dead_code)]
#[path = "../coding_agent/main.rs"]
mod coding_agent;
#[allow(dead_code)]
#[path = "../forty_five/mod.rs"]
mod forty_five;
#[cfg(not(feature = "cuda"))]
#[allow(dead_code)]
#[path = "../coding_agent/infill/checkpoint.rs"]
mod infill;
#[allow(dead_code)]
#[path = "../rust_agent/main.rs"]
mod rust_agent;
#[cfg(feature = "cuda")]
use coding_agent as infill;
#[allow(dead_code)]
#[path = "../transformer_training_bench/model.rs"]
mod benchmark;
mod inventory;
use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use inventory::{checked_path, classify, fingerprint};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command as Process,
};
use tnsr_io::{Bundle, Snapshot};

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    Inventory {
        #[arg(long, required = true)]
        root: Vec<PathBuf>,
        #[arg(long)]
        output: PathBuf,
    },
    Convert {
        #[arg(long)]
        from: PathBuf,
        #[arg(long)]
        to: PathBuf,
        #[arg(long)]
        dry_run: bool,
    },
    Verify {
        #[arg(long)]
        source: PathBuf,
        #[arg(long)]
        candidate: PathBuf,
    },
}

fn import(path: &Path) -> Result<(Bundle, Value)> {
    let before = fingerprint(path)?;
    let (family, _) = classify(path)?;
    let bundle = match family {
        "rust-lm" => rust_agent::import_lm(path)?,
        "rust-grpo" => rust_agent::import_grpo(path)?,
        "forty-five" | "forty-five-ppo" => forty_five::ppo::checkpoint::import_ppo(path)?,
        "coding-agent" => coding_agent::import_gpt(path)?,
        "gpt-infill" => infill::import_infill(path)?,
        "transformer-bench" | "named-model" => {
            let (params, config) = tnsr::parameters::NamedParameters::load(path)?;
            let mut model = Snapshot::capture(&params)?;
            if family == "transformer-bench" {
                model.layout.order = benchmark::Model::load(path)?
                    .records
                    .into_iter()
                    .map(|r| r.name)
                    .collect();
            } else {
                ensure!(
                    config.get("format").is_none()
                        && !model.tensors.keys().any(|k| k.starts_with("first.")
                            || k.starts_with("second.")
                            || k.starts_with("q8.")),
                    "unrecognized application or optimizer archive"
                );
                let manifest: Value = tnsr_io::parse_json(&fs::read(path.join("manifest.json"))?)?;
                for record in manifest["tensors"]
                    .as_array()
                    .context("missing tensor records")?
                {
                    model.layout.order.push(
                        record["name"]
                            .as_str()
                            .context("missing tensor name")?
                            .into(),
                    );
                }
            }
            Bundle {
                application: family.into(),
                model,
                config,
                optimizer: None,
                state: None,
            }
        }
        _ => anyhow::bail!("expected a legacy checkpoint"),
    };
    ensure!(before == fingerprint(path)?, "source changed during import");
    Ok((bundle, before))
}

fn compare(a: &Snapshot, b: &Snapshot) -> Result<()> {
    ensure!(
        a.layout == b.layout && a.tensors.len() == b.tensors.len(),
        "different layout"
    );
    for (name, x) in &a.tensors {
        let y = b
            .tensors
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            x.shape() == y.shape() && x.dtype() == y.dtype() && x.data() == y.data(),
            "tensor mismatch {name}"
        );
    }
    Ok(())
}

fn verify_candidate(expected: &Bundle, candidate: &Path) -> Result<tnsr_io::Identity> {
    let (actual, id) = Bundle::open_with_identity(candidate)?;
    ensure!(
        expected.application == actual.application
            && expected.config == actual.config
            && expected.state == actual.state,
        "different checkpoint metadata"
    );
    compare(&expected.model, &actual.model)?;
    match (&expected.optimizer, &actual.optimizer) {
        (Some(a), Some(b)) => compare(a, b)?,
        (None, None) => (),
        _ => anyhow::bail!("optimizer presence differs"),
    }
    Ok(id)
}

fn verify(source: &Path, candidate: &Path) -> Result<()> {
    let source = checked_path(source)?;
    let candidate = checked_path(candidate)?;
    let (expected, fp) = import(&source)?;
    let id = verify_candidate(&expected, &candidate)?;
    ensure!(
        fp == fingerprint(&source)?,
        "source changed during verification"
    );
    println!(
        "{}",
        json!({"source":source,"source_fingerprint":fp,"candidate":candidate,"identity":id,"family":expected.application,"converter":option_env!("TNSR_CONVERTER_REVISION").unwrap_or("development"),"verification":"exact-content","resume_replay":"separate"})
    );
    Ok(())
}

/// Upper estimate without encoding a second copy of the tensors. Include
/// the two copies of tensor names (header and layout), shape JSON, room for
/// two full-width offsets per header record, file hashes and block rounding.
fn projected_size(bundle: &Bundle, block_size: u64) -> Result<(u64, u64)> {
    let mut tensor_bytes = 0u64;
    let mut required = 4096u64;
    let mut add = |len: usize| -> Result<()> {
        required = required
            .checked_add(u64::try_from(len)?)
            .context("projected size overflow")?;
        Ok(())
    };
    add(serde_json::to_vec(&bundle.config)?.len())?;
    add(serde_json::to_vec(&bundle.state)?.len())?;
    for snapshot in std::iter::once(&bundle.model).chain(bundle.optimizer.iter()) {
        add(serde_json::to_vec(&snapshot.layout)?.len())?;
        for (name, tensor) in &snapshot.tensors {
            tensor_bytes = tensor_bytes
                .checked_add(u64::try_from(tensor.data().len())?)
                .context("tensor size overflow")?;
            add(serde_json::to_vec(name)?.len())?;
            add(serde_json::to_vec(tensor.shape())?.len())?;
            add(128)?;
        }
    }
    let estimated = required
        .checked_add(tensor_bytes)
        .and_then(|n| n.checked_add(block_size.checked_mul(8)?))
        .context("required space overflow")?;
    Ok((tensor_bytes, estimated))
}

#[cfg(unix)]
fn filesystem(path: &Path) -> Result<(u64, u64)> {
    let stat = rustix::fs::statvfs(path).context("query destination free space")?;
    Ok((
        stat.f_bavail
            .checked_mul(stat.f_frsize)
            .context("free space overflow")?,
        stat.f_frsize,
    ))
}

#[cfg(not(unix))]
fn filesystem(_: &Path) -> Result<(u64, u64)> {
    anyhow::bail!("cannot safely check free space on this platform")
}

fn convert(from: &Path, to: &Path, dry_run: bool) -> Result<()> {
    let source = checked_path(from)?;
    let destination = checked_path(to)?;
    ensure!(
        !source.starts_with(&destination) && !destination.starts_with(&source),
        "overlapping paths"
    );
    let (bundle, fp) = import(&source)?;
    let existing = destination.try_exists()?;
    let parent = destination
        .ancestors()
        .skip(1)
        .find(|p| p.is_dir())
        .context("missing destination filesystem")?;
    let (available, block_size) = filesystem(parent)?;
    let (tensor_bytes, projected) = projected_size(&bundle, block_size)?;
    let needed = if existing { 0 } else { projected };
    if dry_run {
        let identity = existing
            .then(|| verify_candidate(&bundle, &destination))
            .transpose()?;
        println!(
            "{}",
            json!({
                "source":source,"target":destination,"family":bundle.application,
                "training":bundle.optimizer.is_some(),"tensor_bytes":tensor_bytes,
                "existing":existing,"verified_identity":identity,"source_fingerprint":fp,
                "projected_bytes":projected,"required_bytes":needed,
                "available_bytes":available,"sufficient_space":available>=needed,
            })
        );
    }
    ensure!(
        available >= needed,
        "insufficient space: need approximately {needed} bytes, {available} available"
    );
    if dry_run {
        return Ok(());
    }
    if !existing {
        ensure!(
            checked_path(&destination)? == destination,
            "destination changed"
        );
        bundle.publish(&destination)?;
    }
    drop(bundle);
    let status = Process::new(std::env::current_exe()?)
        .arg("verify")
        .arg("--source")
        .arg(source)
        .arg("--candidate")
        .arg(destination)
        .status()?;
    ensure!(status.success(), "fresh-process verification failed");
    Ok(())
}

fn main() -> Result<()> {
    match Args::parse().command {
        Command::Inventory { root, output } => inventory::inventory(&root, &output),
        Command::Verify { source, candidate } => verify(&source, &candidate),
        Command::Convert { from, to, dry_run } => convert(&from, &to, dry_run),
    }
}
