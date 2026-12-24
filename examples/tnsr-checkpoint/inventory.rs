use anyhow::{Context, Result, ensure};
use ring::digest::{self, SHA256};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{Read, Write},
    path::{Component, Path, PathBuf},
};

/// Do not resolve a symlink and then mistake its target for the requested
/// checkpoint. A new destination may have nonexistent parent directories.
pub fn checked_path(path: &Path) -> Result<PathBuf> {
    let mut result = PathBuf::new();
    for part in std::path::absolute(path)?.components() {
        if part == Component::ParentDir {
            ensure!(result.is_dir(), "unresolved parent in checkpoint path");
            result.pop();
            continue;
        }
        result.push(part);
        match result.symlink_metadata() {
            Ok(meta) => ensure!(!meta.is_symlink(), "refusing symlink {}", result.display()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
    }
    Ok(result)
}

fn stamp(file: &Path) -> Result<(u64, std::time::SystemTime)> {
    let m = file.symlink_metadata()?;
    ensure!(m.is_file(), "invalid payload {}", file.display());
    Ok((m.len(), m.modified()?))
}

pub fn fingerprint(path: &Path) -> Result<Value> {
    let mut files = serde_json::Map::new();
    let mut size = 0u64;
    let mut buf = vec![0; 1024 * 1024];
    let mut inputs = Vec::new();
    for prefix in ["", "model", "optimizer"] {
        let dir = path.join(prefix);
        match dir.symlink_metadata() {
            Ok(meta) => ensure!(
                meta.is_dir(),
                "expected checkpoint directory {}",
                dir.display()
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && !prefix.is_empty() => continue,
            Err(e) => return Err(e.into()),
        }
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let file = entry.file_name();
            let name = file.to_str().context("invalid filename")?;
            if matches!(
                name,
                "manifest.json"
                    | "weights.f32"
                    | "optimizer.safetensors"
                    | "model.safetensors"
                    | "checkpoint.json"
                    | "config.json"
                    | "checkpoint.sha256"
                    | "state.json"
                    | "grpo.json"
                    | "tokenizer.json"
            ) {
                ensure!(entry.file_type()?.is_file(), "invalid payload {name}");
                inputs.push(entry.path());
            }
        }
    }
    inputs.sort();
    ensure!(!inputs.is_empty(), "no checkpoint payloads");
    let mut stamps = Vec::new();
    for file in &inputs {
        stamps.push(stamp(file)?);
    }
    for (file, (len, _)) in inputs.iter().zip(&stamps) {
        let mut hash = digest::Context::new(&SHA256);
        let mut input = File::open(file)?;
        loop {
            let n = input.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
        }
        let hex: String = hash
            .finish()
            .as_ref()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        size = size.checked_add(*len).context("size overflow")?;
        files.insert(
            file.strip_prefix(path)?
                .to_str()
                .context("bad path")?
                .to_string(),
            json!({"bytes":len,"sha256":hex}),
        );
    }
    for (file, before) in inputs.iter().zip(stamps) {
        ensure!(before == stamp(file)?, "source changed during inventory");
    }
    Ok(json!({"files":files,"bytes":size}))
}

fn read(path: &Path) -> Result<Value> {
    ensure!(
        path.symlink_metadata()?.is_file(),
        "invalid payload {}",
        path.display()
    );
    tnsr_io::parse_json(&fs::read(path)?).with_context(|| format!("parse {}", path.display()))
}

fn named(path: &Path) -> Result<Value> {
    ensure!(
        path.symlink_metadata()?.is_dir(),
        "invalid archive directory"
    );
    ensure!(
        !tnsr_io::is_bundle(path)? && !path.join("config.json").try_exists()?,
        "mixed archive at {}",
        path.display()
    );
    let manifest = read(&path.join("manifest.json"))?;
    ensure!(
        manifest["data_file"] == "weights.f32"
            && path.join("weights.f32").symlink_metadata()?.is_file(),
        "unsupported or missing payload in {}",
        path.display()
    );
    Ok(manifest)
}

pub fn classify(path: &Path) -> Result<(&'static str, Value)> {
    let mut names = BTreeSet::new();
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        ensure!(
            !entry.file_type()?.is_symlink(),
            "unexpected checkpoint link"
        );
        names.insert(entry.file_name());
    }
    let has = |name: &str| names.contains(std::ffi::OsStr::new(name));
    if tnsr_io::is_bundle(path)? {
        let (bundle, _) = tnsr_io::Bundle::open_with_identity(path)?;
        return Ok(("native", bundle.state.unwrap_or_default()));
    }
    ensure!(!has("config.json"), "mixed/partial native checkpoint");
    // A nested parameter archive alone cannot reproduce its owning trainer.
    if matches!(
        path.file_name().and_then(|s| s.to_str()),
        Some("model" | "optimizer")
    ) && let Some(parent) = path.parent()
    {
        ensure!(
            !parent.join("state.json").try_exists()?
                && !parent.join("checkpoint.sha256").try_exists()?
                && !parent.join("grpo.json").try_exists()?,
            "select the whole checkpoint at {}",
            parent.display()
        );
    }
    if has("model") || has("grpo.json") || has("state.json") {
        ensure!(
            !has("manifest.json") && !has("weights.f32") && !has("checkpoint.sha256"),
            "mixed legacy checkpoint"
        );
        let state = read(&path.join("state.json"))?;
        named(&path.join("model"))?;
        let grpo = state["schedule"]["name"] == "grpo";
        let persistent = grpo && state["optimizer"]["model_only"] != true;
        ensure!(
            has("grpo.json") == persistent,
            "invalid/missing GRPO checksum"
        );
        ensure!(
            has("optimizer") == (!grpo || persistent),
            "unexpected or missing optimizer"
        );
        if has("optimizer") {
            named(&path.join("optimizer"))?;
        }
        if persistent {
            read(&path.join("grpo.json"))?;
        }
        return Ok((if grpo { "rust-grpo" } else { "rust-lm" }, state));
    }
    let manifest = named(path)?;
    let c = &manifest["config"];
    if c.get("token_dim").is_some() {
        if has("optimizer") || has("checkpoint.sha256") {
            ensure!(
                path.join("checkpoint.sha256").symlink_metadata()?.is_file(),
                "missing PPO checksum"
            );
            let meta = named(&path.join("optimizer"))?;
            return Ok(("forty-five-ppo", meta["config"].clone()));
        }
        return Ok(("forty-five", c.clone()));
    }
    ensure!(
        !has("optimizer") && !has("checkpoint.sha256"),
        "unrecognized training checkpoint"
    );
    Ok(match c["format"].as_str() {
        Some("coding-agent-v1") => ("coding-agent", c.clone()),
        Some("rust-infill-v1") => ("gpt-infill", c["state"].clone()),
        _ if c.get("max_grad_norm").is_some() && c.get("sequence").is_some() => {
            ("transformer-bench", c.clone())
        }
        _ => ("named-model", c.clone()),
    })
}

fn scan(path: &Path, seen: &mut BTreeSet<PathBuf>, output: &mut File) -> Result<()> {
    let path = checked_path(path)?;
    if !seen.insert(path.clone()) {
        return Ok(());
    }
    let entries = fs::read_dir(&path)?.collect::<std::io::Result<Vec<_>>>()?;
    let name = |s: &str| entries.iter().any(|e| e.file_name() == s);
    if name("weights.f32")
        || name("checkpoint.json")
        || name("model.safetensors")
        || name("optimizer.safetensors")
        || (name("manifest.json")
            && read(&path.join("manifest.json"))
                .is_ok_and(|m| m.get("data_file").is_some_and(|v| v == "weights.f32")))
        || entries.iter().any(|e| {
            (e.file_name() == "model" || e.file_name() == "optimizer")
                && e.file_type().is_ok_and(|kind| kind.is_dir())
                && (e.path().join("weights.f32").is_file()
                    || e.path().join("manifest.json").is_file())
        })
        || name("grpo.json")
        || name("checkpoint.sha256")
        || (name("state.json") && (name("model") || name("optimizer")))
    {
        let mut row = json!({"source":path,"run":path.parent(),"destination":path.with_file_name(format!("{}.safetensors-v1",path.file_name().context("missing name")?.to_string_lossy()))});
        match classify(&path).and_then(|(family, state)| Ok((family, state, fingerprint(&path)?))) {
            Ok((family, state, fp)) => {
                row["family"] = family.into();
                row["version"] = state.get("version").cloned().unwrap_or(json!(1));
                row["step"] = state
                    .get("step")
                    .or_else(|| state.get("optimizer_steps"))
                    .cloned()
                    .unwrap_or_default();
                row["tokenizer_sha256"] = state["tokenizer_sha256"].clone();
                row["dataset_sha256"] = state["dataset_sha256"].clone();
                row["fingerprint"] = fp;
                row["status"] = json!("inventoried");
            }
            Err(e) => {
                row["status"] = json!("blocked");
                row["error"] = json!(format!("{e:#}"));
            }
        }
        writeln!(output, "{row}")?;
        return Ok(());
    }
    for entry in entries {
        let child = entry.path();
        let n = entry.file_name();
        let s = n.to_string_lossy();
        if s.starts_with('.') || s == "target" || s.ends_with(".partial") || s.ends_with(".tmp") {
            continue;
        }
        let kind = entry.file_type()?;
        if kind.is_symlink() {
            writeln!(
                output,
                "{}",
                json!({"source":child,"status":"blocked","error":"link not followed"})
            )?
        } else if kind.is_dir() {
            scan(&child, seen, output)?
        }
    }
    Ok(())
}

pub fn inventory(roots: &[PathBuf], output: &Path) -> Result<()> {
    let mut file = File::create_new(checked_path(output)?)?;
    let mut seen = BTreeSet::new();
    for root in roots {
        scan(root, &mut seen, &mut file)?
    }
    file.sync_all()?;
    Ok(())
}
