use crate::{Bundle, Dtype, Layout, Snapshot, decode, encode, json};
use anyhow::{Context, Result, ensure};
use ring::digest::{SHA256, digest};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

const SCHEMA: &str = "tnsr.safetensors.v1";
const DESCRIPTOR: &str = "checkpoint.json";
const CHECKSUM: &str = "checkpoint.sha256";
const MODEL: &str = "model.safetensors";
const CONFIG: &str = "config.json";
const OPTIMIZER: &str = "optimizer.safetensors";
const STATE: &str = "state.json";

/// Digest of the exact descriptor and of its verified policy payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Identity {
    pub descriptor_sha256: String,
    pub model_sha256: String,
}

/// A partial or malformed bundle must never fall back to a legacy reader.
pub fn is_bundle(directory: &Path) -> Result<bool> {
    for name in [DESCRIPTOR, MODEL, OPTIMIZER] {
        match directory.join(name).symlink_metadata() {
            Ok(_) => return Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
    }
    Ok(false)
}

#[derive(Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Weights,
    Training,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Descriptor {
    schema: String,
    kind: Kind,
    application: String,
    model: Layout,
    #[serde(skip_serializing_if = "Option::is_none")]
    optimizer: Option<Layout>,
    files: BTreeMap<String, Payload>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Payload {
    length: u64,
    sha256: String,
}

fn sha256(bytes: &[u8]) -> String {
    digest(&SHA256, bytes)
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

impl Descriptor {
    fn check_files(&self, mut actual: BTreeSet<String>) -> Result<()> {
        ensure!(self.schema == SCHEMA, "unknown checkpoint schema");
        let training = self.kind == Kind::Training;
        ensure!(
            training == self.optimizer.is_some(),
            "optimizer layout disagrees with checkpoint kind"
        );
        let mut required = BTreeSet::from([MODEL, CONFIG]);
        if training {
            required.insert(OPTIMIZER);
        }
        if training || self.files.contains_key(STATE) {
            required.insert(STATE);
        }
        // Check the exact allowlist before using any descriptor key as a path.
        ensure!(
            required
                .iter()
                .copied()
                .eq(self.files.keys().map(String::as_str)),
            "invalid checkpoint payload set"
        );
        actual.remove(DESCRIPTOR);
        actual.remove(CHECKSUM);
        ensure!(
            actual.iter().eq(self.files.keys()),
            "missing or unexpected files in checkpoint"
        );
        Ok(())
    }
}

impl Bundle {
    fn validate(&self) -> Result<()> {
        ensure!(!self.application.trim().is_empty(), "missing application");
        ensure!(self.config.is_object(), "expected model config object");
        self.model.validate().context("invalid model")?;
        ensure!(
            self.model.tensors.values().all(|v| v.dtype() == Dtype::F32),
            "expected native FP32 weights"
        );
        if let Some(state) = &self.state {
            ensure!(state.is_object(), "expected application state object");
        }
        if let Some(optimizer) = &self.optimizer {
            ensure!(self.state.is_some(), "missing training state");
            optimizer.validate().context("invalid optimizer")?;
        }
        Ok(())
    }

    /// Verify the complete generation, including any training payloads.
    /// No fallback to another format is attempted on failure.
    pub fn open(directory: &Path) -> Result<Self> {
        Ok(Self::open_with_identity(directory)?.0)
    }

    pub fn open_with_identity(directory: &Path) -> Result<(Self, Identity)> {
        let mut actual = BTreeSet::new();
        for entry in fs::read_dir(directory).context("list checkpoint")? {
            let entry = entry?;
            ensure!(
                entry.file_type()?.is_file(),
                "expected only regular checkpoint files"
            );
            actual.insert(
                entry
                    .file_name()
                    .into_string()
                    .map_err(|_| anyhow::anyhow!("non-UTF8 checkpoint filename"))?,
            );
        }
        let descriptor =
            fs::read(directory.join(DESCRIPTOR)).context("read checkpoint descriptor")?;
        let descriptor_sha256 = sha256(&descriptor);
        ensure!(
            fs::read(directory.join(CHECKSUM))? == descriptor_sha256.as_bytes(),
            "checkpoint descriptor checksum mismatch"
        );
        let desc: Descriptor = serde_json::from_value(json::parse(&descriptor)?)
            .context("decode checkpoint descriptor")?;
        desc.check_files(actual)?;
        // Decode the bytes that were actually hashed. Do not reopen paths after validation.
        let read = |name: &str| -> Result<Vec<u8>> {
            let expected = desc.files.get(name).context("missing payload record")?;
            let mut file =
                File::open(directory.join(name)).with_context(|| format!("open {name}"))?;
            ensure!(
                file.metadata()?.len() == expected.length,
                "{name}: length mismatch"
            );
            let mut bytes = Vec::new();
            std::io::Read::read_to_end(&mut file, &mut bytes)?;
            ensure!(
                u64::try_from(bytes.len())? == expected.length && sha256(&bytes) == expected.sha256,
                "{name}: checksum mismatch"
            );
            Ok(bytes)
        };
        let snapshot = |name, layout| -> Result<Snapshot> {
            Ok(Snapshot {
                tensors: decode(read(name)?).with_context(|| format!("decode {name}"))?,
                layout,
            })
        };
        let bundle = Self {
            application: desc.application,
            config: json::parse(&read(CONFIG)?).context("parse model config")?,
            state: desc
                .files
                .contains_key(STATE)
                .then(|| json::parse(&read(STATE)?))
                .transpose()
                .context("parse application state")?,
            model: snapshot(MODEL, desc.model)?,
            optimizer: desc
                .optimizer
                .map(|layout| snapshot(OPTIMIZER, layout))
                .transpose()?,
        };
        bundle.validate()?;
        Ok((
            bundle,
            Identity {
                descriptor_sha256,
                model_sha256: desc.files[MODEL].sha256.clone(),
            },
        ))
    }

    /// Require a complete training generation for the expected application.
    /// The trainer must still check its state version, settings and optimizer bindings.
    pub fn resume(directory: &Path, application: &str) -> Result<Self> {
        let bundle = Self::open(directory)?;
        ensure!(
            bundle.application == application,
            "checkpoint application mismatch"
        );
        ensure!(
            bundle.optimizer.is_some(),
            "cannot resume weights-only checkpoint"
        );
        Ok(bundle)
    }

    fn write(&self, directory: &Path) -> Result<()> {
        self.validate()?;
        let mut files = BTreeMap::new();
        let mut payload = |name: &str, bytes: Vec<u8>| -> Result<()> {
            write_file(&directory.join(name), &bytes)?;
            files.insert(
                name.to_owned(),
                Payload {
                    length: u64::try_from(bytes.len())?,
                    sha256: sha256(&bytes),
                },
            );
            Ok(())
        };
        payload(MODEL, encode(&self.model.tensors)?)?;
        payload(CONFIG, serde_json::to_vec(&self.config)?)?;
        if let Some(optimizer) = &self.optimizer {
            payload(OPTIMIZER, encode(&optimizer.tensors)?)?;
        }
        if let Some(state) = &self.state {
            payload(STATE, serde_json::to_vec(state)?)?;
        }
        let desc = Descriptor {
            schema: SCHEMA.into(),
            kind: if self.optimizer.is_some() {
                Kind::Training
            } else {
                Kind::Weights
            },
            application: self.application.clone(),
            model: self.model.layout.clone(),
            optimizer: self
                .optimizer
                .as_ref()
                .map(|snapshot| snapshot.layout.clone()),
            files,
        };
        let bytes = serde_json::to_vec(&desc)?;
        write_file(&directory.join(DESCRIPTOR), &bytes)?;
        write_file(&directory.join(CHECKSUM), sha256(&bytes).as_bytes())
    }

    /// Stage, verify and atomically publish to a fresh sibling on Linux and macOS.
    /// A parent sync error after rename leaves the completed generation in place.
    pub fn publish(&self, directory: &Path) -> Result<()> {
        self.publish_with_identity(directory).map(|_| ())
    }

    pub fn publish_with_identity(&self, directory: &Path) -> Result<Identity> {
        publish_with(directory, |staging| self.write(staging))
    }
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = File::create_new(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn publish_with(directory: &Path, write: impl FnOnce(&Path) -> Result<()>) -> Result<Identity> {
    let parent = directory.parent().context("missing checkpoint parent")?;
    let parent = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    fs::create_dir_all(parent)?;
    ensure!(!directory.try_exists()?, "checkpoint destination exists");
    let staging = tempfile::Builder::new()
        .prefix(".tnsr-")
        .suffix(".tmp")
        .tempdir_in(parent)?;
    write(staging.path()).context("write staged checkpoint")?;
    let (_, identity) =
        Bundle::open_with_identity(staging.path()).context("verify staged checkpoint")?;
    File::open(staging.path())?.sync_all()?;
    rename_new(staging.path(), directory).context("publish checkpoint without replacement")?;
    // Disarm cleanup so a subsequent user of the old staging path is safe.
    let _ = staging.keep();
    File::open(parent)?
        .sync_all()
        .context("sync checkpoint parent")?;
    Ok(identity)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn rename_new(from: &Path, to: &Path) -> Result<()> {
    use rustix::fs::{CWD, RenameFlags, renameat_with};
    renameat_with(CWD, from, CWD, to, RenameFlags::NOREPLACE)?;
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn rename_new(_: &Path, _: &Path) -> Result<()> {
    anyhow::bail!("atomic no-replace directory publication unavailable on this platform")
}

#[cfg(test)]
mod tests;
