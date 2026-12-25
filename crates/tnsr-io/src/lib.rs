//! CPU-only tensor interchange and immutable native checkpoints.
//! Application code validates architecture, optimizer semantics and run settings
//! before installing anything into a trainer.
mod bundle;
mod codec;
pub mod gguf;
mod json;
#[cfg(feature = "optimizer")]
pub mod packed;
mod parameters;

use anyhow::Result;
pub use bundle::{Identity, is_bundle};
pub use codec::{TensorView, decode, encode};
pub use json::parse as parse_json;
pub use safetensors::Dtype;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

pub type TensorMap = BTreeMap<String, TensorView>;

/// The returned views retain their backing storage independently of the source.
pub trait TensorSource {
    fn names(&self) -> impl Iterator<Item = &str>;
    fn view(&self, name: &str) -> Result<TensorView>;
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Layout {
    pub groups: BTreeMap<String, String>,
    /// Additional logical names pointing directly to canonical tensors.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub aliases: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub order: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct Snapshot {
    pub tensors: TensorMap,
    pub layout: Layout,
}

/// Detached, safe to submit to a bounded background writer. An optimizer
/// implies a training bundle. Weights can also carry provenance in state.
#[derive(Clone, Debug)]
pub struct Bundle {
    pub application: String,
    pub model: Snapshot,
    pub config: Value,
    pub optimizer: Option<Snapshot>,
    pub state: Option<Value>,
}
