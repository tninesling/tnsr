//! Optimizers, mixed precision settings and training memory planning.
//! This crate handles host state. Device storage belongs to the backend.
pub mod buckets;
pub mod checkpoint;
pub mod fp8;
pub mod memory;
pub mod mixed;
pub mod muon;
pub mod optimizer;
pub mod quantized;
pub mod resident;
pub mod session;

pub use buckets::{BucketBatch, SequenceBuckets};
pub use mixed::{MixedInfo, MixedOptions, MixedTransfers, TrainingPatterns};
pub use muon::MuonConfig;
pub use optimizer::{Adam, AdamW8bit, SGD};
pub use resident::{AdamGroup, AdamMoments, MomentStorage, ResidentStep};
pub use session::{CheckpointPolicy, TokenCosineSchedule, TrainingProgress, TrainingSession};
