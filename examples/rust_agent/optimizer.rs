//! Training policy for the decoder. The same settings govern construction and resume.
use anyhow::{Result, ensure};
use clap::{Args, ValueEnum};
use serde_json::{Value, json};
use std::num::NonZeroUsize;
use tnsr::training::MuonConfig;

#[derive(Clone, Copy, ValueEnum)]
enum Optimizer {
    Adamw,
    Muon,
}

#[derive(clap::Args, Clone, Copy, Default)]
pub(super) struct ExecutionOptions {
    /// Tune eligible BF16 matrix products during setup. Native FP8 products bypass this search.
    #[arg(long)]
    pub(super) autotune_matmuls: bool,
    /// Use dynamic E4M3 projections and E5M2 adjoints on SM89+.
    #[arg(long)]
    pub(super) native_fp8: bool,
    /// Reuse FP8 parameter packs across microbatches with identical masters.
    #[arg(long, requires = "native_fp8")]
    pub(super) fp8_weight_cache: bool,
    /// Collect scalar losses on device until the end of an update or validation group.
    #[arg(long)]
    pub(super) defer_loss_readback: bool,
    /// Evaluate the forward loss without computing gradients. Includes deferred readback.
    #[arg(long)]
    pub(super) forward_only_validation: bool,
}

#[cfg(feature = "cuda")]
impl ExecutionOptions {
    pub(super) fn mixed(self, layers: usize) -> tnsr::training::MixedOptions {
        tnsr::training::MixedOptions {
            autotune_matmuls: self.autotune_matmuls,
            native_fp8: self.native_fp8,
            fp8_weight_cache: self.fp8_weight_cache,
            streaming_attention_layers: layers,
            swiglu_pair_fusion: true,
            incremental_allocation_reuse: true,
            direct_master_bindings: true,
            ..Default::default()
        }
    }
}

#[derive(Args)]
pub struct OptimizerArgs {
    #[command(flatten)]
    execution: ExecutionOptions,
    /// Ascending execution lengths (multiples of 64) ending at the dataset width.
    /// Each selected length keeps its own compiled executor and workspace.
    #[arg(long, value_delimiter = ',')]
    sequence_buckets: Vec<usize>,
    /// Independent sequences per graph execution. Tail lanes are zero-weighted.
    /// Keep --rows-per-update fixed to compare equal target counts.
    #[arg(long, default_value = "1")]
    microbatch_rows: NonZeroUsize,
    /// Muon updates hidden block matrices. The tied vocabulary and norms keep AdamW.
    #[arg(long, value_enum, default_value = "adamw")]
    optimizer: Optimizer,
    /// Experimental blockwise 8-bit first and second moments, including Muon velocity.
    #[arg(long)]
    packed_moments: bool,
    /// Fused blockwise 8-bit AdamW with RN updates. Implies --packed-moments.
    #[arg(long)]
    fused_packed_adamw: bool,
    /// Scale the shape-adjusted Muon update only (default 1.0).
    #[arg(long)]
    muon_lr_scale: Option<f32>,
    /// Nesterov momentum coefficient for Muon (default 0.95).
    #[arg(long)]
    muon_momentum: Option<f32>,
    /// Quintic Newton-Schulz iterations per Muon update (default 5).
    #[arg(long)]
    muon_steps: Option<usize>,
}

pub struct Settings {
    pub(super) execution: ExecutionOptions,
    sequence_buckets: Vec<usize>,
    pub microbatch_rows: NonZeroUsize,
    muon: Option<MuonConfig>,
    packed_moments: bool,
    fused_packed_adamw: bool,
    activation: tnsr_lm::ActivationPolicy,
}

impl OptimizerArgs {
    pub fn settings(&self, activation: tnsr_lm::ActivationPolicy) -> Result<Settings> {
        let muon = match self.optimizer {
            Optimizer::Adamw => {
                ensure!(
                    self.muon_steps.is_none()
                        && self.muon_momentum.is_none()
                        && self.muon_lr_scale.is_none(),
                    "Muon options require --optimizer muon"
                );
                None
            }
            Optimizer::Muon => {
                let defaults = MuonConfig::default();
                let config = MuonConfig {
                    momentum: self.muon_momentum.unwrap_or(defaults.momentum),
                    steps: self.muon_steps.unwrap_or(defaults.steps),
                    lr_scale: self.muon_lr_scale.unwrap_or(defaults.lr_scale),
                };
                config.validate()?;
                Some(config)
            }
        };
        Ok(Settings {
            execution: self.execution,
            sequence_buckets: self.sequence_buckets.clone(),
            microbatch_rows: self.microbatch_rows,
            muon,
            activation,
            packed_moments: self.packed_moments || self.fused_packed_adamw,
            fused_packed_adamw: self.fused_packed_adamw,
        })
    }
}

impl Settings {
    pub fn buckets(&self, sequence: usize) -> Result<tnsr_training::SequenceBuckets> {
        let lengths = if self.sequence_buckets.is_empty() {
            std::slice::from_ref(&sequence)
        } else {
            &self.sequence_buckets
        };
        ensure!(
            lengths.last() == Some(&sequence) && lengths.iter().all(|n| n.is_multiple_of(64)),
            "sequence buckets must be multiples of 64 ending at the dataset width"
        );
        let positions = self.microbatch_rows.get().checked_mul(sequence);
        ensure!(
            positions.is_some_and(|n| n <= u32::MAX as usize),
            "microbatch position count exceeds the index range"
        );
        tnsr_training::SequenceBuckets::new(lengths)
    }

    pub fn metadata(&self) -> Value {
        // Preserve the original AdamW checkpoint schema, including the f64 literals.
        let mut meta = json!({
            "name":"AdamW", "beta1":0.9, "beta2":0.95, "epsilon":1e-8, "clip":1.0,
            "groups":{"matrix":0.1,"vector":0.0},
        });
        // A different grouping can change floating-point reduction order.
        // Forward-only validation can split a mixed F32 fusion region during lowering.
        // Lock the lowering policy on resume. Readback timing alone is interchangeable.
        if self.execution.native_fp8 {
            meta["native_fp8"] = json!("dynamic_e4m3_e5m2_v1");
        }
        if self.execution.forward_only_validation {
            meta["forward_only_validation"] = json!(true);
        }
        if !self.sequence_buckets.is_empty() {
            meta["sequence_buckets"] = json!(self.sequence_buckets);
        }
        if self.microbatch_rows.get() > 1 {
            meta["microbatch_rows"] = json!(self.microbatch_rows);
        }
        if let Some(config) = self.muon {
            meta["name"] = json!("Muon");
            meta["muon"] = json!(config);
            meta["muon"]["variant"] = json!("nesterov_quintic_v1");
            meta["muon"]["routing"] = json!("decoder_matrices_v1");
        }
        if self.packed_moments {
            meta["moments"] = json!("block256_i8_u8_v1");
            if self.fused_packed_adamw {
                meta["adamw_update"] = json!("fused_rn_v1");
            }
        }
        if self.activation.checkpoint_ffn {
            meta["checkpoint_ffn"] = json!(true);
        }
        if let Some(n) = self.activation.checkpoint_blocks {
            meta["checkpoint_blocks"] = json!(n);
        }
        meta
    }

    pub fn check_resume(&self, saved: &mut Value) -> Result<()> {
        // As with the schedule peak, parse back at optimizer precision before
        // comparing. This still rejects a change of one f32 ULP.
        if let Some(muon) = saved.get_mut("muon") {
            for key in ["momentum", "lr_scale"] {
                if let Some(field) = muon.get_mut(key)
                    && let Some(value) = field.as_f64()
                {
                    *field = json!(value as f32);
                }
            }
        }
        ensure!(*saved == self.metadata(), "resume optimizer mismatch");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub fn create(
        &self,
        model: &tnsr_lm::Decoder,
        peak: f32,
    ) -> Result<tnsr::training::ResidentAdam> {
        use tnsr::training::{AdamGroup, ResidentAdam};

        let params = model
            .parameters()
            .iter()
            .map(|(_, p)| {
                (
                    p.parameter.clone(),
                    usize::from(p.parameter.shape().len() == 1),
                )
            })
            .collect();
        let groups = [0.1, 0.]
            .map(|weight_decay| AdamGroup {
                weight_decay,
                beta2: 0.95,
                ..AdamGroup::new(peak)
            })
            .to_vec();
        if self.packed_moments {
            let ids = model.muon_parameter_ids();
            if self.fused_packed_adamw {
                return ResidentAdam::new_fused_packed_with_graph_replay(
                    params,
                    groups,
                    self.muon.map(|config| (config, ids.as_slice())),
                );
            }
            return ResidentAdam::new_packed_with_graph_replay(
                params,
                groups,
                self.muon.map(|config| (config, ids.as_slice())),
            );
        }
        match self.muon {
            Some(config) => ResidentAdam::new_muon_with_graph_replay(
                params,
                groups,
                model.muon_parameter_ids(),
                config,
            ),
            None => ResidentAdam::new_adamw_with_graph_replay(params, groups),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Command {
        #[command(flatten)]
        args: OptimizerArgs,
        #[command(flatten)]
        activation: tnsr_lm::ActivationPolicy,
    }

    fn parse(args: &[&str]) -> Result<Settings> {
        let cli = Command::try_parse_from(["train"].into_iter().chain(args.iter().copied()))?;
        cli.args.settings(cli.activation)
    }

    #[test]
    fn bf16_autotuning_preserves_the_precision_resume_contract() -> Result<()> {
        let baseline = parse(&[])?;
        assert!(!baseline.execution.autotune_matmuls);
        let tuned = parse(&["--autotune-matmuls"])?;
        assert!(tuned.execution.autotune_matmuls);
        tuned.check_resume(&mut baseline.metadata())?;
        let fp8 = parse(&["--native-fp8"])?;
        let combined = parse(&["--native-fp8", "--fp8-weight-cache", "--autotune-matmuls"])?;
        assert!(combined.execution.autotune_matmuls);
        fp8.check_resume(&mut combined.metadata())?;
        assert!(tuned.check_resume(&mut combined.metadata()).is_err());
        Ok(())
    }

    #[test]
    fn fp8_weight_cache_is_an_execution_only_option() -> Result<()> {
        assert!(parse(&["--fp8-weight-cache"]).is_err());
        let plain = parse(&["--native-fp8"])?;
        let cached = parse(&["--native-fp8", "--fp8-weight-cache"])?;
        assert!(cached.execution.fp8_weight_cache);
        plain.check_resume(&mut cached.metadata())?;
        cached.check_resume(&mut plain.metadata())
    }

    #[test]
    fn fused_adamw_is_explicit_on_restart() -> Result<()> {
        for mode in ["adamw", "muon"] {
            let fused = parse(&["--optimizer", mode, "--fused-packed-adamw"])?;
            let staged = parse(&["--optimizer", mode, "--packed-moments"])?;
            assert_eq!(fused.metadata()["moments"], staged.metadata()["moments"]);
            assert_eq!(fused.metadata()["adamw_update"], "fused_rn_v1");
            assert!(fused.check_resume(&mut staged.metadata()).is_err());
            assert!(staged.check_resume(&mut fused.metadata()).is_err());
            fused.check_resume(&mut fused.metadata())?;
        }
        Ok(())
    }

    #[test]
    fn native_fp8_is_an_explicit_restart_contract() -> Result<()> {
        let enabled = parse(&["--native-fp8", "--forward-only-validation"])?;
        let same = parse(&["--forward-only-validation"])?;
        assert!(same.metadata().get("native_fp8").is_none());
        assert_eq!(enabled.metadata()["native_fp8"], "dynamic_e4m3_e5m2_v1");
        enabled.check_resume(&mut enabled.metadata())?;
        let packed = parse(&[
            "--native-fp8",
            "--forward-only-validation",
            "--packed-moments",
        ])?;
        assert_eq!(packed.metadata()["moments"], "block256_i8_u8_v1");
        packed.check_resume(&mut packed.metadata())?;
        assert!(enabled.check_resume(&mut packed.metadata()).is_err());
        assert!(packed.check_resume(&mut enabled.metadata()).is_err());
        assert!(same.check_resume(&mut enabled.metadata()).is_err());
        assert!(enabled.check_resume(&mut same.metadata()).is_err());
        Ok(())
    }

    #[test]
    fn default_is_legacy_adamw() -> Result<()> {
        let legacy = json!({
            "name":"AdamW", "beta1":0.9, "beta2":0.95, "epsilon":1e-8, "clip":1.0,
            "groups":{"matrix":0.1,"vector":0.0},
        });
        assert_eq!(parse(&[])?.metadata(), legacy);
        parse(&["--optimizer", "adamw"])?.check_resume(&mut legacy.clone())?;
        assert!(
            parse(&["--optimizer", "muon"])?
                .check_resume(&mut legacy.clone())
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn execution_policy_resume_preserves_lowering() -> Result<()> {
        let mut legacy = parse(&[])?.metadata();
        parse(&["--defer-loss-readback"])?.check_resume(&mut legacy)?;
        let validation = parse(&["--forward-only-validation"])?;
        assert!(validation.check_resume(&mut legacy).is_err());
        validation.check_resume(&mut validation.metadata())?;
        Ok(())
    }

    #[test]
    fn execution_buckets_require_a_full_width_and_resume_match() -> Result<()> {
        let default = parse(&[])?;
        assert_eq!(default.buckets(1024)?.lengths(), &[1024]);
        for widths in [
            "0,1024",
            "256,256,1024",
            "128,65,1024",
            "512,256,1024",
            "128,512",
        ] {
            assert!(
                parse(&["--sequence-buckets", widths])?
                    .buckets(1024)
                    .is_err()
            );
        }
        let configured = parse(&["--sequence-buckets", "256,512,768,1024"])?;
        assert_eq!(configured.buckets(1024)?.select(513)?, 768);
        let mut state = configured.metadata();
        configured.check_resume(&mut state)?;
        assert!(default.check_resume(&mut state).is_err());
        Ok(())
    }

    #[test]
    fn microbatch_width_is_nonzero_and_part_of_resume_contract() -> Result<()> {
        assert!(parse(&["--microbatch-rows", "0"]).is_err());
        let default = parse(&[])?;
        assert_eq!(default.microbatch_rows.get(), 1);
        let mut legacy = default.metadata();
        parse(&["--microbatch-rows", "1"])?.check_resume(&mut legacy)?;
        let batched = parse(&["--microbatch-rows", "3"])?;
        assert!(batched.check_resume(&mut legacy).is_err());
        let mut saved = batched.metadata();
        assert_eq!(saved["microbatch_rows"], 3);
        batched.check_resume(&mut saved)?;
        assert!(default.check_resume(&mut saved).is_err());
        assert!(
            parse(&["--microbatch-rows", "2"])?
                .check_resume(&mut saved)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn checkpoint_policy_is_part_of_resume_contract() -> Result<()> {
        assert!(parse(&["--checkpoint-blocks", "0"]).is_err());
        assert!(parse(&["--checkpoint-blocks", "2", "--checkpoint-ffn"]).is_err());
        for optimizer in ["muon", "adamw"] {
            let mut saved = parse(&["--optimizer", optimizer, "--packed-moments"])?.metadata();
            assert!(
                parse(&["--optimizer", optimizer])?
                    .check_resume(&mut saved)
                    .is_err()
            );
        }
        let blocked = parse(&["--checkpoint-blocks", "2"])?;
        assert!(blocked.activation.validate(1).is_err());
        let mut saved = blocked.metadata();
        assert_eq!(saved["checkpoint_blocks"], 2);
        blocked.check_resume(&mut saved)?;
        for other in [
            parse(&[])?,
            parse(&["--checkpoint-ffn"])?,
            parse(&["--checkpoint-blocks", "1"])?,
        ] {
            assert!(other.check_resume(&mut saved).is_err());
        }
        Ok(())
    }

    #[test]
    fn muon_settings_are_validated() -> Result<()> {
        let settings = parse(&["--optimizer", "muon"])?;
        assert_eq!(settings.muon, Some(MuonConfig::default()));
        for (key, value) in [
            ("--muon-momentum", "1"),
            ("--muon-steps", "0"),
            ("--muon-steps", "17"),
            ("--muon-lr-scale", "0"),
            ("--muon-lr-scale", "NaN"),
        ] {
            assert!(parse(&["--optimizer", "muon", key, value]).is_err());
            assert!(parse(&[key, "1"]).is_err());
        }
        Ok(())
    }

    #[test]
    fn resume_locks_muon_and_adamw_settings() -> Result<()> {
        let settings = parse(&[
            "--optimizer",
            "muon",
            "--muon-lr-scale",
            "1.1",
            "--muon-momentum",
            "0.83",
            "--muon-steps",
            "4",
        ])?;
        let mut saved: Value =
            serde_json::from_slice(&serde_json::to_vec_pretty(&settings.metadata())?)?;
        settings.check_resume(&mut saved)?;
        assert!(parse(&[])?.check_resume(&mut saved).is_err());
        for (key, value) in [
            ("lr_scale", json!(1.1_f32.next_up())),
            ("momentum", json!(0.83_f32.next_up())),
            ("steps", json!(5)),
            ("routing", json!("all_matrices")),
            ("variant", json!("other")),
        ] {
            let mut changed = saved.clone();
            changed["muon"][key] = value;
            assert!(settings.check_resume(&mut changed).is_err());
        }
        saved["beta2"] = json!(0.99);
        assert!(settings.check_resume(&mut saved).is_err());
        Ok(())
    }
}
