//! Disposable synthetic updates. No corpus or checkpoint writes.
#[path = "transformer_training_bench/memory.rs"]
mod memory;
use anyhow::{Context, Result, ensure};
use clap::Parser;
use std::{collections::HashMap, time::Instant};
use tnsr::{
    graph::{GradientOptions, TensorGraph},
    ptx::{
        mixed::MixedOptions,
        resident::{AdamGroup, ResidentAdam},
    },
    tensor::{IndexTensor, ValueDType},
    tile::MatMulPrecision,
    training::memory::{MemoryBudget, TrainingFootprint},
};
use tnsr_lm::{Decoder as RotaryDecoder, Preset};

#[derive(Parser)]
struct Args {
    #[arg(default_value_t = 128)]
    sequence: usize,
    #[arg(long, conflicts_with = "streaming_swiglu")]
    streaming: bool,
    #[arg(long)]
    streaming_swiglu: bool,
    #[arg(long, value_enum, default_value = "126m")]
    model: Preset,
    #[command(flatten)]
    attention: tnsr_lm::Attention,
    #[command(flatten)]
    decoder: tnsr_lm::DecoderOverrides,
    #[command(flatten)]
    activation: tnsr_lm::ActivationPolicy,
    /// Use Muon for hidden matrices and AdamW for embedding and norms.
    #[arg(long)]
    muon: bool,
    /// Store both current and staged optimizer moments in 8-bit blocks.
    #[arg(long)]
    packed_moments: bool,
    /// Fuse decoding, RN AdamW, packing and health. Implies --packed-moments.
    #[arg(long)]
    fused_packed_adamw: bool,
    /// Opt into dynamic FP8 matrix products in the forward and backward passes.
    #[arg(long)]
    native_fp8: bool,
    /// Pin FP8 parameter packs and reuse them over identical master versions.
    #[arg(long, requires = "native_fp8")]
    fp8_weight_cache: bool,
    /// Search eligible BF16 matrix schedules during executor setup.
    #[arg(long, conflicts_with = "plan_only")]
    autotune_matmuls: bool,
    /// Use the agent's weighted objective with a masked prompt and one denominator per update.
    #[arg(long)]
    agent_loss: bool,
    /// Maximum flattened positions per vocabulary projection (at most 16 chunks).
    #[arg(long, requires = "agent_loss")]
    logit_chunk_size: Option<std::num::NonZeroUsize>,
    /// Accumulate this many microbatches per optimizer step.
    #[arg(long, default_value = "1")]
    accumulations: std::num::NonZeroUsize,
    /// Check graph patterns on CPU. Never acquire a CUDA context.
    #[arg(long)]
    plan_only: bool,
    /// Number of independent sequences in each graph execution (defaults to one).
    #[arg(long)]
    microbatch_rows: Option<std::num::NonZeroUsize>,
    /// Compare estimated tensor payload against this device capacity in MiB.
    #[arg(long, requires = "plan_only")]
    budget_mib: Option<usize>,
    /// Leave headroom for runtime, other executors and external allocations.
    #[arg(long, requires = "budget_mib")]
    reserve_mib: Option<usize>,
    #[arg(long, default_value_t = 2)]
    steps: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let s = args.sequence;
    let batch = args.microbatch_rows.map_or(1, |n| n.get());
    let mib = |n: usize| n.checked_mul(1 << 20).context("MiB conversion overflow");
    let budget = args
        .budget_mib
        .map(|n| MemoryBudget::new(mib(n)?, mib(args.reserve_mib.unwrap_or(0))?))
        .transpose()?;
    let fused = args.streaming_swiglu;
    let streaming = args.streaming || fused;
    ensure!(args.steps > 0, "steps must be positive");
    ensure!(
        matches!(s, 128 | 256 | 512 | 1024 | 1536)
            || streaming && matches!(s, 2048 | 3072 | 4096)
            || fused && matches!(s, 8192 | 12288 | 16384),
        "choose 128, 256, 512, 1024 or 1536 tokens. 2048/3072/4096 require streaming and 8192/12288/16384 require --streaming-swiglu"
    );
    let config = tnsr_lm::ModelConfig {
        base: args.decoder.apply(args.model.config(), s)?,
        attention: args.attention,
    };
    ensure!(
        batch
            .checked_mul(s)
            .and_then(|n| n.checked_mul(config.vocab))
            .is_some_and(|n| u32::try_from(n).is_ok()),
        "microbatch logits exceed device index range"
    );
    let depth = config.effective_layers()?;
    args.activation.validate(depth)?;
    let start = Instant::now();
    let model = RotaryDecoder::new(config, 42)?;
    let input = |name| IndexTensor::input(name, vec![batch, s]);
    let positions = batch * s;
    let update_positions = positions
        .checked_mul(args.accumulations.get())
        .context("update size overflow")?;
    let layout = tnsr_lm::LossLayout::new(batch, s, args.logit_chunk_size)?;
    let loss = if args.agent_loss {
        layout.weighted_loss(&model, ValueDType::BF16)?
    } else {
        model.loss(input("tokens"), input("targets"), ValueDType::BF16)?
    };
    println!(
        "agent_loss={} rows={batch} positions_per_update={update_positions}",
        args.agent_loss
    );
    let mut graph = TensorGraph::new();
    let output = graph.add_expr(&loss, false);
    let graph = graph.with_gradients_with_options(
        output,
        GradientOptions {
            compact_softmax: true,
        },
    );
    println!(
        "parameters={} sequence={s} graph_s={:.3}",
        config.parameter_count()?,
        start.elapsed().as_secs_f64()
    );
    println!(
        "optimizer={} checkpoint_interval={}",
        if args.muon { "muon" } else { "adamw" },
        args.activation.checkpoint_blocks.map_or(0, |n| n.get())
    );
    use tnsr::training::MomentStorage;
    let storage = if args.fused_packed_adamw {
        MomentStorage::FusedPacked
    } else if args.packed_moments {
        MomentStorage::Packed
    } else {
        MomentStorage::Dense
    };
    println!(
        "moment_bits={}",
        if storage != MomentStorage::Dense {
            8
        } else {
            32
        }
    );
    println!("fused_packed_adamw={}", args.fused_packed_adamw);
    let (graph, info) = layout.checkpoint(args.activation, &model, graph, streaming)?;
    if info.recomputed_nodes > 0 {
        let policy = args.activation.checkpoint_label();
        eprintln!(
            "{policy} recomputed_nodes={} redirected_edges={}",
            info.recomputed_nodes, info.redirected_edges
        );
    }
    let options = MixedOptions {
        native_fp8: args.native_fp8,
        autotune_matmuls: args.autotune_matmuls,
        fp8_weight_cache: args.fp8_weight_cache,
        swiglu_pair_fusion: fused,
        streaming_attention_layers: if streaming { depth } else { 0 },
        incremental_allocation_reuse: true,
        direct_master_bindings: true,
        ..Default::default()
    };
    let parameters = model
        .parameters()
        .iter()
        .map(|(_, p)| {
            (
                p.parameter.clone(),
                usize::from(p.parameter.shape().len() == 1),
            )
        })
        .collect();
    let groups = vec![
        AdamGroup {
            weight_decay: 0.1,
            beta2: 0.95,
            ..AdamGroup::new(1e-4)
        },
        AdamGroup {
            beta2: 0.95,
            ..AdamGroup::new(1e-4)
        },
    ];
    if args.plan_only {
        let planned = tnsr::ptx::mixed::inspect_training_patterns(&graph, options)?;
        let local = planned.windows.iter().filter(|&&w| w < s).count();
        println!(
            "streaming_pairs={} local_pairs={} swiglu_pairs={} fp32_kv_bytes={}",
            planned.windows.len(),
            local,
            planned.swiglu_pairs,
            config
                .kv_elements(s)?
                .checked_mul(batch)
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .context("KV payload overflow")?
        );
        if streaming {
            let mut expected = config
                .windows()?
                .into_iter()
                .map(|w| w.unwrap_or(s).min(s))
                .collect::<Vec<_>>();
            let mut found = planned.windows;
            found.sort_unstable();
            expected.sort_unstable();
            ensure!(expected == found, "streaming windows differ from model");
        }
        ensure!(
            !fused || planned.swiglu_pairs == depth,
            "incomplete SwiGLU fusion"
        );
        let ids = if args.muon {
            model.muon_parameter_ids()
        } else {
            Vec::new()
        };
        let mut estimate =
            TrainingFootprint::estimate_with_storage(&graph, parameters, &groups, &ids, storage)?;
        if args.native_fp8 {
            let (info, bytes) = tnsr::ptx::mixed::estimate_fp8_training_with_cache(
                &graph,
                false,
                args.fp8_weight_cache,
            )?;
            estimate.scratch_bytes = estimate
                .scratch_bytes
                .checked_add(bytes)
                .context("FP8 training scratch overflow")?;
            println!(
                "native_fp8={} fp8_scratch_bytes={bytes}",
                serde_json::to_string(&info)?
            );
        }
        println!(
            "microbatch_rows={batch} estimated_bytes={} logical_plan={}",
            estimate.total_bytes()?,
            serde_json::to_string(&estimate)?
        );
        if let Some(graph_bytes) = planned.streaming_graph_bytes {
            let streaming = TrainingFootprint {
                graph_bytes,
                ..estimate
            };
            println!(
                "streaming_estimated_bytes={} streaming_graph_bytes={graph_bytes}",
                streaming.total_bytes()?
            );
        }
        if let Some(budget) = budget {
            println!(
                "estimated_within_budget={}",
                budget.select(&[estimate])?.is_some()
            );
        }
        return Ok(());
    }
    let memory = memory::Memory::new()?;
    memory.reset_highs()?;
    let mut adam = if storage != MomentStorage::Dense {
        let ids = model.muon_parameter_ids();
        let muon = args
            .muon
            .then_some((tnsr::training::MuonConfig::default(), ids.as_slice()));
        if args.fused_packed_adamw {
            ResidentAdam::new_fused_packed_with_graph_replay(parameters, groups, muon)?
        } else {
            ResidentAdam::new_packed_with_graph_replay(parameters, groups, muon)?
        }
    } else if args.muon {
        ResidentAdam::new_muon_with_graph_replay(
            parameters,
            groups,
            model.muon_parameter_ids(),
            tnsr::training::MuonConfig::default(),
        )?
    } else {
        ResidentAdam::new_adamw_with_graph_replay(parameters, groups)?
    };
    adam.set_update_batch_size(8)?;
    adam.begin_step()?;
    let mut executor =
        adam.mixed_executor_with_options(&graph, MatMulPrecision::Tf32x3, options)?;
    executor.synchronize()?;
    if args.autotune_matmuls {
        let info = executor.info();
        println!(
            "autotune={}",
            serde_json::json!({
                "reports": info.autotune_reports,
                "local_hits": info.autotune_cache_hits,
                "replacements": info.autotune_replacements,
            })
        );
    }
    if args.native_fp8 {
        println!("native_fp8={:?}", executor.info().fp8);
    }
    ensure!(
        !fused
            || (executor.info().swiglu_pair_backward_regions == depth
                && executor.info().swiglu_pair_forward_regions == depth),
        "incomplete SwiGLU fusion"
    );
    println!(
        "streaming_pairs={} grouped_pairs={} statistics_bytes={}",
        executor.info().streaming_attention_pairs,
        executor.info().streaming_grouped_attention_pairs,
        executor.info().streaming_attention_workspace_bytes
    );
    println!(
        "swiglu_pairs={} f32_mib={} bf16_mib={}",
        executor.info().swiglu_pair_backward_regions,
        executor.info().f32_bytes >> 20,
        executor.info().bf16_bytes >> 20
    );
    println!(
        "reuse_profile={}",
        serde_json::to_string(&executor.info().reuse)?
    );
    println!("setup_s={:.3}", start.elapsed().as_secs_f64());
    let weights = args
        .agent_loss
        .then(|| agent_weights(s, positions, update_positions));
    // Keep the agent's complete token stream fixed when moving rows
    // between gradient accumulation and independent attention lanes.
    let count = if args.agent_loss {
        update_positions
    } else {
        positions
    };
    let ids = (0..=count)
        .map(|i| u32::try_from(((i % config.vocab) * 17 + 3) % config.vocab))
        .collect::<Result<Vec<_>, _>>()?;
    for step in 1..=args.steps {
        let time = Instant::now();
        adam.begin_step()?;
        let mut loss = 0.;
        for acc in 0..args.accumulations.get() {
            let mut inputs = HashMap::new();
            if let Some(weights) = &weights {
                inputs.insert("weights".into(), weights.clone());
            }
            let offset = if args.agent_loss { acc * positions } else { 0 };
            let lane = &ids[offset..=offset + positions];
            let indices = layout.indices(lane[..positions].to_vec(), lane[1..].to_vec())?;
            adam.accumulate_mixed(&mut executor, &graph, inputs, indices)?;
            // The agent reads each weighted contribution. Preserve the original
            // unweighted probe's single read of its repeated microbatch.
            if args.agent_loss || acc + 1 == args.accumulations.get() {
                let value = executor.read(output)?;
                ensure!(value.len() == 1, "expected scalar loss");
                loss += value[0];
            }
        }
        ensure!(loss.is_finite(), "invalid loss");
        let update = adam.step(1.)?;
        executor.synchronize()?;
        let elapsed = time.elapsed().as_secs_f64();
        ensure!(
            update.timestep == step
                && update.gradient_norm.is_finite()
                && update.gradient_norm > 0.,
            "invalid optimizer update"
        );
        let pool = memory.snapshot()?.current_pool;
        println!(
            "step={step} loss={:.5} grad_norm={:.4} seconds={elapsed:.8} tokens_per_s={:.0} pool_used_high_mib={} pool_reserved_high_mib={} kernel_launches={}",
            loss,
            update.gradient_norm,
            update_positions as f64 / elapsed,
            pool.used_high >> 20,
            pool.reserved_high >> 20,
            update.kernel_launches
        );
        if args.fp8_weight_cache {
            let info = &executor.info().fp8;
            println!(
                "fp8_weight_cache_hits={} fp8_weight_cache_misses={}",
                info.weight_cache_hits, info.weight_cache_misses
            );
        }
    }
    Ok(())
}

// Every lane masks the first quarter of its tokens. All supported sequence
// lengths are divisible by four, so each update has exactly 3/4 targets.
fn agent_weights(sequence: usize, positions: usize, update_positions: usize) -> Vec<f32> {
    let scale = 1. / (update_positions / 4 * 3) as f32;
    (0..positions)
        .map(|i| {
            if i % sequence < sequence / 4 {
                0.
            } else {
                scale
            }
        })
        .collect()
}

#[test]
fn agent_loss_normalizes_over_all_lanes_and_accumulations() {
    for batch in [1, 2, 4, 8] {
        let w = agent_weights(128, batch * 128, 8 * 128);
        for lane in w.chunks_exact(128) {
            assert_eq!(&lane[..32], &[0.; 32]);
            assert!(lane[32..].iter().all(|&x| x == 1. / 768.));
        }
        assert!((w.into_iter().map(f64::from).sum::<f64>() * (8 / batch) as f64 - 1.).abs() < 1e-6);
    }
}

/// Exercise the actual weighted pretraining graph and its FFN selector on
/// the host, including a repeated layer with different masks on each pass.
#[test]
fn hybrid_checkpoint_plan_for_weighted_pretraining() -> Result<()> {
    use tnsr::{
        nn::{LayerLoop, RotaryDecoderConfig},
        tensor::TensorExpr,
    };
    let config = tnsr_lm::ModelConfig {
        base: RotaryDecoderConfig {
            vocab: 128,
            width: 128,
            hidden: 256,
            heads: 2,
            layers: 2,
            layer_loop: Some(LayerLoop {
                start: 0,
                end: 1,
                repeats: 2,
            }),
            ..RotaryDecoderConfig::RUST_126M
        },
        attention: tnsr_lm::Attention {
            window: Some(67),
            global_every: Some(2),
            kv_heads: Some(1),
            ..Default::default()
        },
    };
    let model = RotaryDecoder::new(config, 42)?;
    let input = |name| IndexTensor::input(name, vec![1, 192]);
    let loss = model.weighted_loss(
        input("tokens"),
        input("targets"),
        TensorExpr::input("weights", vec![1, 192]),
        ValueDType::BF16,
    )?;
    let mut graph = TensorGraph::new();
    let out = graph.add_expr(&loss, false);
    let graph = graph.with_gradients_with_options(
        out,
        GradientOptions {
            compact_softmax: true,
        },
    );
    for (graph, _) in [
        model.checkpoint_ffn(graph.clone())?,
        model.checkpoint_streaming_blocks(graph.clone(), 1)?,
        model.checkpoint_streaming_blocks(graph, 2)?,
    ] {
        let mut plan = tnsr::ptx::mixed::inspect_training_patterns(
            &graph,
            MixedOptions {
                streaming_attention_layers: 3,
                swiglu_pair_fusion: true,
                incremental_allocation_reuse: true,
                direct_master_bindings: true,
                ..Default::default()
            },
        )?;
        plan.windows.sort_unstable();
        assert_eq!(plan.windows, [67, 67, 192]);
        assert_eq!(plan.swiglu_pairs, 3);
    }
    Ok(())
}
