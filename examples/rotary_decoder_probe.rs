//! Disposable synthetic updates. No corpus, files, or checkpoint writes.
#[path = "transformer_training_bench/memory.rs"]
mod memory;
#[path = "rust_agent/preset.rs"]
mod preset;
use anyhow::{Result, ensure};
use clap::Parser;
use preset::Preset;
use std::{collections::HashMap, time::Instant};
use tnsr::{
    graph::{GradientOptions, TensorGraph},
    nn::RotaryDecoder,
    ptx::{
        mixed::MixedOptions,
        resident::{AdamGroup, ResidentAdam},
    },
    tensor::{IndexTensor, ValueDType},
    tile::MatMulPrecision,
};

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
    #[arg(long, default_value_t = 2)]
    steps: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let s = args.sequence;
    let fused = args.streaming_swiglu;
    let streaming = args.streaming || fused;
    ensure!(args.steps > 0, "steps must be positive");
    ensure!(
        matches!(s, 128 | 256 | 512 | 1024 | 1536)
            || streaming && matches!(s, 2048 | 3072 | 4096)
            || fused && s == 8192,
        "choose 128, 256, 512, 1024 or 1536 tokens. 2048/3072/4096 require streaming and 8192 requires --streaming-swiglu"
    );
    let config = args.model.config();
    let depth = config.effective_layers()?;
    let memory = memory::Memory::new()?;
    memory.reset_highs()?;
    let start = Instant::now();
    let model = RotaryDecoder::new(config, 42)?;
    let input = |name| IndexTensor::input(name, vec![1, s]);
    let loss = model.loss(input("tokens"), input("targets"), ValueDType::BF16)?;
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
    let mut adam = ResidentAdam::new_adamw_with_graph_replay(
        model
            .parameters()
            .iter()
            .map(|(_, p)| {
                (
                    p.parameter.clone(),
                    usize::from(p.parameter.shape().len() == 1),
                )
            })
            .collect(),
        vec![
            AdamGroup {
                weight_decay: 0.1,
                beta2: 0.95,
                ..AdamGroup::new(1e-4)
            },
            AdamGroup {
                beta2: 0.95,
                ..AdamGroup::new(1e-4)
            },
        ],
    )?;
    adam.set_update_batch_size(8)?;
    adam.begin_step()?;
    let mut executor = adam.mixed_executor_with_options(
        &graph,
        MatMulPrecision::Tf32x3,
        MixedOptions {
            swiglu_pair_fusion: fused,
            streaming_attention_layers: if streaming { depth } else { 0 },
            incremental_allocation_reuse: true,
            direct_master_bindings: true,
            ..Default::default()
        },
    )?;
    executor.synchronize()?;
    ensure!(
        !fused
            || (executor.info().swiglu_pair_backward_regions == depth
                && executor.info().swiglu_pair_forward_regions == depth),
        "incomplete SwiGLU fusion"
    );
    println!(
        "streaming_pairs={} statistics_bytes={}",
        executor.info().streaming_attention_pairs,
        executor.info().streaming_attention_workspace_bytes
    );
    println!(
        "swiglu_pairs={} f32_mib={} bf16_mib={}",
        executor.info().swiglu_pair_backward_regions,
        executor.info().f32_bytes >> 20,
        executor.info().bf16_bytes >> 20
    );
    println!("setup_s={:.3}", start.elapsed().as_secs_f64());
    let ids = (0..=s)
        .map(|i| u32::try_from((i * 17 + 3) % config.vocab))
        .collect::<Result<Vec<_>, _>>()?;
    for step in 1..=args.steps {
        let time = Instant::now();
        adam.begin_step()?;
        let indices = HashMap::from([
            ("tokens".into(), ids[..s].to_vec()),
            ("targets".into(), ids[1..].to_vec()),
        ]);
        adam.accumulate_mixed(&mut executor, &graph, HashMap::new(), indices)?;
        let loss = executor.read(output)?;
        ensure!(loss.len() == 1 && loss[0].is_finite(), "invalid loss");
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
            "step={step} loss={:.5} grad_norm={:.4} seconds={elapsed:.8} tokens_per_s={:.0} pool_used_high_mib={} pool_reserved_high_mib={}",
            loss[0],
            update.gradient_norm,
            s as f64 / elapsed,
            pool.used_high >> 20,
            pool.reserved_high >> 20
        );
    }
    Ok(())
}
