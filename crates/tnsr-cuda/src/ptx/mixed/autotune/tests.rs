use super::*;
use crate::ptx::{
    mixed::test_decoder::{Config, synthetic},
    resident::{AdamGroup, ResidentAdam},
};
use std::time::Instant;

fn same(x: &[f32], y: &[f32]) {
    assert_eq!(x.len(), y.len());
    for (index, (&a, &b)) in x.iter().zip(y).enumerate() {
        assert!(
            a.is_finite() && a.to_bits() == b.to_bits(),
            "element {index}: {a} vs {b}"
        );
    }
}

#[test]
#[ignore = "requires exclusive GPU access"]
fn autotune_decoder_replay() -> Result<()> {
    replay(true)
}

#[test]
#[ignore = "requires exclusive GPU access"]
fn autotune_decoder_gemm_only() -> Result<()> {
    replay(false)
}

fn replay(softmax: bool) -> Result<()> {
    let config = Config {
        width: 256,
        layers: 2,
        heads: 4,
        hidden: 683,
        sequence: 512,
        batch: 8,
        vocab: 4096,
        epsilon: 1e-5,
        learning_rate: 1e-4,
        max_grad_norm: 1.,
    };
    let models = [synthetic(config.clone()), synthetic(config.clone())];
    let graphs = models
        .iter()
        .map(|m| {
            m.training_graph_with_options(crate::graph::GradientOptions {
                compact_softmax: true,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut owners = models
        .iter()
        .map(|m| {
            ResidentAdam::new_with_graph_replay(
                m.parameters
                    .iter()
                    .map(|(_, p)| (p.parameter.clone(), 0))
                    .collect(),
                vec![AdamGroup::new(1e-4)],
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let mut executors = vec![];
    for (i, owner) in owners.iter_mut().enumerate() {
        owner.set_update_batch_size(8)?;
        owner.begin_step()?;
        let enabled = i == 1;
        let policy = MixedOptions {
            autotune_matmuls: enabled,
            autotune_softmax: enabled && softmax,
            attention_softmax_fusion: true,
            attention_softmax_backward_fusion: true,
            physical_order_casts: true,
            incremental_allocation_reuse: true,
            direct_master_bindings: true,
            indexed_loss_cooperative_ordered_forward: true,
            indexed_loss_cooperative_ordered_backward: true,
            ..Default::default()
        };
        let start = Instant::now();
        let e = owner.mixed_executor_with_options(&graphs[i].0, MatMulPrecision::Tf32x3, policy)?;
        let info = e.info();
        println!(
            "tuned={enabled} setup={:.3}s hits={} replacements={} reports={:#?}",
            start.elapsed().as_secs_f64(),
            info.autotune_cache_hits,
            info.autotune_replacements,
            info.autotune_reports
        );
        assert_eq!(info.autotune_reports.is_empty(), !enabled);
        if enabled {
            assert!(info.autotune_cache_hits > 0);
            let qualified = |s: &str| s.contains("verified=") || s.ends_with("retained disk=hit");
            for dtype in ["BF16", "F32"] {
                assert!(
                    info.autotune_reports
                        .iter()
                        .any(|s| s.contains(&format!("-> {dtype} ")) && qualified(s))
                );
            }
            assert_eq!(
                info.autotune_reports
                    .iter()
                    .filter(|s| s.contains("softmax") && qualified(s))
                    .count(),
                if softmax { 2 } else { 0 }
            );
        }
        assert!(info.replay);
        executors.push(e);
    }
    let mut timings = [vec![], vec![]];
    for round in 0..44 {
        let mut feeds = config.feeds()?;
        for values in feeds.values_mut() {
            for v in values {
                *v = (*v + round) % 4096;
            }
        }
        let mut stats = vec![];
        for i in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
            let inputs = feeds.clone();
            let begin = Instant::now();
            if round > 0 {
                owners[i].begin_step()?;
            }
            owners[i].accumulate_mixed(&mut executors[i], &graphs[i].0, HashMap::new(), inputs)?;
            let step = owners[i].step(1.)?;
            executors[i].synchronize()?;
            if round >= 4 {
                timings[i].push(begin.elapsed().as_secs_f64() * 1000.);
            }
            stats.push((
                step.timestep,
                step.gradient_norm.to_bits(),
                step.gradient_scale.to_bits(),
            ));
        }
        assert_eq!(stats[0], stats[1]);
        if round == 0 || round == 43 {
            same(
                &executors[0].read(graphs[0].1)?,
                &executors[1].read(graphs[1].1)?,
            );
            let grads = [owners[0].gradients()?, owners[1].gradients()?];
            let moments = [owners[0].moments()?, owners[1].moments()?];
            for ((name, a), (name2, b)) in
                models[0].parameters.iter().zip(models[1].parameters.iter())
            {
                assert_eq!(name, name2);
                let (a, b) = (&a.parameter, &b.parameter);
                same(&grads[0][&a.id()], &grads[1][&b.id()]);
                same(&a.values()?, &b.values()?);
                same(&moments[0][&a.id()].first, &moments[1][&b.id()].first);
                same(&moments[0][&a.id()].second, &moments[1][&b.id()].second);
            }
        }
    }
    println!("STEP_MS {timings:?}");
    Ok(())
}
