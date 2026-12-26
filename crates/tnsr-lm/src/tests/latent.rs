use super::*;

fn config(rank: usize) -> ModelConfig {
    ModelConfig {
        base: RotaryDecoderConfig {
            layers: 1,
            ..tiny()
        },
        attention: Attention {
            mla_rank: Some(rank),
            ..Default::default()
        },
    }
}

#[test]
fn latent_sizes_and_archives() -> Result<()> {
    for (rank, parameters) in [(128, 216_767_744), (256, 222_668_288)] {
        let cfg = ModelConfig {
            base: Preset::M250.config(),
            ..config(rank)
        };
        assert_eq!(cfg.parameter_count()?, parameters);
        assert_eq!(cfg.kv_elements(8192)?, 8192 * 18 * (rank + 32));
        let restored: ModelConfig = serde_json::from_value(serde_json::to_value(cfg)?)?;
        assert_eq!(restored.attention, cfg.attention);
        assert_eq!(restored.checkpoint_version(), 3);
    }
    let cfg = config(8);
    let model = Decoder::new(cfg, 7)?;
    assert_eq!(model.muon_parameter_ids().len(), 6);
    let params = model.parameters().clone();
    assert!(Decoder::from_parameters(config(4), params.clone()).is_err());
    Decoder::from_parameters(cfg, params)?;
    assert!(config(0).parameter_count().is_err());
    assert!(config(17).parameter_count().is_err());
    let mut bad = cfg;
    bad.base.head_dim = Some(2);
    assert!(bad.parameter_count().is_err());
    bad = cfg;
    bad.attention.kv_heads = Some(1);
    assert!(bad.parameter_count().is_err());
    Ok(())
}

#[test]
fn latent_weighted_loss_and_replay_preserve_gradients() -> Result<()> {
    let mut cfg = config(8);
    cfg.attention.window = Some(2);
    let model = Decoder::new(cfg, 17)?;
    let tokens = IndexTensor::constant(vec![1, 2, 1, 4], vec![1, 4])?;
    let weights = Tensor::constant(vec![0., 0.25, 0.5, 0.25], vec![1, 4]);
    let chunks = [
        IndexTensor::constant(vec![2, 1], vec![2])?,
        IndexTensor::constant(vec![4, 3], vec![2])?,
    ];
    for precision in [ValueDType::F32, ValueDType::BF16] {
        let loss =
            model.chunked_weighted_loss(tokens.clone(), &chunks, weights.clone(), precision)?;
        let mut graph = TensorGraph::new();
        let out = graph.add_expr(&loss, false);
        let graph = graph.with_gradients_with_options(
            out,
            GradientOptions {
                compact_softmax: true,
            },
        );
        let mut cpu = SimpleExecutor::new();
        cpu.execute(&graph, HashMap::new())?;
        let gradients = cpu.get_gradients(&graph);
        for (name, p) in model.parameters().iter() {
            let g = &gradients[&p.parameter.id()];
            assert!(
                g.iter().all(|x| x.is_finite()) && g.iter().any(|&x| x != 0.),
                "{precision:?} {name}"
            );
        }
        for replay_attention in [false, true] {
            let policy = ActivationPolicy {
                checkpoint_blocks: std::num::NonZeroUsize::new(1),
                replay_attention,
                ..Default::default()
            };
            let replay = policy.apply_with_logits(&model, graph.clone(), true)?.0;
            let mut exec = SimpleExecutor::new();
            exec.execute(&replay, HashMap::new())?;
            assert_eq!(cpu.get_value(out), exec.get_value(out));
            assert_eq!(gradients, exec.get_gradients(&replay));
        }
    }
    Ok(())
}
