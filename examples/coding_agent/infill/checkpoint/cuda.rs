//! Exercise the trainer's actual sampler, weighted loss, and resident Adam.
//! Only the GPT width and depth are reduced to keep the fixture small.
use super::super::{corpus::Corpus, rate};
use super::*;
use tnsr::{
    graph::{GradientOptions, TensorGraph},
    ptx::{
        PtxReductionMode,
        resident::{AdamGroup, ResidentAdam},
    },
    tensor::{Input, TensorExpr},
};

fn tiny() -> Gpt {
    Gpt::new(GptConfig {
        vocab_size: VOCAB,
        max_sequence_length: LEN,
        embed_dim: 8,
        num_heads: 1,
        feed_forward_dim: 16,
        num_layers: 1,
        layer_norm_epsilon: 1e-5,
    })
}

fn save_legacy(dir: &Path, gpt: &Gpt, adam: &ResidentAdam, state: &State) -> Result<()> {
    let mut moments = adam.moments()?;
    let mut params = NamedParameters::default();
    for (name, p) in gpt.named_parameters() {
        let m = moments
            .remove(&p.id())
            .context("missing resident moments")?;
        for (group, data) in [
            ("model", p.values()?),
            ("first", m.first),
            ("second", m.second),
        ] {
            params.insert(
                format!("{group}.{name}"),
                data,
                p.shape().clone(),
                group.into(),
            )?;
        }
    }
    params.save(dir, json!({"format":"rust-infill-v1", "state":state}))
}

#[test]
#[ignore = "requires a CUDA device"]
fn infill_cuda_next_step_restart_parity() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let legacy = tmp.path().join("legacy");
    let native = tmp.path().join("native");
    let train = tmp.path().join("train.bin");
    // Distinct non-padding tokens avoid order-dependent embedding scatters.
    // A sampled window consumes at most 188 context + 64 missing bytes.
    std::fs::write(&train, (1..=255u8).chain([1]).collect::<Vec<_>>())?;
    let corpus = Corpus::read(&train)?;
    let fingerprint = [corpus.fingerprint(); 2];
    let run = |restart: Option<&Path>| -> Result<(f32, f64, Bundle)> {
        let gpt = tiny();
        let (gpt, mut state, moments) = if let Some(dir) = restart {
            let bundle = if tnsr_io::is_bundle(dir)? {
                Bundle::resume(dir, APPLICATION)?
            } else {
                split(dir, &gpt)?
            };
            let (gpt, state, moments) = restore(&bundle, gpt)?;
            assert_eq!(state.step, 1);
            assert_eq!(state.corpus, fingerprint);
            (gpt, state, Some(moments))
        } else {
            let state = State {
                corpus: fingerprint,
                batch: 1,
                step: 0,
                steps: 2,
                validation: 0.,
                lr: 0.0003,
            };
            (gpt, state, None)
        };
        let parameters = gpt
            .named_parameters()
            .into_iter()
            .map(|(_, p)| (p, 0))
            .collect();
        let mut group = AdamGroup::new(state.lr);
        group.beta2 = 0.95;
        let mut adam = ResidentAdam::new_with_graph_replay(parameters, vec![group])?;
        if let Some(moments) = moments {
            adam.restore_moments(state.step, &moments)?;
        }
        let mut exec = adam.executor_with_reduction_mode(PtxReductionMode::DeterministicTree)?;
        let input = |name| Input::new(name, vec![state.batch, LEN]);
        let weights = TensorExpr::from(input("weights"));
        let nll = gpt
            .forward(input("tokens"))
            .indexed_cross_entropy(input("targets"));
        let loss = (nll * weights.clone()).reduce_sum(1).reduce_sum(0)
            / weights.reduce_sum(1).reduce_sum(0);
        let mut graph = TensorGraph::new();
        let node = graph.add_expr(&loss, false);
        let graph = graph.with_gradients_with_options(
            node,
            GradientOptions {
                compact_softmax: true,
            },
        );
        let mut batch = |adam: &mut ResidentAdam, seed, validation| -> Result<f32> {
            adam.begin_step()?;
            adam.accumulate(
                &mut exec,
                &graph,
                corpus.batch(state.batch, seed, validation)?,
            )?;
            let loss = exec.get_value(node).context("missing loss")?[0];
            assert!(loss.is_finite());
            Ok(loss)
        };
        if state.step == 0 {
            adam.set_learning_rate(0, rate(1, state.steps, state.lr))?;
            batch(&mut adam, 1, false)?;
            state.step = adam.step(1.)?.timestep;
            assert_eq!(state.step, 1);
            // As in training, a validation pass leaves gradients to discard.
            state.validation = batch(&mut adam, 0, true)?;
            save_legacy(&legacy, &gpt, &adam, &state)?;
            save(&native, &gpt, &adam, &state)?;
        }
        let next = state.step + 1;
        adam.set_learning_rate(0, rate(next, state.steps, state.lr))?;
        let loss = batch(&mut adam, u64::try_from(next)?, false)?;
        let status = adam.step(1.)?;
        assert_eq!(status.timestep, 2);
        assert!(status.gradient_norm.is_finite() && status.gradient_norm > 0.);
        state.step = status.timestep;
        Ok((
            loss,
            status.gradient_norm,
            capture(&gpt, adam.moments()?, &state)?,
        ))
    };
    let (loss, norm, expected) = run(None)?;
    for path in [&legacy, &native] {
        let (actual_loss, actual_norm, actual) = run(Some(path))?;
        assert_eq!(loss.to_bits(), actual_loss.to_bits(), "{path:?} loss");
        assert_eq!(
            norm.to_bits(),
            actual_norm.to_bits(),
            "{path:?} gradient norm"
        );
        assert_eq!(expected.state, actual.state);
        for (a, b) in [
            (&expected.model, &actual.model),
            (
                expected.optimizer.as_ref().unwrap(),
                actual.optimizer.as_ref().unwrap(),
            ),
        ] {
            assert_eq!(a.layout, b.layout);
            for (name, tensor) in &a.tensors {
                assert!(
                    tensor.data() == b.tensors[name].data(),
                    "{path:?} {name} differs"
                );
            }
        }
    }
    Ok(())
}
