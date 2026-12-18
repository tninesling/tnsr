use super::policy::{DONE, END, Example};
use anyhow::{Context, Result, ensure};
use std::time::{Duration, Instant};
use tnsr::data::DataLoader;
use tnsr::graph::TensorGraph;
use tnsr::nn::Gpt;
use tnsr::optimizer::Adam;
use tnsr::tensor::Input;
use tnsr::{Executor, Runtime};

#[derive(Default)]
struct Rows {
    tokens: Vec<f32>,
    targets: Vec<f32>,
    mask: Vec<f32>,
}

impl Rows {
    fn push(&mut self, mut prompt: Vec<u16>, response: &[u16], width: usize, start: usize) {
        let first = prompt.len() - 1;
        prompt.extend_from_slice(response);
        let end = prompt.len() - 1;
        prompt.resize(width + 1, 0);
        self.tokens
            .extend(prompt[..width].iter().copied().map(f32::from));
        self.targets
            .extend(prompt[start + 1..].iter().copied().map(f32::from));
        self.mask
            .extend((start..width).map(|i| f32::from((first..end).contains(&i))));
    }
}

pub fn run(
    gpt: &Gpt,
    runtime: &mut Runtime,
    examples: &[Example],
    epochs: usize,
    batch_size: usize,
    lr: f32,
    full_logits: bool,
) -> Result<()> {
    ensure!(
        lr.is_finite() && lr > 0.0,
        "expected positive finite learning rate"
    );
    let n = examples.len() * 2;
    ensure!(
        epochs > 0 && batch_size > 0,
        "epochs and batch size must be positive"
    );
    let batch_size = batch_size.min(n);
    let width = examples
        .iter()
        .map(|e| e.problem.prompt_len(&e.problem.before) + e.after.len())
        .max()
        .context("empty dataset")?;
    // Skip positions masked in every row, retaining the complete attention context.
    let start = if full_logits {
        0
    } else {
        examples
            .iter()
            .flat_map(|e| [&e.problem.before, &e.after].map(|s| e.problem.prompt_len(s) - 1))
            .min()
            .context("empty dataset")?
    };
    let projected = width - start;
    let mut rows = Rows::default();
    for e in examples {
        let mut response: Vec<_> = e.after.bytes().map(u16::from).collect();
        response.push(END);
        rows.push(e.problem.prompt(&e.problem.before), &response, width, start);
        rows.push(e.problem.prompt(&e.after), &[DONE], width, start);
    }
    let mut loader = DataLoader::new(n)
        .with("tokens", &rows.tokens, width)
        .with("targets", &rows.targets, projected)
        .with("mask", &rows.mask, projected)
        .batch_size(batch_size)
        .shuffle(42)
        .pad_last();
    let input = |name| Input::new(name, vec![batch_size, projected]);
    let tokens = Input::new("tokens", vec![batch_size, width]);
    let losses = gpt
        .forward_with_logits_from(tokens, start)
        .indexed_cross_entropy(input("targets"));
    let mask = tnsr::tensor::TensorExpr::from(input("mask"));
    let loss =
        (losses * mask.clone()).reduce_sum(1).reduce_sum(0) / mask.reduce_sum(1).reduce_sum(0);
    let graph: TensorGraph<f32> = loss.into();
    let node = *graph.toposort().last().context("empty training graph")?;
    let graph = graph.with_gradients(node);
    let mut optimizer = Adam::new(lr);
    let supervised = rows.mask.iter().filter(|&&m| m > 0.).count();
    println!(
        "rows={n} width={width} projected={projected} supervised={supervised}/{}",
        rows.tokens.len()
    );
    let start = Instant::now();
    let mut execute = Duration::ZERO;
    let mut update = Duration::ZERO;
    for epoch in 1..=epochs {
        let mut sum = 0.0;
        for batch in loader.iter()? {
            let inputs = batch.into_inputs();
            let count: f32 = inputs["mask"].iter().sum();
            let now = Instant::now();
            runtime.execute(&graph, inputs)?;
            let value = runtime.get_value(node).context("missing training loss")?[0];
            ensure!(value.is_finite(), "nonfinite loss in epoch {epoch}");
            sum += value * count;
            execute += now.elapsed();
            let now = Instant::now();
            optimizer.step(&graph, &runtime.get_gradients(&graph));
            update += now.elapsed();
        }
        if epoch == 1 || epoch % 10 == 0 || epoch == epochs {
            println!("epoch={epoch} action_loss={:.5}", sum / supervised as f32);
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "seconds={seconds:.3} execute_and_loss_s={:.3} gradients_and_adam_s={:.3} action_tokens_per_s={:.0}",
        execute.as_secs_f64(),
        update.as_secs_f64(),
        supervised as f64 * epochs as f64 / seconds
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teacher_forcing_masks_prompt_and_padding_and_keeps_terminators() {
        let mut rows = Rows::default();
        rows.push(vec![1, 2, 3, 4], &[10, 11, END], 7, 2);
        rows.push(vec![1, 2, 3], &[DONE], 7, 2);
        assert_eq!(
            &rows.tokens[..7],
            &[1., 2., 3., 4., 10., 11., f32::from(END)]
        );
        assert_eq!(&rows.targets[..5], &[4., 10., 11., f32::from(END), 0.]);
        assert_eq!(rows.targets[5], f32::from(DONE));
        assert_eq!(rows.mask, [0., 1., 1., 1., 0., 1., 0., 0., 0., 0.]);
    }
}
