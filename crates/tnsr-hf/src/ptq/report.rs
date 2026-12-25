//! Compare the decoded export to the source one row at a time.
use super::*;
use std::collections::HashMap;

#[derive(Default)]
struct Stats {
    tensors: usize,
    elements: usize,
    bytes: usize,
    squared: f64,
    max_abs: f64,
}

impl Stats {
    fn record(&mut self, elements: usize, bytes: usize, squared: f64, max_abs: f64) {
        self.tensors += 1;
        self.elements += elements;
        self.bytes += bytes;
        self.squared += squared;
        self.max_abs = self.max_abs.max(max_abs);
    }

    fn rmse(&self) -> f64 {
        (self.squared / self.elements.max(1) as f64).sqrt()
    }
}

pub(super) fn check(
    source: &TensorMap,
    file: &Gguf,
    policy: WeightPolicy,
    limit: Option<f64>,
) -> Result<Value> {
    ensure!(
        source.len() == file.tensors.len(),
        "wrong GGUF tensor count"
    );
    let mut by_format = HashMap::<WeightFormat, Stats>::new();
    let mut packed = Stats::default();
    let mut errors = BTreeMap::new();
    let mut fallback = Vec::new();
    let mut fallback_bytes = HashMap::<WeightFormat, usize>::new();
    for (name, view) in source {
        let tensor = file
            .tensors
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        let format = policy.for_tensor(name, view.shape());
        ensure!(
            tensor.shape() == view.shape() && tensor.encoding() == Encoding::from(format),
            "{name}: unexpected export layout"
        );
        let stats = by_format.entry(format).or_default();
        let bytes = tensor.data().len();
        if format == WeightFormat::F32 {
            ensure!(
                tensor.data() == view.data(),
                "{name}: dense weight mismatch"
            );
            stats.record(bytes / 4, bytes, 0., 0.);
            let requested = policy.requested(name);
            if requested != WeightFormat::F32 && view.shape().len() == 2 {
                fallback.push(name);
                *fallback_bytes.entry(requested).or_default() += bytes;
            }
            continue;
        }
        let [rows, cols] = *view.shape() else {
            anyhow::bail!("expected matrix {name}");
        };
        let mut error = 0.;
        let mut peak = 0_f64;
        for (i, row) in view.data().chunks_exact(cols * 4).enumerate() {
            let actual = tensor.row(i)?;
            ensure!(actual.len() == cols, "{name}: incorrect decoded width");
            for (&bytes, y) in row.as_chunks::<4>().0.iter().zip(actual) {
                let delta = f64::from(f32::from_le_bytes(bytes)) - f64::from(y);
                error += delta * delta;
                peak = peak.max(delta.abs());
            }
        }
        let count = rows * cols;
        let rmse = (error / count as f64).sqrt();
        if let Some(max) = limit {
            ensure!(rmse <= max, "{name}: weight RMSE {rmse} exceeds {max}");
        }
        errors.insert(
            name,
            json!({"format":format,"rmse":rmse,"max_abs":peak,"bytes":bytes}),
        );
        stats.record(count, bytes, error, peak);
        packed.record(count, bytes, error, peak);
    }
    ensure!(
        policy == WeightPolicy::F32 || packed.elements > 0,
        "no matrices eligible for {policy:?}"
    );
    let dense: usize = by_format.values().map(|s| s.elements * 4).sum();
    let stored: usize = by_format.values().map(|s| s.bytes).sum();
    let breakdown: HashMap<_, _> = by_format
        .iter()
        .map(|(format, s)| {
            (
                format,
                json!({"tensors":s.tensors,"elements":s.elements,"payload_bytes":s.bytes,
                        "rmse":s.rmse(),"max_abs":s.max_abs}),
            )
        })
        .collect();
    Ok(json!({
        "fp32_bytes":dense,"payload_bytes":stored,"packed_elements":packed.elements,
        "packed_matrices":packed.tensors,"fp32_fallback_matrices":fallback,
        "fp32_fallback_bytes":fallback_bytes.values().sum::<usize>(),
        "fallback_bytes_by_format":fallback_bytes,"by_format":breakdown,
        "rmse":packed.rmse(),"max_abs":packed.max_abs,"per_matrix":errors
    }))
}
