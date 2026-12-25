//! Compare the decoded export to the source one row at a time.
use super::*;

pub(super) fn check(
    source: &TensorMap,
    file: &Gguf,
    policy: Quantization,
    limit: Option<f64>,
) -> Result<Value> {
    ensure!(
        source.len() == file.tensors.len(),
        "wrong GGUF tensor count"
    );
    let mut dense = 0usize;
    let mut stored = 0usize;
    let mut packed = 0usize;
    let mut squared = 0.;
    let mut max_abs = 0_f64;
    let mut errors = BTreeMap::new();
    let mut fallback = Vec::new();
    for (name, view) in source {
        let tensor = file
            .tensors
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        let encoding = policy.encoding(view.shape());
        ensure!(
            tensor.shape() == view.shape() && tensor.encoding() == encoding,
            "{name}: unexpected export layout"
        );
        dense += view.data().len();
        stored += tensor.data().len();
        if encoding == Encoding::F32 {
            ensure!(
                tensor.data() == view.data(),
                "{name}: dense weight mismatch"
            );
            if policy != Quantization::F32 && view.shape().len() == 2 {
                fallback.push(name);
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
            json!({"rmse":rmse,"max_abs":peak,"bytes":tensor.data().len()}),
        );
        squared += error;
        max_abs = max_abs.max(peak);
        packed += count;
    }
    ensure!(
        policy == Quantization::F32 || packed > 0,
        "no matrices eligible for {policy:?}"
    );
    Ok(json!({
        "fp32_bytes":dense,"payload_bytes":stored,"packed_elements":packed,
        "packed_matrices":errors.len(),"fp32_fallback_matrices":fallback,
        "rmse":if packed == 0 { 0. } else { (squared / packed as f64).sqrt() },
        "max_abs":max_abs,"per_matrix":errors
    }))
}
