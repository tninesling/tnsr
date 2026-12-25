//! Structural inspection is separate from tokenizer and runtime qualification.
use super::*;
use serde_json::json;
use std::io::Read;
use tnsr_io::gguf::Header;

pub fn inspect(path: &Path) -> Result<Value> {
    let mut counts = BTreeMap::<String, usize>::new();
    let (spec, container, bytes, cuda_layout) = if path.is_file() {
        let file = fs::File::open(path)?;
        let len = usize::try_from(file.metadata()?.len())?;
        let mut prefix = vec![];
        file.take(64 << 20).read_to_end(&mut prefix)?;
        let header = Header::parse(&prefix, len).context("inspect GGUF (64 MiB header limit)")?;
        if ptq::is_native(&header.metadata) {
            return ptq::inspect(&header, len);
        }
        let shapes = header
            .tensors
            .iter()
            .map(|(k, v)| (k.as_str(), v.shape.as_slice()))
            .collect();
        let (spec, eos) = gguf::specification(&header.metadata, shapes)?;
        let cuda_layout = backend::check_layout(
            spec,
            eos,
            header
                .tensors
                .iter()
                .map(|(k, v)| (k.as_str(), v.shape.as_slice(), v.encoding)),
        )
        .is_ok();
        for tensor in header.tensors.values() {
            *counts.entry(format!("{:?}", tensor.encoding)).or_default() += 1;
        }
        (spec, "gguf", len, cuda_layout)
    } else if path.join("checkpoint.json").try_exists()? {
        let (bundle, identity) = tnsr_io::Bundle::open_with_identity(path)?;
        return Ok(json!({
            "container":"tnsr.safetensors.v1","application":bundle.application,
            "identity":identity,"model_tensors":bundle.model.tensors.len(),
            "training_state":bundle.optimizer.is_some(),"config":bundle.config,
            "inference":"requires application adapter, quantize or export-hf"
        }));
    } else {
        let spec = parse_config(&json(&path.join("config.json"))?)?.0;
        let weights = checked_weights(path, spec)?;
        for tensor in weights.values() {
            *counts.entry(tensor.dtype().to_string()).or_default() += 1;
        }
        (
            spec,
            "huggingface",
            usize::try_from(path.join("model.safetensors").metadata()?.len())?,
            false,
        )
    };
    let c = spec.config;
    let kv = [
        2,
        c.layers,
        spec.kv_heads,
        c.width / c.heads,
        size_of::<f32>(),
    ]
    .into_iter()
    .try_fold(1usize, usize::checked_mul)
    .context("KV size overflow")?;
    Ok(json!({
        "container":container,"weight_file_bytes":bytes,"encodings": counts,
        "architecture": if spec.qkv_bias {"qwen2"} else {"llama"},
        "context":c.max_sequence,"layers":c.layers,"tied_output":spec.tied,
        "kv_heads":spec.kv_heads,"cpu_kv_bytes_per_token":kv,
        "cpu_decoder":"roles validated, tokenizer and payloads require load",
        "cuda_decoder":cfg!(feature = "cuda") && cuda_layout,
        "cuda_layout_supported":cuda_layout,
        "training_state":false
    }))
}
