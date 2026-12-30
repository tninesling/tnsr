//! Shared backend selection for local generation and the HTTP service.
use crate::Model;
#[cfg(feature = "cuda")]
use anyhow::Context;
use anyhow::{Result, ensure};
use std::path::Path;
use tnsr_inference::TokenSession;
use tnsr_io::gguf::Encoding;
use tnsr_lm::ModelSpec;

#[derive(clap::Args)]
pub struct SessionArgs {
    /// Run the packed Qwen2 GGUF decoder on CUDA. Never fall back to CPU.
    #[arg(long)]
    cuda: bool,
    /// CUDA context in tokens, including prompt and completion.
    #[arg(long, default_value_t = 8192, requires = "cuda")]
    context: usize,
    /// Leave this much CUDA device memory free, in MiB.
    #[arg(long, default_value_t = 1024, requires = "cuda")]
    reserve_mib: usize,
}

impl SessionArgs {
    pub fn backend(&self) -> &'static str {
        if self.cuda { "cuda" } else { "cpu" }
    }

    pub fn load(&self, path: &Path) -> Result<(Model, Box<dyn TokenSession>)> {
        if self.cuda {
            #[cfg(not(feature = "cuda"))]
            anyhow::bail!("--cuda requires a build with --features cuda");

            #[cfg(feature = "cuda")]
            {
                ensure!(self.context > 0, "--context must be positive");
                let reserve_bytes = self
                    .reserve_mib
                    .checked_mul(1 << 20)
                    .context("--reserve-mib overflows the device memory budget")?;
                ensure!(path.is_file(), "--cuda requires a packed Qwen2 GGUF file");
                let model = Model::load(path)?;
                let session = model.cuda_session(self.context, reserve_bytes)?;
                return Ok((model, Box::new(session)));
            }
        }
        let model = Model::load(path)?;
        let session = model.session();
        Ok((model, Box::new(session)))
    }
}

// Both callers have already checked every GGUF role and shape against the
// architecture. Inspect checks the header only. Load also qualifies the
// complete tokenizer and template before allowing a session.
pub(super) fn check_layout<'a>(
    spec: ModelSpec,
    eos: u32,
    tensors: impl IntoIterator<Item = (&'a str, &'a [usize], Encoding)>,
) -> Result<()> {
    let c = spec.config;
    ensure!(
        spec.qkv_bias && !spec.tied && c.layer_loop.is_none() && c.vocab == 152064 && eos == 151645,
        "CUDA requires an untied Qwen2 GGUF with Q/K/V biases and the qualified vocabulary"
    );
    ensure!(
        c.width <= 8192
            && c.width.is_multiple_of(256)
            && c.hidden <= 65536
            && c.hidden.is_multiple_of(256)
            && c.layers <= 1024
            && c.heads > 0
            && c.width / c.heads <= 128,
        "unsupported CUDA decoder dimensions"
    );
    for (name, shape, encoding) in tensors {
        ensure!(
            matches!(
                (shape, encoding),
                ([_], Encoding::F32) | ([_, _], Encoding::Q4K | Encoding::Q6K)
            ),
            "unsupported CUDA tensor {name}: {shape:?} {encoding:?}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
impl Model {
    /// Upload packed GGUF projections and allocate a bounded KV cache.
    pub fn cuda_session(
        &self,
        capacity: usize,
        reserve_bytes: usize,
    ) -> Result<tnsr_inference::CudaSession> {
        self.cuda_plan(capacity)?.upload(reserve_bytes)
    }

    /// Bind the model without creating a CUDA context or loading a driver.
    pub fn cuda_plan(&self, capacity: usize) -> Result<tnsr_inference::CudaPlan<'_>> {
        use std::collections::BTreeMap;
        use tnsr_inference::{CudaPlan, PackedFormat, PackedMatrix};

        let (spec, tensors) = self
            .packed
            .as_ref()
            .context("CUDA requires an untied Qwen2 GGUF with Q/K/V biases")?;
        ensure!(
            (1..=spec.config.max_sequence).contains(&capacity),
            "CUDA context must be in 1..={}",
            spec.config.max_sequence
        );
        check_layout(
            *spec,
            self.eos,
            tensors
                .iter()
                .map(|(name, t)| (name.as_str(), t.shape(), t.encoding())),
        )?;
        let mut matrices = BTreeMap::<_, Vec<_>>::new();
        let mut vectors = BTreeMap::<_, Vec<_>>::new();
        for role in spec.bindings()? {
            let name = role.gguf;
            let tensor = tensors
                .get(&name)
                .with_context(|| format!("missing {name}"))?;
            if let &[rows, cols] = tensor.shape() {
                let format = match tensor.encoding() {
                    Encoding::Q4K => PackedFormat::Q4K,
                    Encoding::Q6K => PackedFormat::Q6K,
                    other => anyhow::bail!("unsupported CUDA matrix {name}: {other:?}"),
                };
                matrices.entry(role.target).or_default().push(PackedMatrix {
                    rows,
                    cols,
                    format,
                    data: tensor.data(),
                });
            } else {
                vectors
                    .entry(role.target)
                    .or_default()
                    .push(tensor.to_f32()?);
            }
        }
        CudaPlan::new(spec.config, spec.kv_heads, matrices, vectors, capacity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Options {
        #[command(flatten)]
        session: SessionArgs,
    }

    #[test]
    fn cuda_options_are_explicit() {
        assert_eq!(Options::parse_from(["cli"]).session.backend(), "cpu");
        assert!(Options::try_parse_from(["cli", "--context", "4096"]).is_err());
        assert!(Options::try_parse_from(["cli", "--reserve-mib", "0"]).is_err());
        let args = Options::parse_from(["cli", "--cuda"]).session;
        assert_eq!(
            (args.backend(), args.context, args.reserve_mib),
            ("cuda", 8192, 1024)
        );
        #[cfg(not(feature = "cuda"))]
        assert!(
            args.load(Path::new("missing"))
                .err()
                .unwrap()
                .to_string()
                .contains("--features cuda")
        );
        #[cfg(feature = "cuda")]
        for (arg, invalid, expected) in [
            ("--context", "0".to_owned(), "positive"),
            ("--reserve-mib", usize::MAX.to_string(), "overflows"),
        ] {
            let args = Options::parse_from(["cli", "--cuda", arg, &invalid]).session;
            assert!(
                args.load(Path::new("missing"))
                    .err()
                    .unwrap()
                    .to_string()
                    .contains(expected)
            );
        }
    }

    #[test]
    fn cuda_gguf_tensor_policy() -> Result<()> {
        let spec = ModelSpec {
            config: tnsr_nn::RotaryDecoderConfig {
                vocab: 152064,
                layers: 28,
                width: 3584,
                hidden: 18944,
                head_dim: None,
                heads: 28,
                layer_loop: None,
                max_sequence: 131072,
                theta: 1e6,
                epsilon: 1e-6,
            },
            kv_heads: 4,
            tied: false,
            qkv_bias: true,
        };
        let roles = spec.bindings()?;
        let tensors = roles.iter().map(|role| {
            let encoding = match (role.gguf.as_str(), role.shape.len()) {
                (_, 1) => Encoding::F32,
                ("output.weight", _) => Encoding::Q6K,
                _ => Encoding::Q4K,
            };
            (role.gguf.as_str(), role.shape.as_slice(), encoding)
        });
        check_layout(spec, 151645, tensors.clone())?;
        assert!(check_layout(ModelSpec { tied: true, ..spec }, 151645, tensors.clone()).is_err());
        assert!(
            check_layout(
                ModelSpec {
                    qkv_bias: false,
                    ..spec
                },
                151645,
                tensors.clone()
            )
            .is_err()
        );
        assert!(check_layout(spec, 0, tensors).is_err());
        let bad = [("output.weight", [152064, 3584].as_slice(), Encoding::Q5K)];
        let err = check_layout(spec, 151645, bad).unwrap_err().to_string();
        assert!(err.contains("output.weight") && err.contains("Q5K"));
        assert!(
            check_layout(
                spec,
                151645,
                [("output_norm.weight", [3584].as_slice(), Encoding::F16)]
            )
            .is_err()
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires an idle CUDA device and TNSR_QWEN_GGUF"]
    fn qwen_cuda_split_matches_prefill() -> Result<()> {
        let path = std::env::var_os("TNSR_QWEN_GGUF").context("expected TNSR_QWEN_GGUF")?;
        let model = Model::load(Path::new(&path))?;
        let mut gpu = model.cuda_session(520, 1 << 30)?;
        let ids: Vec<u32> = (0..520).map(|i| (i * 317) % 150000).collect();
        // The final eight-token prefill chunk uses the full attention scan.
        // Appending from position 511 crosses the split threshold one token at a time.
        let expected = gpu.prefill(&ids)?;
        gpu.reset();
        gpu.prefill(&ids[..511])?;
        let mut actual = Vec::new();
        for id in &ids[511..] {
            actual = gpu.append(std::slice::from_ref(id))?;
        }
        assert_eq!(expected.len(), 152064);
        assert_eq!(expected.len(), actual.len());
        for (i, (&a, &b)) in expected.iter().zip(&actual).enumerate() {
            assert!((a - b).abs() <= 0.01, "logit {i}: full {a}, split {b}");
        }
        let best = |scores: &[f32]| {
            scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(id, _)| id)
        };
        assert_eq!(best(&expected), best(&actual));
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires an idle CUDA device and TNSR_QWEN_GGUF"]
    fn qwen_cuda_cache_matches_cpu() -> Result<()> {
        fn compare(reference: &[f32], actual: &[f32]) {
            assert_eq!(reference.len(), 152064);
            assert_eq!(reference.len(), actual.len());
            for (i, (&a, &b)) in reference.iter().zip(actual).enumerate() {
                assert!((a - b).abs() <= 0.01, "logit {i}: CPU {a}, CUDA {b}");
            }
        }
        let path = std::env::var_os("TNSR_QWEN_GGUF").context("expected TNSR_QWEN_GGUF")?;
        let model = Model::load(Path::new(&path))?;
        let prompt =
            model.render(&[("user".into(), "What is 2+2? Reply with one digit.".into())])?;
        let ids = model.encode(&prompt)?;
        assert_eq!(ids.len(), 41);
        let mut cpu = model.session();
        let mut gpu = model.cuda_session(ids.len() + 2, 1 << 30)?;
        let initial = cpu.prefill(&ids)?;
        compare(&initial, &gpu.prefill(&ids)?);
        compare(&cpu.append(&[19])?, &gpu.append(&[19])?);
        assert!(gpu.append(&[1, 2]).is_err());
        assert!(gpu.append(&[152064]).is_err());
        assert_eq!(gpu.position(), ids.len() + 1);
        compare(&cpu.append(&[198])?, &gpu.append(&[198])?);
        compare(&initial, &gpu.prefill(&ids)?);
        assert_eq!(gpu.position(), ids.len());
        compare(&cpu.prefill(&ids[..32])?, &gpu.prefill(&ids[..32])?);
        let mut changed = ids.clone();
        changed[27] = 18;
        compare(&cpu.prefill(&changed)?, &gpu.prefill(&changed)?);
        gpu.reset();
        assert_eq!(gpu.position(), 0);
        compare(&initial, &gpu.prefill(&ids)?);
        Ok(())
    }
}
