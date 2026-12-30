//! Length-aware batches. A prompt has one owner until the first generated
//! action. Subsequent KV writes and callbacks are private to each request.
use anyhow::{Result, ensure};
use tnsr_core::parameters::NamedParameters;
use tnsr_cuda::ptx::rotary::{Config, RotaryDevice};
use tnsr_nn::RotaryDecoderConfig;

pub struct CudaDecoder {
    device: RotaryDevice,
    capacity: usize,
    batch: usize,
    vocab: usize,
}

impl CudaDecoder {
    /// Bound cache allocation by the run's actual context, which may be
    /// much shorter than the checkpoint's maximum RoPE sequence.
    pub fn new(
        c: RotaryDecoderConfig,
        params: &NamedParameters,
        kv_heads: usize,
        windows: &[Option<usize>],
        batch: usize,
        capacity: usize,
    ) -> Result<Self> {
        c.parameter_count_with_kv_heads(kv_heads)?;
        ensure!(
            (1..=c.max_sequence).contains(&capacity)
                && windows.len() == c.effective_layers()?
                && !windows.contains(&Some(0)),
            "invalid CUDA decoder context or windows"
        );
        let order = c
            .layer_order()?
            .into_iter()
            .zip(windows)
            .map(|(i, w)| (i, w.unwrap_or(capacity)))
            .collect();
        let angles: Vec<f32> = super::rotation_table(c, capacity)?
            .into_iter()
            .flat_map(|(sin, cos)| [sin, cos])
            .collect();
        let device = RotaryDevice::with_query_width(
            Config {
                width: c.width,
                hidden: c.hidden,
                heads: c.heads,
                kv_heads,
                vocab: c.vocab,
                capacity,
                batch,
                epsilon: c.epsilon,
                layers: c.layers,
                order,
            },
            params,
            &angles,
            c.heads * c.head_width(),
        )?;
        Ok(Self {
            device,
            capacity,
            batch,
            vocab: c.vocab,
        })
    }

    /// Callback receives the original request index and next-token logits.
    /// Return the next input token, or None to finish that request.
    pub fn decode(
        &mut self,
        prompts: &[&[u32]],
        mut next: impl FnMut(usize, &[f32]) -> Result<Option<u32>>,
    ) -> Result<()> {
        ensure!(
            !prompts.is_empty() && prompts.len() <= self.batch,
            "invalid CUDA batch size"
        );
        let mut prefixes = Vec::new();
        for (lane, &p) in prompts.iter().enumerate() {
            ensure!(
                !p.is_empty()
                    && p.len() <= self.capacity
                    && p.iter().all(|&t| (t as usize) < self.vocab),
                "invalid prompt"
            );
            let leader = prompts[..lane].iter().position(|&q| q == p).unwrap_or(lane);
            prefixes.push((leader, p.len()));
        }
        self.device.reset(&prefixes)?;
        let mut pending = vec![None; prompts.len()];
        for pos in 0..self.capacity {
            let mut inputs = Vec::new();
            let mut ready = Vec::new();
            for (lane, &p) in prompts.iter().enumerate() {
                if pos < p.len() {
                    if prefixes[lane].0 != lane {
                        continue;
                    }
                    if pos + 1 == p.len() {
                        ready.push((lane, p[pos]));
                    } else {
                        inputs.push((lane, p[pos]));
                    }
                } else if let Some(token) = pending[lane].take() {
                    ready.push((lane, token));
                }
            }
            if inputs.is_empty() && ready.is_empty() {
                return Ok(());
            }
            inputs.extend_from_slice(&ready);
            let logits = self.device.step(pos, &inputs, ready.len())?;
            for (&(lane, _), values) in ready.iter().zip(logits.chunks_exact(self.vocab)) {
                ensure!(
                    values.iter().all(|v| v.is_finite()),
                    "nonfinite CUDA logits"
                );
                pending[lane] = next(lane, values)?;
                if pos + 1 == prompts[lane].len() {
                    for other in lane + 1..prompts.len() {
                        if prefixes[other].0 == lane {
                            pending[other] = next(other, values)?;
                        }
                    }
                }
            }
        }
        ensure!(
            pending.iter().all(Option::is_none),
            "CUDA decode exceeded context"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Decoder;
    use tnsr_nn::{LayerLoop, RotaryDecoder};

    #[test]
    fn shared_prefix_and_diverging_lanes_match_cpu() -> Result<()> {
        check_projection(None)?;
        check_projection(Some(4))
    }

    fn check_projection(head_dim: Option<usize>) -> Result<()> {
        let c = RotaryDecoderConfig {
            width: 24,
            head_dim,
            heads: 4,
            vocab: 37,
            hidden: 45,
            layers: 2,
            max_sequence: 10,
            layer_loop: Some(LayerLoop {
                start: 0,
                end: 1,
                repeats: 2,
            }),
            ..RotaryDecoderConfig::RUST_126M
        };
        for kv in [1, 2, 4] {
            let model = RotaryDecoder::new_grouped(c, kv, 42)?;
            let windows = [Some(2), None, Some(3)];
            let mut gpu = CudaDecoder::new(c, model.parameters(), kv, &windows, 4, 10)?;
            let mut cpu = Decoder::with_windows(&model, &windows)?;
            let prompts: [&[u32]; 4] = [&[3, 7, 8], &[1], &[3, 7, 8], &[9, 11, 8, 6]];
            let targets: [&[u32]; 4] = [
                &[4],
                &[24, 12, 32, 1, 1],
                &[2, 11, 5, 4, 17, 12],
                &[5, 1, 2, 6],
            ];
            for size in [4, 2, 4] {
                let mut counts = [0; 4];
                gpu.decode(&prompts[..size], |i, values| {
                    let mut prefix = prompts[i].to_vec();
                    prefix.extend_from_slice(&targets[i][..counts[i]]);
                    cpu.reset();
                    let expected = cpu.append(&prefix)?;
                    for (x, y) in values.iter().zip(expected) {
                        assert!(
                            (x - y).abs() < 1e-4,
                            "kv={kv}, lane={i}, prefix={prefix:?}, GPU {x} vs CPU {y}"
                        );
                    }
                    let t = targets[i][counts[i]];
                    counts[i] += 1;
                    Ok((counts[i] < targets[i].len()).then_some(t))
                })?;
                for i in 0..size {
                    assert_eq!(counts[i], targets[i].len());
                }
            }
            assert!(gpu.decode(&[&[37]], |_, _| Ok(None)).is_err());
            assert!(gpu.decode(&[&[0; 10]], |_, _| Ok(Some(1))).is_err());
        }
        Ok(())
    }
}
