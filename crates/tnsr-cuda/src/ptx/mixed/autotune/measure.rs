use super::*;
use half::bf16;

// Keep the incumbent unless the candidate wins repeatedly by a useful margin.
const ROUNDS: usize = 10;
const LAUNCHES: usize = 8;

fn score(baseline: &[f64], trial: &[f64]) -> Option<f64> {
    if baseline.len() != ROUNDS
        || trial.len() != ROUNDS
        || baseline
            .iter()
            .chain(trial)
            .any(|t| !t.is_finite() || *t <= 0.)
    {
        return None;
    }
    let mut ratios: Vec<_> = baseline.iter().zip(trial).map(|(b, t)| b / t).collect();
    ratios.sort_by(f64::total_cmp);
    let median = (ratios[ROUNDS / 2 - 1] + ratios[ROUNDS / 2]) * 0.5;
    (ratios[2] > 1. && median >= 1.05).then_some(median)
}

fn fixture(b: &Binding, seed: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(b.len * b.dtype.size_bytes());
    for i in 0..b.len {
        let hash = ((i + seed) as u32).wrapping_mul(0x9e3779b9);
        let x = (hash >> 8) as f32 / 8388608. - 1.;
        if b.dtype == DType::BF16 {
            v.extend(bf16::from_f32(x).to_le_bytes())
        } else {
            v.extend(x.to_le_bytes())
        }
    }
    v
}

// Check before compiling any alternatives. At 16,384 rows the S512
// softmax needs 65 MiB including its broadcast mask.
pub(super) fn within_budget(bindings: &[Binding]) -> bool {
    bindings
        .iter()
        .try_fold(0usize, |sum, b| {
            if b.len == 0 || !matches!(b.dtype, DType::F32 | DType::BF16) {
                return None;
            }
            sum.checked_add(b.len.checked_mul(b.dtype.size_bytes())?)
        })
        .is_some_and(|n| n <= 128 * 1024 * 1024)
}

pub(super) struct Trial {
    pub(super) choice: Option<Choice>,
    pub(super) report: String,
    pub(super) measured: bool,
}

pub(super) fn pick(
    stream: &Arc<CudaStream>,
    baseline: &Kernel,
    choices: Vec<Choice>,
    bindings: &[Binding],
    inputs: usize,
    replay: bool,
) -> Result<Trial> {
    let fallback = |why: &str| {
        Ok(Trial {
            choice: None,
            report: why.to_string(),
            measured: false,
        })
    };
    if choices.is_empty() {
        return fallback("no eligible alternative");
    }
    let mut buffers = vec![];
    for b in bindings {
        let Ok(buf) = stream.alloc_zeros::<u8>(b.len * b.dtype.size_bytes()) else {
            return fallback("scratch unavailable");
        };
        buffers.push(buf);
    }
    let mut original = baseline.clone();
    original.pointers = buffers.iter().map(|b| b.device_ptr(stream).0).collect();
    let mut kernels = vec![original.clone()];
    for c in &choices {
        let mut k = original.clone();
        k.function = c.function.clone();
        k.config = c.config;
        kernels.push(k);
    }
    let mut valid = vec![true; kernels.len()];
    for feed in 0..2 {
        for (i, buf) in buffers.iter_mut().take(inputs).enumerate() {
            stream.memcpy_htod(&fixture(&bindings[i], 17 * i + feed * 313), buf)?;
        }
        let mut reference = vec![];
        for (i, k) in kernels.iter().enumerate() {
            if !valid[i] {
                continue;
            }
            for b in &mut buffers[inputs..] {
                stream.memcpy_htod(&vec![0xffu8; b.len()], b)?;
            }
            k.run(stream)?;
            stream.synchronize()?;
            for (j, b) in buffers[inputs..].iter().enumerate() {
                let bytes = stream.memcpy_dtov(b)?;
                stream.synchronize()?;
                if i == 0 {
                    let size = bindings[inputs + j].dtype.size_bytes();
                    if bytes
                        .chunks_exact(size)
                        .any(|v| v.iter().all(|&b| b == 255))
                    {
                        return fallback("invalid reference");
                    }
                    reference.push(bytes);
                } else if bytes != reference[j] {
                    valid[i] = false;
                }
            }
        }
    }
    let order: Vec<_> = (0..kernels.len()).filter(|&i| valid[i]).collect();
    let count = order.len();
    if count == 1 {
        return fallback("all alternatives failed parity");
    }
    if replay {
        ensure!(
            choices.len() == 1,
            "replay requires one qualified candidate"
        );
        return Ok(Trial {
            report: format!("verified=2/2 {}", choices[0].description),
            choice: choices.into_iter().next(),
            measured: false,
        });
    }
    let samples = crate::ptx::timing::graph_samples(stream, count, ROUNDS, LAUNCHES, 3, |i| {
        kernels[order[i]].run(stream)
    })?;
    let best = order
        .iter()
        .zip(&samples)
        .skip(1)
        .filter_map(|(&index, times)| Some((score(&samples[0], times)?, &choices[index - 1])))
        .max_by(|a, b| a.0.total_cmp(&b.0));
    let report = format!(
        "verified={count}/{} {}",
        kernels.len(),
        best.as_ref().map_or_else(
            || "retained".to_string(),
            |(ratio, c)| format!("{ratio:.3}x {}", c.description)
        )
    );
    Ok(Trial {
        choice: best.map(|(_, c)| c.clone()),
        report,
        measured: true,
    })
}

#[test]
fn schedule_margin_rejects_noise_and_bad_samples() {
    let base = [10.; ROUNDS];
    assert!(score(&base, &[9.; ROUNDS]).is_some());
    assert!(score(&base, &[9.9; ROUNDS]).is_none());
    let mut unstable = [8.; ROUNDS];
    unstable[..3].fill(12.);
    assert!(score(&base, &unstable).is_none());
    for x in [0., f64::NAN, f64::INFINITY] {
        assert!(score(&base, &[x; ROUNDS]).is_none());
    }
}

#[test]
fn scratch_cap_counts_physical_bytes_and_rejects_overflow() {
    let buf = |len, dtype| Binding {
        pointer: 0,
        len,
        dtype,
    };
    let n = 16_384 * 512;
    assert!(within_budget(&[
        buf(n, DType::BF16),
        buf(512 * 512, DType::F32),
        buf(n, DType::F32),
        buf(n, DType::BF16)
    ]));
    assert!(!within_budget(&[buf(usize::MAX, DType::BF16)]));
    assert!(!within_budget(&[buf(4 * n + 1, DType::F32)]));
    assert!(!within_budget(&[buf(1, DType::U32)]));
}
