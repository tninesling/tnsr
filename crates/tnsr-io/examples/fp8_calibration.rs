//! Read-only reconstruction check on physical matrices in one Safetensors file.
use anyhow::{Context, Result, ensure};
use tnsr_core::fp8::{Fp8Config, Fp8Format, Fp8Tensor};

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("expected path to model.safetensors")?;
    let model = tnsr_io::decode(std::fs::read(path)?)?;
    for format in [Fp8Format::E4M3, Fp8Format::E5M2] {
        let mut count = 0_usize;
        let mut matrices = 0_usize;
        let mut zeros = 0_usize;
        let mut squared_error = 0_f64;
        let mut energy = 0_f64;
        for (name, tensor) in &model {
            if tensor.shape().len() != 2 {
                continue;
            }
            let values = tensor
                .promote_f32()
                .with_context(|| format!("reading {name}"))?;
            let config = Fp8Config::calibrate(format, &values)
                .with_context(|| format!("calibrating {name}"))?;
            let packed = Fp8Tensor::quantize(&values, tensor.shape().to_vec(), config)?;
            matrices += 1;
            count += packed.bytes().len();
            for (&value, reconstructed) in values.iter().zip(packed.dequantize()) {
                ensure!(
                    reconstructed.to_bits() == config.round(value).to_bits(),
                    "fake and packed FP8 differ for {name}"
                );
                zeros += usize::from(value != 0. && reconstructed == 0.);
                squared_error += (f64::from(value) - f64::from(reconstructed)).powi(2);
                energy += f64::from(value).powi(2);
            }
        }
        ensure!(count > 0, "no matrices in file");
        let relative_l2 = if energy == 0. {
            0.
        } else {
            (squared_error / energy).sqrt()
        };
        println!(
            "{format:?} matrices={matrices} values={count} rounded_to_zero={zeros} relative_l2={relative_l2:.6}"
        );
    }
    Ok(())
}
