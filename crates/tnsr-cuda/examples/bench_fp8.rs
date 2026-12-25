//! E4M3 projection with a resident weight matrix. Verify outputs before timing.
use anyhow::{Result, ensure};
use cudarc::driver::{CudaContext, CudaStream, sys::CUevent_flags::CU_EVENT_DEFAULT};
use std::sync::Arc;
use tnsr_core::fp8::{Fp8Config, Fp8Format::E4M3, Fp8Tensor};
use tnsr_cuda::ptx::fp8::{CudaFp8Tensor, Fp8Linear, Fp8Packer};

fn median_us(stream: &Arc<CudaStream>, mut run: impl FnMut() -> Result<()>) -> Result<f64> {
    const REPEATS: u32 = 50;
    for _ in 0..10 {
        run()?;
    }
    let mut samples = [0_f64; 9];
    for sample in &mut samples {
        let start = stream.record_event(Some(CU_EVENT_DEFAULT))?;
        for _ in 0..REPEATS {
            run()?;
        }
        let end = stream.record_event(Some(CU_EVENT_DEFAULT))?;
        end.synchronize()?;
        *sample = f64::from(start.elapsed_ms(&end)?) * 1000. / f64::from(REPEATS);
    }
    samples.sort_by(f64::total_cmp);
    Ok(samples[samples.len() / 2])
}

fn projection(stream: &Arc<CudaStream>, m: usize, n: usize, k: usize) -> Result<()> {
    // Small integers make both the calibrated scale and the dot products exact.
    let data = |len: usize, step: usize| -> Vec<f32> {
        (0..len)
            .map(|i| ((i * step + i / 17) % 15) as f32 - 7.)
            .collect()
    };
    let x = data(m * k, 7);
    let w = data(n * k, 11);
    let cfg = Fp8Config::calibrate(E4M3, &x)?;
    let host_x = Fp8Tensor::quantize(&x, vec![m, k], cfg)?;
    let host_w = Fp8Tensor::quantize(&w, vec![n, k], Fp8Config::calibrate(E4M3, &w)?)?;
    let expected = host_x.linear(&host_w)?;
    let weights = CudaFp8Tensor::upload(stream, &host_w)?;
    let source = stream.memcpy_stod(&x)?;
    let mut input = CudaFp8Tensor::upload(stream, &host_x)?;
    let mut output = stream.alloc_zeros(m * n)?;
    let linear = Fp8Linear::new(stream, &input, &weights)?;
    let mut fixed = Fp8Packer::new(stream, m * k, E4M3)?;
    let mut dynamic = Fp8Packer::new_dynamic(stream, m * k, E4M3)?;
    for pack in [&mut fixed, &mut dynamic] {
        pack.run(&source, &mut input)?;
        ensure!(
            input.read_config()? == cfg && input.download()? == host_x.bytes(),
            "FP8 pack mismatch"
        );
        linear.run(&input, &weights, &mut output)?;
        ensure!(
            stream.memcpy_dtov(&output)? == expected,
            "FP8 linear mismatch"
        );
    }
    let packed = median_us(stream, || linear.run(&input, &weights, &mut output))?;
    let fixed_scale = median_us(stream, || {
        fixed.run(&source, &mut input)?;
        linear.run(&input, &weights, &mut output)
    })?;
    let dynamic_scale = median_us(stream, || {
        dynamic.run(&source, &mut input)?;
        linear.run(&input, &weights, &mut output)
    })?;
    println!(
        "m={m} n={n} k={k} mma_us={packed:.3} pack_mma_us={fixed_scale:.3} calibrate_pack_mma_us={dynamic_scale:.3}"
    );
    Ok(())
}

fn main() -> Result<()> {
    let stream = CudaContext::new(0)?.new_stream()?;
    for m in [1, 16, 128] {
        projection(&stream, m, 768, 768)?;
    }
    Ok(())
}
