use super::*;
use crate::ptx::executor::decoder_ptx;
use cudarc::driver::CudaContext;
use std::{
    io::Write,
    process::{Command, Stdio},
};
use tnsr_core::fp8::Fp8Format::{E4M3, E5M2};

#[test]
fn fp8_linear_assembles_all_format_pairs_offline() -> Result<()> {
    let target = PtxTarget {
        compute_capability: (8, 9),
        ..PtxTarget::sm80()
    };
    assert!(target.supports_fp8());
    assert!(!PtxTarget::sm80().supports_fp8());
    for (input, a) in [(E4M3, "e4m3"), (E5M2, "e5m2")] {
        for (weights, b) in [(E4M3, "e4m3"), (E5M2, "e5m2")] {
            for (m, n, k) in [(32, 768, 2048), (19, 11, 64)] {
                let ir = Linear {
                    m,
                    n,
                    k,
                    input,
                    weights,
                }
                .ir()?;
                let ptx = decoder_ptx(ir, target)?.to_ptx();
                let op = format!("mma.sync.aligned.m16n8k32.row.col.f32.{a}.{b}.f32");
                assert_eq!(ptx.matches(&op).count(), 1);
                assert_eq!(ptx.matches("ld.global.b32").count(), 6);
                assert_eq!(ptx.matches("st.global.f32").count(), 4);
                if let Some(bin) = std::env::var_os("TNSR_PTXAS") {
                    let mut process = Command::new(bin)
                        .args(["-arch=sm_89", "-o", "/dev/null", "-"])
                        .stdin(Stdio::piped())
                        .spawn()?;
                    process.stdin.take().unwrap().write_all(ptx.as_bytes())?;
                    assert!(process.wait()?.success(), "{op} failed assembly");
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device with SM89 or newer"]
fn fp8_linear_cuda_matches_reference_and_reuses_calibrated_inputs() -> Result<()> {
    let stream = CudaContext::new(0)?.new_stream()?;
    let (m, n, k) = (19, 11, 64);
    // Small dyadic operands make even partial sums exactly representable.
    let values = |len: usize, step: usize| -> Vec<f32> {
        (0..len)
            .map(|i| ((i * step + i / 23) % 21) as f32 * 0.125 - 1.25)
            .collect()
    };
    for a in [E4M3, E5M2] {
        for b in [E4M3, E5M2] {
            let w = Fp8Tensor::quantize(&values(n * k, 13), vec![n, k], Fp8Config::new(b, 0.5)?)?;
            let weights = CudaFp8Tensor::upload(&stream, &w)?;
            assert_eq!(weights.download()?, w.bytes());
            let mut program = None;
            let mut output = stream.alloc_zeros(m * n)?;
            let host_values = values(m * k, 5);
            let device_values = stream.memcpy_stod(&host_values)?;
            for scale in [0.25, 4.] {
                let config = Fp8Config::new(a, scale)?;
                let x = Fp8Tensor::quantize(&host_values, vec![m, k], config)?;
                let input = CudaFp8Tensor::quantize(&device_values, vec![m, k], config)?;
                assert_eq!(input.download()?, x.bytes());
                if program.is_none() {
                    program = Some(Fp8Linear::new(&stream, &input, &weights)?);
                }
                let op = program.as_ref().unwrap();
                op.run(&input, &weights, &mut output)?;
                assert_eq!(stream.memcpy_dtov(&output)?, x.linear(&w)?);
                assert!(op.run(&weights, &input, &mut output).is_err());
                let mut short = stream.alloc_zeros(m * n - 1)?;
                assert!(op.run(&input, &weights, &mut short).is_err());
            }
        }
    }
    Ok(())
}

#[test]
fn fp8_newer_targets_preserve_ptx_version_requirements() -> Result<()> {
    use tnsr_cuda_kernels::fp8_conversion::{CalibrationPass, pack};
    let bin = std::env::var_os("TNSR_PTXAS");
    let help = bin
        .as_ref()
        .map(|path| Command::new(path).arg("--help").output())
        .transpose()?;
    for (compute_capability, minimum) in [
        ((9, 0), 0),
        ((10, 0), 6),
        ((10, 1), 6),
        ((10, 3), 8),
        ((12, 0), 7),
        ((12, 1), 8),
    ] {
        let target = PtxTarget {
            compute_capability,
            ..PtxTarget::sm80()
        };
        let arch = format!("sm_{}{}", compute_capability.0, compute_capability.1);
        let passes = [
            (
                CalibrationPass {
                    input_len: 13,
                    format: E4M3,
                }
                .ir()?,
                0,
            ),
            (pack(13, E4M3)?, 1),
            (
                Linear {
                    m: 17,
                    n: 13,
                    k: 64,
                    input: E4M3,
                    weights: E5M2,
                }
                .ir()?,
                4,
            ),
        ];
        for (ir, required) in passes {
            let src = decoder_ptx(ir, target)?.to_ptx();
            assert!(src.starts_with(&format!(
                ".version 8.{}\n.target {arch}\n",
                minimum.max(required)
            )));
            if let (Some(bin), Some(help)) = (&bin, &help)
                && String::from_utf8_lossy(&help.stdout).contains(&format!("'{arch}'"))
            {
                let mut child = Command::new(bin)
                    .args([&format!("-arch={arch}"), "-o", "/dev/null", "-"])
                    .stdin(Stdio::piped())
                    .spawn()?;
                child.stdin.take().unwrap().write_all(src.as_bytes())?;
                assert!(child.wait()?.success(), "assembly failed for {arch}");
            }
        }
    }
    Ok(())
}
