use super::*;
use crate::ptx::{PtxTarget, executor::decoder_ptx};
use std::{
    io::Write,
    process::{Command, Stdio},
};

#[test]
fn qwen_kernels_lower_offline() -> Result<()> {
    let target = PtxTarget {
        compute_capability: (8, 9),
        ..PtxTarget::sm80()
    };
    let step = RotaryStep {
        width: 3584,
        heads: 28,
        kv_heads: 4,
        batch: 1,
        capacity: 8192,
    };
    let mut kernels = vec![
        step.norm(1e-6)?,
        step.rotate_chunk()?,
        step.attention_chunk()?,
        swiglu(18944)?,
    ];
    for format in [PackedFormat::Q4K, PackedFormat::Q6K] {
        kernels.push(packed::embedding(format, 3584)?);
        for (cols, stride, offset, bias, residual) in [
            (3584, 4608, 0, true, false),
            (3584, 4608, 3584, true, false),
            (3584, 4608, 4096, true, false),
            (3584, 3584, 0, false, true),
            (3584, 37888, 0, false, false),
            (3584, 37888, 18944, false, false),
            (18944, 3584, 0, false, true),
            (3584, 152064, 0, false, false),
        ] {
            kernels.push(packed::projection(
                format, cols, stride, offset, bias, residual,
            )?);
        }
    }
    for ir in kernels {
        let name = ir.kernel_name.clone();
        let module = decoder_ptx(ir, target)?;
        let src = module.to_ptx();
        assert!(src.contains(".entry") && src.contains(module.region_kernel_name(0).unwrap()));
        if name.starts_with("packed_") {
            assert!(src.contains("bfe.u32") && src.contains("cvt.f32.f16"));
        }
        if let Some(ptxas) = std::env::var_os("TNSR_PTXAS") {
            let mut cmd = Command::new(ptxas)
                .args(["-arch=sm_89", "-o", "/dev/null", "-"])
                .stdin(Stdio::piped())
                .spawn()?;
            cmd.stdin.take().unwrap().write_all(src.as_bytes())?;
            ensure!(cmd.wait()?.success(), "assembly failed for {name}");
        }
    }
    Ok(())
}

fn fixture<'a>(q4: &'a [u8], q6: &'a [u8]) -> Weights<'a> {
    let matrix = |rows: usize| PackedMatrix {
        format: PackedFormat::Q4K,
        rows,
        cols: 256,
        data: &q4[..144 * rows],
    };
    let head = PackedMatrix {
        format: PackedFormat::Q6K,
        rows: 16,
        cols: 256,
        data: q6,
    };
    Weights {
        width: 256,
        heads: 4,
        kv_heads: 2,
        hidden: 256,
        vocab: 16,
        capacity: 40,
        epsilon: 1e-6,
        embedding: matrix(16),
        output: head,
        final_norm: vec![1.; 256],
        layers: vec![LayerWeights {
            attention_norm: vec![1.; 256],
            ffn_norm: vec![1.; 256],
            qkv: [matrix(256), matrix(128), matrix(128)],
            biases: [vec![0.; 256], vec![0.; 128], vec![0.; 128]],
            attention_out: matrix(256),
            gate_up: [matrix(256); 2],
            down: matrix(256),
        }],
    }
}

#[test]
fn admission_checks_payloads_and_memory_before_device_creation() -> Result<()> {
    let mut q4 = vec![0; 144 * 256];
    let mut q6 = vec![0; 210 * 16];
    let mut w = fixture(&q4, &q6);
    let plan = w.plan()?;
    assert_eq!(plan.weights, 144 * (16 + 6 * 256) + 210 * 16 + 4 * 5 * 256);
    assert_eq!(plan.kv, 40 * 128 * 2 * 4);
    assert_eq!(plan.workspace, 4 * (40 * 64 + 32 * 10 * 256 + 16 + 65));
    let bytes = plan.required(4096)?;
    plan.check(bytes, 4096)?;
    assert!(plan.check(bytes - 1, 4096).is_err());
    assert!(plan.required(usize::MAX).is_err());
    w.layers[0].biases[0].pop();
    assert!(w.plan().is_err());
    assert!(fixture(&q4, &q6[1..]).plan().is_err());
    q6[209] = 0xfc;
    assert!(fixture(&q4, &q6).plan().is_err());
    q6[209] = 0;
    q4[3] = 0x7e;
    assert!(fixture(&q4, &q6).plan().is_err());
    Ok(())
}

/// Exercise multiple tokens, multiple K blocks, odd Q6_K block starts,
/// a nonzero destination offset and untouched columns. All operands are
/// small dyadic values, so these dot products are exact in FP32.
#[test]
#[ignore = "requires an idle CUDA device"]
fn packed_cuda_projections_match_gguf() -> Result<()> {
    use tnsr_io::gguf::Encoding;
    let stream = CudaContext::new(0)?.new_stream()?;
    let mut programs = Programs::default();
    let input: Vec<_> = (0..1024_u16).map(|i| f32::from(i % 5) - 2.).collect();
    let x = stream.memcpy_stod(&input)?;
    let biases = [0.5, 1., -1.];
    let residual: Vec<_> = (0..14_u8).map(f32::from).collect();
    let r = stream.memcpy_stod(&residual)?;
    for (format, encoding) in [
        (PackedFormat::Q4K, Encoding::Q4K),
        (PackedFormat::Q6K, Encoding::Q6K),
    ] {
        let mut data: Vec<_> = (0..6 * format.bytes())
            .map(|i| (i * 37 + 13).to_le_bytes()[0])
            .collect();
        for block in data.chunks_exact_mut(format.bytes()) {
            match format {
                PackedFormat::Q4K => block[..4].copy_from_slice(&[0, 0x38, 0, 0x34]),
                PackedFormat::Q6K => block[208..].copy_from_slice(&[0, 0x38]),
            }
        }
        let decoded = encoding.decode(&data)?;
        let m = PackedMatrix {
            format,
            rows: 3,
            cols: 512,
            data: &data,
        };
        for (bias, skip) in [(true, false), (false, true), (false, false)] {
            let p = programs.upload(&stream, m, 7, 2, bias.then_some(&biases), skip)?;
            let mut y = stream.alloc_zeros(14)?;
            p.apply(&stream, 2, &x, skip.then_some(&r), &mut y)?;
            let mut expected = [0.; 14];
            for (t, token) in input.chunks_exact(512).enumerate() {
                for (j, row) in decoded.chunks_exact(512).enumerate() {
                    let i = t * 7 + 2 + j;
                    expected[i] = token.iter().zip(row).map(|(a, b)| a * b).sum::<f32>();
                    if bias {
                        expected[i] += biases[j];
                    }
                    if skip {
                        expected[i] += residual[i];
                    }
                }
            }
            assert_eq!(stream.memcpy_dtov(&y)?, expected);
        }
    }
    Ok(())
}
