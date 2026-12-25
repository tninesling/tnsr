use super::*;
use crate::ptx::fp8::{CudaFp8Tensor, Fp8Packer, fake_ir};
use cudarc::driver::CudaContext;
use tnsr_core::fp8::{
    Fp8Config,
    Fp8Format::{E4M3, E5M2},
    Fp8Tensor,
};
use tnsr_cuda_kernels::fp8_conversion::pack;

const ADA: PtxTarget = PtxTarget {
    compute_capability: (8, 9),
    ..PtxTarget::sm80()
};

#[test]
fn pack_assembles_with_partial_words() -> Result<()> {
    for (format, name) in [(E4M3, "e4m3"), (E5M2, "e5m2")] {
        for len in [1, 3, 4, 5, 257, 4096] {
            let src = decoder_ptx(pack(len, format)?, ADA)?.to_ptx();
            assert!(src.starts_with(".version 8.1"));
            assert_eq!(
                src.matches(&format!("cvt.rn.satfinite.{name}x2.f32"))
                    .count(),
                2
            );
            assert_eq!(src.matches("st.global.b32").count(), 1);
            assemble(&src)?;
        }
        assert!(pack(0, format).is_err());
        assert!(pack(usize::MAX, format).is_err());
    }
    Ok(())
}

#[test]
fn scale_and_format_are_part_of_the_compilation_key() -> Result<()> {
    let x = TensorExpr::input("x", vec![2, 3]);
    let key = |config| -> Result<_> {
        let graph: TensorGraph<f32> = x.clone().fake_quantize_fp8(config)?.into();
        Ok(graph_compilation_signature(
            &graph,
            PtxReductionMode::Online,
            ADA,
            MatMulPrecision::StrictF32,
            MatMulSharedLayout::Auto,
            MatMulPipeline::Auto,
            (
                PtxFusionPolicy::CostAware,
                None,
                1,
                false,
                ExperimentalKernelOptions::default(),
            ),
        ))
    };
    let original = key(Fp8Config::new(E4M3, 1.)?)?;
    assert_eq!(original, key(Fp8Config::new(E4M3, 1.)?)?);
    assert_ne!(original, key(Fp8Config::new(E4M3, 1_f32.next_up())?)?);
    assert_ne!(original, key(Fp8Config::new(E5M2, 1.)?)?);
    Ok(())
}

#[test]
fn fake_quantization_assembles_with_gradients() -> Result<()> {
    let master = TensorExpr::from(Parameter::new(vec![0.25; 15], vec![1, 3, 5]));
    let a = master
        .clone()
        .fake_quantize_fp8(Fp8Config::new(E4M3, 0.1)?)?;
    let b = master.fake_quantize_fp8(Fp8Config::new(E5M2, 0.37)?)?;
    let mut graph = TensorGraph::new();
    let root = graph.add_expr(&(a * b).reshape(vec![15]).reduce_sum(0), true);
    let graph = graph.with_gradients(root);
    let plan = PtxExecutionPlan::build(&graph)?;
    let lower = |target| {
        plan.as_plan()
            .lower_with_quantizers(&graph, false, &HashMap::new(), kernel, |s, cfg| {
                fake_ir(target, s, cfg)
            })
    };
    assert!(lower(PtxTarget::sm80()).is_err());
    let mut tiles = lower(ADA)?;
    tiles.optimize_indices()?;
    let module = PtxGraph::from(tiles).with_target(ADA);
    let src = module.to_ptx();
    assert!(src.starts_with(".version 8.1"));
    for name in ["e4m3", "e5m2"] {
        assert!(src.contains(&format!("cvt.rn.satfinite.{name}x2.f32")));
        assert!(src.contains(&format!("cvt.rn.f16x2.{name}x2")));
    }
    assemble(&src)
}

#[test]
#[ignore = "requires SM89 or newer CUDA device"]
fn pack_matches_cpu_for_partial_words_and_reuse() -> Result<()> {
    let stream = CudaContext::new(0)?.new_stream()?;
    for format in [E4M3, E5M2] {
        let cfg = Fp8Config::new(format, 0.1)?;
        for len in [1, 2, 3, 4, 5, 1025] {
            let mut values = vec![-0.; len];
            let zeros = stream.memcpy_stod(&values)?;
            let mut packed = CudaFp8Tensor::quantize(&zeros, vec![len], cfg)?;
            assert_eq!(packed.download()?, vec![128; len]);
            let mut op = Fp8Packer::new(&stream, len, format)?;
            for (i, v) in values.iter_mut().enumerate() {
                *v = (i as f32 - 200.) / 37.;
            }
            op.run(&stream.memcpy_stod(&values)?, &mut packed)?;
            assert_eq!(
                packed.download()?,
                Fp8Tensor::quantize(&values, vec![len], cfg)?.bytes()
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires SM89 or newer CUDA device"]
fn forward_and_mixed_ste_match_cpu_after_updates() -> Result<()> {
    let mut gpu = PtxExecutor::try_new()?;
    for format in [E4M3, E5M2] {
        let mut values = vec![0.35, -2.1, 1.0625, 1.1875, -0., 100_000.];
        let master = Parameter::new(values.clone(), vec![1, 2, 3]);
        for scale in [0.25, 0.37] {
            let cfg = Fp8Config::new(format, scale)?;
            let x = TensorExpr::from(master.clone()).fake_quantize_fp8(cfg)?;
            let forward: TensorGraph<f32> = x.clone().into();
            assert_eq!(
                gpu.execute(&forward, HashMap::new())?,
                Fp8Tensor::quantize(&values, vec![6], cfg)?.dequantize()
            );
            let y = x.cast(ValueDType::BF16).cast(ValueDType::F32);
            let mut graph = TensorGraph::new();
            let root = graph.add_expr(&(y.clone() * y).reshape(vec![6]).reduce_sum(0), false);
            let graph = graph.with_gradients(root);
            let mut mixed = MixedExecutor::new(&graph, MatMulPrecision::StrictF32, true)?;
            for v in [0.35, -1.7] {
                values[0] = v;
                master.set_values(values.clone())?;
                let mut cpu = SimpleExecutor::new();
                cpu.execute(&graph, HashMap::new())?;
                mixed.upload(HashMap::new())?;
                mixed.run()?;
                assert_eq!(
                    mixed.gradients(&graph)?[&master.id()],
                    cpu.get_gradients(&graph)[&master.id()]
                );
                assert_eq!(master.values()?, values);
            }
        }
    }
    Ok(())
}

#[test]
fn calibration_assembles_for_reduction_and_final_scale() -> Result<()> {
    use tnsr_cuda_kernels::fp8_conversion::CalibrationPass;
    for format in [E4M3, E5M2] {
        for input_len in [1, 256, 257, 65537] {
            let pass = CalibrationPass { input_len, format };
            let src = decoder_ptx(pass.ir()?, ADA)?.to_ptx();
            assert!(src.contains("shfl.sync"));
            assert_eq!(src.contains("div.rn.f32"), pass.output_len() == 1);
            assert_eq!(pass.output_len(), input_len.div_ceil(256));
            assemble(&src)?;
        }
        assert!(
            CalibrationPass {
                input_len: 0,
                format
            }
            .ir()
            .is_err()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires SM89 or newer CUDA device"]
fn dynamic_scale_recomputes_and_rejects_nonfinite_samples() -> Result<()> {
    let stream = CudaContext::new(0)?.new_stream()?;
    // Three passes, each with one value in the last partial chunk.
    let len = 65537;
    for format in [E4M3, E5M2] {
        let mut values = vec![0.; len];
        let mut out =
            CudaFp8Tensor::quantize_dynamic(&stream.memcpy_stod(&values)?, vec![len], format)?;
        assert_eq!(out.read_config()?.scale(), 1.);
        let mut op = Fp8Packer::new_dynamic(&stream, len, format)?;
        for last in [f32::from_bits(1), f32::MAX, f32::INFINITY, f32::NAN, -3.7] {
            values[len - 1] = last;
            op.run(&stream.memcpy_stod(&values)?, &mut out)?;
            if last.is_finite() {
                let cfg = Fp8Config::calibrate(format, &values)?;
                assert_eq!(out.read_config()?, cfg);
                assert_eq!(
                    out.download()?,
                    Fp8Tensor::quantize(&values, vec![len], cfg)?.bytes()
                );
            } else {
                assert!(out.read_config().is_err());
            }
        }
    }
    Ok(())
}
