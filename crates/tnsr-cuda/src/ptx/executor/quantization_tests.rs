use super::*;
use crate::{
    SimpleExecutor,
    ptx::mixed::MixedExecutor,
    tensor::{Parameter, TensorExpr, ValueDType},
    tile::MatMulPrecision,
};
use std::{
    io::Write,
    process::{Command, Stdio},
};
use tnsr_core::quantization::{
    WeightFormat::{Q4_0, Q8_0},
    fake_quantize,
};
use tnsr_cuda_kernels::quantization::fake_quantize as kernel;

#[test]
fn fake_quantize_offline_launch_respects_row_boundaries() -> Result<()> {
    for (shape, len) in [([1, 32], 32), ([3, 96], 288), ([16384, 768], 12582912)] {
        let config = fake_quantize_launch(&shape, len)?;
        assert_eq!(config.block_dim, (32, 1, 1));
        assert_eq!(config.grid_dim, (u32::try_from(len / 32)?, 1, 1));
        assert_eq!(config.shared_mem_bytes, 0);
    }
    for (shape, len) in [
        ([0, 32], 0),
        ([2, 16], 32),
        ([3, 32], 32),
        ([usize::MAX, 64], 64),
    ] {
        assert!(fake_quantize_launch(&shape, len).is_err());
    }
    Ok(())
}

#[test]
fn fake_quantize_offline_compiles_differentiated_graph() -> Result<()> {
    // Two policies on the same physical parameter exercise distinct entry
    // points as well as STE fanout and a post-rounding transpose.
    let weight = Parameter::new(vec![0.5; 192], vec![3, 64]);
    let master = TensorExpr::from(weight);
    let a = master.clone().fake_quantize(Q4_0)?;
    let b = master.fake_quantize(Q8_0)?;
    let loss = (a.transpose() * b.transpose())
        .reshape(vec![192])
        .reduce_sum(0);
    let mut graph = TensorGraph::new();
    let root = graph.add_expr(&loss, true);
    let graph = graph.with_gradients(root);
    let plan = PtxExecutionPlan::build(&graph)?;
    assert!(plan.as_plan().lower(&graph).is_err());
    let mut tiles = plan
        .as_plan()
        .lower_with_quantizer(&graph, true, &HashMap::new(), kernel)?;
    tiles.optimize_indices()?;
    let quantizers: Vec<_> = plan
        .steps()
        .iter()
        .filter(|s| matches!(graph[s.node], TensorGraphNode::FakeQuantize { .. }))
        .collect();
    assert_eq!(quantizers.len(), 2);
    for step in &quantizers {
        assert_eq!(step.action, PtxPlanAction::Kernel);
        assert_eq!(step.inputs.len(), 1);
        assert_eq!(step.outputs, [step.node]);
        assert_eq!(step.shape, [3, 64]);
        for &node in &[step.inputs[0], step.node] {
            let storage = HashMap::from([(node, crate::tile::DType::BF16)]);
            assert!(
                plan.as_plan()
                    .lower_with_quantizer(&graph, true, &storage, kernel)
                    .is_err()
            );
        }
        assert!(
            tiles.graph[step.node]
                .kernel_name
                .starts_with("fake_quantize_")
        );
    }
    let module = PtxGraph::from(tiles).with_target(PtxTarget {
        compute_capability: (8, 9),
        ..PtxTarget::sm80()
    });
    assert_ne!(
        module.kernel_name(quantizers[0].node),
        module.kernel_name(quantizers[1].node)
    );
    let src = module.to_ptx();
    for instruction in [
        "fake_quantize_q4_0",
        "fake_quantize_q8_0",
        "shfl.sync",
        "div.rn.f32",
        "cvt.rn.f16.f32",
        "cvt.f32.f16",
        "cvt.rzi.f32.f32",
    ] {
        assert!(src.contains(instruction), "missing {instruction}");
    }
    assemble(&src)
}

fn assemble(src: &str) -> Result<()> {
    if let Some(bin) = std::env::var_os("TNSR_PTXAS") {
        let mut child = Command::new(bin)
            .args(["-arch=sm_89", "-o", "/dev/null", "-"])
            .stdin(Stdio::piped())
            .spawn()?;
        child.stdin.take().unwrap().write_all(src.as_bytes())?;
        assert!(child.wait()?.success());
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn fake_quantize_cuda_forward_ste_and_changed_masters() -> Result<()> {
    let mut gpu = PtxExecutor::try_new()?;
    for format in [Q4_0, Q8_0] {
        let mut w: Vec<f32> = (0..192).map(|i| (i % 31) as f32 / 7. - 1.5).collect();
        w[..4].copy_from_slice(&[8., -8., 0.5, -0.5]);
        w[32..64].fill(0.);
        w[64..68].copy_from_slice(&[-127., 127., 1.5, -1.5]);
        let master = Parameter::new(w.clone(), vec![3, 64]);
        let x = TensorExpr::from(master.clone()).fake_quantize(format)?;
        let forward: TensorGraph<f32> = x.clone().into();
        assert_eq!(
            gpu.execute(&forward, HashMap::new())?,
            fake_quantize(&w, 64, format)?
        );
        let y = x.cast(ValueDType::BF16).cast(ValueDType::F32);
        let loss = (y.clone() * y).reshape(vec![192]).reduce_sum(0);
        let mut graph = TensorGraph::new();
        let root = graph.add_expr(&loss, false);
        let graph = graph.with_gradients(root);
        let mut mixed = MixedExecutor::new(&graph, MatMulPrecision::StrictF32, true)?;
        for k in [8., 4.] {
            w[0] = k;
            w[1] = -k;
            master.set_values(w.clone())?;
            let mut cpu = SimpleExecutor::new();
            cpu.execute(&graph, HashMap::new())?;
            mixed.upload(HashMap::new())?;
            mixed.run()?;
            assert_eq!(
                mixed.gradients(&graph)?[&master.id()],
                cpu.get_gradients(&graph)[&master.id()]
            );
            assert_eq!(master.values()?, w);
        }
    }
    Ok(())
}

fn decoder_graph() -> Result<(TensorGraph<f32, WithGrad>, crate::graph::NodeIndex)> {
    use crate::tensor::IndexTensor;
    use tnsr_core::quantization::WeightPolicy;
    use tnsr_nn::{RotaryDecoder, RotaryDecoderConfig};
    let decoder = RotaryDecoder::new(
        RotaryDecoderConfig {
            vocab: 64,
            width: 32,
            layers: 1,
            heads: 4,
            hidden: 64,
            max_sequence: 8,
            ..RotaryDecoderConfig::RUST_126M
        },
        17,
    )?;
    let tokens = IndexTensor::constant(vec![1, 2, 1, 4], vec![1, 4])?;
    let targets = IndexTensor::constant(vec![2, 1, 4, 5], vec![1, 4])?;
    let logits = decoder.qat_forward_with_masks(
        tokens,
        ValueDType::F32,
        &[],
        WeightPolicy {
            matrices: Q4_0,
            embedding: Q8_0,
        },
    )?;
    let loss = logits.indexed_cross_entropy_indices(targets).mean_all();
    let mut graph = TensorGraph::new();
    let root = graph.add_expr(&loss, false);
    Ok((graph.with_gradients(root), root))
}

#[test]
fn fake_quantize_offline_compiles_decoder_loss_and_gradients() -> Result<()> {
    let (graph, _) = decoder_graph()?;
    let plan = PtxExecutionPlan::build(&graph)?;
    let mut tiles = plan
        .as_plan()
        .lower_with_quantizer(&graph, false, &HashMap::new(), kernel)?;
    tiles.optimize_indices()?;
    for (format, expected) in [(Q4_0, 5), (Q8_0, 1)] {
        let count=plan.steps().iter().filter(|step|step.action==PtxPlanAction::Kernel && matches!(graph[step.node],TensorGraphNode::FakeQuantize{format:f,..} if f==format)).count();
        assert_eq!(count, expected);
    }
    let module = PtxGraph::from(tiles).with_target(PtxTarget {
        compute_capability: (8, 9),
        ..PtxTarget::sm80()
    });
    assemble(&module.to_ptx())
}

#[test]
#[ignore = "requires a CUDA device"]
fn fake_quantize_cuda_decoder_loss_and_gradients() -> Result<()> {
    let (graph, root) = decoder_graph()?;
    let mut cpu = SimpleExecutor::new();
    cpu.execute(&graph, HashMap::new())?;
    let mut gpu = MixedExecutor::new(&graph, MatMulPrecision::StrictF32, true)?;
    gpu.upload(HashMap::new())?;
    gpu.run()?;
    let expected = cpu.get_value(root).unwrap()[0];
    let actual = gpu.read(root)?[0];
    assert!(
        (expected - actual).abs() < 1e-4,
        "CPU loss {expected} vs GPU {actual}"
    );
    let reference = cpu.get_gradients(&graph);
    let gradients = gpu.gradients(&graph)?;
    assert_eq!(gradients.len(), reference.len());
    for (id, values) in reference {
        assert_eq!(gradients[&id].len(), values.len());
        for (i, (gpu, cpu)) in gradients[&id].iter().zip(values).enumerate() {
            assert!(
                (cpu - gpu).abs() <= 1e-4 * (1. + cpu.abs()),
                "parameter {id} gradient {i}: CPU {cpu} vs GPU {gpu}"
            );
        }
    }
    Ok(())
}

mod fp8;
