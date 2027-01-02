//! Exercise the actual mixed CUDA planner. A successful fallback alone is not
//! evidence that the generated indexed loads and stores are correct.
use super::*;
use crate::tensor::{
    Parameter, TensorExpr,
    ValueDType::{BF16, F32},
};

fn data(n: usize, revision: usize) -> Vec<f32> {
    // Deliberately include halfway cases for BF16. The period differs from
    // the stride of every input so an incorrect batch or slice offset shows up.
    (0..n)
        .map(|i| ((i * 37 + revision * 101) % 4093) as f32 / 1024.0 - 2.0)
        .collect()
}

fn same(expected: &[f32], actual: &[f32]) {
    assert_eq!(expected.len(), actual.len());
    for (i, (&a, &b)) in expected.iter().zip(actual).enumerate() {
        assert!(
            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
            "element {i}: {a:?}/{:08x} vs {b:?}/{:08x}",
            a.to_bits(),
            b.to_bits()
        );
    }
}

fn plans<G>(
    graph: &TensorGraph<f32, G>,
    replay: bool,
    options: MixedOptions,
) -> Result<[MixedExecutor; 2]> {
    let compile =
        |opts| MixedExecutor::new_with_options(graph, MatMulPrecision::Tf32x3, replay, opts);
    let reference = compile(MixedOptions {
        indexed_fusion: false,
        contraction_fusion: false,
        ..options
    })?;
    let fused = compile(options)?;
    let labels = fused.kernel_labels();
    if options.indexed_fusion {
        assert!(
            labels.iter().any(|s| s.contains("indexed fusion")),
            "expected indexed fusion in {labels:?}"
        );
    }
    assert!(
        fused.info().kernels < reference.info().kernels,
        "{labels:?}"
    );
    Ok([reference, fused])
}

fn check_output(
    pair: &mut [MixedExecutor; 2],
    output: NodeIndex,
    inputs: HashMap<String, Vec<f32>>,
) -> Result<()> {
    let [reference, fused] = pair;
    reference.upload(inputs.clone())?;
    fused.upload(inputs)?;
    reference.run()?;
    fused.run()?;
    same(&reference.read(output)?, &fused.read(output)?);
    Ok(())
}

#[test]
fn indexed_shared_slices_with_broadcast_and_replay() -> Result<()> {
    if !tests::cuda_available() {
        return Ok(());
    }
    // The two results share both slices. Odd extents leave a partial last block.
    let (b, rows, groups, half) = (2, 35, 4, 15);
    let width = 2 * half * groups;
    let x = TensorExpr::input("x", vec![b, rows, width])
        .cast(BF16)
        .reshape(vec![b, rows, groups, 2 * half])
        .permute(vec![0, 2, 1, 3])
        .cast(F32);
    let a = x.clone().narrow(3, 0, half);
    let b_slice = x.narrow(3, half, half);
    let scale = TensorExpr::input("scale", vec![1, 1, rows, half]);
    let y = TensorExpr::concat(
        &[
            a.clone() * scale.clone() - b_slice.clone(),
            a + b_slice * scale,
        ],
        3,
    )
    .cast(BF16);
    let mut graph = TensorGraph::new();
    let output = graph.add_expr(&y, false);
    for replay in [false, true] {
        let mut pair = plans(
            &graph,
            replay,
            MixedOptions {
                indexed_fusion: true,
                ..Default::default()
            },
        )?;
        for revision in 0..3 {
            let mut feed = data(b * rows * width, revision);
            if revision == 1 {
                feed[..6].copy_from_slice(&[
                    -0.0,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NAN,
                    f32::MIN_POSITIVE,
                    -1.0,
                ]);
            }
            check_output(
                &mut pair,
                output,
                HashMap::from([
                    ("x".into(), feed),
                    ("scale".into(), data(rows * half, revision + 3)),
                ]),
            )?;
        }
    }
    Ok(())
}

#[test]
fn indexed_autograd_overlapping_slices_preserve_padded_gradient_joins() -> Result<()> {
    if !tests::cuda_available() {
        return Ok(());
    }
    let (batch, rows, width) = (2, 43, 144);
    let master = Parameter::new(data(batch * rows * width, 0), vec![batch, rows, width]);
    let x = TensorExpr::from(master.clone()).cast(BF16);
    let slice = |start| {
        x.clone()
            .narrow(2, start, 96)
            .reshape(vec![batch, rows, 4, 24])
            .permute(vec![0, 2, 1, 3])
            .cast(F32)
    };
    let scale = TensorExpr::input("scale", vec![batch, 4, rows, 24]);
    // Both contributions must be rounded before the BF16 gradient add.
    // Concat and zero padding occur exclusively in the generated adjoint.
    let loss = ((slice(0) * scale.clone()) + (slice(32) * (scale + 0.00390625))).mean_all();
    let mut graph = TensorGraph::new();
    let output = graph.add_expr(&loss, false);
    let graph = graph.with_gradients(output);
    let mut pair = plans(
        &graph,
        true,
        MixedOptions {
            indexed_fusion: true,
            ..Default::default()
        },
    )?;
    for revision in 0..2 {
        check_output(
            &mut pair,
            output,
            HashMap::from([("scale".into(), data(batch * rows * 96, revision + 1))]),
        )?;
        let reference = pair[0].gradients(&graph)?;
        let fused = pair[1].gradients(&graph)?;
        let grad = &reference[&master.id()];
        assert!(grad.iter().any(|x| *x != 0.));
        assert!(
            grad.chunks_exact(width)
                .all(|row| row[128..].iter().all(|x| *x == 0.))
        );
        same(grad, &fused[&master.id()]);
    }
    Ok(())
}

#[test]
fn contraction_reads_sliced_bf16_operands_through_views() -> Result<()> {
    if !tests::cuda_available() {
        return Ok(());
    }
    let (batch, rows, groups, depth) = (2, 64, 8, 32);
    let width = groups * depth;
    let shape = vec![batch, rows, 3 * width];
    let packed = TensorExpr::input("packed", shape.clone()).cast(BF16);
    let slice = |offset| {
        packed
            .clone()
            .narrow(2, offset, width)
            .reshape(vec![batch, rows, groups, depth])
            .permute(vec![0, 2, 1, 3])
    };
    let mut graph = TensorGraph::new();
    let output = graph.add_expr(&slice(width).matmul(slice(2 * width).transpose()), false);
    let mut pair = plans(
        &graph,
        true,
        MixedOptions {
            contraction_fusion: true,
            ..Default::default()
        },
    )?;
    let labels = pair[1].kernel_labels();
    assert!(
        !labels.iter().any(|s| s.contains("Narrow Kernel")),
        "{labels:?}"
    );
    assert!(
        labels
            .iter()
            .any(|s| s.contains("MatMulRegion")
                && s.contains(&format!("inputs=[{shape:?}, {shape:?}]"))),
        "{labels:?}"
    );
    for revision in 0..2 {
        check_output(
            &mut pair,
            output,
            HashMap::from([("packed".into(), data(batch * rows * 3 * width, revision))]),
        )?;
    }
    Ok(())
}

#[test]
fn indexed_and_contraction_fusion_preserve_resident_updates() -> Result<()> {
    use crate::ptx::resident::{AdamGroup, ResidentAdam};
    if !tests::cuda_available() {
        return Ok(());
    }
    // Distinct owners prevent either execution from seeing the other's masters.
    // Run enough updates to return to the original captured storage addresses.
    let train = |enable| -> Result<Vec<[Vec<f32>; 5]>> {
        let (batch, rows, groups, depth) = (2, 64, 4, 32);
        let width = groups * depth;
        let shape = vec![batch, rows, width * 2];
        let master = Parameter::new(data(shape.iter().product(), 2), shape.clone());
        let packed = TensorExpr::from(master.clone()).cast(BF16);
        let view = |offset| {
            packed
                .clone()
                .narrow(2, offset, width)
                .reshape(vec![batch, rows, groups, depth])
                .permute(vec![0, 2, 1, 3])
        };
        let rhs = view(width).cast(F32);
        let a = rhs.clone().narrow(3, 0, depth / 2);
        let b = rhs.narrow(3, depth / 2, depth / 2);
        let rhs = TensorExpr::concat(&[a.clone() + b.clone(), a - b], 3).cast(BF16);
        let y = view(0).matmul(rhs.transpose()).cast(F32);
        let loss = (y * TensorExpr::input("weights", vec![batch, groups, rows, rows])).mean_all();
        let mut graph = TensorGraph::new();
        let output = graph.add_expr(&loss, false);
        let graph = graph.with_gradients(output);
        let mut owner = ResidentAdam::new_with_graph_replay(
            vec![(master.clone(), 0)],
            vec![AdamGroup::new(0.002)],
        )?;
        owner.begin_step()?;
        let mut executor = owner.mixed_executor_with_options(
            &graph,
            MatMulPrecision::Tf32x3,
            MixedOptions {
                indexed_fusion: enable,
                contraction_fusion: enable,
                incremental_allocation_reuse: true,
                direct_master_bindings: true,
                physical_order_casts: true,
                ..Default::default()
            },
        )?;
        if enable {
            let labels = executor.kernel_labels();
            assert!(
                labels.iter().any(|s| s.contains("indexed fusion")),
                "{labels:?}"
            );
            let prefix = format!("inputs=[{shape:?},");
            assert!(
                labels
                    .iter()
                    .any(|s| s.contains("MatMulRegion") && s.contains(&prefix)),
                "{labels:?}"
            );
            assert!(executor.info().reused_allocations > 0);
        }
        let mut history = Vec::new();
        for step in 0..3 {
            if step > 0 {
                owner.begin_step()?;
            }
            let inputs =
                HashMap::from([("weights".into(), data(batch * groups * rows * rows, step))]);
            owner.accumulate_mixed(&mut executor, &graph, inputs, HashMap::new())?;
            owner.step(1.0)?;
            let id = master.id();
            let moments = owner.moments()?.remove(&id).unwrap();
            history.push([
                executor.read(output)?,
                owner.gradients()?.remove(&id).unwrap(),
                master.values()?,
                moments.first,
                moments.second,
            ]);
        }
        Ok(history)
    };
    let baseline = train(false)?;
    let fused = train(true)?;
    for (old, new) in baseline.iter().zip(&fused) {
        for (a, b) in old.iter().zip(new) {
            assert!(a.iter().all(|x| x.is_finite()));
            same(a, b);
        }
    }
    Ok(())
}

#[test]
fn contraction_arithmetic_producers_round_before_matmul() -> Result<()> {
    if !tests::cuda_available() {
        return Ok(());
    }
    // Odd row and column counts exercise partial tiles on both output axes.
    let (batch, m, k, n) = (2, 33, 48, 31);
    let lhs = |name| TensorExpr::input(name, vec![batch, m, k]).cast(BF16);
    let rhs = |name| TensorExpr::input(name, vec![batch, k, n]).cast(BF16);
    let y = (lhs("a") + lhs("b")).matmul(rhs("c") * rhs("d"));
    let mut graph = TensorGraph::new();
    let output = graph.add_expr(&y, false);
    let mut pair = plans(
        &graph,
        true,
        MixedOptions {
            contraction_fusion: true,
            ..Default::default()
        },
    )?;
    let labels = pair[1].kernel_labels();
    assert_eq!(
        labels
            .iter()
            .filter(|s| s.contains("contraction fusion BF16"))
            .count(),
        1,
        "{labels:?}"
    );
    for revision in 0..2 {
        check_output(
            &mut pair,
            output,
            HashMap::from([
                ("a".into(), data(batch * m * k, revision)),
                ("b".into(), data(batch * m * k, revision + 1)),
                ("c".into(), data(batch * k * n, revision + 2)),
                ("d".into(), data(batch * k * n, revision + 3)),
            ]),
        )?;
    }
    Ok(())
}
