use super::*;
use tnsr_core::tensor::TensorExpr;

#[test]
fn graph_peak_observes_last_uses_and_casts() -> Result<()> {
    let input = TensorExpr::input("x", vec![7]);
    let graph: TensorGraph<f32> = input.cast(ValueDType::BF16).exp().exp().into();
    // At the cast, input and result coexist. Each subsequent exp needs two BF16 rows.
    assert_eq!(logical_peak_bytes(&graph)?, 7 * (4 + 2));
    // Retaining the input for the first exp adds a second BF16 row at peak.
    let held = scheduled_peak_bytes(&graph, |_, mut a| {
        if a.first == 0 {
            a.last = 2;
        }
        a
    })?;
    assert_eq!(held, 7 * (4 + 2 + 2));
    assert!(
        scheduled_peak_bytes(&graph, |_, a| LiveTensor {
            last: usize::MAX,
            ..a
        })
        .is_err()
    );
    let mut huge = TensorGraph::<f32>::new();
    huge.graph.add_node(TensorGraphNode::Input {
        name: "x",
        shape: vec![usize::MAX, 2],
    });
    assert!(logical_peak_bytes(&huge).is_err());
    Ok(())
}

#[test]
fn packed_state_counts_parameter_tails_and_muon_workspace() -> Result<()> {
    let matrix = Parameter::new(vec![0.; 258], vec![2, 129]);
    let bias = Parameter::new(vec![0.; 3], vec![3]);
    let expr =
        TensorExpr::from(matrix.clone()).mean_all() + TensorExpr::from(bias.clone()).mean_all();
    let mut graph = TensorGraph::new();
    let output = graph.add_expr(&expr, false);
    let graph = graph.with_gradients(output);
    let groups = [AdamGroup::new(1e-3)];
    let estimate = |ids: &[usize], packed| {
        TrainingFootprint::estimate(
            &graph,
            vec![(matrix.clone(), 0), (bias.clone(), 0), (matrix.clone(), 0)],
            &groups,
            ids,
            packed,
        )
    };
    let adam = estimate(&[], false)?;
    assert_eq!(adam.weights_bytes, 261 * 8);
    assert_eq!(adam.gradients_bytes, 1024 * 4);
    assert_eq!(adam.moments_bytes, 2 * 1024 * 8);
    let packed = estimate(&[], true)?;
    assert_eq!(packed.moments_bytes, 2 * (65 + 2 + 1 + 1) * 8);
    assert_eq!(packed.scratch_bytes, 2 * 258 * 8);
    let fused = |ids: &[usize]| {
        TrainingFootprint::estimate_with_storage(
            &graph,
            vec![(matrix.clone(), 0), (bias.clone(), 0)],
            &groups,
            ids,
            MomentStorage::FusedPacked,
        )
    };
    let compact = fused(&[])?;
    assert_eq!(compact.moments_bytes, packed.moments_bytes);
    assert_eq!(compact.scratch_bytes, 16);
    let mixed = estimate(&[matrix.id()], true)?;
    let hybrid = fused(&[matrix.id()])?;
    assert_eq!(hybrid.moments_bytes, mixed.moments_bytes);
    assert_eq!(hybrid.scratch_bytes, (258 + 1 + 258 + 4) * 8);
    assert_eq!(mixed.moments_bytes, (65 + 2 + 2 * (1 + 1)) * 8);
    assert_eq!(mixed.scratch_bytes, (258 + 3 + 258 + 4) * 8);
    assert_eq!(
        estimate(&[matrix.id()], false)?.moments_bytes,
        (1024 + 3) * 8
    );
    assert!(estimate(&[bias.id()], false).is_err());
    let impostor = Parameter::new_with_id(matrix.id(), vec![0.; 258], vec![2, 129]);
    assert!(
        TrainingFootprint::estimate(&graph, vec![(impostor, 0), (bias, 0)], &groups, &[], false)
            .is_err()
    );
    assert!(TrainingFootprint::estimate(&graph, vec![(matrix, 0)], &groups, &[], false).is_err());
    Ok(())
}

#[test]
fn choose_first_fit_honors_reserve_and_checks_overflow() -> Result<()> {
    let small = TrainingFootprint {
        graph_bytes: 150,
        weights_bytes: 100,
        gradients_bytes: 50,
        moments_bytes: 200,
        scratch_bytes: 100,
    };
    let large = TrainingFootprint {
        graph_bytes: 300,
        ..small
    };
    let options = [large, small];
    assert_eq!(MemoryBudget::new(800, 50)?.select(&options)?, Some(0));
    assert_eq!(MemoryBudget::new(800, 200)?.select(&options)?, Some(1));
    assert_eq!(MemoryBudget::new(800, 201)?.select(&options)?, None);
    assert!(MemoryBudget::new(800, 800).is_err());
    let bad = TrainingFootprint {
        graph_bytes: usize::MAX,
        ..small
    };
    assert!(MemoryBudget::new(800, 0)?.select(&[small, bad]).is_err());
    Ok(())
}

#[test]
fn supplied_replay_graph_uses_its_own_schedule() -> Result<()> {
    let p = Parameter::new(vec![0.; 64], vec![64]);
    let mut x = TensorExpr::from(p.clone());
    for _ in 0..16 {
        x = x.exp();
    }
    let mut graph = TensorGraph::new();
    let loss = graph.add_expr(&x.mean_all(), false);
    let graph = graph.with_gradients(loss);
    let (replay, stats) = graph.clone().checkpoint_every(4)?;
    assert!(stats.recomputed_nodes > 0);
    let estimate = |g| {
        TrainingFootprint::estimate(g, vec![(p.clone(), 0)], &[AdamGroup::new(1e-3)], &[], false)
    };
    let candidates = [estimate(&graph)?, estimate(&replay)?];
    assert!(candidates[1].graph_bytes < candidates[0].graph_bytes);
    let budget = MemoryBudget::new(candidates[1].total_bytes()?, 0)?;
    assert_eq!(budget.select(&candidates)?, Some(1));
    Ok(())
}
