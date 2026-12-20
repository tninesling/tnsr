//! Integration tests covering shared tensor graphs across backends and neural layers.
mod checkpoint;
mod linear;
mod mask;
mod segments;

/// Existing facade paths and direct package imports share the same types.
#[test]
fn graph_passes_between_packages_without_conversion() -> anyhow::Result<()> {
    use tnsr::Executor;
    let input = tnsr_core::tensor::TensorExpr::<f32>::input("x", vec![2]);
    let layer: tnsr::tensor::TensorExpr<f32> = tnsr_nn::relu(input);
    let graph: tnsr_core::graph::TensorGraph<f32> = layer.into();
    let mut cpu = tnsr::Runtime::<f32>::with_backend(tnsr_core::Backend::Cpu)?;
    let output = cpu.execute(
        &graph,
        std::collections::HashMap::from([("x".into(), vec![-1., 2.])]),
    )?;
    assert_eq!(output, [0., 2.]);
    let tiles: tnsr::tile::TileGraph = tnsr_tile::TileGraph::from_graph(&graph);
    assert!(tiles.graph.node_count() > 0);
    #[cfg(feature = "cuda")]
    let _: tnsr::ptx::PtxGraph = tnsr_cuda::PtxGraph::from(tiles);
    Ok(())
}

#[test]
fn compiler_fuses_a_layer_and_lowers_one_matrix_kernel() -> anyhow::Result<()> {
    use tnsr::compiler::{ExecutionPlan, PlanAction};
    use tnsr_core::tensor::TensorExpr;
    let lhs = TensorExpr::input("lhs", vec![4, 8]);
    let rhs = TensorExpr::input("rhs", vec![8, 6]);
    let bias = TensorExpr::input("bias", vec![4, 6]);
    let graph: tnsr::graph::TensorGraph<f32> = tnsr_nn::relu(lhs.matmul(rhs) + bias).into();
    let mut plan: tnsr_compiler::ExecutionPlan = ExecutionPlan::build(&graph)?;
    let scorer: tnsr::tile::AnalyticalFusionScorer =
        tnsr_compiler::AnalyticalFusionScorer::default();
    plan.select_fusion(&graph, &scorer)?;
    assert!(
        plan.fusion_decisions()
            .iter()
            .any(|d| d.alternatives.len() > 1)
    );
    assert_eq!(plan.matmul_regions()[0].epilogue_operations.len(), 2);
    let kernels: Vec<_> = plan
        .steps()
        .iter()
        .filter(|step| !matches!(step.action, PlanAction::Upload))
        .collect();
    assert_eq!(kernels.len(), 1);
    assert_eq!(kernels[0].action, PlanAction::MatMulRegion(0));
    let mut tiles: tnsr_tile::TileGraph = plan.lower(&graph)?;
    tiles.optimize_indices()?;
    assert_eq!(tiles.matmul_region_kernels.len(), 1);
    assert!(tiles.region_kernels.is_empty());
    assert!(
        tiles
            .physical_nodes
            .as_ref()
            .is_some_and(|nodes| nodes.is_empty())
    );
    #[cfg(feature = "cuda")]
    {
        let ptx = tnsr::ptx::PtxGraph::from(tiles).to_ptx();
        assert_eq!(ptx.matches(".visible .entry").count(), 1);
    }
    Ok(())
}

#[test]
fn runtime_gradients_update_shared_training_parameters() -> anyhow::Result<()> {
    use tnsr_core::{
        graph::TensorGraph,
        tensor::{Parameter, TensorExpr},
    };
    use tnsr_runtime::{Backend, Executor};
    let weight = Parameter::new(vec![2.0_f32], vec![1]);
    let x = TensorExpr::from(weight.clone());
    let mut graph = TensorGraph::new();
    let loss = graph.add_expr(&(x.clone() * x).mean_all(), false);
    let graph = graph.with_gradients(loss);
    let mut runtime: tnsr_runtime::Runtime<f32> = tnsr::Runtime::<f32>::with_backend(Backend::Cpu)?;
    runtime.execute(&graph, Default::default())?;
    let optimizer: tnsr_training::SGD = tnsr::optimizer::SGD::new(0.25);
    optimizer.step(&graph, &runtime.get_gradients(&graph));
    assert_eq!(weight.values()?, [1.0]);
    runtime.execute(&graph, Default::default())?;
    assert_eq!(runtime.get_value(loss), Some(vec![1.0]));
    let options: tnsr_training::MixedOptions = tnsr::training::MixedOptions::default();
    assert_eq!(options.streaming_attention_layers, 0);
    #[cfg(feature = "cuda")]
    let _: tnsr::ptx::mixed::MixedOptions = options;
    Ok(())
}

#[cfg(any(feature = "ptx", feature = "cuda"))]
#[test]
fn ptx_writer_can_render_a_kernel_without_a_device() {
    use tnsr::ptx::{Bump, Function, Inst, Module};
    let arena = Bump::new();
    let mut entry = Function::new("probe", &arena);
    entry.add_inst(Inst::Ret);
    let mut module = Module::new_with_target((8, 9));
    module.add_function(entry);
    let ptx = module.to_string();
    assert!(ptx.contains(".target sm_89"));
    assert!(ptx.contains(".entry probe()"));
    assert!(ptx.contains("ret;"));
}
