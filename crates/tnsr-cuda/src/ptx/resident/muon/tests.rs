use super::*;
use crate::graph::TensorGraph;
use crate::ptx::PtxGraph;
use crate::tile::{TileGraph, graph::TileRegionKernel};
use cudarc::driver::CudaContext;
use tnsr_training::{AdamGroup, MuonConfig};

#[test]
fn muon_kernels_lower_without_device() -> Result<()> {
    let mut kernels = Vec::new();
    let mut target = PtxTarget::sm80();
    target.compute_capability = (8, 9);
    assert!(Plan::build(target, &mut kernels, 0, 7).is_err());
    assert!(Plan::build(target, &mut kernels, usize::MAX, 2).is_err());
    for (m, n) in [
        (3, 5),
        (5, 3),
        (768, 768),
        (2304, 768),
        (768, 2048),
        (2048, 768),
    ] {
        let plan = Plan::build(target, &mut kernels, m, n)?;
        let groups = (m * n).div_ceil(256);
        assert_eq!(plan.direction.config.grid_dim.0 as usize, groups);
        assert_eq!(plan.finish.config.grid_dim, plan.direction.config.grid_dim);
        assert_eq!(plan.sums.len(), if groups == 1 { 0 } else { 2 });
        for product in [plan.gram, plan.square, plan.project] {
            let params = &kernels[product.id].params;
            assert_eq!(params.len(), 3);
            assert!(params[0].is_input && params[1].is_input && !params[2].is_input);
        }
    }
    let count = kernels.len();
    let mut tiles = TileGraph::from_graph(&TensorGraph::<f32>::new());
    tiles.region_kernels = kernels
        .into_iter()
        .enumerate()
        .map(|(region_id, ir)| TileRegionKernel { region_id, ir })
        .collect();
    tiles.optimize_indices()?;
    let graph = PtxGraph::from(tiles).with_target(target);
    let ptx = graph.to_ptx();
    for id in 0..count {
        let name = graph.region_kernel_name(id).context("missing kernel")?;
        assert!(ptx.contains(&format!(".entry {name}(")), "{name}");
    }
    assert!(ptx.contains("wmma.mma.sync"));
    Ok(())
}

#[test]
fn muon_device_matches_reference_on_mixed_shapes() -> Result<()> {
    let device = match CudaContext::new(0) {
        Ok(device) => device,
        Err(_) if std::env::var("TNSR_REQUIRE_CUDA").as_deref() != Ok("1") => return Ok(()),
        Err(err) => return Err(err.into()),
    };
    let stream = device.new_stream()?;
    let shapes = [(3, 5), (5, 3), (32, 64), (64, 32), (17, 17), (5, 3)];
    let mut ws = MuonWorkspace::new(stream.clone(), &shapes)?;
    let mut group = AdamGroup::new(0.01);
    group.weight_decay = 0.1;
    for (rows, cols) in shapes {
        let len = rows * cols;
        let mut w = vec![0.5; len];
        let mut v = vec![0.02; len];
        let g: Vec<f32> = (0..len)
            .map(|i| ((i * 13 + i / 5) % 37) as f32 / 19. - 0.9)
            .collect();
        let grad = stream.memcpy_stod(&g)?;
        let mut status = stream.alloc_zeros::<f32>(len.div_ceil(256))?;
        for steps in [2, 5] {
            let config = MuonConfig {
                steps,
                ..Default::default()
            };
            let weight = stream.memcpy_stod(&w)?;
            let velocity = stream.memcpy_stod(&v)?;
            let mut next_velocity = stream.alloc_zeros::<f32>(len)?;
            let mut next_weight = stream.alloc_zeros::<f32>(len)?;
            let scale = config.update_scale(rows, cols);
            let launches = ws.update(
                rows,
                cols,
                &grad.as_view(),
                &velocity.as_view(),
                &weight,
                &mut next_velocity.as_view_mut(),
                &mut next_weight,
                &mut status.as_view_mut(),
                0.8,
                config.momentum,
                steps,
                group.learning_rate,
                group.weight_decay,
                scale,
            )?;
            assert_eq!(launches, 3 + steps * 5 + usize::from(len > 256));
            config.step([rows, cols], &mut w, &g, &mut v, &group, 0.8)?;
            assert!(stream.memcpy_dtov(&status)?.iter().all(|s| *s == 0.));
            for (actual, expected) in stream.memcpy_dtov(&next_velocity)?.iter().zip(&v) {
                assert!((actual - expected).abs() < 1e-6);
            }
            // Tensor-core products round their operands to TF32.
            let tolerance = if rows.min(cols) >= 32 { 1e-4 } else { 2e-6 };
            for (actual, expected) in stream.memcpy_dtov(&next_weight)?.iter().zip(&w) {
                assert!(
                    (actual - expected).abs() < tolerance,
                    "{rows}x{cols} after {steps}: {actual} != {expected}"
                );
            }
        }
    }
    Ok(())
}
