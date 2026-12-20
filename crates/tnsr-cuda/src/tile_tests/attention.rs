use crate::graph::TensorGraph;
use crate::tile::test_support::attention::*;
use crate::tile::{BatchedAttentionBf16TilePolicy, MatMulResources};

fn extent(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1_usize, |n, &d| n.checked_mul(d))
}

#[test]
fn batched_attention_explicit_async_pipeline_is_all_or_nothing() {
    use crate::tile::{MatMulPipeline, MatMulSharedLayout};
    for policy in [
        BatchedAttentionBf16TilePolicy::TallScores,
        BatchedAttentionBf16TilePolicy::WideScores,
    ] {
        for (m, n, k) in [(512, 512, 64), (512, 64, 512), (64, 512, 512)] {
            let mut r = fixture(8, 8, m, n, k);
            model_views(&mut r);
            let c = policy.candidate(&r, resources(), true).unwrap();
            assert_eq!(
                c.schedule.pipeline_stages, 1,
                "raw geometry must not inherit staging"
            );
            for layout in [
                MatMulSharedLayout::Auto,
                MatMulSharedLayout::Contiguous,
                MatMulSharedLayout::Padded,
            ] {
                let s = c
                    .configure(&r, layout, MatMulPipeline::Auto, true, resources())
                    .unwrap();
                assert_eq!(s.pipeline_stages, 2);
                assert_eq!(s.copy_bytes, 16);
                assert_eq!(s.async_operands, (true, true));
                assert!(s.reuse_shared_memory);
                assert!(s.conservative_two_block_fit(resources()));
                let mut selected = r.clone();
                selected.schedule = s;
                let mut tiles = crate::tile::TileGraph::from_graph(&TensorGraph::<f32>::new());
                tiles.add_matmul_regions(&[selected]).unwrap();
                tiles.optimize_indices().unwrap();
                let source = crate::ptx::PtxGraph::from(tiles)
                    .with_target(crate::ptx::PtxTarget::sm80())
                    .module_source();
                assert!(source.contains("cp.async"));
                assert!(source.contains("wmma.mma"));
                assert!(source.contains(&format!("shared[{}]", s.shared_mem_bytes())));
            }
            assert!(
                c.configure(
                    &r,
                    MatMulSharedLayout::Auto,
                    MatMulPipeline::Synchronous,
                    true,
                    resources()
                )
                .is_none()
            );
            assert!(
                c.configure(
                    &r,
                    MatMulSharedLayout::Auto,
                    MatMulPipeline::Auto,
                    false,
                    resources()
                )
                .is_none()
            );
            let budget = MatMulResources {
                shared_bytes_per_sm: 63 * 1024,
                ..resources()
            };
            assert!(
                c.configure(
                    &r,
                    MatMulSharedLayout::Auto,
                    MatMulPipeline::Auto,
                    true,
                    budget
                )
                .is_none()
            );
            let mut changed = r.clone();
            changed.inputs[0].tensor.out_of_bounds = Some(crate::tile::ScalarValue::F32(0));
            assert!(
                c.configure(
                    &changed,
                    MatMulSharedLayout::Auto,
                    MatMulPipeline::Auto,
                    true,
                    resources()
                )
                .is_none()
            );
        }
    }
}

#[test]
fn batched_attention_rectangle_gpu_matches_all_bf16_output_bits_and_nonfinite_classes() {
    use crate::ptx::linear::program::Kernel;
    use crate::ptx::{PtxGraph, PtxTarget};
    use crate::tile::{MatMulPipeline, MatMulSharedLayout, TileGraph};
    use cudarc::driver::{CudaContext, DevicePtr, LaunchConfig};
    let device = match CudaContext::new(0) {
        Ok(device) => device,
        Err(error) => {
            assert_ne!(
                std::env::var("TNSR_REQUIRE_CUDA").as_deref(),
                Ok("1"),
                "{error}"
            );
            return;
        }
    };
    let target = PtxTarget::from_context(&device).unwrap();
    assert!(
        target.compute_capability.0 >= 8,
        "BF16 asynchronous rectangle test requires SM80+"
    );
    let stream = device.new_stream().unwrap();
    let limits = target.matmul_resources;
    for (policy, batch, heads, m, n, k) in [
        (
            BatchedAttentionBf16TilePolicy::TallScores,
            8,
            8,
            512,
            512,
            64,
        ),
        (
            BatchedAttentionBf16TilePolicy::WideScores,
            8,
            8,
            512,
            512,
            64,
        ),
        (
            BatchedAttentionBf16TilePolicy::TallScores,
            8,
            8,
            512,
            64,
            512,
        ),
        (
            BatchedAttentionBf16TilePolicy::WideScores,
            8,
            8,
            64,
            512,
            512,
        ),
        (
            BatchedAttentionBf16TilePolicy::TallScoresByGrid,
            1,
            16,
            512,
            512,
            64,
        ),
        (
            BatchedAttentionBf16TilePolicy::TallScoresByGrid,
            2,
            8,
            512,
            512,
            64,
        ),
    ] {
        let mut baseline = fixture(batch, heads, m, n, k);
        model_views(&mut baseline);
        let c = policy.candidate(&baseline, limits, true).unwrap();
        let mut candidate = baseline.clone();
        candidate.schedule = c
            .configure(
                &baseline,
                MatMulSharedLayout::Auto,
                MatMulPipeline::Auto,
                true,
                limits,
            )
            .unwrap();
        baseline
            .configure_pipeline(MatMulSharedLayout::Auto, MatMulPipeline::Auto, true, limits)
            .unwrap();
        baseline.schedule = baseline.schedule.with_shared_memory_reuse(true);
        let mut a = stream
            .alloc_zeros::<half::bf16>(extent(&baseline.inputs[0].source_shape).unwrap())
            .unwrap();
        let mut b = stream
            .alloc_zeros::<half::bf16>(extent(&baseline.inputs[1].source_shape).unwrap())
            .unwrap();
        let output_len = extent(&baseline.output_shape).unwrap();
        let outputs = [
            stream.alloc_zeros::<half::bf16>(output_len).unwrap(),
            stream.alloc_zeros::<half::bf16>(output_len).unwrap(),
        ];
        let kernels: [Kernel; 2] = [&baseline, &candidate]
            .into_iter()
            .enumerate()
            .map(|(i, r)| {
                let mut tiles = TileGraph::from_graph(&TensorGraph::<f32>::new());
                tiles.add_matmul_regions(std::slice::from_ref(r)).unwrap();
                tiles.optimize_indices().unwrap();
                let graph = PtxGraph::from(tiles).with_target(target);
                let name = graph.matmul_region_kernel_name(0).unwrap();
                let module = device
                    .load_module(cudarc::nvrtc::Ptx::from_src(graph.to_ptx()))
                    .unwrap();
                Kernel {
                    owner: None,
                    label: format!("batched attention correctness {policy:?} {m}x{n}x{k}"),
                    function: module.load_function(name).unwrap(),
                    config: LaunchConfig {
                        grid_dim: (
                            u32::try_from(n / r.schedule.block_tile.n).unwrap(),
                            u32::try_from(m / r.schedule.block_tile.m).unwrap(),
                            u32::try_from(batch * heads).unwrap(),
                        ),
                        block_dim: r.schedule.block_threads,
                        shared_mem_bytes: 0,
                    },
                    pointers: vec![
                        a.device_ptr(&stream).0,
                        b.device_ptr(&stream).0,
                        outputs[i].device_ptr(&stream).0,
                    ],
                    zero_before: None,
                }
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap_or_else(|_| panic!("two compiled kernels"));
        let feed = |len: usize, revision: usize, operand: usize| -> Vec<half::bf16> {
            let special = [
                0x0000, 0x8000, 0x0001, 0x8001, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc1, 0x7f81,
            ];
            (0..len)
                .map(|i| {
                    if revision == 2 {
                        return half::bf16::from_bits(if i % 4093 == 0 {
                            special[(i / 4093 + operand) % special.len()]
                        } else if i % 2 == 0 {
                            0
                        } else {
                            0x8000
                        });
                    }
                    let value = if revision == 0 {
                        ((i * 7 + operand * 11) % 33) as f32 / 32. - 0.5
                    } else {
                        ((i * 131 + operand * 19) % 257) as f32 / 97. - 1.23
                    };
                    half::bf16::from_f32(value)
                })
                .collect()
        };
        for revision in 0..3 {
            stream
                .memcpy_htod(&feed(a.len(), revision, 0), &mut a)
                .unwrap();
            stream
                .memcpy_htod(&feed(b.len(), revision, 1), &mut b)
                .unwrap();
            for kernel in &kernels {
                kernel.run(&stream).unwrap();
            }
            stream.synchronize().unwrap();
            let expected = stream.memcpy_dtov(&outputs[0]).unwrap();
            let actual = stream.memcpy_dtov(&outputs[1]).unwrap();
            let mut payload_differences = 0usize;
            for (i, (&a, &b)) in expected.iter().zip(&actual).enumerate() {
                if a.is_nan() || b.is_nan() {
                    assert!(
                        a.is_nan() && b.is_nan(),
                        "NaN class {policy:?} {m}x{n}x{k} revision{revision} index{i}"
                    );
                    payload_differences += usize::from(a.to_bits() != b.to_bits());
                } else {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "BF16 bits {policy:?} {m}x{n}x{k} revision{revision} index{i}"
                    );
                }
            }
            eprintln!(
                "{policy:?} {m}x{n}x{k} revision{revision}: all{output_len} output bits/classes match; NaN payload differences{payload_differences}"
            );
        }
    }
}
