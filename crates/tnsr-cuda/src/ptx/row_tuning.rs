//! Opt-in GPU qualification. All compared kernels see identical data and
//! output allocations. Capture and time only after two exact output checks.
use super::{PtxGraph, target::PtxTarget};
use crate::{
    graph::NodeIndex,
    tile::{DType, Stmt, TileGraph, TileIR},
};
use anyhow::{Context, Result, ensure};
use cudarc::{
    driver::{CudaContext, DevicePtr, LaunchConfig, PushKernelArg, sys},
    nvrtc::Ptx,
};
use half::bf16;
use serde_json::json;
use tnsr_compiler::row::{
    RowKernel, RowMode, RowSearch, Scratch, WarpLoads,
    fold::{LossPass, Order, indexed_cross_entropy},
};

const REPEATS: usize = 16;
const ROUNDS: usize = 40;

struct Trial {
    name: String,
    ir: TileIR,
    config: LaunchConfig,
}
impl Trial {
    fn block(name: String, ir: TileIR, rows: usize, lanes: usize) -> Result<Self> {
        Ok(Self {
            name,
            ir,
            config: LaunchConfig {
                block_dim: (u32::try_from(lanes)?, 1, 1),
                grid_dim: (u32::try_from(rows)?, 1, 1),
                shared_mem_bytes: 0,
            },
        })
    }
}

pub(super) fn compare(kernel: RowKernel<'_>, mode: RowMode<'_>, rows: usize) -> Result<()> {
    let mut trials = vec![];
    for c in kernel.discover(mode, RowSearch::default(), |f| {
        f.scratch != Scratch::Original
    })? {
        trials.push(Trial::block(
            format!("{:?}", c.features.scratch),
            c.ir,
            rows,
            c.features.lanes,
        )?);
    }
    for c in kernel.discover_warps(rows, mode, RowSearch::default(), WarpLoads::Scalar, |f| {
        f.rows_per_block
    })? {
        trials.push(Trial {
            name: format!("warp{}", c.block.1),
            ir: c.ir,
            config: LaunchConfig {
                grid_dim: c.grid,
                block_dim: c.block,
                shared_mem_bytes: 0,
            },
        });
    }
    profile(kernel.name, rows, kernel.width, trials)
}

// Dense row fixtures only. The forward loss and compact row statistics
// are the only outputs with one value per row.
fn data(
    name: &str,
    dtype: DType,
    rows: usize,
    width: usize,
    forward_loss: bool,
    feed: usize,
) -> Vec<u8> {
    let len = match name {
        "mean" | "r" | "a" | "targets" | "grad_output" => rows,
        "output" if forward_loss => rows,
        "gamma" | "beta" => width,
        "mask" => width * width,
        _ => rows * width,
    };
    let mut bytes = Vec::with_capacity(len * dtype.size_bytes());
    for i in 0..len {
        let mut h = ((i + 7 * feed + name.len()) as u32).wrapping_mul(0x9e3779b9);
        h = (h ^ (h >> 16)).wrapping_mul(0x85ebca6b);
        let x = (h >> 8) as f32 / 8388608. - 1.;
        let value = match name {
            "mask" if i % width > i / width => f32::NEG_INFINITY,
            "mask" => 0.,
            "gamma" | "a" | "r" => 1. + 0.25 * x,
            "probability" => (1. + x) / width as f32,
            "logits" | "qk" => x * 8.,
            _ => x,
        };
        match dtype {
            DType::F32 => bytes.extend(value.to_le_bytes()),
            DType::BF16 => bytes.extend(bf16::from_f32(value).to_le_bytes()),
            DType::U32 => {
                let col = match (i + feed) % 4 {
                    0 => 0,
                    1 => width - 1,
                    _ => h as usize % width,
                };
                bytes.extend((col as u32).to_le_bytes());
            }
            _ => panic!("unsupported row fixture type"),
        }
    }
    bytes
}
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2] + v[(v.len() - 1) / 2]) * 0.5
}
fn profile(case: &str, rows: usize, width: usize, trials: Vec<Trial>) -> Result<()> {
    let device = CudaContext::new(0)?;
    let stream = device.new_stream()?;
    let target = PtxTarget::from_context(&device)?;
    let params = &trials[0].ir.params;
    let mut allocations = vec![];
    for p in params {
        let bytes = data(&p.name, p.dtype, rows, width, case == "loss_forward", 0);
        allocations.push(stream.memcpy_stod(&bytes)?);
    }
    let pointers: Vec<_> = allocations
        .iter()
        .map(|x| x.device_ptr(&stream).0)
        .collect();
    ensure!(
        pointers.iter().all(|p| p.is_multiple_of(16)),
        "unaligned fixture"
    );
    let mut functions = vec![];
    for trial in &trials {
        let signature = |ir: &TileIR| {
            ir.params
                .iter()
                .map(|p| (p.name.clone(), p.dtype, p.is_input))
                .collect::<Vec<_>>()
        };
        ensure!(
            signature(&trial.ir) == signature(&trials[0].ir),
            "row ABI drift"
        );
        let mut tiles = TileGraph::from_kernels([trial.ir.clone()])?;
        tiles.optimize_indices()?;
        let ptx = PtxGraph::from(tiles).with_target(target);
        let node = NodeIndex::new(0);
        if let Some(c) = ptx.indexed_loss_row_launch(
            node,
            if case == "loss_forward" {
                rows
            } else {
                rows * width
            },
        )? {
            ensure!(
                c.block_dim == trial.config.block_dim && c.grid_dim == trial.config.grid_dim,
                "wrong loss geometry"
            );
        }
        if trial.name.ends_with("-v4") {
            ensure!(
                ptx.to_ptx().contains("ld.global.v4.f32"),
                "missing vector load"
            );
        }
        let module = device
            .load_module(Ptx::from_src(ptx.to_ptx()))
            .with_context(|| format!("compiling {case} {}", trial.name))?;
        let f = module.load_function(ptx.kernel_name(node).context("missing row entry")?)?;
        let (x, y, _) = trial.config.block_dim;
        ensure!(
            f.occupancy_max_active_blocks_per_multiprocessor(x * y, 0, None)? > 0,
            "infeasible launch"
        );
        functions.push(f);
    }
    let launch = |i: usize| -> Result<()> {
        let mut args = stream.launch_builder(&functions[i]);
        for ptr in &pointers {
            args.arg(ptr);
        }
        // SAFETY: all fixtures own dense device buffers of the exact storage
        // type and extent for this ABI. They outlive all serialized captures.
        unsafe { args.launch(trials[i].config) }?;
        Ok(())
    };
    for feed in 0..2 {
        for (p, buf) in params.iter().zip(&mut allocations) {
            if p.is_input {
                stream.memcpy_htod(
                    &data(&p.name, p.dtype, rows, width, case == "loss_forward", feed),
                    buf,
                )?;
            }
        }
        let mut expected = vec![vec![]; params.len()];
        for (i, t) in trials.iter().enumerate() {
            for (p, buf) in params.iter().zip(&mut allocations) {
                if !p.is_input {
                    stream.memcpy_htod(&vec![0xffu8; buf.len()], buf)?;
                }
            }
            launch(i)?;
            stream.synchronize()?;
            for (j, (p, buf)) in params.iter().zip(&allocations).enumerate() {
                if p.is_input {
                    continue;
                }
                let bytes = stream.memcpy_dtov(buf)?;
                stream.synchronize()?;
                if i == 0 {
                    ensure!(
                        bytes
                            .chunks_exact(p.dtype.size_bytes())
                            .all(|x| x.iter().any(|b| *b != 255)),
                        "unwritten {}",
                        p.name
                    );
                    expected[j] = bytes;
                } else if bytes != expected[j] {
                    let bad = bytes
                        .iter()
                        .zip(&expected[j])
                        .position(|(a, b)| a != b)
                        .unwrap()
                        / p.dtype.size_bytes();
                    anyhow::bail!(
                        "{case} {width} {} {} mismatch at {bad}, feed {feed}",
                        t.name,
                        p.name
                    );
                }
            }
        }
    }
    let mut captures = vec![];
    for i in 0..trials.len() {
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let recorded = (0..REPEATS).try_for_each(|_| launch(i));
        let ended = stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        recorded?;
        captures.push(ended?.context("empty row graph")?);
    }
    for _ in 0..5 {
        for graph in &captures {
            graph.launch()?;
        }
    }
    stream.synchronize()?;
    let mut samples = vec![vec![]; trials.len()];
    for round in 0..ROUNDS {
        let mut order: Vec<_> = (0..trials.len()).collect();
        order.rotate_left((round / 2) % trials.len());
        if round % 2 == 1 {
            order.reverse();
        }
        for i in order {
            let start = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            captures[i].launch()?;
            let end = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            let us = f64::from(start.elapsed_ms(&end)?) * 1000. / REPEATS as f64;
            ensure!(us.is_finite() && us > 0., "invalid timing");
            samples[i].push(us);
        }
    }
    stream.synchronize()?;
    for (i, t) in trials.iter().enumerate() {
        let paired = median(
            samples[0]
                .iter()
                .zip(&samples[i])
                .map(|(b, s)| b / s)
                .collect(),
        );
        let f = &functions[i];
        let record = json!({"case":case,"rows":rows,"width":width,"dtype":format!("{:?}",params[0].dtype),"variant":t.name,"registers":f.num_regs()?,"shared":f.shared_size_bytes()?,"local":f.local_size_bytes()?,"median_us":median(samples[i].clone()),"paired_speedup":paired,"samples_us":samples[i]});
        println!("ROW_RESULT {record}");
    }
    Ok(())
}

#[test]
#[ignore = "requires exclusive CUDA device"]
fn qualify_gpu_rows_loss() -> Result<()> {
    for width in [257, 4096] {
        for dtype in [DType::F32, DType::BF16] {
            for pass in [LossPass::Forward, LossPass::Backward] {
                let rows = 256;
                let forward = pass == LossPass::Forward;
                let mut trials = vec![];
                let mut baseline = indexed_cross_entropy(width, 256, dtype, Order::Serial, pass)?;
                baseline.shared_mem_bytes = 0;
                baseline.body.stmts = vec![if forward {
                    Stmt::IndexedCrossEntropy {
                        vocabulary: width,
                        row_count: rows,
                    }
                } else {
                    Stmt::IndexedCrossEntropyBackward {
                        vocabulary: width,
                        row_count: rows,
                    }
                }];
                trials.push(Trial::block(
                    "original".into(),
                    baseline.clone(),
                    rows,
                    if forward { 32 } else { 256 },
                )?);
                if width == 4096 {
                    baseline.body.stmts = vec![if forward {
                        Stmt::IndexedCrossEntropyCooperativeOrdered {
                            vocabulary: width,
                            row_count: rows,
                        }
                    } else {
                        Stmt::IndexedCrossEntropyBackwardCooperativeOrdered {
                            vocabulary: width,
                            row_count: rows,
                        }
                    }];
                    trials.push(Trial::block("cooperative".into(), baseline, rows, 256)?);
                }
                for order in [Order::Serial, Order::Tree] {
                    let ir = indexed_cross_entropy(width, 256, dtype, order, pass)?;
                    trials.push(Trial::block(format!("{order:?}"), ir, rows, 256)?);
                }
                profile(
                    if forward {
                        "loss_forward"
                    } else {
                        "loss_backward"
                    },
                    rows,
                    width,
                    trials,
                )?;
            }
        }
    }
    Ok(())
}

// Max is independent of grouping for these finite inputs. This lets the
// aligned load schedule and the guarded tail share an exact GPU oracle.
#[test]
#[ignore = "requires exclusive CUDA device"]
fn qualify_gpu_rows_vector_and_tail() -> Result<()> {
    use crate::{
        tensor::{BinaryOp, ReduceOp},
        tile::{Dim, Expr, KernelParam, ScalarBinaryOp, ScalarExpr, ScalarMemory},
    };
    use tnsr_compiler::row::{Precision, RowLayout, RowOp, fold::RowFold};
    let rows = 256;
    for width in [257, 512] {
        let ops = [
            RowOp::Input {
                slot: 0,
                layout: RowLayout::Matrix,
            },
            RowOp::Reduce(ReduceOp::Max, 0),
            RowOp::Binary(BinaryOp::Sub, 0, 1),
        ];
        let kernel = RowKernel {
            name: "shift",
            width,
            lanes: 128,
            ops: &ops,
            precision: &[Precision::Ordinary; 3],
            inputs: &[("x", DType::F32)],
            outputs: &[("y", 2, RowLayout::Matrix)],
        };
        let mut oracle = RowFold::new(width, 128)?;
        let index = |c| Expr::BlockIdx(Dim::X) * width + c;
        let src = ScalarMemory::Global("x".into());
        let max = oracle.reduce(ReduceOp::Max, Order::Tree, |b, c| {
            Ok(b.load(src.clone(), index(c)))
        })?;
        oracle.map(|b, c| {
            let x = b.load(src, index(c.clone()));
            let y = b.value(ScalarExpr::binary(ScalarBinaryOp::SubRn, x, max));
            b.store(ScalarMemory::Global("y".into()), index(c), y);
            Ok(())
        })?;
        let params = ["x", "y"].map(|n| KernelParam {
            name: n.into(),
            dtype: DType::F32,
            is_input: n == "x",
        });
        let mut trials = vec![Trial::block(
            "counted".into(),
            oracle.finish("counted", params.to_vec())?,
            rows,
            128,
        )?];
        let candidates = kernel.discover_warps(
            rows,
            RowMode::Ordered,
            RowSearch {
                allow_tree_change: true,
                ..RowSearch::default()
            },
            WarpLoads::Aligned16,
            |f| f.vector_width,
        )?;
        assert_eq!(
            candidates
                .iter()
                .filter(|c| c.features.vector_width == 4)
                .count(),
            if width == 512 { 4 } else { 0 }
        );
        for c in candidates {
            let f = c.features;
            trials.push(Trial {
                name: format!(
                    "warp{}-lanes{}-v{}",
                    f.rows_per_block, f.logical_lanes, f.vector_width
                ),
                ir: c.ir,
                config: LaunchConfig {
                    block_dim: c.block,
                    grid_dim: c.grid,
                    shared_mem_bytes: 0,
                },
            });
        }
        profile("shift", rows, width, trials)?;
    }
    Ok(())
}
