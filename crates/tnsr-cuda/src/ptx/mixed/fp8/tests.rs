use super::*;
use crate::ptx::resident::{AdamGroup, ResidentAdam};
use crate::tensor::{Parameter, TensorExpr};
use std::{
    collections::HashSet,
    io::Write,
    process::{Command, Stdio},
};
use tnsr_training::MomentStorage;

pub(super) fn matrices() -> (Parameter<f32>, Parameter<f32>) {
    let values = |rows, step| {
        Parameter::new(
            (0..rows * 64)
                .map(|i| (((i * step + i / 13) % 15) as f32 - 7.) / 32.)
                .collect(),
            vec![rows, 64],
        )
    };
    (values(32, 7), values(96, 11))
}

fn train(
    x: &Parameter<f32>,
    w: &Parameter<f32>,
    bf16: bool,
) -> (TensorGraph<f32, WithGrad>, NodeIndex) {
    let cast = |a: TensorExpr<f32>| if bf16 { a.cast(ValueDType::BF16) } else { a };
    let y = cast(x.clone().into()).matmul(cast(w.clone().into()).transpose());
    let y = if bf16 { y.cast(ValueDType::F32) } else { y };
    let mut graph = TensorGraph::new();
    let loss = graph.add_expr(&(y.clone() * y).mean_all(), false);
    (graph.with_gradients(loss), loss)
}

fn operand(graph: &TensorGraph<f32, WithGrad>, node: NodeIndex, dtype: DType) -> Result<Value> {
    let shape = graph[node].shape().clone();
    if matches!(
        &graph[node],
        TensorGraphNode::Transpose { .. } | TensorGraphNode::Permute { .. }
    ) {
        let mut value = operand(graph, graph.inputs(node)[0], dtype)?;
        value.view = value.view.permute(&[1, 0])?;
        value.chain.push(graph[node].clone());
        return Ok(value);
    }
    Ok(Value {
        binding: Binding {
            pointer: u64::try_from(node.index())? + 1,
            len: shape.iter().product(),
            dtype,
        },
        view: VirtualTensor::identity(node, shape.clone(), dtype),
        source_shape: shape,
        chain: vec![],
    })
}

fn assemble(src: &str) -> Result<()> {
    if let Some(bin) = std::env::var_os("TNSR_PTXAS") {
        let mut p = Command::new(bin)
            .args(["-arch=sm_89", "-o", "/dev/null", "-"])
            .stdin(Stdio::piped())
            .spawn()?;
        p.stdin.take().unwrap().write_all(src.as_bytes())?;
        assert!(p.wait()?.success());
    }
    Ok(())
}

#[test]
fn mixed_training_schedule_assembles_without_a_gpu() -> Result<()> {
    let (x, w) = matrices();
    let target = PtxTarget {
        compute_capability: (8, 9),
        ..PtxTarget::sm80()
    };
    let mut modules = HashSet::new();
    for bf16 in [false, true] {
        let (graph, _) = train(&x, &w, bf16);
        let dtype = if bf16 { DType::BF16 } else { DType::F32 };
        assert!(Schedule::new(&graph, false, false)?.products.is_empty());
        for validation in [false, true] {
            let mut schedule = Schedule::new(&graph, true, validation)?;
            let mut info = Fp8Info::default();
            let mut saved = HashMap::new();
            let mut next = 10000u64;
            let mut mma = Vec::new();
            for node in graph.toposort() {
                let Some(p) = schedule.products.remove(&node) else {
                    continue;
                };
                let ins = graph.inputs(node);
                let pair = [
                    (
                        operand(&graph, ins[0], dtype)?,
                        keys(&graph, ins[0], p.lhs, false),
                    ),
                    (
                        operand(&graph, ins[1], dtype)?,
                        keys(&graph, ins[1], p.rhs, true),
                    ),
                ];
                let mut builder = Builder {
                    saved: &mut saved,
                    remaining: &mut schedule.remaining,
                    info: &mut info,
                    weights: &schedule.weights,
                    emit: |s: Step, _cache| {
                        s.check()?;
                        let op = s.ir.kernel_name.clone();
                        let src = decoder_ptx(s.ir, target)?.to_ptx();
                        match op.as_str() {
                            "fp8_linear" => assert_eq!(src.contains("st.global.b16"), bf16),
                            "pack_fp8" => assert_eq!(src.contains("ld.global.b16"), bf16),
                            "fp8_amax" => {}
                            other => panic!("unexpected staging kernel {other}"),
                        }
                        if src.contains("mma.sync.aligned.m16n8k32") {
                            assert_eq!(
                                s.config.grid_dim,
                                (u32::try_from(p.n / 8)?, u32::try_from(p.m / 16)?, 1)
                            );
                            assert_eq!(s.config.block_dim, (32, 1, 1));
                            let formats = match p.role {
                                Role::Forward => "e4m3.e4m3",
                                Role::InputGradient => "e5m2.e4m3",
                                Role::WeightGradient => "e4m3.e5m2",
                            };
                            assert!(src.contains(formats));
                            mma.push(p.role);
                        }
                        if modules.insert(src.clone()) {
                            assemble(&src)?;
                        }
                        next += 1;
                        Ok(Binding {
                            pointer: next,
                            len: s.len,
                            dtype: s.dtype,
                        })
                    },
                };
                let out = builder.product(p, pair, dtype)?;
                assert_eq!(out.len, p.m * p.n);
                assert_eq!(out.dtype, dtype);
            }
            schedule.finish(&saved)?;
            let (estimate, bytes) = estimate_fp8_training(&graph, validation)?;
            assert_eq!(estimate, info);
            // The largest product uses 96x64 and 32x96 packed bytes, plus
            // hierarchy scratch and live scale factors.
            assert!((9216..10240).contains(&bytes));
            assert_eq!(mma.len(), 3);
            assert_eq!(
                (info.forward, info.input_gradient, info.weight_gradient),
                (1, 1, 1)
            );
            assert_eq!(info.packs, 6);
            assert_eq!(info.calibrations, if validation { 6 } else { 3 });
            assert_eq!(info.reused_scales + info.calibrations, 6);
        }
    }
    Ok(())
}

#[test]
fn repeated_operand_reuses_packed_words_only_in_same_orientation() -> Result<()> {
    let (x, w) = matrices();
    let (graph, _) = train(&x, &w, false);
    let mut schedule = Schedule::new(&graph, true, false)?;
    let (&node, p) = schedule
        .products
        .iter()
        .find(|(_, p)| p.role == Role::Forward)
        .unwrap();
    let a = graph.inputs(node)[0];
    let pair = keys(&graph, a, p.lhs, false);
    assert_ne!(pair[1], keys(&graph, a, p.lhs, true)[1]);
    for key in pair {
        schedule.remaining.insert(key, 2);
    }
    let mut info = Fp8Info::default();
    let mut saved = HashMap::new();
    let mut pointer = 999;
    let mut builder = Builder {
        saved: &mut saved,
        remaining: &mut schedule.remaining,
        info: &mut info,
        weights: &schedule.weights,
        emit: |s: Step, _cache| {
            s.check()?;
            pointer += 1;
            Ok(Binding {
                pointer,
                len: s.len,
                dtype: s.dtype,
            })
        },
    };
    for _ in 0..2 {
        builder.operand(
            (operand(&graph, a, DType::F32)?, pair),
            [32, 64],
            false,
            p.lhs,
        )?;
    }
    assert_eq!(
        (info.packs, info.reused_packs, info.reused_scales),
        (1, 1, 1)
    );
    assert!(saved.is_empty());
    Ok(())
}

#[test]
#[ignore = "requires SM89+ GPU"]
fn native_fp8_graph_forward_gradients_and_replay_match_cpu() -> Result<()> {
    use crate::{Executor, SimpleExecutor};
    for bf16 in [false, true] {
        let (x, w) = matrices();
        let (graph, loss) = train(&x, &w, bf16);
        let original = w.values()?;
        let mut direct = Vec::new();
        for replay in [false, true] {
            let mut gpu = MixedExecutor::new_with_options(
                &graph,
                MatMulPrecision::StrictF32,
                replay,
                MixedOptions {
                    native_fp8: true,
                    ..Default::default()
                },
            )?;
            for (pass, factor) in [1., -0.5].into_iter().enumerate() {
                w.set_values(original.iter().map(|v| v * factor).collect())?;
                let mut cpu = SimpleExecutor::new();
                tnsr_compiler::fp8::execute(&mut cpu, &graph, HashMap::new())?;
                gpu.upload(HashMap::new())?;
                gpu.run()?;
                let actual = gpu.read(loss)?[0];
                let expected = cpu.get_value(loss).unwrap()[0];
                assert!((actual - expected).abs() < 1e-5 * (1. + expected.abs()));
                let grad = gpu.gradients(&graph)?;
                // Compare the same two parameter versions with and without graph capture.
                let observed = (actual.to_bits(), grad.clone());
                if replay {
                    assert!(direct[pass] == observed, "CUDA replay changed pass {pass}");
                } else {
                    direct.push(observed);
                }
                for (id, values) in cpu.get_gradients(&graph) {
                    assert_eq!(grad[&id].len(), values.len());
                    let mut error = 0.;
                    let mut reference = 0.;
                    for (&a, b) in grad[&id].iter().zip(values) {
                        assert!(a.is_finite() && b.is_finite());
                        // MMA and serial accumulation can straddle a BF16 rounding midpoint.
                        let adjacent = bf16
                            && (a.to_bits() | b.to_bits()) & 0xffff == 0
                            && a.to_bits().abs_diff(b.to_bits()) == 1 << 16;
                        assert!(
                            adjacent || (a - b).abs() <= 1e-6 + 1e-4 * b.abs(),
                            "{a} vs {b}"
                        );
                        error += f64::from(a - b).powi(2);
                        reference += f64::from(b).powi(2);
                    }
                    let bound = if bf16 { 5e-4 } else { 1e-4 };
                    assert!(
                        error.sqrt() <= bound * reference.sqrt(),
                        "excess gradient error for {id:?}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires SM89+ GPU"]
fn native_fp8_resident_updates_validation_and_cold_restart() -> Result<()> {
    check_resident_restart(MomentStorage::Dense)
}

#[test]
#[ignore = "requires SM89+ GPU"]
fn native_fp8_packed_adam_cold_restart() -> Result<()> {
    check_resident_restart(MomentStorage::Packed)
}

#[test]
#[ignore = "requires SM89+ GPU"]
fn native_fp8_cached_fused_adam_cold_restart() -> Result<()> {
    check_resident_restart(MomentStorage::FusedPacked)
}

fn check_resident_restart(storage: MomentStorage) -> Result<()> {
    let cached = storage == MomentStorage::FusedPacked;
    let packed = storage != MomentStorage::Dense;
    use crate::ptx::resident::AdamMoments;
    let (x, w) = matrices();
    let (graph, loss) = train(&x, &w, true);
    let options = MixedOptions {
        native_fp8: true,
        fp8_weight_cache: cached,
        direct_master_bindings: true,
        incremental_allocation_reuse: true,
        ..Default::default()
    };
    let make = |x: &Parameter<f32>, w: &Parameter<f32>| {
        let params = vec![(x.clone(), 0), (w.clone(), 0)];
        let groups = vec![AdamGroup::new(0.001)];
        match storage {
            MomentStorage::Dense => ResidentAdam::new_with_graph_replay(params, groups),
            MomentStorage::Packed => {
                ResidentAdam::new_packed_with_graph_replay(params, groups, None)
            }
            MomentStorage::FusedPacked => {
                ResidentAdam::new_fused_packed_with_graph_replay(params, groups, None)
            }
        }
    };
    let mut owner = make(&x, &w)?;
    owner.begin_step()?;
    let mut full = owner.mixed_executor_with_options(&graph, MatMulPrecision::Tf32x3, options)?;
    let mut val =
        owner.mixed_executor_with_validation(&graph, MatMulPrecision::Tf32x3, options, loss)?;
    let mut history = val.scalar_history(1)?;
    owner.validate_mixed(
        &mut val,
        &graph,
        HashMap::new(),
        HashMap::new(),
        loss,
        &mut history,
    )?;
    let initial = history.drain()?[0];
    owner.begin_step()?;
    owner.accumulate_mixed(&mut full, &graph, HashMap::new(), HashMap::new())?;
    assert_eq!(full.read(loss)?[0].to_bits(), initial.to_bits());
    owner.step(1.)?;

    let x2 = Parameter::new(x.values()?, vec![32, 64]);
    let w2 = Parameter::new(w.values()?, vec![96, 64]);
    let (graph2, loss2) = train(&x2, &w2, true);
    let mut restarted = make(&x2, &w2)?;
    if packed {
        let moments = owner.packed_moments()?;
        restarted.restore_packed_moments(
            1,
            &HashMap::from([
                (x2.id(), moments[&x.id()].clone()),
                (w2.id(), moments[&w.id()].clone()),
            ]),
        )?;
    } else {
        let moments = owner.moments()?;
        let copy = |id| AdamMoments {
            first: moments[&id].first.clone(),
            second: moments[&id].second.clone(),
        };
        restarted.restore_moments(
            1,
            &HashMap::from([(x2.id(), copy(x.id())), (w2.id(), copy(w.id()))]),
        )?;
    }
    restarted.begin_step()?;
    let mut replay =
        restarted.mixed_executor_with_options(&graph2, MatMulPrecision::Tf32x3, options)?;
    for step in 1..=3 {
        owner.begin_step()?;
        restarted.begin_step()?;
        for _ in 0..if cached { 2 } else { 1 } {
            owner.accumulate_mixed(&mut full, &graph, HashMap::new(), HashMap::new())?;
            restarted.accumulate_mixed(&mut replay, &graph2, HashMap::new(), HashMap::new())?;
            assert_eq!(full.read(loss)?, replay.read(loss2)?);
        }
        if cached {
            assert_eq!(replay.info().fp8.weight_cache_hits, step);
            assert_eq!(replay.info().fp8.weight_cache_misses, step);
            assert_eq!(full.info().fp8.weight_cache_hits, step);
            assert_eq!(full.info().fp8.weight_cache_misses, step + 1);
        }
        assert_eq!(
            owner.step(1.)?.gradient_norm.to_bits(),
            restarted.step(1.)?.gradient_norm.to_bits()
        );
        assert_eq!(x.values()?, x2.values()?);
        assert_eq!(w.values()?, w2.values()?);
        if packed {
            let (a, b) = (owner.packed_moments()?, restarted.packed_moments()?);
            assert_eq!(a[&x.id()], b[&x2.id()]);
            assert_eq!(a[&w.id()], b[&w2.id()]);
            continue;
        }
        let (a, b) = (owner.moments()?, restarted.moments()?);
        for (id, other) in [(x.id(), x2.id()), (w.id(), w2.id())] {
            assert_eq!(a[&id].first, b[&other].first);
            assert_eq!(a[&id].second, b[&other].second);
        }
    }
    assert!(full.read(loss)?[0] < initial);
    Ok(())
}
