//! Profile exactly the host-discovered BF16 kernels, including the ranked incumbent.
use super::*;
use crate::graph::NodeIndex;
use serde_json::{Value, json};
use std::fs;
use tnsr_compiler::matmul::{MatMulFeatures, MatMulSearch};

struct Trial {
    rank: usize,
    incumbent: bool,
    features: MatMulFeatures,
    entry: String,
    source: String,
}

fn profile_target() -> PtxTarget {
    // Synthetic limits only. Never probe or attach to a CUDA device here.
    let mut target = PtxTarget::sm80();
    target.compute_capability = (8, 9);
    target.matmul_resources.shared_bytes_per_sm = 100 * 1024;
    target.matmul_resources.threads_per_sm = 1536;
    target
}

fn trials(case: Case) -> Result<Vec<Trial>> {
    let target = profile_target();
    let search = MatMulSearch {
        resources: target.matmul_resources,
        supports_async: target.supports_async_copy(),
    };
    let label = case.0;
    let mut region = projection(case)?;
    region.schedule = MatMulSchedule::select_with_resources(
        region.m,
        region.n,
        region.k,
        DType::BF16,
        target.matmul_capabilities(),
        MatMulPrecision::NativeHalf,
        search.resources,
    );
    // A deterministic order for profiling, not a latency estimate.
    let ranked = search
        .discover(&region, |f| {
            (
                f.traffic.global_bytes,
                f.traffic.shared_bytes,
                f.registers.peak_words,
            )
        })
        .with_context(|| format!("searching {label}"))?;
    // Pin coverage by workload in both preflight and the device runner.
    // This catches losing one layout even if another workload adds one.
    let expected = match label {
        "qkv-wgrad" | "down-wgrad" | "gate-wgrad" => 36,
        "down-forward" => 24,
        "qkv-forward" | "qkv-input-grad" | "gate-input-grad" | "gate-forward" => 42,
        _ => anyhow::bail!("missing schedule coverage for {label}"),
    };
    ensure!(
        ranked.len() == expected,
        "expected {expected} schedules for {label}, got {}",
        ranked.len()
    );
    // Geometry, padding and staging from bf16-gemm-idle-acceptance.json.
    // That experiment used F32 outputs and varied index sharing separately.
    let previous = match label {
        "qkv-wgrad" | "down-wgrad" | "gate-wgrad" => Some((32, 64, 1)),
        "qkv-forward" | "down-forward" => Some((64, 32, 1)),
        "qkv-input-grad" => Some((64, 32, 2)),
        _ => None,
    };
    assert!(
        ranked
            .iter()
            .any(|c| c.features.schedule == region.schedule)
    );
    if let Some((side, depth, stages)) = previous {
        assert!(
            ranked.iter().any(|c| {
                let s = c.features.schedule;
                let t = s.block_tile;
                let (a, b) = s.operand_layouts;
                (t.m, t.n, t.k) == (side, side, depth)
                    && s.warp_topology == (2, 2)
                    && s.pipeline_stages == stages
                    && (a.row_stride, b.row_stride) == (depth + 8, side + 8)
                    && !a.column_major
                    && !b.column_major
            }),
            "missing historical schedule for {label}"
        );
    }

    let mut trials = Vec::new();
    for (i, candidate) in ranked.into_iter().enumerate() {
        let features = candidate.features;
        let s = features.schedule;
        ensure!(
            candidate
                .ir
                .params
                .iter()
                .map(|p| (p.dtype, p.is_input))
                .eq([
                    (DType::BF16, true),
                    (DType::BF16, true),
                    (DType::BF16, false)
                ]),
            "unexpected {label} kernel ABI"
        );
        ensure!(
            candidate.ir.shared_mem_bytes == s.shared_mem_bytes(),
            "shared memory mismatch"
        );
        let graph = PtxGraph::from(TileGraph::from_kernels([candidate.ir])?).with_target(target);
        let entry = graph
            .kernel_name(NodeIndex::new(0))
            .context("missing GEMM")?
            .to_owned();
        let source = graph.to_ptx();
        ensure!(
            source.contains(&format!(".entry {entry}(")) && source.contains("wmma.mma.sync"),
            "invalid PTX entry {entry} for {label}"
        );
        ensure!(
            source.contains("cp.async.") == (s.async_operands.0 || s.async_operands.1),
            "unexpected async policy for {label}"
        );
        trials.push(Trial {
            rank: i + 1,
            incumbent: s == region.schedule,
            features,
            entry,
            source,
        });
    }
    ensure!(
        trials.iter().filter(|t| t.incumbent).count() == 1,
        "expected one incumbent for {label}"
    );
    Ok(trials)
}

pub(super) fn preflight() -> Result<()> {
    println!(
        "GEMM,case,rank,incumbent,tile_m,tile_n,tile_k,warps_m,warps_n,stages,async_a,async_b,stride_a,stride_b,xor_a,xor_b,column_a,column_b,shared_per_block,peak_words,global_bytes,shared_bytes"
    );
    let mut total = 0;
    for case in CASES {
        let label = case.0;
        let planned = trials(case)?;
        total += planned.len();
        for trial in planned {
            let f = trial.features;
            let s = f.schedule;
            let MatMulTile { m, n, k } = s.block_tile;
            let (wm, wn) = s.warp_topology;
            let (a, b) = s.operand_layouts;
            let (aa, ab) = s.async_operands;
            println!(
                "GEMM,{label},{},{},{m},{n},{k},{wm},{wn},{},{aa},{ab},{},{},{},{},{},{},{},{},{},{}",
                trial.rank,
                trial.incumbent,
                s.pipeline_stages,
                a.row_stride,
                b.row_stride,
                a.xor_mask,
                b.xor_mask,
                a.column_major,
                b.column_major,
                s.shared_mem_bytes(),
                f.registers.peak_words,
                f.traffic.global_bytes,
                f.traffic.shared_bytes
            );
        }
    }
    println!("GEMM_COUNT={total}");
    Ok(())
}

fn measurements(samples: &[f64], baseline: &[f64]) -> Value {
    if samples.is_empty() {
        return json!({"status":"output_mismatch"});
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    json!({"status":"verified", "samples_us":samples, "median_us":median(sorted.clone()),
        "p10_us":sorted[sorted.len()/10], "p90_us":sorted[sorted.len()*9/10],
        "paired_speedup":speedup(baseline,samples)})
}

#[test]
fn pair_by_round_and_exclude_mismatches() {
    let baseline = [4., 40., 80., 16.];
    let report = measurements(&[2., 20., 80., 4.], &baseline);
    assert_eq!(report["paired_speedup"], 2.);
    assert_eq!(report["median_us"], 12.);
    assert!(measurements(&[], &baseline).get("median_us").is_none());
}

#[test]
#[ignore = "requires exclusive GPU access and a fresh output directory"]
fn benchmark_discovered_gemms() -> Result<()> {
    let directory = PathBuf::from(std::env::var("TNSR_GEMM_OUTPUT")?);
    fs::create_dir(&directory).context("need a fresh results directory")?;
    let device = CudaContext::new(0)?;
    let target = PtxTarget::from_context(&device)?;
    let wanted = profile_target();
    ensure!(
        target.compute_capability == wanted.compute_capability
            && target.matmul_resources == wanted.matmul_resources,
        "device differs from discovery target: {target:?}"
    );
    let stream = device.new_stream()?;
    let mut rows = Vec::new();
    let mut verified = 0;
    for case @ (label, m, k, n, split, transpose_lhs, transpose_rhs) in CASES {
        let a = values(m * k, 123);
        let b = values(k * n, 987);
        let lhs = stream.memcpy_stod(&a)?;
        let rhs = stream.memcpy_stod(&b)?;
        // Any unwritten output fails equality, even if the incumbent also missed it.
        let sentinel = vec![bf16::NAN; split * m * n];
        let mut kernels = Vec::new();
        for trial in trials(case)? {
            let name = format!("{label}-{:02}", trial.rank);
            let f = trial.features;
            let schedule = f.schedule;
            fs::write(directory.join(format!("{name}.ptx")), &trial.source)?;
            let mut info = json!({"name":name,"case":label,"rank":trial.rank,"incumbent":trial.incumbent,
                "shape":[m,k,n],"split":split,"transpose_lhs":transpose_lhs,"transpose_rhs":transpose_rhs,
                "schedule":format!("{schedule:?}"),"peak_words":f.registers.peak_words,
                "shared_per_block":schedule.shared_mem_bytes(),"global_bytes":f.traffic.global_bytes,
                "shared_bytes":f.traffic.shared_bytes});
            let compile = || -> Result<CudaFunction> {
                let module = device.load_module(Ptx::from_src(trial.source))?;
                let function = module.load_function(&trial.entry)?;
                let threads = u32::try_from(schedule.thread_count())?;
                ensure!(
                    threads <= u32::try_from(function.max_threads_per_block()?)?,
                    "exceeds compiled thread limit"
                );
                let capacity =
                    function.occupancy_max_active_blocks_per_multiprocessor(threads, 0, None)?;
                info["compiled"] = json!({"registers_per_thread":function.num_regs()?,
                    "local_bytes_per_thread":function.local_size_bytes()?,
                    "shared_bytes_per_block":function.shared_size_bytes()?,
                    "max_resident_blocks":capacity});
                ensure!(capacity > 0, "no resident blocks");
                Ok(function)
            };
            let function = match compile() {
                Ok(function) => function,
                Err(e) => {
                    info["timing"] = json!({"status":"compile_rejected", "error":format!("{e:#}")});
                    rows.push(info);
                    continue;
                }
            };
            let output = stream.memcpy_stod(&sentinel)?;
            let pointers = [
                lhs.device_ptr(&stream).0,
                rhs.device_ptr(&stream).0,
                output.device_ptr(&stream).0,
            ];
            kernels.push(Kernel {
                name,
                function,
                output,
                pointers,
                schedule,
                samples: Vec::new(),
                info,
            });
        }
        if let Some(index) = kernels.iter().position(|k| k.info["incumbent"] == true) {
            profile(&stream, case, (&a, &b), &mut kernels, index, |v| {
                bf16::from_f64(v).to_f64()
            })
            .with_context(|| format!("benchmarking {label}"))?;
            let baseline = kernels[index].samples.clone();
            for mut kernel in kernels {
                kernel.info["timing"] = measurements(&kernel.samples, &baseline);
                verified += usize::from(!kernel.samples.is_empty());
                rows.push(kernel.info);
            }
        } else {
            for mut kernel in kernels {
                kernel.info["timing"] = json!({"status":"no_incumbent"});
                rows.push(kernel.info);
            }
        }
        // A stopped sweep leaves the last complete case available for inspection.
        let report = json!({"device":device.name()?, "target":format!("{target:?}"),
            "input_dtype":"bf16","output_dtype":"bf16","rounds":ROUNDS,"launches_per_graph":LAUNCHES,
            "verified":verified,"candidates":rows});
        fs::write(
            directory.join("report.tmp"),
            serde_json::to_vec_pretty(&report)?,
        )?;
        fs::rename(directory.join("report.tmp"), directory.join("report.json"))?;
        println!("{label}: {verified}/{} verified so far", rows.len());
    }
    ensure!(
        verified == rows.len(),
        "only {verified}/{} verified, inspect report.json",
        rows.len()
    );
    Ok(())
}
