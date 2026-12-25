//! Measured schedule search. Only the decision can outlive this executor.
//! No device pointers from a training step enter a profiling launch.
use super::*;
use crate::{
    ptx::PtxPlanAction,
    tile::{MatMulPlan, MatMulRegion, TileIR},
};
use cudarc::driver::CudaFunction;
use tnsr_compiler::row::{RowKernel, RowMode, RowSearch, WarpLoads};

mod cache;
mod measure;

pub(super) use xxhash_rust::xxh3::xxh3_128 as fingerprint;

#[derive(Debug, PartialEq)]
enum Key {
    // Includes physical input maps, epilogue and the original schedule.
    Gemm(Box<MatMulRegion>, DType, u128),
    // The row count is a launch property outside the original PTX.
    Rows(String, u32),
}
struct Candidate {
    source: String,
    entry: String,
    config: LaunchConfig,
    description: String,
}

#[derive(Clone)]
struct Choice {
    // One-based index into the original candidate list, before JIT resource checks.
    slot: usize,
    function: CudaFunction,
    config: LaunchConfig,
    description: String,
}
pub(super) struct Tuner {
    pub(super) matmul: bool,
    pub(super) softmax: bool,
    cache: Vec<(Key, Option<Choice>)>,
    directory: Option<std::path::PathBuf>,
}
impl Tuner {
    pub(super) fn new(o: MixedOptions) -> Self {
        Self {
            matmul: o.autotune_matmuls,
            softmax: o.autotune_softmax,
            cache: vec![],
            directory: (o.autotune_matmuls || o.autotune_softmax)
                .then(|| std::env::var_os("TNSR_AUTOTUNE_CACHE_DIR"))
                .flatten()
                .filter(|dir| !dir.is_empty())
                .map(Into::into),
        }
    }
    pub(super) fn clear(&mut self) {
        self.cache = vec![];
    }

    pub(super) fn program<D: CudaDType>(
        &mut self,
        stream: &Arc<CudaStream>,
        info: &mut MixedInfo,
        program: &mut Program<D>,
        standalone: Option<MatMulRegion>,
    ) -> Result<()> {
        let Some(meta) = &program.metadata else {
            return Ok(());
        };
        let ([kernel], [step]) = (program.kernels.as_mut_slice(), meta.kernel_steps.as_slice())
        else {
            return Ok(());
        };
        let step = &meta.plan.steps()[*step];
        let region = match step.action {
            PtxPlanAction::MatMulRegion(id) => meta.plan.matmul_regions()[id].clone(),
            PtxPlanAction::Kernel => {
                let (Some(mut region), Some(schedule)) =
                    (standalone, meta.plan.matmul_schedules().get(&step.node))
                else {
                    return Ok(());
                };
                region.schedule = *schedule;
                region
            }
            _ => return Ok(()),
        };
        let Some(mut bindings) = region
            .inputs
            .iter()
            .map(|i| program.values.get(&i.tensor.source).copied())
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(());
        };
        bindings.push(program.output);
        self.gemm(
            stream,
            info,
            &region,
            &bindings,
            kernel,
            fingerprint(program.ptx.as_bytes()),
        )
    }

    pub(super) fn gemm(
        &mut self,
        stream: &Arc<CudaStream>,
        info: &mut MixedInfo,
        r: &MatMulRegion,
        bindings: &[Binding],
        kernel: &mut Kernel,
        incumbent: u128,
    ) -> Result<()> {
        let Some((output, inputs)) = bindings.split_last() else {
            return Ok(());
        };
        let dtype = output.dtype;
        if r.schedule.plan != MatMulPlan::TensorCoreBF16
            || r.outputs.len() != 1
            || !matches!(
                (r.batch_shape.as_slice(), dtype),
                ([], DType::BF16) | ([4], DType::F32)
            )
            || inputs.len() != r.inputs.len()
            || inputs.iter().zip(&r.inputs).any(|(b, input)| {
                b.dtype != DType::BF16 || b.len != input.source_shape.iter().product::<usize>()
            })
            || output.len != r.output_shape.iter().product::<usize>()
        {
            return Ok(());
        }
        let z = kernel.config.grid_dim.2;
        if z as usize != r.batch_shape.iter().product::<usize>()
            || kernel.config.block_dim != r.schedule.block_threads
        {
            return Ok(());
        }
        // The partial graph binds inputs by slot. Ignore the outer model's
        // node numbers, retaining each composed access and physical extent.
        let mut descriptor = r.clone();
        for input in &mut descriptor.inputs {
            input.tensor.source = input.node;
        }
        let key = Key::Gemm(Box::new(descriptor), dtype, incumbent);
        self.select(stream, info, key, bindings, kernel, |target| {
            let mut choices = vec![];
            let Ok(schedules) =
                r.schedule_candidates(target.matmul_resources, target.supports_async_copy())
            else {
                return Ok(choices);
            };
            for schedule in schedules {
                if schedule == r.schedule {
                    continue;
                }
                let mut candidate = r.clone();
                candidate.schedule = schedule;
                let Ok(mut ir) = TileGraph::lower_matmul_region(&candidate, 0) else {
                    continue;
                };
                for p in &mut ir.params {
                    if !p.is_input {
                        p.dtype = dtype;
                    }
                }
                let t = schedule.block_tile;
                let config = LaunchConfig {
                    block_dim: schedule.block_threads,
                    grid_dim: (
                        u32::try_from(r.n.div_ceil(t.n))?,
                        u32::try_from(r.m.div_ceil(t.m))?,
                        z,
                    ),
                    shared_mem_bytes: 0,
                };
                let desc = format!(
                    "{}x{}x{} warps={} stages={} strides={:?} async={:?}",
                    t.m,
                    t.n,
                    t.k,
                    schedule.thread_count() / 32,
                    schedule.pipeline_stages,
                    (
                        schedule.operand_layouts.0.row_stride,
                        schedule.operand_layouts.1.row_stride
                    ),
                    schedule.async_operands
                );
                if let Ok(c) = lower(target, ir, bindings, config, desc) {
                    choices.push(c)
                }
            }
            Ok(choices)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn row(
        &mut self,
        stream: &Arc<CudaStream>,
        info: &mut MixedInfo,
        row: RowKernel<'_>,
        types: &[DType],
        bindings: &[Binding],
        kernel: &mut Kernel,
        source: String,
    ) -> Result<()> {
        let rows = kernel.config.grid_dim.0;
        if bindings.len() != 2 + types.len()
            || bindings
                .iter()
                .skip(2)
                .any(|b| b.len != rows as usize * row.width)
        {
            return Ok(());
        }
        self.select(
            stream,
            info,
            Key::Rows(source, rows),
            bindings,
            kernel,
            |target| {
                let schedules = row.discover_warps(
                    rows as usize,
                    RowMode::Streamed(types),
                    RowSearch::default(),
                    WarpLoads::Scalar,
                    |f| f.rows_per_block,
                )?;
                Ok(schedules
                    .into_iter()
                    .filter_map(|s| {
                        let config = LaunchConfig {
                            block_dim: s.block,
                            grid_dim: s.grid,
                            shared_mem_bytes: 0,
                        };
                        lower(
                            target,
                            s.ir,
                            bindings,
                            config,
                            format!("warp rows={}", s.block.1),
                        )
                        .ok()
                    })
                    .collect())
            },
        )
    }

    fn select(
        &mut self,
        stream: &Arc<CudaStream>,
        info: &mut MixedInfo,
        key: Key,
        bindings: &[Binding],
        kernel: &mut Kernel,
        build: impl FnOnce(PtxTarget) -> Result<Vec<Candidate>>,
    ) -> Result<()> {
        if !measure::within_budget(bindings)
            || kernel.zero_before.is_some()
            || !bindings
                .iter()
                .map(|b| b.pointer)
                .eq(kernel.pointers.iter().copied())
            || bindings.iter().any(|b| !b.pointer.is_multiple_of(16))
        {
            return Ok(());
        }
        let chosen = if let Some((_, result)) = self.cache.iter().find(|(k, _)| *k == key) {
            info.autotune_cache_hits += 1;
            result.clone()
        } else {
            let (label, input_count) = match &key {
                Key::Gemm(r, dtype, _) => (
                    format!("GEMM {}x{}x{} -> {dtype:?}", r.m, r.k, r.n),
                    r.inputs.len(),
                ),
                Key::Rows(_, rows) => (format!("{} rows={rows}", kernel.label), 2),
            };
            let target = PtxTarget::from_context(stream.context())?;
            let candidates = build(target)?;
            let entry = self.directory.as_ref().and_then(|dir| {
                let device = cache::Device::query(stream, target).ok()?;
                Some(cache::Entry::new(
                    dir,
                    device,
                    &key,
                    kernel.config,
                    bindings,
                    &candidates,
                ))
            });
            let (choice, mut report) = cache::select(
                entry.as_ref(),
                stream,
                kernel,
                &candidates,
                bindings,
                input_count,
            )?;
            if self.directory.is_some() && entry.is_none() {
                report.push_str(" disk=unavailable");
            }
            info.autotune_reports.push(format!("{label} {report}"));
            self.cache.push((key, choice.clone()));
            choice
        };
        if let Some(c) = chosen {
            kernel.function = c.function;
            kernel.config = c.config;
            kernel
                .label
                .push_str(&format!(" autotuned {}", c.description));
            info.autotune_replacements += 1;
        }
        Ok(())
    }
}

fn lower(
    target: PtxTarget,
    ir: TileIR,
    bindings: &[Binding],
    config: LaunchConfig,
    description: String,
) -> Result<Candidate> {
    ensure!(
        ir.params
            .iter()
            .map(|p| p.dtype)
            .eq(bindings.iter().map(|b| b.dtype)),
        "candidate ABI changed"
    );
    let mut tiles = TileGraph::from_kernels([ir])?;
    tiles.optimize_indices()?;
    let graph = PtxGraph::from(tiles).with_target(target);
    Ok(Candidate {
        source: graph.to_ptx(),
        entry: graph
            .kernel_name(NodeIndex::new(0))
            .context("missing tuning entry")?
            .to_owned(),
        config,
        description,
    })
}

impl Candidate {
    fn load(&self, stream: &Arc<CudaStream>, slot: usize) -> Result<Option<Choice>> {
        let module = stream
            .context()
            .load_module(Ptx::from_src(self.source.clone()))?;
        let function = module.load_function(&self.entry)?;
        let (x, y, z) = self.config.block_dim;
        let threads = x * y * z;
        if threads > u32::try_from(function.max_threads_per_block()?)?
            || function.local_size_bytes()? != 0
            || function.occupancy_max_active_blocks_per_multiprocessor(threads, 0, None)? == 0
        {
            return Ok(None);
        }
        Ok(Some(Choice {
            slot,
            function,
            config: self.config,
            description: self.description.clone(),
        }))
    }
}

#[cfg(test)]
mod tests;
