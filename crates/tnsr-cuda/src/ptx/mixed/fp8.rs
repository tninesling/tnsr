//! Native FP8 contractions in the mixed training schedule. Keep the graph's
//! declared storage types at both boundaries. All scale reductions, packing,
//! matrix products and casts are explicit kernels in the captured stream.
use super::*;
use crate::ptx::{executor::decoder_ptx, target::pointwise_launch_config};
use crate::tile::TileIR;
use cudarc::driver::CudaFunction;
use tnsr_compiler::fp8::{Projection, Role, plan};
use tnsr_core::fp8::Fp8Format;
use tnsr_cuda_kernels::{fp8::Linear, fp8_conversion::CalibrationPass, fp8_training};
use tnsr_training::mixed::Fp8Info;

mod cache;
pub(super) use cache::WeightCache;
mod estimate;
pub use estimate::{estimate_fp8_training, estimate_fp8_training_with_cache};
use std::collections::HashSet;
#[cfg(test)]
mod tests;

/// Both caches refer to values computed *inside* a single replay. Reading the
/// same tensor in another orientation preserves its amax but changes its bytes.
#[derive(Clone, Copy, Hash, PartialEq, Eq, Debug)]
pub(super) enum Key {
    Scale(NodeIndex, Fp8Format),
    Words(NodeIndex, Fp8Format, bool),
}

fn keys<G>(
    graph: &TensorGraph<f32, G>,
    source: NodeIndex,
    format: Fp8Format,
    transpose: bool,
) -> [Key; 2] {
    let mut root = source;
    while matches!(
        &graph[root],
        TensorGraphNode::Transpose { .. }
            | TensorGraphNode::Permute { .. }
            | TensorGraphNode::Reshape { .. }
            | TensorGraphNode::Flatten { .. }
    ) {
        let inputs = graph.inputs(root);
        let [input] = inputs.as_slice() else { break };
        root = *input;
    }
    [
        Key::Scale(root, format),
        Key::Words(source, format, transpose),
    ]
}

#[derive(Default)]
pub(super) struct Schedule {
    pub products: HashMap<NodeIndex, Projection>,
    remaining: HashMap<Key, usize>,
    compiled: HashMap<String, CudaFunction>,
    weights: HashSet<Key>,
}

/// One checked launch. All builder ABIs have exactly one final output.
struct Step {
    ir: TileIR,
    config: LaunchConfig,
    inputs: Vec<Binding>,
    len: usize,
    dtype: DType,
}

impl Step {
    fn pointwise(ir: TileIR, inputs: Vec<Binding>, len: usize, dtype: DType) -> Result<Self> {
        Ok(Self {
            ir,
            inputs,
            len,
            dtype,
            config: pointwise_launch_config(u32::try_from(len)?),
        })
    }

    fn check(&self) -> Result<()> {
        let (out, args) = self
            .ir
            .params
            .split_last()
            .context("empty FP8 kernel ABI")?;
        ensure!(
            self.len > 0
                && self.len <= u32::MAX as usize
                && !out.is_input
                && out.dtype == self.dtype
                && args.len() == self.inputs.len()
                && args
                    .iter()
                    .zip(&self.inputs)
                    .all(|(arg, b)| arg.is_input && arg.dtype == b.dtype && b.len > 0),
            "invalid FP8 kernel bindings for {}",
            self.ir.kernel_name
        );
        Ok(())
    }

    fn install(
        self,
        exec: &mut MixedExecutor,
        cache: &mut HashMap<String, CudaFunction>,
        node: NodeIndex,
        role: Role,
        target: PtxTarget,
    ) -> Result<Binding> {
        self.check()?;
        let label = format!("fp8 {role:?} {}", self.ir.kernel_name);
        let module = decoder_ptx(self.ir, target)?;
        let ptx = module.to_ptx();
        let function = if let Some(f) = cache.get(&ptx) {
            f.clone()
        } else {
            let name = module.region_kernel_name(0).context("FP8 entry missing")?;
            let function = exec
                .stream
                .context()
                .load_module(Ptx::from_src(ptx.as_str()))?
                .load_function(name)?;
            cache.insert(ptx, function.clone());
            function
        };
        // Mixed's four-byte scratch slots are untyped CUDA allocations.
        // Packed words occupy exactly one such slot per four FP8 codes.
        // No host f32 view or math operation observes a packed binding.
        let storage = if self.dtype == DType::U32 {
            DType::F32
        } else {
            self.dtype
        };
        let mut output = exec.alloc(node, vec![self.len], storage)?.1.binding;
        output.dtype = self.dtype;
        let pointers = self
            .inputs
            .iter()
            .map(|b| b.pointer)
            .chain([output.pointer])
            .collect();
        exec.kernels.push(Kernel {
            owner: Some(node),
            label,
            function,
            config: self.config,
            pointers,
            zero_before: None,
        });
        Ok(output)
    }
}

impl Schedule {
    pub fn new<G>(graph: &TensorGraph<f32, G>, enabled: bool, validation: bool) -> Result<Self> {
        if !enabled {
            return Ok(Self::default());
        }
        let products = plan(graph)?;
        ensure!(
            !products.is_empty(),
            "no aligned native FP8 matrix products in the graph"
        );
        let mut remaining = HashMap::new();
        // Validation can skip a producer scheduled in a gradient-only range.
        // Keep its products self-contained, independent of the training pass.
        if !validation {
            for (&node, p) in &products {
                let inputs = graph.inputs(node);
                for key in keys(graph, inputs[0], p.lhs, false)
                    .into_iter()
                    .chain(keys(graph, inputs[1], p.rhs, true))
                {
                    *remaining.entry(key).or_default() += 1;
                }
            }
        }
        Ok(Self {
            products,
            remaining,
            compiled: HashMap::new(),
            weights: HashSet::new(),
        })
    }

    pub fn finish(self, saved: &HashMap<Key, Binding>) -> Result<()> {
        ensure!(
            self.products.is_empty()
                && saved.is_empty()
                && self.remaining.values().all(|&v| v == 0),
            "a conflicting graph rewrite skipped a native FP8 product"
        );
        Ok(())
    }

    pub fn install<G>(
        &mut self,
        exec: &mut MixedExecutor,
        graph: &TensorGraph<f32, G>,
        node: NodeIndex,
        p: Projection,
        dtype: DType,
    ) -> Result<Value> {
        let inputs = graph.inputs(node);
        let operand = |id: NodeIndex, format, transpose| -> Result<_> {
            Ok((
                exec.values.get(&id).context("FP8 operand missing")?.clone(),
                keys(graph, id, format, transpose),
            ))
        };
        let pair = [
            operand(inputs[0], p.lhs, false)?,
            operand(inputs[1], p.rhs, true)?,
        ];
        let target = PtxTarget::from_context(exec.stream.context())?;
        let mut saved = std::mem::take(&mut exec.fp8_saved);
        let mut info = std::mem::take(&mut exec.info.fp8);
        let mut builder = Builder {
            saved: &mut saved,
            remaining: &mut self.remaining,
            info: &mut info,
            weights: &self.weights,
            emit: |s: Step, cache| {
                let output = s.install(exec, &mut self.compiled, node, p.role, target)?;
                if cache {
                    exec.fp8_weights.pin(output)?;
                }
                Ok(output)
            },
        };
        let binding = builder.product(p, pair, dtype)?;
        exec.fp8_saved = saved;
        exec.info.fp8 = info;
        let shape = vec![p.m, p.n];
        Ok(Value {
            binding,
            view: VirtualTensor::identity(node, shape.clone(), dtype),
            source_shape: shape,
            chain: Vec::new(),
        })
    }
}

struct Builder<'a, F> {
    saved: &'a mut HashMap<Key, Binding>,
    remaining: &'a mut HashMap<Key, usize>,
    info: &'a mut Fp8Info,
    weights: &'a HashSet<Key>,
    emit: F,
}

impl<F: FnMut(Step, bool) -> Result<Binding>> Builder<'_, F> {
    fn launch(&mut self, step: Step, cache: bool) -> Result<Binding> {
        if cache {
            self.info.weight_cache_kernels += 1;
            self.info.weight_cache_bytes = self
                .info
                .weight_cache_bytes
                .checked_add(
                    step.len
                        .checked_mul(size_of::<u32>())
                        .context("FP8 cached extent overflow")?,
                )
                .context("FP8 weight cache size overflow")?;
        }
        (self.emit)(step, cache)
    }

    fn retain(&mut self, key: Key, binding: Binding) -> Result<()> {
        if let Some(count) = self.remaining.get_mut(&key) {
            *count = count.checked_sub(1).context("FP8 use count mismatch")?;
            if *count > 0 {
                self.saved.insert(key, binding);
            } else {
                self.saved.remove(&key);
            }
        }
        Ok(())
    }

    fn calibrate(
        &mut self,
        mut source: Binding,
        format: Fp8Format,
        cache: bool,
    ) -> Result<Binding> {
        self.info.calibrations += 1;
        self.info.cached_weight_calibrations += usize::from(cache);
        loop {
            let pass = CalibrationPass {
                input_len: source.len,
                format,
            };
            let len = pass.output_len();
            let config = LaunchConfig {
                grid_dim: (u32::try_from(len)?, 1, 1),
                block_dim: CalibrationPass::BLOCK,
                shared_mem_bytes: 0,
            };
            source = self.launch(
                Step {
                    ir: pass.ir_with_input(source.dtype)?,
                    config,
                    inputs: vec![source],
                    len,
                    dtype: DType::F32,
                },
                cache,
            )?;
            if len == 1 {
                return Ok(source);
            }
        }
    }

    fn operand(
        &mut self,
        (source, [scale_key, words_key]): (Value, [Key; 2]),
        shape: [usize; 2],
        transpose: bool,
        format: Fp8Format,
    ) -> Result<(Binding, Binding)> {
        let len = shape[0]
            .checked_mul(shape[1])
            .context("FP8 operand overflow")?;
        ensure!(
            source.view.shape == shape
                && source
                    .source_shape
                    .iter()
                    .try_fold(1usize, |a, &b| a.checked_mul(b))
                    == Some(source.binding.len)
                && source.view.dtype == source.binding.dtype,
            "FP8 operand shape or storage mismatch"
        );
        let scale = self.saved.get(&scale_key).copied();
        if scale.is_some() {
            self.info.reused_scales += 1;
        }
        let (words, scale) = if let Some(&words) = self.saved.get(&words_key) {
            self.info.reused_packs += 1;
            (words, scale.context("reused FP8 bytes have no scale")?)
        } else {
            // Validated views cover every physical element. Reordering and
            // repeating elements cannot affect the absolute maximum.
            let ir = fp8_training::pack_chain(
                &source.view,
                &source.source_shape,
                &source.chain,
                transpose,
                format,
            )?;
            let scale = match scale {
                Some(binding) => binding,
                None => {
                    self.calibrate(source.binding, format, self.weights.contains(&scale_key))?
                }
            };
            self.info.packs += 1;
            let cache = self.weights.contains(&words_key);
            self.info.cached_weight_packs += usize::from(cache);
            let words = self.launch(
                Step::pointwise(ir, vec![source.binding, scale], len.div_ceil(4), DType::U32)?,
                cache,
            )?;
            (words, scale)
        };
        self.retain(scale_key, scale)?;
        self.retain(words_key, words)?;
        Ok((words, scale))
    }

    fn product(
        &mut self,
        p: Projection,
        [a, b]: [(Value, [Key; 2]); 2],
        dtype: DType,
    ) -> Result<Binding> {
        let spec = Linear {
            m: p.m,
            n: p.n,
            k: p.k,
            input: p.lhs,
            weights: p.rhs,
        };
        let config = LaunchConfig {
            grid_dim: spec.grid()?,
            block_dim: Linear::BLOCK,
            shared_mem_bytes: 0,
        };
        let (a, sa) = self.operand(a, [p.m, p.k], false, p.lhs)?;
        let (b, sb) = self.operand(b, [p.k, p.n], true, p.rhs)?;
        let len = p.m * p.n;
        ensure!(
            a.len == p.m * p.k / 4 && b.len == p.k * p.n / 4 && sa.len == 1 && sb.len == 1,
            "FP8 MMA input extent mismatch"
        );
        let out = self.launch(
            Step {
                ir: spec.ir_with_output(dtype)?,
                config,
                inputs: vec![a, b, sa, sb],
                len,
                dtype,
            },
            false,
        )?;
        match p.role {
            Role::Forward => self.info.forward += 1,
            Role::InputGradient => self.info.input_gradient += 1,
            Role::WeightGradient => self.info.weight_gradient += 1,
        }
        Ok(out)
    }
}
