//! Logical workspace accounting using the same schedule and reuse decisions
//! as the resident trainer. No device query, data allocation or PTX JIT.
use super::*;

/// Estimate extra logical bytes for dynamic calibration, scales and packed
/// inputs. Count all scratch created within one projection plus any live
/// cross-projection operands. The base graph already charges for MMA outputs.
/// This excludes allocator slack, pool fragmentation and CUDA graph storage.
/// Broadcasts conservatively count the full logical input for calibration.
pub fn estimate_fp8_training<G>(
    graph: &TensorGraph<f32, G>,
    forward_only_validation: bool,
) -> Result<(Fp8Info, usize)> {
    estimate_fp8_training_with_cache(graph, forward_only_validation, false)
}

/// Include pinned FP8 parameter words and scale reduction buffers. Assumes
/// all graph parameters belong to the resident owner, as in the decoder.
pub fn estimate_fp8_training_with_cache<G>(
    graph: &TensorGraph<f32, G>,
    forward_only_validation: bool,
    cache_weights: bool,
) -> Result<(Fp8Info, usize)> {
    let mut schedule = Schedule::new(graph, true, forward_only_validation)?;
    if cache_weights {
        schedule.cache_weights(graph, |_| true)?;
    }
    let mut info = Fp8Info::default();
    let mut saved = HashMap::<Key, Binding>::new();
    let mut peak = 0;
    let dtypes = value_dtypes(graph);
    let dtype = |node| {
        if dtypes.get(&node) == Some(&ValueDType::BF16) {
            DType::BF16
        } else {
            DType::F32
        }
    };
    for node in graph.toposort() {
        let Some(projection) = schedule.products.remove(&node) else {
            continue;
        };
        let operand = |id, format, transpose| -> Result<_> {
            let shape = graph[id].shape().clone();
            let len = shape
                .iter()
                .try_fold(1usize, |v, &n| v.checked_mul(n))
                .context("FP8 estimate shape overflow")?;
            let value = Value {
                binding: Binding {
                    pointer: 0,
                    len,
                    dtype: dtype(id),
                },
                view: VirtualTensor::identity(id, shape.clone(), dtype(id)),
                source_shape: shape,
                chain: vec![],
            };
            Ok((value, keys(graph, id, format, transpose)))
        };
        let inputs = graph.inputs(node);
        let pair = [
            operand(inputs[0], projection.lhs, false)?,
            operand(inputs[1], projection.rhs, true)?,
        ];
        // Pinned outputs are charged once across the entire plan, even
        // if the same scale/pack also has multiple users in this replay.
        let mut words = saved
            .iter()
            .filter_map(|(key, b)| (!schedule.weights.contains(key)).then_some(b))
            .try_fold(0usize, |n, b| n.checked_add(b.len))
            .context("FP8 live storage overflow")?;
        let mut builder = Builder {
            saved: &mut saved,
            remaining: &mut schedule.remaining,
            info: &mut info,
            weights: &schedule.weights,
            emit: |step: Step, cache: bool| {
                step.check()?;
                if !cache && step.ir.kernel_name != "fp8_linear" {
                    words = words
                        .checked_add(step.len)
                        .context("FP8 scratch overflow")?;
                }
                Ok(Binding {
                    pointer: 0,
                    len: step.len,
                    dtype: step.dtype,
                })
            },
        };
        builder.product(projection, pair, dtype(node))?;
        peak = peak.max(words);
    }
    schedule.finish(&saved)?;
    let bytes = peak
        .checked_mul(size_of::<u32>())
        .and_then(|n| n.checked_add(info.weight_cache_bytes))
        .context("FP8 byte count overflow")?;
    Ok((info, bytes))
}
