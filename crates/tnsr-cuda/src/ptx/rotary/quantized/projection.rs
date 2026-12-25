use super::*;
use std::collections::BTreeMap;

#[derive(Clone)]
struct Kernels {
    dot: [CudaFunction; 2],
    full: Option<(CudaFunction, LaunchConfig)>,
}

#[derive(Default)]
pub(super) struct Programs {
    prefill: PackedPrefill,
    cache: BTreeMap<packed::Linear, Kernels>,
}

pub(super) const TILE: usize = 8;

pub(super) struct Projection {
    kernels: Kernels,
    bytes: CudaSlice<u8>,
    bias: Option<Buffer>,
    key: packed::Linear,
}

impl Programs {
    pub(super) fn new(prefill: PackedPrefill) -> Self {
        Self {
            prefill,
            cache: BTreeMap::new(),
        }
    }

    pub(super) fn upload(
        &mut self,
        stream: &Arc<CudaStream>,
        m: PackedMatrix<'_>,
        stride: usize,
        offset: usize,
        bias: Option<&[f32]>,
        residual: bool,
    ) -> Result<Projection> {
        ensure!(
            offset.checked_add(m.rows).is_some_and(|end| end <= stride)
                && bias.is_none_or(|b| b.len() == m.rows),
            "invalid packed projection slice"
        );
        let key = packed::Linear {
            rows: m.rows,
            format: m.format,
            cols: m.cols,
            stride,
            offset,
            bias: bias.is_some(),
            residual,
        };
        if let std::collections::btree_map::Entry::Vacant(e) = self.cache.entry(key) {
            let build = |tile| {
                compile(
                    stream,
                    packed::projection_tile(
                        m.format, m.cols, stride, offset, key.bias, residual, tile,
                    )?,
                )
            };
            let full = if self.prefill == PackedPrefill::Bf16 {
                let config = LaunchConfig {
                    grid_dim: key.bf16_grid(CHUNK)?,
                    block_dim: packed::Linear::BF16_BLOCK,
                    shared_mem_bytes: 0,
                };
                Some((compile(stream, key.bf16_ir()?)?, config))
            } else {
                None
            };
            e.insert(Kernels {
                dot: [build(1)?, build(TILE)?],
                full,
            });
        }
        Ok(Projection {
            kernels: self.cache[&key].clone(),
            bytes: stream.memcpy_stod(m.data)?,
            bias: bias.map(|b| stream.memcpy_stod(b)).transpose()?,
            key,
        })
    }
}

pub(super) fn grid(x: usize, y: usize, threads: usize) -> Result<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (u32::try_from(x)?, u32::try_from(y)?, 1),
        block_dim: (u32::try_from(threads)?, 1, 1),
        shared_mem_bytes: 0,
    })
}

impl Projection {
    pub(super) fn apply(
        &self,
        stream: &Arc<CudaStream>,
        tokens: usize,
        input: &Buffer,
        residual: Option<&Buffer>,
        output: &mut Buffer,
    ) -> Result<()> {
        let k = self.key;
        ensure!(
            (1..=CHUNK).contains(&tokens)
                && input.len() >= tokens * k.cols
                && output.len() >= tokens * k.stride
                && k.residual == residual.is_some()
                && residual.is_none_or(|x| x.len() >= tokens * k.stride),
            "invalid packed projection buffers"
        );
        // Only projection scratch rows can be padded. They are zero-initialized
        // on allocation and every dot reads a single token. The following
        // attention and cache writes launch only for live positions.
        let groups = tokens.div_ceil(TILE);
        let padded = groups * TILE;
        let tiled = tokens >= TILE / 2
            && input.len() >= padded * k.cols
            && output.len() >= padded * k.stride
            && residual.is_none_or(|x| x.len() >= padded * k.stride);
        let rows = if tiled { groups } else { tokens };
        let (kernel, config) = match &self.kernels.full {
            Some((kernel, config)) if tokens == CHUNK => (kernel, *config),
            _ => (
                &self.kernels.dot[usize::from(tiled)],
                grid(k.rows, rows, 32)?,
            ),
        };
        let mut launch = stream.launch_builder(kernel);
        launch.arg(&self.bytes).arg(&self.bytes).arg(input);
        if let Some(b) = &self.bias {
            launch.arg(b);
        }
        if let Some(r) = residual {
            launch.arg(r);
        }
        launch.arg(output);
        // SAFETY: The program key fixes the argument list and output stride.
        // Both read-only pointers address the same checked allocation. Byte
        // instructions need no alignment, and all FP16 offsets are even.
        // BF16 launches use exactly CHUNK live rows and a validated complete grid.
        unsafe {
            launch.launch(config)?;
        }
        Ok(())
    }
}
