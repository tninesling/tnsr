use super::*;
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    format: PackedFormat,
    cols: usize,
    stride: usize,
    offset: usize,
    bias: bool,
    residual: bool,
}

#[derive(Default)]
pub(super) struct Programs(BTreeMap<Key, CudaFunction>);

pub(super) struct Projection {
    kernel: CudaFunction,
    bytes: CudaSlice<u8>,
    bias: Option<Buffer>,
    key: Key,
    rows: usize,
}

impl Programs {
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
        let key = Key {
            format: m.format,
            cols: m.cols,
            stride,
            offset,
            bias: bias.is_some(),
            residual,
        };
        if let std::collections::btree_map::Entry::Vacant(e) = self.0.entry(key) {
            e.insert(compile(
                stream,
                packed::projection(m.format, m.cols, stride, offset, key.bias, residual)?,
            )?);
        }
        Ok(Projection {
            kernel: self.0[&key].clone(),
            bytes: stream.memcpy_stod(m.data)?,
            bias: bias.map(|b| stream.memcpy_stod(b)).transpose()?,
            key,
            rows: m.rows,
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
            tokens <= CHUNK
                && input.len() >= tokens * k.cols
                && output.len() >= tokens * k.stride
                && k.residual == residual.is_some()
                && residual.is_none_or(|x| x.len() >= tokens * k.stride),
            "invalid packed projection buffers"
        );
        let mut launch = stream.launch_builder(&self.kernel);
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
        unsafe {
            launch.launch(grid(self.rows, tokens, 32)?)?;
        }
        Ok(())
    }
}
