//! Little-endian GGUF v3. Tensor data stays packed and shared until the
//! caller explicitly requests a row or materializes a whole tensor.
//! See <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>.
mod blocks;
mod metadata;

use crate::{Dtype, TensorMap};
use anyhow::{Context, Result, ensure};
pub use blocks::Encoding;
use metadata::{Reader, write_metadata, write_string};
use serde_json::Value;
use std::{collections::BTreeMap, fs, ops::Range, path::Path, sync::Arc};

pub type Metadata = BTreeMap<String, Value>;

#[derive(Clone, Debug)]
pub struct Descriptor {
    /// Logical row-major dimensions. The innermost axis is last.
    pub shape: Vec<usize>,
    pub encoding: Encoding,
    /// Absolute byte offsets from the start of the file.
    pub range: Range<usize>,
}

#[derive(Debug)]
pub struct Header {
    pub metadata: Metadata,
    pub tensors: BTreeMap<String, Descriptor>,
}

#[derive(Clone, Debug)]
pub struct GgufTensor {
    descriptor: Descriptor,
    owner: Arc<Vec<u8>>,
}

impl GgufTensor {
    pub fn shape(&self) -> &[usize] {
        &self.descriptor.shape
    }

    pub fn encoding(&self) -> Encoding {
        self.descriptor.encoding
    }

    pub fn data(&self) -> &[u8] {
        &self.owner[self.descriptor.range.clone()]
    }

    pub fn row(&self, index: usize) -> Result<Vec<f32>> {
        let width = *self.shape().last().context("missing GGUF width")?;
        let stride = self.encoding().row_bytes(width)?;
        ensure!(index < self.data().len() / stride, "GGUF row out of range");
        let start = index * stride;
        self.encoding().decode(&self.data()[start..start + stride])
    }

    pub fn to_f32(&self) -> Result<Vec<f32>> {
        self.encoding().decode(self.data())
    }
}

#[derive(Debug)]
pub struct Gguf {
    pub metadata: Metadata,
    pub tensors: BTreeMap<String, GgufTensor>,
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        Self::decode(fs::read(path).with_context(|| format!("read {}", path.display()))?)
    }

    pub fn decode(bytes: Vec<u8>) -> Result<Self> {
        let Header { metadata, tensors } = Header::parse(&bytes, bytes.len())?;
        let owner = Arc::new(bytes);
        let tensors = tensors
            .into_iter()
            .map(|(name, descriptor)| {
                (
                    name,
                    GgufTensor {
                        descriptor,
                        owner: Arc::clone(&owner),
                    },
                )
            })
            .collect();
        Ok(Self { metadata, tensors })
    }
}

fn align(position: usize, alignment: usize) -> Result<usize> {
    position
        .checked_next_multiple_of(alignment)
        .context("GGUF alignment overflow")
}

fn alignment(metadata: &Metadata) -> Result<usize> {
    let Some(value) = metadata.get("general.alignment") else {
        return Ok(32);
    };
    let n = usize::try_from(value.as_u64().context("invalid GGUF alignment")?)?;
    ensure!(
        n.is_power_of_two() && (8..=1 << 20).contains(&n),
        "unsupported GGUF alignment {n}"
    );
    Ok(n)
}

fn validate_name(name: &str) -> Result<()> {
    ensure!(
        (1..=64).contains(&name.len()) && !name.contains('\0'),
        "invalid GGUF tensor name"
    );
    Ok(())
}

impl Header {
    /// Inspect a bounded prefix without allocating weights. file_len must be the
    /// length of the complete artifact, including the header and alignment gaps.
    pub fn parse(prefix: &[u8], file_len: usize) -> Result<Self> {
        ensure!(prefix.len() <= file_len, "GGUF prefix exceeds file");
        let mut reader = Reader(prefix);
        ensure!(
            reader.take()? == *b"GGUF" && reader.u32()? == 3,
            "expected little-endian GGUF v3"
        );
        let count = reader.size()?;
        ensure!(
            count > 0 && count <= prefix.len() / 32,
            "invalid GGUF tensor count"
        );
        let metadata = reader.metadata()?;
        let alignment = alignment(&metadata)?;
        let mut tensors = BTreeMap::new();
        let mut ranges = Vec::new();
        for _ in 0..count {
            let name = reader.string()?;
            validate_name(name)?;
            let rank = reader.u32()?;
            ensure!((1..=4).contains(&rank), "{name}: invalid GGUF rank {rank}");
            let mut shape = (0..rank)
                .map(|_| reader.size())
                .collect::<Result<Vec<_>>>()?;
            ensure!(!shape.contains(&0), "{name}: empty GGUF dimension");
            let encoding = Encoding::from_code(reader.u32()?, name)?;
            let stride = encoding
                .row_bytes(shape[0])
                .with_context(|| format!("{name}: invalid row"))?;
            let rows = shape[1..]
                .iter()
                .copied()
                .try_fold(1usize, usize::checked_mul)
                .context("GGUF row count overflow")?;
            rows.checked_mul(shape[0])
                .context("GGUF element count overflow")?;
            let size = rows
                .checked_mul(stride)
                .context("GGUF byte count overflow")?;
            let offset = reader.size()?;
            ensure!(
                offset.is_multiple_of(alignment),
                "{name}: unaligned GGUF offset"
            );
            let end = offset.checked_add(size).context("GGUF range overflow")?;
            ranges.push(offset..end);
            shape.reverse();
            let desc = Descriptor {
                shape,
                encoding,
                range: offset..end,
            };
            ensure!(
                tensors.insert(name.to_owned(), desc).is_none(),
                "duplicate GGUF tensor {name}"
            );
        }
        let base = align(prefix.len() - reader.0.len(), alignment)?;
        ranges.sort_unstable_by_key(|r| r.start);
        let mut end = 0;
        for range in ranges {
            ensure!(
                range.start == align(end, alignment)?,
                "overlapping or discontiguous GGUF tensors"
            );
            end = range.end;
        }
        let payload = file_len
            .checked_sub(base)
            .context("truncated GGUF header")?;
        ensure!(
            (end..=align(end, alignment)?).contains(&payload),
            "GGUF payload length mismatch"
        );
        for desc in tensors.values_mut() {
            desc.range = base + desc.range.start..base + desc.range.end;
        }
        Ok(Self { metadata, tensors })
    }
}

/// Emit a dense FP32 GGUF file from logical row-major tensors. Metadata
/// scalars use the standard U32, I32, F32, bool and UTF-8 representations.
pub fn encode(metadata: &Metadata, tensors: &TensorMap) -> Result<Vec<u8>> {
    ensure!(
        metadata.get("general.file_type").is_none_or(|v| v == 0),
        "dense GGUF requires F32 file type"
    );
    write_gguf(metadata, tensors, Quantization::F32)
}

/// Weight-only export policy. Only matrices with whole 32-value blocks in
/// each row are eligible. The input tensors always contain logical FP32 data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantization {
    F32,
    Q8_0,
    Q4_0,
}

impl Quantization {
    /// Physical encoding for a logical row-major shape.
    pub fn encoding(self, shape: &[usize]) -> Encoding {
        self.format(shape).1
    }

    // GGML tensor type and its layout. File types have separate codes.
    fn format(self, shape: &[usize]) -> (u32, Encoding) {
        if !matches!(shape, [_, width] if width.is_multiple_of(32)) {
            return (0, Encoding::F32);
        }
        match self {
            Self::F32 => (0, Encoding::F32),
            Self::Q8_0 => (8, Encoding::Q8_0),
            Self::Q4_0 => (2, Encoding::Q4_0),
        }
    }
}

/// Explicitly quantize FP32 matrices with whole Q8_0 blocks in each row.
/// Vectors, higher ranks and matrices with unaligned rows remain FP32.
pub fn encode_q8(metadata: &Metadata, tensors: &TensorMap) -> Result<Vec<u8>> {
    encode_quantized(metadata, tensors, Quantization::Q8_0)
}

/// Write FP32 tensors under an explicit policy. Packed file metadata is
/// emitted only if at least one matrix actually uses the requested format.
pub fn encode_quantized(
    metadata: &Metadata,
    tensors: &TensorMap,
    quantization: Quantization,
) -> Result<Vec<u8>> {
    let file_type = match quantization {
        Quantization::F32 => return encode(metadata, tensors),
        Quantization::Q8_0 => 7,
        Quantization::Q4_0 => 2,
    };
    let mut metadata = metadata.clone();
    if tensors
        .values()
        .any(|view| quantization.encoding(view.shape()) != Encoding::F32)
    {
        metadata.insert("general.file_type".into(), file_type.into());
        metadata.insert("general.quantization_version".into(), 2.into());
    } else {
        metadata.insert("general.file_type".into(), 0.into());
        metadata.remove("general.quantization_version");
    }
    write_gguf(&metadata, tensors, quantization)
}

fn write_gguf(
    metadata: &Metadata,
    tensors: &TensorMap,
    quantization: Quantization,
) -> Result<Vec<u8>> {
    ensure!(!tensors.is_empty(), "empty GGUF tensor set");
    let alignment = alignment(metadata)?;
    let mut output = b"GGUF".to_vec();
    output.extend(3_u32.to_le_bytes());
    output.extend(u64::try_from(tensors.len())?.to_le_bytes());
    write_metadata(&mut output, metadata)?;
    let mut offset = 0usize;
    for (name, view) in tensors {
        validate_name(name)?;
        ensure!(
            view.dtype() == Dtype::F32
                && (1..=4).contains(&view.shape().len())
                && !view.shape().contains(&0),
            "{name}: expected nonempty FP32 GGUF tensor"
        );
        ensure!(
            view.words().all(|v| f32::from_le_bytes(v).is_finite()),
            "{name}: nonfinite GGUF weight"
        );
        write_string(&mut output, name)?;
        output.extend(u32::try_from(view.shape().len())?.to_le_bytes());
        for &dim in view.shape().iter().rev() {
            output.extend(u64::try_from(dim)?.to_le_bytes());
        }
        let (tag, encoding) = quantization.format(view.shape());
        let size = if encoding == Encoding::F32 {
            view.data().len()
        } else {
            encoding
                .row_bytes(view.shape()[1])?
                .checked_mul(view.shape()[0])
                .context("GGUF packed size overflow")?
        };
        output.extend(tag.to_le_bytes());
        output.extend(u64::try_from(offset)?.to_le_bytes());
        offset = align(
            offset.checked_add(size).context("GGUF size overflow")?,
            alignment,
        )?;
    }
    output.resize(align(output.len(), alignment)?, 0);
    output.try_reserve_exact(offset)?;
    for (name, view) in tensors {
        match quantization.encoding(view.shape()) {
            Encoding::F32 => output.extend_from_slice(view.data()),
            encoding => blocks::write_packed(&mut output, view.data(), encoding)
                .with_context(|| format!("quantize {name}"))?,
        }
        output.resize(align(output.len(), alignment)?, 0);
    }
    Ok(output)
}

#[cfg(test)]
mod tests;
