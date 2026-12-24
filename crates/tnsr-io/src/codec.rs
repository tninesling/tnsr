use crate::{Dtype, TensorMap, TensorSource};
use anyhow::{Context, Result, ensure};
use safetensors::tensor::{Metadata, TensorView as BorrowedView};
use std::{ops::Range, sync::Arc};

// Match the upstream Safetensors header limit before parsing JSON.
const MAX_HEADER_SIZE: usize = 100_000_000;

/// Immutable dense, little-endian data. All views decoded from a file share
/// one backing allocation. A view can outlive its source map.
#[derive(Clone, Debug)]
pub struct TensorView {
    dtype: Dtype,
    shape: Vec<usize>,
    owner: Arc<Vec<u8>>,
    range: Range<usize>,
}

impl TensorView {
    pub fn from_f32(shape: Vec<usize>, values: &[f32]) -> Result<Self> {
        Self::from_words(
            Dtype::F32,
            shape,
            values.iter().copied().map(f32::to_le_bytes),
        )
    }

    pub fn from_u32(shape: Vec<usize>, values: &[u32]) -> Result<Self> {
        Self::from_words(
            Dtype::U32,
            shape,
            values.iter().copied().map(u32::to_le_bytes),
        )
    }

    fn from_words(
        dtype: Dtype,
        shape: Vec<usize>,
        words: impl ExactSizeIterator<Item = [u8; 4]>,
    ) -> Result<Self> {
        let count = shape
            .iter()
            .copied()
            .try_fold(1usize, usize::checked_mul)
            .context("tensor shape overflow")?;
        // The upstream view constructor computes this product in bits.
        count
            .checked_mul(dtype.bitsize())
            .context("tensor size overflow")?;
        ensure!(
            count == words.len(),
            "tensor length disagrees with shape {shape:?}"
        );
        let bytes = words.collect::<Vec<_>>().into_flattened();
        Ok(Self {
            dtype,
            shape,
            range: 0..bytes.len(),
            owner: Arc::new(bytes),
        })
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn data(&self) -> &[u8] {
        &self.owner[self.range.clone()]
    }

    pub(crate) fn words(&self) -> impl Iterator<Item = [u8; 4]> {
        self.data().as_chunks::<4>().0.iter().copied()
    }

    pub fn to_f32(&self) -> Result<Vec<f32>> {
        ensure!(self.dtype == Dtype::F32, "expected F32, got {}", self.dtype);
        Ok(self.words().map(f32::from_le_bytes).collect())
    }

    /// Explicit inference-only promotion. Native training never calls this.
    pub fn promote_f32(&self) -> Result<Vec<f32>> {
        match self.dtype {
            Dtype::F32 => self.to_f32(),
            Dtype::F16 => Ok(self
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| half::f16::from_le_bytes(*p).to_f32())
                .collect()),
            Dtype::BF16 => Ok(self
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| half::bf16::from_le_bytes(*p).to_f32())
                .collect()),
            _ => anyhow::bail!("expected floating tensor"),
        }
    }

    pub fn to_u32(&self) -> Result<Vec<u32>> {
        ensure!(self.dtype == Dtype::U32, "expected U32, got {}", self.dtype);
        Ok(self.words().map(u32::from_le_bytes).collect())
    }
}

impl TensorSource for TensorMap {
    fn names(&self) -> impl Iterator<Item = &str> {
        self.keys().map(String::as_str)
    }

    fn view(&self, name: &str) -> Result<TensorView> {
        self.get(name)
            .cloned()
            .with_context(|| format!("missing tensor {name}"))
    }
}

pub(crate) fn validate_name(name: &str) -> Result<()> {
    ensure!(
        !name.is_empty() && name != "__metadata__",
        "invalid tensor name {name:?}"
    );
    Ok(())
}

/// Decode the dense FP32/U32/FP16/BF16 subset, retaining the original payload bytes.
pub fn decode(bytes: Vec<u8>) -> Result<TensorMap> {
    let (prefix, rest) = bytes
        .split_first_chunk::<8>()
        .context("missing Safetensors header length")?;
    let len = usize::try_from(u64::from_le_bytes(*prefix))?;
    ensure!(len <= MAX_HEADER_SIZE, "Safetensors header too large");
    let (header, payload) = rest
        .split_at_checked(len)
        .context("truncated Safetensors header")?;
    ensure!(header.first() == Some(&b'{'), "invalid Safetensors header");
    // Reject duplicate keys before the upstream map can silently merge them.
    let metadata: Metadata = serde_json::from_value(crate::json::parse(header)?)
        .context("invalid Safetensors metadata")?;
    // Upstream Metadata validates shape products, contiguous offsets and
    // alignment. Matching the byte count bounds every offset by payload.len().
    ensure!(
        metadata.data_len() == payload.len(),
        "Safetensors payload length mismatch"
    );
    let start = bytes.len() - payload.len();
    let owner = Arc::new(bytes);
    let mut tensors = TensorMap::new();
    for (name, info) in metadata.tensors() {
        validate_name(&name)?;
        ensure!(
            matches!(
                info.dtype,
                Dtype::F32 | Dtype::U32 | Dtype::BF16 | Dtype::F16
            ),
            "{name}: unsupported dtype {}",
            info.dtype
        );
        let (lo, hi) = info.data_offsets;
        tensors.insert(
            name,
            TensorView {
                dtype: info.dtype,
                shape: info.shape.clone(),
                owner: Arc::clone(&owner),
                range: start + lo..start + hi,
            },
        );
    }
    ensure!(!tensors.is_empty(), "empty Safetensors archive");
    Ok(tensors)
}

/// Serialize canonical tensors without adding application-specific metadata.
pub fn encode(tensors: &TensorMap) -> Result<Vec<u8>> {
    ensure!(!tensors.is_empty(), "empty Safetensors archive");
    let mut views = Vec::with_capacity(tensors.len());
    // Account for the header and prefix as well as the payload.
    let mut total = 8 + MAX_HEADER_SIZE;
    for (name, tensor) in tensors {
        validate_name(name)?;
        total = total
            .checked_add(tensor.data().len())
            .context("Safetensors payload size overflow")?;
        let view = BorrowedView::new(tensor.dtype, tensor.shape.clone(), tensor.data())?;
        views.push((name, view));
    }
    ensure!(
        isize::try_from(total).is_ok(),
        "Safetensors buffer too large"
    );
    safetensors::serialize(views, None).context("serialize Safetensors")
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::SafeTensors;

    // Produced with Python's json.dumps(separators=(',', ':')), padded to
    // eight bytes, and struct.pack('<Q120sffI', 120, header, 1.25, -0., 0xff807f01).
    const FIXTURE: &[u8] = b"\x78\0\0\0\0\0\0\0\
        {\"weights\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},\
        \"words\":{\"dtype\":\"U32\",\"shape\":[],\"data_offsets\":[8,12]}}   \
        \x00\x00\xa0\x3f\x00\x00\x00\x80\x01\x7f\x80\xff";

    #[test]
    fn standard_fixture_keeps_shared_bytes_alive() -> Result<()> {
        let source = decode(FIXTURE.to_vec())?;
        assert_eq!(source.names().collect::<Vec<_>>(), ["weights", "words"]);
        let weights = source.view("weights")?;
        let words = source.view("words")?;
        assert_eq!(
            weights.data().as_ptr(),
            source.view("weights")?.data().as_ptr()
        );
        assert!(Arc::ptr_eq(&weights.owner, &words.owner));
        assert!(source.view("unknown").is_err());
        drop(source);
        assert_eq!(
            weights
                .to_f32()?
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            [1.25f32.to_bits(), (-0f32).to_bits()]
        );
        assert_eq!(words.to_u32()?, [0xff807f01]);
        assert!(words.to_f32().is_err() && weights.to_u32().is_err());
        Ok(())
    }

    #[test]
    fn upstream_reader_opens_native_output() -> Result<()> {
        let source = TensorMap::from([
            (
                "weights".into(),
                TensorView::from_f32(vec![2], &[1.25, -0.])?,
            ),
            ("words".into(), TensorView::from_u32(vec![], &[0xff807f01])?),
            ("empty".into(), TensorView::from_u32(vec![0, 2], &[])?),
        ]);
        let bytes = encode(&source)?;
        let reader = SafeTensors::deserialize(&bytes)?;
        assert_eq!(reader.len(), source.len());
        for (name, expected) in source {
            let actual = reader.tensor(&name)?;
            assert_eq!(actual.dtype(), expected.dtype());
            assert_eq!(actual.shape(), expected.shape());
            assert_eq!(actual.data(), expected.data());
        }
        Ok(())
    }

    #[test]
    fn rejects_invalid_archives_and_shapes() -> Result<()> {
        assert!(encode(&TensorMap::new()).is_err());
        assert!(TensorView::from_f32(vec![usize::MAX, 2], &[]).is_err());
        assert!(TensorView::from_u32(vec![usize::MAX], &[]).is_err());
        assert!(TensorView::from_f32(vec![2], &[1.]).is_err());
        for n in 0..FIXTURE.len() {
            assert!(decode(FIXTURE[..n].to_vec()).is_err());
        }
        assert!(decode([FIXTURE, &[0]].concat()).is_err());
        for header in [
            r#"{}"#,
            r#"{"":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}"#,
            r#"{"a":{"dtype":"F32","shape":[0],"data_offsets":[0,0]},"a":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}"#,
            r#"{"a":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,0]}}"#,
            r#"{"a":{"dtype":"U32","shape":[1],"data_offsets":[4,8]}}"#,
            r#"{"a":{"dtype":"I32","shape":[0],"data_offsets":[0,0]}}"#,
        ] {
            let len = u64::try_from(header.len())?.to_le_bytes();
            assert!(
                decode([len.as_slice(), header.as_bytes()].concat()).is_err(),
                "{header}"
            );
        }
        Ok(())
    }
}
