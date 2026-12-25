use super::*;
use crate::TensorView;
use ring::digest::{SHA256, digest};
use serde_json::json;

fn hash(bytes: &[u8]) -> String {
    digest(&SHA256, bytes)
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[test]
fn gguf_dense_roundtrip() -> Result<()> {
    let metadata = Metadata::from([
        ("general.alignment".into(), json!(64)),
        ("general.architecture".into(), json!("qwen2")),
        (
            "tokenizer.ggml.tokens".into(),
            json!(["hello", "ä", "world"]),
        ),
        ("tokenizer.ggml.token_type".into(), json!([1, 1, 1])),
        ("tokenizer.ggml.add_bos_token".into(), json!(false)),
        ("tokenizer.ggml.scores".into(), json!([0.0, 0.5, 1.5])),
    ]);
    let tensors = TensorMap::from([
        (
            "test.a".into(),
            TensorView::from_f32(vec![2, 3], &[1., 2., 3., 4., 5., 6.])?,
        ),
        ("test.b".into(), TensorView::from_f32(vec![1], &[-1.])?),
    ]);
    let encoded = encode(&metadata, &tensors)?;
    let header = Header::parse(&encoded, encoded.len())?;
    let base = header.tensors["test.a"].range.start;
    assert_eq!(base % 64, 0);
    assert_eq!(header.tensors["test.b"].range.start, base + 64);
    assert_eq!(
        Header::parse(&encoded[..base], encoded.len())?.metadata,
        metadata
    );
    let gguf = Gguf::decode(encoded)?;
    assert_eq!(gguf.metadata, metadata);
    let tensor = gguf.tensors["test.a"].clone();
    drop(gguf);
    assert_eq!(tensor.shape(), [2, 3]);
    assert_eq!(tensor.row(1)?, [4., 5., 6.]);
    assert!(tensor.row(2).is_err());
    assert_eq!(tensor.to_f32()?, tensors["test.a"].to_f32()?);
    Ok(())
}

#[test]
fn scalar_blocks_match_llama_cpp_reference() -> Result<()> {
    // GGUF 0.19.0 gguf.quants.dequantize on one deterministic block,
    // hashed across every output slot in little-endian FP32 order. Unit
    // scales are powers of two to make exact bit comparisons portable.
    for (encoding, expected) in [
        (
            Encoding::Q4_0,
            "aba43eccd284db796a4fdc578901ba2d1436e26d532dfcd7b49735831b2a43a1",
        ),
        (
            Encoding::Q4K,
            "c8ead0e9fd9d6e228dc284ff4977fffbd47d2afcb4aaaf456080143f7efa0f42",
        ),
        (
            Encoding::Q5K,
            "5b55dad2108aaa0642eb15c075e5df591e63c8aaf575d7f34e3251c261816c0a",
        ),
        (
            Encoding::Q6K,
            "384d755bad82f88f2fe32fe01fc7b349e3c7b6256849cc84c7968660b8f0a664",
        ),
        (
            Encoding::Q8_0,
            "98cb0ed3f6d5daa23caadd55656d6ccda1e40c6fbe4450af636bf5e61819dbb1",
        ),
    ] {
        let (width, size) = encoding.block();
        let mut block: Vec<u8> = (0..size).map(|i| (37 * i + 13).to_le_bytes()[0]).collect();
        match encoding {
            Encoding::Q6K => block[208..].copy_from_slice(&[0, 0x38]),
            Encoding::Q8_0 | Encoding::Q4_0 => block[..2].copy_from_slice(&[0, 0x38]),
            _ => block[..4].copy_from_slice(&[0, 0x38, 0, 0x34]),
        }
        assert!(encoding.decode(&block[..size - 1]).is_err());
        let output = encoding.decode(&block)?;
        assert_eq!(output.len(), width);
        let bytes = output
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(hash(&bytes), expected, "{encoding:?}");
    }
    assert_eq!(Encoding::F16.decode(&[0, 0x38])?, [0.5]);
    assert_eq!(Encoding::Bf16.decode(&[0, 0xbf])?, [-0.5]);
    assert!(Encoding::F16.decode(&[0, 0x7c]).is_err());
    Ok(())
}

#[test]
fn rejects_corrupt_headers_and_cross_row_blocks() -> Result<()> {
    // A synthetic two-row Q4_K file written without the GGUF encoder.
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3_u32.to_le_bytes());
    bytes.extend(1_u64.to_le_bytes());
    bytes.extend(0_u64.to_le_bytes());
    bytes.extend(1_u64.to_le_bytes());
    bytes.push(b'x');
    bytes.extend(2_u32.to_le_bytes());
    bytes.extend(256_u64.to_le_bytes());
    bytes.extend(2_u64.to_le_bytes());
    bytes.extend(12_u32.to_le_bytes());
    bytes.extend(0_u64.to_le_bytes());
    bytes.resize(96 + 2 * 144, 0);
    let gguf = Gguf::decode(bytes.clone())?;
    assert_eq!(gguf.tensors["x"].shape(), [2, 256]);
    assert_eq!(gguf.tensors["x"].row(1)?, vec![0.; 256]);
    for end in 0..bytes.len() {
        assert!(
            Header::parse(&bytes[..end], end).is_err(),
            "accepted {end} bytes"
        );
    }
    for (offset, value) in [
        (8, u64::MAX),
        (16, u64::MAX),
        (24, u64::MAX),
        (37, u64::MAX),
        (57, 1),
    ] {
        let mut corrupt = bytes.clone();
        corrupt[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        assert!(Gguf::decode(corrupt).is_err());
    }
    bytes[53] = 255;
    assert!(
        Gguf::decode(bytes.clone())
            .unwrap_err()
            .to_string()
            .contains("x: unsupported GGML tensor type 255")
    );
    bytes[53] = 12;
    bytes[37..45].copy_from_slice(&128_u64.to_le_bytes());
    bytes[45..53].copy_from_slice(&4_u64.to_le_bytes());
    assert!(Gguf::decode(bytes).is_err());
    Ok(())
}

#[test]
fn q8_export_matches_reference_and_preserves_other_tensors() -> Result<()> {
    let mut matrix = vec![0.; 64];
    matrix[32..38].copy_from_slice(&[127., -127., 0.5, -0.5, 1.5, -1.5]);
    matrix.extend((0_i16..64).map(|i| f32::from(i - 36) / 32.));
    let mut tensors = TensorMap::from([
        (
            "norm".into(),
            TensorView::from_f32(vec![32], &matrix[..32])?,
        ),
        (
            "unaligned".into(),
            TensorView::from_f32(vec![2, 16], &matrix[32..64])?,
        ),
    ]);
    let metadata = Metadata::from([("general.file_type".into(), 0.into())]);
    let dense = Gguf::decode(encode_q8(&metadata, &tensors)?)?;
    assert_eq!(dense.metadata["general.file_type"], 0);
    tensors.insert("matrix".into(), TensorView::from_f32(vec![2, 64], &matrix)?);
    let result = Gguf::decode(encode_q8(&metadata, &tensors)?)?;
    assert_eq!(result.metadata["general.file_type"], 7);
    assert_eq!(result.metadata["general.quantization_version"], 2);
    for name in ["norm", "unaligned"] {
        assert_eq!(result.tensors[name].encoding(), Encoding::F32);
        assert_eq!(result.tensors[name].data(), tensors[name].data());
    }
    let tensor = &result.tensors["matrix"];
    assert_eq!(tensor.encoding(), Encoding::Q8_0);
    // Fixed Python gguf 0.19.0 quantize/dequantize on the same two rows.
    assert_eq!(
        hash(tensor.data()),
        "7bc3d0c3e8bd21ac7da798faafc7003071fc1411936519aced9b58f12010c147"
    );
    let values = tensor.to_f32()?;
    assert_eq!(
        hash(
            &values
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect::<Vec<_>>()
        ),
        "e9d10fc41cb5fcf56a4123f0192df5402ee8d8b08ff0a5c2be8b3e8eeb255324"
    );
    let errors: Vec<_> = values
        .iter()
        .zip(matrix)
        .map(|(a, b)| (a - b).abs())
        .collect();
    assert!(errors[..64].iter().all(|e| *e <= 0.5));
    assert!(errors[64..].iter().all(|e| *e < 0.0044));
    for invalid in [f32::NAN, f32::MAX, f32::MIN_POSITIVE] {
        tensors.insert(
            "matrix".into(),
            TensorView::from_f32(vec![1, 32], &[invalid; 32])?,
        );
        assert!(encode_q8(&metadata, &tensors).is_err());
    }
    Ok(())
}

#[test]
fn policy_quantizes_only_aligned_matrices_and_keeps_legacy_encoders() -> Result<()> {
    let tensors = TensorMap::from([
        ("vector".into(), TensorView::from_f32(vec![32], &[1.; 32])?),
        (
            "short".into(),
            TensorView::from_f32(vec![2, 16], &[2.; 32])?,
        ),
        (
            "cube".into(),
            TensorView::from_f32(vec![1, 1, 32], &[3.; 32])?,
        ),
    ]);
    let metadata = Metadata::from([
        ("general.file_type".into(), json!(7)),
        ("general.quantization_version".into(), json!(2)),
    ]);
    for policy in [Quantization::Q4_0, Quantization::Q8_0] {
        let dense = Gguf::decode(encode_quantized(&metadata, &tensors, policy)?)?;
        assert_eq!(dense.metadata["general.file_type"], 0);
        assert!(!dense.metadata.contains_key("general.quantization_version"));
        for (name, view) in &tensors {
            assert_eq!(policy.encoding(view.shape()), Encoding::F32);
            assert_eq!(dense.tensors[name].data(), view.data());
        }
    }
    let mut tensors = tensors;
    tensors.insert(
        "matrix".into(),
        TensorView::from_f32(vec![1, 32], &[4.; 32])?,
    );
    let metadata = Metadata::new();
    assert_eq!(
        encode_quantized(&metadata, &tensors, Quantization::F32)?,
        encode(&metadata, &tensors)?
    );
    assert_eq!(
        encode_quantized(&metadata, &tensors, Quantization::Q8_0)?,
        encode_q8(&metadata, &tensors)?
    );
    Ok(())
}

#[test]
fn q4_export_matches_reference_with_both_extremum_signs() -> Result<()> {
    // Python gguf 0.19.0 quantize and dequantize, including signed zero,
    // tied peaks, halfway codes and scales that round to binary16.
    let mut matrix = vec![0.; 96];
    matrix[32..38].copy_from_slice(&[8., -8., 0.5, -0.5, 1.5, -1.5]);
    matrix[64..70].copy_from_slice(&[-8., 8., 0.5, -0.5, 1.5, -1.5]);
    matrix.extend((0_i16..64).map(|i| f32::from(i - 36) / 31.));
    matrix.extend((0_i16..32).map(|i| f32::from(i) * 0.00001));
    let tensors = TensorMap::from([
        ("matrix".into(), TensorView::from_f32(vec![3, 64], &matrix)?),
        ("norm".into(), TensorView::from_f32(vec![32], &[2.; 32])?),
    ]);
    let policy = Quantization::Q4_0;
    let file = Gguf::decode(encode_quantized(&Metadata::new(), &tensors, policy)?)?;
    assert_eq!(file.metadata["general.file_type"], 2);
    assert_eq!(file.metadata["general.quantization_version"], 2);
    assert_eq!(file.tensors["norm"].data(), tensors["norm"].data());
    let tensor = &file.tensors["matrix"];
    assert_eq!(tensor.encoding(), Encoding::Q4_0);
    assert_eq!(tensor.encoding(), policy.encoding(tensor.shape()));
    assert_eq!(tensor.data().len(), 6 * 18);
    assert_eq!(
        hash(tensor.data()),
        "10fc7001a3231227891d9808643530e5fab602548aca60a415d2b5ba1980cb78"
    );
    let values = tensor.to_f32()?;
    assert_eq!(
        hash(
            &values
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect::<Vec<_>>()
        ),
        "253fbcf85a02aea5b8ae1b187b5c1fa0b5122824752d5ee1d31c3362e37d0b75"
    );
    for (i, row) in values.chunks_exact(64).enumerate() {
        assert_eq!(tensor.row(i)?, row);
    }
    assert!(tensor.row(3).is_err());
    Ok(())
}

#[test]
fn q4_rejects_invalid_scales_and_partial_blocks() -> Result<()> {
    let mut block = [0; 18];
    block[..2].copy_from_slice(&[0, 0x7c]);
    assert!(Encoding::Q4_0.decode(&block).is_err());
    assert!(Encoding::Q4_0.row_bytes(16).is_err());
    for invalid in [f32::NAN, f32::MAX, f32::MIN_POSITIVE] {
        let view = TensorView::from_f32(vec![1, 32], &[invalid; 32])?;
        let tensors = TensorMap::from([("matrix".into(), view)]);
        assert!(encode_quantized(&Metadata::new(), &tensors, Quantization::Q4_0).is_err());
    }
    Ok(())
}

#[test]
fn mixed_policy_matches_training_and_respects_embedding_override() -> Result<()> {
    use tnsr_core::quantization::fake_quantize;
    let values = (0_i16..64)
        .map(|i| f32::from(i - 28) / 31.)
        .collect::<Vec<_>>();
    let matrix = TensorView::from_f32(vec![2, 32], &values)?;
    let tensors = TensorMap::from([
        ("token.weight".into(), matrix.clone()),
        ("layer.0.out.weight".into(), matrix),
        (
            "layer.0.down.weight".into(),
            TensorView::from_f32(vec![4, 16], &values)?,
        ),
    ]);
    let meta = Metadata::from([("general.file_type".into(), json!(0))]);
    for (matrices, embedding) in [
        (WeightFormat::Q4_0, WeightFormat::Q8_0),
        (WeightFormat::Q8_0, WeightFormat::Q4_0),
        (WeightFormat::F32, WeightFormat::Q8_0),
        (WeightFormat::Q4_0, WeightFormat::F32),
    ] {
        let policy = WeightPolicy {
            matrices,
            embedding,
        };
        let file = Gguf::decode(encode_with_policy(&meta, &tensors, policy)?)?;
        assert_eq!(file.metadata["general.quantization_version"], 2);
        if ![matrices, embedding].contains(&WeightFormat::F32) {
            assert!(!file.metadata.contains_key("general.file_type"));
        }
        for (name, expected) in [
            ("token.weight", embedding),
            ("layer.0.out.weight", matrices),
            ("layer.0.down.weight", WeightFormat::F32),
        ] {
            let t = &file.tensors[name];
            assert_eq!(t.encoding(), Encoding::from(expected));
            assert_eq!(t.to_f32()?, fake_quantize(&values, t.shape()[1], expected)?);
        }
    }
    Ok(())
}
