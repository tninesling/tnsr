use super::Metadata;
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

pub(super) struct Reader<'a>(pub &'a [u8]);

impl<'a> Reader<'a> {
    pub fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let (bytes, rest) = self
            .0
            .split_first_chunk()
            .context("truncated GGUF header")?;
        self.0 = rest;
        Ok(*bytes)
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take()?))
    }

    pub fn size(&mut self) -> Result<usize> {
        Ok(usize::try_from(u64::from_le_bytes(self.take()?))?)
    }

    pub fn string(&mut self) -> Result<&'a str> {
        let n = self.size()?;
        let (bytes, rest) = self
            .0
            .split_at_checked(n)
            .context("truncated GGUF string")?;
        self.0 = rest;
        Ok(std::str::from_utf8(bytes)?)
    }

    pub fn metadata(&mut self) -> Result<Metadata> {
        let count = self.size()?;
        ensure!(count <= self.0.len() / 14, "invalid metadata count");
        let mut metadata = Metadata::new();
        for _ in 0..count {
            let key = self.string()?;
            check_key(key)?;
            let tag = self.u32()?;
            let value = self
                .value(tag, 0)
                .with_context(|| format!("GGUF metadata {key}"))?;
            ensure!(
                metadata.insert(key.into(), value).is_none(),
                "duplicate GGUF key {key}"
            );
        }
        Ok(metadata)
    }

    fn value(&mut self, tag: u32, depth: usize) -> Result<Value> {
        Ok(match tag {
            0 => self.take::<1>()?[0].into(),
            1 => i8::from_le_bytes(self.take()?).into(),
            2 => u16::from_le_bytes(self.take()?).into(),
            3 => i16::from_le_bytes(self.take()?).into(),
            4 => self.u32()?.into(),
            5 => i32::from_le_bytes(self.take()?).into(),
            6 | 12 => {
                let value = if tag == 6 {
                    f64::from(f32::from_le_bytes(self.take()?))
                } else {
                    f64::from_le_bytes(self.take()?)
                };
                ensure!(value.is_finite(), "nonfinite metadata");
                value.into()
            }
            7 => {
                let [v] = self.take()?;
                ensure!(v <= 1, "invalid GGUF boolean");
                (v == 1).into()
            }
            8 => self.string()?.into(),
            9 => {
                let item = self.u32()?;
                let n = self.size()?;
                ensure!(
                    depth < 8 && item <= 12 && n <= self.0.len(),
                    "invalid GGUF array"
                );
                let mut values = Vec::new();
                for _ in 0..n {
                    values.push(self.value(item, depth + 1)?);
                }
                Value::Array(values)
            }
            10 => u64::from_le_bytes(self.take()?).into(),
            11 => i64::from_le_bytes(self.take()?).into(),
            _ => bail!("unknown GGUF metadata type {tag}"),
        })
    }
}

fn check_key(key: &str) -> Result<()> {
    ensure!(
        key.len() <= 65535
            && key.split('.').all(|part| !part.is_empty()
                && part
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')),
        "invalid GGUF metadata key"
    );
    Ok(())
}

pub(super) fn write_string(output: &mut Vec<u8>, text: &str) -> Result<()> {
    output.extend(u64::try_from(text.len())?.to_le_bytes());
    output.extend_from_slice(text.as_bytes());
    Ok(())
}

fn tag(value: &Value) -> Result<u32> {
    Ok(match value {
        Value::Number(v) if v.is_u64() => 4,
        Value::Number(v) if v.is_i64() => 5,
        Value::Number(_) => 6,
        Value::Bool(_) => 7,
        Value::String(_) => 8,
        Value::Array(_) => 9,
        _ => bail!("unsupported GGUF metadata value"),
    })
}

fn write_scalar(output: &mut Vec<u8>, kind: u32, value: &Value) -> Result<()> {
    match kind {
        4 => output.extend(u32::try_from(value.as_u64().context("expected U32")?)?.to_le_bytes()),
        5 => output.extend(i32::try_from(value.as_i64().context("expected I32")?)?.to_le_bytes()),
        6 => {
            let f = value.as_f64().context("expected float")? as f32;
            ensure!(f.is_finite(), "metadata exceeds FP32");
            output.extend(f.to_le_bytes());
        }
        7 => output.push(u8::from(value.as_bool().context("expected bool")?)),
        8 => write_string(output, value.as_str().context("expected string")?)?,
        _ => bail!("unsupported GGUF scalar type {kind}"),
    }
    Ok(())
}

pub(super) fn write_metadata(output: &mut Vec<u8>, metadata: &Metadata) -> Result<()> {
    output.extend(u64::try_from(metadata.len())?.to_le_bytes());
    for (key, value) in metadata {
        check_key(key)?;
        write_string(output, key)?;
        let kind = tag(value)?;
        output.extend(kind.to_le_bytes());
        if let Value::Array(items) = value {
            let item_type = match key.as_str() {
                "tokenizer.ggml.token_type" => 5,
                "tokenizer.ggml.tokens" | "tokenizer.ggml.merges" => 8,
                "tokenizer.ggml.scores" => 6,
                _ => tag(items.first().context("empty untyped GGUF array")?)?,
            };
            output.extend(item_type.to_le_bytes());
            output.extend(u64::try_from(items.len())?.to_le_bytes());
            for item in items {
                write_scalar(output, item_type, item)?;
            }
        } else {
            write_scalar(output, kind, value)?;
        }
    }
    Ok(())
}
