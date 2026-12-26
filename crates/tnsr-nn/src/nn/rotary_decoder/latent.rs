//! Trainable latent KV projection. The final Q, K and V still have the
//! standard [batch, heads, sequence, head_width] attention ABI.
use super::{Result, RotaryDecoderConfig, RotaryEmbedding, Tensor, ValueDType, rms_norm};

pub(super) fn project(
    x: Tensor,
    config: RotaryDecoderConfig,
    rank: usize,
    rope: &RotaryEmbedding,
    precision: ValueDType,
    norm_scale: Tensor,
    linear: &mut impl FnMut(Tensor, &str, usize, usize) -> Result<Tensor>,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (b, s) = (x.shape()[0], x.shape()[1]);
    let (h, d) = (config.heads, config.head_width());
    let attention = h * d;
    let half = d / 2;
    let promote = |x: Tensor| {
        if precision == ValueDType::BF16 {
            x.cast(ValueDType::F32)
        } else {
            x
        }
    };
    let narrow = |x: Tensor| {
        if precision == ValueDType::BF16 {
            x.cast(ValueDType::BF16)
        } else {
            x
        }
    };

    // Pack direct per-head queries, one shared positional key and the
    // compressed content in a single input projection. Only the latter two
    // would need to persist across tokens in a compressed decode cache.
    let packed = linear(x, "mla_down", config.width, attention + half + rank)?;
    let q = promote(
        packed
            .clone()
            .narrow(2, 0, attention)
            .reshape(vec![b, s, h, d])
            .permute(vec![0, 2, 1, 3]),
    );
    let query = Tensor::concat(
        &[
            q.clone().narrow(3, 0, half),
            rope.apply(q.narrow(3, half, half))?,
        ],
        3,
    );
    let shared = promote(packed.clone().narrow(2, attention, half)).reshape(vec![b, 1, s, half]);
    let key_position = rope.apply(shared)?.broadcast(vec![b, h, s, half]);

    // Both content keys and values must pass through the same bottleneck.
    let latent = rms_norm(
        promote(packed.narrow(2, attention + half, rank)),
        norm_scale,
        config.epsilon,
    )?;
    let up = linear(latent, "mla_up", rank, attention + attention / 2)?;
    let key_content = promote(
        up.clone()
            .narrow(2, 0, attention / 2)
            .reshape(vec![b, s, h, half])
            .permute(vec![0, 2, 1, 3]),
    );
    let key = Tensor::concat(&[key_content, key_position], 3);
    let value = up
        .narrow(2, attention / 2, attention)
        .reshape(vec![b, s, h, d])
        .permute(vec![0, 2, 1, 3]);
    Ok((narrow(query), narrow(key), value))
}
