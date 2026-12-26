//! Physical projections and their logical roles in the CPU decoder.
use anyhow::{Result, ensure};
use tnsr_nn::RotaryDecoderConfig;

#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub config: RotaryDecoderConfig,
    pub kv_heads: usize,
    pub tied: bool,
    pub qkv_bias: bool,
}

/// A role has exactly one tensor in each interchange format. Q, K and V
/// share a target name and concatenate along the output dimension in order.
#[derive(Debug)]
pub struct WeightBinding {
    pub hf: String,
    pub gguf: String,
    pub target: String,
    pub shape: Vec<usize>,
    /// GGUF Llama arranges rotary dimensions in adjacent pairs.
    pub rotary_heads: Option<usize>,
}

impl ModelSpec {
    pub fn bindings(self) -> Result<Vec<WeightBinding>> {
        let c = self.config;
        ensure!(
            c.layer_loop.is_none() && c.layers <= 1024,
            "unsupported logical layer order or depth"
        );
        c.parameter_count_with_kv_heads(self.kv_heads)?;
        let w = c.width;
        let q = c.head_width() * c.heads;
        let kv = c.head_width() * self.kv_heads;
        let mut list = Vec::new();
        let mut add = |hf: &str, gguf: &str, target: &str, shape, rotary_heads| {
            list.push(WeightBinding {
                hf: hf.into(),
                gguf: gguf.into(),
                target: target.into(),
                shape,
                rotary_heads,
            })
        };
        add(
            "model.embed_tokens.weight",
            "token_embd.weight",
            "token.weight",
            vec![c.vocab, w],
            None,
        );
        add(
            "model.norm.weight",
            "output_norm.weight",
            "final_norm.weight",
            vec![w],
            None,
        );
        if !self.tied {
            add(
                "lm_head.weight",
                "output.weight",
                "output.weight",
                vec![c.vocab, w],
                None,
            );
        }
        for i in 0..c.layers {
            for (hf, gg, name, shape, heads) in [
                ("input_layernorm", "attn_norm", "attn_norm", vec![w], None),
                (
                    "self_attn.q_proj",
                    "attn_q",
                    "qkv",
                    vec![q, w],
                    Some(c.heads),
                ),
                (
                    "self_attn.k_proj",
                    "attn_k",
                    "qkv",
                    vec![kv, w],
                    Some(self.kv_heads),
                ),
                ("self_attn.v_proj", "attn_v", "qkv", vec![kv, w], None),
                ("self_attn.o_proj", "attn_output", "out", vec![w, q], None),
                (
                    "post_attention_layernorm",
                    "ffn_norm",
                    "ffn_norm",
                    vec![w],
                    None,
                ),
                ("mlp.gate_proj", "ffn_gate", "gate", vec![c.hidden, w], None),
                ("mlp.up_proj", "ffn_up", "up", vec![c.hidden, w], None),
                ("mlp.down_proj", "ffn_down", "down", vec![w, c.hidden], None),
            ] {
                let mut role = |suffix: &str, shape| {
                    add(
                        &format!("model.layers.{i}.{hf}.{suffix}"),
                        &format!("blk.{i}.{gg}.{suffix}"),
                        &format!("layer.{i}.{name}.{suffix}"),
                        shape,
                        heads,
                    )
                };
                if name == "qkv" && self.qkv_bias {
                    role("bias", vec![shape[0]])
                }
                role("weight", shape)
            }
        }
        Ok(list)
    }
}

#[cfg(test)]
#[test]
fn qwen_roles_are_ordered_and_untied() -> Result<()> {
    let spec = ModelSpec {
        config: RotaryDecoderConfig {
            vocab: 17,
            width: 16,
            heads: 4,
            hidden: 24,
            layers: 1,
            ..RotaryDecoderConfig::RUST_126M
        },
        kv_heads: 2,
        tied: false,
        qkv_bias: true,
    };
    let roles = spec.bindings()?;
    assert_eq!(roles.len(), 15);
    let qkv: Vec<_> = roles
        .iter()
        .filter(|r| r.target == "layer.0.qkv.bias")
        .map(|r| (r.gguf.as_str(), r.shape[0]))
        .collect();
    assert_eq!(
        qkv,
        [
            ("blk.0.attn_q.bias", 16),
            ("blk.0.attn_k.bias", 8),
            ("blk.0.attn_v.bias", 8)
        ]
    );
    Ok(())
}
