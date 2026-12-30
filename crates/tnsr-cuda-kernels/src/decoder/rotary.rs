//! One token per active request. Compact rows address stable cache slots via
//! a per-batch prefix map. The host supplies absolute position, (token, lane)
//! pairs, (prefix base, private stride, split bias) triples, then (start, length) pairs for each distinct attention window.
use super::{index, math};
use crate::tensor::{BinaryOp::*, ReduceOp, UnaryOp};
use crate::tile::{
    Block, DType, Dim, Expr, KernelParam, LoopCarry, ScalarBuilder, ScalarExpr as S, ScalarMemory,
    ScalarPredicate, TileIR, TileVar,
    normalized_schedule::{NormalizedScan, ScanOutput, lower_scan},
};
use anyhow::{Result, ensure};

fn global(name: &str) -> ScalarMemory {
    ScalarMemory::Global(name.into())
}
fn row() -> Expr {
    Expr::BlockIdx(Dim::X)
}
fn lane() -> Expr {
    Expr::ThreadIdx(Dim::X)
}
fn div(i: Expr, n: usize) -> Expr {
    Expr::FloorDiv(Box::new(i), n)
}
fn rem(i: Expr, n: usize) -> Expr {
    Expr::Mod(Box::new(i), n)
}
fn kernel(name: &str, inputs: &[&str], outputs: &[&str], b: ScalarBuilder) -> TileIR {
    let params = inputs
        .iter()
        .chain(outputs)
        .map(|&n| KernelParam {
            name: n.into(),
            dtype: if n == "meta" { DType::U32 } else { DType::F32 },
            is_input: inputs.contains(&n),
        })
        .collect();
    TileIR {
        kernel_name: name.into(),
        params,
        body: Block { stmts: b.stmts },
        shared_mem_bytes: 0,
    }
}

/// Shape of the projected queries and their KV cache.
pub struct RotaryStep {
    /// Query heads times features per head.
    pub width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub batch: usize,
    pub capacity: usize,
}

impl RotaryStep {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.heads > 0
                && self.kv_heads > 0
                && self.heads.is_multiple_of(self.kv_heads)
                && self.width.is_multiple_of(self.heads)
                && (self.width / self.heads).is_multiple_of(2)
                && (2..=128).contains(&(self.width / self.heads)),
            "invalid rotary head shape"
        );
        crate::extent(&[self.batch, self.capacity, self.width, 3])?;
        Ok(())
    }

    /// Embedding and normalization operate on the residual stream. Only
    /// the projected queries must split evenly into rotary heads.
    pub fn residual(&self, width: usize) -> Result<ResidualRows> {
        self.validate()?;
        ensure!(
            width >= self.width,
            "attention projection exceeds residual width"
        );
        crate::extent(&[self.batch, width])?;
        Ok(ResidualRows { width })
    }

    pub fn norm(&self, epsilon: f32) -> Result<TileIR> {
        self.residual(self.width)?.norm(epsilon)
    }

    pub fn embedding(&self) -> Result<TileIR> {
        self.residual(self.width)?.embedding()
    }
}

/// Row kernels shared by full-width and projected attention.
pub struct ResidualRows {
    width: usize,
}

impl ResidualRows {
    /// One warp per row. All lanes participate even for partial final tiles.
    pub fn norm(&self, epsilon: f32) -> Result<TileIR> {
        let mut b = ScalarBuilder::default();
        let mut pairs = Vec::new();
        let mut sum = b.value(S::Constant(0.));
        for j in (0..self.width).step_by(32) {
            let col = lane() + index(j);
            let i = row() * self.width + col.clone();
            let x = b.value(S::Constant(0.));
            b.when(
                ScalarPredicate::IndexLt {
                    lhs: col.clone(),
                    rhs: index(self.width),
                },
                |b| {
                    let v = b.load(global("input"), i.clone());
                    b.set(x, v);
                    Ok(())
                },
            )?;
            sum = b.value(math(Add, sum, math(Mul, x, x)));
            pairs.push((col, i, x));
        }
        let total = b.warp_all_reduce(sum, ReduceOp::Sum);
        let mean = math(
            Add,
            math(Div, total, S::Constant(self.width as f32)),
            S::Constant(epsilon),
        );
        let inv = b.value(S::unary(
            UnaryOp::Exp,
            math(Mul, S::unary(UnaryOp::Log, mean), S::Constant(-0.5)),
        ));
        for (col, i, x) in pairs {
            b.when(
                ScalarPredicate::IndexLt {
                    lhs: col.clone(),
                    rhs: index(self.width),
                },
                |b| {
                    let scale = b.load(global("scale"), col);
                    let v = b.value(math(Mul, math(Mul, x, inv), scale));
                    b.store(global("output"), i, v);
                    Ok(())
                },
            )?;
        }
        Ok(kernel("rotary_norm", &["input", "scale"], &["output"], b))
    }

    pub fn embedding(&self) -> Result<TileIR> {
        let mut b = ScalarBuilder::default();
        let token = b.load_index("token", "meta", index(1) + row() * 2usize);
        for j in (0..self.width).step_by(128) {
            let c = lane() + index(j);
            b.when(
                ScalarPredicate::IndexLt {
                    lhs: c.clone(),
                    rhs: index(self.width),
                },
                |b| {
                    let v = b.gather(global("weight"), token.clone(), self.width, c.clone());
                    b.store(global("output"), row() * self.width + c, v);
                    Ok(())
                },
            )?;
        }
        Ok(kernel(
            "rotary_embedding",
            &["meta", "weight"],
            &["output"],
            b,
        ))
    }
}

impl RotaryStep {
    /// One block per query head. The first kv_heads blocks also publish K/V.
    pub fn rotate(&self) -> Result<TileIR> {
        self.rotation(false)
    }

    /// One request with consecutive positions starting at meta[0]. The
    /// launch grid covers only the live rows, including a short final chunk.
    pub fn rotate_chunk(&self) -> Result<TileIR> {
        self.rotation(true)
    }

    fn rotation(&self, chunk: bool) -> Result<TileIR> {
        self.validate()?;
        let mut b = ScalarBuilder::default();
        let d = self.width / self.heads;
        let kv = d * self.kv_heads;
        let r = div(row(), self.heads);
        let h = rem(row(), self.heads);
        let pos = b.load_index("pos", "meta", index(0));
        let (pos, slot) = if chunk {
            (pos + r.clone(), index(0))
        } else {
            (
                pos,
                b.load_index("slot", "meta", index(2) + r.clone() * 2usize),
            )
        };
        let angle = pos.clone() * d + lane() * 2usize;
        let sin = b.load(global("angles"), angle.clone());
        let cos = b.load(global("angles"), angle + index(1));
        let base = r * (self.width + 2 * kv) + h.clone() * d + lane();
        let rotate = |b: &mut ScalarBuilder, src: Expr, name: &str, dst: Expr| {
            let a = b.load(global("packed"), src.clone());
            let z = b.load(global("packed"), src + index(d / 2));
            let x = b.value(math(Sub, math(Mul, a, cos), math(Mul, z, sin)));
            let y = b.value(math(Add, math(Mul, a, sin), math(Mul, z, cos)));
            b.store(global(name), dst.clone(), x);
            b.store(global(name), dst + index(d / 2), y);
        };
        rotate(&mut b, base.clone(), "query", row() * d + lane());
        b.when(
            ScalarPredicate::IndexLt {
                lhs: h.clone(),
                rhs: index(self.kv_heads),
            },
            |b| {
                let dst = (slot * self.capacity + pos) * kv + h * d + lane();
                rotate(b, base.clone() + index(self.width), "keys", dst.clone());
                for offset in [0, d / 2] {
                    let v = b.load(
                        global("packed"),
                        base.clone() + index(self.width + kv + offset),
                    );
                    b.store(global("values"), dst.clone() + index(offset), v);
                }
                Ok(())
            },
        )?;
        Ok(kernel(
            "rotary_write",
            &["meta", "angles", "packed"],
            &["query", "keys", "values"],
            b,
        ))
    }

    pub fn attention(&self, window: usize) -> Result<TileIR> {
        self.scan(Some(window), 1)
    }

    /// Use after rotate_chunk has written the entire chunk on the same
    /// stream. Each query sees only keys through its own absolute position.
    pub fn attention_chunk(&self) -> Result<TileIR> {
        self.scan(None, 1)
    }

    /// One query at meta[0], launching heads * parts blocks. Each block
    /// emits an independently normalized slice plus its log normalizer.
    /// Provide at least one key per part (meta[0] + 1 >= parts).
    /// Merge with MergeScan in [head, part, column] order.
    pub fn attention_partials(&self, parts: usize) -> Result<TileIR> {
        ensure!(
            self.batch == 1 && (2..=32).contains(&parts),
            "invalid rotary partitions"
        );
        self.scan(None, parts)
    }

    fn scan(&self, window: Option<usize>, parts: usize) -> Result<TileIR> {
        self.validate()?;
        let (body, shared_mem_bytes) = lower_scan(
            &Scan {
                step: self,
                window,
                parts,
            },
            crate::extent(&[self.batch, self.width, parts])?,
            self.width / self.heads,
            if parts > 1 {
                ScanOutput::Partial
            } else {
                ScanOutput::Normalized
            },
        )?;
        let mut ir = kernel(
            "rotary_read",
            &["meta", "query", "keys", "values"],
            if parts > 1 {
                &["output_0", "log_normalizer"]
            } else {
                &["output_0"]
            },
            ScalarBuilder::default(),
        );
        ir.body = body;
        ir.shared_mem_bytes = shared_mem_bytes;
        Ok(ir)
    }
}

pub fn swiglu(hidden: usize) -> Result<TileIR> {
    crate::extent(&[hidden, 2])?;
    let mut b = ScalarBuilder::default();
    let i = Expr::Mul(Box::new(row()), Box::new(Expr::BlockDim(Dim::X))) + lane();
    let col = rem(i.clone(), hidden);
    let base = div(i.clone(), hidden) * (2 * hidden) + col;
    let x = b.load(global("pair"), base.clone());
    let up = b.load(global("pair"), base + index(hidden));
    let denom = math(
        Add,
        S::Constant(1.),
        S::unary(UnaryOp::Exp, S::unary(UnaryOp::Neg, x)),
    );
    let y = b.value(math(Mul, math(Div, x, denom), up));
    b.store(global("output"), i, y);
    Ok(kernel("rotary_swiglu", &["pair"], &["output"], b))
}

struct Scan<'a> {
    step: &'a RotaryStep,
    window: Option<usize>,
    parts: usize,
}

impl Scan<'_> {
    // Adjacent boundaries floor(length * part / parts) cover each
    // absolute position exactly once, including non-divisible lengths.
    fn boundary(&self, part: Expr) -> Expr {
        let length = Expr::Var("pos".into()) + index(1);
        div(Expr::Mul(Box::new(length), Box::new(part)), self.parts)
    }

    fn query(&self, fiber: Expr) -> Expr {
        if self.parts == 1 {
            fiber
        } else {
            div(fiber, self.parts)
        }
    }

    fn address(&self, fiber: Expr, key: Expr) -> Expr {
        let s = self.step;
        let d = s.width / s.heads;
        let key = if self.parts == 1 {
            key
        } else {
            self.boundary(rem(fiber.clone(), self.parts)) + key
        };
        let head = div(rem(self.query(fiber), s.heads), s.heads / s.kv_heads);
        if self.window.is_none() {
            return key * (s.kv_heads * d) + head * d;
        }
        // For 0 <= position < capacity, floor((position + capacity -
        // prompt_len) / capacity) switches from 0 to 1 at the first private token.
        let position = Expr::Var("start".into()) + key;
        let private = div(position.clone() + Expr::Var("bias".into()), s.capacity);
        let slot = Expr::Var("base".into())
            + position
            + Expr::Mul(Box::new(private), Box::new(Expr::Var("stride".into())));
        slot * (s.kv_heads * d) + head * d
    }
}

impl NormalizedScan for Scan<'_> {
    fn keys(&self, b: &mut ScalarBuilder, fiber: &Expr) -> Result<Expr> {
        let Some(window) = self.window else {
            let base = b.load_index("pos", "meta", index(0));
            if self.parts > 1 {
                let p = rem(fiber.clone(), self.parts);
                return Ok(Expr::Sub(
                    Box::new(self.boundary(p.clone() + index(1))),
                    Box::new(self.boundary(p)),
                ));
            }
            return Ok(base + div(fiber.clone(), self.step.heads) + index(1));
        };
        let row = index(1 + 2 * self.step.batch) + div(fiber.clone(), self.step.heads) * 3usize;
        b.load_index("base", "meta", row.clone());
        b.load_index("stride", "meta", row.clone() + index(1));
        b.load_index("bias", "meta", row + index(2));
        let offset = 1 + 5 * self.step.batch + 2 * window;
        b.load_index("start", "meta", index(offset));
        Ok(b.load_index("count", "meta", index(offset + 1)))
    }
    fn score(&self, b: &mut ScalarBuilder, fiber: Expr, key: Expr) -> Result<TileVar> {
        let d = self.step.width / self.step.heads;
        let base = self.address(fiber.clone(), key);
        let sum = b.var();
        let name = b.loop_name("dot");
        // Expose independent loads without changing the FP32 sum order.
        let unroll = if self.window.is_none() && d == 128 {
            8
        } else {
            1
        };
        let query = self.query(fiber) * d;
        b.fold(
            name,
            index(d / unroll),
            vec![LoopCarry {
                var: sum,
                initial: S::Constant(0.),
            }],
            |b, i| {
                for j in 0..unroll {
                    let col = if unroll == 1 {
                        i.clone()
                    } else {
                        i.clone() * unroll + index(j)
                    };
                    let q = b.load(global("query"), query.clone() + col.clone());
                    let k = b.load(global("keys"), base.clone() + col);
                    b.set(sum, math(Add, sum, math(Mul, q, k)));
                }
                Ok(())
            },
        )?;
        Ok(b.value(math(Mul, sum, S::Constant((d as f32).sqrt().recip()))))
    }
    fn accumulate(
        &self,
        b: &mut ScalarBuilder,
        output: Expr,
        key: Expr,
        p: TileVar,
        sum: TileVar,
    ) -> Result<()> {
        let d = self.step.width / self.step.heads;
        let base = self.address(div(output.clone(), d), key);
        let value = b.load(global("values"), base + rem(output, d));
        b.set(sum, math(Add, sum, math(Mul, p, value)));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_rows_are_independent_of_rotary_head_partitioning() -> Result<()> {
        let step = RotaryStep {
            width: 256,
            heads: 4,
            kv_heads: 2,
            batch: 2,
            capacity: 16_384,
        };
        // 1024 / 4 exceeds the kernel's head limit, and 513 / 4 is
        // fractional. Both use valid 64-feature projected heads.
        for width in [1024, 513] {
            let rows = step.residual(width)?;
            assert_eq!(rows.width, width);
            for mut ir in [
                rows.embedding()?,
                rows.norm(1e-5)?,
                step.rotate()?,
                step.attention(0)?,
            ] {
                ir.validate_layouts()?;
                ir.optimize_indices()?;
                ir.validate_layouts()?;
            }
        }
        assert!(step.residual(255).is_err());
        assert!(step.residual(usize::MAX).is_err());
        assert!(RotaryStep { width: 257, ..step }.residual(1024).is_err());
        Ok(())
    }

    #[test]
    fn partitioned_attention_requires_one_query_and_bounded_parts() -> Result<()> {
        let mut spec = RotaryStep {
            width: 3584,
            heads: 28,
            kv_heads: 4,
            batch: 1,
            capacity: 8192,
        };
        for parts in [0, 1, 33, usize::MAX] {
            assert!(spec.attention_partials(parts).is_err());
        }
        for parts in [2, 16, 32] {
            let mut ir = spec.attention_partials(parts)?;
            ir.validate_layouts()?;
            ir.optimize_indices()?;
            ir.validate_layouts()?;
        }
        spec.batch = 2;
        assert!(spec.attention_partials(16).is_err());
        Ok(())
    }

    #[test]
    fn decoder_layouts_survive_index_optimization() -> Result<()> {
        for (width, heads, kv_heads, hidden) in [(24, 4, 1, 45), (768, 12, 12, 2048)] {
            let spec = RotaryStep {
                width,
                heads,
                kv_heads,
                batch: 64,
                capacity: 512,
            };
            for mut ir in [
                spec.embedding()?,
                spec.norm(1e-5)?,
                spec.rotate()?,
                spec.rotate_chunk()?,
                spec.attention_chunk()?,
                spec.attention(1)?,
                swiglu(hidden)?,
            ] {
                ir.validate_layouts()?;
                ir.optimize_indices()?;
                ir.validate_layouts()?;
            }
        }
        Ok(())
    }
}
