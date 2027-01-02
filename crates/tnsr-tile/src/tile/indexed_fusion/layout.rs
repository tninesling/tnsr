//! Validate accesses before constructing any address arithmetic. The emission
//! pass can then use unchecked products of sub-extents of validated shapes.
use super::*;
use anyhow::{Context, ensure};

fn extent(shape: &[usize]) -> Result<usize> {
    let count = shape
        .iter()
        .try_fold(1usize, |v, d| v.checked_mul(*d))
        .context("indexed shape overflow")?;
    ensure!(
        count > 0 && i64::try_from(count).is_ok(),
        "invalid indexed extent"
    );
    Ok(count)
}

fn binary_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let mut shape = vec![1; a.len().max(b.len())];
    for input in [a, b] {
        for (d, &n) in shape.iter_mut().rev().zip(input.iter().rev()) {
            ensure!(
                *d == 1 || n == 1 || *d == n,
                "incompatible elementwise dimensions"
            );
            *d = n.max(*d);
        }
    }
    Ok(shape)
}

pub(super) struct Layout {
    pub shapes: Vec<Vec<usize>>,
    pub params: Vec<KernelParam>,
}

impl Layout {
    pub fn validate(program: &Program, dtype: DType) -> Result<Self> {
        // Bound recursion depth of the scalar emitter, even for external callers.
        ensure!(program.ops.len() <= 384, "indexed program too deep");
        let mut shapes = Vec::<Vec<usize>>::new();
        let mut params = Vec::new();
        ensure!(program.output < program.ops.len(), "bad indexed output");
        ensure!(
            matches!(dtype, DType::F32 | DType::BF16),
            "unsupported indexed storage"
        );
        for op in &program.ops {
            let get = |i: usize| shapes.get(i).context("indexed operand must precede use");
            let shape = match op {
                Op::Input(slot) => {
                    let dtype = slot.tensor.dtype;
                    ensure!(
                        matches!(dtype, DType::F32 | DType::BF16),
                        "unsupported input storage"
                    );
                    extent(&slot.source_shape)?;
                    params.push(KernelParam {
                        name: format!("input_{}", slot.value.0),
                        dtype,
                        is_input: true,
                    });
                    slot.tensor.shape.clone()
                }
                Op::RoundBF16(i) | Op::Neg(i) => get(*i)?.clone(),
                Op::Binary(_, a, b) => binary_shape(get(*a)?, get(*b)?)?,
                Op::Permute(i, axes) => {
                    let source = get(*i)?;
                    let mut sorted = axes.clone();
                    sorted.sort_unstable();
                    ensure!(
                        sorted.into_iter().eq(0..source.len()),
                        "invalid indexed permutation"
                    );
                    axes.iter().map(|&axis| source[axis]).collect()
                }
                Op::Reshape(i, shape) => {
                    ensure!(
                        extent(get(*i)?)? == extent(shape)?,
                        "reshape changes element count"
                    );
                    shape.clone()
                }
                Op::Narrow {
                    input,
                    axis,
                    start,
                    len,
                } => {
                    let mut shape = get(*input)?.clone();
                    ensure!(
                        *axis < shape.len()
                            && start.checked_add(*len).is_some_and(|n| n <= shape[*axis]),
                        "indexed slice outside source"
                    );
                    shape[*axis] = *len;
                    shape
                }
                Op::Broadcast { input, axis, len } => {
                    let mut shape = get(*input)?.clone();
                    ensure!(
                        shape.get(*axis) == Some(&1),
                        "indexed broadcast requires singleton"
                    );
                    shape[*axis] = *len;
                    shape
                }
                Op::Concat { inputs, axis } => {
                    let mut shape = get(*inputs.first().context("empty indexed concat")?)?.clone();
                    ensure!(*axis < shape.len(), "invalid indexed concat axis");
                    shape[*axis] = 0;
                    for &i in inputs {
                        let src = get(i)?;
                        ensure!(
                            src.len() == shape.len()
                                && src[..*axis] == shape[..*axis]
                                && src[axis + 1..] == shape[axis + 1..],
                            "indexed concat shape mismatch"
                        );
                        shape[*axis] = shape[*axis]
                            .checked_add(src[*axis])
                            .context("concat overflow")?;
                    }
                    shape
                }
            };
            extent(&shape)?;
            shapes.push(shape);
        }
        // Slots may appear out of topological order.
        let mut order: Vec<_> = program
            .ops
            .iter()
            .filter_map(|op| match op {
                Op::Input(i) => Some(i.value.0),
                _ => None,
            })
            .zip(params)
            .collect();
        order.sort_unstable_by_key(|(i, _)| *i);
        ensure!(
            order.iter().map(|p| p.0).eq(0..order.len()),
            "indexed inputs require dense, distinct slots"
        );
        let mut params: Vec<_> = order.into_iter().map(|p| p.1).collect();
        params.push(KernelParam {
            name: "output".into(),
            dtype,
            is_input: false,
        });
        Ok(Self { shapes, params })
    }

    /// A thread can write several stripes of an output when all boundaries
    /// agree on a small common subdivision. Preserve the original operations
    /// (including any added zero operands) inside each stripe.
    pub fn stripes(&self, ops: &[Op], root: usize) -> Option<(usize, usize)> {
        let mut stack = vec![root];
        let mut seen = vec![false; ops.len()];
        let mut cuts = None;
        while let Some(i) = stack.pop() {
            if seen[i] || self.shapes[i] != self.shapes[root] {
                continue;
            }
            seen[i] = true;
            match &ops[i] {
                Op::Binary(_, a, b) => stack.extend([*a, *b]),
                Op::Neg(x) | Op::RoundBF16(x) => stack.push(*x),
                Op::Concat { axis, inputs } => {
                    let (a, width) = cuts.get_or_insert((*axis, self.shapes[root][*axis]));
                    if a != axis {
                        continue;
                    }
                    for &s in inputs {
                        let mut other = self.shapes[s][*axis];
                        while other != 0 {
                            (*width, other) = (other, *width % other);
                        }
                    }
                }
                _ => {}
            }
        }
        cuts.filter(|&(axis, w)| (2..=4).contains(&(self.shapes[root][axis] / w)))
    }
}
