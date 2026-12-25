//! Schedule a row program around its collective reductions.
use crate::tensor::{BinaryOp, ReduceOp, UnaryOp};
use anyhow::{Result, ensure};

/// Input indexing within a logical matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowLayout {
    /// One value per element.
    Matrix,
    /// One value per column shared across rows.
    Column,
    /// One value per row shared across columns.
    Row,
}

/// Operands are earlier indices in the same program. A view that preserves
/// the effective coordinate of its input can be represented by an alias.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RowOp {
    Input { slot: usize, layout: RowLayout },
    Constant(f32),
    Alias(usize),
    Unary(UnaryOp, usize),
    Binary(BinaryOp, usize, usize),
    Reduce(ReduceOp, usize),
}

/// Execute uniform values once per row, then varying values per column,
/// then the optional reduction across all columns. Indices refer to the
/// original program and may be used by later stages.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct RowStage {
    pub uniform: Vec<usize>,
    pub varying: Vec<usize>,
    pub reduction: Option<usize>,
}

/// Schedule only dependencies of the requested outputs. Keep program order
/// within each class and retain a final stage even for a reduction output.
pub fn schedule(ops: &[RowOp], outputs: &[usize]) -> Result<Vec<RowStage>> {
    ensure!(!outputs.is_empty(), "row program requires outputs");
    let mut live = vec![false; ops.len()];
    for &i in outputs {
        ensure!(i < ops.len(), "unknown row output {i}");
        live[i] = true;
    }
    for (i, &op) in ops.iter().enumerate().rev() {
        if !live[i] {
            continue;
        }
        let mut mark = |input: usize| -> Result<()> {
            ensure!(input < i, "row op {i} requires earlier operand {input}");
            live[input] = true;
            Ok(())
        };
        match op {
            RowOp::Input { .. } | RowOp::Constant(_) => {}
            RowOp::Alias(x) | RowOp::Unary(_, x) | RowOp::Reduce(_, x) => mark(x)?,
            RowOp::Binary(_, x, y) => {
                mark(x)?;
                mark(y)?;
            }
        }
    }

    let mut varying = vec![false; ops.len()];
    let mut stages = Vec::new();
    let mut stage = RowStage::default();
    for (i, &op) in ops.iter().enumerate() {
        if !live[i] {
            continue;
        }
        varying[i] = match op {
            RowOp::Input { layout, .. } => layout != RowLayout::Row,
            RowOp::Constant(_) => false,
            RowOp::Alias(x) | RowOp::Unary(_, x) => varying[x],
            RowOp::Binary(_, x, y) => varying[x] || varying[y],
            RowOp::Reduce(kind, _) => {
                ensure!(
                    matches!(kind, ReduceOp::Sum | ReduceOp::Mean),
                    "unsupported row reduction {kind:?}"
                );
                stage.reduction = Some(i);
                stages.push(std::mem::take(&mut stage));
                // A broadcast of this reduction remains uniform across columns.
                continue;
            }
        };
        if varying[i] {
            stage.varying.push(i);
        } else {
            stage.uniform.push(i);
        }
    }
    stages.push(stage);
    Ok(stages)
}

#[cfg(test)]
mod tests {
    use super::RowOp::*;
    use super::*;

    #[test]
    fn row_statistics_stay_uniform_after_broadcast() -> Result<()> {
        let ops = [
            Input {
                slot: 0,
                layout: RowLayout::Matrix,
            },
            Reduce(ReduceOp::Mean, 0),
            Alias(1),
            Binary(BinaryOp::Sub, 0, 2),
            Binary(BinaryOp::Mul, 3, 3),
            Reduce(ReduceOp::Mean, 4),
            Input {
                slot: 1,
                layout: RowLayout::Column,
            },
            Alias(5),
            Constant(1e-5),
            Binary(BinaryOp::Add, 7, 8),
            Unary(UnaryOp::Log, 9),
            Binary(BinaryOp::Mul, 3, 10),
            Binary(BinaryOp::Mul, 11, 6),
        ];
        let stages = schedule(&ops, &[12, 3])?;
        assert_eq!(
            stages,
            [
                RowStage {
                    uniform: vec![],
                    varying: vec![0],
                    reduction: Some(1)
                },
                RowStage {
                    uniform: vec![2],
                    varying: vec![3, 4],
                    reduction: Some(5)
                },
                RowStage {
                    uniform: vec![7, 8, 9, 10],
                    varying: vec![6, 11, 12],
                    reduction: None
                },
            ]
        );
        Ok(())
    }

    #[test]
    fn row_schedule_preserves_distinct_products_and_skips_dead_nodes() -> Result<()> {
        let ops = [
            Input {
                slot: 0,
                layout: RowLayout::Row,
            },
            Input {
                slot: 1,
                layout: RowLayout::Matrix,
            },
            Alias(1),
            Binary(BinaryOp::Mul, 0, 2),
            Binary(BinaryOp::Mul, 0, 2),
            Reduce(ReduceOp::Max, 4),
            Alias(usize::MAX),
            Reduce(ReduceOp::Sum, 3),
        ];
        let stages = schedule(&ops, &[7, 4])?;
        assert_eq!(
            stages,
            [
                RowStage {
                    uniform: vec![0],
                    varying: vec![1, 2, 3, 4],
                    reduction: Some(7)
                },
                RowStage::default(),
            ]
        );
        assert!(schedule(&ops, &[5]).is_err());
        assert!(schedule(&ops, &[6]).is_err());
        Ok(())
    }

    #[test]
    fn row_schedule_rejects_missing_outputs_cycles_and_forward_references() {
        assert!(schedule(&[], &[]).is_err());
        assert!(schedule(&[], &[0]).is_err());
        assert!(schedule(&[Alias(1), Alias(0)], &[1]).is_err());
        assert!(schedule(&[Binary(BinaryOp::Add, 1, 1), Constant(1.0)], &[0]).is_err());
    }
}
