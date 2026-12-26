//! Paired online BF16 attention. A forward kernel and both gradients share
//! the same head width, causal window and memory transport contract.
pub mod backward;
mod common;
pub mod forward;
mod shape;
pub use shape::{HEAD_WIDTH, ReadLayout, Shape, Transport};
#[cfg(test)]
mod copy_tests;
#[cfg(test)]
mod window_tests;

/// Physical input maps for the paired kernels. One KV head serves each
/// contiguous group of query heads. Outputs (including dKT/dV) stay logical
/// per-query tensors so the original broadcast VJP owns the group reduction.
#[derive(Clone, Copy, Debug)]
pub struct QkvLayout {
    pub query: ReadLayout,
    pub key: ReadLayout,
    pub value: ReadLayout,
    pub group_size: usize,
}

impl From<ReadLayout> for QkvLayout {
    fn from(layout: ReadLayout) -> Self {
        Self {
            query: layout,
            key: layout,
            value: layout,
            group_size: 1,
        }
    }
}

impl QkvLayout {
    fn validate(self, shape: Shape) -> anyhow::Result<()> {
        shape.validate()?;
        anyhow::ensure!(
            self.group_size > 0 && shape.heads.is_multiple_of(self.group_size),
            "invalid KV group size {} for {} query heads",
            self.group_size,
            shape.heads
        );
        Ok(())
    }

    fn specialize(self, name: String) -> String {
        if self.group_size == 1 && self.query == self.key && self.key == self.value {
            name
        } else {
            format!(
                "{name}_g{}_k{:?}_v{:?}",
                self.group_size, self.key, self.value
            )
        }
    }
}
