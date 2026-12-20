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
