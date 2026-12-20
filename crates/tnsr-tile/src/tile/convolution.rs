//! Bounded schedules for small convolution weight tensors with long reductions.
use crate::tile::Conv2dGeometry;

pub const WEIGHT_GRADIENT_THREADS: u32 = 256;

pub fn weight_gradient_threads(geometry: Conv2dGeometry) -> u32 {
    let weights = geometry
        .output_channels
        .saturating_mul(geometry.input_channels)
        .saturating_mul(geometry.kernel_height)
        .saturating_mul(geometry.kernel_width);
    let reduction = geometry
        .batch
        .saturating_mul(geometry.output_height)
        .saturating_mul(geometry.output_width);
    if weights != 0 && weights <= 4096 && reduction >= 256 {
        WEIGHT_GRADIENT_THREADS
    } else {
        1
    }
}
