//! Model activations expressed using the differentiable tensor primitives.
use crate::tensor::TensorExpr;

/// Numerically stable f32 sigmoid, including large finite inputs.
pub fn sigmoid(x: impl Into<TensorExpr<f32>>) -> TensorExpr<f32> {
    let x = x.into();
    let negative = (-x.clone()).gt(0.0);
    let nonnegative = TensorExpr::from(1.0) - negative.clone();
    let magnitude = x * (TensorExpr::from(1.0) - negative.clone() * 2.0);
    let z = (-magnitude).exp();
    let denominator = z.clone() + 1.0;
    (TensorExpr::from(1.0) / denominator.clone()).mask(nonnegative)
        + (z / denominator).mask(negative)
}

/// SiLU (the gate used by SwiGLU): `x * sigmoid(x)`.
pub fn silu(x: impl Into<TensorExpr<f32>>) -> TensorExpr<f32> {
    let x = x.into();
    x.clone() * sigmoid(x)
}

/// Layer normalization over one axis with a learned scale and bias.
pub fn layer_norm(
    x: impl Into<TensorExpr<f32>>,
    axis: usize,
    weight: impl Into<TensorExpr<f32>>,
    bias: impl Into<TensorExpr<f32>>,
    epsilon: f32,
) -> TensorExpr<f32> {
    assert!(
        epsilon > 0.0 && epsilon.is_finite(),
        "layer_norm epsilon must be finite and positive"
    );

    let x = x.into();
    let shape = x.shape().clone();
    assert!(
        axis < shape.len(),
        "layer_norm axis {axis} out of bounds for shape {shape:?}"
    );

    let axis_size = shape[axis];
    assert!(axis_size > 0, "layer_norm axis must be non-empty");
    let weight = weight.into();
    let bias = bias.into();
    assert_eq!(
        weight.shape(),
        &vec![axis_size],
        "layer_norm weight must have shape [{axis_size}]"
    );
    assert_eq!(
        bias.shape(),
        &vec![axis_size],
        "layer_norm bias must have shape [{axis_size}]"
    );

    let mean = x.clone().reduce_mean(axis).broadcast(shape.clone());
    let centered = x - mean;
    let variance = (centered.clone() * centered.clone())
        .reduce_mean(axis)
        .broadcast(shape.clone());
    let inv_std = ((variance + epsilon).log() * -0.5).exp();

    let mut parameter_shape = vec![1; shape.len()];
    parameter_shape[axis] = axis_size;
    let weight = weight
        .reshape(parameter_shape.clone())
        .broadcast(shape.clone());
    let bias = bias.reshape(parameter_shape).broadcast(shape);
    centered * inv_std * weight + bias
}
