//! Shared graph fixture for CPU and CUDA casting tests.
use crate::{
    graph::{TensorGraph, WithGrad},
    tensor::{Parameter, TensorExpr, ValueDType},
};

pub(crate) fn fanout(shared: bool) -> (TensorGraph<f32, WithGrad>, usize) {
    let master = Parameter::new(vec![1.0078125_f32], vec![1]);
    let id = master.id();
    let x: TensorExpr<f32> = master.into();
    let a = x.clone().cast(ValueDType::BF16);
    let b = if shared {
        a.clone()
    } else {
        x.cast(ValueDType::BF16)
    };
    let a = a.cast(ValueDType::F32) * TensorExpr::constant(vec![1. + 1. / 256.], vec![1]);
    let b = b.cast(ValueDType::F32) * TensorExpr::constant(vec![1. / 256.], vec![1]);
    let mut graph = TensorGraph::new();
    let loss = graph.add_expr(&(a + b), true);
    (graph.with_gradients(loss), id)
}
