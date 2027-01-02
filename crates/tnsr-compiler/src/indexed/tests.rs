use super::*;
use crate::{
    graph::mixed::value_dtypes,
    tensor::{
        TensorExpr,
        ValueDType::{BF16, F32},
    },
    tile::indexed_fusion::lower,
};

#[test]
fn one_partition_keeps_midpoint_rounding_and_shared_subexpressions() {
    let x = TensorExpr::input("x", vec![9, 30]);
    let u = x.clone().narrow(1, 0, 15);
    let v = x.narrow(1, 15, 15);
    let sum = (u.clone() + v.clone()).cast(BF16).cast(F32);
    let y = TensorExpr::concat(&[u * sum.clone(), v - sum], 1).cast(BF16);
    let g: TensorGraph<f32> = y.into();
    let order = g.toposort();
    let regions = plan(&g, &order, &value_dtypes(&g), &HashSet::new());
    assert_eq!(regions.len(), 1);
    let r = &regions[order.last().unwrap()];
    assert_eq!(r.inputs.len(), 1);
    assert_eq!(
        r.program
            .ops
            .iter()
            .filter(|op| matches!(op, Op::RoundBF16(_)))
            .count(),
        1
    );
    let (kernel, threads) = lower(&r.program, r.dtype).unwrap();
    assert_eq!(threads, 135);
    assert_eq!(kernel.params.len(), 2);
}

#[test]
fn fanout_and_previously_claimed_nodes_are_boundaries() {
    let x = TensorExpr::input("x", vec![6, 12]);
    let v = x.clone().narrow(1, 4, 4);
    let y = (x.narrow(1, 0, 4) + v.clone()).cast(BF16);
    let mut g = TensorGraph::<f32>::new();
    g.add_expr(&(y.cast(F32).mean_all() + v.mean_all()), false);
    let root = g
        .toposort()
        .into_iter()
        .find(|&n| matches!(g[n], N::Cast { dtype: BF16, .. }))
        .unwrap();
    let order = g.toposort();
    let shared = order
        .iter()
        .copied()
        .find(|&n| matches!(g[n], N::Narrow { start: 4, .. }))
        .unwrap();
    let d = value_dtypes(&g);
    let regions = plan(&g, &order, &d, &HashSet::new());
    let region = &regions[&root];
    assert!(region.inputs.contains(&shared));
    assert!(!region.members.contains(&shared));
    assert!(plan(&g, &order, &d, &HashSet::from([root])).is_empty());
}

#[test]
fn opaque_or_oversized_regions_keep_the_existing_schedule() {
    let x = TensorExpr::input("x", vec![64, 64]).narrow(1, 2, 32);
    let mut y = x.clone();
    for i in 1..=140 {
        y = y + i as f32
    }
    let g: TensorGraph<f32> = y.cast(BF16).into();
    assert!(plan(&g, &g.toposort(), &value_dtypes(&g), &HashSet::new()).is_empty());
    let g: TensorGraph<f32> = x.exp().cast(BF16).into();
    assert!(plan(&g, &g.toposort(), &value_dtypes(&g), &HashSet::new()).is_empty());
}
