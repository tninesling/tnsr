//! Candidate graph partitions, independent of instruction selection.
use super::*;
pub(super) fn is_pointwise<D: crate::tile::TileDType>(node: &TensorGraphNode<D>) -> bool {
    matches!(
        node,
        TensorGraphNode::Unary { .. }
            | TensorGraphNode::Binary { .. }
            | TensorGraphNode::Gt { .. }
            | TensorGraphNode::Mask { .. }
    )
}

pub(super) fn form_reduction_regions<D: crate::tile::TileDType, G>(
    graph: &TensorGraph<D, G>,
    order: &[NodeIndex],
    reduction_mode: ReductionMode,
    target: &dyn crate::PlanningTarget,
) -> Result<(Vec<ReductionRegion>, HashSet<NodeIndex>)> {
    let positions: HashMap<_, _> = order
        .iter()
        .enumerate()
        .map(|(position, &node)| (node, position))
        .collect();
    let mut regions = Vec::new();
    let mut claimed = HashSet::new();
    for &anchor in order.iter().rev() {
        let output_shape = match &graph[anchor] {
            TensorGraphNode::ReduceAxis { shape, .. } if !claimed.contains(&anchor) => shape,
            _ => continue,
        };
        let anchor_inputs = graph.inputs(anchor);
        if anchor_inputs.len() != 1 {
            continue;
        }
        let input_shape = graph[anchor_inputs[0]].shape();

        let mut producer_set = HashSet::new();
        let mut producer_stack = vec![anchor_inputs[0]];
        while let Some(node) = producer_stack.pop() {
            if claimed.contains(&node)
                || !is_pointwise(&graph[node])
                || graph[node].shape() != input_shape
                || !producer_set.insert(node)
            {
                continue;
            }
            producer_stack.extend(graph.inputs(node));
        }
        let mut producer_members: Vec<_> = producer_set.iter().copied().collect();
        producer_members.sort_by_key(|node| positions[node]);
        let producer_escapes = producer_set.iter().any(|&member| {
            graph
                .graph
                .neighbors_directed(member, Direction::Outgoing)
                .any(|consumer| consumer != anchor && !producer_set.contains(&consumer))
        });

        let mut epilogue_set = HashSet::new();
        let mut epilogue_stack: Vec<_> = graph
            .graph
            .neighbors_directed(anchor, Direction::Outgoing)
            .collect();
        while let Some(node) = epilogue_stack.pop() {
            if claimed.contains(&node)
                || !is_pointwise(&graph[node])
                || graph[node].shape() != output_shape
                || !epilogue_set.insert(node)
            {
                continue;
            }
            epilogue_stack.extend(graph.graph.neighbors_directed(node, Direction::Outgoing));
        }
        if producer_escapes {
            epilogue_set.clear();
        }
        let mut epilogue_members: Vec<_> = epilogue_set.iter().copied().collect();
        epilogue_members.sort_by_key(|node| positions[node]);

        let mut broadcast_members = Vec::new();
        let mut full_epilogue_set = HashSet::new();
        if reduction_mode != ReductionMode::Strict
            || input_shape
                .get(match &graph[anchor] {
                    TensorGraphNode::ReduceAxis { axis, .. } => *axis,
                    _ => unreachable!(),
                })
                .is_some_and(|&extent| extent <= MAX_SERIAL_FULL_EPILOGUE_AXIS)
        {
            for &reduced_source in std::iter::once(&anchor).chain(epilogue_members.iter()) {
                for consumer in graph
                    .graph
                    .neighbors_directed(reduced_source, Direction::Outgoing)
                {
                    if matches!(graph[consumer], TensorGraphNode::BroadcastAxis { axis, ref shape } if axis < shape.len() && shape == input_shape)
                    {
                        broadcast_members.push(consumer);
                    }
                }
            }
        }
        broadcast_members.sort_by_key(|node| positions[node]);
        broadcast_members.dedup();
        if !broadcast_members.is_empty() {
            let mut stack: Vec<_> = broadcast_members
                .iter()
                .flat_map(|&bridge| graph.graph.neighbors_directed(bridge, Direction::Outgoing))
                .collect();
            while let Some(node) = stack.pop() {
                if claimed.contains(&node)
                    || !is_pointwise(&graph[node])
                    || graph[node].shape() != input_shape
                    || !full_epilogue_set.insert(node)
                {
                    continue;
                }
                stack.extend(graph.graph.neighbors_directed(node, Direction::Outgoing));
            }
        }
        let mut full_epilogue_members: Vec<_> = full_epilogue_set.iter().copied().collect();
        full_epilogue_members.sort_by_key(|node| positions[node]);
        if reduction_mode != ReductionMode::Strict
            && full_epilogue_members.len() > MAX_COOPERATIVE_FULL_EPILOGUE_OPS
        {
            broadcast_members.clear();
            full_epilogue_members.clear();
        }
        // Broadcast bridges are written only by the full-domain epilogue.
        // Without one, export the reduced value and leave the bridge virtual.
        if full_epilogue_members.is_empty() {
            broadcast_members.clear();
        }
        if producer_members.is_empty()
            && epilogue_members.is_empty()
            && full_epilogue_members.is_empty()
            && reduction_mode == ReductionMode::Strict
        {
            continue;
        }
        // Fusion complexity must not silently change a cooperative reduction
        // into the legacy serial kernel. Keep an anchor-only region when its
        // surrounding pointwise work must execute separately.
        if producer_members.len() + epilogue_members.len() + full_epilogue_members.len()
            > MAX_POINTWISE_REGION_OPS
        {
            if reduction_mode == ReductionMode::Strict {
                continue;
            }
            producer_members.clear();
            epilogue_members.clear();
            broadcast_members.clear();
            full_epilogue_members.clear();
        }

        let member_set: HashSet<_> = producer_members
            .iter()
            .chain(std::iter::once(&anchor))
            .chain(&epilogue_members)
            .chain(&broadcast_members)
            .chain(&full_epilogue_members)
            .copied()
            .collect();
        let mut outputs: Vec<_> = member_set
            .iter()
            .filter(|&&member| {
                let mut consumers = graph.graph.neighbors_directed(member, Direction::Outgoing);
                match consumers.next() {
                    None => true,
                    Some(first) => {
                        !member_set.contains(&first)
                            || consumers.any(|consumer| !member_set.contains(&consumer))
                    }
                }
            })
            .copied()
            .collect();
        outputs.sort_by_key(|node| positions[node]);
        let mut region = ReductionRegion::from_graph(
            graph,
            producer_members,
            anchor,
            epilogue_members,
            broadcast_members,
            full_epilogue_members,
            outputs,
        )?;
        if reduction_mode != ReductionMode::Strict {
            let reduction_extent = region.input_shape[region.axis];
            // A fusion decision must not change floating-point association.
            // Select the tree only from the reduction extent; both cooperative
            // schedules support full-domain epilogues, including tail elements.
            region.schedule = target.reduction_schedule(reduction_extent);
        }
        claimed.extend(region.members.iter().copied());
        regions.push(region);
    }
    regions.sort_by_key(|region| positions[&region.members[0]]);
    Ok((regions, claimed))
}

pub(super) fn form_matmul_regions<D: crate::tile::TileDType, G>(
    graph: &TensorGraph<D, G>,
    order: &[NodeIndex],
    already_claimed: &HashSet<NodeIndex>,
    max_batch: usize,
) -> Result<(Vec<MatMulRegion>, HashSet<NodeIndex>)> {
    let positions: HashMap<_, _> = order
        .iter()
        .enumerate()
        .map(|(position, &node)| (node, position))
        .collect();
    let mut regions = Vec::new();
    let mut claimed = already_claimed.clone();

    for &anchor in order {
        let output_shape = match &graph[anchor] {
            TensorGraphNode::MatMul { shape }
                if !claimed.contains(&anchor)
                    && shape.len() >= 2
                    && shape.iter().all(|&x| x > 0) =>
            {
                shape
            }
            _ => continue,
        };
        // Batches beyond this target’s dispatch limit retain the existing
        // per-matrix path instead of constructing an unlaunchable fused kernel.
        let batch_count = output_shape[..output_shape.len() - 2]
            .iter()
            .try_fold(1usize, |count, &extent| count.checked_mul(extent));
        if batch_count.is_none_or(|count| count > max_batch) {
            continue;
        }
        let anchor_inputs = graph.inputs(anchor);
        if anchor_inputs.len() != 2
            || graph[anchor_inputs[0]].shape().len() < 2
            || graph[anchor_inputs[1]].shape().len() < 2
            || graph[anchor_inputs[0]].shape().last() == Some(&0)
        {
            continue;
        }

        let mut epilogue_set = HashSet::new();
        let mut stack: Vec<_> = graph
            .graph
            .neighbors_directed(anchor, Direction::Outgoing)
            .collect();
        while let Some(node) = stack.pop() {
            if claimed.contains(&node)
                || !is_pointwise(&graph[node])
                || graph[node].shape() != output_shape
                || !epilogue_set.insert(node)
            {
                continue;
            }
            stack.extend(graph.graph.neighbors_directed(node, Direction::Outgoing));
        }
        // Batched dispatch is useful even when no pointwise epilogue can fuse.
        if epilogue_set.len() > MAX_MATMUL_EPILOGUE_OPS {
            continue;
        }
        let mut epilogue_members: Vec<_> = epilogue_set.iter().copied().collect();
        epilogue_members.sort_by_key(|node| positions[node]);
        let member_set: HashSet<_> = std::iter::once(anchor)
            .chain(epilogue_members.iter().copied())
            .collect();
        let mut outputs: Vec<_> = member_set
            .iter()
            .filter(|&&member| {
                let mut consumers = graph.graph.neighbors_directed(member, Direction::Outgoing);
                match consumers.next() {
                    None => true,
                    Some(first) => {
                        !member_set.contains(&first)
                            || consumers.any(|consumer| !member_set.contains(&consumer))
                    }
                }
            })
            .copied()
            .collect();
        outputs.sort_by_key(|node| positions[node]);
        let region = MatMulRegion::from_graph(graph, anchor, epilogue_members, outputs)?;
        claimed.extend(region.members.iter().copied());
        regions.push(region);
    }

    let newly_claimed = claimed
        .difference(already_claimed)
        .copied()
        .collect::<HashSet<_>>();
    Ok((regions, newly_claimed))
}

pub(super) fn form_pointwise_regions<D: crate::tile::TileDType, G>(
    graph: &TensorGraph<D, G>,
    order: &[NodeIndex],
    claimed: &HashSet<NodeIndex>,
) -> Result<Vec<FusionRegion>> {
    let mut eligible = HashSet::new();
    for &node in order {
        if !claimed.contains(&node)
            && is_pointwise(&graph[node])
            && graph
                .inputs(node)
                .iter()
                .all(|&input| graph[input].shape() == graph[node].shape())
        {
            eligible.insert(node);
        }
    }
    let mut union = UnionFind::new(graph.graph.node_count());
    for edge in graph.graph.edge_references() {
        let source = edge.source();
        let target = edge.target();
        if eligible.contains(&source)
            && eligible.contains(&target)
            && graph[source].shape() == graph[target].shape()
        {
            union.union(source.index(), target.index());
        }
    }
    let mut components: HashMap<usize, Vec<NodeIndex>> = HashMap::new();
    for &node in order {
        if eligible.contains(&node) {
            components
                .entry(union.find(node.index()))
                .or_default()
                .push(node);
        }
    }
    let mut regions = Vec::new();
    for component in components
        .into_values()
        .filter(|members| members.len() >= 2)
    {
        for members in component.chunks(MAX_POINTWISE_REGION_OPS) {
            if members.len() < 2 {
                continue;
            }
            let members = members.to_vec();
            let member_set: HashSet<_> = members.iter().copied().collect();
            let outputs = members
                .iter()
                .filter(|&&member| {
                    let mut consumers = graph.graph.neighbors_directed(member, Direction::Outgoing);
                    match consumers.next() {
                        None => true,
                        Some(first) => {
                            !member_set.contains(&first)
                                || consumers.any(|consumer| !member_set.contains(&consumer))
                        }
                    }
                })
                .copied()
                .collect();
            regions.push(FusionRegion::from_graph(graph, members, outputs)?);
        }
    }
    regions.sort_by_key(|region| {
        order
            .iter()
            .position(|node| node == &region.members[0])
            .unwrap_or(usize::MAX)
    });
    Ok(regions)
}
