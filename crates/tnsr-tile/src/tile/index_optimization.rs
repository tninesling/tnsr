//! Share pure index expressions and bind them in the earliest lexical scope that
//! contains all dependencies. No loads, floating-point operations, or barriers
//! move. Wrapping arithmetic is total after divisor/shift validation, so empty
//! loops and predicated edge loads are safe even when bindings move outward.
use std::collections::{BTreeMap, BTreeSet, HashMap};

use anyhow::Result;

use super::{Block, Expr, Stmt, TileIR};

type Scope = Vec<usize>;

fn roots_and_body(stmt: &mut Stmt) -> (Vec<&mut Expr>, Option<&mut Block>) {
    let roots = match stmt {
        Stmt::ForLoop {
            start,
            end,
            carries,
            body,
            ..
        } => {
            let mut roots = vec![start, end];
            for carry in carries {
                roots.extend(carry.initial.index_roots());
            }
            return (roots, Some(body));
        }
        Stmt::If { condition, body } => return (condition.index_roots(), Some(body)),
        Stmt::LoadGlobalF32x4 { group_index, .. } | Stmt::StoreGlobalF32x4 { group_index, .. } => {
            vec![group_index]
        }
        Stmt::LetIndex { value, .. } => vec![value],
        Stmt::LoadIndex { index, .. } => vec![index],
        Stmt::Load {
            row_offset,
            col_offset,
            ..
        }
        | Stmt::Store {
            row_offset,
            col_offset,
            ..
        } => vec![row_offset, col_offset],
        Stmt::LoadGlobalToSharedPredicated {
            element_index,
            row,
            col,
            tile_row,
            tile_col,
            ..
        }
        | Stmt::AsyncCopy {
            element_index,
            row,
            col,
            tile_row,
            tile_col,
            ..
        } => vec![element_index, row, col, tile_row, tile_col],
        Stmt::LoadGlobalPredicated {
            element_index,
            row,
            col,
            ..
        }
        | Stmt::StoreGlobalPredicated {
            element_index,
            row,
            col,
            ..
        } => vec![element_index, row, col],
        Stmt::ConvertLayout {
            coordinates: Some((row, col)),
            ..
        } => vec![row, col],
        Stmt::LoadPacked32 { index, .. }
        | Stmt::StoreFp8x4 { index, .. }
        | Stmt::LoadByte { index, .. }
        | Stmt::LoadBits { index, .. }
        | Stmt::StoreByte { index, .. }
        | Stmt::LoadScalar { index, .. }
        | Stmt::StoreScalar { index, .. } => vec![index],
        Stmt::SetScalar { value, .. } => value.index_roots(),
        Stmt::SelectSharedStage { stage, .. } => vec![stage],
        _ => Vec::new(),
    };
    (roots, None)
}

fn children(expr: &Expr) -> impl Iterator<Item = &Expr> {
    let pair = match expr {
        Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) => [Some(a.as_ref()), Some(b.as_ref())],
        Expr::FloorDiv(a, _) | Expr::Mod(a, _) | Expr::ShiftRight(a, _) | Expr::BitAnd(a, _) => {
            [Some(a.as_ref()), None]
        }
        _ => [None, None],
    };
    pair.into_iter().flatten()
}

// Primitive reads are already normalized. Hoisting them would extend
// register lifetimes without sharing any arithmetic.
fn is_leaf(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Const(_) | Expr::Var(_) | Expr::BlockIdx(_) | Expr::ThreadIdx(_) | Expr::BlockDim(_)
    )
}

fn normalize(block: &mut Block, cache: &mut HashMap<Expr, Expr>) -> Result<()> {
    for stmt in &mut block.stmts {
        let (roots, body) = roots_and_body(stmt);
        for root in roots {
            if is_leaf(root) {
                continue;
            }
            let value = if let Some(value) = cache.get(root) {
                value.clone()
            } else {
                let value = super::index_egraph::normalize_address(root)?;
                cache.insert(root.clone(), value.clone());
                value
            };
            *root = value;
        }
        if let Some(body) = body {
            normalize(body, cache)?;
        }
    }
    Ok(())
}

// A location is the enclosing scope followed by the statement position.
// Borrow the immutable expressions until we have chosen what to hoist.
type Uses<'a> = BTreeMap<&'a Expr, Vec<Scope>>;

fn census<'a>(
    expr: &'a Expr,
    scope: &Scope,
    position: usize,
    usage: &mut Uses<'a>,
    names: &mut BTreeSet<String>,
) {
    if let Expr::Var(name) = expr {
        names.insert(name.clone());
    }
    if is_leaf(expr) {
        return;
    }
    let mut location = Vec::with_capacity(scope.len() + 1);
    location.extend_from_slice(scope);
    location.push(position);
    usage.entry(expr).or_default().push(location);
    for child in children(expr) {
        census(child, scope, position, usage, names);
    }
}

fn collect<'a>(
    block: &'a mut Block,
    scope: &Scope,
    usage: &mut Uses<'a>,
    variables: &mut HashMap<String, Option<Scope>>,
    names: &mut BTreeSet<String>,
) {
    for (index, stmt) in block.stmts.iter_mut().enumerate() {
        // Loaded indices reserve their names but remain opaque to hoisting;
        // dependent expressions stay after the load in their original scope.
        if let Stmt::LetIndex { name, .. } | Stmt::LoadIndex { name, .. } = stmt {
            names.insert(name.clone());
        }
        let loop_var = match stmt {
            Stmt::ForLoop { loop_var, .. } => Some(loop_var.clone()),
            _ => None,
        };
        let (roots, body) = roots_and_body(stmt);
        for root in roots {
            census(root, scope, index, usage, names);
        }
        if let Some(body) = body {
            let mut inner = scope.clone();
            inner.push(index);
            if let Some(name) = loop_var {
                names.insert(name.clone());
                // Repeated/shadowed names are conservatively excluded from hoisting.
                variables
                    .entry(name)
                    .and_modify(|value| *value = None)
                    .or_insert(Some(inner.clone()));
            }
            collect(body, &inner, usage, variables, names);
        }
    }
}

fn dependency_scope(expr: &Expr, variables: &HashMap<String, Option<Scope>>) -> Option<Scope> {
    let mut scope = match expr {
        Expr::Var(name) => variables.get(name)?.clone()?,
        _ => Vec::new(),
    };
    for child in children(expr) {
        let child_scope = dependency_scope(child, variables)?;
        if scope.starts_with(&child_scope) {
        } else if child_scope.starts_with(&scope) {
            scope = child_scope;
        } else {
            return None;
        }
    }
    Some(scope)
}

fn height(expr: &Expr) -> usize {
    1 + children(expr).map(height).max().unwrap_or(0)
}

struct Binding {
    name: String,
    scope: Scope,
    position: usize,
}

fn substitute(expr: &mut Expr, bindings: &BTreeMap<Expr, Binding>) {
    if let Some(binding) = bindings.get(expr) {
        *expr = Expr::Var(binding.name.clone());
        return;
    }
    substitute_children(expr, bindings);
}
fn substitute_children(expr: &mut Expr, bindings: &BTreeMap<Expr, Binding>) {
    match expr {
        Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) => {
            substitute(a, bindings);
            substitute(b, bindings);
        }
        Expr::FloorDiv(a, _) | Expr::Mod(a, _) | Expr::ShiftRight(a, _) | Expr::BitAnd(a, _) => {
            substitute(a, bindings)
        }
        _ => {}
    }
}

fn place(block: &mut Block, scope: &Scope, bindings: &BTreeMap<Expr, Binding>) {
    let mut definitions: Vec<_> = bindings
        .iter()
        .filter(|(_, binding)| binding.scope == *scope)
        .map(|(expr, binding)| (expr, binding, height(expr)))
        .collect();
    // Same-scope children are defined first; parent-scope bindings already dominate.
    definitions.sort_by_key(|(expr, binding, height)| (binding.position, *height, *expr));
    let mut result = Vec::with_capacity(block.stmts.len() + definitions.len());
    let mut definitions = definitions.into_iter().peekable();
    for (index, mut stmt) in std::mem::take(&mut block.stmts).into_iter().enumerate() {
        // Define shared expressions immediately before their first consumer,
        // rather than making epilogue and later staging addresses live across
        // the entire kernel. Dependencies' original uses include their parents,
        // so height order also dominates same-position dependent bindings.
        while definitions
            .peek()
            .is_some_and(|(_, binding, _)| binding.position == index)
        {
            let Some((expr, binding, _)) = definitions.next() else {
                break;
            };
            let mut value = expr.clone();
            substitute_children(&mut value, bindings);
            result.push(Stmt::LetIndex {
                name: binding.name.clone(),
                value,
            });
        }
        let (roots, body) = roots_and_body(&mut stmt);
        for root in roots {
            substitute(root, bindings);
        }
        if let Some(body) = body {
            let mut inner = scope.clone();
            inner.push(index);
            place(body, &inner, bindings);
        }
        result.push(stmt);
    }
    block.stmts = result;
}

impl TileIR {
    pub fn normalize_indices(&mut self) -> Result<()> {
        normalize(&mut self.body, &mut HashMap::new())
    }

    /// Normalize and share integer index expressions before backend lowering.
    pub fn optimize_indices(&mut self) -> Result<()> {
        self.optimize_indices_cached(&mut HashMap::new())
    }

    pub(super) fn optimize_indices_cached(
        &mut self,
        cache: &mut HashMap<Expr, Expr>,
    ) -> Result<()> {
        // Explicitly hoisting every staging address increases register pressure
        // in large synchronous BF16 register tiles. Keep normalized expressions
        // local there, allowing the backend to rematerialize cheap arithmetic.
        fn rematerialize(block: &Block) -> bool {
            block.stmts.iter().any(|stmt| match stmt {
                Stmt::MatMul { schedule, .. } => {
                    schedule.storage_dtype == super::DType::BF16
                        && schedule.warp_fragments != (1, 1)
                        && schedule.pipeline_stages == 1
                }
                Stmt::ForLoop { body, .. } | Stmt::If { body, .. } => rematerialize(body),
                _ => false,
            })
        }
        self.optimize_indices_impl(cache, !rematerialize(&self.body))
    }

    pub fn optimize_indices_with_sharing(&mut self, share: bool) -> Result<()> {
        self.optimize_indices_impl(&mut HashMap::new(), share)
    }

    fn optimize_indices_impl(
        &mut self,
        cache: &mut HashMap<Expr, Expr>,
        share: bool,
    ) -> Result<()> {
        normalize(&mut self.body, cache)?;
        if !share {
            return Ok(());
        }
        let (mut usage, mut variables, mut names) =
            (BTreeMap::new(), HashMap::new(), BTreeSet::new());
        collect(
            &mut self.body,
            &Vec::new(),
            &mut usage,
            &mut variables,
            &mut names,
        );
        let mut bindings = BTreeMap::new();
        let mut serial = 0;
        for (expr, locations) in usage {
            let Some(scope) = dependency_scope(expr, &variables) else {
                continue;
            };
            if !locations
                .iter()
                .all(|loc| loc.len() > scope.len() && loc.starts_with(&scope))
            {
                continue;
            }
            // A single use is worth hoisting only across a scope boundary.
            if locations.len() == 1 && locations[0].len() == scope.len() + 1 {
                continue;
            }
            let name = loop {
                let name = format!("__tnsr_index_{serial}");
                serial += 1;
                if names.insert(name.clone()) {
                    break name;
                }
            };
            let position = locations
                .iter()
                .map(|location| location[scope.len()])
                .min()
                .ok_or_else(|| anyhow::anyhow!("index binding has no consumer"))?;
            bindings.insert(
                expr.clone(),
                Binding {
                    name,
                    scope,
                    position,
                },
            );
        }
        if !bindings.is_empty() {
            place(&mut self.body, &Vec::new(), &bindings);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tile::Dim;
    fn load(expr: Expr) -> Stmt {
        Stmt::Load {
            dest: crate::tile::TileVar(0),
            src_param: "x".into(),
            row_offset: expr,
            col_offset: Expr::Const(0),
        }
    }
    fn ir(stmts: Vec<Stmt>) -> TileIR {
        TileIR {
            kernel_name: "indices".into(),
            params: Vec::new(),
            shared_mem_bytes: 0,
            body: Block { stmts },
        }
    }
    fn evaluate(expr: &Expr, env: &HashMap<String, u64>) -> u64 {
        match expr {
            Expr::Const(v) => *v as u64,
            Expr::Var(name) => env[name],
            Expr::BlockIdx(_) => env.get("block").copied().unwrap_or(7),
            Expr::ThreadIdx(_) => env.get("lane").copied().unwrap_or(1),
            Expr::BlockDim(_) => 16,
            Expr::Add(a, b) => evaluate(a, env).wrapping_add(evaluate(b, env)),
            Expr::Sub(a, b) => evaluate(a, env).wrapping_sub(evaluate(b, env)),
            Expr::Mul(a, b) => evaluate(a, env).wrapping_mul(evaluate(b, env)),
            Expr::FloorDiv(a, d) => evaluate(a, env) / *d as u64,
            Expr::Mod(a, d) => evaluate(a, env) % *d as u64,
            Expr::ShiftRight(a, d) => evaluate(a, env) >> d,
            Expr::BitAnd(a, d) => evaluate(a, env) & d,
        }
    }
    fn execute(block: &Block, env: &mut HashMap<String, u64>, offsets: &mut Vec<u64>) {
        let outer = env.clone();
        for stmt in &block.stmts {
            match stmt {
                Stmt::LetIndex { name, value } => {
                    env.insert(name.clone(), evaluate(value, env));
                }
                Stmt::Load { row_offset, .. } => offsets.push(evaluate(row_offset, env)),
                Stmt::ForLoop {
                    loop_var,
                    start,
                    end,
                    body,
                    ..
                } => {
                    for i in evaluate(start, env)..evaluate(end, env) {
                        env.insert(loop_var.clone(), i);
                        execute(body, env, offsets);
                    }
                }
                _ => {}
            }
        }
        *env = outer;
    }
    #[test]
    fn cached_addresses_keep_kernel_local_bindings_and_validation() -> Result<()> {
        let mut cache = HashMap::new();
        let address = Expr::Mul(Box::new(Expr::BlockIdx(Dim::X)), Box::new(Expr::Const(16)));
        for (reserved, expected) in [
            ("unused", "__tnsr_index_0"),
            ("__tnsr_index_0", "__tnsr_index_1"),
        ] {
            let mut kernel = ir(vec![
                load(address.clone()),
                load(address.clone()),
                load(Expr::Var(reserved.into())),
            ]);
            kernel.optimize_indices_cached(&mut cache)?;
            assert_eq!(cache.len(), 1);
            assert!(
                matches!(&kernel.body.stmts[0], Stmt::LetIndex { name, .. } if name == expected)
            );
            let mut offsets = Vec::new();
            execute(
                &kernel.body,
                &mut HashMap::from([(reserved.into(), 3)]),
                &mut offsets,
            );
            assert_eq!(offsets, [112, 112, 3]);
        }
        let mut invalid = ir(vec![load(Expr::ShiftRight(Box::new(address), 64))]);
        assert!(invalid.optimize_indices_cached(&mut cache).is_err());
        Ok(())
    }

    #[test]
    fn standalone_layout_offsets_match_row_major_addressing() {
        use crate::{TileGraph, graph::TensorGraph, tensor::TensorExpr};

        fn check(expression: TensorExpr<f32>, expected: impl Fn(u64) -> u64) {
            let elements: usize = expression.shape().iter().product();
            let graph: TensorGraph<f32> = expression.into();
            let mut tiles = TileGraph::from_graph(&graph);
            let ir = tiles
                .graph
                .node_weights_mut()
                .find(|ir| matches!(ir.kernel_name.as_str(), "reindex" | "broadcast_axis"))
                .unwrap();
            for optimized in [false, true] {
                if optimized {
                    ir.optimize_indices().unwrap();
                }
                let mut offsets = Vec::new();
                for i in 0..u64::try_from(elements).unwrap() {
                    // Include both sides of each axis boundary on large tensors.
                    if elements > 4096 && !matches!(i % 64, 0 | 1 | 63) {
                        continue;
                    }
                    let mut env =
                        HashMap::from([("block".into(), i / 16), ("lane".into(), i % 16)]);
                    offsets.clear();
                    execute(&ir.body, &mut env, &mut offsets);
                    assert_eq!(offsets, [expected(i)], "i={i}, optimized={optimized}");
                }
            }
        }

        let input = |shape| TensorExpr::<f32>::input("x", shape);
        check(input(vec![1, 1024, 8, 64]).permute(vec![0, 2, 1, 3]), |i| {
            ((i / 64 % 1024) * 8 + i / 65536) * 64 + i % 64
        });
        check(input(vec![2, 3, 5]).permute(vec![2, 0, 1]), |i| {
            i % 6 * 5 + i / 6
        });
        check(input(vec![2, 1, 3, 5]).broadcast_axis(1, 7), |i| {
            i / 105 * 15 + i % 15
        });
        check(input(vec![1, 8, 1, 64]).broadcast_axis(2, 1024), |i| {
            i / 65536 * 64 + i % 64
        });
        check(input(vec![1, 1024, 1]).broadcast_axis(2, 512), |i| i / 512);
        check(input(vec![1, 1]).broadcast_axis(0, 23), |_| 0);
        check(input(vec![1, 3]).broadcast_axis(0, 0), |_| unreachable!());
    }

    #[test]
    fn places_non_power_of_two_division_outside_nested_loops() {
        let batch = Expr::FloorDiv(Box::new(Expr::BlockIdx(Dim::Z)), 3);
        let outer = Expr::Var("outer".into()) * 4_usize;
        let address = batch.clone() + outer.clone() + Expr::Var("inner".into());
        let mut ir = ir(vec![Stmt::ForLoop {
            loop_var: "outer".into(),
            start: Expr::Const(0),
            end: Expr::Const(7),
            carries: Vec::new(),
            body: Block {
                stmts: vec![Stmt::ForLoop {
                    loop_var: "inner".into(),
                    start: Expr::Const(0),
                    end: Expr::Const(3),
                    carries: Vec::new(),
                    body: Block {
                        stmts: vec![load(address)],
                    },
                }],
            },
        }]);
        ir.optimize_indices().unwrap();
        assert!(ir.body.stmts.iter().any(|s| matches!(
            s,
            Stmt::LetIndex {
                value: Expr::FloorDiv(_, 3),
                ..
            }
        )));
        let outer_body = ir
            .body
            .stmts
            .iter()
            .find_map(|s| {
                if let Stmt::ForLoop { body, .. } = s {
                    Some(body)
                } else {
                    None
                }
            })
            .unwrap();
        assert!(outer_body.stmts.iter().any(|s|matches!(s,Stmt::LetIndex{value: Expr::Mul(a,b),..} if **a==Expr::Const(4) && **b==Expr::Var("outer".into()))));
        let mut offsets = Vec::new();
        execute(&ir.body, &mut HashMap::new(), &mut offsets);
        let expected: Vec<_> = (0..7)
            .flat_map(|outer| (0..3).map(move |inner| 7 / 3 + outer * 4 + inner))
            .collect();
        assert_eq!(offsets, expected);
    }
    #[test]
    fn epilogue_indices_are_defined_after_the_contraction_loop() {
        let address = Expr::BlockIdx(Dim::X) * 7_usize + Expr::ThreadIdx(Dim::X);
        let mut ir = ir(vec![
            Stmt::ForLoop {
                loop_var: "k".into(),
                start: Expr::Const(0),
                end: Expr::Const(2),
                carries: Vec::new(),
                body: Block {
                    stmts: vec![load(Expr::Const(0))],
                },
            },
            load(address.clone()),
            load(address),
        ]);
        ir.optimize_indices().unwrap();
        assert!(matches!(ir.body.stmts[0], Stmt::ForLoop { .. }));
        let mut actual = Vec::new();
        execute(&ir.body, &mut HashMap::new(), &mut actual);
        assert_eq!(actual, [0, 0, 50, 50]);
    }

    #[test]
    fn packed_bit_loads_share_the_byte_address() {
        let field = |shift| Stmt::LoadBits {
            dest: crate::tile::TileVar(usize::from(shift)),
            source: "packed".into(),
            index: Expr::ThreadIdx(Dim::X) + Expr::Const(3),
            shift,
            bits: 4,
        };
        let mut ir = ir(vec![field(0), field(4)]);
        ir.optimize_indices().unwrap();
        assert!(matches!(ir.body.stmts.as_slice(), [
            Stmt::LetIndex { name, .. },
            Stmt::LoadBits { index: Expr::Var(low), shift: 0, .. },
            Stmt::LoadBits { index: Expr::Var(high), shift: 4, .. },
        ] if low == name && high == name));
    }

    #[test]
    fn shares_commuted_addresses_without_capturing_unknown_variables() {
        let a = Expr::BlockIdx(Dim::X);
        let b = Expr::ThreadIdx(Dim::X);
        let mut ir = ir(vec![
            load(a.clone() + b.clone()),
            load(b + a),
            load(Expr::Var("external".into()) + Expr::Const(1)),
        ]);
        ir.optimize_indices().unwrap();
        let loads: Vec<_> = ir
            .body
            .stmts
            .iter()
            .filter_map(|s| {
                if let Stmt::Load { row_offset, .. } = s {
                    Some(row_offset)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(loads[0], loads[1]);
        assert!(matches!(loads[0], Expr::Var(_)));
        assert!(matches!(loads[2], Expr::Add(..)));
    }
}
