//! Tile IR for gradient accumulation, Adam and AdamW.
pub mod muon;
pub mod quantized;
use crate::linear::{layout, linear, load, load_at, reg, store, store_at};
use crate::tile::{
    Block, DType, Dim, Expr, RegionInput, RegionValue, ScalarExpr, ScalarMemory, ScalarPredicate,
    Stmt, TileIR, TileIRBuilder, TileVar,
};
use anyhow::{Result, ensure};
pub fn accumulate_view(
    view: &crate::tile::VirtualTensor,
    source_shape: &[usize],
    len: usize,
    overwrite: bool,
) -> Result<TileIR> {
    let mut b = TileIRBuilder::new();
    ensure!(
        crate::extent(&view.shape)? == len,
        "gradient extent mismatch"
    );
    b.start_kernel("resident_accumulate");
    b.add_param("gradient", view.dtype, true);
    b.add_param("accumulated", DType::F32, false);
    b.bounds_check(len);
    let descriptor = RegionInput {
        node: view.source,
        value: RegionValue(0),
        tensor: view.clone(),
        source_shape: source_shape.to_vec(),
    };
    let index = crate::tile::region::input_element_index(&descriptor, &view.shape, &linear())?;
    let incoming = load_at(&mut b, "gradient", index, linear(), len);
    let old = if overwrite {
        let zero = reg(&mut b);
        b.zero(zero);
        zero
    } else {
        load(&mut b, "accumulated", linear(), len)
    };
    let result = reg(&mut b);
    b.add(result, old, incoming);
    store(&mut b, "accumulated", result, len);
    Ok(b.finish())
}

/// Health storage follows logical groups, independent of whether the launch
/// uses a 256-thread batch block or a 1024-thread standalone block.
pub const HEALTH_GROUP_SIZE: usize = 256;

struct HealthScratch {
    shared: TileVar,
    warp_sum: TileVar,
    group_value: TileVar,
    group_sum: TileVar,
}
impl HealthScratch {
    fn new(b: &mut TileIRBuilder) -> Self {
        Self {
            // Maximum of 32 warps in the existing standalone 1024-thread block.
            // Allocate outside batched conditionals: child builders do not own
            // the enclosing kernel's static shared-memory accounting.
            shared: b.alloc_shared(DType::F32, 1, 32),
            warp_sum: reg(b),
            group_value: reg(b),
            group_sum: reg(b),
        }
    }
    fn statements(
        &self,
        per_thread: TileVar,
        offset: usize,
        groups: usize,
        total: usize,
    ) -> Result<Vec<Stmt>> {
        let lane = Expr::BitAnd(Box::new(Expr::ThreadIdx(Dim::X)), 31);
        let warp = Expr::ShiftRight(Box::new(Expr::ThreadIdx(Dim::X)), 5);
        let local_group = Expr::ShiftRight(Box::new(Expr::ThreadIdx(Dim::X)), 8);
        let global_group = Expr::ShiftRight(Box::new(linear()), 8);
        let destination = global_group.clone() + Expr::Const(i64::try_from(offset)?);
        let store = Stmt::StoreGlobalPredicated {
            dest_param: "health".into(),
            src: self.group_sum,
            element_index: destination.clone(),
            row: Expr::Const(0),
            col: destination,
            layout: layout(total),
        };
        Ok(vec![
            Stmt::WarpReduce {
                dest: self.warp_sum,
                src: per_thread,
                op: crate::tensor::ReduceOp::Sum,
                broadcast: false,
            },
            when(
                lane.clone(),
                Expr::Const(1),
                vec![Stmt::StoreScalar {
                    target: ScalarMemory::Shared(self.shared),
                    index: warp,
                    value: self.warp_sum,
                }],
            ),
            Stmt::Barrier,
            // All 32 lanes of the first warp in EACH 256-thread group take this
            // branch. The other seven warps skip the second full-warp reduction.
            when(
                Expr::BitAnd(Box::new(Expr::ThreadIdx(Dim::X)), 255),
                Expr::Const(32),
                vec![
                    Stmt::SetScalar {
                        dest: self.group_value,
                        value: ScalarExpr::Constant(0.0),
                    },
                    when(
                        lane.clone(),
                        Expr::Const(8),
                        vec![Stmt::LoadScalar {
                            dest: self.group_value,
                            source: ScalarMemory::Shared(self.shared),
                            index: local_group * 8usize + lane.clone(),
                        }],
                    ),
                    Stmt::WarpReduce {
                        dest: self.group_sum,
                        src: self.group_value,
                        op: crate::tensor::ReduceOp::Sum,
                        broadcast: false,
                    },
                    when(
                        lane,
                        Expr::Const(1),
                        vec![
                            // A batched grid has max(member lengths) blocks. Do NOT
                            // write a short member's excess CTAs into the next member.
                            when(
                                global_group,
                                Expr::Const(i64::try_from(groups)?),
                                vec![store],
                            ),
                        ],
                    ),
                ],
            ),
        ])
    }
}
fn when(lhs: Expr, rhs: Expr, stmts: Vec<Stmt>) -> Stmt {
    Stmt::If {
        condition: ScalarPredicate::IndexLt { lhs, rhs },
        body: Block { stmts },
    }
}

pub fn adam(len: usize) -> Result<TileIR> {
    adam_with_decay(len, false)
}

/// All lanes, including inactive tail lanes, participate in the reduction.
fn reduce(
    mut b: TileIRBuilder,
    len: usize,
    body: impl FnOnce(&mut TileIRBuilder, TileVar),
) -> Result<TileIR> {
    crate::extent(&[len])?;
    b.add_param("health", DType::F32, false);
    let scratch = HealthScratch::new(&mut b);
    let value = reg(&mut b);
    b.zero(value);
    b.if_then(
        ScalarPredicate::IndexLt {
            lhs: linear(),
            rhs: Expr::Const(i64::try_from(len)?),
        },
        |b| body(b, value),
    );
    let groups = len.div_ceil(HEALTH_GROUP_SIZE);
    b.extend_body(scratch.statements(value, 0, groups, groups)?);
    Ok(b.finish())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AdamVariant {
    Adam,
    AdamW,
    Bf16First,
}
impl AdamVariant {
    fn with_decay(decoupled: bool) -> Self {
        if decoupled { Self::AdamW } else { Self::Adam }
    }
}

pub fn adam_with_decay(len: usize, decoupled: bool) -> Result<TileIR> {
    standalone_adam(len, AdamVariant::with_decay(decoupled))
}

/// Read a BF16 gradient directly and reproduce first accumulation in FP32.
pub fn adam_bf16_first(len: usize) -> Result<TileIR> {
    let ir = standalone_adam(len, AdamVariant::Bf16First)?;
    ir.validate_layouts()?;
    Ok(ir)
}

fn standalone_adam(len: usize, variant: AdamVariant) -> Result<TileIR> {
    ensure!(len > 0, "Adam parameter must be nonempty");
    let mut b = TileIRBuilder::new();
    let (name, gradient) = match variant {
        AdamVariant::Bf16First => ("resident_adam_bf16_first", DType::BF16),
        _ => ("resident_adam", DType::F32),
    };
    b.start_kernel(name);
    b.add_param("weight", DType::F32, true);
    b.add_param("gradient", gradient, true);
    for name in ["moment", "variance", "settings"] {
        b.add_param(name, DType::F32, true);
    }
    for name in ["next_weight", "next_moment", "next_variance"] {
        b.add_param(name, DType::F32, false);
    }
    reduce(b, len, |b, health| {
        adam_body(
            b,
            ("weight", "next_weight"),
            linear(),
            len,
            len,
            health,
            variant,
        )
    })
}

/// Bounded horizontal fusion. Each grid-Y lane owns one independent parameter;
/// descriptors carry separate element and compact-health offsets.
pub fn adam_batch(
    parameters: &[(usize, usize, usize)],
    flat_len: usize,
    health_len: usize,
) -> Result<TileIR> {
    adam_batch_with_decay(parameters, flat_len, health_len, false)
}

pub fn adam_batch_with_decay(
    parameters: &[(usize, usize, usize)],
    flat_len: usize,
    health_len: usize,
    decoupled: bool,
) -> Result<TileIR> {
    ensure!(
        (2..=16).contains(&parameters.len()),
        "Adam batch requires 2 through 16 parameters"
    );
    ensure!(
        parameters.iter().all(|&(offset, len, health)| len > 0
            && offset.checked_add(len).is_some_and(|end| end <= flat_len)
            && health
                .checked_add(len.div_ceil(HEALTH_GROUP_SIZE))
                .is_some_and(|end| end <= health_len)),
        "Adam batch parameter range exceeds flat or health storage"
    );
    let mut spans = parameters
        .iter()
        .map(|&(offset, len, health)| {
            (
                offset,
                offset + len,
                health,
                health + len.div_ceil(HEALTH_GROUP_SIZE),
            )
        })
        .collect::<Vec<_>>();
    spans.sort_unstable_by_key(|s| s.0);
    ensure!(
        spans.windows(2).all(|s| s[0].1 <= s[1].0),
        "Adam batch parameter ranges overlap"
    );
    spans.sort_unstable_by_key(|s| s.2);
    ensure!(
        spans.windows(2).all(|s| s[0].3 <= s[1].2),
        "Adam batch health ranges overlap"
    );
    let mut b = TileIRBuilder::new();
    b.start_kernel("resident_adam_batch");
    for name in ["gradient", "moment", "variance", "settings"] {
        b.add_param(name, DType::F32, true);
    }
    for name in ["next_moment", "next_variance", "health"] {
        b.add_param(name, DType::F32, false);
    }
    for i in 0..parameters.len() {
        b.add_param(&format!("weight_{i}"), DType::F32, true);
        b.add_param(&format!("next_weight_{i}"), DType::F32, false);
    }
    let scratch = HealthScratch::new(&mut b);
    let health = reg(&mut b);
    b.zero(health);
    let variant = AdamVariant::with_decay(decoupled);
    for (i, &(offset, len, health_offset)) in parameters.iter().enumerate() {
        let reduction = scratch.statements(
            health,
            health_offset,
            len.div_ceil(HEALTH_GROUP_SIZE),
            health_len,
        )?;
        let lower = i64::try_from(i)?;
        let upper = i64::try_from(i + 1)?;
        let offset = i64::try_from(offset)?;
        let extent = i64::try_from(len)?;
        b.if_then(
            ScalarPredicate::IndexLt {
                lhs: Expr::BlockIdx(Dim::Y),
                rhs: Expr::Const(upper),
            },
            |b| {
                b.if_then(
                    ScalarPredicate::IndexLt {
                        lhs: Expr::Const(lower),
                        rhs: Expr::BlockIdx(Dim::Y) + Expr::Const(1),
                    },
                    |b| {
                        b.if_then(
                            ScalarPredicate::IndexLt {
                                lhs: linear(),
                                rhs: Expr::Const(extent),
                            },
                            |b| {
                                adam_body(
                                    b,
                                    (&format!("weight_{i}"), &format!("next_weight_{i}")),
                                    linear() + Expr::Const(offset),
                                    len,
                                    flat_len,
                                    health,
                                    variant,
                                );
                            },
                        );
                        // Uniform member scope keeps inactive tail lanes at every barrier.
                        b.extend_body(reduction);
                    },
                );
            },
        );
    }
    Ok(b.finish())
}

fn adam_body(
    b: &mut TileIRBuilder,
    (weight_name, next_name): (&str, &str),
    flat: Expr,
    len: usize,
    flat_len: usize,
    health: TileVar,
    variant: AdamVariant,
) {
    let w = load(b, weight_name, linear(), len);
    let g = load(b, "gradient", flat.clone(), flat_len);
    if variant == AdamVariant::Bf16First {
        // Health still holds positive zero. Keep the RN add for signed zero
        // and nonfinite inputs, just as in standalone first accumulation.
        b.extend_body([Stmt::SetScalar {
            dest: g,
            value: ScalarExpr::binary(crate::tile::ScalarBinaryOp::AddRn, health, g),
        }]);
    }
    let m = load(b, "moment", flat.clone(), flat_len);
    let v = load(b, "variance", flat.clone(), flat_len);
    // lr, beta1, beta2, 1-beta1, 1-beta2, correction1, correction2, eps, decay, clip scale.
    let c: Vec<_> = (0..10)
        .map(|i| load(b, "settings", Expr::Const(i), 10))
        .collect();
    let scaled = reg(b);
    b.mul(scaled, g, c[9]);
    let decay = reg(b);
    b.mul(decay, w, c[8]);
    // Select the equation when building Tile IR, with no runtime branch.
    let (g, base) = if variant == AdamVariant::AdamW {
        let shrink = reg(b);
        b.mul(shrink, decay, c[0]);
        let base = reg(b);
        b.sub(base, w, shrink);
        (scaled, base)
    } else {
        let g = reg(b);
        b.add(g, scaled, decay);
        (g, w)
    };
    let m_old = reg(b);
    b.mul(m_old, m, c[1]);
    let m_new = reg(b);
    b.mul(m_new, g, c[3]);
    let m = reg(b);
    b.add(m, m_old, m_new);
    let v_old = reg(b);
    b.mul(v_old, v, c[2]);
    let v_g = reg(b);
    b.mul(v_g, g, c[4]);
    let v_new = reg(b);
    b.mul(v_new, v_g, g);
    let v = reg(b);
    b.add(v, v_old, v_new);
    let m_hat = reg(b);
    b.div(m_hat, m, c[5]);
    let v_hat = reg(b);
    b.div(v_hat, v, c[6]);
    let root = reg(b);
    b.sqrt(root, v_hat);
    let denom = reg(b);
    b.add(denom, root, c[7]);
    let step = reg(b);
    b.mul(step, c[0], m_hat);
    let delta = reg(b);
    b.div(delta, step, denom);
    let next = reg(b);
    b.sub(next, base, delta);
    store(b, next_name, next, len);
    store_at(b, "next_moment", m, flat.clone(), flat_len);
    store_at(b, "next_variance", v, flat.clone(), flat_len);
    let nw = reg(b);
    b.sub(nw, next, next);
    let nm = reg(b);
    b.sub(nm, m, m);
    let nv = reg(b);
    b.sub(nv, v, v);
    let a = reg(b);
    b.add(a, nw, nm);
    b.add(health, a, nv);
}

#[cfg(test)]
mod accumulation_tests {
    use super::*;

    #[test]
    fn adam_first_gradient_rounds_immediately_after_the_bf16_load() -> Result<()> {
        let ir = adam_bf16_first(513)?;
        assert_eq!(
            ir.params
                .iter()
                .find(|p| p.name == "gradient")
                .unwrap()
                .dtype,
            DType::BF16
        );
        let zero = ir
            .body
            .stmts
            .iter()
            .find_map(|s| match s {
                Stmt::Zero { tile } => Some(*tile),
                _ => None,
            })
            .unwrap();
        let mut checked = 0;
        for stmt in &ir.body.stmts {
            let Stmt::If { body, .. } = stmt else {
                continue;
            };
            for pair in body.stmts.windows(2) {
                if let Stmt::LoadGlobalPredicated {
                    dest, src_param, ..
                } = &pair[0]
                    && src_param == "gradient"
                {
                    let Stmt::SetScalar { dest: out, value } = &pair[1] else {
                        panic!("missing first accumulation")
                    };
                    assert_eq!(out, dest);
                    assert_eq!(
                        *value,
                        ScalarExpr::binary(crate::tile::ScalarBinaryOp::AddRn, zero, *dest)
                    );
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 1);
        Ok(())
    }

    #[test]
    fn first_accumulation_uses_positive_zero_add_without_destination_read() {
        let view = crate::tile::VirtualTensor::identity(
            tnsr_core::graph::NodeIndex::new(0),
            vec![3],
            DType::F32,
        );
        for overwrite in [false, true] {
            let ir = accumulate_view(&view, &[3], 3, overwrite).unwrap();
            let reads = ir
                .body
                .stmts
                .iter()
                .filter(|stmt| {
                    matches!(stmt,
                        Stmt::LoadGlobalPredicated { src_param, .. } if src_param == "accumulated"
                    )
                })
                .count();
            assert_eq!(reads, usize::from(!overwrite));
            if overwrite {
                let zero = ir
                    .body
                    .stmts
                    .iter()
                    .find_map(|stmt| match stmt {
                        Stmt::Zero { tile } => Some(*tile),
                        _ => None,
                    })
                    .unwrap();
                assert!(
                    ir.body
                        .stmts
                        .iter()
                        .any(|stmt| matches!(stmt, Stmt::Add { a, .. } if *a == zero))
                );
                // A direct copy of -0 would violate existing +0 + incoming semantics.
                assert_eq!((0.0_f32 + -0.0_f32).to_bits(), 0);
            }
        }
    }
}

#[cfg(test)]
mod health_tests;
