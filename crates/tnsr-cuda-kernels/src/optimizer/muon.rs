//! Device-independent Muon steps surrounding the Newton–Schulz matrix products.
//!
//! The reduction ABI matches resident Adam. Each 256-thread CTA writes one
//! scalar to `health`. For norm passes these temporary outputs are sums instead.
use super::{HEALTH_GROUP_SIZE, HealthScratch, linear, load, reg, store};
use crate::tile::{DType, Expr, ScalarPredicate, TileIR, TileIRBuilder, TileVar};
use anyhow::Result;

/// clip, momentum, epsilon, weight shrinkage, step size, a, b, c
pub const SETTINGS: usize = 8;

fn parameter(b: &mut TileIRBuilder, index: i64) -> TileVar {
    load(b, "settings", Expr::Const(index), SETTINGS)
}

fn kernel(name: &str, inputs: &[&str], outputs: &[&str]) -> TileIRBuilder {
    let mut b = TileIRBuilder::new();
    b.start_kernel(name);
    for input in inputs {
        b.add_param(input, DType::F32, true);
    }
    for output in outputs {
        b.add_param(output, DType::F32, false);
    }
    b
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
    let mut ir = b.finish();
    ir.body
        .stmts
        .extend(scratch.statements(value, 0, groups, groups)?);
    Ok(ir)
}

/// Clip and form Nesterov momentum, staging velocity and the direction's
/// squared norm partials. All tensors, including the norm, stay on device.
pub fn direction(len: usize) -> Result<TileIR> {
    let b = kernel(
        "muon_direction",
        &["gradient", "velocity", "settings"],
        &["next_velocity", "direction"],
    );
    reduce(b, len, |b, squared| {
        let gradient = load(b, "gradient", linear(), len);
        let velocity = load(b, "velocity", linear(), len);
        let clip = parameter(b, 0);
        let momentum = parameter(b, 1);
        let g = reg(b);
        let history = reg(b);
        let v = reg(b);
        let lookahead = reg(b);
        let x = reg(b);
        b.mul(g, gradient, clip);
        b.mul(history, velocity, momentum);
        b.add(v, g, history);
        b.mul(lookahead, v, momentum);
        b.add(x, g, lookahead);
        b.mul(squared, x, x);
        store(b, "next_velocity", v, len);
        store(b, "direction", x, len);
    })
}

/// One level of the norm tree, with no atomics or host synchronization.
pub fn sum(len: usize) -> Result<TileIR> {
    let b = kernel("muon_norm_sum", &["partial"], &[]);
    reduce(b, len, |b, value| {
        let x = load(b, "partial", linear(), len);
        let zero = reg(b);
        b.zero(zero);
        b.add(value, x, zero);
    })
}

pub fn normalize(len: usize) -> Result<TileIR> {
    crate::extent(&[len])?;
    let mut b = kernel(
        "muon_normalize",
        &["direction", "norm_squared", "settings"],
        &["output"],
    );
    b.bounds_check(len);
    let d = load(&mut b, "direction", linear(), len);
    let squared = load(&mut b, "norm_squared", Expr::Const(0), 1);
    let eps = parameter(&mut b, 2);
    let root = reg(&mut b);
    let denom = reg(&mut b);
    let x = reg(&mut b);
    b.sqrt(root, squared);
    b.add(denom, root, eps);
    b.div(x, d, denom);
    store(&mut b, "output", x, len);
    Ok(b.finish())
}

/// Update a matrix product in place. For the polynomial compute bA + cA².
/// For the iterate compute aX + PX (or aX + XP on tall matrices).
pub fn combine(len: usize, polynomial: bool) -> Result<TileIR> {
    crate::extent(&[len])?;
    let mut b = kernel("muon_combine", &["input", "settings"], &["product"]);
    b.bounds_check(len);
    let x = load(&mut b, "input", linear(), len);
    let product = load(&mut b, "product", linear(), len);
    let factor = parameter(&mut b, if polynomial { 6 } else { 5 });
    let scaled = reg(&mut b);
    b.mul(scaled, x, factor);
    let term = if polynomial {
        let c = parameter(&mut b, 7);
        let term = reg(&mut b);
        b.mul(term, product, c);
        term
    } else {
        product
    };
    let next = reg(&mut b);
    b.add(next, scaled, term);
    store(&mut b, "product", next, len);
    Ok(b.finish())
}

/// Return nonfinite health for bad staging or an overflowing norm, including
/// the case where a finite direction divided by infinity became zero.
pub fn finish(len: usize) -> Result<TileIR> {
    let b = kernel(
        "muon_finish",
        &[
            "weight",
            "iterate",
            "next_velocity",
            "norm_squared",
            "settings",
        ],
        &["next_weight"],
    );
    reduce(b, len, |b, health| {
        let w = load(b, "weight", linear(), len);
        let x = load(b, "iterate", linear(), len);
        let v = load(b, "next_velocity", linear(), len);
        let norm = load(b, "norm_squared", Expr::Const(0), 1);
        let decay = parameter(b, 3);
        let scale = parameter(b, 4);
        let base = reg(b);
        let step = reg(b);
        let next = reg(b);
        b.mul(base, w, decay);
        b.mul(step, x, scale);
        b.sub(next, base, step);
        store(b, "next_weight", next, len);
        let bad_weight = reg(b);
        let bad_velocity = reg(b);
        let bad_norm = reg(b);
        let bad_state = reg(b);
        b.sub(bad_weight, next, next);
        b.sub(bad_velocity, v, v);
        b.sub(bad_norm, norm, norm);
        b.add(bad_state, bad_weight, bad_velocity);
        b.add(health, bad_state, bad_norm);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muon_extents_and_layouts() -> Result<()> {
        for len in [1, 15, 256, 257, 768 * 2048] {
            for ir in [
                direction(len)?,
                sum(len)?,
                normalize(len)?,
                combine(len, true)?,
                combine(len, false)?,
                finish(len)?,
            ] {
                ir.validate_layouts()?;
            }
        }
        assert!(direction(0).is_err());
        assert!(sum(0).is_err());
        assert!(combine(0, true).is_err());
        assert!(normalize(0).is_err());
        assert!(finish(0).is_err());
        Ok(())
    }
}
