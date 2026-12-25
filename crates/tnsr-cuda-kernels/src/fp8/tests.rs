use super::*;
use std::collections::HashMap;

fn spec(m: usize, n: usize, k: usize) -> Linear {
    Linear {
        m,
        n,
        k,
        input: Fp8Format::E4M3,
        weights: Fp8Format::E5M2,
    }
}

#[test]
fn fp8_rejects_invalid_extents_and_registers() -> Result<()> {
    for dims in [
        (0, 8, 32),
        (16, 0, 32),
        (16, 8, 0),
        (16, 8, 33),
        (16 * 65536, 8, 32),
        (1, usize::MAX, 32),
    ] {
        assert!(spec(dims.0, dims.1, dims.2).ir().is_err());
    }
    let mut ir = spec(16, 8, 32).ir()?;
    ir.params[0].dtype = DType::F32;
    assert!(ir.validate_layouts().is_err());
    ir.params[0].dtype = DType::U32;
    ir.validate_layouts()?;
    let Stmt::ForLoop { body, .. } = &mut ir.body.stmts[0] else {
        panic!()
    };
    let Some(Stmt::Fp8Mma { a, c, .. }) = body.stmts.last_mut() else {
        panic!()
    };
    a[0] = c[0];
    assert!(ir.validate_layouts().is_err());
    Ok(())
}

// Evaluate the optimized program's address arithmetic for one thread.
// Expected per-register coordinates follow PTX's m16n8k32 fragment tables.
#[derive(Default)]
struct Lane {
    thread: usize,
    x: usize,
    y: usize,
    vars: HashMap<String, usize>,
    words: HashMap<TileVar, (String, usize)>,
    scales: HashMap<String, TileVar>,
    slots: HashMap<TileVar, usize>,
    steps: usize,
}

impl Lane {
    fn index(&self, e: &Expr) -> usize {
        match e {
            Expr::Const(i) => *i as usize,
            Expr::Var(s) => self.vars[s],
            Expr::ThreadIdx(Dim::X) => self.thread,
            Expr::BlockIdx(Dim::X) => self.x,
            Expr::BlockIdx(Dim::Y) => self.y,
            Expr::Add(a, b) => self.index(a).wrapping_add(self.index(b)),
            Expr::Sub(a, b) => self.index(a).wrapping_sub(self.index(b)),
            Expr::Mul(a, b) => self.index(a).wrapping_mul(self.index(b)),
            Expr::Mod(a, n) => self.index(a) % n,
            Expr::FloorDiv(a, n) => self.index(a) / n,
            Expr::BitAnd(a, n) => self.index(a) & (*n as usize),
            Expr::ShiftRight(a, n) => self.index(a) >> n,
            _ => panic!("unexpected index {e:?}"),
        }
    }

    fn visit(&mut self, s: Linear, block: &Block, writes: &mut [u8]) {
        let group = self.thread / 4;
        let member = self.thread % 4;
        for stmt in &block.stmts {
            match stmt {
                Stmt::LetIndex { name, value } => {
                    self.vars.insert(name.clone(), self.index(value));
                }
                Stmt::ForLoop {
                    loop_var,
                    start,
                    end,
                    carries,
                    body,
                } => {
                    for (i, carry) in carries.iter().enumerate() {
                        assert_eq!(carry.initial, ScalarExpr::Constant(0.));
                        self.slots.insert(carry.var, i);
                    }
                    for i in self.index(start)..self.index(end) {
                        self.vars.insert(loop_var.clone(), i);
                        self.visit(s, body, writes);
                    }
                }
                Stmt::LoadPacked32 {
                    dest,
                    source,
                    index,
                } => {
                    self.words
                        .insert(*dest, (source.clone(), self.index(index)));
                }
                Stmt::Fp8Mma {
                    dest,
                    a,
                    b,
                    c,
                    a_e5m2,
                    b_e5m2,
                } => {
                    assert!(!a_e5m2 && *b_e5m2);
                    assert_eq!(dest, c);
                    for (i, r) in c.iter().enumerate() {
                        assert_eq!(self.slots[r], i);
                    }
                    let word =
                        |row, half| (row * s.k + self.steps * 32 + 16 * half + member * 4) / 4;
                    for (i, r) in a.iter().enumerate() {
                        let row = (self.y * 16 + group + (i % 2) * 8) % s.m;
                        assert_eq!(self.words[r], ("input".into(), word(row, i / 2)));
                    }
                    for (i, r) in b.iter().enumerate() {
                        let row = (self.x * 8 + group) % s.n;
                        assert_eq!(self.words[r], ("weights".into(), word(row, i)));
                    }
                    self.steps += 1;
                }
                Stmt::LoadScalar {
                    dest,
                    source: ScalarMemory::Global(name),
                    index,
                } => {
                    assert_eq!(self.index(index), 0);
                    self.scales.insert(name.clone(), *dest);
                }
                Stmt::SetScalar { dest, value } => {
                    let (&var, &slot) = self
                        .slots
                        .iter()
                        .find(|(var, _)| {
                            let first = ScalarExpr::binary(
                                ScalarBinaryOp::MulRn,
                                **var,
                                self.scales["input_scale"],
                            );
                            *value
                                == ScalarExpr::binary(
                                    ScalarBinaryOp::MulRn,
                                    first,
                                    self.scales["weight_scale"],
                                )
                        })
                        .unwrap();
                    assert_ne!(*dest, var);
                    self.slots.insert(*dest, slot);
                }
                Stmt::If {
                    condition: ScalarPredicate::IndexLt { lhs, rhs },
                    body,
                } => {
                    if self.index(lhs) < self.index(rhs) {
                        self.visit(s, body, writes);
                    }
                }
                Stmt::StoreScalar {
                    index,
                    value,
                    target,
                } => {
                    assert_eq!(target, &ScalarMemory::Global("output".into()));
                    let i = self.slots[value];
                    let row = self.y * 16 + group + (i / 2) * 8;
                    let col = self.x * 8 + member * 2 + i % 2;
                    assert!(row < s.m && col < s.n);
                    assert_eq!(self.index(index), row * s.n + col);
                    writes[self.index(index)] += 1;
                }
                other => panic!("unexpected statement {other:?}"),
            }
        }
    }
}

#[test]
fn fp8_fragment_addresses_and_output_coverage() -> Result<()> {
    for s in [
        spec(16, 8, 32),
        spec(19, 11, 64),
        spec(1, 1, 96),
        spec(32, 16, 64),
    ] {
        let mut ir = s.ir()?;
        ir.optimize_indices()?;
        ir.validate_layouts()?;
        let (gx, gy, _) = s.grid()?;
        let mut writes = vec![0; s.m * s.n];
        for x in 0..gx as usize {
            for y in 0..gy as usize {
                for thread in 0..32 {
                    let mut lane = Lane {
                        thread,
                        x,
                        y,
                        ..Default::default()
                    };
                    lane.visit(s, &ir.body, &mut writes);
                    assert_eq!(lane.steps, s.k / 32);
                }
            }
        }
        assert!(writes.iter().all(|&n| n == 1));
    }
    Ok(())
}
