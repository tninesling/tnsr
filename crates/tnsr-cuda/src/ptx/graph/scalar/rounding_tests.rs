use super::*;
use crate::tile::{Block, KernelParam, ScalarBuilder};
use std::{
    io::Write,
    process::{Command, Stdio},
};

#[test]
fn scalar_rounding_lowers_offline() -> anyhow::Result<()> {
    let mut b = ScalarBuilder::default();
    let x = b.load(ScalarMemory::Global("input".into()), Expr::Const(0));
    let modes = [
        ScalarRounding::F16,
        ScalarRounding::Trunc,
        ScalarRounding::NearestAway,
    ];
    for (i, mode) in modes.into_iter().enumerate() {
        let value = b.round(x, mode);
        b.store(
            ScalarMemory::Global("output".into()),
            Expr::Const(i64::try_from(i)?),
            value,
        );
    }
    let ir = TileIR {
        kernel_name: "scalar_rounding".into(),
        params: vec![
            KernelParam {
                name: "input".into(),
                dtype: DType::F32,
                is_input: true,
            },
            KernelParam {
                name: "output".into(),
                dtype: DType::F32,
                is_input: false,
            },
        ],
        body: Block { stmts: b.stmts },
        shared_mem_bytes: 0,
    };
    let ptx = crate::ptx::executor::decoder_ptx(ir, PtxTarget::sm80())?.to_ptx();
    assert_eq!(ptx.matches("cvt.rn.f16.f32").count(), 1);
    assert_eq!(ptx.matches("cvt.f32.f16").count(), 1);
    assert_eq!(ptx.matches("cvt.rzi.f32.f32").count(), 2);
    assert_eq!(ptx.matches("setp.ge.f32").count(), 2);
    assert_eq!(ptx.matches("selp.f32").count(), 2);
    if let Some(bin) = std::env::var_os("TNSR_PTXAS") {
        let mut child = Command::new(bin)
            .args(["-arch=sm_80", "-o", "/dev/null", "-"])
            .stdin(Stdio::piped())
            .spawn()?;
        child.stdin.take().unwrap().write_all(ptx.as_bytes())?;
        assert!(child.wait()?.success());
    }
    Ok(())
}

/// Exercise the actual operands and predicate directions from lowering.
#[test]
fn scalar_rounding_away_matches_both_sides_of_every_byte_halfway() {
    let arena = bumpalo::Bump::new();
    let mut func = Function::new("round", &arena);
    let input = func.add_f32_register();
    let output = func.add_f32_register();
    round_nearest_away(&mut func, output.clone(), input.clone());
    for integer in -128_i16..128 {
        let half = f32::from(integer) + 0.5;
        for x in [
            half.next_down(),
            half,
            half.next_up(),
            f32::from(integer),
            -0.,
        ] {
            let mut values = HashMap::from([(input.to_string(), x)]);
            let mut predicates = HashMap::new();
            for inst in &func.body {
                let read = |v: &Operand<F32>| match v {
                    Operand::ImmF32(x) => *x,
                    _ => values[&v.to_string()],
                };
                let (dst, y) = match inst {
                    Inst::TruncF32 { dst, src } => (dst, read(src).trunc()),
                    Inst::AddRnF32(i) => (&i.dst, read(&i.a) + read(&i.b)),
                    Inst::SubRnF32(i) => (&i.dst, read(&i.a) - read(&i.b)),
                    Inst::SetpF32(i) if matches!(i.op, tnsr_ptx::CompareOp::Ge) => {
                        predicates.insert(i.dst.to_string(), read(&i.a) >= read(&i.b));
                        continue;
                    }
                    Inst::SelpF32(i) => (
                        &i.dst,
                        read(if predicates[&i.pred.to_string()] {
                            &i.a
                        } else {
                            &i.b
                        }),
                    ),
                    _ => panic!("unexpected rounding instruction {inst:?}"),
                };
                values.insert(dst.to_string(), y);
            }
            assert_eq!(
                values[&output.to_string()].to_bits(),
                x.round().to_bits(),
                "{x:?}"
            );
        }
    }
}
