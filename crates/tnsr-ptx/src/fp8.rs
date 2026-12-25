//! Native FP8 conversion and dense matrix operations on SM89 and later.
use crate::{B16, B32, F32, Function, Inst, Operand};

impl<'a> Function<'a> {
    fn pack_fp8_pair(
        &mut self,
        lo: Operand<'a, F32>,
        hi: Operand<'a, F32>,
        e5m2: bool,
    ) -> Operand<'a, B16> {
        let dst = self.add_b16_register();
        self.add_inst(Inst::Fp8Pack {
            dst: dst.clone(),
            hi,
            lo,
            e5m2,
        });
        dst
    }

    /// Pack four values in increasing byte order for a linear operand.
    pub fn pack_fp8x4(&mut self, src: [Operand<'a, F32>; 4], e5m2: bool) -> Operand<'a, B32> {
        let [x0, x1, x2, x3] = src;
        let lo = self.pack_fp8_pair(x0, x1, e5m2);
        let hi = self.pack_fp8_pair(x2, x3, e5m2);
        let dst = self.add_b32_register();
        self.add_inst(Inst::PackB16Pair {
            dst: dst.clone(),
            lo,
            hi,
        });
        dst
    }

    /// Round once in FP8. Decoding via FP16 is exact for both FP8 formats.
    pub fn round_fp8(&mut self, dst: Operand<'a, F32>, src: Operand<'a, F32>, e5m2: bool) {
        let bits = self.pack_fp8_pair(src.clone(), src, e5m2);
        let halves = self.add_b32_register();
        self.add_inst(Inst::Fp8Unpack {
            dst: halves.clone(),
            src: bits,
            e5m2,
        });
        let lo = self.add_f16_register();
        self.add_inst(Inst::LowF16 {
            dst: lo.clone(),
            src: halves,
        });
        self.add_inst(Inst::convert_f32_f16(dst, lo));
    }

    /// Multiply row-major A and column-major B with four FP32 accumulators per lane.
    pub fn mma_fp8(
        &mut self,
        dst: [Operand<'a, F32>; 4],
        a: [Operand<'a, B32>; 4],
        b: [Operand<'a, B32>; 2],
        c: [Operand<'a, F32>; 4],
        a_e5m2: bool,
        b_e5m2: bool,
    ) {
        self.add_inst(Inst::MmaFp8 {
            dst: self.arena.alloc(dst),
            a: self.arena.alloc(a),
            b: self.arena.alloc(b),
            c: self.arena.alloc(c),
            a_e5m2,
            b_e5m2,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Bump, Module};
    use std::io::Write;
    use std::process::{Command, Stdio};

    fn assemble(module: &Module<'_>) {
        if let Some(bin) = std::env::var_os("TNSR_PTXAS") {
            let mut child = Command::new(bin)
                .args(["-arch=sm_89", "-o", "/dev/null", "-"])
                .stdin(Stdio::piped())
                .spawn()
                .unwrap();
            child
                .stdin
                .take()
                .unwrap()
                .write_all(module.to_string().as_bytes())
                .unwrap();
            assert!(child.wait().unwrap().success());
        }
    }

    #[test]
    fn fp8_pack_order_roundtrip_and_versions() {
        let arena = Bump::new();
        for (e5m2, name) in [(false, "e4m3"), (true, "e5m2")] {
            let mut module = Module::new_with_target((8, 9));
            assert!(module.to_string().starts_with(".version 8.0\n"));
            let mut f = Function::new("pack", &arena);
            let addr = f.add_global_ptr_param("packed");
            let rounded = f.add_global_ptr_param("rounded");
            let src = ["x0", "x1", "x2", "x3"].map(|name| {
                let ptr = f.add_global_ptr_param(name);
                let value = f.add_f32_register();
                f.add_inst(Inst::load_global_scalar_f32(value.clone(), ptr));
                value
            });
            let word = f.pack_fp8x4(src.clone(), e5m2);
            f.add_inst(Inst::StGlobalB32 { addr, src: word });
            let dst = f.add_f32_register();
            f.round_fp8(dst.clone(), src[0].clone(), e5m2);
            f.add_inst(Inst::store_global_scalar_f32(rounded, dst));
            f.add_inst(Inst::Ret);
            module.add_function(f);
            let text = module.to_string();
            assert!(text.starts_with(".version 8.1\n"));
            assert!(text.contains(&format!("cvt.rn.satfinite.{name}x2.f32 %h0, %f1, %f0;")));
            assert!(text.contains(&format!("cvt.rn.satfinite.{name}x2.f32 %h1, %f3, %f2;")));
            assert!(text.contains("mov.b32 %r0, {%h0, %h1};"));
            assert!(text.contains(&format!("cvt.rn.f16x2.{name}x2 %r1, %h2;")));
            assert!(text.contains("mov.b32 {%h3, _}, %r1;"));
            assert!(text.contains("cvt.f32.f16 %f4, %h3;"));
            assemble(&module);
        }
    }

    #[test]
    fn fp8_mma_all_ada_format_pairs() {
        let arena = Bump::new();
        let mut module = Module::new_with_target((8, 9));
        let mut f = Function::new("mma_fp8", &arena);
        let input = f.add_global_ptr_param("input");
        let output = f.add_global_ptr_param("output");
        let mut load = |_| {
            let dst = f.add_b32_register();
            f.add_inst(Inst::LdGlobalB32 {
                dst: dst.clone(),
                addr: input.clone(),
            });
            dst
        };
        let a = std::array::from_fn(&mut load);
        let b = std::array::from_fn(&mut load);
        let acc: [_; 4] = std::array::from_fn(|_| {
            let value = f.add_f32_register();
            f.add_inst(Inst::mov_f32(value.clone(), Operand::imm_f32(0.)));
            value
        });
        let formats = [(false, "e4m3"), (true, "e5m2")];
        for (x, left) in formats {
            for (y, right) in formats {
                f.mma_fp8(acc.clone(), a.clone(), b.clone(), acc.clone(), x, y);
                let text = f.body.last().unwrap().to_string();
                assert_eq!(
                    text,
                    format!(
                        "mma.sync.aligned.m16n8k32.row.col.f32.{left}.{right}.f32 {{%f0, %f1, %f2, %f3}}, {{%r0, %r1, %r2, %r3}}, {{%r4, %r5}}, {{%f0, %f1, %f2, %f3}};"
                    )
                );
            }
        }
        f.add_inst(Inst::store_global_scalar_f32(output, acc[0].clone()));
        f.add_inst(Inst::Ret);
        module.add_function(f);
        assert!(module.to_string().starts_with(".version 8.4\n"));
        assemble(&module);
    }
}
