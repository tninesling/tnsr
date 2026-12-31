use std::fmt;

use itertools::Itertools;

use super::instructions::*;
use super::types::*;

#[derive(Clone, Debug)]
pub struct Label<'a> {
    pub name: &'a str,
    pub body: bumpalo::collections::Vec<'a, Inst<'a>>,
}

#[derive(Clone, Debug)]
pub struct Function<'a> {
    pub name: &'a str,
    pub params: bumpalo::collections::Vec<'a, (&'a str, Type)>,
    pub body: bumpalo::collections::Vec<'a, Inst<'a>>,
    pub labels: bumpalo::collections::Vec<'a, Label<'a>>,
    pub predicate_registers: bumpalo::collections::Vec<'a, &'a str>,
    pub f32_registers: bumpalo::collections::Vec<'a, &'a str>,
    pub f16_registers: bumpalo::collections::Vec<'a, &'a str>,
    pub bf16_registers: bumpalo::collections::Vec<'a, &'a str>,
    pub i32_registers: bumpalo::collections::Vec<'a, &'a str>,
    pub i64_registers: bumpalo::collections::Vec<'a, &'a str>,
    pub shared_memory: bumpalo::collections::Vec<'a, (&'a str, usize)>,
    pub arena: &'a bumpalo::Bump,
}

impl<'a> Function<'a> {
    pub fn new(name: &'a str, arena: &'a bumpalo::Bump) -> Self {
        Self {
            name,
            params: bumpalo::collections::Vec::new_in(arena),
            body: bumpalo::collections::Vec::new_in(arena),
            labels: bumpalo::collections::Vec::new_in(arena),
            predicate_registers: bumpalo::collections::Vec::new_in(arena),
            f32_registers: bumpalo::collections::Vec::new_in(arena),
            f16_registers: bumpalo::collections::Vec::new_in(arena),
            bf16_registers: bumpalo::collections::Vec::new_in(arena),
            i32_registers: bumpalo::collections::Vec::new_in(arena),
            i64_registers: bumpalo::collections::Vec::new_in(arena),
            shared_memory: bumpalo::collections::Vec::new_in(arena),
            arena,
        }
    }

    pub fn add_inst(&mut self, inst: Inst<'a>) {
        self.body.push(inst);
    }

    pub fn add_param_u64(&mut self, name: &'a str) -> Operand<'a, U64> {
        self.params.push((name, Type::U64));
        Operand::addr(name)
    }

    pub fn add_label(&mut self, label: Label<'a>) {
        self.labels.push(label);
    }

    pub fn add_predicate_register(&mut self) -> Operand<'a, Pred> {
        let idx = self.predicate_registers.len();
        let name = bumpalo::format!(in self.arena, "%p{}", idx);
        let name_str = name.into_bump_str();
        self.predicate_registers.push(name_str);
        Operand::pred(name_str)
    }

    pub fn add_f32_register(&mut self) -> Operand<'a, F32> {
        let idx = self.f32_registers.len();
        let name = bumpalo::format!(in self.arena, "%f{}", idx);
        let name_str = name.into_bump_str();
        self.f32_registers.push(name_str);
        Operand::reg(name_str)
    }

    pub fn add_f16_register(&mut self) -> Operand<'a, F16> {
        Operand::reg(self.next_b16_name())
    }

    pub fn add_b16_register(&mut self) -> Operand<'a, B16> {
        Operand::reg(self.next_b16_name())
    }

    fn next_b16_name(&mut self) -> &'a str {
        let idx = self.f16_registers.len();
        let name = bumpalo::format!(in self.arena, "%h{}", idx);
        let name_str = name.into_bump_str();
        self.f16_registers.push(name_str);
        name_str
    }

    pub fn add_bf16_register(&mut self) -> Operand<'a, BF16> {
        let idx = self.bf16_registers.len();
        let name = bumpalo::format!(in self.arena, "%b{}", idx);
        let name_str = name.into_bump_str();
        self.bf16_registers.push(name_str);
        Operand::reg(name_str)
    }

    pub fn add_i32_register(&mut self) -> Operand<'a, I32> {
        let idx = self.i32_registers.len();
        let name = bumpalo::format!(in self.arena, "%r{}", idx);
        let name_str = name.into_bump_str();
        self.i32_registers.push(name_str);
        Operand::reg(name_str)
    }

    pub fn add_u32_register(&mut self) -> Operand<'a, U32> {
        let idx = self.i32_registers.len();
        let name = bumpalo::format!(in self.arena, "%r{}", idx);
        let name_str = name.into_bump_str();
        self.i32_registers.push(name_str);
        Operand::reg(name_str)
    }

    pub fn add_i64_register(&mut self) -> Operand<'a, I64> {
        let idx = self.i64_registers.len();
        let name = bumpalo::format!(in self.arena, "%rd{}", idx);
        let name_str = name.into_bump_str();
        self.i64_registers.push(name_str);
        Operand::reg(name_str)
    }

    pub fn add_u64_register(&mut self) -> Operand<'a, U64> {
        let idx = self.i64_registers.len();
        let name = bumpalo::format!(in self.arena, "%rd{}", idx);
        let name_str = name.into_bump_str();
        self.i64_registers.push(name_str);
        Operand::reg(name_str)
    }

    pub fn add_b64_register(&mut self) -> Operand<'a, B64> {
        let idx = self.i64_registers.len();
        let name = bumpalo::format!(in self.arena, "%rd{}", idx);
        let name_str = name.into_bump_str();
        self.i64_registers.push(name_str);
        Operand::reg(name_str)
    }

    pub fn add_b32_register(&mut self) -> Operand<'a, B32> {
        let idx = self.i32_registers.len();
        let name = bumpalo::format!(in self.arena, "%r{}", idx);
        let name_str = name.into_bump_str();
        self.i32_registers.push(name_str);
        Operand::reg(name_str)
    }

    pub fn add_shared_memory(&mut self, name: &'a str, size: usize) {
        self.shared_memory.push((name, size));
    }

    /// Add a parameter, load it, and convert to global address in one call
    ///
    /// This combines the common pattern of:
    /// - Adding a u64 parameter
    /// - Loading it into a register
    /// - Converting to a global address
    pub fn add_global_ptr_param(&mut self, name: &'a str) -> Operand<'a, U64> {
        let param = self.add_param_u64(name);
        let ptr = self.add_u64_register();
        self.add_inst(Inst::LdParamU64 {
            dst: ptr.clone(),
            addr: param,
        });
        let global = self.add_u64_register();
        self.add_inst(Inst::ConvertToGlobal {
            dst: global.clone(),
            src: ptr,
        });
        global
    }

    /// Add a u64 parameter and load it into a register
    ///
    /// Use this for scalar values like lengths, not pointers.
    pub fn add_u64_param_value(&mut self, name: &'a str) -> Operand<'a, U64> {
        let param = self.add_param_u64(name);
        let reg = self.add_u64_register();
        self.add_inst(Inst::LdParamU64 {
            dst: reg.clone(),
            addr: param,
        });
        reg
    }

    /// Capture instructions generated by a closure
    ///
    /// This allows executing a closure that adds instructions to the function body,
    /// then extracting those instructions as a separate Vec.
    /// Useful for building loop bodies or conditionally including instruction sequences.
    pub fn capture_instructions<F, R>(
        &mut self,
        f: F,
    ) -> (R, bumpalo::collections::Vec<'a, Inst<'a>>)
    where
        F: FnOnce(&mut Self) -> R,
    {
        let body_len_before = self.body.len();
        let result = f(self);
        let mut instructions = bumpalo::collections::Vec::new_in(self.arena);
        instructions.extend(self.body.drain(body_len_before..));
        (result, instructions)
    }
}

impl<'a> fmt::Display for Function<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, ".visible .entry {}", self.name)?;
        EntryBody(self).fmt(f)
    }
}

/// Everything except the entry symbol participates in kernel identity.
pub(crate) struct EntryBody<'a, 'b>(pub &'a Function<'b>);

impl fmt::Display for EntryBody<'_, '_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let func = self.0;
        if func.params.is_empty() {
            writeln!(f, "() {{")?;
        } else {
            writeln!(f, "(")?;
            for (i, (name, ty)) in func.params.iter().enumerate() {
                if i > 0 {
                    writeln!(f, ",")?;
                }
                write!(f, "    .param .{ty} {name}")?;
            }
            writeln!(f, "\n)\n{{")?;
        }
        for (name, size) in &func.shared_memory {
            writeln!(f, "    .shared .align 32 .b8 {name}[{size}];")?;
        }
        if !func.predicate_registers.is_empty() {
            writeln!(f, "    .reg .pred %p<{}>;", func.predicate_registers.len())?;
        }
        if !func.f32_registers.is_empty() {
            writeln!(f, "    .reg .f32 %f<{}>;", func.f32_registers.len())?;
        }
        if !func.f16_registers.is_empty() {
            writeln!(f, "    .reg .b16 %h<{}>;", func.f16_registers.len())?;
        }
        if !func.bf16_registers.is_empty() {
            writeln!(f, "    .reg .b16 %b<{}>;", func.bf16_registers.len())?;
        }
        if !func.i32_registers.is_empty() {
            writeln!(f, "    .reg .b32 %r<{}>;", func.i32_registers.len())?;
        }
        if !func.i64_registers.is_empty() {
            writeln!(f, "    .reg .b64 %rd<{}>;", func.i64_registers.len())?;
        }
        writeln!(f, "\n")?;

        // Track whether we're inside a loop (after the first label)
        let mut in_loop = false;

        for inst in &func.body {
            match inst {
                Inst::Label(name) => {
                    // Add newline before labels for better readability
                    writeln!(f, "\n    {name}:")?;
                    in_loop = true;
                }
                _ => {
                    if in_loop {
                        writeln!(f, "      {inst}")?;
                    } else {
                        writeln!(f, "    {inst}")?;
                    }
                }
            }
        }
        for label in &func.labels {
            writeln!(f, "\n{}:", label.name)?;
            for inst in &label.body {
                writeln!(f, "    {inst}")?;
            }
        }
        writeln!(f, "\n}}")
    }
}

#[derive(Clone, Debug)]
pub struct Module<'a> {
    pub functions: Vec<Function<'a>>,
    target: (u32, u32),
}

impl Default for Module<'_> {
    fn default() -> Self {
        Self {
            functions: Vec::new(),
            target: (8, 0),
        }
    }
}

impl<'a> Module<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_with_target(target: (u32, u32)) -> Self {
        Self {
            functions: Vec::new(),
            target,
        }
    }

    pub fn add_function(&mut self, func: Function<'a>) {
        self.functions.push(func);
    }
}

impl Function<'_> {
    pub(crate) fn ptx_minor(&self) -> u8 {
        // FP8 conversion requires 8.1 and FP8 MMA requires 8.4.
        let mut minor = 0;
        for inst in self
            .body
            .iter()
            .chain(self.labels.iter().flat_map(|l| &l.body))
        {
            match inst {
                Inst::Fp8Pack { .. } | Inst::Fp8Unpack { .. } => minor = 1,
                Inst::MmaFp8 { .. } => return 4,
                _ => {}
            }
        }
        minor
    }
}

pub(crate) struct ModuleHeader(pub (u32, u32), pub u8);

impl fmt::Display for ModuleHeader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self(target, minor) = *self;
        // Blackwell targets impose a newer floor even for simple calibration
        // kernels that do not themselves issue an FP8 instruction.
        let minor = match target {
            (10, 0 | 1) => 6,
            (12, 0) => 7,
            (10, 3) | (12, 1) => 8,
            _ => minor,
        };
        writeln!(f, ".version 8.{minor}")?;
        writeln!(f, ".target sm_{}{}", target.0, target.1)?;
        writeln!(f, ".address_size 64")?;
        writeln!(f)
    }
}

impl fmt::Display for Module<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let minor = self
            .functions
            .iter()
            .map(Function::ptx_minor)
            .max()
            .unwrap_or(0);
        ModuleHeader(self.target, minor).fmt(f)?;
        for func in &self.functions {
            writeln!(f, "{func}\n")?;
        }

        Ok(())
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::F32 => write!(f, "f32"),
            Type::F16 => write!(f, "f16"),
            Type::BF16 => write!(f, "bf16"),
            Type::TF32 => write!(f, "tf32"),
            Type::FP8_E4M3 => write!(f, "e4m3x2"),
            Type::FP8_E5M2 => write!(f, "e5m2x2"),
            Type::I32 => write!(f, "s32"),
            Type::I64 => write!(f, "s64"),
            Type::U32 => write!(f, "u32"),
            Type::U64 => write!(f, "u64"),
            Type::B16 => write!(f, "b16"),
            Type::Bitmask => write!(f, "b64"),
            Type::Pred => write!(f, "pred"),
        }
    }
}

impl fmt::Display for VecWidth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VecWidth::Scalar => Ok(()),
            VecWidth::V2 => write!(f, ".v2"),
            VecWidth::V4 => write!(f, ".v4"),
        }
    }
}

impl<'a, T: PtxType> fmt::Display for Operand<'a, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Operand::Reg(name, _) => write!(f, "{name}"),
            Operand::Pred(name) => write!(f, "{name}"),
            Operand::ImmI32(value) => write!(f, "{value}"),
            Operand::ImmU64(value) => write!(f, "{value}"),
            Operand::ImmF32(value) => write!(f, "0f{:08X}", value.to_bits()),
            Operand::Addr(name) => write!(f, "[{name}]"),
            Operand::Symbol(name) => write!(f, "{name}"),
        }
    }
}

impl<'a, DstT: PtxType, SrcT: PtxType> fmt::Display for ConvertInst<'a, DstT, SrcT> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let dst = self.dst.ty();
        let rounding = if matches!(dst, Type::F16 | Type::BF16) {
            ".rn"
        } else {
            ""
        };
        write!(
            f,
            "cvt{rounding}.{}.{} {}, {};",
            dst,
            self.src.ty(),
            self.dst,
            self.src
        )
    }
}

impl<'a, T: PtxType> fmt::Display for FmaInst<'a, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "mad.lo.{} {}, {}, {}, {};",
            self.dst.ty(),
            self.dst,
            self.a,
            self.b,
            self.c
        )
    }
}

impl<'a> fmt::Display for AddInst<'a, I32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "add.s32 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for AddInst<'a, I64> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "add.s64 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for AddInst<'a, U64> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "add.u64 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for MulInst<'a, I32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "mul.lo.s32 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for MulInst<'a, U64> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "mul.lo.u64 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for MulInst<'a, F32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "mul.f32 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for MaxInst<'a, F32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "max.f32 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for NegInst<'a, F32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "neg.f32 {}, {};", self.dst, self.src)
    }
}

impl<'a> fmt::Display for Ex2Inst<'a, F32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ex2.approx.f32 {}, {};", self.dst, self.src)
    }
}

impl<'a> fmt::Display for Lg2Inst<'a, F32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "lg2.approx.f32 {}, {};", self.dst, self.src)
    }
}

impl<'a> fmt::Display for AddInst<'a, F32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "add.f32 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for SubInst<'a, U64> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sub.u64 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for SubInst<'a, F32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sub.f32 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for DivInst<'a, U64> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "div.u64 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for DivInst<'a, F32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "div.approx.f32 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for ShiftLeftInst<'a, B64, U64> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "shl.b64 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for ShiftLeftInst<'a, U64, U64> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "shl.b64 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for ShiftLeftInst<'a, I32, I32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "shl.b32 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for ShiftRightInst<'a, U64, U64> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "shr.u64 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for AndInst<'a, U64> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "and.b64 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for ShiftRightInst<'a, I32, I32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "shr.s32 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for AndInst<'a, I32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "and.b32 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for SetpInst<'a, U64> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let op_str = match self.op {
            CompareOp::Ge => "ge",
            CompareOp::Lt => "lt",
            CompareOp::Gt => "gt",
            CompareOp::Ne => "ne",
            CompareOp::Eq => "eq",
        };
        write!(f, "setp.{op_str}.u64 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for SetpInst<'a, I32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let op_str = match self.op {
            CompareOp::Ge => "ge",
            CompareOp::Lt => "lt",
            CompareOp::Gt => "gt",
            CompareOp::Ne => "ne",
            CompareOp::Eq => "eq",
        };
        write!(f, "setp.{op_str}.s32 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for SetpInst<'a, F32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let op_str = match self.op {
            CompareOp::Ge => "ge",
            CompareOp::Lt => "lt",
            CompareOp::Gt => "gt",
            CompareOp::Ne => "ne",
            CompareOp::Eq => "eq",
        };
        write!(f, "setp.{op_str}.f32 {}, {}, {};", self.dst, self.a, self.b)
    }
}

impl<'a> fmt::Display for SelpInst<'a, F32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "selp.f32 {}, {}, {}, {};",
            self.dst, self.a, self.b, self.pred
        )
    }
}

impl<'a> fmt::Display for SelpInst<'a, U64> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "selp.u64 {}, {}, {}, {};",
            self.dst, self.a, self.b, self.pred
        )
    }
}

fn fp8_name(e5m2: bool) -> &'static str {
    if e5m2 { "e5m2" } else { "e4m3" }
}

impl<'a> fmt::Display for Inst<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Inst::ConvertU64U32(inst) => write!(f, "{inst}"),
            Inst::ConvertU64I32(inst) => write!(f, "{inst}"),
            Inst::ConvertU64F32(inst) => {
                write!(f, "cvt.rzi.u64.f32 {}, {};", inst.dst, inst.src)
            }
            Inst::ConvertI32U64(inst) => write!(f, "{inst}"),
            Inst::ConvertF32F16(inst) => write!(f, "{inst}"),
            Inst::ConvertF16F32(inst) => write!(f, "{inst}"),
            Inst::ConvertF32BF16(inst) => write!(f, "{inst}"),
            Inst::ConvertBF16F32(inst) => write!(f, "{inst}"),
            Inst::ConvertToGlobal { dst, src } => write!(f, "cvta.to.global.u64 {dst}, {src};"),
            Inst::MovI32 { dst, src } => write!(f, "mov.u32 {dst}, {src};"),
            Inst::MovU32 { dst, src } => write!(f, "mov.u32 {dst}, {src};"),
            Inst::MovU64 { dst, src } => write!(f, "mov.u64 {dst}, {src};"),
            Inst::MovF32 { dst, src } => write!(f, "mov.f32 {dst}, {src};"),
            Inst::MovB32 { dst, src } => write!(f, "mov.b32 {dst}, {src};"),
            Inst::MovF32B32 { dst, src } => write!(f, "mov.b32 {dst}, {src};"),
            Inst::LdGlobalF32 { dst, addr, vec } => match vec {
                VecWidth::Scalar => write!(f, "ld.global.f32 {}, [{addr}];", dst[0]),
                VecWidth::V2 => write!(
                    f,
                    "ld.global.v2.f32 {{{}}}, [{addr}];",
                    dst.iter().join(", ")
                ),
                VecWidth::V4 => write!(
                    f,
                    "ld.global.v4.f32 {{{}}}, [{addr}];",
                    dst.iter().join(", ")
                ),
            },
            Inst::LdGlobalByte { dst, addr, signed } => write!(
                f,
                "ld.global.{}8 {dst}, [{addr}];",
                if *signed { "s" } else { "u" }
            ),
            Inst::BfeU32 {
                dst,
                src,
                shift,
                bits,
            } => {
                write!(f, "bfe.u32 {dst}, {src}, {shift}, {bits};")
            }
            Inst::StGlobalByte { src, addr } => write!(f, "st.global.u8 [{addr}], {src};"),
            Inst::ConvertF32I32 { dst, src } => write!(f, "cvt.rn.f32.s32 {dst}, {src};"),
            Inst::TruncF32 { dst, src } => write!(f, "cvt.rzi.f32.f32 {dst}, {src};"),
            Inst::RoundI32F32 { dst, src } => write!(f, "cvt.rni.s32.f32 {dst}, {src};"),
            Inst::DivRnF32 { dst, a, b } => write!(f, "div.rn.f32 {dst}, {a}, {b};"),
            Inst::LdGlobalB32 { dst, addr } => write!(f, "ld.global.b32 {dst}, [{addr}];"),
            Inst::Fp8Pack { dst, hi, lo, e5m2 } => write!(
                f,
                "cvt.rn.satfinite.{}x2.f32 {dst}, {hi}, {lo};",
                fp8_name(*e5m2)
            ),
            Inst::Fp8Unpack { dst, src, e5m2 } => {
                write!(f, "cvt.rn.f16x2.{}x2 {dst}, {src};", fp8_name(*e5m2))
            }
            Inst::PackB16Pair { dst, lo, hi } => write!(f, "mov.b32 {dst}, {{{lo}, {hi}}};"),
            Inst::LowF16 { dst, src } => write!(f, "mov.b32 {{{dst}, _}}, {src};"),
            Inst::LdGlobalU32 { dst, addr } => write!(f, "ld.global.u32 {dst}, [{addr}];"),
            Inst::LdGlobalF16 { dst, addr } => write!(f, "ld.global.b16 {dst}, [{addr}];"),
            Inst::LdGlobalBF16 { dst, addr } => write!(f, "ld.global.b16 {dst}, [{addr}];"),
            Inst::LdParamU64 { dst, addr } => write!(f, "ld.param.u64 {dst}, {addr};"),
            Inst::StGlobalF32 { addr, src, vec } => match vec {
                VecWidth::Scalar => write!(f, "st.global.f32 [{addr}], {};", src.iter().join(", ")),
                _ => write!(
                    f,
                    "st.global{vec}.f32 [{addr}], {{{}}};",
                    src.iter().join(", ")
                ),
            },
            Inst::StGlobalF16 { addr, src } => write!(f, "st.global.b16 [{addr}], {src};"),
            Inst::StGlobalBF16 { addr, src } => write!(f, "st.global.b16 [{addr}], {src};"),
            Inst::AtomicAddGlobalF32(inst) => write!(
                f,
                "atom.global.add.f32 {}, [{}], {};",
                inst.dst, inst.addr, inst.value
            ),

            Inst::AddI32(inst) => write!(f, "{inst}"),
            Inst::AddI64(inst) => write!(f, "{inst}"),
            Inst::AddU64(inst) => write!(f, "{inst}"),
            Inst::AddF32(inst) => write!(f, "{inst}"),
            Inst::AddRnF32(inst) => write!(f, "add.rn.f32 {}, {}, {};", inst.dst, inst.a, inst.b),
            Inst::SubU64(inst) => write!(f, "{inst}"),
            Inst::SubF32(inst) => write!(f, "{inst}"),
            Inst::SubRnF32(inst) => write!(f, "sub.rn.f32 {}, {}, {};", inst.dst, inst.a, inst.b),
            Inst::MulI32(inst) => write!(f, "{inst}"),
            Inst::MulU64(inst) => write!(f, "{inst}"),
            Inst::MulF32(inst) => write!(f, "{inst}"),
            Inst::MulRnF32(inst) => write!(f, "mul.rn.f32 {}, {}, {};", inst.dst, inst.a, inst.b),
            Inst::DivU64(inst) => write!(f, "{inst}"),
            Inst::DivF32(inst) => write!(f, "{inst}"),
            Inst::MaxF32(inst) => write!(f, "{inst}"),
            Inst::NegF32(inst) => write!(f, "{inst}"),
            Inst::Ex2F32(inst) => write!(f, "{inst}"),
            Inst::Lg2F32(inst) => write!(f, "{inst}"),
            Inst::SqrtF32(inst) => write!(f, "sqrt.rn.f32 {}, {};", inst.dst, inst.src),
            Inst::FmaI32(inst) => write!(f, "{inst}"),
            Inst::ShiftLeftB64(inst) => write!(f, "{inst}"),
            Inst::ShiftLeftU64(inst) => write!(f, "{inst}"),
            Inst::ShiftLeftI32(inst) => write!(f, "{inst}"),
            Inst::ShiftRightU64(inst) => write!(f, "{inst}"),
            Inst::AndU64(inst) => write!(f, "{inst}"),
            Inst::XorU64 { dst, a, b } => write!(f, "xor.b64 {dst}, {a}, {b};"),
            Inst::ShiftRightI32(inst) => write!(f, "{inst}"),
            Inst::AndI32(inst) => write!(f, "{inst}"),
            Inst::SetpU64(inst) => write!(f, "{inst}"),
            Inst::SetpI32(inst) => write!(f, "{inst}"),
            Inst::SetpF32(inst) => write!(f, "{inst}"),
            Inst::PackBf16Pair { dst, lo, hi } => write!(f, "mov.b32 {dst}, {{{lo}, {hi}}};"),
            Inst::StGlobalB32 { addr, src } => write!(f, "st.global.b32 [{addr}], {src};"),
            Inst::SelpB32(inst) => write!(
                f,
                "selp.b32 {}, {}, {}, {};",
                inst.dst, inst.a, inst.b, inst.pred
            ),
            Inst::SelpF32(inst) => write!(f, "{inst}"),
            Inst::SelpU64(inst) => write!(f, "{inst}"),
            Inst::ShflSyncIdxB32 { dst, src, lane } => write!(
                f,
                "shfl.sync.idx.b32 {dst}, {src}, {lane}, 0x1f, 0xffffffff;"
            ),
            Inst::ShflSyncBflyB32 { dst, src, mask } => write!(
                f,
                "shfl.sync.bfly.b32 {dst}, {src}, {mask}, 0x1f, 0xffffffff;"
            ),
            Inst::ShflSyncDownB32 {
                dst,
                predicate,
                src,
                offset,
            } => write!(
                f,
                "shfl.sync.down.b32 {dst}|{predicate}, {src}, {offset}, 0x1f, 0xffffffff;"
            ),

            Inst::Bra { condition, target } => write!(f, "@{condition} bra {target};"),
            Inst::BraUni { target } => write!(f, "bra.uni {target};"),
            Inst::Label(name) => write!(f, "{name}:"),
            Inst::Ret => write!(f, "ret;"),
            Inst::Trap => write!(f, "trap;"),

            Inst::BarSync { barrier_id } => write!(f, "bar.sync {barrier_id};"),

            Inst::LdSharedF32 { dst, addr, vec } => match vec {
                VecWidth::Scalar => write!(f, "ld.shared.f32 {}, [{addr}];", dst.iter().join(", ")),
                _ => write!(
                    f,
                    "ld.shared{vec}.f32 {{{}}}, [{addr}];",
                    dst.iter().join(", ")
                ),
            },
            Inst::LdSharedF16 { dst, addr } => write!(f, "ld.shared.b16 {dst}, [{addr}];"),
            Inst::LdSharedBF16 { dst, addr } => write!(f, "ld.shared.b16 {dst}, [{addr}];"),
            Inst::StSharedF32 { addr, src, vec } => match vec {
                VecWidth::Scalar => write!(f, "st.shared.f32 [{addr}], {};", src.iter().join(", ")),
                _ => write!(
                    f,
                    "st.shared{vec}.f32 [{addr}], {{{}}};",
                    src.iter().join(", ")
                ),
            },
            Inst::StSharedF16 { addr, src } => write!(f, "st.shared.b16 [{addr}], {src};"),
            Inst::StSharedBF16 { addr, src } => write!(f, "st.shared.b16 [{addr}], {src};"),
            Inst::StSharedB32 { addr, src } => write!(f, "st.shared.b32 [{addr}], {src};"),
            Inst::ConvertTf32F32 { dst, src } => {
                write!(f, "cvt.rna.tf32.f32 {dst}, {src};")
            }
            Inst::LdMatrix { frags, addr } => {
                write!(
                    f,
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b32 {{{}}}, [{addr}];",
                    frags.iter().join(", ")
                )
            }

            Inst::ConvertTf32Bits { dst, src } => write!(f, "cvt.rna.tf32.f32 {dst}, {src};"),
            Inst::AsyncCopy {
                dst,
                src,
                source_bytes,
                copy_bytes,
            } => write!(
                f,
                "cp.async.ca.shared.global [{dst}], [{src}], {copy_bytes}, {source_bytes};"
            ),
            Inst::AsyncCommit => write!(f, "cp.async.commit_group;"),
            Inst::AsyncWait => write!(f, "cp.async.wait_group 0;"),
            Inst::WmmaLoadA {
                column_major,
                dtype,
                frags,
                addr,
                stride,
            } => {
                write!(
                    f,
                    "wmma.load.a.sync.aligned.m16n16k{}.{}.shared.{} {{{}}}, [{}], {};",
                    if *dtype == crate::tile::DType::TF32 {
                        8
                    } else {
                        16
                    },
                    if *column_major { "col" } else { "row" },
                    wmma_dtype(*dtype),
                    frags.iter().join(", "),
                    addr,
                    stride
                )
            }
            Inst::WmmaLoadB {
                column_major,
                dtype,
                frags,
                addr,
                stride,
            } => {
                write!(
                    f,
                    "wmma.load.b.sync.aligned.m16n16k{}.{}.shared.{} {{{}}}, [{}], {};",
                    if *dtype == crate::tile::DType::TF32 {
                        8
                    } else {
                        16
                    },
                    if *column_major { "col" } else { "row" },
                    wmma_dtype(*dtype),
                    frags.iter().join(", "),
                    addr,
                    stride
                )
            }
            Inst::WmmaMma {
                column_major,
                dtype,
                d_frags,
                a_frags,
                b_frags,
                c_frags,
            } => {
                write!(
                    f,
                    "wmma.mma.sync.aligned.m16n16k{}.{}.{}.{} {{{}}}, {{{}}}, {{{}}}, {{{}}};",
                    if *dtype == crate::tile::DType::TF32 {
                        8
                    } else {
                        16
                    },
                    if column_major.0 { "col" } else { "row" },
                    if column_major.1 { "col" } else { "row" },
                    match dtype {
                        crate::tile::DType::F16 => "f32.f32",
                        crate::tile::DType::BF16 => "f32.bf16.bf16.f32",
                        _ => "f32.tf32.tf32.f32",
                    },
                    d_frags.iter().join(", "),
                    a_frags.iter().join(", "),
                    b_frags.iter().join(", "),
                    c_frags.iter().join(", ")
                )
            }
            #[cfg(any(test, feature = "test-support"))]
            Inst::LdSharedB32 { dst, addr } => write!(f, "ld.shared.b32 {dst}, [{addr}];"),
            Inst::LdMatrixX4TransB16 { frags, addr } => write!(
                f,
                "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{{}}}, [{}];",
                frags.iter().join(", "),
                addr
            ),
            Inst::LdMatrixX4B16 { frags, addr } => write!(
                f,
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}}}, [{}];",
                frags.iter().join(", "),
                addr
            ),
            Inst::MmaFp8 {
                dst,
                a,
                b,
                c,
                a_e5m2,
                b_e5m2,
            } => write!(
                f,
                "mma.sync.aligned.m16n8k32.row.col.f32.{}.{}.f32 {{{}}}, {{{}}}, {{{}}}, {{{}}};",
                fp8_name(*a_e5m2),
                fp8_name(*b_e5m2),
                dst.iter().join(", "),
                a.iter().join(", "),
                b.iter().join(", "),
                c.iter().join(", ")
            ),
            Inst::MmaBf16M16N8K16 {
                d_frags,
                a_frags,
                b_frags,
                c_frags,
            } => write!(
                f,
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{}}}, {{{}}}, {{{}}}, {{{}}};",
                d_frags.iter().join(", "),
                a_frags.iter().join(", "),
                b_frags.iter().join(", "),
                c_frags.iter().join(", ")
            ),
            Inst::MmaM16N8K16 {
                d_frags,
                a_frags,
                b_frags,
                c_frags,
            } => {
                write!(
                    f,
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{{}}}, {{{}}}, {{{}}}, {{{}}};",
                    d_frags.iter().join(", "),
                    a_frags.iter().join(", "),
                    b_frags.iter().join(", "),
                    c_frags.iter().join(", ")
                )
            }
            Inst::MmaM16N8K8Tf32 {
                d_frags,
                a_frags,
                b_frags,
                c_frags,
            } => {
                write!(
                    f,
                    "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {{{}}}, {{{}}}, {{{}}}, {{{}}};",
                    d_frags.iter().join(", "),
                    a_frags.iter().join(", "),
                    b_frags.iter().join(", "),
                    c_frags.iter().join(", ")
                )
            }
            Inst::WmmaLoadC {
                dtype,
                addr,
                frags,
                stride,
            } => write!(
                f,
                "wmma.load.c.sync.aligned.m16n16k{}.row.shared.f32 {{{}}}, [{}], {};",
                if *dtype == crate::tile::DType::TF32 {
                    8
                } else {
                    16
                },
                frags.iter().join(", "),
                addr,
                stride
            ),
            Inst::WmmaStore {
                dtype,
                addr,
                frags,
                stride,
            } => {
                write!(
                    f,
                    "wmma.store.d.sync.aligned.m16n16k{}.row.shared.f32 [{}], {{{}}}, {};",
                    if *dtype == crate::tile::DType::TF32 {
                        8
                    } else {
                        16
                    },
                    addr,
                    frags.iter().join(", "),
                    stride
                )
            }
        }
    }
}

fn wmma_dtype(dtype: crate::tile::DType) -> &'static str {
    match dtype {
        crate::tile::DType::F16 => "f16",
        crate::tile::DType::BF16 => "bf16",
        _ => "tf32",
    }
}
