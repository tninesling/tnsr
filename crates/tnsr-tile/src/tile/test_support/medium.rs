use crate::tile::*;

pub fn resources() -> MatMulResources {
    MatMulResources {
        shared_bytes_per_sm: 100 * 1024,
        ..MatMulResources::default()
    }
}
pub fn base(m: usize, n: usize, k: usize) -> MatMulSchedule {
    MatMulSchedule::select_with_resources(
        m,
        n,
        k,
        DType::BF16,
        MatMulCapabilities {
            tf32: true,
            bf16: true,
            f16: true,
        },
        MatMulPrecision::NativeHalf,
        resources(),
    )
}
