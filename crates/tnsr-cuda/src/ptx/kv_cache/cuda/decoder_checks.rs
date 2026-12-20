//! Internal cross-crate checks. These exercise compiled storage without
//! exposing device pointers or individual kernel launch APIs to callers.
use super::*;
impl CudaDecoder {
    pub fn check_workspace(&self) -> usize {
        assert_eq!(self.compiled.len(), 1);
        let compiled = &self.compiled[&1];
        assert_eq!(
            compiled
                .kernels
                .iter()
                .filter(|k| k.label == "decoder generated scan")
                .count(),
            2
        );
        assert!(!compiled.feeds.contains_key("mask"));
        compiled._programs.iter().map(Program::bytes).sum::<usize>()
            + compiled
                ._storage
                .iter()
                .map(|b| {
                    let binding = crate::ptx::linear::program::binding(b, &self.stream);
                    binding.len * binding.dtype.size_bytes()
                })
                .sum::<usize>()
            + compiled
                ._constants
                .iter()
                .map(|b| b.len() * 4)
                .sum::<usize>()
            + compiled.output.len() * 4
    }

    pub fn check_bf16_cache(&self) {
        assert!(
            self.cache
                .values()
                .all(|buffer| matches!(buffer, Buffer::BF16(_)))
        );
        let bytes: usize = self
            .cache
            .values()
            .map(|b| {
                let x = crate::ptx::linear::program::binding(b, &self.stream);
                x.len * x.dtype.size_bytes()
            })
            .sum();
        assert_eq!(bytes, 2 * 2 * 2 * 32 * 64 * 2);
        assert!(self.compiled[&16].split.is_empty());
        assert_eq!(
            self.compiled[&16]
                .kernels
                .iter()
                .filter(|k| k.label == "decoder tensor-core prefill")
                .count(),
            2
        );
    }
}
