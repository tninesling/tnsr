//! FP32 CPU projections for evaluation. Pack adjacent outputs together so the
//! compiler can vectorize across outputs without changing dot product order.
const LANES: usize = 8;
type Tile = [f32; LANES];

pub(super) struct Linear {
    input: usize,
    output: usize,
    packed: Vec<Tile>,
}

impl Linear {
    pub fn new(weight: &[f32], input: usize) -> Self {
        let output = weight.len() / input;
        let mut packed = vec![[0.; LANES]; output.div_ceil(LANES) * input];
        for (src, block) in weight.chunks(input * LANES).zip(packed.chunks_mut(input)) {
            for (i, row) in src.chunks_exact(input).enumerate() {
                for (&x, col) in row.iter().zip(block.iter_mut()) {
                    col[i] = x;
                }
            }
        }
        Self {
            input,
            output,
            packed,
        }
    }

    pub fn project(&self, x: &[f32]) -> Vec<f32> {
        let rows = x.len() / self.input;
        let mut result = vec![0.; rows * self.output];
        // Reuse each block of weights across the prompt. After prefill only
        // one row is needed, regardless of how long the prefix is.
        for (i, weights) in self.packed.chunks_exact(self.input).enumerate() {
            let start = i * LANES;
            let len = LANES.min(self.output - start);
            let mut r = 0;
            while r + 4 <= rows {
                let x0 = &x[r * self.input..];
                let mut accum = [[0.; LANES]; 4];
                for (j, w) in weights.iter().enumerate() {
                    for (k, sum) in accum.iter_mut().enumerate() {
                        let a = x0[k * self.input + j];
                        for lane in 0..LANES {
                            sum[lane] += a * w[lane];
                        }
                    }
                }
                for sum in accum {
                    let offset = r * self.output + start;
                    result[offset..offset + len].copy_from_slice(&sum[..len]);
                    r += 1;
                }
            }
            for row in x[r * self.input..].chunks_exact(self.input) {
                let mut sum = [0.; LANES];
                for (&a, w) in row.iter().zip(weights) {
                    for lane in 0..LANES {
                        sum[lane] += a * w[lane];
                    }
                }
                let offset = r * self.output + start;
                result[offset..offset + len].copy_from_slice(&sum[..len]);
                r += 1;
            }
        }
        result
    }
}
