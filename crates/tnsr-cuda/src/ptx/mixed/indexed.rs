//! Bind an indexed region to the actual physical storage chosen by earlier kernels.
use super::*;
use crate::tile::indexed_fusion::{self, Op};
use tnsr_compiler::indexed::Region;
impl MixedExecutor {
    pub(super) fn indexed(
        &mut self,
        node: NodeIndex,
        shape: &[usize],
        region: &Region,
    ) -> Result<()> {
        let mut program = region.program.clone();
        let mut pointers = Vec::new();
        for op in &mut program.ops {
            if let Op::Input(slot) = op {
                let value = self
                    .values
                    .get(&slot.node)
                    .context("indexed operand unavailable")?;
                ensure!(
                    slot.tensor.shape == value.view.shape,
                    "indexed input shape mismatch"
                );
                slot.tensor = value.view.clone();
                slot.tensor.dtype = value.binding.dtype;
                slot.source_shape = value.source_shape.clone();
                pointers.push(value.binding.pointer);
            }
        }
        let (ir, extent) = indexed_fusion::lower(&program, region.dtype)?;
        let shared_mem_bytes = u32::try_from(ir.shared_mem_bytes)?;
        let mut tiles = TileGraph::from_graph(&TensorGraph::<f32>::new());
        tiles.region_kernels = vec![crate::tile::graph::TileRegionKernel { region_id: 0, ir }];
        tiles.optimize_indices()?;
        let graph =
            PtxGraph::from(tiles).with_target(PtxTarget::from_context(self.stream.context())?);
        let name = graph
            .region_kernel_name(0)
            .context("indexed kernel absent")?;
        let module = self
            .stream
            .context()
            .load_module(Ptx::from_src(graph.to_ptx()))?;
        let (_, output) = self.alloc(node, shape.to_vec(), region.dtype)?;
        pointers.push(output.binding.pointer);
        let threads = indexed_fusion::THREADS as u32;
        self.kernels.push(Kernel {
            owner: Some(node),
            label: format!(
                "indexed fusion {:?} ops={} inputs={} shape={shape:?}",
                region.dtype,
                program.ops.len(),
                region.inputs.len()
            ),
            function: module.load_function(name)?,
            config: LaunchConfig {
                grid_dim: (u32::try_from(extent)?.div_ceil(threads), 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes,
            },
            pointers,
            zero_before: None,
        });
        self.values.insert(node, output);
        Ok(())
    }
}
