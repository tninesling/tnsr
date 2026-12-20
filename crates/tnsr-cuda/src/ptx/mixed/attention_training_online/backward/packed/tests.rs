use super::*;
use half::bf16;

fn tree_value(tree: &Join, region: &QkvGradPack, window: usize, active: f32, root: bool) -> f32 {
    match tree {
        Join::Input(i) => {
            if region.inputs[*i].window == window {
                active
            } else {
                0.0
            }
        }
        Join::Add(a, b) => {
            let sum = tree_value(a, region, window, active, false)
                + tree_value(b, region, window, active, false);
            if root {
                sum
            } else {
                bf16::from_f32(sum).to_f32()
            }
        }
    }
}
#[test]
fn packed_backward_keeps_mma_async_prefix_and_explicit_transpose_phases() -> Result<()> {
    for batch in [8, 16, 32] {
        let shape = Shape::new(batch, 8)?;
        let (region, raw) = fixture(shape)?;

        let pack = qkv_grad_pack::diagnostic_ir(&region, &raw)?;
        assert_eq!(pack.params.len(), 4);
        for layout in [ReadLayout::HeadMajor, ReadLayout::SequenceMajor] {
            let old_q =
                super::super::d_query_ir_with_transport(shape, layout, layout, Transport::Async16)?;
            let q = dquery_ir(shape, layout, &region)?;
            assert_eq!(
                format!("{:?}", &old_q.body.stmts[1..old_q.body.stmts.len() - 1]),
                format!("{:?}", &q.body.stmts[2..q.body.stmts.len() - 1])
            );
            let old_k = super::super::d_key_value_ir_with_transport(
                shape,
                layout,
                layout,
                Transport::Async16,
            )?;
            let kv = dkeyvalue_ir(shape, layout, &region)?;
            let before = old_k.body.stmts.len() - 7;
            assert_eq!(
                format!("{:?}", &old_k.body.stmts[1..before]),
                format!("{:?}", &kv.body.stmts[3..before + 2])
            );
            let tail = &kv.body.stmts[before + 2..];
            assert_eq!(tail.len(), 9);
            assert!(matches!(tail[0], Stmt::ConvertLayout { .. }));
            for i in [1, 3, 5, 7] {
                assert!(matches!(tail[i], Stmt::Barrier));
            }
            assert!(matches!(tail[6], Stmt::ConvertLayout { .. }));
            assert_eq!(
                kv.params
                    .iter()
                    .filter(|p| !p.is_input)
                    .map(|p| p.name.as_str())
                    .collect::<Vec<_>>(),
                vec!["packed_gradient"]
            );
            assert_eq!(q.shared_mem_bytes, SHARED_BYTES);
            assert_eq!(kv.shared_mem_bytes, SHARED_BYTES);
            q.validate_layouts()?;
            kv.validate_layouts()?;
        }
    }
    Ok(())
}
#[test]
fn packed_backward_preserves_pad_join_rounds_and_rejects_wrong_windows() -> Result<()> {
    let shape = Shape::new(8, 8)?;
    let (mut region, _) = fixture(shape)?;
    for bits in 0..=u16::MAX {
        let raw = bf16::from_bits(bits);
        let checkpoint = raw.to_f32();
        for window in 0..3 {
            // Baseline raw BF16 load, then the pack's BF16 pad cast.
            let old_pad = bf16::from_f32(checkpoint).to_f32();
            let old = bf16::from_f32(tree_value(&region.tree, &region, window, old_pad, true));
            // Candidate F32 accumulator is first rounded to the removed raw
            // checkpoint, then rounded AGAIN at the original padded cast.
            let new_pad = bf16::from_f32(bf16::from_f32(checkpoint).to_f32()).to_f32();
            let new = bf16::from_f32(tree_value(&region.tree, &region, window, new_pad, true));
            assert!((old.is_nan() && new.is_nan()) || old.to_bits() == new.to_bits());
            if bits == 0x8000 {
                assert_eq!(old.to_bits(), 0, "zero Add boundary must canonicalize -0");
            }
        }
    }
    region.inputs[0].window = region.inputs[1].window;

    assert!(dquery_ir(shape, ReadLayout::HeadMajor, &region).is_err());
    assert!(dkeyvalue_ir(shape, ReadLayout::HeadMajor, &region).is_err());
    Ok(())
}

#[test]
#[ignore = "manual CPU-only five-module PTX identities; requires retained leaf goldens"]
fn packed_backward_all_bh_complete_qualified_ptx_goldens_cpu_only() -> Result<()> {
    use crate::{
        ptx::{PtxGraph, PtxTarget},
        tile::{TileGraph, TileIR},
    };
    fn source(ir: TileIR) -> Result<String> {
        let mut tiles = TileGraph::from_graph(&TensorGraph::<f32>::new());
        tiles
            .region_kernels
            .push(crate::tile::graph::TileRegionKernel { region_id: 0, ir });
        tiles.optimize_indices()?;
        Ok(PtxGraph::from(tiles)
            .with_target(PtxTarget {
                compute_capability: (8, 9),
                ..PtxTarget::sm80()
            })
            .to_ptx())
    }
    let goldens = std::path::PathBuf::from(
        std::env::var_os("TNSR_ONLINE_PACKED_GOLDENS")
            .context("retained leaf-v1 PTX golden directory required")?,
    );
    for batch in [8, 16, 32] {
        let shape = Shape::new(batch, 8)?;
        let (region, _) = fixture(shape)?;
        let layout = ReadLayout::SequenceMajor;
        let modules = [
            (
                "packed-forward.ptx",
                super::super::super::forward::ir_with_transport(shape, layout, Transport::Async16)?,
            ),
            (
                "packed-old-dquery.ptx",
                super::super::d_query_ir_with_transport(shape, layout, layout, Transport::Async16)?,
            ),
            (
                "packed-old-dkeyvalue.ptx",
                super::super::d_key_value_ir_with_transport(
                    shape,
                    layout,
                    layout,
                    Transport::Async16,
                )?,
            ),
            (
                "packed-packed-dquery.ptx",
                dquery_ir(shape, layout, &region)?,
            ),
            (
                "packed-packed-dkeyvalue.ptx",
                dkeyvalue_ir(shape, layout, &region)?,
            ),
        ];
        for (name, ir) in modules {
            assert_eq!(
                source(ir)?,
                std::fs::read_to_string(goldens.join(name))?,
                "qualified complete PTX changed for BH{} / {name}",
                shape.bh()
            );
        }
    }
    Ok(())
}
