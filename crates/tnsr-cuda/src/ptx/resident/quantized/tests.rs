use super::*;
use crate::graph::TensorGraph;
use crate::ptx::{PtxGraph, PtxTarget};
use crate::tile::{TileGraph, graph::TileRegionKernel};
use cudarc::driver::CudaContext;

#[test]
fn quantized_lowering_without_cuda() -> Result<()> {
    let mut tiles = TileGraph::from_graph(&TensorGraph::<f32>::new());
    for len in [1, 521, 768 * 2048] {
        for signed in [true, false] {
            for ir in [
                ir::encode(len, signed)?,
                ir::decode(len, signed)?,
                ir::check(len, signed)?,
            ] {
                ir.validate_layouts()?;
                let region_id = tiles.region_kernels.len();
                tiles
                    .region_kernels
                    .push(TileRegionKernel { region_id, ir });
            }
        }
    }
    tiles.optimize_indices()?;
    let mut target = PtxTarget::sm80();
    target.compute_capability = (8, 9);
    let ptx = PtxGraph::from(tiles).with_target(target).to_ptx();
    for opcode in [
        "div.rn.f32",
        "st.global.u8",
        "ld.global.s8",
        "ld.global.u8",
        "cvt.rni.s32.f32",
        "cvt.rn.f32.s32",
        "shfl.sync.bfly",
    ] {
        assert!(ptx.contains(opcode), "missing {opcode}");
    }
    assert!(!ptx.contains("div.approx"));
    Ok(())
}

#[test]
#[ignore = "requires CUDA hardware"]
fn quantized_codec_device_parity() -> Result<()> {
    let stream = CudaContext::new(0)?.new_stream()?;
    for kind in [MomentKind::First, MomentKind::Second] {
        let len = 521;
        let codec = MomentCodec::new(stream.clone(), len, kind)?;
        let mut dst = codec.alloc()?;
        let mut x = vec![0.; len];
        let mut output = stream.alloc_zeros::<f32>(len)?;
        assert_eq!(dst.download()?.decode(), x);
        let mut flag = stream.alloc_zeros::<f32>(1)?;
        for (i, v) in x[..256].iter_mut().enumerate() {
            *v = if kind == MomentKind::First {
                (i as f32 - 127.) * 0.5
            } else {
                i as f32 * 0.5
            };
        }
        x[255] = if kind == MomentKind::First {
            -127.
        } else {
            255.
        };
        x[512] = f32::MIN_POSITIVE;
        x[520] = 0.001;
        for _ in 0..2 {
            let expected = QuantizedMoment::encode(kind, &x)?;
            let values = stream.memcpy_stod(&x)?;
            codec.encode(&values.as_view(), &mut dst)?;
            codec.enqueue_check(&dst, &mut flag.as_view_mut())?;
            assert_eq!(stream.memcpy_dtov(&flag)?, [0.]);
            dst.check()?;
            assert_eq!(dst.storage_bytes(), expected.storage_bytes());
            assert_eq!(dst.download()?, expected);
            let restored = codec.upload(&expected)?;
            codec.decode(&restored, &mut output.as_view_mut())?;
            assert_eq!(stream.memcpy_dtov(&output)?, expected.decode());
            assert!(codec.encode(&values.slice(..len - 1), &mut dst).is_err());
            x.reverse();
        }
        for invalid in [
            f32::NAN,
            f32::INFINITY,
            f32::from_bits(1),
            if kind == MomentKind::Second {
                -1.
            } else {
                f32::NEG_INFINITY
            },
        ] {
            x.fill(0.);
            x[len - 1] = invalid;
            let values = stream.memcpy_stod(&x)?;
            codec.encode(&values.as_view(), &mut dst)?;
            codec.enqueue_check(&dst, &mut flag.as_view_mut())?;
            assert_ne!(stream.memcpy_dtov(&flag)?[0], 0.);
            assert!(dst.check().is_err());
        }
    }
    Ok(())
}

#[test]
fn fused_packed_adamw_assembles_offline() -> Result<()> {
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    let mut tiles = TileGraph::from_graph(&TensorGraph::<f32>::new());
    for len in [1, 256, 521, 768 * 2048] {
        let ir = ir::fused_adamw(len)?;
        ir.validate_layouts()?;
        tiles.region_kernels.push(TileRegionKernel {
            region_id: tiles.region_kernels.len(),
            ir,
        });
    }
    tiles.optimize_indices()?;
    let mut target = PtxTarget::sm80();
    target.compute_capability = (8, 9);
    let ptx = PtxGraph::from(tiles).with_target(target).to_ptx();
    for op in [
        "ld.global.s8",
        "ld.global.u8",
        "st.global.u8",
        "div.rn.f32",
        "sqrt.rn.f32",
        "mul.rn.f32",
        "shfl.sync.bfly",
        "cvt.rni.s32.f32",
    ] {
        assert!(ptx.contains(op), "missing {op}");
    }
    assert!(!ptx.contains("div.approx"));
    if let Some(bin) = std::env::var_os("TNSR_PTXAS") {
        let mut child = Command::new(bin)
            .args(["-arch=sm_89", "-v", "-o", "/dev/null", "-"])
            .stdin(Stdio::piped())
            .spawn()?;
        child.stdin.take().unwrap().write_all(ptx.as_bytes())?;
        assert!(child.wait()?.success());
    }
    Ok(())
}
