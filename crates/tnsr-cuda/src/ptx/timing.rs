//! Paired graph replay timing shared by schedule search and qualification.
//! The caller owns every allocation until the captures have been retired.
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaStream, sys};
use std::sync::Arc;

pub(super) fn graph_samples(
    stream: &Arc<CudaStream>,
    count: usize,
    rounds: usize,
    repeats: usize,
    warmups: usize,
    launch: impl Fn(usize) -> Result<()>,
) -> Result<Vec<Vec<f64>>> {
    ensure!(
        count > 0 && rounds > 0 && repeats > 0,
        "empty timing workload"
    );
    stream.synchronize()?;
    let mut captures = vec![];
    for i in 0..count {
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let recorded = (0..repeats).try_for_each(|_| launch(i));
        let ended = stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        recorded?;
        captures.push(ended?.context("empty timing graph")?);
    }
    for _ in 0..warmups {
        for graph in &captures {
            graph.launch()?;
        }
    }
    stream.synchronize()?;
    let mut samples = vec![vec![]; count];
    for round in 0..rounds {
        let mut order: Vec<_> = (0..count).collect();
        order.rotate_left((round / 2) % count);
        if round % 2 == 1 {
            order.reverse();
        }
        for i in order {
            let start = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            captures[i].launch()?;
            let end = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            let us = f64::from(start.elapsed_ms(&end)?) * 1000. / repeats as f64;
            ensure!(us.is_finite() && us > 0., "invalid timing");
            samples[i].push(us);
        }
    }
    stream.synchronize()?;
    Ok(samples)
}
