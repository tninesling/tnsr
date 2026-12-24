//! Device-resident Nesterov momentum and Newton–Schulz orthogonalization.
//! All launches share the resident stream. Only scalar hyperparameters cross
//! the host boundary. Weights and velocity remain unpublished until the parent
//! optimizer checks all health partials, including its AdamW groups.
mod plan;

use super::kernels::Kernels;
use crate::ptx::PtxTarget;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DeviceSlice, PushKernelArg,
};
use plan::Plan;
use std::{collections::HashMap, sync::Arc};
use tnsr_cuda_kernels::optimizer::{HEALTH_GROUP_SIZE, muon::SETTINGS};
use tnsr_training::muon::{COEFFICIENTS, EPSILON};

struct Matrix {
    plan: Plan,
    settings: CudaSlice<f32>,
    host: Option<[f32; SETTINGS]>,
}

pub(super) struct MuonWorkspace {
    stream: Arc<CudaStream>,
    functions: Vec<CudaFunction>,
    matrices: HashMap<(usize, usize), Matrix>,
    x: CudaSlice<f32>,
    next: CudaSlice<f32>,
    gram: CudaSlice<f32>,
    poly: CudaSlice<f32>,
    partials: CudaSlice<f32>,
    scratch: CudaSlice<f32>,
}

impl MuonWorkspace {
    pub(super) fn new(stream: Arc<CudaStream>, shapes: &[(usize, usize)]) -> Result<Self> {
        ensure!(!shapes.is_empty(), "Muon requires at least one matrix");
        let target = PtxTarget::from_context(stream.context())?;
        let mut ir = Vec::new();
        let mut matrices = HashMap::new();
        let mut max_len = 0;
        let mut max_gram = 0;
        for &(rows, cols) in shapes {
            if matrices.contains_key(&(rows, cols)) {
                continue;
            }
            let plan = Plan::build(target, &mut ir, rows, cols)?;
            matrices.insert(
                (rows, cols),
                Matrix {
                    plan,
                    settings: stream.alloc_zeros(SETTINGS)?,
                    host: None,
                },
            );
            max_len = max_len.max(rows * cols);
            max_gram = max_gram.max(rows.min(cols).pow(2));
        }
        let compiled = Kernels::compile(stream.context(), ir)?;
        let functions = compiled
            .names
            .iter()
            .map(|n| compiled.module.load_function(n))
            .collect::<Result<_, _>>()?;
        let blocks = max_len.div_ceil(HEALTH_GROUP_SIZE);
        Ok(Self {
            functions,
            matrices,
            x: stream.alloc_zeros(max_len)?,
            next: stream.alloc_zeros(max_len)?,
            gram: stream.alloc_zeros(max_gram)?,
            poly: stream.alloc_zeros(max_gram)?,
            partials: stream.alloc_zeros(blocks)?,
            scratch: stream.alloc_zeros(blocks.div_ceil(HEALTH_GROUP_SIZE))?,
            stream,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn update(
        &mut self,
        rows: usize,
        cols: usize,
        gradient: &CudaView<'_, f32>,
        velocity: &CudaView<'_, f32>,
        weight: &CudaSlice<f32>,
        next_velocity: &mut CudaViewMut<'_, f32>,
        next_weight: &mut CudaSlice<f32>,
        health: &mut CudaViewMut<'_, f32>,
        clip_scale: f32,
        momentum: f32,
        steps: usize,
        lr: f32,
        weight_decay: f32,
        update_scale: f32,
    ) -> Result<usize> {
        let matrix = self
            .matrices
            .get_mut(&(rows, cols))
            .context("unplanned Muon shape")?;
        let len = rows * cols;
        ensure!(
            gradient.len() == len
                && velocity.len() == len
                && weight.len() == len
                && next_velocity.len() == len
                && next_weight.len() == len
                && health.len() == len.div_ceil(HEALTH_GROUP_SIZE),
            "Muon binding length mismatch"
        );
        let stream = &self.stream;
        for owner in [
            gradient.stream(),
            velocity.stream(),
            weight.stream(),
            next_velocity.stream(),
            next_weight.stream(),
            health.stream(),
        ] {
            ensure!(
                Arc::ptr_eq(owner.context(), stream.context()),
                "Muon binding context mismatch"
            );
        }
        ensure!(
            (1..=16).contains(&steps)
                && (0.0..1.0).contains(&momentum)
                && (0.0..=1.0).contains(&clip_scale)
                && lr >= 0.
                && weight_decay >= 0.
                && update_scale > 0.,
            "invalid Muon settings"
        );
        let [a, b, c] = COEFFICIENTS;
        let host = [
            clip_scale,
            momentum,
            EPSILON,
            1. - lr * weight_decay,
            lr * update_scale,
            a,
            b,
            c,
        ];
        ensure!(
            host.iter().all(|x| x.is_finite()),
            "nonfinite Muon settings"
        );
        if matrix.host != Some(host) {
            stream.memcpy_htod(&host, &mut matrix.settings)?;
            matrix.host = Some(host);
        }

        let settings = &matrix.settings;
        let plan = &matrix.plan;
        let mut launches = 0;
        // SAFETY: each typed argument list below matches the Tile IR construction
        // in Plan::build. The plan bounds all reads and writes by this shape,
        // or by its smaller Gram extent. All scratch has capacity for the
        // largest registered shape. Swaps only exchange references, so each
        // kernel has disjoint inputs and outputs except for the elementwise
        // in-place multiply/add on a unique product buffer.
        macro_rules! run {
            ($kernel:expr, $($arg:expr),+ $(,)?) => {{
                let op = $kernel;
                let mut launch = stream.launch_builder(&self.functions[op.id]);
                $(launch.arg($arg);)+
                unsafe { launch.launch(op.config) }.context("launch Muon kernel")?;
                launches += 1;
            }};
        }
        let mut partials = &mut self.partials;
        let mut scratch = &mut self.scratch;
        run!(
            plan.direction,
            gradient,
            velocity,
            settings,
            &mut *next_velocity,
            &mut self.next,
            &mut *partials
        );
        for sum in &plan.sums {
            run!(sum, &*partials, &mut *scratch);
            std::mem::swap(&mut partials, &mut scratch);
        }
        let mut x = &mut self.x;
        let mut next = &mut self.next;
        run!(plan.normalize, &*next, &*partials, settings, &mut *x);
        for _ in 0..steps {
            run!(plan.gram, &*x, &*x, &mut self.gram);
            run!(plan.square, &self.gram, &self.gram, &mut self.poly);
            run!(plan.polynomial, &self.gram, settings, &mut self.poly);
            if rows > cols {
                run!(plan.project, &*x, &self.poly, &mut *next);
            } else {
                run!(plan.project, &self.poly, &*x, &mut *next);
            }
            run!(plan.iterate, &*x, settings, &mut *next);
            std::mem::swap(&mut x, &mut next);
        }
        let staged = next_velocity.as_view();
        run!(
            plan.finish,
            weight,
            &*x,
            &staged,
            &*partials,
            settings,
            next_weight,
            health
        );
        Ok(launches)
    }
}

#[cfg(test)]
mod tests;
