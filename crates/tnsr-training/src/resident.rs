//! Grouped Adam and AdamW state shared across training backends.
mod layout;
use anyhow::{Result, ensure};
pub use layout::{MomentStorage, ParameterSlot, ResidentLayout};

/// Adam hyperparameters for one parameter group. Arithmetic/state remain f32.
#[derive(Clone, Debug)]
pub struct AdamGroup {
    pub learning_rate: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub weight_decay: f32,
}
impl AdamGroup {
    pub fn new(learning_rate: f32) -> Self {
        Self {
            learning_rate,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.0,
        }
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.learning_rate.is_finite() && self.learning_rate >= 0.0,
            "invalid Adam learning rate"
        );
        ensure!(
            self.beta1.is_finite()
                && (0.0..1.0).contains(&self.beta1)
                && self.beta2.is_finite()
                && (0.0..1.0).contains(&self.beta2),
            "invalid Adam betas"
        );
        ensure!(
            self.epsilon.is_finite()
                && self.epsilon > 0.0
                && self.weight_decay.is_finite()
                && self.weight_decay >= 0.0,
            "invalid Adam epsilon/decay"
        );
        Ok(())
    }
}

/// Small status returned after an update; full gradients/moments are opt-in reads.
#[derive(Debug)]
pub struct ResidentStep {
    pub gradient_norm: f64,
    pub gradient_scale: f32,
    pub timestep: usize,
    pub kernel_launches: usize,
}

/// Explicitly downloaded Adam moments. For a Muon matrix `first` is its
/// velocity and `second` is empty.
#[derive(Debug, PartialEq)]
pub struct AdamMoments {
    pub first: Vec<f32>,
    pub second: Vec<f32>,
}

use anyhow::Context;
use std::{collections::BTreeMap, sync::Arc};
use tnsr_core::tensor::Parameter;

/// Deduplicate tied parameters in stable ID order before allocating optimizer state.
fn parameter_groups(
    parameters: Vec<(Parameter<f32>, usize)>,
    groups: &[AdamGroup],
) -> Result<BTreeMap<usize, (Parameter<f32>, usize)>> {
    ensure!(
        !parameters.is_empty() && !groups.is_empty(),
        "resident training requires parameters/groups"
    );
    for group in groups {
        group.validate()?;
    }
    let mut unique = BTreeMap::new();
    for (parameter, group) in parameters {
        ensure!(
            group < groups.len(),
            "parameter optimizer group is out of bounds"
        );
        if let Some((old, old_group)) = unique.get(&parameter.id()) {
            let old: &Parameter<f32> = old;
            ensure!(
                Arc::ptr_eq(&old.storage(), &parameter.storage()) && *old_group == group,
                "conflicting shared parameter identity/group"
            );
        } else {
            unique.insert(parameter.id(), (parameter, group));
        }
    }

    Ok(unique)
}

/// Host decisions shared by grouped Adam and AdamW for one accumulation interval.
#[derive(Debug)]
pub struct AdamUpdate {
    pub timestep: usize,
    pub gradient_norm: f64,
    pub gradient_scale: f32,
    exponent: i32,
}
impl AdamUpdate {
    pub fn new(timestep: usize, squared: f32, max_grad_norm: f32) -> Result<Self> {
        ensure!(
            max_grad_norm.is_finite() && max_grad_norm >= 0.,
            "invalid gradient norm limit"
        );
        ensure!(
            squared.is_finite() && squared >= 0.0,
            "nonfinite resident gradients/norm"
        );
        let norm = f64::from(squared).sqrt();
        let scale = if max_grad_norm > 0.0 {
            (f64::from(max_grad_norm) / (norm + 1e-6)).min(1.0) as f32
        } else {
            1.0
        };
        let next_step = timestep.checked_add(1).context("Adam timestep overflow")?;
        let exponent =
            i32::try_from(next_step).context("Adam bias-correction timestep exceeds i32")?;

        Ok(Self {
            timestep: next_step,
            gradient_norm: norm,
            gradient_scale: scale,
            exponent,
        })
    }
    /// Pack the group settings in the order consumed by resident update kernels.
    pub fn settings(&self, g: &AdamGroup) -> [f32; 10] {
        let exponent = self.exponent;
        let scale = self.gradient_scale;
        [
            g.learning_rate,
            g.beta1,
            g.beta2,
            1.0 - g.beta1,
            1.0 - g.beta2,
            1.0 - g.beta1.powi(exponent),
            1.0 - g.beta2.powi(exponent),
            g.epsilon,
            g.weight_decay,
            scale,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_parameters_have_one_state_and_one_group() -> Result<()> {
        let tied = Parameter::new(vec![1.0], vec![1]);
        let groups = [AdamGroup::new(0.1), AdamGroup::new(0.01)];
        let unique = parameter_groups(vec![(tied.clone(), 0), (tied.clone(), 0)], &groups)?;
        assert_eq!(unique.len(), 1);
        assert!(parameter_groups(vec![(tied.clone(), 0), (tied.clone(), 1)], &groups).is_err());
        assert!(parameter_groups(vec![(tied.clone(), 2)], &groups).is_err());
        let other = Parameter::new_with_id(tied.id(), vec![1.0], vec![1]);
        assert!(parameter_groups(vec![(tied, 0), (other, 0)], &groups).is_err());
        Ok(())
    }

    #[test]
    fn update_respects_clipping_bias_correction_and_setting_order() -> Result<()> {
        let group = AdamGroup {
            learning_rate: 0.01,
            beta1: 0.5,
            beta2: 0.75,
            epsilon: 1e-8,
            weight_decay: 0.1,
        };
        let update = AdamUpdate::new(1, 25., 2.)?;
        assert_eq!(update.timestep, 2);
        assert_eq!(update.gradient_norm, 5.);
        let scale = (2. / (5. + 1e-6_f64)) as f32;
        assert_eq!(
            update.settings(&group),
            [0.01, 0.5, 0.75, 0.5, 0.25, 0.75, 0.4375, 1e-8, 0.1, scale]
        );
        assert_eq!(AdamUpdate::new(0, 25., 0.)?.gradient_scale, 1.);
        assert!(AdamUpdate::new(usize::MAX, 0., 1.).is_err());
        assert!(AdamUpdate::new(0, f32::NAN, 1.).is_err());
        assert!(AdamUpdate::new(0, 1., -1.).is_err());
        Ok(())
    }
}
