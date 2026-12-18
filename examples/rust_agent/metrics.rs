//! Each segment loss is already divided by the number of targets in the batch.
use serde_json::{Value, json};

#[derive(Default)]
struct Objective {
    targets: u64,
    loss_sum: f64,
}

impl Objective {
    fn mean(&self) -> Option<f64> {
        (self.targets > 0).then(|| self.loss_sum / self.targets as f64)
    }
}

#[derive(Default)]
pub struct Metrics {
    causal: Objective,
    infill: Objective,
    positions: usize,
}

impl Metrics {
    pub fn add(&mut self, infill: bool, positions: usize, targets: u64, loss: f32, total: u64) {
        let group = if infill {
            &mut self.infill
        } else {
            &mut self.causal
        };
        self.positions += positions;
        group.targets += targets;
        group.loss_sum += f64::from(loss) * total as f64;
    }

    pub fn loss(&self) -> f64 {
        (self.causal.loss_sum + self.infill.loss_sum)
            / (self.causal.targets + self.infill.targets) as f64
    }

    pub fn record(&self, split: &str, step: usize, seconds: f64) -> Value {
        json!({
            "version":1, "split":split, "step":step, "seconds":seconds,
            "positions":self.positions, "loss":self.loss(),
            "causal_targets":self.causal.targets, "causal_loss":self.causal.mean(),
            "infill_targets":self.infill.targets, "infill_loss":self.infill.mean()
        })
    }
}

#[test]
fn aggregate_by_supervised_targets() {
    let mut m = Metrics::default();
    m.add(false, 64, 2, 0.5, 8);
    assert_eq!(m.record("train", 1, 0.1)["infill_loss"], Value::Null);
    m.add(true, 64, 5, 2.5, 8);
    m.add(true, 64, 1, 0.5, 8);
    assert!((m.loss() - 3.5).abs() < 1e-7);
    let record = m.record("validation", 2, 0.1);
    assert_eq!(record["positions"], 192);
    assert_eq!(record["causal_loss"], 2.0);
    assert_eq!(record["infill_loss"], 4.0);
}
