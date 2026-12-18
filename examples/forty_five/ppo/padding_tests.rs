use super::*;
use serde_json::Value;
use std::path::Path;

fn compare(actual: &Value, expected: &Value) {
    for (name, v) in expected["metrics"].as_object().unwrap() {
        let delta = actual["metrics"][name].as_f64().unwrap() - v.as_f64().unwrap();
        assert!(delta.abs() < 3e-6, "metric {name}: {delta}");
    }
    for field in ["gradient_norm_before_clip", "gradient_scale"] {
        let reference = expected[field].as_f64().unwrap();
        let delta = actual[field].as_f64().unwrap() - reference;
        // The fixture's pre-clipping norm exceeds 3000. Use a relative bound
        // there, while checking every clipped gradient element absolutely.
        assert!(
            delta.abs() < 2e-6 * reference.abs().max(1.),
            "{field}: {delta}"
        );
    }
    for (name, vs) in expected["gradients"].as_object().unwrap() {
        let a = actual["gradients"][name].as_array().unwrap();
        let b = vs.as_array().unwrap();
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            let delta = x.as_f64().unwrap() - y.as_f64().unwrap();
            assert!(delta.abs() < 2e-6, "gradient {name}: {delta}");
        }
    }
}

fn check(fixture: &str, global: bool) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples/forty_five/fixtures")
        .join(fixture);
    let data: Value =
        serde_json::from_slice(&std::fs::read(dir.join("ppo.json")).unwrap()).unwrap();
    let batch: Batch = serde_json::from_value(data["batch"].clone()).unwrap();
    let mut settings: Settings = serde_json::from_value(data["settings"].clone()).unwrap();
    settings.global_bid_mean = global;
    settings.pad_microbatches = true;
    assert_eq!(settings.microbatch, 3);
    let mut baseline = settings.clone();
    baseline.pad_microbatches = false;
    // The legacy bid penalty depends on the partition. Padding must preserve
    // that behavior too. Global bid weighting is checked against one full batch.
    if global {
        baseline.microbatch = batch.actions.len();
    }
    let reference = Model::load(&dir).unwrap();
    let padded = Model::load(&dir).unwrap();
    let mut trainer = Trainer::new(&settings, "cpu".into()).unwrap();
    let mut unpadded = Trainer::new(&baseline, "cpu".into()).unwrap();

    // Two clustered bids, a single bid replicated in padding, no bids, and an
    // exact multiple. Reuse the same optimizer and graph across all four steps.
    for (step, (start, end)) in [(0, 7), (0, 1), (2, 7), (0, 6)].into_iter().enumerate() {
        let rows = batch.slice(&Chunk {
            start,
            end,
            width: end - start,
        });
        let expected = unpadded.step(&reference, &rows, &baseline, true).unwrap();
        let actual = trainer.step(&padded, &rows, &settings, true).unwrap();
        compare(&actual, &expected);
        assert_eq!(actual["compiled_shapes"], 1);
        assert_eq!(actual["new_shapes"], usize::from(step == 0));
        assert_eq!(actual["padded_rows"], [2, 2, 1, 0][step]);
        if start == 2 {
            assert_eq!(actual["metrics"]["bid_anchor_kl"], 0.);
        }
    }
    let mut changed = settings.clone();
    changed.pad_microbatches = false;
    assert!(trainer.step(&padded, &batch, &changed, false).is_err());
    changed = settings;
    changed.global_bid_mean = !global;
    assert!(trainer.step(&padded, &batch, &changed, false).is_err());
}

#[test]
fn padded_ppo_reuses_one_graph_and_matches_full_batch() {
    check("tiny", true);
    check("tiny-separate", true);
}

#[test]
fn padded_ppo_keeps_legacy_per_chunk_bid_penalty() {
    check("tiny", false);
}
