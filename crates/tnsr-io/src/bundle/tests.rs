use super::*;
use crate::{TensorMap, TensorView};
use serde_json::{Value, json};
use tempfile::tempdir;
use tnsr_core::parameters::NamedParameters;

fn fixture() -> Result<Bundle> {
    let mut parameters = NamedParameters::default();
    parameters.insert("a".into(), vec![1.], vec![1], "policy".into())?;
    parameters.insert("b".into(), vec![2.], vec![1], "value".into())?;
    parameters.insert_alias("tied".into(), "a")?;
    let mut model = Snapshot::capture(&parameters)?;
    model.layout.order = vec!["b".into(), "a".into()];
    let optimizer = Snapshot {
        tensors: TensorMap::from([(
            "words".into(),
            TensorView::from_u32(vec![1], &[0xff008001])?,
        )]),
        layout: Layout {
            groups: BTreeMap::from([("words".into(), "policy".into())]),
            ..Layout::default()
        },
    };
    Ok(Bundle {
        application: "test".into(),
        model,
        config: json!({"width": 1}),
        optimizer: Some(optimizer),
        state: Some(json!({"version": 2, "seed": u64::MAX, "rate": 0.00034})),
    })
}

#[test]
fn exact_layout_and_provenance_are_distinct_from_resume() -> Result<()> {
    let root = tempdir()?;
    let path = root.path().join("training");
    let mut bundle = fixture()?;
    bundle.publish(&path)?;
    assert!(Bundle::resume(&path, "other").is_err());
    let loaded = Bundle::resume(&path, "test")?;
    assert_eq!(loaded.config, bundle.config);
    assert_eq!(loaded.state, bundle.state);
    assert_eq!(loaded.model.layout, bundle.model.layout);
    assert_eq!(
        loaded.optimizer.unwrap().tensors["words"].to_u32()?,
        [0xff008001]
    );
    let model = loaded.model.load_weights()?;
    assert_eq!(model.get("a", &[1])?.id(), model.get("tied", &[1])?.id());

    let weights = root.path().join("weights");
    bundle.optimizer = None;
    bundle.publish(&weights)?;
    assert_eq!(Bundle::open(&weights)?.state, bundle.state);
    assert!(Bundle::resume(&weights, "test").is_err());
    Ok(())
}

#[test]
fn rejects_swaps_mixed_layouts_and_incomplete_generations() -> Result<()> {
    let root = tempdir()?;
    let path = root.path().join("training");
    fixture()?.publish(&path)?;
    for name in [MODEL, CONFIG, OPTIMIZER, STATE, DESCRIPTOR, CHECKSUM] {
        let file = path.join(name);
        let mut bytes = fs::read(&file)?;
        fs::remove_file(&file)?;
        assert!(Bundle::open(&path).is_err(), "missing {name}");
        bytes[0] ^= 1;
        fs::write(&file, &bytes)?;
        assert!(Bundle::open(&path).is_err(), "corrupt {name}");
        bytes[0] ^= 1;
        fs::write(file, bytes)?;
    }
    fs::write(path.join("manifest.json"), b"{}")?;
    assert!(Bundle::open(&path).is_err());
    fs::remove_file(path.join("manifest.json"))?;
    let mut other = fixture()?;
    other.config = json!({"width": 2});
    let second = root.path().join("other");
    other.publish(&second)?;
    fs::copy(second.join(CONFIG), path.join(CONFIG))?;
    assert!(Bundle::open(&path).is_err());
    #[cfg(unix)]
    {
        // Even a symlink to the original payload is not a bundle member.
        fs::remove_file(path.join(CONFIG))?;
        fs::write(
            root.path().join(CONFIG),
            serde_json::to_vec(&fixture()?.config)?,
        )?;
        std::os::unix::fs::symlink(root.path().join(CONFIG), path.join(CONFIG))?;
        assert!(Bundle::open(&path).is_err());
    }
    Ok(())
}

#[test]
fn rejects_bad_metadata_even_when_rehashed() -> Result<()> {
    let root = tempdir()?;
    let path = root.path().join("step");
    fixture()?.publish(&path)?;
    let original = fs::read_to_string(path.join(DESCRIPTOR))?;
    let reject = |bytes: &[u8]| -> Result<()> {
        fs::write(path.join(DESCRIPTOR), bytes)?;
        fs::write(path.join(CHECKSUM), sha256(bytes))?;
        assert!(Bundle::open(&path).is_err());
        Ok(())
    };
    for (pointer, change) in [
        ("/schema", json!("future")),
        ("/kind", json!("weights")),
        ("/files/config.json/length", json!(0)),
        ("/model/groups", json!({"a": "policy"})),
        ("/optimizer", Value::Null),
    ] {
        let mut descriptor: Value = serde_json::from_str(&original)?;
        *descriptor.pointer_mut(pointer).unwrap() = change;
        reject(&serde_json::to_vec(&descriptor)?)?;
    }
    reject(original.replace(CONFIG, "../config.json").as_bytes())?;
    reject(
        original
            .replace(r#""a":"policy""#, r#""a":"policy","a":"policy""#)
            .as_bytes(),
    )?;
    assert!(json::parse(br#"{"settings":[{"seed":1,"\u0073eed":2}]}"#).is_err());
    Ok(())
}

#[test]
fn failed_publications_clean_only_their_staging_and_never_replace() -> Result<()> {
    let root = tempdir()?;
    let prior = root.path().join("prior");
    let next = root.path().join("next");
    let bundle = fixture()?;
    bundle.publish(&prior)?;
    let unrelated = root.path().join(".tnsr-other.tmp");
    fs::create_dir(&unrelated)?;
    assert!(bundle.publish(&prior).is_err());
    let cancelled = publish_with(&next, |stage| {
        fs::write(stage.join(MODEL), b"partial")?;
        anyhow::bail!("cancelled")
    });
    assert_eq!(cancelled.unwrap_err().root_cause().to_string(), "cancelled");
    let damaged = publish_with(&next, |stage| {
        bundle.write(stage)?;
        fs::write(stage.join(STATE), b"truncated")?;
        Ok(())
    });
    assert!(damaged.is_err());
    assert!(!next.exists());
    // Another creator wins between the initial existence check and rename.
    // A plain POSIX rename could silently overwrite this empty directory.
    let race = publish_with(&next, |stage| {
        bundle.write(stage)?;
        fs::create_dir(&next)?;
        Ok(())
    });
    assert!(race.is_err());
    assert_eq!(fs::read_dir(next)?.count(), 0);
    assert!(unrelated.exists());
    assert_eq!(fs::read_dir(root.path())?.count(), 3);
    assert_eq!(Bundle::resume(&prior, "test")?.state, bundle.state);
    Ok(())
}
