//! Persistent hints, never executable artifacts. The only accepted contents
//! are one of the current candidate tokens or the incumbent token.
use super::*;
use std::{
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

// Bump for changes to timing, admission or parity policy. PTX changes, shape,
// hardware and the ordered candidate set invalidate entries automatically.
const POLICY: &str = "tnsr-mixed-v1";

pub(super) struct Device {
    target: PtxTarget,
    uuid: [std::ffi::c_char; 16],
    driver: i32,
}

impl Device {
    pub(super) fn query(stream: &CudaStream, target: PtxTarget) -> Result<Self> {
        let uuid = stream.context().uuid()?.bytes;
        let mut driver = 0;
        // SAFETY: the initialized context provides the CUDA driver. The
        // caller-owned integer stays writable through this synchronous call.
        unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut driver).result()? };
        Ok(Self {
            target,
            uuid,
            driver,
        })
    }
}

pub(super) struct Entry {
    path: PathBuf,
    key: u128,
    count: usize,
}

impl Entry {
    pub(super) fn new(
        directory: &Path,
        device: Device,
        key: &Key,
        launch: LaunchConfig,
        bindings: &[Binding],
        candidates: &[Candidate],
    ) -> Self {
        let Device {
            target,
            uuid,
            driver,
        } = device;
        let abi: Vec<_> = bindings.iter().map(|b| (b.len, b.dtype)).collect();
        let alternatives: Vec<_> = candidates
            .iter()
            .map(|c| (&c.entry, c.config, fingerprint(c.source.as_bytes())))
            .collect();
        let key = fingerprint(
            format!(
                "{POLICY} {target:?} {uuid:?} {driver} {key:?} {launch:?} {abi:?} {alternatives:?}"
            )
            .as_bytes(),
        );
        Self {
            path: directory.join(format!("{POLICY}-{key:032x}.choice")),
            key,
            count: candidates.len(),
        }
    }

    // Corruption detection, not authentication. Even a fabricated token can
    // only suggest a locally generated kernel subject to fresh parity checks.
    fn token(&self, slot: usize) -> [u8; 16] {
        fingerprint(format!("{:032x}:{slot}", self.key).as_bytes()).to_le_bytes()
    }

    fn load(&self) -> Option<usize> {
        let meta = fs::symlink_metadata(&self.path).ok()?;
        if !meta.is_file() || meta.len() != 16 {
            return None;
        }
        let mut bytes = [0; 16];
        fs::File::open(&self.path)
            .ok()?
            .read_exact(&mut bytes)
            .ok()?;
        (0..=self.count).find(|&i| self.token(i) == bytes)
    }

    fn save(&self, slot: usize) -> io::Result<()> {
        let directory = self.path.parent().ok_or(io::ErrorKind::InvalidInput)?;
        fs::create_dir_all(directory)?;
        let mut file = tempfile::NamedTempFile::new_in(directory)?;
        file.write_all(&self.token(slot))?;
        file.persist(&self.path)?;
        Ok(())
    }
    fn publish(&self, complete: bool, trial: &mut measure::Trial) {
        trial.report.push_str(" disk=miss");
        if complete && trial.measured {
            let slot = trial.choice.as_ref().map_or(0, |c| c.slot);
            if self.save(slot).is_err() {
                trial.report.push_str(" write=failed");
            }
        } else {
            trial.report.push_str(" write=skipped");
        }
    }
}

pub(super) fn select(
    entry: Option<&Entry>,
    stream: &Arc<CudaStream>,
    kernel: &Kernel,
    candidates: &[Candidate],
    bindings: &[Binding],
    inputs: usize,
) -> Result<(Option<Choice>, String)> {
    if let Some(slot) = entry.and_then(Entry::load) {
        if slot == 0 {
            return Ok((None, "retained disk=hit".into()));
        }
        if let Ok(Some(choice)) = candidates[slot - 1].load(stream, slot) {
            let trial = measure::pick(stream, kernel, vec![choice], bindings, inputs, true)?;
            if trial.choice.is_some() {
                return Ok((trial.choice, format!("{} disk=hit", trial.report)));
            }
        }
    }

    // A driver failure while loading an alternative is potentially transient.
    // Preserve the old best-effort search but never persist a partial result.
    let mut complete = true;
    let mut choices = vec![];
    for (i, candidate) in candidates.iter().enumerate() {
        match candidate.load(stream, i + 1) {
            Ok(Some(c)) => choices.push(c),
            Ok(None) => {} // compiled, outside the resource budget
            Err(_) => complete = false,
        }
    }
    let mut trial = measure::pick(stream, kernel, choices, bindings, inputs, false)?;
    if let Some(entry) = entry {
        entry.publish(complete, &mut trial);
    }
    Ok((trial.choice, trial.report))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device() -> Device {
        Device {
            target: PtxTarget::sm80(),
            uuid: [42; 16],
            driver: 12090,
        }
    }

    const CONFIG: LaunchConfig = LaunchConfig {
        block_dim: (32, 2, 1),
        grid_dim: (8, 1, 1),
        shared_mem_bytes: 0,
    };

    fn candidate(source: &str) -> Candidate {
        Candidate {
            source: source.into(),
            entry: "matmul".into(),
            config: CONFIG,
            description: "same label".into(),
        }
    }

    #[test]
    fn key_tracks_device_abi_program_and_ordered_candidates_but_ignores_pointers() {
        let binding = Binding {
            pointer: 0,
            len: 4096,
            dtype: DType::BF16,
        };
        let id = |device, rows, source: &str, config, b, alternatives: &[Candidate]| {
            Entry::new(
                Path::new("unused"),
                device,
                &Key::Rows(source.into(), rows),
                config,
                &[b],
                alternatives,
            )
            .key
        };
        let mut alternatives = [candidate("first"), candidate("second")];
        let key = id(device(), 16, "base", CONFIG, binding, &alternatives);
        assert_eq!(
            key,
            id(
                device(),
                16,
                "base",
                CONFIG,
                Binding {
                    pointer: 16,
                    ..binding
                },
                &alternatives
            )
        );
        for changed in [
            Device {
                driver: 13000,
                ..device()
            },
            Device {
                uuid: [0; 16],
                ..device()
            },
            Device {
                target: PtxTarget {
                    multiprocessor_count: 80,
                    ..PtxTarget::sm80()
                },
                ..device()
            },
        ] {
            assert_ne!(key, id(changed, 16, "base", CONFIG, binding, &alternatives));
        }
        let mut config = CONFIG;
        config.grid_dim.0 += 1;
        assert_ne!(key, id(device(), 8, "base", CONFIG, binding, &alternatives));
        assert_ne!(
            key,
            id(device(), 16, "changed", CONFIG, binding, &alternatives)
        );
        assert_ne!(
            key,
            id(device(), 16, "base", config, binding, &alternatives)
        );
        for b in [
            Binding {
                dtype: DType::F32,
                ..binding
            },
            Binding {
                len: 2048,
                ..binding
            },
        ] {
            assert_ne!(key, id(device(), 16, "base", CONFIG, b, &alternatives));
        }
        let changed =
            |list: &[Candidate]| assert_ne!(key, id(device(), 16, "base", CONFIG, binding, list));
        changed(&alternatives[..1]);
        alternatives.reverse();
        changed(&alternatives);
        alternatives.reverse();
        alternatives[1].config = config;
        changed(&alternatives);
        alternatives[1] = candidate("new second");
        changed(&alternatives);
    }

    #[test]
    fn persistent_tokens_reject_corruption_invalid_slots_and_other_workloads() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let entry = Entry {
            path: dir.path().join("nested/test.choice"),
            key: 123,
            count: 2,
        };
        assert_eq!(entry.load(), None);
        for slot in [0, 2, 1] {
            entry.save(slot)?;
            assert_eq!(entry.load(), Some(slot));
        }
        assert_eq!(fs::read_dir(dir.path().join("nested"))?.count(), 1);
        let other = Entry {
            key: 321,
            path: entry.path.clone(),
            count: 2,
        };
        assert_eq!(other.load(), None);
        for bad in [vec![], vec![0; 16], entry.token(3).to_vec(), vec![0; 8192]] {
            fs::write(&entry.path, bad)?;
            assert_eq!(entry.load(), None);
        }
        let blocked = Entry {
            path: entry.path.join("blocked.choice"),
            ..entry
        };
        assert!(blocked.save(0).is_err());
        assert_eq!(blocked.load(), None);
        Ok(())
    }

    #[test]
    fn only_a_completed_comparison_can_replace_a_previous_decision() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let entry = Entry {
            path: dir.path().join("test.choice"),
            key: 123,
            count: 2,
        };
        entry.save(2)?;
        for (complete, measured) in [(true, false), (false, true), (true, true)] {
            let mut trial = measure::Trial {
                choice: None,
                report: String::new(),
                measured,
            };
            entry.publish(complete, &mut trial);
            assert_eq!(entry.load(), Some(if complete && measured { 0 } else { 2 }));
        }
        Ok(())
    }

    #[test]
    fn concurrent_writers_publish_whole_decisions() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let entry = Entry {
            path: dir.path().join("test.choice"),
            key: 123,
            count: 2,
        };
        entry.save(1)?;
        std::thread::scope(|scope| {
            for slot in 0..=2 {
                let entry = &entry;
                scope.spawn(move || {
                    for _ in 0..8 {
                        entry.save(slot).unwrap();
                        assert!(entry.load().is_some());
                    }
                });
            }
        });
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        Ok(())
    }
}
