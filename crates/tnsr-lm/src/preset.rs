//! Identical model definitions for synthetic probes and real-data training.
use clap::ValueEnum;
use tnsr_nn::{LayerLoop, RotaryDecoderConfig};

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Preset {
    #[value(name = "32m")]
    M32,
    #[value(name = "32m-loop2")]
    M32Loop2,
    #[value(name = "32m-loop3")]
    M32Loop3,
    #[value(name = "45m")]
    M45,
    #[value(name = "64m")]
    M64,
    #[value(name = "126m")]
    M126,
    #[value(name = "250m")]
    M250,
    #[value(name = "350m")]
    M350,
    /// Capacity experiment with 64-wide heads and FP8-aligned projections.
    #[value(name = "500m")]
    M500,
}

impl Preset {
    pub fn config(self) -> RotaryDecoderConfig {
        let (width, hidden, layers) = match self {
            Self::M32 | Self::M32Loop2 | Self::M32Loop3 => (512, 1280, 8),
            Self::M45 => (512, 1280, 12),
            Self::M64 => (640, 1664, 11),
            Self::M126 => return RotaryDecoderConfig::RUST_126M,
            Self::M250 => (1024, 2816, 18),
            Self::M350 => (1152, 3072, 21),
            Self::M500 => (1280, 3456, 24),
        };
        let passes = match self {
            Self::M32Loop2 => Some(2),
            Self::M32Loop3 => Some(3),
            _ => None,
        };
        RotaryDecoderConfig {
            layer_loop: passes.map(|repeats| LayerLoop {
                start: 2,
                end: 6,
                repeats,
            }),
            width,
            hidden,
            layers,
            heads: width / 64,
            ..RotaryDecoderConfig::RUST_126M
        }
    }
}

#[test]
fn grid_has_shared_head_dim_and_vocabulary() -> anyhow::Result<()> {
    let targets = [32, 32, 32, 45, 64, 126, 250, 350, 500];
    assert_eq!(Preset::value_variants().len(), targets.len());
    for (preset, target) in Preset::value_variants().iter().zip(targets) {
        let config = preset.config();
        assert_eq!(config.vocab, 16384);
        assert_eq!(config.width, 64 * config.heads);
        assert!(config.parameter_count()?.abs_diff(target * 1_000_000) < target * 20_000);
    }
    Ok(())
}

#[test]
fn looped_study_presets() -> anyhow::Result<()> {
    for (name, layers, depth, parameters) in [
        ("32m", 8, 8, 32_514_560),
        ("32m-loop2", 8, 12, 32_514_560),
        ("32m-loop3", 8, 16, 32_514_560),
        ("45m", 12, 12, 44_577_280),
    ] {
        let config = Preset::from_str(name, false).unwrap().config();
        assert_eq!(config.parameter_count()?, parameters);
        assert_eq!(config.layers, layers);
        assert_eq!(config.effective_layers()?, depth);
        let order = config.layer_order()?;
        assert_eq!(order[..2], [0, 1]);
        assert_eq!(order[depth - 2..], [layers - 2, layers - 1]);
        if layers < depth {
            for block in order[2..depth - 2].chunks_exact(4) {
                assert_eq!(block, [2, 3, 4, 5]);
            }
        }
    }
    Ok(())
}
