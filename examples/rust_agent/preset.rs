//! Identical model definitions for synthetic probes and real-data training.
use clap::ValueEnum;
use tnsr::nn::RotaryDecoderConfig;

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Preset {
    #[value(name = "32m")]
    M32,
    #[value(name = "64m")]
    M64,
    #[value(name = "126m")]
    M126,
    #[value(name = "250m")]
    M250,
    #[value(name = "350m")]
    M350,
}

impl Preset {
    pub fn config(self) -> RotaryDecoderConfig {
        let (width, hidden, layers) = match self {
            Self::M32 => (512, 1280, 8),
            Self::M64 => (640, 1664, 11),
            Self::M126 => return RotaryDecoderConfig::RUST_126M,
            Self::M250 => (1024, 2816, 18),
            Self::M350 => (1152, 3072, 21),
        };
        RotaryDecoderConfig {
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
    for (preset, target) in Preset::value_variants().iter().zip([32, 64, 126, 250, 350]) {
        let config = preset.config();
        assert_eq!(config.vocab, 16384);
        assert_eq!(config.width, 64 * config.heads);
        assert!(config.parameter_count()?.abs_diff(target * 1_000_000) < target * 20_000);
    }
    Ok(())
}
