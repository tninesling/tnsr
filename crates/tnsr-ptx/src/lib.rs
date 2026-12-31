//! Typed PTX instructions and assembly emission. No device or driver required.
use tnsr_tile::tile;
pub mod codegen;
mod fp8;
pub mod instructions;
pub mod types;
pub use bumpalo::Bump;
pub use codegen::*;
pub use instructions::*;
pub use types::*;

mod aliases;
pub use aliases::{KernelAliases, KernelTable};
