//! Canonical RFIC design transactions and deterministic physical generation.
pub mod beam;
pub mod delivery;
pub mod design;
pub mod designer;
pub mod filter;
pub mod flexible_surface;
pub mod flexible_wire;
pub mod intent_confirmation;
pub mod lumped_filter;
pub mod operations;
pub mod physical;
pub mod products;
pub mod project;
pub mod records;
pub mod system;
pub mod technology;
pub mod units;
pub use records::{Error, Result};
