//! Private desktop Studio UI. Rust owns state, validation, rendering and browser actions.
pub mod amplifier;
pub mod antenna_fields;
pub mod antenna_presets;
pub mod array4x4;
#[cfg(target_arch = "wasm32")]
mod browser;
#[cfg(target_arch = "wasm32")]
mod browser_storage;
pub mod discovery;
pub mod deployment;
pub mod prepared_family;
pub mod prepared_family_setup;
pub mod dashboard;
pub mod dashboard_circuits;
pub mod discovery_state;
pub mod document;
pub mod hemisphere;
pub mod hemisphere_jobs;
pub mod metasurface;
pub mod learning;
pub mod learning_tools;
pub mod unit_cell;
pub mod flexible;
pub mod filter_studio;
pub mod closed_form;
pub mod circuit_t1;
pub mod model;
pub mod objects;
pub mod ports;
pub mod properties;
pub mod procedural;
pub mod rfic;
pub mod rfic60;
pub mod shell;
pub mod view;
