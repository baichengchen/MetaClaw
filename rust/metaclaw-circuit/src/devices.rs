//! Independently implemented elementary compact devices.
//!
//! Device equations are source-level mathematical models, with explicit
//! domains and conservative charge accounting. They are not substitutes for
//! foundry-qualified model cards. Device-specific implementations live below.
pub mod bjt;
pub mod mosfet;
pub mod vbic;
