//! Pure bounded discovery decisions. This crate never runs a solver or a model.
//! The runtime must durably commit a charged event before using its dispatch.
#![forbid(unsafe_code)]
pub mod band_center;
pub mod band_mean;
pub mod budget;
pub mod command;
pub mod feedback;
pub mod lattice;
pub mod lattice_poll;
pub mod planar_catalogue;
pub mod planar_comb;
pub mod planar_longitudinal;
pub mod reply;
pub mod scoring;
pub mod selection;

pub type Result<T> = std::result::Result<T, String>;

pub fn identifier(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.:-".contains(&c))
}
