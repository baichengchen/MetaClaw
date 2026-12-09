//! Independent, bounded reference operators. No native authority or 14 GHz claim.
pub mod cross_section;
pub mod dc;
pub mod dc_boundary;
pub mod dc_failed_replay;
pub mod dc_observers;
pub mod dc_precision;
pub mod dc_replay;
pub mod diagnostics;
pub mod grid;
pub mod input;
pub mod mqs;
pub mod multigrid;
pub mod operator;
pub mod precision;
pub type Result<T> = std::result::Result<T, String>;
pub const EPS0: f64 = 8.854_187_812_8e-12;
pub const MU0: f64 = 1.256_637_062_12e-6;
pub use rustfft::num_complex::Complex64 as C;
pub fn require(ok: bool, message: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(message.into()) }
}
pub fn finite(z: C) -> bool {
    z.re.is_finite() && z.im.is_finite()
}
