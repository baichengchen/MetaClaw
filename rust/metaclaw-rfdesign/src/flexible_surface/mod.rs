//! Contacted PEC/source-sheet and closed finite dielectric interface.
//! Geometric and numerical construction is separate from qualification.
pub mod adaptive;
#[cfg(all(feature = "flexible-numerics", target_os = "windows"))]
pub mod assembly;
pub mod basis;
pub mod compile;
#[cfg(all(feature = "flexible-numerics", not(target_arch = "wasm32")))]
pub mod compressed;
pub mod dense;
#[cfg(all(feature = "flexible-numerics", target_os = "windows"))]
pub mod factor;
pub mod fields;
pub mod geometry;
pub mod ilu;
pub mod iterative;
pub(crate) mod math;
pub mod operator;
pub mod pair_cache;
pub mod postprocess;
pub mod preconditioner;
pub mod quadrature;
#[cfg(all(feature = "flexible-numerics", target_os = "windows"))]
pub mod retained;
pub mod rows;
#[cfg(all(feature = "flexible-numerics", target_os = "windows"))]
pub mod solve;
#[cfg(all(feature = "flexible-numerics", target_os = "windows"))]
pub mod spool;
pub use crate::flexible_wire::C;
pub type Vec3 = [f64; 3];
pub type Triangle = [Vec3; 3];
#[derive(Clone, Debug)]
pub struct Error {
    pub code: &'static str,
    pub message: String,
}
impl Error {
    pub fn domain(message: impl Into<String>) -> Self {
        Self {
            code: "surface_domain",
            message: message.into(),
        }
    }
    pub fn numerical(message: impl Into<String>) -> Self {
        Self {
            code: "surface_numerical",
            message: message.into(),
        }
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
