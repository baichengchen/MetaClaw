//! Version 1 of the closed, uniform-loss two-port physical-field kernel ABI.
use metaclaw_harp::packed_yee::Divider;

/// Fields address the first physical interval, with a zero x slab at each end.
/// Axis tables already include the timestep and constitutive scaling.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TiledParams {
    pub e: [u64; 3],
    pub h: [u64; 3],
    pub material: u64,
    pub h_axis: [u64; 3],
    pub e_axis: [u64; 3],
    pub ports: u64,
    pub dt: f64,
    pub damping: f32,
    pub ny: u32,
    pub nz: u32,
    pub first: u32,
    pub port_mask: u32,
    pub reserved: u32,
    pub block_divider: Divider,
    pub z_divider: Divider,
}

/// One warp owns all live edges of a terminal. State and history use the same
/// five FP64 state slots and three per-step samples as packed two-port.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TiledPort {
    pub metrics: u64,
    pub edges: u64,
    pub pulse: u64,
    pub state: u64,
    pub history: u64,
    pub resistance: f64,
    pub beta: f64,
    pub count: u32,
    pub steps: u32,
}

/// Metric for a lossless Ex terminal edge in canonical HARP coordinates.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct TiledMetric {
    pub index: u64,
    pub coupling: f64,
    pub ie: f64,
    pub normalized_y: f64,
    pub normalized_z: f64,
}

// The host feeds the exact repr(C) parameter bytes to the driver. All fields
// are plain numbers, and every byte including the reserved word is initialized.
macro_rules! word_image {
    ($ty:ty, $count:expr) => {
        impl $ty {
            #[cfg(not(target_arch = "nvptx64"))]
            pub fn words(self) -> [u64; $count] {
                // SAFETY: These representations have no padding or invalid bits.
                unsafe { core::mem::transmute(self) }
            }
        }
        const _: () = assert!(core::mem::size_of::<$ty>() == 8 * $count);
    };
}

word_image!(TiledParams, 20);
word_image!(TiledPort, 8);
word_image!(TiledMetric, 5);
