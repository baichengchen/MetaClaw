//! Resident Rust Direct evaluator, backed by common owned GPU storage.
//! Direct arithmetic and its ordered graph stages remain unchanged.
use metaclaw_contracts::ApiError;
use metaclaw_harp::{
    direct::{Config, State},
    observe::Complex64,
};
pub mod diagnostic;
pub(crate) mod dispersive;
pub mod evaluation;
mod local;
pub(crate) mod lumped;
pub mod modes;
pub(crate) mod scene_modes;
pub mod setup;
pub(crate) mod slab;
mod stages;
mod storage;
use storage::ResidentStorage;
/// Required compact outputs. Full E/H volumes are available only through the
/// explicitly named diagnostic state method, never mandatory output overhead.
pub struct Outputs {
    pub port: [f64; 5],
    pub port_dft: Vec<Complex64>,
    pub history: Vec<[f64; 3]>,
    pub observer_dft: Vec<Complex64>,
    pub observer_samples: Vec<u64>,
    pub surface_dft: Vec<Complex64>,
    /// Element, frequency, then midpoint V/I/resistor-V/resistor-I.
    pub lumped_dft: Vec<Complex64>,
    pub copper_state: Vec<f64>,
    pub copper_electric_endpoint: Vec<f64>,
    pub port_electric_endpoint: Vec<f64>,
    pub zero_electric_endpoint: Vec<f64>,
    pub completed_steps: usize,
    pub solve_counter: u64,
    pub propagation_wall_s: f64,
    pub propagation_gpu_s: f64,
}

pub struct CudaDirect {
    storage: ResidentStorage,
}
impl CudaDirect {
    pub fn new(config: Config<'_>, ptx: &str, device: i32) -> Result<Self, ApiError> {
        Self::new_with_allocation_cap(config, ptx, device, None)
    }
    /// Same Direct stages with an optional explicit allocation admission cap.
    pub fn new_with_allocation_cap(
        config: Config<'_>,
        ptx: &str,
        device: i32,
        cap: Option<usize>,
    ) -> Result<Self, ApiError> {
        Self::from_storage(ResidentStorage::prepare(config, ptx, device, cap)?)
    }

    /// Opt-in compact Debye ADE on the existing Direct field graph.
    /// The caller installs this material's ca/cb coefficients before binding.
    pub fn new_with_dispersion(
        config: Config<'_>,
        dispersion: &metaclaw_harp::dispersive_scene::PreparedDispersion,
        ptx: &str,
        device: i32,
        cap: Option<usize>,
    ) -> Result<Self, ApiError> {
        Self::from_storage(ResidentStorage::prepare_dispersive(config, dispersion, ptx, device, cap)?)
    }

    /// Assemble a compact scene plan into resident device coefficients before
    /// installing the unchanged propagation graph. The setup image is a separate
    /// module and is loaded only when this constructor is selected.
    pub fn from_device_forward(
        prepared: &metaclaw_harp::scene::SceneDeviceForward,
        ptx: &str,
        setup_ptx: &[u8],
        device: i32,
        cap: Option<usize>,
    ) -> Result<Self, ApiError> {
        Self::from_device_forward_with_ptx_fallback(prepared, ptx, setup_ptx, None, device, cap)
    }

    /// Retry a rejected native setup image with its companion PTX when supplied.
    pub fn from_device_forward_with_ptx_fallback(
        prepared: &metaclaw_harp::scene::SceneDeviceForward,
        ptx: &str,
        setup_image: &[u8],
        fallback: Option<&str>,
        device: i32,
        cap: Option<usize>,
    ) -> Result<Self, ApiError> {
        Self::from_storage(ResidentStorage::prepare_device(
            prepared,
            ptx,
            setup_image,
            fallback,
            device,
            cap,
        )?)
    }

    pub fn setup_timings(&self) -> Option<&serde_json::Value> {
        self.storage.setup_timings()
    }

    pub fn preparation_timings(&self) -> &serde_json::Value {
        self.storage.preparation_timings()
    }

    /// Regenerate loss and PEC coefficients in place for a compatible compact
    /// scene forward, retaining the propagation graph and all its allocations.
    pub fn update_device(
        &mut self,
        prepared: &metaclaw_harp::scene::SceneDeviceForward,
    ) -> Result<(), ApiError> {
        self.storage.update_device(prepared)
    }
    fn from_storage(mut storage: ResidentStorage) -> Result<Self, ApiError> {
        let mut stages = storage.direct_stages();
        storage.append_lumped_stage(&mut stages)?;
        // SAFETY: Shared Direct admission binds all descriptors/arrays; the
        // typed stage assembly is the exact original Direct ordering.
        unsafe {
            storage.install_direct_stages(&stages)?;
        }
        Ok(Self { storage })
    }
    fn into_storage(mut self) -> Result<ResidentStorage, ApiError> {
        self.storage.retire_stages()?;
        Ok(self.storage)
    }
    pub(super) fn take_common_preparation_s(&mut self) -> f64 {
        self.storage.take_common_preparation_s()
    }
    pub fn allocated_bytes(&self) -> usize {
        self.storage.allocated_bytes()
    }
    pub(crate) fn resource_snapshot(&self) -> Result<crate::driver::DeviceResources, ApiError> {
        self.storage.arena.resource_snapshot()
    }
    /// Actual selected route for the field module in this resident owner.
    pub fn kernel_load_route(&self) -> Result<&'static str, ApiError> {
        self.storage.arena.module_load_route(self.storage.module)
    }
    pub(crate) fn initialization_timing(&self) -> crate::driver::InitializationTiming {
        self.storage.arena.initialization_timing()
    }
    pub(crate) fn kernel_loads(&self) -> &[crate::driver::KernelLoad] {
        self.storage.arena.kernel_loads()
    }
    pub fn reset(&mut self) -> Result<(), ApiError> {
        self.storage.reset()
    }
    /// Resident update for a new candidate or material forward: rewrites loss
    /// coefficients, PEC states and DFT phases in place and resets all state.
    /// Refuses any other structural difference; build fresh storage instead.
    pub fn update(&mut self, config: Config<'_>) -> Result<(), ApiError> {
        self.storage.update(config)
    }
    /// Reuse prepared state only for the same constitutive binding. Material
    /// changes require a fresh owner; reset/repeats allocate nothing.
    pub fn update_with_dispersion(
        &mut self,
        config: Config<'_>,
        dispersion: Option<&metaclaw_harp::dispersive_scene::PreparedDispersion>,
    ) -> Result<(), ApiError> {
        self.storage.update_with_dispersion(config, dispersion)
    }
    pub fn verify_finite(&self) -> Result<(), ApiError> {
        self.storage.verify_finite()
    }
    pub fn initialize_fields(
        &mut self,
        e: &[f32],
        h: &[f32],
        he: &[f32],
        hh: &[f32],
        copper: &[f64],
    ) -> Result<(), ApiError> {
        self.storage.initialize_fields(e, h, he, hh, copper)
    }
    pub fn advance(&mut self, count: usize) -> Result<(), ApiError> {
        self.storage.advance(count)
    }
    pub fn outputs(&self) -> Result<Outputs, ApiError> {
        self.storage.outputs()
    }
    /// Compact synchronized readback at a completed automatic-duration target.
    /// The first call allocates sampling-only scratch; fixed runs never do so.
    pub fn duration_readback(
        &mut self,
    ) -> Result<metaclaw_harp::automatic_duration::Readback, ApiError> {
        self.storage.duration_readback()
    }
    pub fn diagnostic_state(&self) -> Result<State, ApiError> {
        self.storage.diagnostic_state()
    }
    pub fn close(self) -> Result<(), ApiError> {
        self.storage.close()
    }
}
#[cfg(test)]
mod packed_tests {
    use super::storage::packed_descriptor_words;
    use metaclaw_harp::{
        Error, Layout, YeeCoefficients, prepare::PackedCpml, update_e_cell, update_h_cell,
    };

    fn slot(l: &Layout, t: usize, term: usize, e: bool, r: &[i32], d: &[i32]) -> i32 {
        let c = l.decode(t, e).0;
        macro_rules! choose {
            ($c:literal,$e:literal) => {
                if term == 0 {
                    metaclaw_harp_device::packed_slot::<$c, 0, $e>(l, t, r, d)
                } else {
                    metaclaw_harp_device::packed_slot::<$c, 1, $e>(l, t, r, d)
                }
            };
        }
        match (c, e) {
            (0, true) => choose!(0, true),
            (1, true) => choose!(1, true),
            (2, true) => choose!(2, true),
            (0, false) => choose!(0, false),
            (1, false) => choose!(1, false),
            (2, false) => choose!(2, false),
            _ => unreachable!(),
        }
    }

    #[test]
    fn compact_slots_match_every_dense_map_entry_and_nonzero_history_update() {
        for cells in [[2, 3, 4], [5, 4, 3], [7, 6, 5]] {
            let l = Layout::new(cells).unwrap();
            let ne = l.count(true);
            let nh = l.count(false);
            for pattern in 0..4 {
                let profiles = (0..l.profile_rows())
                    .flat_map(|row| {
                        [
                            0.7,
                            if pattern == 0
                                || (pattern == 2 && row % 3 == 0)
                                || (pattern == 3 && row % 2 == 0)
                            {
                                0.
                            } else {
                                -0.02
                            },
                            0.91,
                        ]
                    })
                    .collect::<Vec<_>>();
                let p = PackedCpml::new(&l, &profiles).unwrap();
                let d = packed_descriptor_words(&l, &p).unwrap();
                let widths = vec![0.5; cells.iter().sum()];
                let sh = vec![0.9; nh];
                let ie = vec![0.8; ne];
                let ca = vec![0.97; ne];
                let cb = vec![0.1; ne];
                let pec = (0..ne).map(|t| u8::from(t % 7 == 0)).collect::<Vec<_>>();
                let c = YeeCoefficients {
                    widths: &widths,
                    sh: &sh,
                    ie: &ie,
                    ca: &ca,
                    cb: &cb,
                    profiles: &profiles,
                    pec: &pec,
                };
                let e = (0..ne)
                    .map(|t| (t % 17) as f32 * 0.13 - 0.9)
                    .collect::<Vec<_>>();
                let h = (0..nh)
                    .map(|t| (t % 19) as f32 * 0.17 - 0.8)
                    .collect::<Vec<_>>();
                for electric in [true, false] {
                    let n = l.count(electric);
                    let length = if electric {
                        p.electric_len
                    } else {
                        p.magnetic_len
                    };
                    let mut seen = vec![false; length];
                    let mut dense = vec![0.; 2 * n];
                    for term in 0..2 {
                        for t in 0..n {
                            let expected = p.slot(&l, t, term, electric);
                            let actual = slot(&l, t, term, electric, &p.rank, &d);
                            assert_eq!(
                                actual,
                                expected.map_or(-1, |x| x as i32),
                                "{cells:?} pattern{pattern} kind{electric} term{term} cell{t}"
                            );
                            if let Some(i) = expected {
                                assert!(!seen[i]);
                                seen[i] = true;
                                dense[term * n + t] = (i % 13) as f32 * 0.019 + 0.011;
                            }
                        }
                    }
                    assert!(seen.iter().all(|v| *v));
                    let history = p.pack(&l, &dense, electric).unwrap();
                    for t in 0..n {
                        let old = [dense[t], dense[n + t]];
                        let compact = [0, 1].map(|term| {
                            let i = slot(&l, t, term, electric, &p.rank, &d);
                            if i < 0 { 0. } else { history[i as usize] }
                        });
                        assert_eq!(old.map(f32::to_bits), compact.map(f32::to_bits));
                        let evaluate = |hist| {
                            if electric {
                                update_e_cell(t, &l, &c, &h, e[t], hist)
                            } else {
                                update_h_cell(t, &l, 0.013, &c, &e, h[t], hist)
                            }
                        };
                        let a = evaluate(old);
                        let b = evaluate(compact);
                        assert_eq!(a.value.to_bits(), b.value.to_bits());
                        assert_eq!(a.history.map(f32::to_bits), b.history.map(f32::to_bits));
                    }
                    if let Some(t) = (0..n).find(|&t| p.slot(&l, t, 0, electric).is_none()) {
                        dense[t] = 1.;
                        assert_eq!(
                            p.pack(&l, &dense, electric),
                            Err(Error::NonzeroOmittedHistory)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn compact_descriptor_admission_rejects_overflow_and_invalid_extents() {
        let l = Layout::new([3, 4, 5]).unwrap();
        let profiles = vec![0.9; l.profile_rows() * 3];
        let original = PackedCpml::new(&l, &profiles).unwrap();
        assert!(packed_descriptor_words(&l, &original).is_ok());
        let mut bad = original.clone();
        bad.electric_len = i32::MAX as usize + 1;
        assert!(packed_descriptor_words(&l, &bad).is_err());
        let mut bad = original.clone();
        bad.descriptors[0][0] = 1;
        assert!(packed_descriptor_words(&l, &bad).is_err());
        let mut bad = original.clone();
        bad.descriptors[0][1] = usize::MAX;
        assert!(packed_descriptor_words(&l, &bad).is_err());
        let mut bad = original.clone();
        bad.rank.pop();
        assert!(packed_descriptor_words(&l, &bad).is_err());
        let mut bad = original;
        bad.magnetic_len -= 1;
        assert!(packed_descriptor_words(&l, &bad).is_err());
    }
}

#[cfg(test)]
mod byvalue_tests {
    use metaclaw_harp::{
        Layout, YeeCoefficients, prepare::PackedCpml, update_e_cell, update_h_cell,
    };
    use metaclaw_harp_device::stage::{YeeParams, electric_cell, magnetic_cell, stencil};

    /// The complete by-value kernel bodies, run on host pointers, against the
    /// generic cell updates on dense histories, for both history layouts.
    #[test]
    fn by_value_cell_bodies_match_shared_cell_updates_bits() {
        for cells in [[2, 3, 4], [5, 4, 3], [7, 6, 5]] {
            let l = Layout::new(cells).unwrap();
            assert_eq!(stencil::cells(&l, true), l.count(true));
            assert_eq!(stencil::cells(&l, false), l.count(false));
            let ne = l.count(true);
            let nh = l.count(false);
            let widths = (0..cells.iter().sum())
                .map(|i| 0.2 + (i % 7) as f32 * 0.031)
                .collect::<Vec<_>>();
            let sh = (0..nh)
                .map(|i| 0.3 + (i % 11) as f32 * 0.02)
                .collect::<Vec<_>>();
            let ie = (0..ne)
                .map(|i| 0.5 + (i % 9) as f32 * 0.04)
                .collect::<Vec<_>>();
            let ca = (0..ne)
                .map(|i| 0.97 - (i % 5) as f32 * 0.01)
                .collect::<Vec<_>>();
            let cb = (0..ne)
                .map(|i| 0.013 + (i % 3) as f32 * 0.002)
                .collect::<Vec<_>>();
            let pec = (0..ne).map(|i| u8::from(i % 7 == 0)).collect::<Vec<_>>();
            for pattern in 0..3 {
                let profiles = (0..l.profile_rows())
                    .flat_map(|row| {
                        let drive = if pattern == 0 || (pattern == 1 && row % 3 == 0) {
                            0.
                        } else {
                            -0.02
                        };
                        [0.7 + (row % 4) as f32 * 0.05, drive, 0.93]
                    })
                    .collect::<Vec<_>>();
                let c = YeeCoefficients {
                    widths: &widths,
                    sh: &sh,
                    ie: &ie,
                    ca: &ca,
                    cb: &cb,
                    profiles: &profiles,
                    pec: &pec,
                };
                c.validate(&l).unwrap();
                let packed = PackedCpml::new(&l, &profiles).unwrap();
                let mut words = [0i32; 24];
                for (k, [base, extent]) in packed.descriptors.iter().enumerate() {
                    words[2 * k] = *base as i32;
                    words[2 * k + 1] = *extent as i32;
                }
                let e0 = (0..ne)
                    .map(|i| ((i * 37 % 101) as f32 - 50.) * 0.03)
                    .collect::<Vec<_>>();
                let h0 = (0..nh)
                    .map(|i| ((i * 29 % 89) as f32 - 44.) * 0.04)
                    .collect::<Vec<_>>();
                // Dense term-major histories; omitted packed slots stay zero.
                let dense = |n: usize, electric: bool, seed: f32| {
                    let mut v = vec![0f32; 2 * n];
                    for term in 0..2 {
                        for t in 0..n {
                            if packed.slot(&l, t, term, electric).is_some() {
                                v[term * n + t] = seed * ((t * 13 + term * 7) % 17) as f32 - 0.1;
                            }
                        }
                    }
                    v
                };
                let eh0 = dense(ne, true, 0.011);
                let hh0 = dense(nh, false, -0.009);
                for packed_layout in [false, true] {
                    let (mut e, mut h) = (e0.clone(), h0.clone());
                    let (mut eh, mut hh) = if packed_layout {
                        (
                            packed.pack(&l, &eh0, true).unwrap(),
                            packed.pack(&l, &hh0, false).unwrap(),
                        )
                    } else {
                        (eh0.clone(), hh0.clone())
                    };
                    let p = YeeParams {
                        layout: l,
                        dt: 0.017,
                        widths: widths.as_ptr(),
                        sh: sh.as_ptr(),
                        ie: ie.as_ptr(),
                        ca: ca.as_ptr(),
                        cb: cb.as_ptr(),
                        profiles: profiles.as_ptr(),
                        pec: pec.as_ptr(),
                        e: e.as_mut_ptr(),
                        h: h.as_mut_ptr(),
                        e_history: eh.as_mut_ptr(),
                        h_history: hh.as_mut_ptr(),
                        rank: if packed_layout {
                            packed.rank.as_ptr()
                        } else {
                            std::ptr::null()
                        },
                        descriptors: if packed_layout { words } else { [0; 24] },
                        coordinate_divisors: YeeParams::coordinate_divisors(&l).unwrap(),
                    };
                    // Expected: dense oracle sweeps, H then E.
                    let mut eh_ref = eh0.clone();
                    let mut hh_ref = hh0.clone();
                    let mut h_ref = h0.clone();
                    for t in 0..nh {
                        let n = update_h_cell(t, &l, 0.017, &c, &e0, h0[t], [hh0[t], hh0[nh + t]]);
                        h_ref[t] = n.value;
                        hh_ref[t] = n.history[0];
                        hh_ref[nh + t] = n.history[1];
                    }
                    let mut e_ref = e0.clone();
                    for t in 0..ne {
                        let n = update_e_cell(t, &l, &c, &h_ref, e0[t], [eh0[t], eh0[ne + t]]);
                        e_ref[t] = n.value;
                        eh_ref[t] = n.history[0];
                        eh_ref[ne + t] = n.history[1];
                    }
                    for t in 0..nh {
                        // SAFETY: Host vectors have the exact layout extents.
                        unsafe {
                            if packed_layout {
                                magnetic_cell::<true>(&p, t);
                            } else {
                                magnetic_cell::<false>(&p, t);
                            }
                        }
                    }
                    for t in 0..ne {
                        // SAFETY: As above; H sweep completed.
                        unsafe {
                            if packed_layout {
                                electric_cell::<true>(&p, t);
                            } else {
                                electric_cell::<false>(&p, t);
                            }
                        }
                    }
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(
                        bits(&h),
                        bits(&h_ref),
                        "H {cells:?} {pattern} {packed_layout}"
                    );
                    assert_eq!(
                        bits(&e),
                        bits(&e_ref),
                        "E {cells:?} {pattern} {packed_layout}"
                    );
                    let unpack = |values: &[f32], n: usize, electric: bool| {
                        let mut v = vec![0f32; 2 * n];
                        for term in 0..2 {
                            for t in 0..n {
                                if let Some(i) = packed.slot(&l, t, term, electric) {
                                    v[term * n + t] = values[i];
                                }
                            }
                        }
                        v
                    };
                    let (eh_dense, hh_dense) = if packed_layout {
                        (unpack(&eh, ne, true), unpack(&hh, nh, false))
                    } else {
                        (eh.clone(), hh.clone())
                    };
                    assert_eq!(bits(&hh_dense), bits(&hh_ref));
                    assert_eq!(bits(&eh_dense), bits(&eh_ref));
                }
            }
        }
    }
}
