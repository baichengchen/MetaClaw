//! Prospective exact transverse-uniform Direct control optimization.
//!
//! This module admits only an invariant of the existing three uniform controls.
//! Its candidate engine requires explicit qualification-only worker selection.
//! The CPU oracle proves both full-array broadcast and compact1x1xNz storage
//! against the original full-XY Direct items. The candidate engine executes
//! compact storage with unchanged physical metrics and exact virtual XY copies;
//! observations and volume quadrature replay the original physical layout.
//!
//! Bitwise equality, including signed zero, is essential: a merely small
//! transverse perturbation does not satisfy this invariant. Native trajectory,
//! control, cleanup and performance qualification are still required.
use metaclaw_harp::floquet::{contract::ModelKind, solver::Plan};

#[path = "uniform_control_engine.rs"]
pub mod engine;

#[derive(Clone, Debug)]
pub struct UniformControlPlan {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub nxy: usize,
    pub cells: usize,
}

impl UniformControlPlan {
    /// Explicit selection of this candidate must reject a perforated screen.
    /// There is no automatic fallback or approximate-uniform admission.
    pub fn from_plan(plan: &Plan) -> Result<Self, String> {
        let g = &plan.request.grid;
        let (ca, cb, kinds) = plan.coefficient_arrays();
        let value = Self::checked(plan.request.control, [g.nx, g.ny, g.nz], ca, cb)?;
        if kinds
            .iter()
            .any(|v| v.len() != g.nz || v.iter().any(|&k| k > 2))
        {
            return Err("uniform Direct control has malformed Z material kinds".into());
        }
        let (pe, ph) = plan.profiles();
        if pe.len() != g.nz
            || ph.len() != g.nz
            || pe
                .iter()
                .chain(ph)
                .any(|p| !p.inv_kappa.is_finite() || !p.b.is_finite() || !p.c.is_finite())
        {
            return Err("uniform Direct control has malformed CPML profiles".into());
        }
        Ok(value)
    }

    fn checked(
        kind: ModelKind,
        [nx, ny, nz]: [usize; 3],
        ca: &[f64],
        cb: &[f64],
    ) -> Result<Self, String> {
        if !matches!(
            kind,
            ModelKind::Empty | ModelKind::SolidPec | ModelKind::SolidLossySlab
        ) {
            return Err("uniform Direct control explicitly refuses the perforated screen".into());
        }
        let nxy = nx.checked_mul(ny).ok_or("uniform Direct Nxy overflow")?;
        let cells = nxy.checked_mul(nz).ok_or("uniform Direct cell overflow")?;
        let coefficients = nxy
            .checked_mul(9)
            .ok_or("uniform Direct coefficient overflow")?;
        if nx == 0 || ny == 0 || nz == 0 || cells > u32::MAX as usize {
            return Err("uniform Direct requires positive exact u32 field extents".into());
        }
        if ca.len() != coefficients || cb.len() != coefficients {
            return Err("uniform Direct coefficient shape mismatch".into());
        }
        for values in [ca, cb] {
            for slice in values.chunks_exact(nxy) {
                let expected = slice[0].to_bits();
                if slice
                    .iter()
                    .any(|v| !v.is_finite() || v.to_bits() != expected)
                {
                    return Err(
                        "uniform Direct coefficients are nonfinite or not bitwise XY-uniform"
                            .into(),
                    );
                }
            }
        }
        Ok(Self {
            nx,
            ny,
            nz,
            nxy,
            cells,
        })
    }

    /// The ten original arrays are Ex/Ey/Ez,Hx/Hy/Hz,HE0/HE1,HH0/HH1.
    /// This checks full coverage; it never samples, averages, snaps or mutates.
    pub fn validate_state(&self, fields: [&[f64]; 10]) -> Result<(), String> {
        for values in fields {
            if values.len() != self.cells {
                return Err("uniform Direct field/history shape mismatch".into());
            }
            for slice in values.chunks_exact(self.nxy) {
                let expected = slice[0].to_bits();
                if slice
                    .iter()
                    .any(|v| !v.is_finite() || v.to_bits() != expected)
                {
                    return Err(
                        "uniform Direct state is nonfinite or not bitwise XY-uniform".into(),
                    );
                }
            }
        }
        Ok(())
    }

    /// Every independent physical column must start from the original +0 bits.
    pub fn validate_reset(&self, fields: [&[f64]; 10]) -> Result<(), String> {
        self.validate_state(fields)?;
        if fields
            .into_iter()
            .any(|v| v.iter().any(|v| v.to_bits() != 0))
        {
            return Err("uniform Direct reset is not canonical positive zero".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metaclaw_harp::floquet::{contract::*, solver::incident_waveforms};
    use metaclaw_harp::observe::Complex64;
    use metaclaw_harp_device::{
        coordinate::Divider,
        floquet::{FloquetView, LossDftView, PlaneDftView},
        floquet_correct_div::{FloquetCorrectDivView, electric_item, magnetic_item},
        floquet_indexed::FloquetIndexedView,
        floquet_spectral_indexed::{
            LossDftIndexedView, PlaneDftIndexedView, loss_dft_item, plane_dft_item,
        },
    };

    pub(super) fn request(control: ModelKind, [nx, ny, nz]: [usize; 3]) -> Request {
        let dx = 2.8e-3 / nx as f64;
        let dy = 2.8e-3 * 3_f64.sqrt() / ny as f64;
        let dz = 0.25e-3_f64;
        let dt = 0.8 / (C0 * (dx.recip().powi(2) + dy.recip().powi(2) + dz.recip().powi(2)).sqrt());
        let offset = C0 / 81e9 / 2.;
        // Deliberately small arithmetic fixture. This is not a production
        // physical request or a substitute for spatial/exterior convergence.
        Request {
            case_id: "HEX_1P8MM".into(),
            control,
            geometry: Geometry {
                hole_mm: 1.8,
                pitch_mm: 2.8,
                lx_mm: 2.8,
                ly_mm: 2.8 * 3_f64.sqrt(),
                thickness_mm: 1.,
            },
            grid: Grid {
                nx,
                ny,
                nz,
                dx,
                dy,
                dz,
                z_min: -0.008,
            },
            mesh_max_mm: 0.7,
            cfl: 0.8,
            dt_s: dt,
            steps: 384,
            pulse_sigma_s: 30e-12,
            pulse_delay_s: 180e-12,
            pulse_carrier_hz: 81e9,
            frequencies_hz: vec![77e9, 81e9, 85e9],
            modes: vec![],
            port_offset_m: [offset; 2],
            measurement_z_m: [0.5e-3 + offset, -0.5e-3 - offset],
            reference_z_m: [0.5e-3, -0.5e-3],
            exterior: Exterior {
                source_gap_m: 1e-3,
                source_to_cpml_gap_m: 1e-3,
                cpml_cells: 8,
                cpml_order: 3,
                cpml_target_reflection: 1e-10,
                cpml_kappa_max: 5.,
                cpml_alpha_max_per_s: 1e10,
                cpml_thickness_m: 0.002,
                cpml_inner_z_m: [0.006, -0.006],
                cpml_outer_z_m: [0.008, -0.008],
            },
            resources: Resources {
                max_memory_bytes: 512 * 1024 * 1024,
                max_wall_seconds: 60.,
                frequency_chunk_size: 3,
            },
            raw: Default::default(),
        }
    }

    fn state_refs(fields: &[Vec<f64>; 10]) -> [&[f64]; 10] {
        core::array::from_fn(|c| fields[c].as_slice())
    }

    #[test]
    fn all_control_coefficients_require_exact_uniformity_and_screen_is_refused() {
        for kind in [
            ModelKind::Empty,
            ModelKind::SolidPec,
            ModelKind::SolidLossySlab,
        ] {
            let plan = Plan::new(request(kind, [4, 6, 64])).unwrap();
            let candidate = UniformControlPlan::from_plan(&plan).unwrap();
            assert_eq!([candidate.nx, candidate.ny, candidate.nz], [4, 6, 64]);
            let (ca, cb, _) = plan.coefficient_arrays();
            let mut bad = ca.to_vec();
            bad[23] = f64::from_bits(bad[23].to_bits() + 1);
            assert!(UniformControlPlan::checked(kind, [4, 6, 64], &bad, cb).is_err());
            let mut bad = cb.to_vec();
            bad[24] = f64::NAN;
            assert!(UniformControlPlan::checked(kind, [4, 6, 64], ca, &bad).is_err());
            assert!(
                UniformControlPlan::checked(kind, [4, 6, 64], &ca[..ca.len() - 1], cb).is_err()
            );
        }
        let plan = Plan::new(request(ModelKind::Screen, [4, 6, 64])).unwrap();
        assert!(UniformControlPlan::from_plan(&plan).is_err());
        assert!(UniformControlPlan::checked(ModelKind::Empty, [0, 6, 64], &[], &[]).is_err());
        assert!(
            UniformControlPlan::checked(ModelKind::Empty, [usize::MAX, 6, 64], &[], &[]).is_err()
        );
        // Numeric equality of +0/-0 does not grant bitwise uniformity.
        let mut coefficients = vec![0.; 9 * 24];
        coefficients[1] = -0.;
        assert!(
            UniformControlPlan::checked(ModelKind::Empty, [4, 6, 64], &coefficients, &coefficients)
                .is_err()
        );
    }

    #[test]
    fn complete_state_and_each_reset_are_checked_without_altering_values() {
        let plan = Plan::new(request(ModelKind::Empty, [4, 6, 64])).unwrap();
        let candidate = UniformControlPlan::from_plan(&plan).unwrap();
        let mut fields = core::array::from_fn(|_| vec![0.; candidate.cells]);
        candidate.validate_reset(state_refs(&fields)).unwrap();
        for location in [0, candidate.nxy - 1, candidate.cells - 1] {
            for value in [1e-300, -0., f64::NAN, f64::INFINITY] {
                fields[9][location] = value;
                assert!(candidate.validate_state(state_refs(&fields)).is_err());
                assert_eq!(fields[9][location].to_bits(), value.to_bits());
                fields[9][location] = 0.;
            }
        }
        fields[9].fill(-0.);
        candidate.validate_state(state_refs(&fields)).unwrap();
        assert!(candidate.validate_reset(state_refs(&fields)).is_err());
        fields[9].pop();
        assert!(candidate.validate_state(state_refs(&fields)).is_err());
    }

    #[allow(clippy::too_many_arguments)]
    fn view(
        plan: &Plan,
        fields: &mut [Vec<f64>; 10],
        clock: &mut u64,
        source_e: &[f64],
        source_h: &[f64],
        column: usize,
        kinds: &[u8],
        pe: &[f64],
        ph: &[f64],
    ) -> FloquetCorrectDivView {
        let g = &plan.request.grid;
        let pointers = fields.each_mut().map(|v| v.as_mut_ptr());
        let (ca, cb, _) = plan.coefficient_arrays();
        let port = column / 2;
        let v = FloquetView {
            nx: g.nx,
            ny: g.ny,
            nz: g.nz,
            dx: g.dx,
            dy: g.dy,
            dz: g.dz,
            dt: plan.request.dt_s,
            e: [pointers[0], pointers[1], pointers[2]],
            h: [pointers[3], pointers[4], pointers[5]],
            he: [pointers[6], pointers[7]],
            hh: [pointers[8], pointers[9]],
            ca: ca.as_ptr(),
            cb: cb.as_ptr(),
            pe: pe.as_ptr(),
            ph: ph.as_ptr(),
            z_kinds: kinds.as_ptr(),
            source_e: source_e.as_ptr(),
            source_h: source_h.as_ptr(),
            clock,
            steps: plan.request.steps,
            source_k: plan.source_k[port],
            source_h_k: if port == 0 {
                plan.source_k[port]
            } else {
                plan.source_k[port] - 1
            },
            polarization: column % 2,
            direction: if port == 0 { -1. } else { 1. },
            solid_pec: usize::from(plan.request.control == ModelKind::SolidPec),
        };
        FloquetCorrectDivView::new(FloquetIndexedView::new(v).unwrap()).unwrap()
    }

    fn broadcast(
        fields: &mut [Vec<f64>; 10],
        components: &[usize],
        candidate: &UniformControlPlan,
    ) {
        for &c in components {
            for k in 0..candidate.nz {
                let start = k * candidate.nxy;
                let value = fields[c][start];
                fields[c][start + 1..start + candidate.nxy].fill(value);
            }
        }
    }

    #[test]
    fn representative_direct_plus_broadcast_is_bitwise_equal_at_every_step_and_reset() {
        for grid in [[4, 6, 64], [5, 7, 64]] {
            for kind in [
                ModelKind::Empty,
                ModelKind::SolidPec,
                ModelKind::SolidLossySlab,
            ] {
                let plan = Plan::new(request(kind, grid)).unwrap();
                let candidate = UniformControlPlan::from_plan(&plan).unwrap();
                let (_, _, z_kinds) = plan.coefficient_arrays();
                let kinds: Vec<u8> = z_kinds.iter().flatten().map(|&k| k as u8).collect();
                let (pe, ph) = plan.profiles();
                let pe: Vec<f64> = pe.iter().flat_map(|v| [v.inv_kappa, v.b, v.c]).collect();
                let ph: Vec<f64> = ph.iter().flat_map(|v| [v.inv_kappa, v.b, v.c]).collect();
                let (ca, cb, _) = plan.coefficient_arrays();
                let compact_ca: Vec<f64> = ca.chunks_exact(candidate.nxy).map(|v| v[0]).collect();
                let compact_cb: Vec<f64> = cb.chunks_exact(candidate.nxy).map(|v| v[0]).collect();
                let phases = |magnetic| -> Vec<Complex64> {
                    (0..plan.request.steps)
                        .flat_map(|step| {
                            plan.request.frequencies_hz.iter().map(move |&f| {
                                let v = metaclaw_harp::observe::phase(
                                    f,
                                    step,
                                    plan.request.dt_s,
                                    magnetic,
                                );
                                Complex64 {
                                    re: v.re * plan.request.dt_s,
                                    im: v.im * plan.request.dt_s,
                                }
                            })
                        })
                        .collect()
                };
                let ephase = phases(false);
                let hphase = phases(true);
                let full_loss_indices: Vec<usize> = plan
                    .loss_indices
                    .iter()
                    .map(|&(c, q, _)| c * candidate.cells + q)
                    .collect();
                let uniform_loss =
                    super::super::uniform_loss::UniformLossPlan::from_plan(&plan).unwrap();
                let compact_loss_indices: Vec<usize> =
                    uniform_loss.as_ref().map_or_else(Vec::new, |p| {
                        p.groups
                            .iter()
                            .map(|g| g.component * candidate.nz + g.z_index)
                            .collect()
                    });
                for column in 0..4 {
                    let (source_e, source_h) = incident_waveforms(&plan, column / 2).unwrap();
                    assert!(source_e.iter().any(|v| v.abs() > 0.01));
                    for seeded in [false, true] {
                        let mut expected: [Vec<f64>; 10] =
                            core::array::from_fn(|_| vec![0.; candidate.cells]);
                        candidate.validate_reset(state_refs(&expected)).unwrap();
                        if seeded {
                            for (c, values) in expected.iter_mut().enumerate() {
                                for k in 1..candidate.nz {
                                    let value =
                                        1e-5 * ((k + c * candidate.nz) as f64 * 0.173).sin();
                                    values[k * candidate.nxy..(k + 1) * candidate.nxy].fill(value);
                                }
                            }
                        }
                        candidate.validate_state(state_refs(&expected)).unwrap();
                        let mut actual = expected.clone();
                        let mut compact: [Vec<f64>; 10] = core::array::from_fn(|c| {
                            expected[c]
                                .chunks_exact(candidate.nxy)
                                .map(|v| v[0])
                                .collect()
                        });
                        let (mut reference_clock, mut candidate_clock) = (0_u64, 0_u64);
                        let mut compact_clock = 0_u64;
                        let reference_view = view(
                            &plan,
                            &mut expected,
                            &mut reference_clock,
                            &source_e,
                            &source_h,
                            column,
                            &kinds,
                            &pe,
                            &ph,
                        );
                        let candidate_view = view(
                            &plan,
                            &mut actual,
                            &mut candidate_clock,
                            &source_e,
                            &source_h,
                            column,
                            &kinds,
                            &pe,
                            &ph,
                        );
                        let mut compact_base = view(
                            &plan,
                            &mut compact,
                            &mut compact_clock,
                            &source_e,
                            &source_h,
                            column,
                            &kinds,
                            &pe,
                            &ph,
                        )
                        .base
                        .base;
                        // These are storage extents, not a changed physical
                        // request. Original dx/dy/dz/dt and all Z/source indices
                        // remain exactly identical in the same Direct items.
                        compact_base.nx = 1;
                        compact_base.ny = 1;
                        compact_base.ca = compact_ca.as_ptr();
                        compact_base.cb = compact_cb.as_ptr();
                        let compact_view = FloquetCorrectDivView::new(
                            FloquetIndexedView::new(compact_base).unwrap(),
                        )
                        .unwrap();
                        let nf = plan.request.frequencies_hz.len();
                        let mut reference_plane =
                            vec![Complex64::default(); nf * 12 * candidate.nxy];
                        let mut compact_plane = vec![Complex64::default(); nf * 12];
                        let plane = |yee, output, nxy| PlaneDftIndexedView {
                            base: PlaneDftView {
                                yee,
                                monitor_k: plan.monitor_k,
                                phase_e: ephase.as_ptr(),
                                phase_h: hphase.as_ptr(),
                                output,
                                frequencies: nf,
                                start_step: 0,
                                end_step: plan.request.steps,
                            },
                            by_nxy: Divider::new(nxy).unwrap(),
                        };
                        let reference_observer = plane(
                            &reference_view.base.base,
                            reference_plane.as_mut_ptr(),
                            candidate.nxy as u32,
                        );
                        let compact_observer =
                            plane(&compact_view.base.base, compact_plane.as_mut_ptr(), 1);
                        let mut reference_loss =
                            vec![Complex64::default(); nf * full_loss_indices.len()];
                        let mut compact_loss =
                            vec![Complex64::default(); nf * compact_loss_indices.len()];
                        let loss = |yee, indices: &[usize], output| LossDftIndexedView {
                            base: LossDftView {
                                yee,
                                indices: indices.as_ptr(),
                                phase_e: ephase.as_ptr(),
                                output,
                                count: indices.len(),
                                frequencies: nf,
                            },
                            by_count: Divider::new(indices.len().max(1) as u32).unwrap(),
                        };
                        let reference_loss_observer = loss(
                            &reference_view.base.base,
                            &full_loss_indices,
                            reference_loss.as_mut_ptr(),
                        );
                        let compact_loss_observer = loss(
                            &compact_view.base.base,
                            &compact_loss_indices,
                            compact_loss.as_mut_ptr(),
                        );
                        for step in 0..plan.request.steps {
                            // SAFETY: Complete owned buffers, live same clocks,
                            // immutable coefficients and sequential H/E stages.
                            unsafe {
                                for q in 0..candidate.cells {
                                    magnetic_item(&reference_view, q);
                                }
                                for k in 0..candidate.nz {
                                    magnetic_item(&candidate_view, k * candidate.nxy);
                                    magnetic_item(&compact_view, k);
                                }
                            }
                            broadcast(&mut actual, &[3, 4, 5, 8, 9], &candidate);
                            // SAFETY: Both full H stages completed before E.
                            unsafe {
                                for q in 0..candidate.cells {
                                    electric_item(&reference_view, q);
                                }
                                for k in 0..candidate.nz {
                                    electric_item(&candidate_view, k * candidate.nxy);
                                    electric_item(&compact_view, k);
                                }
                            }
                            broadcast(&mut actual, &[0, 1, 2, 6, 7], &candidate);
                            // SAFETY: Immutable completed fields; each actual
                            // spectral output owns its unchanged accumulation.
                            unsafe {
                                for t in 0..reference_plane.len() {
                                    plane_dft_item(&reference_observer, t);
                                }
                                for t in 0..compact_plane.len() {
                                    plane_dft_item(&compact_observer, t);
                                }
                                for t in 0..reference_loss.len() {
                                    loss_dft_item(&reference_loss_observer, t);
                                }
                                for t in 0..compact_loss.len() {
                                    loss_dft_item(&compact_loss_observer, t);
                                }
                            }
                            reference_clock += 1;
                            candidate_clock += 1;
                            compact_clock += 1;
                            for c in 0..10 {
                                for (q, (&a, &b)) in expected[c].iter().zip(&actual[c]).enumerate()
                                {
                                    assert_eq!(
                                        a.to_bits(),
                                        b.to_bits(),
                                        "{grid:?} {kind:?} col{column} seeded{seeded} step{step} field{c} q{q}"
                                    );
                                    assert_eq!(
                                        a.to_bits(),
                                        compact[c][q / candidate.nxy].to_bits(),
                                        "compressed {grid:?} {kind:?} col{column} seeded{seeded} step{step} field{c} q{q}"
                                    );
                                }
                            }
                            candidate.validate_state(state_refs(&actual)).unwrap();
                        }
                        assert_eq!(reference_clock, candidate_clock);
                        assert_eq!(reference_clock, compact_clock);
                        assert_eq!(candidate_clock as usize, plan.request.steps);
                        for (q, &value) in reference_plane.iter().enumerate() {
                            let compact = compact_plane[q / candidate.nxy];
                            assert_eq!(
                                (value.re.to_bits(), value.im.to_bits()),
                                (compact.re.to_bits(), compact.im.to_bits()),
                                "plane DFT {grid:?} {kind:?} col{column} seeded{seeded} q{q}"
                            );
                        }
                        if let Some(uniform) = &uniform_loss {
                            let compact_values: Vec<_> = compact_loss
                                .iter()
                                .map(|v| metaclaw_harp::floquet::modal::C::new(v.re, v.im))
                                .collect();
                            let expanded = uniform
                                .expand_for_diagnostic(&compact_values, nf, reference_loss.len())
                                .unwrap();
                            let mut expected_watts = vec![0.; nf];
                            for fi in 0..nf {
                                for (q, &(_, _, weight)) in plan.loss_indices.iter().enumerate() {
                                    let v = reference_loss[fi * plan.loss_indices.len() + q];
                                    let w = expanded[fi * plan.loss_indices.len() + q];
                                    assert_eq!(
                                        (v.re.to_bits(), v.im.to_bits()),
                                        (w.re.to_bits(), w.im.to_bits())
                                    );
                                    expected_watts[fi] +=
                                        0.5 * weight * (v.re * v.re + v.im * v.im);
                                }
                            }
                            let actual_watts = uniform.spectral_watts(&compact_values, nf).unwrap();
                            assert_eq!(
                                expected_watts
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect::<Vec<_>>(),
                                actual_watts.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                            );
                        }
                        actual.iter_mut().for_each(|v| v.fill(0.));
                        candidate.validate_reset(state_refs(&actual)).unwrap();
                    }
                }
            }
        }
    }
}
