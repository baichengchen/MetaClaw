//! Manufactured source-equation test, not a solved transistor circuit or RF run.
//! Sources force an analytic full internal-state path through the original q/f.
use metaclaw_circuit::{
    DaeModel, JacobianEntries, Result,
    devices::vbic::standard::*,
    periodic::{self, IntegrationMethod, TimeOptions},
};
const HORIZON: f64 = 1e-10;
struct Manufactured {
    p: StandardVbicParameters,
}
impl Manufactured {
    fn exact(&self, t: f64) -> (Vec<f64>, Vec<f64>) {
        let u = t / HORIZON;
        let mut x = self.p.initial_internal([0.2, 0.75, 0., 0.]).to_vec();
        x[3] += 1e-3 * u * u;
        x[7] = 0.001 + 1e-5 * u * u;
        x[8] = 0.001 + 1e-5 * u * u;
        x[9] = if self.p.thermal_profile == ThermalProfile::Isothermal {
            0.
        } else {
            5. + 0.1 * u * u
        };
        let mut dx = vec![0.; 10];
        dx[3] = 2e-3 * u / HORIZON;
        dx[7] = 2e-5 * u / HORIZON;
        dx[8] = 2e-5 * u / HORIZON;
        if self.p.thermal_profile != ThermalProfile::Isothermal {
            dx[9] = 0.2 * u / HORIZON;
        }
        (x, dx)
    }
    fn source(&self, t: f64, out: &mut [f64]) -> Result<()> {
        let (x, dx) = self.exact(t);
        let e = self.p.evaluate_slices([0.2, 0.75, 0., 0.], &x, 298.15)?;
        for (r, value) in out.iter_mut().enumerate() {
            *value = e.current[r + 4]
                + (0..10)
                    .map(|c| e.charge_jacobian[r + 4][c + 4] * dx[c])
                    .sum::<f64>();
        }
        Ok(())
    }
    fn constraints(&self, t: f64, x: &[f64]) -> f64 {
        let mut f = vec![0.; 10];
        self.current(x, &mut f).unwrap();
        let mut s = vec![0.; 10];
        self.source(t, &mut s).unwrap();
        let sum = |rows: &[usize]| rows.iter().map(|r| f[*r] - s[*r]).sum::<f64>().abs();
        sum(&[0, 1, 3, 4]).max(sum(&[2, 5, 6])).max(sum(&[9]))
    }
}
impl DaeModel for Manufactured {
    fn dimension(&self) -> usize {
        10
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out.copy_from_slice(
            &self
                .p
                .evaluate_slices([0.2, 0.75, 0., 0.], x, 298.15)?
                .charge[4..],
        );
        Ok(())
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        out.copy_from_slice(
            &self
                .p
                .evaluate_slices([0.2, 0.75, 0., 0.], x, 298.15)?
                .current[4..],
        );
        Ok(())
    }
    fn charge_increment(&self, a: &[f64], b: &[f64], out: &mut [f64]) -> Result<()> {
        let full = |x: &[f64]| {
            [0.2, 0.75, 0., 0.]
                .into_iter()
                .chain(x.iter().copied())
                .collect::<Vec<_>>()
        };
        out.copy_from_slice(&self.p.charge_increment(&full(a), &full(b), 298.15)?[4..]);
        Ok(())
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<JacobianEntries>> {
        let e = self.p.evaluate_slices([0.2, 0.75, 0., 0.], x, 298.15)?;
        Ok(Some(JacobianEntries {
            dimension: 10,
            charge: (0..10)
                .flat_map(|r| (0..10).map(move |c| (r, c)))
                .map(|(r, c)| (r, c, e.charge_jacobian[r + 4][c + 4]))
                .collect(),
            current: (0..10)
                .flat_map(|r| (0..10).map(move |c| (r, c)))
                .map(|(r, c)| (r, c, e.current_jacobian[r + 4][c + 4]))
                .collect(),
        }))
    }
}
#[test]
fn cth_zero_isothermal_and_named_sh_keep_endpoint_and_stage_constraints() {
    let gamma = 2. - 2f64.sqrt();
    for profile in [
        ThermalProfile::Isothermal,
        ThermalProfile::SelfHeatingCard2015,
    ] {
        let m = Manufactured {
            p: StandardVbicParameters::bfq790_2015(profile),
        };
        let mut basis = Vec::new();
        for (a, b) in [
            (3, Some(4)),
            (3, Some(1)),
            (3, Some(0)),
            (2, Some(5)),
            (6, Some(5)),
            (7, None),
            (8, None),
        ] {
            let mut v = vec![0.; 10];
            v[a] = 1.;
            if let Some(b) = b {
                v[b] = -1.;
            }
            basis.push(v);
        }
        let options = TimeOptions {
            method: IntegrationMethod::ConstrainedTrBdf2,
            charge_rank: Some(7),
            charge_row_basis: basis,
            state_scales: vec![1., 1., 1., 1., 1., 1., 1., 0.001, 0.001, 10.],
            equation_scales: vec![0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.001, 0.001, 1.],
            newton: metaclaw_circuit::numerics::NewtonOptions {
                absolute_tolerance: 1e-11,
                relative_tolerance: 0.,
                max_iterations: 50,
                max_backtracks: 20,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut errors = Vec::new();
        for steps in [8, 16, 32] {
            let source = |t: f64, out: &mut [f64]| m.source(t, out);
            let trajectory =
                periodic::transient(&m, &source, &m.exact(0.).0, 0., HORIZON, steps, &options)
                    .unwrap();
            assert_eq!(trajectory.stage_states.len(), steps);
            let mut error = 0f64;
            for (i, x) in trajectory.states.iter().enumerate() {
                let t = i as f64 * HORIZON / steps as f64;
                let expected = m.exact(t).0;
                for j in 0..10 {
                    error = error.max((x[j] - expected[j]).abs() / options.state_scales[j]);
                }
                assert!(m.constraints(t, x) < 1e-9);
            }
            for (i, x) in trajectory.stage_states.iter().enumerate() {
                let t = (i as f64 + gamma) * HORIZON / steps as f64;
                assert!(m.constraints(t, x) < 1e-9);
            }
            assert!(error < 2e-4, "{profile:?} {steps}: {error}");
            errors.push(error);
        }
        assert!(
            errors[1] < 0.5 * errors[0] && errors[2] < 0.5 * errors[1],
            "{profile:?} {errors:?}"
        );
    }
}
