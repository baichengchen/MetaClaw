//! Direct declared modal field/edge observers, without projecting large matrices.
use super::operator::System;
use super::{C, Result, finite, require};
use serde_json::{Value, json};
pub const ID: &str = "metaclaw.pcb-direct-modal-observers/1";
pub const Q: [[f64; 3]; 4] = [
    [std::f64::consts::FRAC_1_SQRT_2, 0., 0.5],
    [-std::f64::consts::FRAC_1_SQRT_2, 0., 0.5],
    [0., std::f64::consts::FRAC_1_SQRT_2, -0.5],
    [0., -std::f64::consts::FRAC_1_SQRT_2, -0.5],
];
pub(super) const INTEGER: [[f64; 3]; 3] = [[1., -1., 0.], [1., 1., 2.], [1., 1., 0.]];
pub(super) const FACTOR: [f64; 3] = [
    std::f64::consts::FRAC_1_SQRT_2,
    std::f64::consts::FRAC_1_SQRT_2,
    1.,
];
#[derive(Clone, Copy, Default)]
pub(super) struct Sum {
    value: f64,
    error: f64,
}
impl Sum {
    pub(super) fn add(&mut self, x: f64) {
        let t = self.value + x;
        self.error += if self.value.abs() >= x.abs() {
            (self.value - t) + x
        } else {
            (x - t) + self.value
        };
        self.value = t;
    }
    pub(super) fn total(self) -> f64 {
        self.value + self.error
    }
}
pub(super) fn gradient(
    fields: &[Vec<C>],
    cell: usize,
    other: Option<usize>,
    terminal: usize,
    mode: usize,
) -> f64 {
    let mut sum = Sum::default();
    // Do not first subtract separately rounded unit-field gradients, and do not
    // subtract separately rounded combined node potentials. Both lose weak flux.
    for (i, field) in fields.iter().enumerate() {
        sum.add(INTEGER[mode][i] * field[cell].re);
        sum.add(
            -INTEGER[mode][i] * other.map_or(if i == terminal { 1. } else { 0. }, |j| field[j].re),
        );
    }
    FACTOR[mode] * sum.total()
}
/// Fixed Jacobi rotations, retaining every signed eigenvalue. No magnitude cutoff.
pub fn spectrum(matrix: [[f64; 3]; 3]) -> Result<Value> {
    require(
        matrix.iter().flatten().all(|x| x.is_finite())
            && (0..3).all(|i| (0..3).all(|j| matrix[i][j] == matrix[j][i])),
        "modal spectrum requires finite symmetric bilinear Gram",
    )?;
    let mut a = matrix;
    let mut vectors = [[0.; 3]; 3];
    for (i, row) in vectors.iter_mut().enumerate() {
        row[i] = 1.;
    }
    for _ in 0..12 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let off = a[p][q];
            if off == 0. {
                continue;
            }
            let delta = a[q][q] - a[p][p];
            let t = if delta == 0. {
                off.signum()
            } else {
                2. * off / (delta + delta.signum() * delta.hypot(2. * off))
            };
            let c = 1. / (1. + t * t).sqrt();
            let s = t * c;
            a[p][p] -= t * off;
            a[q][q] += t * off;
            a[p][q] = 0.;
            a[q][p] = 0.;
            for k in [0, 1, 2] {
                if k == p || k == q {
                    continue;
                }
                let (u, v) = (a[k][p], a[k][q]);
                a[k][p] = c * u - s * v;
                a[p][k] = a[k][p];
                a[k][q] = s * u + c * v;
                a[q][k] = a[k][q];
            }
            for row in &mut vectors {
                let (u, v) = (row[p], row[q]);
                row[p] = c * u - s * v;
                row[q] = s * u + c * v;
            }
        }
    }
    let mut order = [0usize, 1, 2];
    order.sort_by(|i, j| a[*i][*i].total_cmp(&a[*j][*j]));
    let values = order.map(|i| a[i][i]);
    let mut residual: f64 = 0.;
    let mut orthogonality: f64 = 0.;
    for i in 0..3 {
        for j in 0..3 {
            let av = (0..3).map(|k| matrix[i][k] * vectors[k][j]).sum::<f64>();
            residual = residual.hypot(av - vectors[i][j] * a[j][j]);
            let vv = (0..3).map(|k| vectors[k][i] * vectors[k][j]).sum::<f64>();
            orthogonality = orthogonality.hypot(vv - if i == j { 1. } else { 0. });
        }
    }
    require(
        values.iter().all(|x| x.is_finite()) && residual.is_finite() && orthogonality.is_finite(),
        "nonfinite modal spectrum",
    )?;
    Ok(
        json!({"method":"fixed12-sweep3x3Jacobi/no-threshold-no-clipping","eigenvalues_S":values,"raw_eigen_residual_Frobenius_S":residual,"raw_orthogonality_defect_Frobenius":orthogonality,"negative_values_retained":true}),
    )
}
pub fn observe(a: &System, fields: &[Vec<C>], shares: &[f64]) -> Result<Value> {
    require(
        fields.len() == 3
            && fields.iter().all(|f| {
                f.len() == a.diagonal.len()
                    && f.iter()
                        .all(|v| finite(*v) && v.im == 0. && v.re.abs() < 1e10)
            }),
        "direct modal observer needs exactly3 finite real bound unit-terminal fields",
    )?;
    require(
        !a.gauge_transformed
            && a.mass.iter().all(|v| *v == C::default())
            && shares.len() == a.edges.len()
            && shares.iter().all(|s| s.is_finite() && *s >= 0. && *s <= 1.),
        "direct DC observer forbids gauge/mass/invalid material shares",
    )?;
    let mut cu = [[Sum::default(); 3]; 3];
    let mut diel = cu;
    let mut total = cu;
    let mut add = |g: f64, share: f64, d: [f64; 3]| {
        for i in 0..3 {
            for j in 0..3 {
                let value = g * (d[i] * d[j]);
                cu[i][j].add(value * share);
                diel[i][j].add(value * (1. - share));
                total[i][j].add(value);
            }
        }
    };
    for (edge, &share) in a.edges.iter().zip(shares) {
        require(
            edge.a < a.diagonal.len()
                && edge.b < a.diagonal.len()
                && edge.g.im == 0.
                && edge.g.re.is_finite()
                && edge.g.re > 0.,
            "invalid direct DC edge",
        )?;
        add(
            edge.g.re,
            share,
            std::array::from_fn(|m| gradient(fields, edge.a, Some(edge.b), 0, m)),
        );
    }
    for edge in &a.boundary {
        require(
            edge.cell < a.diagonal.len()
                && edge.terminal < 4
                && edge.g.im == 0.
                && edge.g.re.is_finite()
                && edge.g.re > 0.,
            "invalid direct DC terminal",
        )?;
        add(
            edge.g.re,
            1.,
            std::array::from_fn(|m| gradient(fields, edge.cell, None, edge.terminal, m)),
        );
    }
    let finish = |x: [[Sum; 3]; 3]| x.map(|r| r.map(|s| s.total()));
    let copper = finish(cu);
    let dielectric = finish(diel);
    let energy = finish(total);
    require(
        copper
            .iter()
            .flatten()
            .chain(dielectric.iter().flatten())
            .chain(energy.iter().flatten())
            .all(|x| x.is_finite()),
        "nonfinite direct modal Gram",
    )?;
    Ok(
        json!({"observer_id":ID,"terminal_order":["signal_left","signal_right","ground_left","ground_right"],"mode_order":["signal-longitudinal-odd","ground-longitudinal-odd","signal-ground-common-even"],"terminal_mode_columns_V":Q,"gradient_integer_coefficients_from_first3_unit_fields":INTEGER,"gradient_factors":FACTOR,"arithmetic":"Neumaier compensated integer-weight field sum BEFORE gradient products; compensated per-material Gram; no large-matrix projection","copper_power_Gram_S":copper,"dielectric_power_Gram_S":dielectric,"total_energy_Gram_S":energy,"copper_spectrum":spectrum(copper)?,"dielectric_spectrum":spectrum(dielectric)?,"total_energy_spectrum":spectrum(energy)?,"weak_leakage_mode":{"voltage_V":[0.5,0.5,-0.5,-0.5],"copper_W":copper[2][2],"dielectric_W":dielectric[2][2],"total_energy_W":energy[2][2]},"legacy_flux_and_naive_observers_retained":true,"physical_qualified":false}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (System, Vec<Vec<C>>, f64) {
        let g = 2f64.powi(20);
        let leak = 2f64.powi(-10);
        let mut a = System::new(2);
        a.edge(0, 1, C::new(leak, 0.)).unwrap();
        for t in 0..4 {
            a.boundary(t / 2, t, C::new(g, 0.)).unwrap();
        }
        let hi = (2. * g + leak) / (4. * (g + leak));
        let lo = leak / (4. * (g + leak));
        let fields = vec![
            vec![C::new(hi, 0.), C::new(lo, 0.)],
            vec![C::new(hi, 0.), C::new(lo, 0.)],
            vec![C::new(lo, 0.), C::new(hi, 0.)],
        ];
        (a, fields, g * leak * leak / (g + leak).powi(2))
    }
    #[test]
    fn independent_high_contrast_weak_power_survives_naive_projection_cancellation() {
        let (a, f, exact) = fixture();
        let v = observe(&a, &f, &[0.]).unwrap();
        let weak = v["weak_leakage_mode"]["copper_W"].as_f64().unwrap();
        assert!((weak / exact - 1.).abs() < 1e-7);
        assert!(weak > 0.);
        let mut fields = f.clone();
        fields.push(
            (0..2)
                .map(|i| C::new(1., 0.) - f.iter().map(|f| f[i]).sum::<C>())
                .collect(),
        );
        let mut naive = [[0.; 4]; 4];
        for e in &a.boundary {
            for i in 0..4 {
                for j in 0..4 {
                    naive[i][j] += e.g.re
                        * (fields[i][e.cell].re - if e.terminal == i { 1. } else { 0. })
                        * (fields[j][e.cell].re - if e.terminal == j { 1. } else { 0. });
                }
            }
        }
        let mode = [0.5, 0.5, -0.5, -0.5];
        let naive_power = (0..4)
            .map(|i| mode[i] * (0..4).map(|j| naive[i][j] * mode[j]).sum::<f64>())
            .sum::<f64>();
        assert!(
            (naive_power - exact).abs() > 0.1 * exact,
            "fixture must expose old cancellation"
        );
        for i in 0..2 {
            assert!(v["copper_power_Gram_S"][i][2].as_f64().unwrap().abs() < 1e-15);
            assert!(
                (v["copper_power_Gram_S"][i][i].as_f64().unwrap() / 2f64.powi(20) - 1.).abs()
                    < 1e-14
            );
        }
        assert!(
            (v["copper_spectrum"]["eigenvalues_S"][0].as_f64().unwrap() / exact - 1.).abs() < 1e-7
        );
    }
    #[test]
    fn compensated_sum_keeps_weak_terms_and_observer_refuses_unbound_fields() {
        let mut s = Sum::default();
        for x in [1e16, 1., -1e16] {
            s.add(x);
        }
        assert_eq!(s.total(), 1.);
        let (a, mut f, _) = fixture();
        assert!(observe(&a, &f, &[]).is_err());
        f[0][0].im = 1.;
        assert!(observe(&a, &f, &[0.]).is_err());
        f[0][0] = C::new(f64::NAN, 0.);
        assert!(observe(&a, &f, &[0.]).is_err());
        let (a, f, _) = fixture();
        assert!(observe(&a, &f[..2], &[0.]).is_err());
        let mut changed = a;
        changed.mass(0, C::new(1., 0.)).unwrap();
        assert!(observe(&changed, &f, &[0.]).is_err());
    }
    #[test]
    fn spectrum_keeps_signed_weak_modes_and_independent_known_rotated_eigenvalues() {
        let v = spectrum([[2., 1., 0.], [1., 2., 0.], [0., 0., 1e-20]]).unwrap();
        assert_eq!(v["eigenvalues_S"][0].as_f64().unwrap(), 1e-20);
        assert!((v["eigenvalues_S"][1].as_f64().unwrap() - 1.).abs() < 1e-15);
        assert!((v["eigenvalues_S"][2].as_f64().unwrap() - 3.).abs() < 1e-15);
        let v = spectrum([[2., 0., 0.], [0., 3., 0.], [0., 0., -1e-20]]).unwrap();
        assert_eq!(v["eigenvalues_S"][0].as_f64().unwrap(), -1e-20);
        assert!(spectrum([[1., 0., 0.], [1., 1., 0.], [0., 0., 1.]]).is_err());
    }
    #[test]
    fn exact_zero_leakage_control_keeps_its_null_mode_without_clipping() {
        let mut a = System::new(2);
        for t in 0..4 {
            a.boundary(t / 2, t, C::new(2f64.powi(20), 0.)).unwrap();
        }
        let fields = vec![
            vec![C::new(0.5, 0.), C::default()],
            vec![C::new(0.5, 0.), C::default()],
            vec![C::default(), C::new(0.5, 0.)],
        ];
        let observed = observe(&a, &fields, &[]).unwrap();
        assert_eq!(
            observed["weak_leakage_mode"]["copper_W"].as_f64().unwrap(),
            0.
        );
        assert_eq!(
            observed["weak_leakage_mode"]["dielectric_W"]
                .as_f64()
                .unwrap(),
            0.
        );
        assert_eq!(
            observed["copper_spectrum"]["eigenvalues_S"][0]
                .as_f64()
                .unwrap(),
            0.
        );
    }
}
