//! Original planar Rayleigh–Sommerfeld midpoint integral with bounded storage.
//! This is the analytical sheet correction, not a Maxwell propagation kernel.
use crate::planar_weights::C0;
use metaclaw_contracts::{ApiError, ScalarType, checked_array_bytes};
use num_complex::Complex64;
use std::f64::consts::PI;

type Result<T> = std::result::Result<T, ApiError>;

/// A row-major complex matrix; construction verifies its declared dimensions.
#[derive(Debug, Clone)]
pub struct Fields {
    rows: usize,
    columns: usize,
    values: Vec<Complex64>,
}
impl Fields {
    pub fn new(rows: usize, columns: usize, values: Vec<Complex64>) -> Result<Self> {
        if columns == 0
            || columns > 768
            || rows > 262_144
            || rows.checked_mul(columns) != Some(values.len())
            || values
                .iter()
                .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(ApiError::invalid("Invalid planar field matrix"));
        }
        Ok(Self {
            rows,
            columns,
            values,
        })
    }
    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.columns]
    }
    pub fn values(&self) -> &[Complex64] {
        &self.values
    }
    pub fn into_values(self) -> Vec<Complex64> {
        self.values
    }
}

/// The original outgoing exp(-j k R) first integral, retaining the positive
/// normal-side obliquity. `check` runs before allocation and at bounded work
/// intervals; the caller owns cancellation and its absolute deadline. No
/// point-by-surface kernel matrix is allocated. Maximum storage is caller-bound.
// Keep the original six physical arguments together; the last two are explicit
// resource/lifecycle controls, not additional numerical parameters.
#[allow(clippy::too_many_arguments)]
pub fn propagate_correction(
    points: &[[f64; 3]],
    surface: &[[f64; 3]],
    delta_field: &Fields,
    normal: [f64; 3],
    area: f64,
    frequency: f64,
    max_working_bytes: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Fields> {
    check()?;
    // One evaluation appends exact goals and 17x17 diagnostics to the declared
    // 50,000 observation points; a region expands each of at most 32 goals to nine.
    if points.len() > 50_000 + 32 * 9 * (1 + 17 * 17)
        || surface.len() > 262_144
        || delta_field.rows != surface.len()
        || !frequency.is_finite()
        || !(1e6..=1e12).contains(&frequency)
        || !area.is_finite()
        || area <= 0.
        || points
            .iter()
            .chain(surface)
            .any(|p| p.iter().any(|v| !v.is_finite() || v.abs() > 1e6))
        || normal.iter().any(|v| !v.is_finite())
        || (normal.iter().map(|v| v * v).sum::<f64>() - 1.).abs() > 1e-6
    {
        return Err(ApiError::invalid("Invalid planar propagation domain"));
    }
    let bytes = if points.is_empty() {
        0
    } else {
        checked_array_bytes(&[points.len(), delta_field.columns], ScalarType::Complex64)?
    };
    if bytes > max_working_bytes {
        return Err(ApiError::invalid(
            "Planar propagation output exceeds declared working memory",
        ));
    }
    let mut values = vec![Complex64::new(0., 0.); bytes / 16];
    let k = 2. * PI * frequency / C0;
    let singular = C0 / frequency * 1e-4;
    for (p, point) in points.iter().enumerate() {
        check()?;
        let output = &mut values[p * delta_field.columns..(p + 1) * delta_field.columns];
        for (s, source) in surface.iter().enumerate() {
            if s % 1024 == 0 {
                check()?;
            }
            let d: [f64; 3] = std::array::from_fn(|i| point[i] - source[i]);
            let radius = d.iter().map(|v| v * v).sum::<f64>().sqrt();
            if radius < singular {
                return Err(ApiError::invalid(
                    "Observation cannot coincide with a transmission sample",
                ));
            }
            let height: f64 = d.iter().zip(normal).map(|(a, b)| a * b).sum();
            let cosine = height.max(0.) / radius;
            let kernel =
                Complex64::new(0., -k * radius).exp() * Complex64::new(1. / radius, k) * cosine
                    / (2. * PI * radius)
                    * area;
            for (target, source) in output
                .iter_mut()
                .zip(&delta_field.values[s * delta_field.columns..(s + 1) * delta_field.columns])
            {
                *target += kernel * source;
            }
        }
    }
    check()?;
    Fields::new(points.len(), delta_field.columns, values)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run(
        points: &[[f64; 3]],
        surface: &[[f64; 3]],
        field: &Fields,
        normal: [f64; 3],
    ) -> Result<Fields> {
        propagate_correction(
            points,
            surface,
            field,
            normal,
            1e-6,
            60e9,
            1024,
            &mut || Ok(()),
        )
    }
    #[test]
    fn axial_single_sample_has_analytic_outgoing_amplitude_and_phase() {
        let field = Fields::new(1, 1, vec![Complex64::new(1., 0.)]).unwrap();
        let frequency = C0; // one metre vacuum wavelength
        let out = propagate_correction(
            &[[0., 0., 1.]],
            &[[0., 0., 0.]],
            &field,
            [0., 0., 1.],
            1.,
            frequency,
            16,
            &mut || Ok(()),
        )
        .unwrap();
        let expected = Complex64::new(1. / (2. * PI), 1.);
        assert!((out.values[0] - expected).norm() < 1e-14);
    }
    #[test]
    fn reverse_side_is_zero_and_reversing_normal_restores_it() {
        let field = Fields::new(1, 1, vec![Complex64::new(1., 0.2)]).unwrap();
        let down = run(&[[0., 0., -0.2]], &[[0., 0., 0.]], &field, [0., 0., 1.]).unwrap();
        assert_eq!(down.values[0], Complex64::new(0., 0.));
        let up = run(&[[0., 0., 0.2]], &[[0., 0., 0.]], &field, [0., 0., 1.]).unwrap();
        let reversed = run(&[[0., 0., -0.2]], &[[0., 0., 0.]], &field, [0., 0., -1.]).unwrap();
        assert_eq!(up.values, reversed.values);
    }
    #[test]
    fn channels_stay_independent_and_complex_linearity_is_preserved() {
        let scale = Complex64::new(-0.3, 0.7);
        let field = Fields::new(
            2,
            2,
            vec![
                Complex64::new(1., 0.),
                scale,
                Complex64::new(2., 0.),
                2. * scale,
            ],
        )
        .unwrap();
        let out = run(
            &[[0.02, 0., 0.2]],
            &[[0., 0., 0.], [0.003, 0., 0.]],
            &field,
            [0., 0., 1.],
        )
        .unwrap();
        assert!((out.values[1] - scale * out.values[0]).norm() < 1e-14);
    }
    #[test]
    fn invalid_shapes_singularities_memory_and_cancellation_are_errors() {
        assert!(Fields::new(1, 2, vec![Complex64::new(0., 0.)]).is_err());
        let field = Fields::new(1, 1, vec![Complex64::new(1., 0.)]).unwrap();
        assert!(run(&[[0.; 3]], &[[0.; 3]], &field, [0., 0., 1.]).is_err());
        assert!(run(&[[0., 0., 1.]], &[[0.; 3]], &field, [0., 0., 2.]).is_err());
        assert!(
            propagate_correction(
                &[[0., 0., 1.]],
                &[[0.; 3]],
                &field,
                [0., 0., 1.],
                1.,
                60e9,
                15,
                &mut || Ok(())
            )
            .is_err()
        );
        let mut checks = 0;
        let stopped = propagate_correction(
            &[[0., 0., 1.]; 4],
            &[[0.; 3]],
            &field,
            [0., 0., 1.],
            1.,
            60e9,
            128,
            &mut || {
                checks += 1;
                if checks >= 4 {
                    Err(ApiError::invalid("owner_cancel"))
                } else {
                    Ok(())
                }
            },
        );
        assert!(stopped.is_err());
        assert_eq!(checks, 4);
    }
}
