//! Coherent, zero-initial-state superposition of saved linear responses.
//!
//! Coefficients multiply the supplied excitation columns in their supplied
//! order. They are not assumed to be the incident waves: terminated Norton
//! excitations may have a non-diagonal incident-wave matrix. Every frequency
//! uses that complete matrix to recover S and the active contributions.
//! Metadata is a caller attestation, compared exactly; this module cannot prove
//! that two saved files actually came from the claimed operator.

use super::{
    Complex64, MAX_PORTS, MAX_SAMPLES, NetworkError, Result, WaveConvention, checked_right_solve,
};
use nalgebra::DMatrix;
use std::collections::BTreeSet;

/// Everything defining a linear response basis, excluding excitation choice.
/// Identity strings are opaque, stable caller-provided identifiers.
#[derive(Clone, Debug, PartialEq)]
pub struct OperatorMetadata {
    pub operator_id: String,
    pub geometry_id: String,
    pub material_id: String,
    pub grid_id: String,
    /// Includes time step, start time, window, and Fourier convention.
    pub time_id: String,
    pub boundary_id: String,
    pub solver_id: String,
    pub source_normalization: String,
    pub port_ids: Vec<String>,
    pub frequencies_hz: Vec<f64>,
    pub reference_impedances: Vec<Complex64>,
    pub convention: WaveConvention,
    pub observable_ids: Vec<String>,
    pub observable_normalization: String,
    pub zero_initial_state: bool,
}

/// One saved single-port drive; rows are frequencies, columns are ports or
/// observable samples. `excited_port` identifies the drive, not an assumption
/// that the incident matrix has only one nonzero element in this column.
#[derive(Clone, Debug)]
pub struct ExcitationResponse {
    pub metadata: OperatorMetadata,
    pub excited_port: usize,
    pub incident: Vec<Vec<Complex64>>,
    pub reflected: Vec<Vec<Complex64>>,
    pub observables: Option<Vec<Vec<Complex64>>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReweightedResponse {
    pub incident: Vec<Vec<Complex64>>,
    pub reflected: Vec<Vec<Complex64>>,
    pub observables: Option<Vec<Vec<Complex64>>>,
    /// b_i/a_i, absent exactly when a_i is zero.
    pub active_reflection: Vec<Vec<Option<Complex64>>>,
    /// Per frequency/receiving port: S_ij a_j/a_i for every incident port j.
    /// Summing a present row gives that port's active reflection coefficient.
    pub active_s_contributions: Vec<Vec<Option<Vec<Complex64>>>>,
    /// Re(V I*) for RMS phasors and current entering the network.
    pub accepted_power_by_port: Vec<Vec<f64>>,
    pub total_accepted_power: Vec<f64>,
}

fn finite(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

impl OperatorMetadata {
    pub fn validate(&self) -> Result<()> {
        let names = [
            &self.operator_id,
            &self.geometry_id,
            &self.material_id,
            &self.grid_id,
            &self.time_id,
            &self.boundary_id,
            &self.solver_id,
            &self.source_normalization,
        ];
        let n = self.port_ids.len();
        if names.iter().any(|s| s.trim().is_empty())
            || n == 0
            || n > MAX_PORTS
            || self.reference_impedances.len() != n
            || self.port_ids.iter().any(|s| s.trim().is_empty())
            || self.port_ids.iter().collect::<BTreeSet<_>>().len() != n
            || self
                .reference_impedances
                .iter()
                .any(|z| !finite(*z) || z.re <= 0. || !z.norm().is_finite())
            || self.frequencies_hz.is_empty()
            || self.frequencies_hz.len() > MAX_SAMPLES
            || self
                .frequencies_hz
                .iter()
                .any(|f| !f.is_finite() || *f <= 0.)
            || self.frequencies_hz.windows(2).any(|f| f[0] >= f[1])
            || self.observable_ids.iter().any(|s| s.trim().is_empty())
            || self.observable_ids.iter().collect::<BTreeSet<_>>().len()
                != self.observable_ids.len()
            || (!self.observable_ids.is_empty() && self.observable_normalization.trim().is_empty())
        {
            return Err("Source metadata requires complete identities, ordered frequencies, ports, references and observable definitions.".into());
        }
        if !self.zero_initial_state {
            return Err("Source re-weighting requires zero initial state or separately removed homogeneous response.".into());
        }
        Ok(())
    }
}

/// Exact compatibility check exposed independently of the saved samples.
/// No interpolation, time alignment, normalization change or omitted metadata
/// is guessed. Differences require a new common response basis.
pub fn check_compatibility(left: &OperatorMetadata, right: &OperatorMetadata) -> Result<()> {
    left.validate()?;
    right.validate()?;
    if left != right {
        return Err("Stored responses do not share one operator identity and complete normalization metadata.".into());
    }
    Ok(())
}

fn validate_rows(rows: &[Vec<Complex64>], frequencies: usize, width: usize) -> bool {
    rows.len() == frequencies
        && rows
            .iter()
            .all(|row| row.len() == width && row.iter().all(|z| finite(*z)))
}

/// Real power entering one port. Complex pseudo waves are not orthogonal in
/// power; reconstructing RMS V and I retains their interference term.
pub fn accepted_power(
    a: Complex64,
    b: Complex64,
    reference: Complex64,
    convention: WaveConvention,
) -> Result<f64> {
    if !finite(a)
        || !finite(b)
        || !finite(reference)
        || reference.re <= 0.
        || !reference.norm().is_finite()
    {
        return Err(
            "Accepted power requires finite waves and a positive-real reference impedance.".into(),
        );
    }
    let value = match convention {
        WaveConvention::Power => a.norm_sqr() - b.norm_sqr(),
        WaveConvention::Pseudo => {
            let scale = reference.norm() / reference.re.sqrt();
            let voltage = (a + b) * scale;
            let current = (a - b) * scale / reference;
            (voltage * current.conj()).re
        }
    };
    if !value.is_finite() {
        return Err("Accepted power overflowed the finite numeric range.".into());
    }
    Ok(value)
}

/// Combine a complete set of N saved single-port excitations without a solve.
/// For repeated coefficients, prepare [`PreparedResponses`] once instead.
pub fn reweight(
    responses: &[ExcitationResponse],
    coefficients: &[Complex64],
) -> Result<ReweightedResponse> {
    PreparedResponses::new(responses)?.reweight(coefficients)
}

/// Validated immutable response basis with cached S at every frequency.
/// Preparation costs O(F N^3), adds 16 F N^2 bytes of complex matrix storage,
/// and borrows all recorded waves/observables. Each subsequent reweight costs
/// O(F N^2 + F N M) for M observables. No field step or GPU operation is added.
pub struct PreparedResponses<'a> {
    responses: &'a [ExcitationResponse],
    scattering: Vec<DMatrix<Complex64>>,
}

impl<'a> PreparedResponses<'a> {
    pub fn new(responses: &'a [ExcitationResponse]) -> Result<Self> {
        let metadata = &responses
            .first()
            .ok_or_else(|| NetworkError("A complete response basis is required.".into()))?
            .metadata;
        metadata.validate()?;
        let n = metadata.port_ids.len();
        let nf = metadata.frequencies_hz.len();
        let no = metadata.observable_ids.len();
        if responses.len() != n {
            return Err("Saved responses must contain exactly one finite column per port.".into());
        }
        let mut drives = BTreeSet::new();
        for response in responses {
            check_compatibility(metadata, &response.metadata)?;
            if response.excited_port >= n
                || !drives.insert(response.excited_port)
                || !validate_rows(&response.incident, nf, n)
                || !validate_rows(&response.reflected, nf, n)
                || match &response.observables {
                    Some(rows) => no == 0 || !validate_rows(rows, nf, no),
                    None => no != 0,
                }
            {
                return Err("Stored source columns require distinct drive ports and complete finite wave and observable arrays.".into());
            }
        }
        let scattering = (0..nf)
            .map(|f| {
                let incident_matrix =
                    DMatrix::from_fn(n, n, |p, column| responses[column].incident[f][p]);
                let reflected_matrix =
                    DMatrix::from_fn(n, n, |p, column| responses[column].reflected[f][p]);
                checked_right_solve(&incident_matrix, &reflected_matrix, "Incident source basis")
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            responses,
            scattering,
        })
    }

    /// Metadata was validated at preparation and cannot mutate while borrowed.
    pub fn metadata(&self) -> &OperatorMetadata {
        &self.responses[0].metadata
    }

    pub fn reweight(&self, coefficients: &[Complex64]) -> Result<ReweightedResponse> {
        let responses = self.responses;
        let metadata = self.metadata();
        let n = metadata.port_ids.len();
        let nf = metadata.frequencies_hz.len();
        let no = metadata.observable_ids.len();
        if coefficients.len() != n || coefficients.iter().any(|z| !finite(*z)) {
            return Err(
                "Source coefficients must contain exactly one finite value per recorded response."
                    .into(),
            );
        }
        let mut output = ReweightedResponse {
            incident: Vec::with_capacity(nf),
            reflected: Vec::with_capacity(nf),
            observables: (no > 0).then(|| Vec::with_capacity(nf)),
            active_reflection: Vec::with_capacity(nf),
            active_s_contributions: Vec::with_capacity(nf),
            accepted_power_by_port: Vec::with_capacity(nf),
            total_accepted_power: Vec::with_capacity(nf),
        };
        for f in 0..nf {
            let s = &self.scattering[f];
            let a: Vec<_> = (0..n)
                .map(|p| {
                    responses
                        .iter()
                        .zip(coefficients)
                        .map(|(response, c)| response.incident[f][p] * c)
                        .sum()
                })
                .collect();
            let b: Vec<_> = (0..n)
                .map(|p| {
                    responses
                        .iter()
                        .zip(coefficients)
                        .map(|(response, c)| response.reflected[f][p] * c)
                        .sum()
                })
                .collect();
            if a.iter().chain(&b).any(|z| !finite(*z)) {
                return Err("Source re-weighting overflowed the finite numeric range.".into());
            }
            let mut active = Vec::with_capacity(n);
            let mut contributions = Vec::with_capacity(n);
            let mut power = Vec::with_capacity(n);
            for p in 0..n {
                if a[p] == Complex64::new(0., 0.) {
                    active.push(None);
                    contributions.push(None);
                } else {
                    let reflection = b[p] / a[p];
                    let row: Vec<_> = (0..n).map(|j| s[(p, j)] * (a[j] / a[p])).collect();
                    if !finite(reflection) || row.iter().any(|z| !finite(*z)) {
                        return Err(
                            "Active scattering normalization overflowed the finite numeric range."
                                .into(),
                        );
                    }
                    active.push(Some(reflection));
                    contributions.push(Some(row));
                }
                power.push(accepted_power(
                    a[p],
                    b[p],
                    metadata.reference_impedances[p],
                    metadata.convention,
                )?);
            }
            let total = power.iter().sum();
            if !f64::is_finite(total) {
                return Err("Total accepted power overflowed the finite numeric range.".into());
            }
            if let Some(observables) = output.observables.as_mut() {
                let mut row = vec![Complex64::new(0., 0.); no];
                for (response, coefficient) in responses.iter().zip(coefficients) {
                    for (value, sample) in row
                        .iter_mut()
                        .zip(&response.observables.as_ref().unwrap()[f])
                    {
                        *value += sample * coefficient;
                    }
                }
                if row.iter().any(|z| !finite(*z)) {
                    return Err(
                        "Observable re-weighting overflowed the finite numeric range.".into(),
                    );
                }
                observables.push(row);
            }
            output.incident.push(a);
            output.reflected.push(b);
            output.active_reflection.push(active);
            output.active_s_contributions.push(contributions);
            output.accepted_power_by_port.push(power);
            output.total_accepted_power.push(total);
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(re: f64, im: f64) -> Complex64 {
        Complex64::new(re, im)
    }

    fn basis() -> Vec<ExcitationResponse> {
        let metadata = OperatorMetadata {
            operator_id: "operator-1".into(),
            geometry_id: "geometry-1".into(),
            material_id: "material-1".into(),
            grid_id: "grid-1".into(),
            time_id: "time-1".into(),
            boundary_id: "boundary-1".into(),
            solver_id: "solver-1".into(),
            source_normalization: "unit-voltage".into(),
            port_ids: vec!["p0".into(), "p1".into()],
            frequencies_hz: vec![1e9],
            reference_impedances: vec![c(50., 0.); 2],
            convention: WaveConvention::Power,
            observable_ids: vec!["Ex".into(), "Ey".into()],
            observable_normalization: "V/m:exp(+jwt)".into(),
            zero_initial_state: true,
        };
        vec![
            ExcitationResponse {
                metadata: metadata.clone(),
                excited_port: 0,
                incident: vec![vec![c(1., 0.1), c(0.1, 0.)]],
                reflected: vec![vec![c(0.2, 0.), c(0.3, 0.1)]],
                observables: Some(vec![vec![c(2., 1.), c(-1., 0.2)]]),
            },
            ExcitationResponse {
                metadata,
                excited_port: 1,
                incident: vec![vec![c(0.2, -0.1), c(1., 0.)]],
                reflected: vec![vec![c(0.4, 0.), c(0.1, -0.2)]],
                observables: Some(vec![vec![c(1., -0.5), c(3., 0.)]]),
            },
        ]
    }

    #[test]
    fn reweight_matches_direct_complex_sum_and_active_s() {
        let responses = basis();
        let coefficients = [c(0.3, 0.8), c(-0.5, 0.2)];
        let result = reweight(&responses, &coefficients).unwrap();
        let mut max_error: f64 = 0.;
        let mut squared_error = 0.;
        let mut squared_reference = 0.;
        for p in 0..2 {
            let a = responses[0].incident[0][p] * coefficients[0]
                + responses[1].incident[0][p] * coefficients[1];
            let b = responses[0].reflected[0][p] * coefficients[0]
                + responses[1].reflected[0][p] * coefficients[1];
            let o = responses[0].observables.as_ref().unwrap()[0][p] * coefficients[0]
                + responses[1].observables.as_ref().unwrap()[0][p] * coefficients[1];
            for (actual, expected) in [
                (result.incident[0][p], a),
                (result.reflected[0][p], b),
                (result.observables.as_ref().unwrap()[0][p], o),
            ] {
                squared_error += (actual - expected).norm_sqr();
                squared_reference += expected.norm_sqr();
            }
            max_error = max_error
                .max((result.incident[0][p] - a).norm())
                .max((result.reflected[0][p] - b).norm())
                .max((result.observables.as_ref().unwrap()[0][p] - o).norm());
            let sum: Complex64 = result.active_s_contributions[0][p]
                .as_ref()
                .unwrap()
                .iter()
                .sum();
            max_error = max_error.max((sum - result.active_reflection[0][p].unwrap()).norm());
        }
        println!("source_reweight_max_absolute_error={max_error:.17e}");
        let relative_error = squared_error.sqrt() / squared_reference.sqrt().max(1e-30);
        println!("source_reweight_relative_error={relative_error:.17e}");
        assert!(relative_error <= 1e-10);
        assert!(max_error <= 1e-10);
    }

    #[test]
    fn zero_incident_is_undefined_not_zero_reflection() {
        let mut responses = basis();
        responses[0].incident = vec![vec![c(1., 0.), c(0., 0.)]];
        responses[1].incident = vec![vec![c(0., 0.), c(1., 0.)]];
        let output = reweight(&responses, &[c(1., 0.), c(0., 0.)]).unwrap();
        assert_eq!(output.active_reflection[0][1], None);
        assert_eq!(output.active_s_contributions[0][1], None);
        assert!(output.accepted_power_by_port[0][1] < 0.);
    }

    #[test]
    fn prepared_basis_reuses_scattering_for_different_source_coefficients() {
        let responses = basis();
        let prepared = PreparedResponses::new(&responses).unwrap();
        assert_eq!(prepared.metadata(), &responses[0].metadata);
        for coefficients in [
            [c(0.3, 0.8), c(-0.5, 0.2)],
            [c(-0.7, 0.1), c(0.6, -0.2)],
            [c(0., 0.), c(0., 0.)],
        ] {
            assert_eq!(
                prepared.reweight(&coefficients).unwrap(),
                reweight(&responses, &coefficients).unwrap()
            );
        }
        assert!(prepared.reweight(&[c(1., 0.)]).is_err());
        assert!(prepared.reweight(&[c(f64::NAN, 0.), c(1., 0.)]).is_err());
    }

    #[test]
    fn complex_pseudo_power_matches_terminal_power() {
        let z = c(37., 29.);
        let v = c(2., -0.7);
        let i = c(0.04, 0.03);
        let k = z.re.sqrt() / (2. * z.norm());
        let a = (v + z * i) * k;
        let b = (v - z * i) * k;
        let got = accepted_power(a, b, z, WaveConvention::Pseudo).unwrap();
        let expected = (v * i.conj()).re;
        let mut relative_error = (got - expected).abs() / expected.abs().max(1e-30);
        assert!((got - expected).abs() <= 1e-13);
        assert!((a.norm_sqr() - b.norm_sqr() - expected).abs() > 1e-3);
        let pa = (v + z * i) / (2. * z.re.sqrt());
        let pb = (v - z.conj() * i) / (2. * z.re.sqrt());
        relative_error = relative_error.max(
            (accepted_power(pa, pb, z, WaveConvention::Power).unwrap() - expected).abs()
                / expected.abs().max(1e-30),
        );
        println!("accepted_power_relative_error={relative_error:.17e}");
        assert!(relative_error <= 1e-10);
        assert!(
            (accepted_power(pa, pb, z, WaveConvention::Power).unwrap() - expected).abs() <= 1e-13
        );
    }

    #[test]
    fn mismatched_metadata_and_deficient_basis_are_refused() {
        let original = basis();
        let mut changed = original[0].metadata.clone();
        changed.operator_id.push('x');
        assert!(check_compatibility(&original[0].metadata, &changed).is_err());
        changed = original[0].metadata.clone();
        changed.frequencies_hz[0] += 1.;
        assert!(check_compatibility(&original[0].metadata, &changed).is_err());
        changed = original[0].metadata.clone();
        changed.observable_normalization.push('x');
        assert!(check_compatibility(&original[0].metadata, &changed).is_err());
        changed = original[0].metadata.clone();
        changed.zero_initial_state = false;
        assert!(check_compatibility(&original[0].metadata, &changed).is_err());
        let mut responses = original.clone();
        responses[1].incident = responses[0].incident.clone();
        assert!(
            reweight(&responses, &[c(1., 0.); 2])
                .unwrap_err()
                .to_string()
                .contains("condition number")
        );
        let mut responses = original.clone();
        responses[1].excited_port = 0;
        assert!(reweight(&responses, &[c(1., 0.); 2]).is_err());
        let mut responses = original;
        responses[1].observables = None;
        assert!(reweight(&responses, &[c(1., 0.); 2]).is_err());
    }
}
