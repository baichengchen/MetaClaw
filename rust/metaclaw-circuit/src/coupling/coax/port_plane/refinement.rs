//! Fixed-Q terminal quadrature refinements; every level/family is retained.
use super::{C, PortPlaneIntegralSeries, error, expected_wave_response, invalid};
use crate::coupling::coax::{
    BalancedLossMeasurements, FieldLossControls, FieldLossModelComparison,
    compare_field_loss_model, field_loss_thermal_reference,
};
use crate::{Result, hb::Fourier};
use serde::{Deserialize, Serialize};

const COUNTS: [usize; 4] = [64, 128, 256, 512];

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalRefinementModel {
    pub admittance_s: Vec<Fourier>,
    pub port_transfer_v_per_a: Vec<Fourier>,
    pub passive_output_noise_v2_hz: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerminalRefinementInput {
    pub scattering: Vec<Fourier>,
    pub patterns: Vec<PortPlaneIntegralSeries>,
    pub measurements: BalancedLossMeasurements,
    pub controls: FieldLossControls,
    pub model: TerminalRefinementModel,
}
#[derive(Clone, Debug, Serialize)]
pub struct TerminalRefinementLevel {
    pub count: usize,
    pub voltage_basis_rms_v_per_sqrt_w: Vec<Fourier>,
    pub voltage_basis_condition: Option<f64>,
    pub model_agreement: Option<FieldLossModelComparison>,
    pub refusal: Option<String>,
}
#[derive(Clone, Debug, Serialize)]
pub struct TerminalMatrixRefinement {
    pub coarse_count: usize,
    pub fine_count: usize,
    pub weak_eigenvalue_relative: Option<f64>,
    pub strong_eigenvalue_relative: Option<f64>,
    pub complex_cross_normalized_error: Option<f64>,
    pub full_matrix_whitened_relative: Option<f64>,
    pub full_matrix_frobenius_relative: Option<f64>,
    pub norton_output_relative: Option<f64>,
    pub numerical_refinement_accepted: bool,
    pub refusal: Option<String>,
}
#[derive(Clone, Debug, Serialize)]
pub struct TerminalRefinementFamily {
    pub name: String,
    pub levels: Vec<TerminalRefinementLevel>,
    pub adjacent_matrix_refinements: Vec<TerminalMatrixRefinement>,
    pub final_two_matrix_refinements_accepted: bool,
    pub fixed512_model_agreement_accepted: bool,
}
#[derive(Clone, Debug, Serialize)]
pub struct TerminalIntegralRefinement {
    pub frequency_hz: f64,
    pub counts: [usize; 4],
    pub basis_families: Vec<TerminalRefinementFamily>,
    pub all_source_normalizations_accepted: bool,
    pub final_two_local_vector_indicators_accepted: bool,
    pub both_families_final_two_matrix_refinements_accepted: bool,
    pub both_families_fixed512_model_agreement_accepted: bool,
    pub numerical_reference_accepted: bool,
    pub matrix_refinement_gate: f64,
    pub model_agreement_gate: f64,
    pub fixed_reference_count: usize,
    pub selected_passing_basis: bool,
    pub physical_qualified: bool,
    pub limitation: String,
}

fn basis(a: &[Fourier; 2], b: &[Fourier; 2]) -> Vec<Fourier> {
    vec![a[0], b[0], a[1], b[1]]
}
fn superpose(a: &[Fourier; 2], b: &[Fourier; 2]) -> Vec<Fourier> {
    let common = [
        (C::from(a[0]) + C::from(b[0])) / 2_f64.sqrt(),
        (C::from(a[1]) + C::from(b[1])) / 2_f64.sqrt(),
    ]
    .map(Fourier::from);
    let differential = [
        (C::from(a[0]) - C::from(b[0])) / 2_f64.sqrt(),
        (C::from(a[1]) - C::from(b[1])) / 2_f64.sqrt(),
    ]
    .map(Fourier::from);
    basis(&common, &differential)
}

fn normalized_source(
    input: &TerminalRefinementInput,
    pattern: &PortPlaneIntegralSeries,
) -> Result<(bool, bool)> {
    let expected = expected_wave_response(&input.scattering, &pattern.source)?;
    let wave = pattern.source.incident_wave_sqrt_w.map(C::from);
    let r = 1. / 2_f64.sqrt();
    let target = match pattern.source.role.as_str() {
        "P1_only" => [C::new(1., 0.), C::default()],
        "P2_only" => [C::default(), C::new(1., 0.)],
        "common" => [C::new(r, 0.), C::new(r, 0.)],
        "differential" => [C::new(r, 0.), C::new(-r, 0.)],
        _ => {
            return Err(invalid(
                "exact four terminal-refinement source roles required",
            ));
        }
    };
    if (0..2).any(|i| {
        target[i] == C::default()
            && (wave[i] != C::default() || pattern.source.port_powers_w[i] != 0.)
            || (wave[i] - target[i]).norm() > 64. * f64::EPSILON
    }) || pattern.levels.iter().map(|v| v.count).collect::<Vec<_>>() != COUNTS
    {
        return Err(invalid(
            "exact source wave and all64/128/256/512 integral levels required",
        ));
    }
    let mut accepted = true;
    let mut local = true;
    for (index, level) in pattern.levels.iter().enumerate() {
        let v = level.voltage_rms_v.map(C::from);
        let i = level.entering_current_rms_a.map(C::from);
        if v.iter()
            .chain(&i)
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(crate::Error::NonFinite);
        }
        // Recompute normalization and local indicators; serialized flags never
        // confer numerical admission on altered vectors.
        let ve = error(&v, &expected.voltage, 50e-12);
        let ie = error(&i, &expected.current, 1e-12);
        let power = (v[0] * i[0].conj() + v[1] * i[1].conj()).re;
        let power_error = (power - expected.net_power).abs() / expected.incident;
        if [ve, ie, power_error].iter().any(|x| !x.is_finite()) {
            return Err(crate::Error::NonFinite);
        }
        accepted &= ve <= 0.01 && ie <= 0.01 && power_error <= 0.005;
        if index >= 2 {
            let coarse = &pattern.levels[index - 1];
            local &= error(&coarse.voltage_rms_v.map(C::from), &v, 50e-12) <= 0.003
                && error(&coarse.entering_current_rms_a.map(C::from), &i, 1e-12) <= 0.003;
        }
    }
    Ok((accepted, local))
}

fn compare_level(
    input: &TerminalRefinementInput,
    count: usize,
    v: Vec<Fourier>,
) -> TerminalRefinementLevel {
    let result = (|| {
        let reference = field_loss_thermal_reference(&input.measurements, &v, &input.controls)?;
        let comparison = compare_field_loss_model(
            &input.measurements,
            &v,
            &input.controls,
            &input.model.admittance_s,
            &input.model.port_transfer_v_per_a,
            input.model.passive_output_noise_v2_hz,
        )?;
        Ok::<_, crate::Error>((reference.voltage_basis_condition, comparison))
    })();
    match result {
        Ok((condition, comparison)) => TerminalRefinementLevel {
            count,
            voltage_basis_rms_v_per_sqrt_w: v,
            voltage_basis_condition: Some(condition),
            model_agreement: Some(comparison),
            refusal: None,
        },
        Err(error) => TerminalRefinementLevel {
            count,
            voltage_basis_rms_v_per_sqrt_w: v,
            voltage_basis_condition: None,
            model_agreement: None,
            refusal: Some(error.to_string()),
        },
    }
}
fn compare_pair(
    input: &TerminalRefinementInput,
    coarse: &TerminalRefinementLevel,
    fine: &TerminalRefinementLevel,
) -> TerminalMatrixRefinement {
    let result = (|| {
        let original = coarse
            .model_agreement
            .as_ref()
            .ok_or_else(|| invalid("coarse operator refused; no omitted refinement"))?;
        // Treat the coarse fixed-Q Norton operator as the comparison operator;
        // the unchanged helper supplies fine-whitened/eigen/cross/output math.
        compare_field_loss_model(
            &input.measurements,
            &fine.voltage_basis_rms_v_per_sqrt_w,
            &input.controls,
            &original.native_loss_admittance_s,
            &input.model.port_transfer_v_per_a,
            original.field_source_output_noise_at_model_transfer_v2_hz,
        )
    })();
    match result {
        Ok(v) => TerminalMatrixRefinement {
            coarse_count: coarse.count,
            fine_count: fine.count,
            weak_eigenvalue_relative: Some(v.weak_eigenvalue_relative),
            strong_eigenvalue_relative: Some(v.strong_eigenvalue_relative),
            complex_cross_normalized_error: Some(v.complex_q_cross_normalized_error),
            full_matrix_whitened_relative: Some(v.full_matrix_whitened_relative),
            full_matrix_frobenius_relative: Some(v.full_matrix_frobenius_relative),
            norton_output_relative: Some(v.field_source_output_noise_relative),
            numerical_refinement_accepted: v.numerical_comparison_accepted
                && [
                    v.weak_eigenvalue_relative,
                    v.strong_eigenvalue_relative,
                    v.complex_q_cross_normalized_error,
                    v.full_matrix_whitened_relative,
                    v.field_source_output_noise_relative,
                ]
                .iter()
                .all(|x| *x <= 0.01)
                && v.model_terminal_noise_self_consistency_relative <= 1e-7,
            refusal: None,
        },
        Err(error) => TerminalMatrixRefinement {
            coarse_count: coarse.count,
            fine_count: fine.count,
            weak_eigenvalue_relative: None,
            strong_eigenvalue_relative: None,
            complex_cross_normalized_error: None,
            full_matrix_whitened_relative: None,
            full_matrix_frobenius_relative: None,
            norton_output_relative: None,
            numerical_refinement_accepted: false,
            refusal: Some(error.to_string()),
        },
    }
}

/// Fixed four-level, fixed-Q audit. Both basis families and all three adjacent
/// pairs are returned. Only the final two pairs can satisfy convergence; the
/// finest reference is always512 even when another level happens to pass.
pub fn compare_terminal_integral_refinements(
    input: &TerminalRefinementInput,
) -> Result<TerminalIntegralRefinement> {
    if input.patterns.len() != 4 || input.controls.reference_ohms != [50., 50.] {
        return Err(invalid(
            "complete four-source real50-ohm refinement input required",
        ));
    }
    let frequency = input.patterns[0].frequency_hz;
    if !frequency.is_finite()
        || frequency <= 0.
        || input.patterns.iter().any(|p| {
            !metaclaw_contracts::native_quantity::representation_equal(p.frequency_hz, frequency)
        })
    {
        return Err(invalid(
            "same finite positive frequency for every source required",
        ));
    }
    let roles = ["P1_only", "P2_only", "common", "differential"];
    let mut ordered = Vec::new();
    let mut normal = true;
    let mut local = true;
    for role in roles {
        let matches = input
            .patterns
            .iter()
            .filter(|p| p.source.role == role)
            .collect::<Vec<_>>();
        if matches.len() != 1 {
            return Err(invalid("one complete pattern per declared role required"));
        }
        let (ok, q) = normalized_source(input, matches[0])?;
        normal &= ok;
        local &= q;
        ordered.push(matches[0]);
    }
    let mut families = Vec::new();
    for family in [
        "direct_measured_common_differential",
        "superposed_independent_measured_P1_P2",
    ] {
        let levels = COUNTS
            .iter()
            .enumerate()
            .map(|(i, count)| {
                let v = if family.starts_with("direct") {
                    basis(
                        &ordered[2].levels[i].voltage_rms_v,
                        &ordered[3].levels[i].voltage_rms_v,
                    )
                } else {
                    superpose(
                        &ordered[0].levels[i].voltage_rms_v,
                        &ordered[1].levels[i].voltage_rms_v,
                    )
                };
                compare_level(input, *count, v)
            })
            .collect::<Vec<_>>();
        let pairs = levels
            .windows(2)
            .map(|v| compare_pair(input, &v[0], &v[1]))
            .collect::<Vec<_>>();
        let converged = pairs[1..].iter().all(|p| p.numerical_refinement_accepted);
        let model_ok = levels[3]
            .model_agreement
            .as_ref()
            .is_some_and(|v| v.numerical_comparison_accepted);
        families.push(TerminalRefinementFamily {
            name: family.into(),
            levels,
            adjacent_matrix_refinements: pairs,
            final_two_matrix_refinements_accepted: converged,
            fixed512_model_agreement_accepted: model_ok,
        });
    }
    let converged = families
        .iter()
        .all(|f| f.final_two_matrix_refinements_accepted);
    let model_ok = families.iter().all(|f| f.fixed512_model_agreement_accepted);
    Ok(TerminalIntegralRefinement{frequency_hz:frequency,counts:COUNTS,basis_families:families,
        all_source_normalizations_accepted:normal,final_two_local_vector_indicators_accepted:local,
        both_families_final_two_matrix_refinements_accepted:converged,
        both_families_fixed512_model_agreement_accepted:model_ok,
        numerical_reference_accepted:normal&&local&&converged&&model_ok,
        matrix_refinement_gate:0.01,model_agreement_gate:0.03,fixed_reference_count:512,
        selected_passing_basis:false,physical_qualified:false,
        limitation:"Fixed closed-Q Norton source at unchanged model transfer; all levels/families/refusals retained. Neither point calibration nor this audit establishes native mesh/mode convergence, passive network admission or physical qualification.".into()})
}
