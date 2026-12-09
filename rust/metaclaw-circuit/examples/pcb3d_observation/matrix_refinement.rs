//! Full four-partition/two-basis fixed quadrature checks. No selected basis.
use super::{COUNTS, FREQUENCIES, Result, require};
use metaclaw_circuit::{
    coupling::coax::{
        BalancedLossDesign, BalancedLossMeasurements as M, CoherentLossDrive, FieldLossControls,
        FieldLossThermalReference, balanced_loss_sources, compare_field_loss_model_with_design,
        field_loss_thermal_reference_with_design, real_reference_voltage_basis,
    },
    hb::Fourier,
};
use nalgebra::DVector;
use num_complex::Complex64 as C;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Level {
    pub count: usize,
    pub measured_voltage_basis: [Fourier; 4],
    pub copper: M,
    pub substrate: M,
    pub radiation: M,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    pub frequency_hz: f64,
    pub scattering: [Fourier; 4],
    pub actual_drives: Vec<CoherentLossDrive>,
    pub native_copper: M,
    pub native_substrate: M,
    pub levels: [Level; 4],
    pub temperature_k: f64,
}
fn values(m: &M) -> [f64; 6] {
    [
        m.common_w,
        m.differential_w,
        m.real_plus_w,
        m.real_minus_w,
        m.imaginary_plus_w,
        m.imaginary_minus_w,
    ]
}
fn from_values(v: [f64; 6]) -> M {
    M {
        common_w: v[0],
        differential_w: v[1],
        real_plus_w: v[2],
        real_minus_w: v[3],
        imaginary_plus_w: v[4],
        imaginary_minus_w: v[5],
    }
}
fn sum(a: &M, b: &M) -> M {
    let a = values(a);
    let b = values(b);
    from_values(std::array::from_fn(|i| a[i] + b[i]))
}
fn partitions(level: &Level) -> [(&str, M); 4] {
    [
        ("copper", level.copper.clone()),
        ("substrate", level.substrate.clone()),
        ("radiation", level.radiation.clone()),
        (
            "total",
            sum(&sum(&level.copper, &level.substrate), &level.radiation),
        ),
    ]
}
fn witness() -> [[Fourier; 2]; 5] {
    let r = 50_f64.sqrt();
    let half = 25_f64.sqrt();
    [
        [Fourier { re: r, im: 0. }, Fourier::default()],
        [Fourier::default(), Fourier { re: r, im: 0. }],
        [Fourier { re: half, im: 0. }, Fourier { re: half, im: 0. }],
        [Fourier { re: half, im: 0. }, Fourier { re: -half, im: 0. }],
        [Fourier { re: half, im: 0. }, Fourier { re: 0., im: half }],
    ]
}
fn pair(
    coarse: &FieldLossThermalReference,
    fine: &M,
    basis: &[Fourier],
    controls: &FieldLossControls,
    design: &BalancedLossDesign,
) -> Result<Value> {
    require(
        coarse.numerical_checks_accepted,
        "coarse original reference gates refused",
    )?;
    let covariance = coarse.terminal_thermal_csd.matrix();
    let lower = covariance
        .cholesky()
        .ok_or("coarse bath unresolved zero/rankdef; no source-null authority")?
        .l();
    let mut rows = vec![];
    for (index, h) in witness().iter().enumerate() {
        let conjugate =
            DVector::from_vec(h.iter().copied().map(C::from).map(|z| z.conj()).collect());
        let noise = (lower.adjoint() * conjugate).norm_squared();
        let result = compare_field_loss_model_with_design(
            fine,
            basis,
            controls,
            &coarse.terminal_loss_admittance_s,
            h,
            noise,
            design,
        )?;
        let accepted = result.numerical_comparison_accepted
            && [
                result.full_matrix_whitened_relative,
                result.full_matrix_frobenius_relative,
                result.weak_eigenvalue_relative,
                result.strong_eigenvalue_relative,
                result.complex_q_cross_normalized_error,
                result.field_source_output_noise_relative,
            ]
            .iter()
            .all(|v| v.is_finite() && *v <= 0.01)
            && result.model_terminal_noise_self_consistency_relative <= 1e-7;
        rows.push(
            json!({"direction":index,"transfer_v_per_a":h,"comparison":result,"accepted":accepted}),
        );
    }
    Ok(
        json!({"kind":"quadrature_operator_witness","independent_DUT_transfer":false,
        "directions":rows,"accepted":rows.iter().all(|r|r["accepted"]==true)}),
    )
}
pub fn compare(input: &Input) -> Result<Value> {
    require(
        FREQUENCIES.contains(&input.frequency_hz)
            && input.temperature_k == 300.15
            && input.levels.iter().map(|v| v.count).collect::<Vec<_>>() == COUNTS,
        "exact original frequency/all4levels/300.15K required",
    )?;
    let material = sum(&input.native_copper, &input.native_substrate);
    let floor = 64. * f64::EPSILON * material.common_w.max(material.differential_w);
    let mut design = balanced_loss_sources(material.common_w, material.differential_w, floor)?;
    design.drives = input.actual_drives.clone();
    let controls = FieldLossControls {
        reference_ohms: [50., 50.],
        temperature_k: 300.15,
        minimum_resolved_direct_loss_w: floor,
        maximum_voltage_basis_condition: 1e8,
        maximum_relative_solve_residual: 1e-10,
    };
    let expected = real_reference_voltage_basis(&input.scattering, [50., 50.])?;
    let mut native_checks = vec![];
    for (name, m) in [
        ("copper", &input.native_copper),
        ("substrate", &input.native_substrate),
        ("material", &material),
    ] {
        let check = field_loss_thermal_reference_with_design(m, &expected, &controls, &design);
        native_checks.push(match check {
            Ok(v) => json!({"partition":name,"reference":v,"accepted":v.numerical_checks_accepted}),
            Err(e) => json!({"partition":name,"refusal":e.to_string(),"accepted":false}),
        });
    }
    let mut families = vec![];
    let mut normalizations = vec![];
    for level in &input.levels {
        require(
            level
                .measured_voltage_basis
                .iter()
                .all(|v| v.re.is_finite() && v.im.is_finite()),
            "finite measured RMS basis required",
        )?;
        let error = level
            .measured_voltage_basis
            .iter()
            .zip(&expected)
            .map(|(a, b)| (C::from(*a) - C::from(*b)).norm() / 50_f64.sqrt())
            .fold(0., f64::max);
        normalizations
            .push(json!({"count":level.count,"voltage_error":error,"accepted":error<=0.003}));
    }
    for family in ["measured_V_cd", "expected_S_V_cd"] {
        let mut levels = vec![];
        let mut refs: Vec<Vec<Option<FieldLossThermalReference>>> = vec![];
        for level in &input.levels {
            let basis = if family == "measured_V_cd" {
                level.measured_voltage_basis.to_vec()
            } else {
                expected.clone()
            };
            let mut outputs = vec![];
            let mut internal = vec![];
            for (name, m) in partitions(level) {
                match field_loss_thermal_reference_with_design(&m, &basis, &controls, &design) {
                    Ok(v) => {
                        outputs.push(json!({"partition":name,"reference":v,"accepted":v.numerical_checks_accepted}));
                        internal.push(Some(v));
                    }
                    Err(e) => {
                        outputs.push(json!({"partition":name,"accepted":false,"refusal":e.to_string(),"resolution":"unresolved; no source-null authority"}));
                        internal.push(None);
                    }
                }
            }
            levels.push(json!({"count":level.count,"voltage_basis":basis,"partitions":outputs}));
            refs.push(internal);
        }
        let mut adjacent = vec![];
        for index in 1..4 {
            let mut bath_pairs = vec![];
            let basis = if family == "measured_V_cd" {
                input.levels[index].measured_voltage_basis.to_vec()
            } else {
                expected.clone()
            };
            for (partition, (name, m)) in partitions(&input.levels[index]).into_iter().enumerate() {
                let result = match (&refs[index - 1][partition], &refs[index][partition]) {
                    (Some(coarse), Some(_)) => pair(coarse, &m, &basis, &controls, &design),
                    _ => Err(
                        "coarse/fine bath unresolved; no omitted level or null authority".into(),
                    ),
                };
                bath_pairs.push(match result {
                    Ok(v) => json!({"partition":name,"result":v,"accepted":v["accepted"]==true}),
                    Err(e) => json!({"partition":name,"accepted":false,"refusal":e.to_string()}),
                });
            }
            adjacent.push(json!({"coarse_count":COUNTS[index-1],"fine_count":COUNTS[index],"partitions":bath_pairs,
                "accepted":bath_pairs.iter().all(|v|v["accepted"]==true)}));
        }
        let accepted = adjacent.iter().skip(1).all(|v| v["accepted"] == true);
        families.push(
            json!({"family":family,"levels":levels,"adjacent_full_matrix_refinements":adjacent,
            "both_final_refinements_accepted":accepted}),
        );
    }
    let accepted = normalizations.iter().all(|v| v["accepted"] == true)
        && native_checks.iter().all(|v| v["accepted"] == true)
        && families
            .iter()
            .all(|v| v["both_final_refinements_accepted"] == true);
    Ok(
        json!({"schema":"metaclaw.pcb3d-full-matrix-refinement/2","frequency_hz":input.frequency_hz,
        "counts":COUNTS,"native_six_power_checks":native_checks,"voltage_normalizations":normalizations,
        "basis_families":families,"selected_passing_basis":false,"accepted":accepted,"gate":0.01,
        "kind":"quadrature_operator_witness","independent_DUT_transfer":false,
        "temperature_k":300.15,"psd_convention":"classical-two-sided-per-Hz","physical_qualified":false}),
    )
}

#[cfg(test)]
#[path = "matrix_refinement_tests.rs"]
mod tests;
