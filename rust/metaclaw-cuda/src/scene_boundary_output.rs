//! Full-structure bookkeeping; native half-domain arrays remain unmodified.
use metaclaw_harp::{observe::Complex64 as C, scene::ScenePlan};
use serde_json::{Value, json};

pub(crate) fn full_port(plan: &ScenePlan, raw: [C; 3]) -> [C; 3] {
    scale_port(raw, plan.impedance_scale())
}

fn scale_port(raw: [C; 3], scale: f64) -> [C; 3] {
    let voltage = scale.max(1.);
    let current = (1. / scale).max(1.);
    let times = |c: C, s: f64| C {
        re: c.re * s,
        im: c.im * s,
    };
    [
        times(raw[0], voltage),
        times(raw[1], current),
        times(raw[2], voltage),
    ]
}

/// Raw finite-dt-weighted spectral powers (W s^2), referred to the full object.
/// Radiation power is never inferred from terminal absorption.
pub(crate) fn terminal_record(plan: &ScenePlan, raw: &[C]) -> Value {
    let factor = plan.symmetry().map_or(1., |s| s.full_structure_factor());
    let mut accepted = Vec::new();
    let mut incident = Vec::new();
    for port in raw.chunks_exact(3) {
        accepted.push(factor * 0.5 * (port[0].re * port[1].re + port[0].im * port[1].im));
        incident.push(
            factor * (port[2].re * port[2].re + port[2].im * port[2].im)
                / (8. * plan.port_resistance_ohm()),
        );
    }
    json!({"reference":"full_structure", "raw_units":"W*s^2",
        "accepted":accepted,"incident":incident,
        "half_domain_to_full_factor":factor,
        "radiated":null,"radiated_status":"not_measured"})
}

pub(crate) fn full_energy_report(report: &Value, factor: f64) -> Value {
    match report {
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, value)| {
                    let scaled = if matches!(
                        key.as_str(),
                        "electric_energy" | "magnetic_energy" | "total_energy"
                    ) {
                        value
                            .as_f64()
                            .map(|v| json!(v * factor))
                            .unwrap_or_else(|| value.clone())
                    } else {
                        full_energy_report(value, factor)
                    };
                    (key.clone(), scaled)
                })
                .collect(),
        ),
        Value::Array(values) => Value::Array(
            values
                .iter()
                .map(|v| full_energy_report(v, factor))
                .collect(),
        ),
        _ => report.clone(),
    }
}

/// Terminal channels have already been extracted with full-reference V/I.
/// Only spatial integrals require the reflected image completion here.
pub(crate) fn complete_spatial_power(
    spectra: &mut metaclaw_harp::near_to_far::PowerSpectra,
    factor: f64,
) {
    for row in &mut spectra.monitor_radiated {
        for value in row {
            *value *= factor;
        }
    }
    for row in [
        &mut spectra.radiated,
        &mut spectra.copper,
        &mut spectra.dielectric,
    ] {
        for value in row {
            *value *= factor;
        }
    }
    for f in 0..spectra.incident.len() {
        let incident = spectra.incident[f];
        spectra.prad_over_pinc[f] = spectra.radiated[f] / incident;
        spectra.pcu_over_pinc[f] = spectra.copper[f] / incident;
        spectra.pdiel_over_pinc[f] = spectra.dielectric[f] / incident;
        spectra.power_balance_fraction_incident[f] =
            (spectra.accepted[f] - spectra.radiated[f] - spectra.copper[f] - spectra.dielectric[f])
                / incident;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_cut_port_conventions_recover_full_impedance_and_s() {
        let full = [
            C { re: 75., im: 25. },
            C { re: 1., im: 0. },
            C { re: 125., im: 25. },
        ];
        let magnetic = [full[0], C { re: 0.5, im: 0. }, full[2]];
        let electric = [C { re: 37.5, im: 12.5 }, full[1], C { re: 62.5, im: 12.5 }];
        let reference =
            metaclaw_harp::application_output::rf(full[0], full[1], full[2], 50.).unwrap();
        for (raw, factor) in [(magnetic, 0.5), (electric, 2.)] {
            let scaled = scale_port(raw, factor);
            let actual =
                metaclaw_harp::application_output::rf(scaled[0], scaled[1], scaled[2], 50.)
                    .unwrap();
            assert_eq!(actual.zin.re.to_bits(), reference.zin.re.to_bits());
            assert_eq!(actual.zin.im.to_bits(), reference.zin.im.to_bits());
            assert_eq!(actual.s11.re.to_bits(), reference.s11.re.to_bits());
            assert_eq!(actual.s11.im.to_bits(), reference.s11.im.to_bits());
            assert_eq!(
                actual.source_law_relative_residual.to_bits(),
                reference.source_law_relative_residual.to_bits()
            );
        }
    }

    #[test]
    fn energy_scaling_retains_decisions_clocks_and_tolerances() {
        let source = json!({"history":[{"electric_energy":1.5,"magnetic_energy":2.,"steps":9}],
            "total_energy":3.5,"stop":true,"energy_decay_tolerance":0.01});
        let full = full_energy_report(&source, 2.);
        assert_eq!(full["history"][0]["electric_energy"], 3.);
        assert_eq!(full["history"][0]["magnetic_energy"], 4.);
        assert_eq!(full["history"][0]["steps"], 9);
        assert_eq!(full["total_energy"], 7.);
        assert_eq!(full["energy_decay_tolerance"], 0.01);
        assert_eq!(full["stop"], true);
        assert_eq!(source["total_energy"], 3.5);
    }

    #[test]
    fn reflected_spatial_integrals_keep_full_terminal_normalization() {
        let mut spectra = metaclaw_harp::near_to_far::PowerSpectra {
            radiated: vec![0.3],
            monitor_radiated: vec![vec![0.3], vec![0.29]],
            accepted: vec![0.8],
            incident: vec![1.],
            copper: vec![0.05],
            dielectric: vec![0.04],
            prad_over_pinc: vec![0.3],
            pcu_over_pinc: vec![0.05],
            pdiel_over_pinc: vec![0.04],
            power_balance_fraction_incident: vec![0.41],
            surface_bounds_m: [[0., 1.]; 3],
        };
        complete_spatial_power(&mut spectra, 2.);
        assert_eq!(spectra.accepted, vec![0.8]);
        assert_eq!(spectra.incident, vec![1.]);
        assert_eq!(spectra.radiated, vec![0.6]);
        assert_eq!(spectra.monitor_radiated[1], vec![0.58]);
        assert!((spectra.power_balance_fraction_incident[0] - 0.02).abs() < 1e-15);
        assert!(spectra.power_response(&[1e9]).is_ok());
    }
}
