//! Port of the `filterlib.hydra_pcb` Studio pieces: band mapping, material-implied Q, the derived
//! development mask, `studio_spec` and the preset entry. The matrix-driven seed
//! is implemented by `super::search`, shared by public evaluation and search.
use super::network::{microstrip_attenuation, microstrip_static, microstrip_width_for_impedance, Sub, C0};
use super::pyfmt::{fmt_g, num};
use super::spec::{normalize_spec, R, SPEC_SCHEMA};
use super::synthesis::{cm_sparams_bandpass, generalized_chebyshev, transversal_matrix};
use serde_json::{json, Value};
use std::f64::consts::PI;

pub(crate) const SEED_KIND: &str = "hydra6_three_path";
pub(crate) const PRESET_ID: &str = "hydra6-three-path-pcb-2g44";
const STOP_OMEGA: f64 = 3.0;
const GUARD_FRACTION_OF_BW: f64 = 1.0 / 40.0;
const DB_STEP: f64 = 0.5;
const FRACTION_STEP: f64 = 0.01;
const SWEEP_POINTS: u64 = 201;
const CASE_F0_HZ: f64 = 2.44e9;
const CASE_BW_HZ: f64 = 200e6;
const CASE_RETURN_LOSS_DB: f64 = 20.0;
const CASE_TX_ZEROS: [f64; 4] = [-2.4, -1.35, 1.55, 2.8];
const CASE_Z0_OHM: f64 = 50.0;
const PRESET_CLAIM_LIMITS: [&str; 6] = [
    "Computed, not built or measured: the response is a quasi-static circuit model of the drawn strip widths, gaps \
and lengths on the declared PLA stackup; no full-wave simulation or prototype exists.",
    "The mask is derived from the recorded Hydra-6 specification (band, 20 dB ideal return loss, four zeros) by \
projecting the recorded circuit with the stackup's material-implied unloaded Q; the user has not specified \
acceptance values for a lossy board.",
    "On 1.0 mm PLA (tan d 0.009) the recorded response itself loses 3.6-9.6 dB in band at the material-implied \
Q of about 100; the derived passband floor is therefore -10 dB, not the lossless -0.04 dB.",
    "Only two of the three recorded interpath couplings can be drawn on one copper layer (adjacent rows, one tap \
per resonator); the physical topology, the exact circuit fit on that graph and any unrealized circuit edge \
are stated in the lane record and in hydra_pcb.TOPOLOGY_DECISION.",
    "Not modelled: three-way junctions, bends, width steps, radiation, dispersion, stray coupling between separate \
traces, connector launches and printed-PLA material spread; a PLA printable minimum gap/width is not \
recorded, so each candidate reports its smallest gap and width instead.",
    "Native HFSS and measured-board gates remain open; a canonical planar HFSS SimIR export can be prepared from a \
candidate (hydra_pcb.prepare_hfss_simir) but was not launched.",
];

fn pla_substrate() -> Value {
    json!({"id": "pla-1.0", "er": 2.70, "h_mm": 1.0, "tan_d": 0.009, "t_um": 60.0, "sigma_s_per_m": 5.8e7})
}

fn physical_cross_couplings() -> Value {
    json!([{"a": {"path": 0, "resonator": 1}, "b": {"path": 1, "resonator": 1}},
           {"a": {"path": 1, "resonator": 0}, "b": {"path": 2, "resonator": 1}}])
}

/// Inverse of omega = (f0/bw)(f/f0 - f0/f).
pub(crate) fn omega_to_hz(omega: f64, f0: f64, bw: f64) -> f64 {
    let a = omega * bw / f0;
    f0 * (a + (a * a + 4.0).sqrt()) / 2.0
}

/// `material_q`: unloaded Q of a z0 strip from the engine's own attenuation formulas.
pub(crate) fn material_q(sub: &Sub, f0: f64, z0: f64) -> R<(f64, f64, f64)> {
    sub.check()?;
    let w = microstrip_width_for_impedance(z0, sub.h_m(), sub.er)?;
    let (z, ee) = microstrip_static(w, sub.h_m(), sub.er);
    let alpha = microstrip_attenuation(f0, w, sub.er, ee, z, z, sub.tan_d, sub.sigma, true);
    let alpha_d = microstrip_attenuation(f0, w, sub.er, ee, z, z, sub.tan_d, sub.sigma, false);
    let beta = 2.0 * PI * f0 / C0 * ee.sqrt();
    let q_d = if alpha_d > 0.0 { beta / (2.0 * alpha_d) } else { f64::INFINITY };
    Ok((w * 1e3, beta / (2.0 * alpha), q_d))
}

fn round_looser(value: f64, step: f64, direction: i32) -> f64 {
    (if direction < 0 { (value / step).floor() } else { (value / step).ceil() }) * step
}

fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    let step = (stop - start) / (n - 1) as f64;
    let mut out: Vec<f64> = (0..n).map(|i| i as f64 * step + start).collect();
    out[n - 1] = stop;
    out
}

/// `derived_mask`: the order-6 generalized-Chebyshev response projected with the stackup's
/// material-implied uniform Q, rounded toward the looser side (0.5 dB / 0.01).
pub(crate) fn derived_mask(f0: f64, bw: f64, return_loss_db: f64, tx_zeros: &[f64], sub: &Sub, z0: f64) -> R<Value> {
    let synth = generalized_chebyshev(6, return_loss_db, tx_zeros)?;
    let matrix = transversal_matrix(&synth)?;
    let (_, q, _) = material_q(sub, f0, z0)?;
    let (lo, hi) = (omega_to_hz(-1.0, f0, bw), omega_to_hz(1.0, f0, bw));
    let f = linspace(omega_to_hz(-STOP_OMEGA - 0.5, f0, bw), omega_to_hz(STOP_OMEGA + 0.5, f0, bw), 24001);
    let (s11, s21) = cm_sparams_bandpass(&matrix, &f, f0, bw, Some(q));
    let d21: Vec<f64> = s21.iter().map(|s| 20.0 * (s.abs() + 1e-300).log10()).collect();
    let d11: Vec<f64> = s11.iter().map(|s| 20.0 * (s.abs() + 1e-300).log10()).collect();
    let pb: Vec<usize> = (0..f.len()).filter(|&i| f[i] >= lo && f[i] <= hi).collect();
    let dissipated = pb.iter().map(|&i| {
        let (a, b) = (s21[i].abs(), s11[i].abs());
        1.0 - a * a - b * b
    });
    let guard = bw * GUARD_FRACTION_OF_BW;
    let lower: Vec<f64> = tx_zeros.iter().copied().filter(|z| *z < 0.0).collect();
    let upper: Vec<f64> = tx_zeros.iter().copied().filter(|z| *z > 0.0).collect();
    let windows = [
        (
            omega_to_hz(-STOP_OMEGA, f0, bw),
            if lower.is_empty() {
                omega_to_hz(-2.0, f0, bw)
            } else {
                omega_to_hz(lower.iter().cloned().fold(f64::NEG_INFINITY, f64::max), f0, bw) - guard
            },
        ),
        (
            if upper.is_empty() {
                omega_to_hz(2.0, f0, bw)
            } else {
                omega_to_hz(upper.iter().cloned().fold(f64::INFINITY, f64::min), f0, bw) + guard
            },
            omega_to_hz(STOP_OMEGA, f0, bw),
        ),
    ];
    let mut stopbands = Vec::new();
    for (start, stop) in windows {
        let level = (0..f.len()).filter(|&i| f[i] >= start && f[i] <= stop).map(|i| d21[i]).fold(f64::NEG_INFINITY, f64::max);
        stopbands.push(json!({"start_hz": num(start), "stop_hz": num(stop),
                              "max_s21_db": num(round_looser(level, DB_STEP, 1))}));
    }
    let min21 = pb.iter().map(|&i| d21[i]).fold(f64::INFINITY, f64::min);
    let max11 = pb.iter().map(|&i| d11[i]).fold(f64::NEG_INFINITY, f64::max);
    let max_diss = dissipated.fold(f64::NEG_INFINITY, f64::max);
    let passband = json!({"start_hz": num(lo), "stop_hz": num(hi),
                          "min_s21_db": num(round_looser(min21, DB_STEP, -1)),
                          "max_s11_db": num(round_looser(max11, DB_STEP, 1)),
                          "max_dissipated_fraction": num(0.99f64.min(round_looser(max_diss, FRACTION_STEP, 1)))});
    Ok(json!({"passbands": [passband], "stopbands": stopbands}))
}

fn sweep(f0: f64, bw: f64) -> (f64, f64) {
    ((omega_to_hz(-STOP_OMEGA - 0.5, f0, bw) / 1e7).floor() * 1e7, (omega_to_hz(STOP_OMEGA + 0.5, f0, bw) / 1e7).ceil() * 1e7)
}

/// `studio_spec()` for the recorded requirement: derived mask, PLA stackup, physical cross couplings, seed hint.
pub(crate) fn studio_spec() -> R<Value> {
    let sub_json = pla_substrate();
    let g = |k: &str| sub_json[k].as_f64().unwrap_or(0.0);
    let sub = Sub { er: g("er"), h_mm: g("h_mm"), tan_d: g("tan_d"), t_um: g("t_um"), sigma: g("sigma_s_per_m") };
    let mask = derived_mask(CASE_F0_HZ, CASE_BW_HZ, CASE_RETURN_LOSS_DB, &CASE_TX_ZEROS, &sub, CASE_Z0_OHM)?;
    let (start, stop) = sweep(CASE_F0_HZ, CASE_BW_HZ);
    let spec = json!({
        "schema": SPEC_SCHEMA, "f_start_hz": num(start), "f_stop_hz": num(stop), "points": SWEEP_POINTS,
        "z0_ohm": CASE_Z0_OHM, "substrate": sub_json,
        "topology": {"kind": "parallel_paths", "paths": 3, "resonators_per_path": [2, 2, 2],
                     "cross_couplings": physical_cross_couplings(),
                     "divider": {"mode": "free", "split_percent": null}, "phase": {"mode": "free", "deg": null}},
        "mask": mask,
        "seed": {"kind": SEED_KIND, "f0_hz": CASE_F0_HZ, "bw_hz": CASE_BW_HZ, "return_loss_db": CASE_RETURN_LOSS_DB,
                 "tx_zeros": CASE_TX_ZEROS}
    });
    normalize_spec(&spec)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Frozen in python/simulation/test_filterlib_hydra_pcb.py (F01, before any physical result).
    const ZERO_HZ: [f64; 4] = [2211774867.315513, 2308731777.425665, 2599918199.040615, 2736013029.281400];
    const PASSBAND_HZ: [f64; 2] = [2342048320.570254, 2542048320.570254];

    #[test]
    fn recorded_response_has_its_nulls_and_band_edges_at_the_frozen_frequencies() {
        for (z, hz) in CASE_TX_ZEROS.iter().zip(ZERO_HZ) {
            assert!((omega_to_hz(*z, CASE_F0_HZ, CASE_BW_HZ) - hz).abs() <= 1.0);
        }
        let synth = generalized_chebyshev(6, 20.0, &CASE_TX_ZEROS).unwrap();
        let m = transversal_matrix(&synth).unwrap();
        let (_, s21) = cm_sparams_bandpass(&m, &ZERO_HZ, CASE_F0_HZ, CASE_BW_HZ, None);
        assert!(s21.iter().all(|s| s.abs() < 1e-6), "{s21:?}");
        let (s11, _) = cm_sparams_bandpass(&m, &PASSBAND_HZ, CASE_F0_HZ, CASE_BW_HZ, None);
        for s in s11 {
            assert!((20.0 * s.abs().log10() + 20.0).abs() <= 1e-3);
        }
    }

    #[test]
    fn material_q_matches_the_frozen_range() {
        let sub = Sub { er: 2.70, h_mm: 1.0, tan_d: 0.009, t_um: 60.0, sigma: 5.8e7 };
        let (width_mm, q, _) = material_q(&sub, CASE_F0_HZ, 50.0).unwrap();
        assert!(100.0 < q && q < 105.0, "{q}");
        assert!((width_mm - 2.699).abs() <= 2e-3, "{width_mm}");
    }
}

/// `hydra_pcb.preset()`: the Hydra-6 physical PCB preset entry.
pub(crate) fn preset() -> R<Value> {
    let spec = studio_spec()?;
    let band = spec["mask"]["passbands"][0].clone();
    let g = |v: &Value, k: &str| v[k].as_f64().unwrap_or(0.0);
    let stop_text: Vec<String> = spec["mask"]["stopbands"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|b| {
            format!(
                "{} dB over {:.4}-{:.4} GHz",
                fmt_g(g(b, "max_s21_db"), 6, false),
                g(b, "start_hz") / 1e9,
                g(b, "stop_hz") / 1e9
            )
        })
        .collect();
    let description = format!(
        "The recorded Hydra-6 requirement (2.44 GHz centre, 200 MHz bandwidth, 20 dB ideal return loss, \
normalized zeros -2.4, -1.35, +1.55, +2.8; six resonant modes in three two-mode paths with \
unequal feeds, detuning and signed interpath couplings) realized as three edge-coupled \
two-resonator microstrip paths between a designable divider and combiner on 1.0 mm printed \
PLA with 60 um copper, with two drawn interpath coupling lines. The search starts from the \
exact circuit fit converted to dimensions and scores the quasi-static response of the drawn \
copper against a mask derived from the recorded spec ({:.4}-{:.4} GHz: S21 >= {} dB, S11 <= {} dB, \
at most {:.0} % dissipated; stopbands {}).",
        g(&band, "start_hz") / 1e9,
        g(&band, "stop_hz") / 1e9,
        fmt_g(g(&band, "min_s21_db"), 6, false),
        fmt_g(g(&band, "max_s11_db"), 6, false),
        100.0 * g(&band, "max_dissipated_fraction"),
        stop_text.join("; ")
    );
    Ok(json!({
        "id": PRESET_ID,
        "label": "Hydra-6 three-path PCB on printed PLA (2.44 GHz, 200 MHz, four zeros)",
        "description": description,
        "spec": spec,
        "search": {"population": 64, "generations": 1500, "max_seconds": 150.0, "seed": 1, "include_controls": false},
        "claim_limits": PRESET_CLAIM_LIMITS,
        "evidence": "docs/roadmap/evidence/2026-09-22/filter-progress.md"
    }))
}
