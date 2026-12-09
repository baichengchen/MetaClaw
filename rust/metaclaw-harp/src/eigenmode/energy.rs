//! Independent eigenmode channel accounting using the existing Yee ledger.
//!
//! No new time integrator or power formula is introduced. A full-grid phasor is
//! restricted to a CPML-free device domain and passed to the established
//! `modal_energy` partition and channel routines. Material attribution uses
//! the same control-volume constitutive mixtures as `PhysicalMesh::compile`.

use super::Prepared;
use crate::filter_observers::{C64, modal_energy, native_coordinates};
use crate::observe::Complex64;
use serde_json::{Value, json};

fn norm2(z: Complex64) -> f64 {
    z.re * z.re + z.im * z.im
}

fn finite_number(x: f64) -> Value {
    if x.is_finite() { json!(x) } else { Value::Null }
}

fn volume_fraction(control: [f64; 6], bounds: [f64; 6]) -> f64 {
    (0..3)
        .map(|a| {
            let length = (control[2 * a + 1].min(bounds[2 * a + 1])
                - control[2 * a].max(bounds[2 * a]))
            .max(0.0);
            length / (control[2 * a + 1] - control[2 * a])
        })
        .product()
}

/// Inspect full-grid peak modal phasors in normalized native Yee coordinates.
/// E and H are referenced to their separate absolute clocks; positive-frequency
/// exp(+i omega t) phasors are paired with pole (-decay_rate,+omega).
/// `decay_rate` is the nonnegative field-amplitude decay rate in 1/s.
///
/// Returned Q values are arithmetic evidence. In particular a large channel
/// closure residual means these phasors do not establish an isolated free mode.
pub fn analyse(
    p: &Prepared,
    frequency_hz: f64,
    decay_rate: f64,
    e: &[Complex64],
    h: &[Complex64],
) -> Result<Value, String> {
    let mesh = &p.mesh;
    if e.len() != mesh.layout.count(true)
        || h.len() != mesh.layout.count(false)
        || e.iter()
            .chain(h)
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        || !frequency_hz.is_finite()
        || frequency_hz <= 0.0
        || !decay_rate.is_finite()
        || decay_rate < 0.0
    {
        return Err("Eigenmode energy requires full finite field phasors, positive frequency and nonnegative decay.".into());
    }
    let omega = std::f64::consts::TAU * frequency_hz;
    let magnetic_weight = (omega * p.dt_s).cos();
    if magnetic_weight <= 0.0 {
        return Err("Eigenmode material-energy attribution requires frequency below one quarter of the sample rate.".into());
    }
    let mut domain = [0.0; 6];
    let open = p.layers.iter().flatten().any(|&n| n != 0);
    for a in 0..3 {
        let axis = &mesh.axes[a];
        let left = p.layers[a][0];
        let right = p.layers[a][1];
        let lo = if left > 0 { left + 2 } else { 0 };
        let hi = axis.len() - 1;
        let hi = hi
            .checked_sub(if right > 0 { right + 2 } else { 0 })
            .ok_or("Eigenmode energy requires two interior cells of clearance from CPML.")?;
        if lo >= hi {
            return Err(
                "Eigenmode energy requires two interior cells of clearance from CPML.".into(),
            );
        }
        domain[2 * a] = axis[lo];
        domain[2 * a + 1] = axis[hi];
    }
    if p.dielectrics.iter().any(|body| {
        (0..3).any(|a| {
            body.bounds[2 * a] < domain[2 * a] || body.bounds[2 * a + 1] > domain[2 * a + 1]
        })
    }) {
        return Err("Eigenmode energy requires all dielectric material inside the CPML-free observation domain.".into());
    }
    let ec = native_coordinates(mesh, false)
        .map_err(|err| format!("Eigenmode energy coordinates failed: {err}."))?;
    let hc = native_coordinates(mesh, true)
        .map_err(|err| format!("Eigenmode energy coordinates failed: {err}."))?;
    // Native partition intentionally refuses conductivity. The more general
    // reference partition accepts the exact prepared loss rates, preserving
    // their electric control-volume mix rather than discarding material loss.
    let part = modal_energy::reference_partition(
        modal_energy::native_curl(mesh)
            .map_err(|err| format!("Eigenmode energy curl preparation failed: {err}."))?,
        &ec,
        &hc,
        mesh.loss.clone(),
        domain,
        Vec::new(),
    )
    .map_err(|err| format!("Eigenmode energy partition failed: {err}."))?;

    // The last slot is the unassigned background. A user material named
    // "background" remains distinct through its explicit background flag.
    let background = p.materials.len();
    let mut electric_j = vec![0.0; background + 1];
    let mut magnetic_j = vec![0.0; background + 1];
    let mut weighted = vec![0.0; background + 1];
    for (magnetic, field, inside) in [
        (false, e, part.electric.as_slice()),
        (true, h, part.magnetic.as_slice()),
    ] {
        for (index, &z) in field.iter().enumerate() {
            if !inside[index] {
                continue;
            }
            weighted.fill(0.0);
            let (component, _) = mesh.layout.decode(index, !magnetic);
            let control = mesh.control(index, magnetic);
            let mut occupied = 0.0;
            for body in &p.dielectrics {
                let fraction = volume_fraction(control, body.bounds);
                occupied += fraction;
                let material = &p.materials[body.material];
                let constitutive = if magnetic {
                    1.0 / material.mu_r[component]
                } else {
                    material.epsilon_r[component]
                };
                weighted[body.material] += fraction * constitutive;
            }
            if occupied > 1.0 + 1e-12 {
                return Err(
                    "Eigenmode energy cannot attribute overlapping dielectric control volumes."
                        .into(),
                );
            }
            weighted[background] = (1.0 - occupied).max(0.0);
            let total_weight: f64 = weighted.iter().sum();
            if !total_weight.is_finite() || total_weight <= 0.0 {
                return Err(
                    "Eigenmode material-energy weights must be positive and finite.".into(),
                );
            }
            let energy = 0.25 * norm2(z) * if magnetic { magnetic_weight } else { 1.0 };
            for (material, weight) in weighted.iter().enumerate() {
                if magnetic {
                    magnetic_j[material] += energy * weight / total_weight;
                } else {
                    electric_j[material] += energy * weight / total_weight;
                }
            }
        }
    }
    let total_e: f64 = electric_j.iter().sum();
    let total_h: f64 = magnetic_j.iter().sum();
    let stored = total_e + total_h;
    if !stored.is_finite() || stored <= 0.0 {
        return Err(
            "Eigenmode energy requires finite nonzero field energy in the device domain.".into(),
        );
    }
    let material_rows: Vec<Value> = (0..=background)
        .map(|i| {
            json!({
                "material_id": if i == background { "background" } else { p.materials[i].id.as_str() },
                "background": i == background,
                "electric_energy_j": electric_j[i],
                "magnetic_energy_j": magnetic_j[i],
                "energy_fraction": (electric_j[i] + magnetic_j[i]) / stored,
                "electric_energy_fraction": if total_e > 0.0 { electric_j[i] / total_e } else { 0.0 }
            })
        })
        .collect();
    let scope = "existing exact modified Yee energy and channel ledger; isolated free-decay phasors required";
    if decay_rate == 0.0 {
        if open || mesh.loss.iter().any(|&rate| rate != 0.0) {
            return Ok(json!({
                "scope": scope, "domain_m": domain, "stored_energy_j": stored,
                "energy_fraction_per_material": material_rows,
                "q_pole": null, "q_energy_power": null,
                "material_q": null, "radiation_q": null,
                "status": "unavailable",
                "reason": "A zero-decay estimate cannot establish finite channel Q for an open or lossy mode."
            }));
        }
        return Ok(json!({
            "scope": scope, "domain_m": domain, "stored_energy_j": stored,
            "energy_fraction_per_material": material_rows,
            "q_pole": null, "q_energy_power": null,
            "material_q": null, "radiation_q": null,
            "material_power_w": 0.0, "radiation_power_w": 0.0,
            "status": "lossless", "reason": "Closed lossless PEC data has unbounded Q."
        }));
    }
    let e_rows: Vec<Vec<C64>> = part
        .observed_electric
        .iter()
        .map(|&i| vec![C64::new(e[i].re, e[i].im)])
        .collect();
    let h_rows: Vec<Vec<C64>> = part
        .observed_magnetic
        .iter()
        .map(|&i| vec![C64::new(h[i].re, h[i].im)])
        .collect();
    let (channels, reactive) = modal_energy::modal_channels_with_reactive_closure(
        &part,
        &e_rows,
        &h_rows,
        &[C64::new(-decay_rate, omega)],
        p.dt_s,
    )
    .map_err(|err| format!("Eigenmode channel accounting failed: {err}."))?;
    let c = &channels[0];
    let material_power = c
        .power_out_w
        .iter()
        .find(|(name, _)| name == "material")
        .map(|(_, p)| *p)
        .unwrap_or(0.0);
    let radiation_power = c
        .power_out_w
        .iter()
        .find(|(name, _)| name == "flux")
        .map(|(_, p)| *p)
        .unwrap_or(0.0);
    if !c.stored_energy_coefficient_j.is_finite()
        || !c.rate_energy_j.is_finite()
        || !material_power.is_finite()
        || !radiation_power.is_finite()
    {
        return Err("Eigenmode channel accounting produced nonfinite energy or power.".into());
    }
    Ok(json!({
        "scope": scope,
        "status": "computed",
        "domain_m": domain,
        "stored_energy_j": c.stored_energy_coefficient_j,
        "rate_energy_j": c.rate_energy_j,
        "energy_fraction_per_material": material_rows,
        "q_pole": finite_number(c.loaded_q_pole),
        "q_energy_power": finite_number(c.loaded_q_ledger),
        "material_q": finite_number(c.material_q),
        "radiation_q": if open { finite_number(c.radiation_q) } else { Value::Null },
        "material_power_w": material_power,
        "radiation_power_w": radiation_power,
        "reactive_flux_in_var": finite_number(reactive[0].flux_in_var),
        "reactive_closure_relative": finite_number(reactive[0].relative),
        "pole_closure_relative": finite_number(c.pole_closure_relative),
        "negative_channels": c.negative_channels
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_lossless_material_fractions_are_normalized() {
        let p = super::super::prepare(&json!({
            "analysis":{"type":"eigenmode","f_min_hz":1e8,"f_max_hz":2e9,"max_modes":1},
            "scene":{
                "schema":"metaclaw.antenna-scene/1",
                "mesh":{"axes_m":{"x":[0.0,0.01,0.02],"y":[0.0,0.01,0.02],"z":[0.0,0.01,0.02]},"pml_cells":0},
                "boundary":{"type":"pec"},"materials":[],"dielectrics":[],"conductors":[]
            }
        })).unwrap();
        let e = vec![Complex64 { re: 1.0, im: 0.0 }; p.mesh.layout.count(true)];
        let h = vec![Complex64 { re: 0.5, im: 0.0 }; p.mesh.layout.count(false)];
        let result = analyse(&p, 1e9, 0.0, &e, &h).unwrap();
        assert_eq!(result["status"], "lossless");
        assert!(result["q_energy_power"].is_null());
        assert_eq!(
            result["energy_fraction_per_material"][0]["energy_fraction"],
            1.0
        );
        assert!(result["stored_energy_j"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn inverse_mu_mixture_attribution_is_not_arithmetic_mu() {
        let p = super::super::prepare(&json!({
            "analysis":{"type":"eigenmode","f_min_hz":1e8,"f_max_hz":2e9,"max_modes":1},
            "scene":{
                "schema":"metaclaw.antenna-scene/1",
                "mesh":{"axes_m":{"x":[0.0,0.01,0.02],"y":[0.0,0.01,0.02],"z":[0.0,0.01,0.02]},"pml_cells":0},
                "boundary":{"type":"pec"},
                "materials":[{"id":"mu4","epsilon_r":1.0,"mu_r":4.0,"loss":{"kind":"conductivity","sigma_s_m":0.0}}],
                "dielectrics":[{"id":"half","material_id":"mu4","bounds_m":[0.0,0.01,0.0,0.02,0.0,0.02]}],"conductors":[]
            }
        })).unwrap();
        let e = vec![Complex64::default(); p.mesh.layout.count(true)];
        let mut h = vec![Complex64::default(); p.mesh.layout.count(false)];
        let index = (0..h.len())
            .find(|&i| {
                p.mesh.layout.decode(i, false).0 == 0
                    && (volume_fraction(p.mesh.control(i, true), p.dielectrics[0].bounds) - 0.5)
                        .abs()
                        < 1e-14
            })
            .unwrap();
        h[index].re = 1.0;
        let result = analyse(&p, 1e9, 0.0, &e, &h).unwrap();
        let fraction = result["energy_fraction_per_material"][0]["energy_fraction"]
            .as_f64()
            .unwrap();
        assert!((fraction - 0.2).abs() < 1e-14);
    }
}
