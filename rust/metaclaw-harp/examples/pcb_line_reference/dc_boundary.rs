//! Independent signed terminal flux/work. Never project a large terminal matrix.
use super::dc_observers::{FACTOR, INTEGER, Q, Sum, gradient};
use super::operator::System;
use super::{C, Result, require};
use serde_json::{Value, json};
pub const ID: &str = "metaclaw.pcb-direct-boundary-work-observers/2";

/// Uses only boundary fluxes for terminal work. The volume row-work identity
/// is separately retained; it never corrects a field or a failed energy gate.
pub fn observe(a: &System, fields: &[Vec<C>], shares: &[f64]) -> Result<Value> {
    let material = super::dc_observers::observe(a, fields, shares)?;
    let n = a.diagonal.len();
    let mut currents = [[Sum::default(); 3]; 4];
    let mut work = [[Sum::default(); 3]; 3];
    let mut residual = vec![[Sum::default(); 3]; n];
    for edge in &a.edges {
        for mode in [0, 1, 2] {
            let flux = edge.g.re * gradient(fields, edge.a, Some(edge.b), 0, mode);
            residual[edge.a][mode].add(flux);
            residual[edge.b][mode].add(-flux);
        }
    }
    for edge in &a.boundary {
        for mode in 0..3 {
            let flux = edge.g.re * gradient(fields, edge.cell, None, edge.terminal, mode);
            currents[edge.terminal][mode].add(-flux);
            residual[edge.cell][mode].add(flux);
            for test in 0..3 {
                work[test][mode].add(-Q[edge.terminal][test] * flux);
            }
        }
    }
    let currents = currents.map(|r| r.map(Sum::total));
    let work = work.map(|r| r.map(Sum::total));
    let mut terminal_work = [[0.; 3]; 3];
    for (i, row) in terminal_work.iter_mut().enumerate() {
        for (j, target) in row.iter_mut().enumerate() {
            let mut s = Sum::default();
            for terminal in 0..4 {
                s.add(Q[terminal][i] * currents[terminal][j]);
            }
            *target = s.total();
        }
    }
    let mut row_work = [[Sum::default(); 3]; 3];
    for (cell, r) in residual.iter().enumerate() {
        let mut potential = [0.; 3];
        for (mode, value) in potential.iter_mut().enumerate() {
            let mut s = Sum::default();
            s.add(Q[3][mode] / FACTOR[mode]);
            for (i, field) in fields.iter().enumerate() {
                s.add(INTEGER[mode][i] * field[cell].re);
            }
            *value = FACTOR[mode] * s.total();
        }
        for i in 0..3 {
            for j in 0..3 {
                row_work[i][j].add(potential[i] * r[j].total());
            }
        }
    }
    let row_work = row_work.map(|r| r.map(Sum::total));
    let mut energy = [[0.; 3]; 3];
    for (i, row) in energy.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = material["total_energy_Gram_S"][i][j]
                .as_f64()
                .ok_or("bound direct material energy missing")?;
        }
    }
    require(
        currents
            .iter()
            .flatten()
            .chain(work.iter().flatten())
            .chain(row_work.iter().flatten())
            .chain(terminal_work.iter().flatten())
            .all(|v| v.is_finite()),
        "nonfinite independent boundary/work observer",
    )?;
    let mut diag = Vec::new();
    for i in 0..3 {
        let error = (work[i][i] - energy[i][i]).abs();
        let tolerance = 1e-8 * work[i][i].abs().max(1e-12);
        diag.push(
            json!({"mode":i,"boundary_work_W":work[i][i],"material_energy_W":energy[i][i],
            "defect_W":error,"tolerance_W":tolerance,"accepted":error<=tolerance}),
        );
    }
    let mut green: f64 = 0.;
    let mut independent: f64 = 0.;
    let mut norm: f64 = 0.;
    for i in 0..3 {
        for j in 0..3 {
            green = green.hypot(energy[i][j] - work[i][j] - row_work[i][j]);
            independent = independent.hypot(work[i][j] - terminal_work[i][j]);
            norm = norm.hypot(energy[i][j]);
        }
    }
    let tolerance = 1e-8 * norm.max(1e-12);
    Ok(json!({"observer_id":ID,"material_energy_observer":material,
        "terminal_mode_currents_A":currents,"direct_boundary_work_Gram_S":work,
        "terminal_voltage_times_flux_work_Gram_S":terminal_work,"volume_row_residual_work_Gram_S":row_work,
        "green_identity_defect_Frobenius_W":green,"boundary_vs_terminal_work_defect_Frobenius_W":independent,
        "full_matrix_tolerance_W":tolerance,"diagonal_energy_gates":diag,
        "all_energy_gates_accepted":diag.iter().all(|v|v["accepted"]==true)&&green<=tolerance&&independent<=tolerance,
        "arithmetic":"Neumaier integer-weight unit-field combinations before gradients; independent signed boundary flux/work and volume residual work; no projection, symmetrization, clipping or field correction",
        "old_naive_gate_reclassified":false,"physical_qualified":false}))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture(leak: f64) -> (System, Vec<Vec<C>>) {
        let g = 2_f64.powi(20);
        let mut a = System::new(2);
        if leak > 0. {
            a.edge(0, 1, C::new(leak, 0.)).unwrap();
        }
        for t in 0..4 {
            a.boundary(t / 2, t, C::new(g, 0.)).unwrap();
        }
        let hi = (2. * g + leak) / (4. * (g + leak));
        let lo = leak / (4. * (g + leak));
        (
            a,
            vec![
                vec![C::new(hi, 0.), C::new(lo, 0.)],
                vec![C::new(hi, 0.), C::new(lo, 0.)],
                vec![C::new(lo, 0.), C::new(hi, 0.)],
            ],
        )
    }
    #[test]
    fn high_contrast_boundary_work_matches_analytic_weak_and_strong_energy_without_projection() {
        let leak = 2_f64.powi(-10);
        let g = 2_f64.powi(20);
        let (a, f) = fixture(leak);
        let value = observe(&a, &f, &[0.]).unwrap();
        assert_eq!(value["all_energy_gates_accepted"], true);
        let exact = g * leak / (g + leak);
        assert!(
            (value["direct_boundary_work_Gram_S"][2][2].as_f64().unwrap() / exact - 1.).abs()
                < 1e-8
        );
        for i in 0..2 {
            assert!(
                (value["direct_boundary_work_Gram_S"][i][i].as_f64().unwrap() / g - 1.).abs()
                    < 1e-14
            );
        }
        assert_eq!(value["old_naive_gate_reclassified"], false);
    }
    #[test]
    fn zero_leakage_is_exact_and_a_perturbed_boundary_field_is_not_corrected_or_averaged() {
        let (a, f) = fixture(0.);
        let v = observe(&a, &f, &[]).unwrap();
        assert_eq!(v["direct_boundary_work_Gram_S"][2][2], 0.);
        let (a, mut f) = fixture(2_f64.powi(-10));
        f[0][0].re += 1e-9;
        let v = observe(&a, &f, &[0.]).unwrap();
        assert_eq!(v["all_energy_gates_accepted"], false);
        assert_ne!(
            v["direct_boundary_work_Gram_S"][0][2],
            v["direct_boundary_work_Gram_S"][2][0]
        );
        assert!(
            v["volume_row_residual_work_Gram_S"][2][2]
                .as_f64()
                .unwrap()
                .abs()
                > 1e-8
        );
        f[0][0].im = 1.;
        assert!(observe(&a, &f, &[0.]).is_err());
    }
    #[test]
    fn rounded_analytic_fields_can_pass_unit_guards_and_still_fail_the_weak_goal() {
        let (a, f) = fixture(2_f64.powi(-40));
        for i in 0..3 {
            let mut voltage = [C::default(); 4];
            voltage[i] = C::new(1., 0.);
            assert!(a.residual(&f[i], &a.rhs(&voltage)).passed());
        }
        let v = observe(&a, &f, &[0.]).unwrap();
        assert!(
            v["material_energy_observer"]["weak_leakage_mode"]["total_energy_W"]
                .as_f64()
                .unwrap()
                > 0.
        );
        assert_eq!(v["diagonal_energy_gates"][2]["accepted"], false);
        assert_eq!(v["all_energy_gates_accepted"], false);
    }
}
