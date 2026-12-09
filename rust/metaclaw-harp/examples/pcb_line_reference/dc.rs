//! Four-terminal volume conduction; finite ground return is not a perfect node.
use super::grid::{Grid3, Region};
use super::input::Fixture;
use super::operator::{Limits, System};
use super::{C, Result, require};
use nalgebra::{Matrix4, Vector4};
use serde_json::{Value, json};
fn copper(r: Region) -> bool {
    matches!(r, Region::Signal | Region::Ground)
}
pub fn assemble(
    f: Fixture,
    g: &Grid3,
    zero_substrate_control: bool,
    limits: &Limits,
) -> Result<(System, Vec<f64>, Vec<usize>)> {
    require(
        f.copper_sigma > 0. && f.dielectric_sigma > 0.,
        "invalid physical conductivity",
    )?;
    let ny = g.section.ny();
    limits.record("dc-grid",&json!({"x_m":g.x,"y_m":g.section.y,"z_m":g.section.z,"sigma_copper":f.copper_sigma,"sigma_dielectric":if zero_substrate_control{0.}else{f.dielectric_sigma},"active_order":"x then z then y, omit sigma0 cells","terminal_order":["signal_left","signal_right","ground_left","ground_right"]}))?;
    let nz = g.section.nz();
    let nx = g.x.len() - 1;
    let section = ny * nz;
    let sigma = g
        .section
        .material
        .iter()
        .map(|m| match m {
            Region::Signal | Region::Ground => f.copper_sigma,
            Region::Dielectric if !zero_substrate_control => f.dielectric_sigma,
            _ => 0.,
        })
        .collect::<Vec<_>>();
    let mut map = vec![usize::MAX; nx * section];
    let mut n = 0;
    for (i, m) in map.iter_mut().enumerate() {
        if sigma[i % section] > 0. {
            *m = n;
            n += 1;
        }
    }
    let mut a = System::new(n);
    let mut shares = Vec::new();
    for ix in 0..nx {
        limits.check()?;
        for iz in 0..nz {
            for iy in 0..ny {
                let index = ix * section + iz * ny + iy;
                let id = map[index];
                if id == usize::MAX {
                    continue;
                }
                let widths = [
                    g.x[ix + 1] - g.x[ix],
                    g.section.y[iy + 1] - g.section.y[iy],
                    g.section.z[iz + 1] - g.section.z[iz],
                ];
                let region = g.section.material[index % section];
                for axis in 0..3 {
                    let neighbor = match axis {
                        0 if ix + 1 < nx => Some(index + section),
                        1 if iy + 1 < ny => Some(index + 1),
                        2 if iz + 1 < nz => Some(index + ny),
                        _ => None,
                    };
                    if let Some(j) = neighbor
                        && map[j] != usize::MAX
                    {
                        let other = match axis {
                            0 => g.x[ix + 2] - g.x[ix + 1],
                            1 => g.section.y[iy + 2] - g.section.y[iy + 1],
                            _ => g.section.z[iz + 2] - g.section.z[iz + 1],
                        };
                        let area = widths[(axis + 1) % 3] * widths[(axis + 2) % 3];
                        let rl = widths[axis] / (2. * sigma[index % section]);
                        let rr = other / (2. * sigma[j % section]);
                        let weight = area / (rl + rr);
                        a.edge(id, map[j], C::new(weight, 0.))?;
                        shares.push(
                            (if copper(region) { rl } else { 0. }
                                + if copper(g.section.material[j % section]) {
                                    rr
                                } else {
                                    0.
                                })
                                / (rl + rr),
                        );
                    }
                }
                if copper(region) {
                    let terminal = if region == Region::Signal { 0 } else { 2 };
                    let conductance =
                        2. * sigma[index % section] * widths[1] * widths[2] / widths[0];
                    if ix == 0 {
                        a.boundary(id, terminal, C::new(conductance, 0.))?;
                    }
                    if ix + 1 == nx {
                        a.boundary(id, terminal + 1, C::new(conductance, 0.))?;
                    }
                }
            }
        }
    }
    Ok((a, shares, map))
}
pub fn solve(
    f: Fixture,
    g: &Grid3,
    zero_substrate_control: bool,
    limits: &Limits,
) -> Result<Value> {
    let ny = g.section.ny();
    let nz = g.section.nz();
    let nx = g.x.len() - 1;
    let section = ny * nz;
    let (mut a, shares, map) = assemble(f, g, zero_substrate_control, limits)?;
    let n = a.diagonal.len();
    let mut matrix = Matrix4::<f64>::zeros();
    if limits.dc_multigrid {
        let mut cells = vec![
            super::multigrid::Cell {
                x: 0,
                y: 0,
                z: 0,
                region: 1
            };
            n
        ];
        for ix in 0..nx {
            for iz in 0..nz {
                for iy in 0..ny {
                    let index = ix * section + iz * ny + iy;
                    let id = map[index];
                    if id == usize::MAX {
                        continue;
                    }
                    let region = match g.section.material[index % section] {
                        Region::Signal => 1,
                        Region::Ground => 2,
                        Region::Dielectric => 3,
                        _ => return Err("unsupported active DC region".into()),
                    };
                    cells[id] = super::multigrid::Cell {
                        x: ix,
                        y: iy,
                        z: iz,
                        region,
                    };
                }
            }
        }
        limits.record("dc-multigrid-request",&json!({"profile":super::multigrid::PROFILE,"finest_nodes":n,"finest_edges":a.edges.len(),"finest_boundary":a.boundary.len(),"memory_cap_bytes":1536usize<<20,"setup_deadline":"same case monotonic wall; checked at each level"}))?;
        let mg = match super::multigrid::Hierarchy::build_checked(&a, cells, 1536 << 20, || {
            limits.check()
        }) {
            Ok(mg) => mg,
            Err(reason) => {
                limits.record("dc-multigrid-refusal",&json!({"reason":reason,"physical_operator_unchanged":true,"PDE_iteration_started":false}))?;
                return Err(reason);
            }
        };
        limits.record("dc-multigrid", &mg.summary())?;
        a.multigrid = Some(mg);
    }
    let mut coarse = vec![vec![0.; n]; 4];
    for ix in 0..nx {
        for cell in 0..section {
            let id = map[ix * section + cell];
            if id == usize::MAX {
                continue;
            }
            let group = match g.section.material[cell] {
                Region::Signal => Some(0),
                Region::Ground => Some(2),
                _ => None,
            };
            if let Some(group) = group {
                coarse[group][id] = 1.;
                coarse[group + 1][id] =
                    ((g.x[ix] + g.x[ix + 1]) / 2. - (g.x[0] + g.x[nx]) / 2.) / (g.x[nx] - g.x[0]);
            }
        }
    }
    a.set_dc_coarse(coarse)?;
    if limits.dc_precision {
        limits.record("precision-source-topology",&json!({"grid_faces_m":{"x":g.x,"y":g.section.y,"z":g.section.z},
            "active_cell_map":map,"terminal_order":["signal_left","signal_right","ground_left","ground_right"],
            "source_coefficient_assembly_unchanged":true,"zero_substrate_control":zero_substrate_control}))?;
        return super::dc_precision::solve(&a, &shares, zero_substrate_control, limits);
    }
    limits.record("dc-conditioning",&json!({"basis":["signal-constant","signal-linear-x","ground-constant","ground-linear-x"],"correction":"balanced SPD Q Mlocal Qtranspose + Z (Ztranspose A Z)^-1 Ztranspose","local_profile":if limits.dc_multigrid {super::multigrid::PROFILE}else{"legacy-two-cell-block-Jacobi"},"fit":false}))?;
    let mut fields = Vec::new();
    let mut receipts = Vec::new();
    for terminal in 0..3 {
        let mut voltage = [C::default(); 4];
        voltage[terminal] = C::new(1., 0.);
        limits.voltage(&voltage);
        limits.record("dc-rhs", &json!({"terminal":terminal}))?;
        let solution = a.solve(&a.rhs(&voltage), limits)?;
        let current = a.currents(&solution.x, &voltage);
        for row in 0..4 {
            matrix[(row, terminal)] = current[row].re;
        }
        let energy = a.energy(&solution.x, &voltage).re;
        require(
            (energy - current[terminal].re).abs() <= 1e-8 * energy.abs().max(1e-12),
            "DC independent flux/energy failed",
        )?;
        receipts.push(json!({"iterations":solution.iterations,"equation_unit":"A","fresh_residual":solution.fresh.json()}));
        fields.push(solution.x);
    }
    fields.push(
        (0..n)
            .map(|i| C::new(1., 0.) - fields.iter().map(|v| v[i]).sum::<C>())
            .collect(),
    );
    for row in 0..4 {
        matrix[(row, 3)] = -(0..3).map(|col| matrix[(row, col)]).sum::<f64>();
    }
    let scale = matrix.norm();
    require(scale > 0. && scale.is_finite(), "DC matrix invalid")?;
    let symmetry = (matrix - matrix.transpose()).norm() / scale;
    let kcl = (matrix.transpose() * Vector4::repeat(1.)).norm() / scale;
    let eigen = matrix.symmetric_eigen().eigenvalues;
    let mut copper_loss = Matrix4::<f64>::zeros();
    let mut dielectric_loss = Matrix4::<f64>::zeros();
    for (e, share) in a.edges.iter().zip(&shares) {
        for i in 0..4 {
            for j in 0..4 {
                let p = e.g.re
                    * ((fields[i][e.a] - fields[i][e.b]).conj()
                        * (fields[j][e.a] - fields[j][e.b]))
                        .re;
                copper_loss[(i, j)] += p * share;
                dielectric_loss[(i, j)] += p * (1. - share);
            }
        }
    }
    for e in &a.boundary {
        for i in 0..4 {
            for j in 0..4 {
                let vi = if e.terminal == i { 1. } else { 0. };
                let vj = if e.terminal == j { 1. } else { 0. };
                copper_loss[(i, j)] +=
                    e.g.re * ((fields[i][e.cell] - vi).conj() * (fields[j][e.cell] - vj)).re;
            }
        }
    }
    let full_material_defect = (copper_loss + dielectric_loss - matrix).norm();
    // This mode is exactly null when substrate sigma=0. Its independent
    // dielectric dissipation must not disappear behind the large Cu modes.
    let leakage_mode = Vector4::new(0.5, 0.5, -0.5, -0.5);
    let leakage_terminal_power = leakage_mode.dot(&(matrix * leakage_mode));
    let leakage_copper_power = leakage_mode.dot(&(copper_loss * leakage_mode));
    let leakage_dielectric_power = leakage_mode.dot(&(dielectric_loss * leakage_mode));
    let old_weak_defect =
        (leakage_terminal_power - leakage_copper_power - leakage_dielectric_power).abs();
    let old_weak_tolerance = 1e-8 * leakage_terminal_power.abs().max(1e-12);
    let old_weak_pass = leakage_dielectric_power > 0. && old_weak_defect <= old_weak_tolerance;
    let stable_boundary = super::dc_boundary::observe(&a, &fields[..3], &shares)?;
    let stable_modal = stable_boundary["material_energy_observer"].clone();
    let rows = |m: &Matrix4<f64>| {
        (0..4)
            .map(|i| (0..4).map(|j| m[(i, j)]).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    let original_naive = json!({"terminal_W":leakage_terminal_power,"copper_W":leakage_copper_power,
        "dielectric_W":leakage_dielectric_power,"defect_W":old_weak_defect,"tolerance_W":old_weak_tolerance,
        "original_gate_passed":old_weak_pass,"original_gate_reclassified":false});
    limits.record("dc-boundary-work-v2-full-diagnostics",&json!({"observer_id":super::dc_boundary::ID,
        "conductance_S":rows(&matrix),"copper_dissipation_S":rows(&copper_loss),"dielectric_dissipation_S":rows(&dielectric_loss),
        "original_naive_weak_leakage":original_naive,"direct_boundary_work_observers":stable_boundary,
        "relative_reciprocity":symmetry,"relative_KCL":kcl,"raw_eigenvalues_S":eigen.as_slice(),
        "full_material_matrix_defect_S":full_material_defect,"full_material_matrix_tolerance_S":1e-8*scale,
        "solves":receipts,"all_fields_already_journaled":true,"physical_qualified":false}))?;
    require(symmetry <= 1e-10, "DC reciprocity failed")?;
    require(kcl <= 1e-10, "DC KCL failed")?;
    require(
        eigen.iter().all(|v| *v >= -1e-10 * scale),
        "DC negative physical conductance mode",
    )?;
    require(
        full_material_defect <= 1e-8 * scale,
        "full DC material-power matrix failed",
    )?;
    if !zero_substrate_control {
        require(
            stable_modal["weak_leakage_mode"]["dielectric_W"]
                .as_f64()
                .is_some_and(|v| v > 0.),
            "nonzero direct substrate leakage mode missing",
        )?;
    }
    require(
        stable_boundary["all_energy_gates_accepted"] == true,
        "direct independent boundary-work/material energy failed",
    )?;
    let port_y = if zero_substrate_control {
        Value::Null
    } else {
        let reduced = matrix.fixed_view::<3, 3>(0, 0).into_owned();
        let inv = reduced.try_inverse().ok_or("DC gauge inverse singular")?;
        let b = nalgebra::Matrix3x2::<f64>::new(1., 0., 0., 1., -1., 0.); // ground_right is gauge
        let z = b.transpose() * inv * b;
        let y = z
            .try_inverse()
            .ok_or("paired-current port inverse singular")?;
        let rows = vec![vec![y[(0, 0)], y[(0, 1)]], vec![y[(1, 0)], y[(1, 1)]]];
        json!(rows)
    };
    Ok(
        json!({"direct_boundary_work_observers":stable_boundary,"original_naive_weak_gate":original_naive,"direct_modal_observers":stable_modal,"unknowns":n,"grid_faces_m":{"x":g.x,"y":g.section.y,"z":g.section.z},"sigma_zero_analytic_control":zero_substrate_control,"terminal_order":["signal_left","signal_right","ground_left","ground_right"],"conductance_S":rows(&matrix),"copper_dissipation_S":rows(&copper_loss),"dielectric_dissipation_S":rows(&dielectric_loss),"raw_eigenvalues_S":eigen.as_slice(),"weak_leakage_mode":{"voltage_V":leakage_mode.as_slice(),"terminal_W":leakage_terminal_power,"copper_W":leakage_copper_power,"dielectric_W":leakage_dielectric_power},"paired_current_port_Y_S":port_y,"relative_reciprocity":symmetry,"relative_KCL":kcl,"solves":receipts,"physical_qualified":false}),
    )
}
#[cfg(test)]
mod tests {
    use super::super::grid::{Grid2, region, uniform};
    use super::*;
    #[test]
    fn finite_ground_and_dc_leakage_power_matrix() {
        let mut f = Fixture {
            length: 2.,
            width: 4.,
            trace: 2.,
            height: 1.,
            thickness: 0.5,
            copper_sigma: 2.,
            dielectric_sigma: 0.1,
            epsilon_r: 3.66,
        };
        let y = uniform(-2., 2., 8).unwrap();
        let z = vec![-0.5, -0.25, 0., 0.5, 1., 1.25, 1.5];
        let mut material = Vec::new();
        for zz in z.windows(2) {
            for yy in y.windows(2) {
                material.push(region(f, (yy[0] + yy[1]) / 2., (zz[0] + zz[1]) / 2.));
            }
        }
        let g = Grid3 {
            x: uniform(-1., 1., 4).unwrap(),
            section: Grid2 { y, z, material },
        };
        let control = solve(f, &g, true, &Limits::new(3.).unwrap()).unwrap();
        let k = control["conductance_S"].as_array().unwrap();
        assert!(
            (k[0][0].as_f64().unwrap() - f.copper_sigma * f.trace * f.thickness / f.length).abs()
                < 1e-10
        );
        assert!(
            (k[2][2].as_f64().unwrap() - f.copper_sigma * f.width * f.thickness / f.length).abs()
                < 1e-10
        );
        let measured_return_series =
            1. / k[0][0].as_f64().unwrap() + 1. / k[2][2].as_f64().unwrap();
        let exact_return_series = f.length / (f.copper_sigma * f.trace * f.thickness)
            + f.length / (f.copper_sigma * f.width * f.thickness);
        assert!((measured_return_series / exact_return_series - 1.).abs() < 1e-10);
        let physical = solve(f, &g, false, &Limits::new(3.).unwrap()).unwrap();
        assert!(physical["dielectric_dissipation_S"][0][0].as_f64().unwrap() > 0.);
        f.copper_sigma = -1.;
        assert!(solve(f, &g, false, &Limits::new(1.).unwrap()).is_err());
    }
}
