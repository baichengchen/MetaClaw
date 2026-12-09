//! Admission preserves original physical lineage and numerical qualifications.
mod far_field;
mod geometry;
mod qualification;
use super::*;
use arrays::{bytes, floats, ints};
#[derive(Debug)]
pub struct Decoded {
    pub vertices: Vec<f64>,
    pub indices: Vec<i32>,
    pub regions: Vec<i32>,
    pub currents: Vec<f64>,
    pub e: Vec<f64>,
    pub h: Vec<f64>,
    pub valid: Vec<u8>,
}
fn pair(v: &Value) -> Result<[f64; 2]> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or("Complex pair required")?;
    Ok([number(&a[0])?, number(&a[1])?])
}
fn cclose(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).hypot(a[1] - b[1]) <= 1e-10 * b[0].hypot(b[1]).max(1.0)
}
fn divide(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let d = b[0] * b[0] + b[1] * b[1];
    [
        (a[0] * b[0] + a[1] * b[1]) / d,
        (a[1] * b[0] - a[0] * b[1]) / d,
    ]
}
pub fn admit(f: &Value, p: &Value, state: usize, run: Option<&str>) -> Result<Decoded> {
    let model = validate_project(p)?;
    let q = curvature(state)?;
    require(
        f["schema"] == "metaclaw.flexible-frame/1"
            && same_data(&f["project"], p)
            && integer(&f["state_index"], 30)? == state
            && number(&f["curvature_m_inv"])? == q
            && f["backend_id"] == p["backend_id"]
            && f["model_id"] == p["model_id"]
            && hex(&f["run_id"], 12)
            && run.is_none_or(|r| f["run_id"] == r),
        "Geometry and fields differ from this model, run or bend",
    )?;
    require(
        hex(&f["solution_id"], 32)
            && f["geometry_solution_id"] == f["solution_id"]
            && f["field_solution_id"] == f["solution_id"]
            && f["evidence_kind"]
                == if model == Model::Wire {
                    "native_wire_em"
                } else {
                    "native_surface_em"
                }
            && ["computed", "qualified"].contains(&f["status"].as_str().unwrap_or("")),
        "Complete native electromagnetic solution identity required",
    )?;
    for k in ["numerical_source_run_id", "reattached_from_run_id"] {
        if let Some(v) = f.get(k) {
            require(hex(v, 12), "Invalid numerical attempt lineage")?;
        }
    }
    require(
        (0.0..=1e-6).contains(&number(&f["diagnostics"]["relative_residual"])?),
        "True operator residual did not converge",
    )?;
    let e = floats(&f["e_v_per_m"], Some(&[16641, 3, 2]), false)?;
    let h = floats(&f["h_a_per_m"], Some(&[16641, 3, 2]), false)?;
    let valid = bytes(&f["valid"], "|u1", Some(&[16641]))?;
    require(
        valid.contains(&1) && valid.iter().all(|v| *v <= 1),
        "Invalid observation mask",
    )?;
    for (key, data) in [("field_scale_v_per_m", &e), ("field_scale_a_per_m", &h)] {
        let mut scale = 0.0_f64;
        for (i, ok) in valid.iter().enumerate() {
            if *ok == 1 {
                let a = &data[6 * i..6 * i + 6];
                require(
                    a.iter().all(|v| v.is_finite()),
                    "Valid observation has nonfinite fields",
                )?;
                scale = scale.max(a.iter().fold(0.0_f64, |a, b| a.hypot(*b)) / 2.0_f64.sqrt());
            }
        }
        require(
            close(number(&f[key])?, scale) && scale > 0.0,
            "Recorded field scale differs from absolute RMS maximum",
        )?;
    }
    require(
        f["field_scale_policy"] == "common_absolute_rms_maximum_across_all_solved_states",
        "Field scale policy differs",
    )?;
    let g = &f["geometry"];
    let wire = model == Model::Wire;
    let arity = if wire { 2 } else { 3 };
    let index_key = if wire { "segments" } else { "triangles" };
    require(
        g["kind"] == if wire { "wire" } else { "laminate" }
            && g["vertices_m"]["shape"]
                .as_array()
                .is_some_and(|a| a.len() == 2 && a[1] == 3)
            && g[index_key]["shape"]
                .as_array()
                .is_some_and(|a| a.len() == 2 && a[1] == arity),
        "Solved geometry is missing",
    )?;
    let vertices = floats(&g["vertices_m"], None, true)?;
    let nv = vertices.len() / 3;
    let indices = ints(&g[index_key], None)?;
    let nt = indices.len() / arity;
    require(
        (2..=200000).contains(&nv)
            && (1..=200000).contains(&nt)
            && indices.iter().all(|v| *v >= 0 && (*v as usize) < nv)
            && indices
                .chunks_exact(arity)
                .all(|a| (0..arity).all(|i| (0..i).all(|j| a[j] != a[i]))),
        "Invalid or degenerate solved mesh",
    )?;
    let b = &f["current_basis"];
    let nc = integer(&b["coefficient_count"], 200000)?;
    require(nc > 0, "Missing solved current basis")?;
    let currents = floats(&f["currents"], Some(&[nc, 2]), true)?;
    if wire {
        require(
            b["kind"] == "continuous_piecewise_linear_axial_interior_nodes"
                && b["kernel_id"] == "reduced_radius_axial_v1"
                && nc == nv - 2
                && same_data(&g["radius_m"], &p["wire_radius_m"])
                && b["current_units"] == "A",
            "Wire basis, radius or units differ",
        )?;
    } else {
        let blocks = b["block_counts"]
            .as_array()
            .filter(|a| a.len() == 3)
            .ok_or("Three coupled current blocks required")?;
        let mut sum = 0;
        for n in blocks {
            let n = integer(n, 200000)?;
            require(n > 0, "Empty coupled current block")?;
            sum += n;
        }
        require(
            b["kind"] == "contacted_conductor_electric_dielectric_electric_dielectric_magnetic_rwg"
                && b["block_units"] == json!(["A", "A", "V"])
                && sum == nc
                && blocks[1] == blocks[2],
            "Invalid coupled conductor/dielectric current basis",
        )?;
        let semantics = match b["formulation"].as_str() {
            Some("contacted_efie_pmchwt_unit_flux_rwg_v1") => "interior_equivalence_traces",
            Some("contacted_direct_sheet_correction_efie_pmchwt_unit_flux_rwg_v2") => {
                "correction_currents_relative_to_direct_physical_sheet"
            }
            _ => return Err("Unknown printed interface formulation".into()),
        };
        require(
            b["interface_coefficient_semantics"] == semantics
                && f["diagnostics"]["interface_coefficient_semantics"] == semantics
                && f["diagnostics"]["formulation"] == b["formulation"]
                && same_data(&f["diagnostics"]["frequency_hz"], &p["frequency_hz"])
                && same_data(&f["diagnostics"]["epsilon_r"], &p["epsilon_r"])
                && number(&f["diagnostics"]["curvature_m_inv"])? == q,
            "Printed material or interface diagnostics differ",
        )?;
    }
    let qualified = f["qualification"]["qualified"]
        .as_bool()
        .ok_or("Qualification status missing")?;
    require(
        (f["status"] == "qualified") == qualified
            && (!qualified || integer(&f["qualification"]["state_index"], 30)? == state),
        "Qualified status lacks matching state qualification",
    )?;
    let port = &f["port"];
    let v = pair(&port["voltage_peak_v"])?;
    let i = pair(&port["current_peak_a"])?;
    let sum = [v[0] + 50. * i[0], v[1] + 50. * i[1]];
    let difference = [v[0] - 50. * i[0], v[1] - 50. * i[1]];
    require(
        cclose(pair(&port["impedance_ohm"])?, divide(v, i))
            && cclose(pair(&port["s11"])?, divide(difference, sum))
            && cclose([sum[0] / 20., sum[1] / 20.], [1., 0.])
            && close(
                number(&port["accepted_power_w"])?,
                0.5 * (v[0] * i[0] + v[1] * i[1]),
            ),
        "Port voltage, current, impedance, S11 or normalization disagree",
    )?;
    for k in ["accepted_power_w", "radiated_power_w"] {
        require(number(&port[k])? > 0.0, "Invalid port power")?;
    }
    qualification::timings(f)?;
    if qualified {
        qualification::admit(f, model)?;
    }
    let regions = if wire {
        vec![]
    } else {
        ints(&g["regions"], Some(&[nt]))?
    };
    let decoded = Decoded {
        vertices,
        indices,
        regions,
        currents,
        e,
        h,
        valid,
    };
    if wire {
        geometry::wire(f, &decoded)?;
    } else {
        geometry::printed(f, &decoded)?;
    }
    far_field::admit(f)?;
    Ok(decoded)
}
