//! Original printed adapter. No alternate surface formulation or mesh policy.
use super::*;
use metaclaw_rfdesign::flexible_surface as surface;
mod profile;
mod qualification;
#[cfg(test)]
mod tests;
pub(super) fn points() -> Vec<[f64; 3]> {
    let mut p = worker::points();
    p.extend(profile::PROBES);
    p
}
fn value<T: serde::Serialize + ?Sized>(v: &T) -> Result<Value> {
    serde_json::to_value(v).map_err(|e| e.to_string())
}
pub(super) fn validate_profile() -> Result<()> {
    profile::get().map(|_| ())
}
fn ints(v: &Value, shape: &[usize]) -> Result<Value> {
    fn gather(v: &Value, b: &mut Vec<u8>) -> Result<()> {
        if let Some(a) = v.as_array() {
            for v in a {
                gather(v, b)?;
            }
        } else {
            let n = v
                .as_u64()
                .filter(|n| *n <= i32::MAX as u64)
                .ok_or("Printed index invalid")?;
            b.extend((n as i32).to_le_bytes());
        }
        Ok(())
    }
    let mut b = Vec::new();
    gather(v, &mut b)?;
    profile::require(
        b.len() == shape.iter().product::<usize>() * 4,
        "Printed integer dimensions differ",
    )?;
    Ok(frame::packed(b, "<i4", shape))
}
pub(super) fn pack(
    r: &surface::solve::Output,
    project: &Value,
    run: &str,
    state: usize,
    peak: u64,
    fresh_started: Instant,
    cancel: &dyn Fn() -> bool,
) -> Result<Value> {
    profile::require(
        contract::validate_project(project)? == Model::Printed
            && r.discretization.curvature_m_inv == contract::curvature(state)?
            && r.postprocessing.points_m == points(),
        "Printed result geometry/observation roster differs",
    )?;
    let policy = profile::policy();
    profile::require(
        policy["numerical"]
            .as_object()
            .unwrap()
            .iter()
            .all(|(k, v)| metaclaw_studio::model::same_data(&r.diagnostics[k], v)),
        "Surface result differs from original current numerical policy",
    )?;
    let d = &r.discretization;
    let mesh = &d.mesh;
    let basis = &d.basis;
    let s = &r.solution;
    let post = &r.postprocessing;
    let fields = post
        .fields
        .as_ref()
        .ok_or("Complete printed fields missing")?;
    let mask = &post
        .classification
        .as_ref()
        .ok_or("Printed classification missing")?
        .valid;
    let pattern = post
        .pattern
        .as_ref()
        .ok_or("Printed far-field pattern missing")?;
    profile::require(
        mask.len() == 16647
            && fields.electric_v_m.len() == 16647
            && fields.magnetic_a_m.len() == 16647,
        "Printed complete physical observation support missing",
    )?;
    let (nv, nt, nc, nd) = (
        mesh.vertices_m.len(),
        mesh.triangles.len(),
        s.coefficients_c_a.len(),
        s.coefficients_d_a.len(),
    );
    let e = value(&fields.electric_v_m[..16641])?;
    let h = value(&fields.magnetic_a_m[..16641])?;
    let valid = value(&mask[..16641])?;
    let currents = s
        .coefficients_c_a
        .iter()
        .chain(&s.coefficients_d_a)
        .chain(&s.coefficients_m_v)
        .copied()
        .collect::<Vec<_>>();
    let qualification = qualification::bind(r, cancel);
    if cancel() {
        return Err("cancelled".into());
    }
    let mut diagnostics = r.diagnostics.clone();
    diagnostics["numerical_policy_id"] = policy["numerical_policy_id"].clone();
    diagnostics["relative_residual"] = json!(s.true_scaled_relative_residual);
    diagnostics["far_field_persistence"] = json!({"pattern_source":"retained_radiation_evaluation","reconstruction_elapsed_s":0.,"fresh_electromagnetic_solve":false,"full_near_field_reconstruction":false});
    let total = if let Some(retained) = diagnostics.get("retained_electromagnetic_solve") {
        profile::number(&retained["original_total_s"])?
    } else if diagnostics.get("operator_recovery").is_some() {
        profile::number(&diagnostics["total_s"])?
    } else {
        fresh_started.elapsed().as_secs_f64()
    };
    profile::require(
        total.is_finite() && total > 0.,
        "Printed actual elapsed time missing",
    )?;
    let solution = id(32)?;
    let mut f = json!({"schema":"metaclaw.flexible-frame/1","project":project,"run_id":run,"solution_id":solution,
        "geometry_solution_id":solution,"field_solution_id":solution,"backend_id":project["backend_id"],"model_id":project["model_id"],
        "state_index":state,"curvature_m_inv":contract::curvature(state)?,"evidence_kind":"native_surface_em",
        "status":if qualification["qualified"]==true {"qualified"}else{"computed"},"qualification":qualification,
        "geometry":{"kind":"laminate","vertices_m":frame::array(&value(&mesh.vertices_m)?,&[nv,3],false)?,
            "triangles":ints(&value(&mesh.triangles)?,&[nt,3])?,"regions":ints(&value(&mesh.metal_region_ids)?,&[nt])?,
            "material_uv_m":frame::array(&value(&mesh.material_uv_m)?,&[nv,2],false)?,"layer_offsets_m":frame::array(&value(&mesh.layer_offsets_m)?,&[nv],false)?,
            "interface_ids":ints(&value(&mesh.interface_ids)?,&[nt])?,"protected_face_mask":frame::bytes(&value(&mesh.protected_face_mask)?,&[nt])?,
            "left_feed_vertex_ids":ints(&value(&mesh.left_feed_vertex_ids)?,&[mesh.left_feed_vertex_ids.len()])?,
            "right_feed_vertex_ids":ints(&value(&mesh.right_feed_vertex_ids)?,&[mesh.right_feed_vertex_ids.len()])?},
        "current_basis":{"kind":"contacted_conductor_electric_dielectric_electric_dielectric_magnetic_rwg","coefficient_count":currents.len(),
            "block_counts":[nc,nd,s.coefficients_m_v.len()],"block_units":["A","A","V"],"formulation":diagnostics["formulation"],
            "interface_coefficient_semantics":diagnostics["interface_coefficient_semantics"],
            "basis_edges":ints(&value(&basis.basis_edges)?,&[nd,2])?,"basis_triangles":ints(&value(&basis.basis_triangles)?,&[nd,2])?,
            "conductor_basis_indices":ints(&value(&d.conductor_basis_indices)?,&[nc])?,"source_face_mask":frame::bytes(&value(&d.source_face_mask)?,&[nt])?},
        "currents":frame::array(&value(&currents)?,&[currents.len(),2],false)?,
        "e_v_per_m":frame::array(&e,&[16641,3,2],true)?,"h_a_per_m":frame::array(&h,&[16641,3,2],true)?,"valid":frame::bytes(&valid,&[16641])?,
        "reference_probes":{"schema":"metaclaw.flexible-surface-reference-probes/1","points_m":frame::array(&json!(profile::PROBES),&[6,3],false)?,
            "e_v_per_m":frame::array(&value(&fields.electric_v_m[16641..])?,&[6,3,2],true)?,
            "h_a_per_m":frame::array(&value(&fields.magnetic_a_m[16641..])?,&[6,3,2],true)?,"valid":frame::bytes(&value(&mask[16641..])?,&[6])?},
        "port":{"voltage_peak_v":s.port.port_voltage_v,"current_peak_a":s.port.port_current_a,"impedance_ohm":s.input_impedance_ohm,
            "s11":s.port.s11,"accepted_power_w":s.port.accepted_power_w,"radiated_power_w":pattern.radiated_power_w},
        "diagnostics":diagnostics,"timings_s":{"total":total},"field_scale_v_per_m":frame::rms(&e,&valid)?,"field_scale_a_per_m":frame::rms(&h,&valid)?,
        "field_scale_policy":"common_absolute_rms_maximum_across_all_solved_states","created_at":now()?,"host_peak_rss_bytes":peak,"device":"cpu",
        "numerical_qualification":if qualification["qualified"]==true {"qualified_for_declared_profile_and_reference_probes"}else{"pending_independent_and_discretization_evidence"}});
    if let Some(reconstruction) = diagnostics.get("retained_current_field_reconstruction") {
        f["timings_s"]["field_reconstruction"] =
            json!(profile::number(&reconstruction["elapsed_s"])?);
    }
    let n = pattern.directions.len();
    let count = n.min(17);
    profile::require(count >= 2, "Printed far-field roster missing")?;
    let directions = (0..count)
        .map(|i| pattern.directions[i * (n - 1) / (count - 1)])
        .collect::<Vec<_>>();
    let electric = qualification::combined(r);
    let replay = surface::fields::far(
        basis,
        &electric,
        &s.coefficients_m_v,
        &directions,
        2.4e9,
        4,
        cancel,
    )
    .map_err(|e| e.to_string())?;
    f["far_field"] = frame::far_with_replay(&f, &value(pattern)?, &replay)?;
    contract::frame::admit(&f, project, state, Some(run))?;
    Ok(f)
}
