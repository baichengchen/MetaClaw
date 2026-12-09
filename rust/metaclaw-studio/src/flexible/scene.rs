use super::*;
pub fn mesh() -> Value {
    fn axis(extent: i32, extra: &[f64]) -> Vec<f64> {
        let mut points: Vec<i64> = (0..=extent)
            .map(|i| (-extent + 2 * i) as i64 * 1_000_000_000)
            .chain(extra.iter().map(|x| (x * 1e9).round() as i64))
            .collect();
        points.sort();
        points.dedup();
        points.into_iter().map(|x| x as f64 / 1e12).collect()
    }
    json!({"axes_m":{"x":axis(60,&[-32.,-29.,-1.,1.,29.,32.]),"y":axis(30,&[-6.,-1.,1.,6.]),"z":axis(30,&[-0.125,0.125])},"pml_cells":7})
}
pub fn harp_scene(p: &Value, state: usize) -> Result<Value> {
    let model = validate_project(p)?;
    let q = curvature(state)?;
    require(
        model == Model::Printed,
        "HARP round-wire geometry and distributed-source support are not implemented. The wire model is retained.",
    )?;
    require(
        state == 15,
        "HARP curved-laminate discretization is not implemented. The selected bend is retained; select Return to flat explicitly.",
    )?;
    let scene = json!({"schema":"metaclaw.antenna-scene/1","id":format!("flexible-printed-flat-harp-{state}"),"revision":1,"name":"Flexible Antenna · flat printed laminate · HARP","units":"m",
    "provenance":{"flexible_harp":{"schema":"metaclaw.flexible-harp-scene-binding/1","implementation":"flexible-flat-printed-harp-scene/1","physical_project":p,"state_index":state,"curvature_m_inv":q,"geometry":"exact flat physical dimensions; no PEC thickness","source_mapping":"uniform finite aperture; positive-to-negative voltage line; power-conjugate HARP port","source_equivalence_qualified":false,"convergence_qualified":false,"qualified_mom_result_reused":false,"supported_outputs":["complex S11","complex Zin"],"field_scope":"The existing 129 by 129 MoM field/current bundle is not emitted by this scene adapter.","target_scope":"Zero-dB passivity ceiling for schema completeness; no matching or optimization target is claimed."}},
    "materials":[{"id":"laminate","epsilon_r":2.2,"mu_r":1,"loss":{"kind":"conductivity","sigma_s_m":0}}],
    "dielectrics":[{"id":"finite-laminate","material_id":"laminate","bounds_m":[-0.032,0.032,-0.006,0.006,-0.000125,0.000125]}],
    "conductors":[{"id":"left-pec-arm","kind":"sheet","role":"fixed","bounds_m":[-0.029,-0.001,-0.001,0.001,0.000125,0.000125]},{"id":"right-pec-arm","kind":"sheet","role":"fixed","bounds_m":[0.001,0.029,-0.001,0.001,0.000125,0.000125]}],"initial_conductor_ids":[],
    "ports":[{"id":"distributed-feed","type":"lumped","reference_ohm":50,"positive_conductor_ids":["left-pec-arm"],"negative_conductor_ids":["right-pec-arm"],"sheet_bounds_m":[-0.001,0.001,-0.001,0.001,0.000125,0.000125],"integration_line_m":[[-0.001,0,0.000125],[0.001,0,0.000125]],"deembed_m":0}],
    "excitations":[{"id":"incident-drive","kind":"lumped_voltage","port_id":"distributed-feed","amplitude_v":20,"phase_rad":0}],
    "frequencies_hz":[2400000000_u64],"targets":[{"id":"passivity-reference","start_hz":2400000000_u64,"stop_hz":2400000000_u64,"max_s11_db":0,"weight":1}],"mesh":mesh(),"boundary":{"type":"open","padding_m":0.01}});
    crate::model::validate_scene(&scene)?;
    Ok(scene)
}
