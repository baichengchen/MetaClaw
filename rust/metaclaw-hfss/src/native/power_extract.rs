//! Canonical retained-project power extraction. The saved native project is the
//! authority; this path never claims original SimIR lowering or complete E/H.
use super::{power_bundle, retained::Inspection};
use serde_json::{Value, json};
use std::collections::BTreeSet;

pub fn files(request: &power_bundle::Request) -> Result<Vec<(String, String)>, String> {
    let selected = request.selected()?;
    let count = 1 + selected.len() * (request.copper.len() + request.dielectrics.len() + 13);
    if count > 128 {
        return Err("Canonical power extraction exceeds its declared 128-file IPC envelope; no frequency subset is selected automatically".into());
    }
    let mut result = vec![(
        super::extract::POWER_ROLE.into(),
        "FINITE_POWER.json".into(),
    )];
    for (index, frequency) in selected {
        for copper in [true, false] {
            for filename in request.losses(copper, index, frequency).filenames {
                result.push((format!("native_power_{filename}"), filename));
            }
        }
        result.push((
            format!("native_region_diagnostic_{index}"),
            format!("{index:03}-radiated_power_w-000.fld"),
        ));
        for axis in 0..3 {
            for side in 0..2 {
                for suffix in ["cartesian", "native-normal"] {
                    let filename = format!("{index:03}-MC_OuterFlux_{axis}_{side}-{suffix}.fld");
                    result.push((format!("native_power_{filename}"), filename));
                }
            }
        }
    }
    Ok(result)
}

/// Require every physical solid to have exactly one explicit power owner.
/// The remaining sheets can only be nonmaterial source geometry. Boundary
/// types that could add unlisted PEC/impedance/periodic conductors refuse.
pub fn verify_model(request: &power_bundle::Request, readback: &Value) -> Result<(), String> {
    request.selected()?;
    if readback["units"] != "mm" || readback["detailed_readback"].is_null() {
        return Err(
            "Finite power requires native mm geometry and detailed settings readback".into(),
        );
    }
    let expected = request
        .copper
        .iter()
        .chain(&request.dielectrics)
        .chain(std::iter::once(&request.exterior))
        .map(|o| o.object.as_str())
        .collect::<BTreeSet<_>>();
    let mut seen = BTreeSet::new();
    let mut all = BTreeSet::new();
    for object in readback["objects"]
        .as_array()
        .ok_or("Native object roster absent")?
    {
        let name = object["name"].as_str().ok_or("Native object name absent")?;
        if !all.insert(name) {
            return Err("Duplicate native physical object".into());
        }
        match object["group"].as_str() {
            Some("Solids") => {
                seen.insert(name);
            }
            Some("Sheets")
                if object["material"].is_null()
                    || object["material"]
                        .as_str()
                        .is_some_and(|s| s.trim_matches('"') == "vacuum") => {}
            _ => {
                return Err(
                    "Unaccounted material sheet or unsupported object group in finite-power scope"
                        .into(),
                );
            }
        }
    }
    if seen != expected {
        return Err("Finite power owner roster does not cover exactly every native solid".into());
    }
    let boundaries = readback["boundaries"]
        .as_array()
        .ok_or("Native boundary roster absent")?;
    if boundaries.len() != 2 {
        return Err(
            "Finite power requires exactly one native lumped port and one radiation boundary"
                .into(),
        );
    }
    if boundaries[1] != "Radiation"
        || !boundaries[0].as_str().is_some_and(super::name)
        || readback["excitations"]
            != json!([
                format!("{}:1", request.network.port_names[0]),
                "Lumped Port"
            ])
    {
        return Err("Finite native port/radiation coverage incomplete".into());
    }
    Ok(())
}

pub fn admit(input: &Inspection, native: &Value) -> Result<Value, String> {
    input.validate()?;
    let request = input
        .power_outputs
        .as_ref()
        .ok_or("No finite-material power request")?;
    let readback = &native["readback"];
    if readback["saved_finite_power_extracted"] != true
        || readback["copy_project"] != json!(input.copy_path())
    {
        return Err("Owned finite-power extraction evidence absent".into());
    }
    let copy = super::retained::read(&input.copy_path())?;
    if !input.source_unchanged(&copy)? {
        return Err("Retained project source/copy changed after extraction".into());
    }
    verify_model(request, readback)?;
    let mut network = input.clone();
    network.power_outputs = None;
    network.network_outputs = Some(request.network.clone());
    let network_admission = super::network_export::admit(&network, native)?;
    let result = &readback["power_outputs"];
    power_bundle::verify_saved(
        &input.run_root,
        &input.run_root.join("finite-power"),
        request,
        result,
    )?;
    Ok(
        json!({"schema":"metaclaw.hfss.selected-finite-power-admission/1","output_scope":"network_and_finite_material_power","request":request,"network":network_admission["network"],"power":result["power"],"native_power_extracted":true,"complete_physical_outputs":false,"complex_fields":false,"far_field_patterns":false,"source_authority":"unchanged_retained_native_project","simir_physics_alignment_qualified":false,"fresh_solve":false,"independent_reference_qualification":false}),
    )
}
