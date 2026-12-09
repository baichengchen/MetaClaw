use super::pulse::Band;
use crate::physical::{CpmlSettings, Material, PhysicalMesh, Solid, cpml_profiles};
use serde_json::Value;
use std::collections::BTreeSet;

#[derive(Clone, Debug)]
pub struct Analysis {
    pub f_min_hz: f64,
    pub f_max_hz: f64,
    pub max_modes: usize,
    pub source_sets: usize,
    pub probes: usize,
    pub seed: u64,
    pub steps: usize,
    pub rank_tolerance: f64,
    pub residual_tolerance: f64,
    pub capture_modes: bool,
}

pub struct Prepared {
    pub analysis: Analysis,
    pub mesh: PhysicalMesh,
    pub ca: Vec<f64>,
    pub cb: Vec<f64>,
    pub profiles: Vec<f64>,
    pub dt_s: f64,
    pub device: usize,
    pub device_memory_bytes: usize,
    pub materials: Vec<Material>,
    pub dielectrics: Vec<Solid>,
    pub layers: [[usize; 2]; 3],
}

fn object(v: &Value, required: &[&str], optional: &[&str]) -> Result<(), String> {
    let o = v.as_object().ok_or("Eigenmode input requires an object.")?;
    if required.iter().any(|k| !o.contains_key(*k))
        || o.keys()
            .any(|k| !required.contains(&k.as_str()) && !optional.contains(&k.as_str()))
    {
        return Err("Eigenmode input has an unknown or missing field.".into());
    }
    Ok(())
}
fn num(v: &Value) -> Result<f64, String> {
    v.as_f64()
        .filter(|x| x.is_finite())
        .ok_or("Eigenmode input requires a finite number.".into())
}
fn uint(v: &Value, lo: usize, hi: usize) -> Result<usize, String> {
    let n = v
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or("Eigenmode input requires an integer.".to_string())?;
    if n < lo || n > hi {
        return Err("Eigenmode integer lies outside its supported range.".into());
    }
    Ok(n)
}
fn number(v: &Value, key: &str, default: f64) -> Result<f64, String> {
    v.get(key).map_or(Ok(default), num)
}
fn integer(v: &Value, key: &str, default: usize, lo: usize, hi: usize) -> Result<usize, String> {
    v.get(key).map_or(Ok(default), |v| uint(v, lo, hi))
}
fn array<const N: usize>(v: &Value) -> Result<[f64; N], String> {
    let a = v
        .as_array()
        .filter(|a| a.len() == N)
        .ok_or("Eigenmode array has the wrong length.")?;
    a.iter()
        .map(num)
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| "Eigenmode array has the wrong length.".into())
}

/// Prepare the existing scene geometry without attaching or loading its ports.
/// Empty conductors and ports are supported for a closed PEC box.
pub fn prepare(v: &Value) -> Result<Prepared, String> {
    let scene = &v["scene"];
    let settings = &v["settings"];
    for (requested, refusal) in [
        (
            scene["excitation"]["type"] == "plane_wave",
            "Eigenmode analysis does not support plane-wave excitation.",
        ),
        (
            crate::wave_port::scene::WaveScenePlan::requested(scene),
            "Eigenmode analysis does not support wave ports.",
        ),
        (
            settings.get("multi_device").is_some(),
            "Eigenmode analysis does not support multi-GPU execution.",
        ),
        (
            v.get("frequency_sweep").is_some(),
            "Eigenmode analysis does not support fast sweeps.",
        ),
    ] {
        if requested {
            return Err(refusal.into());
        }
    }
    object(v, &["scene", "analysis"], &["schema", "settings"])?;
    if v.get("schema").is_some_and(|s| s != super::REQUEST_SCHEMA) {
        return Err("Unsupported eigenmode request schema.".into());
    }
    let a = &v["analysis"];
    object(
        a,
        &["type", "f_min_hz", "f_max_hz", "max_modes"],
        &[
            "source_sets",
            "probe_count",
            "seed",
            "steps",
            "rank_tolerance",
            "residual_tolerance",
            "capture_modes",
        ],
    )?;
    if a["type"] != "eigenmode" {
        return Err("Eigenmode analysis requires type eigenmode.".into());
    }
    let f_min_hz = num(&a["f_min_hz"])?;
    let f_max_hz = num(&a["f_max_hz"])?;
    if f_min_hz <= 0. || f_max_hz <= f_min_hz {
        return Err("Eigenmode frequency band must be positive and increasing.".into());
    }
    let mut analysis = Analysis {
        f_min_hz,
        f_max_hz,
        max_modes: uint(&a["max_modes"], 1, 32)?,
        source_sets: integer(a, "source_sets", 4, 1, 8)
            .map_err(|_| "Eigenmode source_sets must be 1 to 8 and probe_count 1 to 16.")?,
        probes: integer(a, "probe_count", 8, 1, 16)
            .map_err(|_| "Eigenmode source_sets must be 1 to 8 and probe_count 1 to 16.")?,
        seed: a.get("seed").map_or(Ok(42), |s| {
            s.as_u64()
                .ok_or("Eigenmode seed must be an unsigned integer.")
        })?,
        steps: integer(a, "steps", 0, 128, 1_000_000)?,
        rank_tolerance: number(a, "rank_tolerance", 1e-10)?,
        residual_tolerance: number(a, "residual_tolerance", 1e-6)?,
        capture_modes: a.get("capture_modes").map_or(Ok(true), |b| {
            b.as_bool()
                .ok_or("Eigenmode capture_modes must be boolean.")
        })?,
    };
    if !(1e-14..=1e-4).contains(&analysis.rank_tolerance) {
        return Err("Eigenmode rank tolerance is outside its supported range.".into());
    }
    if !(1e-12..=1e-2).contains(&analysis.residual_tolerance) {
        return Err("Eigenmode residual tolerance is outside its supported range.".into());
    }
    let empty = serde_json::json!({});
    let s = v.get("settings").unwrap_or(&empty);
    object(
        s,
        &[],
        &[
            "device",
            "precision",
            "dt_scale",
            "device_memory_bytes",
            "pml_profile",
        ],
    )?;
    if s.get("precision").is_some_and(|x| x != "float64") {
        return Err("Eigenmode analysis currently supports CUDA float64 only.".into());
    }
    let device = s.get("device").map_or(Ok(0), |x| uint(x, 0, 15))?;
    let cap = integer(
        s,
        "device_memory_bytes",
        8 * 1024 * 1024 * 1024,
        1024 * 1024 * 1024,
        usize::MAX,
    )?;
    object(
        scene,
        &[
            "schema",
            "mesh",
            "boundary",
            "materials",
            "dielectrics",
            "conductors",
        ],
        &[
            "id",
            "revision",
            "name",
            "units",
            "provenance",
            "initial_conductor_ids",
            "ports",
            "frequencies_hz",
            "targets",
        ],
    )?;
    if scene["schema"] != "metaclaw.antenna-scene/1" || scene.get("units").is_some_and(|u| u != "m")
    {
        return Err("Eigenmode analysis requires an antenna scene in metres.".into());
    }
    if scene
        .get("ports")
        .is_some_and(|p| !p.as_array().is_some_and(Vec::is_empty))
    {
        return Err("Eigenmode analysis requires an unloaded scene with no ports.".into());
    }
    if scene
        .get("initial_conductor_ids")
        .is_some_and(|p| !p.as_array().is_some_and(Vec::is_empty))
    {
        return Err(
            "Eigenmode conductors must be fixed; candidate selection is unsupported.".into(),
        );
    }
    object(&scene["mesh"], &["axes_m", "pml_cells"], &[])?;
    object(&scene["mesh"]["axes_m"], &["x", "y", "z"], &[])?;
    let mut axes: [Vec<f64>; 3] = Default::default();
    for (i, key) in ["x", "y", "z"].iter().enumerate() {
        let rows = scene["mesh"]["axes_m"][key]
            .as_array()
            .filter(|x| (3..=2049).contains(&x.len()))
            .ok_or("Eigenmode mesh needs 3 to 2049 nodes per axis.")?;
        axes[i] = rows.iter().map(num).collect::<Result<_, _>>()?;
        if axes[i].windows(2).any(|w| w[0] >= w[1]) {
            return Err("Eigenmode mesh axes must increase strictly.".into());
        }
    }
    let cells = axes
        .iter()
        .try_fold(1usize, |n, a| n.checked_mul(a.len() - 1))
        .ok_or("Eigenmode grid size overflows.")?;
    if cells > 8_000_000 || cells.checked_mul(600).is_none_or(|n| n > cap) {
        return Err("Eigenmode grid exceeds the declared memory budget.".into());
    }
    let pml = uint(&scene["mesh"]["pml_cells"], 0, 32)?;
    let boundary = &scene["boundary"];
    object(boundary, &["type"], &[])?;
    let layers = match boundary["type"].as_str() {
        Some("pec") if pml == 0 => [[0; 2]; 3],
        Some("cpml") if pml > 0 => [[pml; 2]; 3],
        _ => return Err(
            "Eigenmode boundary requires pec with zero PML cells or cpml with positive PML cells."
                .into(),
        ),
    };
    if axes.iter().any(|a| a.len() < 2 * pml + 3) {
        return Err("Eigenmode CPML leaves no interior cells.".into());
    }
    let mut materials = Vec::new();
    let mut names = BTreeSet::new();
    for m in scene["materials"]
        .as_array()
        .filter(|a| a.len() <= 64)
        .ok_or("Eigenmode materials require an array of at most 64 entries.")?
    {
        object(m, &["id", "epsilon_r", "mu_r", "loss"], &[])?;
        let id = m["id"]
            .as_str()
            .filter(|x| !x.is_empty())
            .ok_or("Eigenmode material needs an identifier.")?
            .to_string();
        if !names.insert(id.clone()) {
            return Err("Eigenmode material identifiers must be unique.".into());
        }
        let er = num(&m["epsilon_r"])?;
        let mr = num(&m["mu_r"])?;
        if er < 1. || mr < 1. || er > 1000. || mr > 1000. {
            return Err("Eigenmode scalar material constants must lie between 1 and 1000.".into());
        }
        object(&m["loss"], &["kind", "sigma_s_m"], &[])?;
        if m["loss"]["kind"] != "conductivity" {
            return Err("Eigenmode materials require frequency-independent conductivity; dispersive and loss-tangent materials are unsupported.".into());
        }
        let sigma = num(&m["loss"]["sigma_s_m"])?;
        if !(0. ..=1e8).contains(&sigma) {
            return Err("Eigenmode conductivity is outside its supported range.".into());
        }
        materials.push(Material {
            id,
            epsilon_r: [er; 3],
            mu_r: [mr; 3],
            sigma_s_m: sigma,
        });
    }
    let mut dielectrics = Vec::<Solid>::new();
    let mut bounds_all = Vec::new();
    for b in scene["dielectrics"]
        .as_array()
        .filter(|a| a.len() <= 4096)
        .ok_or("Eigenmode dielectrics require a bounded array.")?
    {
        object(b, &["id", "material_id", "bounds_m"], &[])?;
        let bb = array::<6>(&b["bounds_m"])?;
        let mat = materials
            .iter()
            .position(|m| Some(m.id.as_str()) == b["material_id"].as_str())
            .ok_or("Eigenmode dielectric references an unknown material.")?;
        if (0..3).any(|i| bb[2 * i] >= bb[2 * i + 1])
            || dielectrics.iter().any(|d| {
                (0..3).all(|i| bb[2 * i] < d.bounds[2 * i + 1] && d.bounds[2 * i] < bb[2 * i + 1])
            })
        {
            return Err("Eigenmode dielectric volumes must be positive and nonoverlapping.".into());
        }
        let id = b["id"]
            .as_str()
            .ok_or("Eigenmode dielectric needs an identifier.")?
            .to_string();
        dielectrics.push(Solid {
            id,
            material: mat,
            bounds: bb,
        });
        bounds_all.push(bb);
    }
    let mut mesh = PhysicalMesh::compile(axes, &materials, &dielectrics, &[])
        .map_err(|e| format!("Eigenmode mesh preparation failed: {e:?}."))?;
    for m in scene["conductors"]
        .as_array()
        .filter(|a| a.len() <= 4096)
        .ok_or("Eigenmode conductors require a bounded array.")?
    {
        object(m, &["id", "kind", "role", "bounds_m"], &[])?;
        if m["role"] != "fixed" || !matches!(m["kind"].as_str(), Some("sheet" | "solid")) {
            return Err("Eigenmode supports fixed PEC sheets or solids only.".into());
        }
        let bb = array::<6>(&m["bounds_m"])?;
        let zeros = (0..3).filter(|&i| bb[2 * i] == bb[2 * i + 1]).count();
        if (0..3).any(|i| bb[2 * i] > bb[2 * i + 1]) || zeros != usize::from(m["kind"] == "sheet") {
            return Err("Eigenmode PEC bounds do not match the conductor kind.".into());
        }
        for index in crate::scene::eigenmode::pec_indices(&mesh.axes, bb)? {
            mesh.pec[index] = 1;
        }
        bounds_all.push(bb);
    }
    for b in bounds_all {
        if (0..3).any(|i| {
            b[2 * i] < mesh.axes[i][pml]
                || b[2 * i + 1] > mesh.axes[i][mesh.axes[i].len() - 1 - pml]
        }) {
            return Err("Eigenmode geometry must stay outside the CPML cells.".into());
        }
    }
    let scale = number(s, "dt_scale", 0.8)?;
    if !(0. ..1.).contains(&scale) || scale == 0. {
        return Err("Eigenmode dt_scale must lie strictly between zero and one.".into());
    }
    let dt_s = scale * mesh.cfl_limit();
    if f_max_hz >= 0.25 / dt_s {
        return Err("Eigenmode band must lie below one quarter of the Yee sample rate.".into());
    }
    let guard = Band::guard(f_min_hz, f_max_hz);
    let free = guard.pulse().first_free(dt_s);
    let needed = 256.max((16. / (guard.width() * dt_s)).ceil() as usize);
    if analysis.steps == 0 {
        let default = (64. / (guard.width() * dt_s)).max(24. / (guard.low * dt_s));
        analysis.steps = free.saturating_add(default.ceil() as usize);
    }
    if analysis.steps.saturating_sub(free) < needed {
        return Err(format!(
            "Eigenmode steps leave fewer source-free samples than this band needs ({needed} required)."
        ));
    }
    if analysis.steps > 1_000_000 {
        return Err("Eigenmode integer lies outside its supported range.".into());
    }
    if analysis.capture_modes
        && pml > 0
        && (mesh.axes.iter().any(|axis| axis.len() <= 2 * (pml + 2) + 1)
            || dielectrics.iter().any(|body| {
                (0..3).any(|a| {
                    body.bounds[2 * a] < mesh.axes[a][pml + 2]
                        || body.bounds[2 * a + 1] > mesh.axes[a][mesh.axes[a].len() - pml - 3]
                })
            }))
    {
        return Err("Eigenmode energy capture requires two free interior cells between the device and CPML.".into());
    }
    let cpml = if let Some(p) = s.get("pml_profile") {
        object(
            p,
            &["reflection", "grading_order", "kappa_max", "alpha_max"],
            &[],
        )?;
        if num(&p["alpha_max"])? != 0. {
            return Err("Eigenmode CPML currently requires zero alpha.".into());
        }
        CpmlSettings {
            reflection: num(&p["reflection"])?,
            grading_order: num(&p["grading_order"])?,
            kappa: num(&p["kappa_max"])?,
            alpha_rate: 0.,
        }
    } else {
        CpmlSettings {
            reflection: 1e-8,
            grading_order: 3.,
            kappa: 1.,
            alpha_rate: 0.,
        }
    };
    let profiles = cpml_profiles(&mesh, dt_s, layers, cpml)
        .map_err(|e| format!("Eigenmode CPML preparation failed: {e:?}."))?;
    let ca = mesh
        .loss
        .iter()
        .map(|l| (1. - 0.5 * dt_s * l) / (1. + 0.5 * dt_s * l))
        .collect();
    let cb = mesh
        .loss
        .iter()
        .map(|l| dt_s / (1. + 0.5 * dt_s * l))
        .collect();
    Ok(Prepared {
        analysis,
        mesh,
        ca,
        cb,
        profiles,
        dt_s,
        device,
        device_memory_bytes: cap,
        materials,
        dielectrics,
        layers,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cavity() -> Value {
        serde_json::json!({"analysis":{"type":"eigenmode","f_min_hz":1e9,"f_max_hz":10e9,"max_modes":8},"scene":{"schema":"metaclaw.antenna-scene/1","mesh":{"axes_m":{"x":[0.,0.01,0.02],"y":[0.,0.01,0.02],"z":[0.,0.01,0.02]},"pml_cells":0},"boundary":{"type":"pec"},"materials":[],"dielectrics":[],"conductors":[]}})
    }
    #[test]
    fn empty_pec_cavity_prepares_without_a_port() {
        assert!(prepare(&cavity()).is_ok());
    }
    #[test]
    fn unsupported_settings_are_not_silently_dropped() {
        let mut v = cavity();
        v["settings"] = serde_json::json!({"precision":"float32"});
        assert!(prepare(&v).unwrap_err_message().contains("float64"));
    }
    #[test]
    fn driven_scene_features_are_refused_explicitly() {
        use serde_json::json;

        for (location, value, refusal) in [
            (
                "/scene/excitation",
                json!({"type":"plane_wave"}),
                "Eigenmode analysis does not support plane-wave excitation.",
            ),
            (
                "/scene/ports",
                json!([{"type":"wave"}]),
                "Eigenmode analysis does not support wave ports.",
            ),
            (
                "/settings",
                json!({"multi_device":{"schema":"metaclaw.harp-multi-device/1","devices":[0,1]}}),
                "Eigenmode analysis does not support multi-GPU execution.",
            ),
            (
                "/frequency_sweep",
                json!({"schema":crate::frequency_sweep::request::SCHEMA}),
                "Eigenmode analysis does not support fast sweeps.",
            ),
        ] {
            let mut input = cavity();
            let (parent, key) = location.rsplit_once('/').unwrap();
            input.pointer_mut(parent).unwrap()[key] = value;
            assert_eq!(prepare(&input).unwrap_err_message(), refusal);
        }
    }
    #[test]
    fn sample_and_schema_refusals_are_explicit() {
        for (field, value, message) in [
            (
                "probe_count",
                serde_json::json!(17),
                "Eigenmode source_sets must be 1 to 8 and probe_count 1 to 16.",
            ),
            (
                "source_sets",
                serde_json::json!(9),
                "Eigenmode source_sets must be 1 to 8 and probe_count 1 to 16.",
            ),
            (
                "residual_tolerance",
                serde_json::json!(1e-13),
                "Eigenmode residual tolerance is outside its supported range.",
            ),
            (
                "f_max_hz",
                serde_json::json!(50e9),
                "Eigenmode band must lie below one quarter of the Yee sample rate.",
            ),
            (
                "capture_planes",
                serde_json::json!([]),
                "Eigenmode input has an unknown or missing field.",
            ),
        ] {
            let mut input = cavity();
            input["analysis"][field] = value;
            assert_eq!(prepare(&input).unwrap_err_message(), message);
        }
        let mut input = cavity();
        input["analysis"]["steps"] = serde_json::json!(128);
        let good = prepare(&cavity()).unwrap();
        let width = Band::guard(1e9, 10e9).width();
        let needed = 256.max((16. / (width * good.dt_s)).ceil() as usize);
        assert_eq!(
            prepare(&input).unwrap_err_message(),
            format!(
                "Eigenmode steps leave fewer source-free samples than this band needs ({needed} required)."
            )
        );
        input["analysis"].as_object_mut().unwrap().remove("steps");
        input["analysis"]["source_sets"] = serde_json::json!(8);
        assert_eq!(
            super::super::solve::supports(&prepare(&input).unwrap())
                .err()
                .unwrap(),
            "Eigenmode mesh has too few free interior edges for distinct sources and probes."
        );
    }
    trait ErrorMessage<T> {
        fn unwrap_err_message(self) -> String;
    }
    impl<T> ErrorMessage<T> for Result<T, String> {
        fn unwrap_err_message(self) -> String {
            match self {
                Err(e) => e,
                Ok(_) => panic!("expected refusal"),
            }
        }
    }
}
