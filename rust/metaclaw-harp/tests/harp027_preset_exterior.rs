//! HARP-027 Option A (owner decision 2026-11-29): the Metamaterial preset
//! exterior stays as built and its inadmissible verdict is a warning only; the
//! Flexible flat printed preset uses seven boundary cells, which admits.
use metaclaw_harp::cpml_admission::{
    AdmissionMode, AdmittedCpml, CpmlCase, admitted_scene_cpml_settings,
};
use metaclaw_harp::metamaterial::scene as metamaterial;
use serde_json::{Value, json};

const FACES: [&str; 6] = ["x_low", "x_high", "y_low", "y_high", "z_low", "z_high"];

fn axes(scene: &Value) -> [Vec<f64>; 3] {
    ["x", "y", "z"].map(|name| {
        scene["mesh"]["axes_m"][name]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect()
    })
}

/// The scene route's own call: the product default profile, plus an optional
/// admission policy.
fn admit(scene: &Value, policy: Option<Value>) -> AdmittedCpml {
    let mut boundary = json!({"pml_profile":
        {"grading_order":3.,"kappa_max":1.,"alpha_max":0.,"reflection":1e-6}});
    if let Some(policy) = policy {
        boundary["cpml_admission"] = policy;
    }
    admitted_scene_cpml_settings(
        &CpmlCase {
            scene,
            numerical_boundary: Some(&boundary),
            harp_cpml: None,
            auxiliary_cpml_axes: None,
        },
        &axes(scene),
    )
    .unwrap()
}

/// `rust/metaclaw-studio/src/flexible/scene.rs` (and its TypeScript and Python
/// mirrors): 2 mm base grid with the physical landmarks, 64 x 32 x 32 cells.
fn flexible_scene(pml_cells: usize) -> Value {
    fn axis(extent: i64, extra_um: &[i64]) -> Vec<f64> {
        let mut points: Vec<i64> = (0..=extent)
            .map(|i| (-extent + 2 * i) * 1000)
            .chain(extra_um.iter().copied())
            .collect();
        points.sort();
        points.dedup();
        points.into_iter().map(|um| um as f64 / 1e6).collect()
    }
    let (x, y, z) = (
        axis(60, &[-32000, -29000, -1000, 1000, 29000, 32000]),
        axis(30, &[-6000, -1000, 1000, 6000]),
        axis(30, &[-125, 125]),
    );
    assert_eq!([x.len() - 1, y.len() - 1, z.len() - 1], [64, 32, 32]);
    json!({"schema":"metaclaw.antenna-scene/1","id":"flexible-printed-flat-harp-15","revision":1,
        "name":"Flexible Antenna · flat printed laminate · HARP","units":"m","provenance":{},
        "materials":[{"id":"laminate","epsilon_r":2.2,"mu_r":1,"loss":{"kind":"conductivity","sigma_s_m":0}}],
        "dielectrics":[{"id":"finite-laminate","material_id":"laminate","bounds_m":[-0.032,0.032,-0.006,0.006,-0.000125,0.000125]}],
        "conductors":[
            {"id":"left-pec-arm","kind":"sheet","role":"fixed","bounds_m":[-0.029,-0.001,-0.001,0.001,0.000125,0.000125]},
            {"id":"right-pec-arm","kind":"sheet","role":"fixed","bounds_m":[0.001,0.029,-0.001,0.001,0.000125,0.000125]}],
        "initial_conductor_ids":[],
        "ports":[{"id":"distributed-feed","type":"lumped","reference_ohm":50,
            "positive_conductor_ids":["left-pec-arm"],"negative_conductor_ids":["right-pec-arm"],
            "sheet_bounds_m":[-0.001,0.001,-0.001,0.001,0.000125,0.000125],
            "integration_line_m":[[-0.001,0,0.000125],[0.001,0,0.000125]],"deembed_m":0}],
        "excitations":[{"id":"incident-drive","kind":"lumped_voltage","port_id":"distributed-feed","amplitude_v":20,"phase_rad":0}],
        "frequencies_hz":[2400000000_u64],
        "targets":[{"id":"passivity-reference","start_hz":2400000000_u64,"stop_hz":2400000000_u64,"max_s11_db":0,"weight":1}],
        "mesh":{"axes_m":{"x":x,"y":y,"z":z},"pml_cells":pml_cells},
        "boundary":{"type":"open","padding_m":0.01}})
}

#[test]
fn metamaterial_exterior_is_unchanged_and_warns_without_refusing() {
    assert_eq!(metamaterial::PML_CELLS, 6);
    for level in [0, 2] {
        let scene =
            metamaterial::build_scene(&json!({"kind":"conductivity_anchor","anchor_hz":2.45e9}), &[], level, 0, 0, None)
                .unwrap();
        assert_eq!(scene["mesh"]["pml_cells"], 6, "level {level}");
        assert_eq!(scene["frequencies_hz"][0], 1_000_000_000_u64);
        let admitted = admit(&scene, None);
        // Report mode is the default: the verdict is recorded, nothing refuses.
        assert_eq!(admitted.mode, AdmissionMode::Report);
        assert!(!admitted.admission.admitted);
        admitted.require_admitted().unwrap();
        assert_eq!(admitted.layers, [[6, 6]; 3]);
        let report = &admitted.effective["exterior_admission"];
        assert_eq!(report["mode"], "report");
        assert_eq!(report["admitted"], false);
        // 12 mm of boundary layer against 29.98 mm required at the 1 GHz sweep floor.
        for face in FACES {
            assert!(
                admitted
                    .admission
                    .reasons
                    .contains(&format!("insufficient_physical_thickness:{face}")),
                "level {level} {face}: {:?}",
                admitted.admission.reasons
            );
        }
        assert!(
            admitted
                .admission
                .reasons
                .iter()
                .all(|reason| reason.starts_with("insufficient_physical_thickness:")),
            "level {level}: {:?}",
            admitted.admission.reasons
        );
        let warning = admitted.warning().unwrap();
        assert!(warning.starts_with("HARP exterior warning: insufficient_physical_thickness:"));
        // The check is real: only an explicit `enforce` policy turns it into a refusal.
        let enforced = admit(&scene, Some(json!({"mode":"enforce"})));
        assert_eq!(enforced.warning(), None);
        assert!(
            enforced
                .require_admitted()
                .unwrap_err()
                .starts_with("HARP exterior refused: insufficient_physical_thickness:")
        );
        // Report and enforce execute the same profile and layers.
        assert_eq!(enforced.parameters.record, admitted.parameters.record);
        assert_eq!(enforced.layers, admitted.layers);
    }
}

#[test]
fn flexible_exterior_admits_with_seven_boundary_cells() {
    let admitted = admit(&flexible_scene(7), None);
    assert_eq!(admitted.layers, [[7, 7]; 3]);
    assert!(
        admitted.admission.admitted,
        "{:?}",
        admitted.admission.reasons
    );
    assert!(admitted.admission.reasons.is_empty());
    assert_eq!(admitted.warning(), None);
    assert_eq!(admitted.effective["exterior_admission"]["admitted"], true);
    // It also passes when the rule is enforced.
    admit(&flexible_scene(7), Some(json!({"mode":"enforce"})))
        .require_admitted()
        .unwrap();
}

#[test]
fn flexible_exterior_with_the_former_four_cells_was_inadmissible() {
    let former = admit(&flexible_scene(4), None);
    assert!(!former.admission.admitted);
    for face in FACES {
        // 8 mm of boundary layer against 12.49 mm required at 2.4 GHz, and
        // fewer than the six layers required next to metal.
        assert!(
            former
                .admission
                .reasons
                .contains(&format!("insufficient_physical_thickness:{face}")),
            "{face}: {:?}",
            former.admission.reasons
        );
    }
    assert!(former.warning().is_some());
    assert!(
        admit(&flexible_scene(4), Some(json!({"mode":"enforce"})))
            .require_admitted()
            .is_err()
    );
    // Six cells (12 mm) are still too thin; seven is the smallest admitted count.
    assert!(!admit(&flexible_scene(6), None).admission.admitted);
}
