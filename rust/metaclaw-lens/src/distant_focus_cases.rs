//! Original finite-focus configuration ledger. Electronic changes preserve the
//! realized lens; controls and seeded perturbations are explicit case inputs.
use crate::{distant_model::Screen, distant_result::*, planar_contract};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::f64::consts::PI;

pub struct Case {
    pub id: String,
    pub label: String,
    pub aperture: Value,
    pub weights: Vec<C>,
    pub lens: Value,
    pub frequency: f64,
    pub target: [f64; 3],
    pub ideal: bool,
    pub bare: bool,
    pub physical_unchanged: bool,
    pub metadata: Value,
}
impl Case {
    fn base(spec: &Value, lens: &Value, weights: &[C], id: &str, label: &str) -> Result<Self> {
        Ok(Self {
            id: id.into(),
            label: label.into(),
            aperture: spec["tx"].clone(),
            weights: weights.to_vec(),
            lens: lens.clone(),
            frequency: number(&spec["reference_frequency_Hz"])?,
            target: vector(&spec["distant_focus"]["requested_target_m"])?,
            ideal: false,
            bare: false,
            physical_unchanged: true,
            metadata: json!({}),
        })
    }
}

/// No fields, RNG draw or synthesis occurs in this admission check.
pub fn estimate(input: &Value) -> Result<Value> {
    let scene = planar_contract::validate_scene(input)?;
    let settings = &scene["distant_focus"];
    let operation = settings["operation"].as_str().unwrap_or("");
    require(
        matches!(operation, "qualification" | "observe" | "array_control"),
        "Unsupported finite-focus operation",
    )?;
    require(
        scene["lenses"].as_array().is_some_and(|v| v.len() == 1)
            && scene["beams"].as_array().is_some_and(|v| v.len() == 1)
            && scene["frequencies_Hz"]
                .as_array()
                .is_some_and(|v| v.len() == 1),
        "Finite-focus requires one lens, beam and nominal frequency",
    )?;
    let lens = &scene["lenses"][0];
    require(
        lens["shape"] == "rectangle" && vector::<3>(&lens["transform"]["rotation_deg"])? == [0.; 3],
        "Finite-focus requires unrotated rectangular screen",
    )?;
    let cells = crate::distant_model::surface(lens)?.cells;
    require(
        cells[0] == cells[1],
        "Finite-focus synthesis requires square fabrication grid",
    )?;
    let aligned = |n: usize| cells[0] * n.div_ceil(cells[0]).max(1).next_power_of_two();
    let count = aligned(number(&settings["surface_samples"])? as usize);
    let mut refined = aligned(number(&settings["reference_surface_samples"])? as usize);
    if refined <= count {
        refined = count * 2;
    }
    require(
        (16..=640).contains(&count) && refined <= 640,
        "Cell-aligned quadrature must cover verification probes and fit640sample bound",
    )?;
    let cases = if operation == "qualification" {
        22 + settings["robustness_cases"].as_u64().unwrap_or(0)
    } else {
        1
    };
    require(
        cases
            <= scene["optimization"]["max_evaluations"]
                .as_u64()
                .unwrap_or(0),
        "Finite-focus configurations exceed declared budget",
    )?;
    require(
        operation == "qualification" || !scene["initial_candidate"].is_null(),
        "Observation/electronic control requires an adopted physical candidate",
    )?;
    let step = number(&settings["xy_step_m"])? / if operation == "qualification" { 2. } else { 1. };
    let extent = number(&settings["xy_extent_m"])?;
    require(
        ((2. * extent / step).ceil() + 1.).powi(2) <= 100000.,
        "Observation refinement exceeds100000sample plane",
    )?;
    let bytes = 3 * refined * refined * 160 + (96 << 20);
    require(
        bytes as f64 <= number(&scene["optimization"]["max_memory_mb"])? * 1048576.,
        "Finite-focus workspace exceeds declared memory",
    )?;
    Ok(
        json!({"surface_samples":count,"reference_surface_samples":refined,"fresh_configurations":cases,"workspace_bytes":bytes,"memory_is_estimate":true}),
    )
}

/// `normals(seed,count)` must produce NumPy1.26.4 default_rng standard normals.
/// One combined draw preserves sequential phase/amplitude generator state.
pub fn build(
    spec: &Value,
    lens: &Value,
    base_weights: &[C],
    nominal: &Screen,
    arrays: &mut Arrays,
    normals: &mut dyn FnMut(u64, usize) -> Vec<f64>,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<Case>> {
    let settings = &spec["distant_focus"];
    let weights = base_weights;
    let amplitude = weights.iter().map(|v| v.norm()).collect::<Vec<_>>();
    let target = vector::<3>(&settings["requested_target_m"])?;
    let seed = settings["seed"].as_u64().ok_or_else(|| {
        metaclaw_contracts::ApiError::invalid("Integer perturbation seed required")
    })?;
    let mut cases = Vec::new();
    let base = |id: &str, label: &str| Case::base(spec, lens, weights, id, label);
    if settings["operation"] == "qualification" {
        let mut c = base("bare_same_drive", "No lens, identical tapered drive")?;
        c.bare = true;
        cases.push(c);
        let bare = Screen::new(
            &spec["tx"],
            weights,
            lens,
            nominal.frequency,
            nominal.count,
            None,
            true,
            number(&spec["optimization"]["max_memory_mb"])? as usize * 1048576,
            check,
        )?;
        let mut c = base(
            "bare_target_matched",
            "No lens, independently target-matched phases",
        )?;
        c.bare = true;
        c.weights = bare.matched_weights(&amplitude, target, check)?.0;
        cases.push(c);
        drop(bare);
        let mut c = base("uniform_material", "Uniform material control")?;
        let h = number(&lens["min_thickness_m"])?;
        c.lens["thickness_m"] = json!(vec![h; lens["thickness_m"].as_array().unwrap().len()]);
        c.physical_unchanged = false;
        c.metadata = json!({"uniform_thickness_m":h});
        cases.push(c);
        let mut c = base("ideal_phase", "Frozen ideal thin-screen reference")?;
        c.ideal = true;
        cases.push(c);
        cases.push(base("realized_lens", "Realized quantized dielectric lens")?);
        let mut c = base(
            "uniform_excitation",
            "Uniform array amplitudes, fixed physical lens",
        )?;
        c.weights = vec![C::new(1. / (weights.len() as f64).sqrt(), 0.); weights.len()];
        cases.push(c);
        let samples = normals(seed, weights.len());
        require(
            samples.len() == weights.len() && samples.iter().all(|v| v.is_finite()),
            "RNG sample shape or finite values differ",
        )?;
        let perturb = samples
            .iter()
            .map(|v| v * (90f64).to_radians())
            .collect::<Vec<_>>();
        let mut c = base(
            "phase_perturbation",
            "Controlled90-degree RMS phase perturbation",
        )?;
        c.label = "Controlled 90-degree RMS phase perturbation".into();
        c.weights = weights
            .iter()
            .zip(&perturb)
            .map(|(w, e)| *w * C::from_polar(1., *e))
            .collect();
        c.metadata = json!({"phase_errors_rad":perturb,"distribution":"Independent normal, requested sigma90degrees"});
        cases.push(c);
        let (matched, transfer) = nominal.matched_weights(&amplitude, target, check)?;
        arrays.complex("nominal_port_transfer", transfer)?;
        let mut c = base(
            "matched_lens",
            "Phase-only target matching through the fixed lens",
        )?;
        c.weights = matched;
        c.metadata = json!({"matching":"Actual lens-inclusive co-polar transfer including bypass"});
        cases.push(c);
        for (i, point) in [
            [0.05, 0., 3.],
            [-0.05, 0., 3.],
            [0., 0., 2.5],
            [0., 0., 3.5],
        ]
        .into_iter()
        .enumerate()
        {
            let mut c = base(
                &format!("electronic_target_{i}"),
                &format!("Fixed-lens electronic target {}", i + 1),
            )?;
            c.weights = nominal.matched_weights(&amplitude, point, check)?.0;
            c.target = point;
            c.metadata = json!({"lens_geometry_frozen":true});
            cases.push(c);
        }
        for f in [62.5e9, 63.5e9] {
            let mut c = base(
                &format!("frequency_{}", f as u64),
                &format!("Fixed physical lens and fixed phases at {} GHz", f / 1e9),
            )?;
            c.frequency = f;
            c.metadata = json!({"phase_rule":"Fixed explicit reference phasors; no per-frequency resynthesis","robustness":true});
            cases.push(c);
        }
        let mut c = base(
            "phase_quantization_6bit",
            "Six-bit array phase quantization",
        )?;
        let q = 2. * PI / 64.;
        c.weights = weights
            .iter()
            .map(|w| C::from_polar(w.norm(), (w.arg() / q).round_ties_even() * q))
            .collect();
        c.metadata = json!({"robustness":true});
        cases.push(c);
        let mut c = base(
            "configured_cosine",
            "Configured cosine/transverse-polarization source",
        )?;
        c.aperture["element_model"] = json!("cosine");
        cases.push(c);
        let receive = crate::distant_result::weights(spec, true)?;
        let mut c = base(
            "reciprocal_receive",
            "Sequential reciprocal receive sensitivity",
        )?;
        c.aperture = spec["rx"].clone();
        c.weights = receive.clone();
        c.metadata = json!({"path":"receive; no simultaneous transmission"});
        cases.push(c);
        let mut c = base(
            "bistatic_receive",
            "Sequential bistatic receive array,80mm lateral offset",
        )?;
        c.label = "Sequential bistatic receive array, 80 mm lateral offset".into();
        c.aperture = spec["rx"].clone();
        c.aperture["transform"]["position_m"][0] =
            json!(number(&c.aperture["transform"]["position_m"][0])? + 0.08);
        c.weights = receive;
        c.metadata = json!({"path":"receive; no direct link or calibrated radar claim"});
        cases.push(c);
        for (axis, shift, tag) in [
            (2, -0.005, "z_minus_5mm"),
            (2, 0.005, "z_plus_5mm"),
            (0, -0.002, "x_minus_2mm"),
            (0, 0.002, "x_plus_2mm"),
        ] {
            let mut c = base(
                &format!("lens_displacement_{tag}"),
                "Physical lens displacement",
            )?;
            c.lens["transform"]["position_m"][axis] =
                json!(number(&lens["transform"]["position_m"][axis])? + shift);
            c.physical_unchanged = false;
            c.metadata = json!({"displacement_axis":axis,"displacement_m":shift,"robustness":true});
            cases.push(c);
        }
        for i in 0..settings["robustness_cases"].as_u64().unwrap_or(0) {
            let seed = seed.checked_add(i + 1).ok_or_else(|| {
                metaclaw_contracts::ApiError::invalid("Perturbation seed overflow")
            })?;
            let samples = normals(seed, 2 * weights.len());
            require(
                samples.len() == 2 * weights.len() && samples.iter().all(|v| v.is_finite()),
                "RNG sample shape differs",
            )?;
            let phase = samples[..weights.len()]
                .iter()
                .map(|v| v * (5f64).to_radians())
                .collect::<Vec<_>>();
            let db = samples[weights.len()..]
                .iter()
                .map(|v| v * 0.5)
                .collect::<Vec<_>>();
            let mut varied = weights
                .iter()
                .zip(&phase)
                .zip(&db)
                .map(|((w, p), db)| *w * C::from_polar(1., *p) * 10f64.powf(*db / 20.))
                .collect::<Vec<_>>();
            let n = varied.iter().map(C::norm_sqr).sum::<f64>().sqrt();
            for w in &mut varied {
                *w /= n;
            }
            let mut c = base(
                &format!("perturbation_{i}"),
                &format!("Seeded combined phase/amplitude perturbation {}", i + 1),
            )?;
            c.weights = varied;
            c.metadata = json!({"robustness":true,"seed":seed,"phase_errors_rad":phase,"amplitude_errors_dB":db,"distribution":"Independent normal phase sigma5degrees and amplitude sigma0.5dB, then fixed total drive normalization; no recalibration"});
            cases.push(c);
        }
    } else {
        require(
            !spec["initial_candidate"].is_null(),
            "Observation requires adopted physical candidate",
        )?;
        let control = settings["array_control"].as_str().unwrap_or("");
        let mut c = base(
            "realized_lens",
            "Retained physical lens with current electronic state",
        )?;
        match control {
            "matched_target" => c.weights = nominal.matched_weights(&amplitude, target, check)?.0,
            "uniform" => {
                c.weights = vec![C::new(1. / (weights.len() as f64).sqrt(), 0.); weights.len()]
            }
            "phase_perturbation" => {
                let p = normals(seed, weights.len());
                require(
                    p.len() == weights.len() && p.iter().all(|v| v.is_finite()),
                    "RNG sample shape or finite values differ",
                )?;
                c.weights = weights
                    .iter()
                    .zip(p)
                    .map(|(w, p)| *w * C::from_polar(1., p * (90f64).to_radians()))
                    .collect();
            }
            "reset" => {}
            _ => {
                return Err(metaclaw_contracts::ApiError::invalid(
                    "Unsupported electronic control",
                ));
            }
        }
        c.metadata = json!({"electronic_control":control,"control_reference":"Deterministic transform of declared base excitation, seed and requested target. Reset restores that base; observation edits retain this transform."});
        cases.push(c);
    }
    require(
        cases.len()
            <= spec["optimization"]["max_evaluations"]
                .as_u64()
                .unwrap_or(0) as usize,
        "Case count exceeds budget",
    )?;
    Ok(cases)
}
