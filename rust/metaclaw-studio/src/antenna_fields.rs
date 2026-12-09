//! Original point-observer and complex-field contracts. These checks admit
//! recorded samples; they do not establish accuracy or manufacture field values.
use crate::model::{Result, bounds, same_data};
use serde_json::{Value, json};
use std::collections::BTreeSet;
pub const COMPONENTS: [&str; 6] = ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"];
fn keys(v: &Value, expected: &[&str]) -> Result<()> {
    let m = v.as_object().ok_or("Field document must be a mapping")?;
    if m.len() != expected.len() || expected.iter().any(|k| !m.contains_key(*k)) {
        return Err("Field document keys differ from the original contract".into());
    }
    Ok(())
}
fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|f| f.is_finite())
        .ok_or("Finite field number required".into())
}
fn array<'a>(v: &'a Value, key: &str) -> Result<&'a Vec<Value>> {
    v[key]
        .as_array()
        .ok_or(format!("Field {key} array required"))
}
fn complex(v: &Value) -> Result<f64> {
    let a = v
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or("Complex field pair required")?;
    let n = number(&a[0])?.hypot(number(&a[1])?);
    if !n.is_finite() {
        return Err("Complex field magnitude is not representable".into());
    }
    Ok(n)
}
pub fn validate_observer(v: &Value, scene: &Value) -> Result<()> {
    keys(
        v,
        &[
            "schema",
            "points",
            "components",
            "frequencies_hz",
            "source_floor_abs_v_s",
            "source_floor_relative",
            "available_power_w",
            "max_accumulator_bytes",
        ],
    )?;
    if v["schema"] != "metaclaw.harp-field-observer/1" {
        return Err("Unsupported point-observer schema".into());
    }
    let points = array(v, "points")?;
    let components = array(v, "components")?;
    let fs = array(v, "frequencies_hz")?;
    if points.is_empty()
        || points.len() > 256
        || components.is_empty()
        || components.len() > 6
        || fs.is_empty()
        || points.len() * components.len() * fs.len() > 32768
    {
        return Err("Point observer exceeds 256 probes or 32768 complex samples".into());
    }
    let mut ids = BTreeSet::new();
    let pml = scene["mesh"]["pml_cells"]
        .as_u64()
        .ok_or("Mesh PML absent")? as usize;
    for p in points {
        keys(p, &["id", "position_m"])?;
        let id = p["id"].as_str().ok_or("Probe ID absent")?;
        if id.is_empty()
            || id.len() > 128
            || !id.as_bytes()[0].is_ascii_alphanumeric()
            || !id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"_.:-".contains(&c))
            || !ids.insert(id)
        {
            return Err("Probe IDs must be unique identifiers".into());
        }
        let position = array(p, "position_m")?;
        if position.len() != 3 {
            return Err("Probe needs three metre coordinates".into());
        }
        for (q, name) in ["x", "y", "z"].iter().enumerate() {
            let axis = array(&scene["mesh"]["axes_m"], name)?;
            let faces = scene["boundary"]["type"] == "faces";
            let lo = if !faces || scene["boundary"]["faces"][format!("{name}_low")] == "pml" {
                pml
            } else {
                0
            };
            let hi = if !faces || scene["boundary"]["faces"][format!("{name}_high")] == "pml" {
                pml
            } else {
                0
            };
            let pos = number(&position[q])?;
            if axis.len() <= lo + hi + 1
                || pos <= number(&axis[lo])?
                || pos >= number(&axis[axis.len() - hi - 1])?
            {
                return Err(format!(
                    "Probe {id} lies outside the PML-free mesh interior"
                ));
            }
        }
    }
    let mut seen = BTreeSet::new();
    for c in components {
        let c = c.as_str().ok_or("Field component absent")?;
        if !COMPONENTS.contains(&c) || !seen.insert(c) {
            return Err("Field components must be a unique subset of Ex Ey Ez Hx Hy Hz".into());
        }
    }
    let scene_fs = array(scene, "frequencies_hz")?;
    let mut previous = 0.;
    for f in fs {
        let n = number(f)?;
        if n <= previous || !scene_fs.iter().any(|x| same_data(x, f)) {
            return Err(
                "Observed frequencies must be an increasing subset of the full scene roster".into(),
            );
        }
        previous = n;
    }
    let relative = number(&v["source_floor_relative"])?;
    if number(&v["source_floor_abs_v_s"])? <= 0.
        || number(&v["available_power_w"])? <= 0.
        || !(0. < relative && relative < 1.)
    {
        return Err("Invalid observer power or source floors".into());
    }
    let bytes = v["max_accumulator_bytes"]
        .as_u64()
        .ok_or("Observer budget must be an integer")?;
    if bytes > 9_007_199_254_740_991
        || bytes < (points.len() * components.len() * fs.len() * 16) as u64
    {
        return Err("Observer budget is smaller than the complex output alone".into());
    }
    Ok(())
}
pub fn validate_observations(
    v: &Value,
    observer: &Value,
    scene: &Value,
    native_id: &str,
) -> Result<()> {
    keys(
        v,
        &[
            "schema",
            "observer",
            "values",
            "source_voltage_dft",
            "source_valid",
            "sample_count",
            "native_run_id",
            "metadata",
        ],
    )?;
    validate_observer(observer, scene)?;
    if v["schema"] != "metaclaw.antenna-field-observations/1"
        || !same_data(&v["observer"], observer)
        || native_id.is_empty()
        || v["native_run_id"] != native_id
        || !v["metadata"].is_object()
    {
        return Err(
            "Field observations lack the exact observer, native owner or sample count".into(),
        );
    }
    let n = array(observer, "frequencies_hz")?.len();
    validate_sample_count(v, observer, n)?;
    let rows = array(v, "values")?;
    if rows.len() != array(observer, "points")?.len() {
        return Err("Field probe row count differs".into());
    }
    for row in rows {
        let cs = row.as_array().ok_or("Component field rows required")?;
        if cs.len() != array(observer, "components")?.len() {
            return Err("Field component row count differs".into());
        }
        for c in cs {
            let fs = c.as_array().ok_or("Field frequency series required")?;
            if fs.len() != n {
                return Err("Field frequency count differs".into());
            }
            for f in fs {
                complex(f)?;
            }
        }
    }
    let source = array(v, "source_voltage_dft")?;
    let valid = array(v, "source_valid")?;
    if source.len() != n || valid.len() != n {
        return Err("Source spectrum count differs".into());
    }
    for (s, valid) in source.iter().zip(valid) {
        if valid != true || complex(s)? < number(&observer["source_floor_abs_v_s"])? {
            return Err(
                "Recorded source spectrum is invalid or below its declared floor; fields refused"
                    .into(),
            );
        }
    }
    Ok(())
}
/// A scalar count retains the original fixed-window contract. Independent
/// automatic material-frequency forwards may declare one count per observed
/// frequency, bound to explicit actual-trajectory coverage metadata.
fn validate_sample_count(v: &Value, observer: &Value, frequencies: usize) -> Result<()> {
    let valid = |v: &Value| v.as_u64().filter(|n| *n > 0 && *n <= 9_007_199_254_740_991);
    if valid(&v["sample_count"]).is_some() {
        return Ok(());
    }
    let counts = v["sample_count"]
        .as_array()
        .filter(|counts| counts.len() == frequencies && counts.iter().all(|v| valid(v).is_some()))
        .ok_or("Positive temporal sample counts required for every observed frequency")?;
    let minimum = counts
        .iter()
        .filter_map(valid)
        .min()
        .ok_or("Field sample count roster required")?;
    let maximum = counts
        .iter()
        .filter_map(valid)
        .max()
        .ok_or("Field sample count roster required")?;
    let coverage = &v["metadata"]["coverage"];
    if minimum == maximum
        || coverage["complete"] != true
        || !same_data(
            &coverage["expected_samples_per_observation"],
            &v["sample_count"],
        )
        || !same_data(&coverage["samples_per_frequency"], &v["sample_count"])
        || !same_data(&coverage["frequencies_hz"], &observer["frequencies_hz"])
        || coverage["observed_min"].as_u64() != Some(minimum)
        || coverage["observed_max"].as_u64() != Some(maximum)
        || coverage["scope"]
            != "actual completed trajectory per observed frequency; unexecuted allocation excluded"
    {
        return Err(
            "Per-frequency sample counts lack consistent actual-trajectory coverage".into(),
        );
    }
    Ok(())
}
pub fn validate_view(v: &Value, job: &Value) -> Result<()> {
    keys(
        v,
        &[
            "schema",
            "job_id",
            "scene_ref",
            "candidate",
            "settings",
            "observations",
            "fresh_solve_performed",
        ],
    )?;
    let candidate = job["candidates"]
        .as_array()
        .and_then(|cs| {
            cs.iter()
                .find(|c| c["candidate"]["id"] == job["best_candidate_id"])
        })
        .ok_or("Completed field candidate absent")?;
    if v["schema"] != "metaclaw.rust-scene-field-view/1"
        || job["status"] != "succeeded"
        || v["job_id"] != job["id"]
        || v["scene_ref"] != json!({"id":job["scene"]["id"],"revision":job["scene"]["revision"]})
        || !same_data(&v["candidate"], &candidate["candidate"])
        || !same_data(&v["settings"], &job["settings"])
        || v["fresh_solve_performed"] != false
        || (v["observations"]["sample_count"].is_array()
            && job["settings"].get("automatic_duration").is_none())
    {
        return Err("General field view is detached from the exact job/candidate/settings".into());
    }
    validate_observations(
        &v["observations"],
        &job["settings"]["field_observer"],
        &job["scene"],
        candidate["result"]["evidence"]["native_run_id"]
            .as_str()
            .ok_or("Native field owner absent")?,
    )
}
/// Output sampling alone: 49 physical points in the first supported air-cell plane,
/// all six vector components and the first/middle/last recorded RF frequencies.
pub fn demo_observer(scene: &Value) -> Result<Value> {
    let mut extent = [
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    for section in ["conductors", "dielectrics"] {
        for o in array(scene, section)? {
            let b = bounds(&o["bounds_m"], o["kind"] == "sheet")?;
            for q in 0..3 {
                extent[q * 2] = extent[q * 2].min(b[q * 2]);
                extent[q * 2 + 1] = extent[q * 2 + 1].max(b[q * 2 + 1]);
            }
        }
    }
    let z_nodes = array(&scene["mesh"]["axes_m"], "z")?;
    let pml = scene["mesh"]["pml_cells"]
        .as_u64()
        .ok_or("Mesh PML absent")? as usize;
    let interior_high = number(
        z_nodes
            .get(
                z_nodes
                    .len()
                    .checked_sub(pml + 1)
                    .ok_or("Mesh interior absent")?,
            )
            .ok_or("Mesh interior absent")?,
    )?;
    let mut air_plane = None;
    for i in 1..z_nodes.len().saturating_sub(2) {
        let previous = number(&z_nodes[i - 1])?;
        let lower = number(&z_nodes[i])?;
        let upper = number(&z_nodes[i + 1])?;
        let next = number(&z_nodes[i + 2])?;
        // Node-centred components include half of each neighboring cell; the
        // centred components include their full cell. Admit the entire z support.
        if (previous + lower) * 0.5 > extent[5] + 1e-12
            && (upper + next) * 0.5 < interior_high - 1e-12
        {
            // Stay away from both Yee nodes and cell centers: a rounded center
            // can select the preceding centered stencil with a tiny weight.
            air_plane = Some(lower + (upper - lower) * 0.75);
            break;
        }
    }
    let z=air_plane.ok_or("No above-geometry air cell has complete field interpolation support inside the mesh; edit output sampling explicitly")?;
    let mut points = Vec::new();
    let coordinate = |x: f64| (x * 1e12).round() / 1e12;
    for y in 0..7 {
        for x in 0..7 {
            points.push(json!({"id":format!("above-{x}-{y}"),"position_m":[coordinate(extent[0]+(extent[1]-extent[0])*x as f64/6.),coordinate(extent[2]+(extent[3]-extent[2])*y as f64/6.),coordinate(z)]}));
        }
    }
    let fs = array(scene, "frequencies_hz")?;
    if fs.is_empty() {
        return Err("RF roster empty".into());
    }
    let mut selected = vec![
        fs[0].clone(),
        fs[fs.len() / 2].clone(),
        fs[fs.len() - 1].clone(),
    ];
    selected.dedup();
    let observer = json!({"schema":"metaclaw.harp-field-observer/1","points":points,"components":COMPONENTS,"frequencies_hz":selected,"source_floor_abs_v_s":1e-30,"source_floor_relative":1e-6,"available_power_w":1.,"max_accumulator_bytes":1048576});
    validate_observer(&observer, scene)?;
    Ok(observer)
}

/// Explicit Metamaterial target sampling. The original sparse observer remains
/// unchanged; this is a new output request using the same physical point support.
pub fn target_observer(scene: &Value) -> Result<Value> {
    if scene["id"] != "metamaterial-antenna" {
        return Err("Target slice belongs to Metamaterial".into());
    }
    let mut observer = demo_observer(scene)?;
    observer["frequencies_hz"] = json!([2.45e9, 5.5e9, 6.5e9]);
    validate_observer(&observer, scene)?;
    Ok(observer)
}

/// Return only exact completed, embedded evidence. Reloading a browser record
/// does not request new fields and never changes their sampling contract.
pub fn embedded(job: &Value) -> Result<&Value> {
    crate::model::validate_job(job, None, None)?;
    let c = job["candidates"]
        .as_array()
        .and_then(|cs| {
            cs.iter()
                .find(|c| c["candidate"]["id"] == job["best_candidate_id"])
        })
        .ok_or("Completed field candidate absent")?;
    let o = &c["result"]["field_observations"];
    validate_observations(
        o,
        &job["settings"]["field_observer"],
        &job["scene"],
        c["result"]["evidence"]["native_run_id"]
            .as_str()
            .ok_or("Native owner absent")?,
    )?;
    Ok(o)
}

/// Actual physical probe rows, not regional influence or an accuracy estimate.
/// Observer completeness and single-frequency target coverage are distinct:
/// a band target does not prescribe point samples throughout the entire band.
pub fn render_bound(o: &Value, scene: &Value, candidate: &str, selected: usize) -> String {
    use crate::view::escape;
    if let Err(error) = validate_observations(
        o,
        &o["observer"],
        scene,
        o["native_run_id"].as_str().unwrap_or(""),
    ) {
        return format!(
            "<section data-testid=\"harp-discovery-fields\" data-field-status=\"invalid-observations\"><h3>Recorded physical probes unavailable</h3><p>{}</p></section>",
            escape(&error)
        );
    }
    let mut h = render(o, selected);
    let observer = &o["observer"];
    let fs = observer["frequencies_hz"]
        .as_array()
        .expect("validated observer");
    let ps = observer["points"].as_array().expect("validated observer");
    let cs = observer["components"]
        .as_array()
        .expect("validated observer");
    let targets: Vec<_> = scene["targets"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|t| {
            let f = t["start_hz"].as_f64()?;
            (t["stop_hz"].as_f64() == Some(f)).then_some(f)
        })
        .collect();
    let all_components = COMPONENTS.iter().all(|c| cs.iter().any(|v| v == c));
    let observer_complete = if all_components { fs.len() } else { 0 };
    let target_complete = targets
        .iter()
        .filter(|f| fs.iter().any(|v| v.as_f64() == Some(**f)) && all_components)
        .count();
    let status = if !all_components {
        "missing-components"
    } else if target_complete != targets.len() {
        "missing-target-samples"
    } else {
        "valid"
    };
    let target_status = if targets.is_empty() {
        "not-applicable"
    } else if target_complete == targets.len() {
        "complete"
    } else {
        "missing-target-samples"
    };
    let selected = selected.min(fs.len() - 1);
    let native = o["native_run_id"].as_str().unwrap();
    h.push_str(&format!("<section data-testid=\"harp-discovery-fields\" data-native-run-id=\"{}\" data-candidate-id=\"{}\" data-field-status=\"{status}\" data-field-row-count=\"{}\" data-field-complete-count=\"{observer_complete}\" data-observer-frequency-count=\"{}\" data-observer-complete-count=\"{observer_complete}\" data-target-count=\"{}\" data-target-complete-count=\"{target_complete}\" data-target-coverage=\"{target_status}\" data-region-count=\"{}\" data-sampling-kind=\"physical-point-support\"><h3>Recorded physical probes</h3><p>{observer_complete}/{} requested observer frequencies have all six components and a valid source at each of {} points. Each support is one declared point, not a regional integral or influence. No interpolation between frequencies.</p>",escape(native),escape(candidate),ps.len()*observer_complete,fs.len(),targets.len(),ps.len(),fs.len(),ps.len()));
    if targets.is_empty() {
        h.push_str("<p>No single-frequency targets are declared. Band targets do not imply field samples at every RF frequency.</p>");
    } else {
        h.push_str(&format!("<p>{target_complete}/{} single-frequency targets have complete recorded field samples.</p>", targets.len()));
    }
    h.push_str("<table><thead><tr><th>Probe · position m</th><th>Frequency Hz</th><th>Ex V/m</th><th>Ey V/m</th><th>Ez V/m</th><th>Hx A/m</th><th>Hy A/m</th><th>Hz A/m</th><th>Source V·s</th></tr></thead><tbody>");
    for (p, point) in ps.iter().enumerate() {
        h.push_str(&format!("<tr data-native-run-id=\"{}\" data-evidence-id=\"fe:{}:{}:{}\" data-probe-id=\"{}\" data-frequency-hz=\"{}\"><td>{} · {}</td><td>{}</td>",escape(native),escape(candidate),escape(point["id"].as_str().unwrap()),fs[selected],escape(point["id"].as_str().unwrap()),fs[selected],escape(point["id"].as_str().unwrap()),escape(&point["position_m"].to_string()),fs[selected]));
        for c in COMPONENTS {
            if let Some(i) = cs.iter().position(|v| v == c) {
                let v = &o["values"][p][i][selected];
                h.push_str(&format!(
                    "<td>{:.9e} {:+.9e}i</td>",
                    v[0].as_f64().unwrap(),
                    v[1].as_f64().unwrap()
                ));
            } else {
                h.push_str("<td>Not requested</td>");
            }
        }
        let v = &o["source_voltage_dft"][selected];
        h.push_str(&format!(
            "<td>{:.9e} {:+.9e}i</td></tr>",
            v[0].as_f64().unwrap(),
            v[1].as_f64().unwrap()
        ));
    }
    h.push_str("</tbody></table></section>");
    h
}

pub fn csv(o: &Value) -> Result<String> {
    let observer = &o["observer"];
    let mut out = "native_run_id,probe_id,x_m,y_m,z_m,component,frequency_hz,real,imaginary,unit\n"
        .to_string();
    let quote = |v: &Value| format!("\"{}\"", v.as_str().unwrap_or("").replace('"', "\"\""));
    for (p, point) in array(observer, "points")?.iter().enumerate() {
        for (c, component) in array(observer, "components")?.iter().enumerate() {
            for (f, hz) in array(observer, "frequencies_hz")?.iter().enumerate() {
                let value = &o["values"][p][c][f];
                complex(value)?;
                out.push_str(&format!(
                    "{},{},{},{},{},{},{},{},{},{}\n",
                    quote(&o["native_run_id"]),
                    quote(&point["id"]),
                    point["position_m"][0],
                    point["position_m"][1],
                    point["position_m"][2],
                    quote(component),
                    hz,
                    value[0],
                    value[1],
                    if component.as_str().is_some_and(|s| s.starts_with('E')) {
                        "V/m"
                    } else {
                        "A/m"
                    }
                ));
            }
        }
    }
    Ok(out)
}
pub fn render(o: &Value, selected: usize) -> String {
    use crate::view::escape;
    let observer = &o["observer"];
    let fs = observer["frequencies_hz"]
        .as_array()
        .expect("admitted observer");
    let selected = selected.min(fs.len() - 1);
    let points = observer["points"].as_array().expect("admitted observer");
    let components = observer["components"]
        .as_array()
        .expect("admitted observer");
    let mut html = format!(
        "<section class=\"field-results\"><h2>Recorded point fields</h2><p>Native owner {} · {} samples · {} W available source power · SI peak phasors, source phase zero, exp(+iωt). Output sampling does not establish spatial convergence.</p><nav>",
        escape(o["native_run_id"].as_str().unwrap_or("")),
        o["sample_count"],
        observer["available_power_w"]
    );
    for (i, f) in fs.iter().enumerate() {
        html.push_str(&format!("<button data-action=\"scene-field-frequency\" data-frequency=\"{i}\" aria-pressed=\"{}\">{} GHz</button>",i==selected,f.as_f64().unwrap()/1e9));
    }
    html.push_str("<button data-action=\"scene-field-export\">Download complete complex fields</button></nav><div class=\"field-pair\">");
    let mut min = [f64::INFINITY; 2];
    let mut max = [f64::NEG_INFINITY; 2];
    for p in points {
        for q in 0..2 {
            let x = p["position_m"][q].as_f64().unwrap();
            min[q] = min[q].min(x);
            max[q] = max[q].max(x);
        }
    }
    for (letter, unit) in [('E', "V/m"), ('H', "A/m")] {
        let wanted: Vec<_> = ["x", "y", "z"]
            .iter()
            .map(|q| components.iter().position(|v| v == &format!("{letter}{q}")))
            .collect();
        if wanted.iter().any(Option::is_none) {
            html.push_str(&format!("<p>Full {letter} vector was not requested; its magnitude is unavailable. Requested complex components remain in the CSV.</p>"));
            continue;
        }
        let magnitudes: Vec<f64> = (0..points.len())
            .map(|p| {
                wanted.iter().fold(0f64, |m, c| {
                    m.hypot(complex(&o["values"][p][c.unwrap()][selected]).unwrap())
                })
            })
            .collect();
        let peak = magnitudes.iter().copied().fold(0f64, f64::max);
        if !peak.is_finite() {
            html.push_str(&format!("<p>{letter} vector magnitude exceeds the representable display range. Exact component pairs remain available in the CSV.</p>"));
            continue;
        }
        html.push_str(&format!("<figure><figcaption>{letter} magnitude · {unit} · peak {peak:.6e}</figcaption><svg viewBox=\"0 0 350 280\" aria-label=\"Recorded {letter} point samples\" role=\"img\"><rect width=\"350\" height=\"280\" fill=\"#f2f6fa\"/>"));
        for (i, p) in points.iter().enumerate() {
            let x = 30.
                + (p["position_m"][0].as_f64().unwrap() - min[0]) / (max[0] - min[0]).max(1e-12)
                    * 290.;
            let y = 240.
                - (p["position_m"][1].as_f64().unwrap() - min[1]) / (max[1] - min[1]).max(1e-12)
                    * 210.;
            let ratio = if peak > 0. { magnitudes[i] / peak } else { 0. };
            html.push_str(&format!("<circle cx=\"{x:.3}\" cy=\"{y:.3}\" r=\"4\" fill=\"hsl({:.2} 75% 45%)\"><title>{}: {:.9e} {unit}; position {} m</title></circle>",240.*(1.-ratio),escape(p["id"].as_str().unwrap()),magnitudes[i],escape(&p["position_m"].to_string())));
        }
        html.push_str("<text x=\"15\" y=\"266\" font-size=\"11\">Recorded positions projected onto x–y; no interpolation</text></svg></figure>");
    }
    html.push_str("</div></section>");
    html
}
