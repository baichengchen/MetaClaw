//! Complete immutable results for the original analytical planar lens model.
//! This evaluates fresh fields, exact target probes, transfer bases and surfaces.
//! The owning runtime supplies identities, cancellation and durable persistence.
use crate::{
    planar_basis::analytical_basis,
    planar_candidate::{compile_candidate, family_model},
    planar_contract::validate_scene,
    planar_evaluation::{AnalyticalFields, analytical_fields},
    planar_fields::source_fields_with,
    planar_geometry::{goal_points, lens_grid, observation_points},
    planar_material::surface_response,
    planar_metrics::{
        MINIMIZED_METRICS, VectorFields, diagnostic_metrics, diagnostic_points, field_metrics,
        intensity, objective_status, radar,
    },
    planar_weights::excitation_weights,
};
use metaclaw_contracts::ApiError;
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::{collections::BTreeMap, time::Instant};
type Result<T> = std::result::Result<T, ApiError>;

pub struct EvaluationIdentity<'a> {
    pub run_id: &'a str,
    pub new_candidate_id: &'a str,
    pub created_at: &'a str,
}
/// Read-only admission of retained required result arrays. This never propagates
/// fields or synthesizes a candidate. Runtime additionally checks process ownership
/// and every serialized output against these exact arrays.
pub fn validate_result(result: &Value, run_id: Option<&str>, scene: Option<&Value>) -> Result<()> {
    if result.get("distant_focus").is_some() {
        return crate::distant_validation::validate_result(result, run_id, scene);
    }
    use crate::planar_candidate::validate_candidate;
    use crate::planar_contract::{RESULT_SCHEMA, validate_finite_tree};
    let require = |test, message| {
        if test {
            Ok(())
        } else {
            Err(ApiError::invalid(message))
        }
    };
    validate_finite_tree(result)?;
    require(
        result["schema"] == RESULT_SCHEMA
            && matches!(
                result["fidelity"].as_str(),
                Some("analytical" | "pngf" | "hybrid")
            ),
        "Expected a supported planar result fidelity",
    )?;
    require(
        result["run_id"].as_str().is_some_and(|s| !s.is_empty())
            && run_id.is_none_or(|s| result["run_id"] == s),
        "Result run identity differs",
    )?;
    validate_scene(&result["scene"])?;
    if result.get("search").is_some_and(|v| !v.is_null()) {
        crate::planar_search::validate_result(result, scene)?;
    } else {
        require(
            scene.is_none_or(|s| metaclaw_contracts::hemisphere::same_json(s, &result["scene"])),
            "Saved scene differs from accepted request",
        )?;
    }
    validate_candidate(&result["scene"], &result["candidate"])?;
    require(
        result["candidate_id"] == result["candidate"]["id"]
            && result["candidate_id"]
                .as_str()
                .is_some_and(|s| !s.is_empty()),
        "Candidate result binding differs",
    )?;
    let spec = &result["scene"];
    let observation = observation_points(spec)?;
    let beams = list(&spec["beams"])?;
    let frequencies = list(&spec["frequencies_Hz"])?;
    let records = list(&result["records"])?;
    require(
        records.len() == beams.len() * frequencies.len(),
        "Incomplete frequency/beam result roster",
    )?;
    let vector_fields = |value: &Value, n: usize| -> Result<()> {
        for part in ["real", "imag"] {
            let rows = list(&value[part])?;
            require(rows.len() == n, "Complex field sample count differs")?;
            for row in rows {
                let values = list(row)?;
                require(values.len() == 3, "Three Cartesian components required")?;
                for v in values {
                    number(v)?;
                }
            }
        }
        Ok(())
    };
    let scalars = |value: &Value, n: usize| -> Result<()> {
        let values = list(value)?;
        require(values.len() == n, "Numerical array length differs")?;
        for value in values {
            number(value)?;
        }
        Ok(())
    };
    for (i, row) in records.iter().enumerate() {
        let beam = &beams[i / frequencies.len()];
        let frequency = &frequencies[i % frequencies.len()];
        let goals = goal_points(spec, beam)?;
        require(
            row["beam_id"] == beam["id"]
                // Browser JSON represents integral Hz values as integers. The
                // physical identity is the exact SI value, not JSON's number tag.
                && number(&row["frequency_Hz"])? == number(frequency)?
                && row["candidate_id"] == result["candidate_id"],
            "Frequency/beam/candidate identity differs",
        )?;
        require(
            row["observation"]["points_m"] == json!(observation.points)
                && row["points_m"] == row["observation"]["points_m"]
                && row["grid_shape"] == json!(observation.shape)
                && row["observation"]["shape"] == row["grid_shape"],
            "Observation coordinate or shape differs",
        )?;
        for field in ["tx_bare", "tx_lens", "rx_bare", "rx_lens"] {
            vector_fields(&row["fields"][field], observation.points.len())?;
            scalars(&row["intensity"][field], observation.points.len())?;
        }
        for field in ["tx", "rx", "bare_tx", "bare_rx"] {
            vector_fields(&row["target_fields"][field], goals.points.len())?;
        }
        for kind in ["bare", "lens"] {
            scalars(&row["relative_radar"][kind], observation.points.len())?;
        }
        let transfer = &row["target_channel"];
        require(
            transfer["points_m"] == json!(goals.points),
            "Target transfer coordinates differ",
        )?;
        let mut counts = [0usize; 2];
        for (index, side) in ["tx", "rx"].iter().enumerate() {
            let n = crate::planar_weights::aperture_elements(&spec[*side])?.len();
            counts[index] = n;
            for part in ["real", "imag"] {
                scalars(&row["weights"][*side][part], n)?;
                let all = list(&transfer[format!("{side}_basis")][part])?;
                require(
                    all.len() == goals.points.len(),
                    "Target basis count differs",
                )?;
                for p in all {
                    require(list(p)?.len() == 3, "Target basis needs three components")?;
                    for v in list(p)? {
                        scalars(v, n)?;
                    }
                }
            }
        }
        require(
            transfer["shape"] == json!([goals.points.len(), counts[1], counts[0]]),
            "Target channel shape differs",
        )?;
        if goals.points.len() * counts[0] * counts[1] <= 65536 {
            for part in ["real", "imag"] {
                let probes = list(&transfer["matrix"][part])?;
                require(
                    probes.len() == goals.points.len(),
                    "Dense channel probe count differs",
                )?;
                for probe in probes {
                    let receivers = list(probe)?;
                    require(
                        receivers.len() == counts[1],
                        "Dense channel receiver count differs",
                    )?;
                    for receiver in receivers {
                        scalars(receiver, counts[0])?;
                    }
                }
            }
        } else {
            require(
                transfer.get("matrix").is_none(),
                "Dense channel exceeds its admitted matrix limit",
            )?;
        }
        if result["fidelity"] == "analytical" {
            require(
                row["evidence"]["full_wave"] == false && row["evidence"]["solver"] == "analytical",
                "Analytical evidence cannot claim full-wave",
            )?;
        } else {
            crate::pngf_result::validate_evidence(spec, &result["candidate"], row)?;
        }
    }
    require(
        list(&result["surfaces"])?.len()
            == records.len() * list(&result["candidate"]["lenses"])?.len(),
        "Surface roster differs",
    )?;
    let lenses = list(&result["candidate"]["lenses"])?;
    for (index, surface) in list(&result["surfaces"])?.iter().enumerate() {
        let lens = &lenses[index % lenses.len()];
        let record = &records[index / lenses.len()];
        let grid = lens_grid(lens, 1)?;
        require(
            surface["lens_id"] == lens["id"]
                && surface["beam_id"] == record["beam_id"]
                && surface["frequency_Hz"] == record["frequency_Hz"]
                && surface["family"] == lens["family"]
                && surface["interaction"] == lens["interaction"],
            "Surface identity differs",
        )?;
        require(
            surface["points_m"] == json!(grid.points)
                && surface["cell_indices"] == json!(grid.cells),
            "Surface sampling differs",
        )?;
        for side in ["incident_tx", "incident_rx"] {
            vector_fields(&surface[side], grid.points.len())?;
        }
        let response = if lens["interaction"] == "reflective" {
            "reflection"
        } else {
            "transmission"
        };
        require(
            surface["response_kind"] == response,
            "Surface response kind differs",
        )?;
        for part in ["real", "imag"] {
            scalars(&surface[response][part], list(&lens["phase_rad"])?.len())?;
        }
    }
    for key in [
        "target_intensity",
        "bare_target_intensity",
        "two_way_sensitivity",
        "bare_two_way_sensitivity",
        "receive_sensitivity",
        "target_enhancement_dB",
        "two_way_enhancement_dB",
        "focus_position_error_m",
        "spot_size_m",
        "focal_region_fraction",
        "sidelobe_ratio",
        "local_slab_transmission_fraction",
        "local_slab_reflection_fraction",
    ] {
        number(&result["metrics"][key])?;
    }
    require(
        result["normalization"]["kind"] == "relative"
            && result["provenance"]["scientific_validation"] == false
            && result["provenance"]["calibrated"] == false
            && result["provenance"]["fresh_evaluation"] == true
            && result["provenance"]["candidate_result_cache_used"] == false,
        "Required fidelity/freshness provenance differs",
    )?;
    if result["fidelity"] == "hybrid" {
        require(
            result["provenance"]["hybrid_candidate_identical"] == true
                && (if result["provenance"]["hybrid_mode"] == "search_finalists" {
                    result.get("search").is_some_and(|v| !v.is_null())
                        && result["provenance"]["hybrid_fresh_evaluations"] == 1
                } else { result["provenance"]["hybrid_fresh_evaluations"] == 2 }),
            "Hybrid must bind its actual analytical and fresh numerical evaluations",
        )?;
        require(
            result["analytical_metrics"]
                .as_object()
                .is_some_and(|m| m.keys().eq(result["metrics"].as_object().unwrap().keys())),
            "Hybrid analytical comparison metrics absent",
        )?;
        for value in result["analytical_metrics"].as_object().unwrap().values() {
            number(value)?;
        }
    }
    Ok(())
}
fn number(v: &Value) -> Result<f64> {
    v.as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| ApiError::invalid("Finite numerical value required"))
}
fn list(v: &Value) -> Result<&[Value]> {
    v.as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| ApiError::invalid("Array required"))
}
fn complex(v: &[C]) -> Value {
    json!({"real":v.iter().map(|v|v.re).collect::<Vec<_>>(),"imag":v.iter().map(|v|v.im).collect::<Vec<_>>()})
}
fn complex_vectors(v: &[[C; 3]]) -> Value {
    json!({"real":v.iter().map(|v|v.map(|c|c.re)).collect::<Vec<_>>(),"imag":v.iter().map(|v|v.map(|c|c.im)).collect::<Vec<_>>()})
}
fn complex_tensor(v: &[C], shape: [usize; 3]) -> Value {
    let component = |imag: bool| {
        v.chunks_exact(shape[1] * shape[2])
            .map(|row| {
                row.chunks_exact(shape[2])
                    .map(|c| {
                        c.iter()
                            .map(|v| if imag { v.im } else { v.re })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    json!({"real":component(false),"imag":component(true)})
}
fn field_map(
    all: &AnalyticalFields,
    range: std::ops::Range<usize>,
) -> BTreeMap<String, VectorFields> {
    [
        ("tx", &all.tx.with_lens),
        ("rx", &all.rx.with_lens),
        ("bare_tx", &all.tx.bare),
        ("bare_rx", &all.rx.bare),
    ]
    .into_iter()
    .map(|(k, v)| (k.into(), v[range.clone()].to_vec()))
    .collect()
}
fn product(v: &Value) -> Result<usize> {
    list(v)?.iter().try_fold(1usize, |p, v| {
        p.checked_mul(
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| ApiError::invalid("Integer dimensions required"))?,
        )
        .ok_or_else(|| ApiError::invalid("Dimension overflow"))
    })
}

pub fn estimate_cost(spec: &Value) -> Result<Value> {
    let points = observation_points(spec)?.points.len();
    let q = spec["solver"]["quadrature_order"]
        .as_u64()
        .ok_or_else(|| ApiError::invalid("Quadrature required"))? as usize;
    let samples = list(&spec["lenses"])?.iter().try_fold(0usize, |n, l| {
        Ok::<_, ApiError>(n + product(&l["grid_shape"])? * q * q)
    })?;
    let states = list(&spec["frequencies_Hz"])?.len() * list(&spec["beams"])?.len();
    let spacing = number(&spec["solver"]["voxel_size_m"])?;
    let mut voxels = 1u128;
    for axis in 0..3 {
        let span = number(&spec["solver"]["domain_max_m"][axis])?
            - number(&spec["solver"]["domain_min_m"][axis])?;
        voxels = voxels
            .checked_mul((span / spacing).ceil() as u128)
            .ok_or_else(|| ApiError::invalid("Voxel estimate overflow"))?;
    }
    let matrix = (voxels as f64 * 3.).powi(2) * 16.;
    if !matrix.is_finite() {
        return Err(ApiError::invalid("Matrix estimate overflow"));
    }
    Ok(
        json!({"observation_points":points,"frequency_beam_states":states,"surface_samples":samples,
        "analytical_kernel_pairs":points as u64*samples as u64*states as u64*2,
        "field_storage_bytes":points as u64*states as u64*4*3*16,"analytical_chunk_bytes":128u64*samples as u64*64,
        "full_wave_domain_voxels_upper_bound":voxels as f64,"full_wave_dense_matrix_bytes_upper_bound":matrix,
        "observation_range_changes_physical_bank":false,"limits":{"observation_points":50000,"frequency_count":21,"beam_count":16}}),
    )
}

fn channel(
    spec: &Value,
    candidate: &Value,
    points: &[[f64; 3]],
    frequency: f64,
    memory: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Value> {
    let tx = analytical_basis(spec, candidate, "tx", points, frequency, memory, check)?;
    let used = tx.values().len() * 16;
    let rx = analytical_basis(
        spec,
        candidate,
        "rx",
        points,
        frequency,
        memory
            .checked_sub(used)
            .ok_or_else(|| ApiError::invalid("Target channel memory exhausted"))?,
        check,
    )?;
    let nt = tx.shape()[1] / 3;
    let nr = rx.shape()[1] / 3;
    channel_from_bases(points, tx.values(), nt, rx.values(), nr, check)
}

/// Common output mapping for analytical and numerically solved per-port fields.
/// Values use contiguous [point, component, source] order; no conjugation is
/// introduced here (the original receive excitation already owns conjugation).
pub(crate) fn channel_from_bases(
    points: &[[f64; 3]],
    tx: &[C],
    nt: usize,
    rx: &[C],
    nr: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Value> {
    if nt == 0
        || nr == 0
        || nt > 256
        || nr > 256
        || tx.len() != points.len() * 3 * nt
        || rx.len() != points.len() * 3 * nr
        || tx
            .iter()
            .chain(rx)
            .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(ApiError::invalid(
            "Target channel needs finite corresponding source bases",
        ));
    }
    let mut value = json!({"representation":"factorized polarization transfer","tx_basis":complex_tensor(tx,[points.len(),3,nt]),
        "rx_basis":complex_tensor(rx,[points.len(),3,nr]),"points_m":points,
        "definition":"H[q,r,t] = sum_p B_rx[q,p,r] B_tx[q,p,t]; receive c^H H w",
        "target_scattering":"relative weak isotropic point scatterer, identity polarization dyadic","shape":[points.len(),nr,nt]});
    if points.len() * nr * nt <= 65536 {
        let mut matrix = Vec::with_capacity(points.len() * nr * nt);
        for q in 0..points.len() {
            check()?;
            for r in 0..nr {
                for t in 0..nt {
                    matrix.push(
                        (0..3)
                            .map(|p| rx[(q * 3 + p) * nr + r] * tx[(q * 3 + p) * nt + t])
                            .sum(),
                    );
                }
            }
        }
        value["matrix"] = complex_tensor(&matrix, [points.len(), nr, nt]);
    }
    Ok(value)
}

fn surfaces(
    spec: &Value,
    candidate: &Value,
    beam: &Value,
    frequency: f64,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<(Vec<Value>, f64, f64)> {
    let (mut rows, mut transmitted, mut reflected) = (Vec::new(), Vec::new(), Vec::new());
    for lens in list(&candidate["lenses"])? {
        check()?;
        let grid = lens_grid(lens, 1)?;
        let response = surface_response(lens, frequency)?;
        let tx = source_fields_with(spec, "tx", beam, &grid.points, frequency, check)?;
        let rx = source_fields_with(spec, "rx", beam, &grid.points, frequency, check)?;
        let desired = list(&lens["phase_rad"])?
            .iter()
            .map(number)
            .collect::<Result<Vec<_>>>()?;
        let family = lens["family"]
            .as_str()
            .ok_or_else(|| ApiError::invalid("Lens family required"))?;
        let interaction = lens["interaction"]
            .as_str()
            .ok_or_else(|| ApiError::invalid("Lens interaction required"))?;
        let reflection = interaction == "reflective";
        let selected = grid.cells.iter().map(|i| response[*i]).collect::<Vec<_>>();
        let rms = if family == "metal_zone_plate" {
            Value::Null
        } else {
            let errors = grid
                .cells
                .iter()
                .map(|i| (response[*i] * C::from_polar(1., -desired[*i])).arg())
                .collect::<Vec<_>>();
            let mean: C = errors.iter().map(|e| C::from_polar(1., *e)).sum();
            json!(
                (errors
                    .iter()
                    .map(|e| C::from_polar(1., e - mean.arg()).arg().powi(2))
                    .sum::<f64>()
                    / errors.len() as f64)
                    .sqrt()
            )
        };
        let model = family_model(family, interaction);
        let mut row = json!({"lens_id":lens["id"],"beam_id":beam["id"],"frequency_Hz":frequency,"points_m":grid.points,"cell_indices":grid.cells,
            "incident_tx":complex_vectors(&tx),"incident_rx":complex_vectors(&rx),"response_kind":if reflection{"reflection"}else{"transmission"},
            "phase_realization_rms_rad":rms,"not_system_efficiency":true,"fidelity":"analytical","family":family,"interaction":interaction,
            "approximation_class":model["approximation_class"],"realization_class":model["realization_class"],
            "qualification":if family=="transmitarray"{lens["cell_table"]["status"].clone()}else{model["qualification"].clone()},
            "model":if family=="dielectric_thickness"{"local-slab auxiliary; not solved PNGF flux"}else{"local cell-response auxiliary; not solved PNGF flux"}});
        row[if reflection {
            "reflection"
        } else {
            "transmission"
        }] = complex(&response);
        row[if reflection {
            "local_reflected_power_fraction"
        } else {
            "local_transmitted_power_fraction"
        }] = json!(selected.iter().map(|c| c.norm_sqr()).sum::<f64>() / selected.len() as f64);
        match family {
            "metal_zone_plate" => {
                row["realization_note"] =
                    json!("binary amplitude mask; no phase realization error is defined");
                row["mask"] = lens["mask"].clone();
            }
            "dielectric_grin" => row["infill_fraction"] = lens["infill_fraction"].clone(),
            "transmitarray" => row["state_index"] = lens["state_index"].clone(),
            _ => {}
        }
        let power = intensity(&tx)?;
        let fraction = power
            .iter()
            .zip(&selected)
            .map(|(p, c)| p * c.norm_sqr())
            .sum::<f64>()
            / power.iter().sum::<f64>().max(1e-30);
        if reflection {
            reflected.push(fraction);
        } else {
            transmitted.push(fraction);
        }
        rows.push(row);
    }
    let mean = |v: &[f64], default: f64| {
        if v.is_empty() {
            default
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        }
    };
    Ok((rows, mean(&transmitted, 1.), mean(&reflected, 0.)))
}

pub(crate) struct FieldRequest<'a> {
    pub spec: &'a Value,
    pub candidate: &'a Value,
    pub points: &'a [[f64; 3]],
    pub goals: &'a [[f64; 3]],
    pub frequency: f64,
    pub beam: &'a Value,
    pub memory: usize,
}
pub(crate) struct FieldResponse {
    pub fields: AnalyticalFields,
    pub channel: Value,
    pub evidence: Value,
}
pub(crate) trait FieldEvaluator {
    fn fidelity(&self) -> &'static str {
        "analytical"
    }
    fn fields(
        &mut self,
        input: FieldRequest<'_>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<FieldResponse>;
}
struct AnalyticalEvaluator;
impl FieldEvaluator for AnalyticalEvaluator {
    fn fields(
        &mut self,
        input: FieldRequest<'_>,
        check: &mut dyn FnMut() -> Result<()>,
    ) -> Result<FieldResponse> {
        let FieldRequest {
            spec,
            candidate,
            points,
            goals,
            frequency,
            beam,
            memory,
        } = input;
        let fields = analytical_fields(spec, candidate, points, frequency, beam, memory, check)?;
        let channel = channel(spec, candidate, goals, frequency, memory, check)?;
        Ok(FieldResponse {
            fields,
            channel,
            evidence: json!({"solver":"analytical","method":"finite-delta-sheet-rayleigh-sommerfeld-v1","phasor":"exp(+j omega t)","full_wave":false,"quadrature_order":spec["solver"]["quadrature_order"],"reflective_lenses":list(&candidate["lenses"])?.iter().filter(|l|l["interaction"]=="reflective").map(|l|l["id"].clone()).collect::<Vec<_>>()}),
        })
    }
}

pub fn evaluate(
    spec: &Value,
    candidate: Option<&Value>,
    identity: EvaluationIdentity<'_>,
    check: &mut dyn FnMut() -> Result<()>,
    progress: &mut dyn FnMut(Value),
) -> Result<Value> {
    evaluate_using(
        spec,
        candidate,
        identity,
        &mut AnalyticalEvaluator,
        check,
        progress,
    )
}

/// One shared output/metric owner. Numerical field implementations supply the
/// complete required complex fields and per-port goal mapping together.
pub(crate) fn evaluate_using(
    spec: &Value,
    candidate: Option<&Value>,
    identity: EvaluationIdentity<'_>,
    evaluator: &mut dyn FieldEvaluator,
    check: &mut dyn FnMut() -> Result<()>,
    progress: &mut dyn FnMut(Value),
) -> Result<Value> {
    let started = Instant::now();
    check()?;
    if [
        identity.run_id,
        identity.new_candidate_id,
        identity.created_at,
    ]
    .iter()
    .any(|s| s.is_empty() || s.len() > 256)
    {
        return Err(ApiError::invalid("Bounded result identities required"));
    }
    let mut spec = validate_scene(spec)?;
    let fidelity = evaluator.fidelity();
    if fidelity == "pngf"
        && list(&spec["optimization"]["objectives"])?
            .iter()
            .any(|o| o["metric"] == "local_slab_transmission_fraction")
    {
        return Err(ApiError::invalid(
            "Local slab transmission is an analytical auxiliary and cannot be a PNGF/Hybrid physical-flux objective",
        ));
    }
    let candidate = compile_candidate(&spec, candidate, identity.new_candidate_id, check)?;
    for (declared, realized) in spec["lenses"]
        .as_array_mut()
        .ok_or_else(|| ApiError::invalid("Lenses required"))?
        .iter_mut()
        .zip(list(&candidate["lenses"])?)
    {
        declared["transform"] = realized["transform"].clone();
    }
    let observation = observation_points(&spec)?;
    let points = &observation.points;
    let cost = estimate_cost(&spec)?;
    let memory = (number(&spec["optimization"]["max_memory_mb"])? * 1048576.) as usize;
    if number(&cost["field_storage_bytes"])? + number(&cost["analytical_chunk_bytes"])?
        > memory as f64
    {
        return Err(ApiError::invalid(
            "Original field/chunk estimate exceeds declared memory; sampling unchanged",
        ));
    }
    let total = list(&spec["beams"])?.len() * list(&spec["frequencies_Hz"])?.len();
    let (mut records, mut all_surfaces, mut record_weights) = (Vec::new(), Vec::new(), Vec::new());
    for beam in list(&spec["beams"])? {
        let goals = goal_points(&spec, beam)?;
        let (diagnostic, radii) = diagnostic_points(&spec, beam, &goals.points)?;
        let mut combined = points.clone();
        combined.extend_from_slice(&goals.points);
        combined.extend_from_slice(&diagnostic);
        for frequency in list(&spec["frequencies_Hz"])? {
            check()?;
            let frequency = number(frequency)?;
            let evaluated = evaluator.fields(
                FieldRequest {
                    spec: &spec,
                    candidate: &candidate,
                    points: &combined,
                    goals: &goals.points,
                    frequency,
                    beam,
                    memory,
                },
                check,
            )?;
            let all = evaluated.fields;
            let fields = field_map(&all, 0..points.len());
            let targets = field_map(&all, points.len()..points.len() + goals.points.len());
            let mut metric = field_metrics(points, &fields, &targets, &goals.weights)?;
            let radius = number(&beam["goal"]["radius_m"])?;
            let diagnostics = diagnostic_metrics(
                &intensity(&all.tx.with_lens[points.len() + goals.points.len()..])?,
                &radii,
                radius,
                &goals.weights,
            )?;
            for (k, v) in diagnostics
                .as_object()
                .ok_or_else(|| ApiError::invalid("Diagnostic metrics absent"))?
            {
                metric[k] = v.clone();
            }
            metric["requested_focus_m"] = json!(goals.points);
            let peak: [f64; 3] = serde_json::from_value(metric["sampled_peak_m"].clone())
                .map_err(|_| ApiError::invalid("Peak point required"))?;
            let error = goals
                .points
                .iter()
                .map(|p| (0..3).map(|i| (p[i] - peak[i]).powi(2)).sum::<f64>().sqrt())
                .fold(f64::INFINITY, f64::min);
            metric["focus_position_error_m"] = json!(error);
            let tx = intensity(&fields["tx"])?;
            let index = tx
                .iter()
                .position(|v| {
                    *v == metric["sampled_peak_intensity"]
                        .as_f64()
                        .unwrap_or(f64::NAN)
                })
                .ok_or_else(|| ApiError::invalid("Peak metric mismatch"))?;
            let [nx, ny] = observation.shape;
            metric["sampled_peak_status"] = json!(if spec["observation"]
                .get("points_m")
                .is_some_and(|v| v.as_array().is_some_and(|a| !a.is_empty()))
            {
                "unstructured_probes_no_peak_localization"
            } else if index % nx == 0
                || index % nx == nx - 1
                || index / nx == 0
                || index / nx == ny - 1
            {
                "maximum_on_observation_boundary_no_interior_focus_identified"
            } else if error > radius {
                "interior_peak_outside_requested_focal_region"
            } else {
                "sampled_interior_peak_in_requested_region_not_convergence_qualified"
            });
            if matches!(
                beam["goal"]["kind"].as_str(),
                Some("collimation" | "scan_coverage")
            ) {
                metric["objective_note"] = json!(
                    "Requested directional finite-range samples; no far-field directivity/gain claim"
                );
            }
            let (rows, transmission, reflection) =
                surfaces(&spec, &candidate, beam, frequency, check)?;
            all_surfaces.extend(rows);
            metric["local_slab_transmission_fraction"] = json!(transmission);
            metric["local_slab_reflection_fraction"] = json!(reflection);
            let mut weights = json!({});
            for side in ["tx", "rx"] {
                weights[side] = complex(&excitation_weights(
                    &spec[side],
                    &beam[side],
                    frequency,
                    Some(number(&spec["reference_frequency_Hz"])?),
                    side == "rx",
                )?);
            }
            records.push(json!({"beam_id":beam["id"],"frequency_Hz":frequency,"candidate_id":candidate["id"],"points_m":points,"grid_shape":observation.shape,"metrics":metric,
                "observation":{"points_m":points,"shape":observation.shape},"fields":{"tx_bare":complex_vectors(&fields["bare_tx"]),"tx_lens":complex_vectors(&fields["tx"]),"rx_bare":complex_vectors(&fields["bare_rx"]),"rx_lens":complex_vectors(&fields["rx"])},
                "intensity":{"tx_bare":intensity(&fields["bare_tx"])?,"tx_lens":tx,"rx_bare":intensity(&fields["bare_rx"])?,"rx_lens":intensity(&fields["rx"])?},
                "relative_radar":{"bare":radar(&fields["bare_tx"],&fields["bare_rx"])?,"lens":radar(&fields["tx"],&fields["rx"])?},
                "target_fields":targets.iter().map(|(k,v)|(k.clone(),complex_vectors(v))).collect::<BTreeMap<_,_>>(),"weights":weights,
                "target_channel":evaluated.channel,"evidence":evaluated.evidence}));
            record_weights.push(beam.get("weight").map(number).transpose()?.unwrap_or(1.));
            progress(
                json!({"completed":records.len(),"total":total,"beam_id":beam["id"],"frequency_Hz":frequency}),
            );
        }
    }
    let sum = record_weights.iter().sum::<f64>();
    if sum <= 0. {
        return Err(ApiError::invalid(
            "A positive objective beam weight is required",
        ));
    }
    let mut metrics = json!({});
    for key in [
        "target_intensity",
        "bare_target_intensity",
        "two_way_sensitivity",
        "bare_two_way_sensitivity",
        "receive_sensitivity",
        "target_enhancement_dB",
        "two_way_enhancement_dB",
        "focus_position_error_m",
        "spot_size_m",
        "focal_region_fraction",
        "sidelobe_ratio",
        "local_slab_transmission_fraction",
        "local_slab_reflection_fraction",
    ] {
        let values = records
            .iter()
            .map(|r| number(&r["metrics"][key]))
            .collect::<Result<Vec<_>>>()?;
        metrics[key] = json!(if spec["optimization"]["aggregation"] == "worst_case" {
            if MINIMIZED_METRICS.contains(&key) {
                values.into_iter().fold(f64::NEG_INFINITY, f64::max)
            } else {
                values.into_iter().fold(f64::INFINITY, f64::min)
            }
        } else {
            values
                .iter()
                .zip(&record_weights)
                .map(|(v, w)| v * w / sum)
                .sum::<f64>()
        });
    }
    let (objectives, summary) = objective_status(&spec, &metrics)?;
    check()?;
    let mut limitations=vec!["Radiative aperture sources omit mutual coupling and reactive near fields.".to_string(),"Relative unit excitation normalization is not calibrated watts, gain, SNR or detection range.".into(),"Radar output assumes a weak isotropic point scatterer with identity polarization dyadic; direct coupling is separate.".into(),"Material data are user assumptions at 60 GHz, held constant across the requested band unless replaced.".into(),"A sampled field maximum is not a converged continuum focus.".into()];
    if fidelity == "analytical" {
        limitations.extend(["Scalar Rayleigh–Sommerfeld propagation applies independently to vector components in a homogeneous half-space.".into(),"Normal-incidence local slab transmission omits nonlocal diffraction inside thickness steps, back reaction and lens-source coupling.".into(),"Phase seed and scalar transmission are approximations, not a fabricated-device validation.".into()]);
    }
    let (mut classes, mut qualifications) = (json!({}), json!({}));
    for lens in list(&candidate["lenses"])? {
        let family = lens["family"]
            .as_str()
            .ok_or_else(|| ApiError::invalid("Family required"))?;
        let model = family_model(family, lens["interaction"].as_str().unwrap_or(""));
        let name = lens["id"]
            .as_str()
            .ok_or_else(|| ApiError::invalid("Lens identity required"))?;
        classes[name] = model["realization_class"].clone();
        qualifications[name] = if family == "transmitarray" {
            json!(format!(
                "unit-cell table {}: {}",
                lens["cell_table"]["id"].as_str().unwrap_or(""),
                lens["cell_table"]["status"].as_str().unwrap_or("")
            ))
        } else {
            model["qualification"].clone()
        };
        if let Some(omitted) = model["omitted"].as_str() {
            limitations.push(format!(
                "Lens {name} ({family}, {}): {}. Omitted: {omitted}.",
                lens["interaction"].as_str().unwrap_or(""),
                model["approximation_class"].as_str().unwrap_or("")
            ));
        }
        if family == "ideal_phase_sheet" {
            limitations.push(format!("Lens {name} is an ideal phase prescription; it has no fabrication geometry and cannot be qualified."));
        }
        if family == "transmitarray" {
            limitations.push(format!("Lens {name} uses unit-cell table '{}' with declared status {}; this evaluator carries that status and does not verify a characterization campaign.",lens["cell_table"]["id"].as_str().unwrap_or(""),lens["cell_table"]["status"].as_str().unwrap_or("")));
        }
    }
    Ok(
        json!({"schema":"metahz.lens-result/v1","run_id":identity.run_id,"created_at":identity.created_at,"candidate_id":candidate["id"],"fidelity":fidelity,"scene":spec,"candidate":candidate,"records":records,"surfaces":all_surfaces,
        "metrics":metrics,"objectives":objectives,"target_summary":summary,"constraints":{"feasible":true,"violations":[]},
        "normalization":{"kind":"relative","excitation":"sum |w|^2 = 1 per aperture","field_units":"relative E","intensity_units":"relative |E|^2","radar_units":"relative |h_rx h_tx|^2","db_convention":"10log10 intensity ratio","comparison_reference":"identical bare excitation, no per-plane renormalization"},
        "metric_fidelity":{"local_slab_transmission_fraction":"analytical auxiliary only; not solved full-wave flux","local_slab_reflection_fraction":"analytical auxiliary only; not solved full-wave flux","fields":fidelity},
        "provenance":{"evaluator":"metaclaw-lens Rust","model_revision":"lens-radiative-rs-v2-families","candidate_binding":"stored complete scene and physical candidate","scientific_validation":false,"calibrated":false,"fresh_evaluation":true,"candidate_result_cache_used":false,"elapsed_seconds":started.elapsed().as_secs_f64(),"estimate":cost,
            "control_classes":{"lenses":classes,"qualification_labels":qualifications,"mechanical_feed_changes":"lens/aperture pose variables and array excitation weights are mechanical or feed changes evaluated against one fixed passive lens","electronic_tuning":{"supported":false,"reason":"No electronically tunable cell model is characterized; every beam state shares one passive lens and differs only by array excitation."}}},
        "convergence":{"checked":false,"required":"repeat with doubled surface quadrature and refined observation probes"},"limitations":limitations}),
    )
}
