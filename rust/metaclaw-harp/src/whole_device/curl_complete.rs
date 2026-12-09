//! Original whole_device_curl_complete offline projection for a fixed,
//! lossless, source-free magnetic medium:
//!     K_r = (M_h^-1/2 C V_e)^T (M_h^-1/2 C V_e).
//! A streamed Householder QR builds the R factor of M_h^-1/2 C V_e without a
//! second full magnetic basis or C^T C. No singular direction is truncated.
//! The returned family uses the passive first-order reduced representation.
//! Exact magnetic stiffness within the supplied electric trial space is not a
//! full-device error certificate; every prior accuracy declaration is dropped.
use super::{
    family_law::{CoefficientLaw, NativeOperator, check, frobenius, householder_r},
    preparation::{AffineCoefficients, CoefficientsInput, Limits as ModelLimits},
};
use nalgebra::{DMatrix, linalg::SymmetricEigen};
use serde_json::{Map, Value, json};

const GEOMETRY_KEYS: [&str; 8] = [
    "cavity_origin_mm",
    "cavity_size_mm",
    "insert_center_mm",
    "insert_size_mm",
    "width_parameter_axis",
    "port_path_mm",
    "port_bounds_mm",
    "port_reference_ohm",
];

/// Prior projected model whose magnetic block uses an independently truncated
/// H space. The caller must bind the SAME electric basis by provenance.
pub struct PriorModel<'a> {
    pub model: &'a AffineCoefficients,
    /// The prior metadata `electric_rank` (None if absent).
    pub electric_rank: Option<usize>,
}

pub struct Options<'a> {
    pub z0_ohm: f64,
    pub frequency_band_hz: [f64; 2],
    pub metadata: Option<&'a Value>,
    pub row_chunk: usize,
    pub max_total_rank: usize,
    pub prior: Option<PriorModel<'a>>,
}
impl<'a> Options<'a> {
    /// Original defaults: row_chunk 8192, max_total_rank 256, no prior.
    pub fn new(z0_ohm: f64, frequency_band_hz: [f64; 2]) -> Self {
        Self {
            z0_ohm,
            frequency_band_hz,
            metadata: None,
            row_chunk: 8192,
            max_total_rank: 256,
            prior: None,
        }
    }
}

pub struct CurlCompleteFamily {
    pub model: AffineCoefficients,
    pub electric_rank: usize,
    pub magnetic_rank: usize,
    /// Row-major R factor (magnetic_rank x electric_rank).
    pub rfactor: Vec<f64>,
    pub metadata: Value,
    pub audit: Value,
}

fn primitive(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => true,
        Value::Array(a) => a.iter().all(primitive),
        Value::Object(_) => false,
    }
}

/// Recursive allowlist: only physical online-contract fields survive; every
/// other key (including nested certificates) is listed as invalidated. The
/// order follows the JSON map, which is the sorted key order in this crate.
fn filtered_metadata(
    incoming: Option<&Value>,
) -> Result<(Map<String, Value>, Vec<String>), String> {
    let mut evidence = Map::new();
    let mut invalidated = Vec::new();
    let Some(incoming) = incoming else {
        return Ok((evidence, invalidated));
    };
    let map = match incoming {
        Value::Object(m) => m,
        Value::Null => return Ok((evidence, invalidated)),
        _ => return Err("Projection metadata must be a JSON object".into()),
    };
    for (key, value) in map {
        let Some(contract_in) = value.as_object().filter(|_| key == "online_contract") else {
            invalidated.push(key.clone());
            continue;
        };
        let mut contract = Map::new();
        for (name, item) in contract_in {
            let path = format!("online_contract.{name}");
            if (name == "frequencies_hz" || name == "width_unit") && primitive(item) {
                contract.insert(name.clone(), item.clone());
            } else if let Some(fields) = item.as_object().filter(|_| name == "geometry") {
                let mut geometry = Map::new();
                for (field, physical) in fields {
                    if GEOMETRY_KEYS.contains(&field.as_str()) && primitive(physical) {
                        geometry.insert(field.clone(), physical.clone());
                    } else {
                        invalidated.push(format!("{path}.{field}"));
                    }
                }
                contract.insert(name.clone(), Value::Object(geometry));
            } else {
                invalidated.push(path);
            }
        }
        evidence.insert("online_contract".into(), Value::Object(contract));
    }
    Ok((evidence, invalidated))
}

fn sorted_eigenvalues(matrix: DMatrix<f64>) -> Result<Vec<f64>, String> {
    let eigen = SymmetricEigen::try_new(matrix, f64::EPSILON, 100_000)
        .ok_or("Symmetric eigenvalue decomposition did not converge")?;
    let mut values: Vec<f64> = eigen.eigenvalues.iter().copied().collect();
    if values.iter().any(|x| !x.is_finite()) {
        return Err("Nonfinite stiffness eigenvalue".into());
    }
    values.sort_by(f64::total_cmp);
    Ok(values)
}

/// Original `project_curl_complete_family`. `electric_basis` is row-major
/// (ne x re) in native fixed orthonormal coordinates.
pub fn project_curl_complete_family(
    op: &NativeOperator<'_>,
    law: &dyn CoefficientLaw,
    family_id: &str,
    electric_basis: &[f64],
    re: usize,
    options: Options<'_>,
    mut cancel: impl FnMut() -> bool,
) -> Result<CurlCompleteFamily, String> {
    let band = options.frequency_band_hz;
    let z0 = options.z0_ohm;
    if !band.iter().all(|x| x.is_finite())
        || !(0. < band[0] && band[0] < band[1])
        || !z0.is_finite()
        || z0 <= 0.
    {
        return Err("Explicit physical reference impedance and frequency band required".into());
    }
    op.validate()?;
    if op.z0 != z0 {
        return Err("Native descriptor reference impedance mismatch".into());
    }
    if let Some(prior) = &options.prior {
        if prior.model.z0() != z0 || prior.model.frequency_band_hz() != band {
            return Err("Prior physical reference impedance or frequency band mismatch".into());
        }
    }
    check(&mut cancel)?;
    let (ne, nh) = (op.ne, op.nh);
    if re == 0
        || re > ne.min(2048)
        || ne.checked_mul(re) != Some(electric_basis.len())
        || electric_basis.iter().any(|x| !x.is_finite())
    {
        return Err("Finite bounded native electric trial basis required".into());
    }
    if options.max_total_rank == 0 || 2 * re > options.max_total_rank {
        return Err("Curl-complete realization exceeds the declared total rank budget".into());
    }
    if options.row_chunk < re {
        return Err("Streaming row chunk must cover electric reduced order".into());
    }
    let ve = electric_basis;
    let mut gram = vec![0.; re * re];
    for row in ve.chunks_exact(re) {
        for i in 0..re {
            for k in 0..re {
                gram[i * re + k] += row[i] * row[k];
            }
        }
    }
    check(&mut cancel)?;
    if frobenius((0..re * re).map(|k| gram[k] - f64::from(k / re == k % re))) > 1e-8 {
        return Err("Electric basis must use native fixed orthonormal coordinates".into());
    }
    let knots = law.knots().to_vec();
    if knots.len() < 2 {
        return Err("Parameter knots must be strictly increasing".into());
    }
    let n = ne + nh;
    let mut mass = vec![0.; n];
    let mut loss = vec![0.; n];
    law.coefficients_into(knots[0], &mut mass, &mut loss)?;
    let mh = mass[ne..].to_vec();
    if mh.iter().any(|x| !x.is_finite() || *x <= 0.) {
        return Err("Positive fixed diagonal magnetic mass required".into());
    }
    if op.terminal[ne..].iter().any(|&x| x != 0.) {
        return Err("Magnetic-source elimination is not supported".into());
    }
    for &w in &knots {
        check(&mut cancel)?;
        law.coefficients_into(w, &mut mass, &mut loss)?;
        if mass[ne..] != mh[..] || loss[ne..].iter().any(|&x| x != 0.) {
            return Err(
                "Variable magnetic mass or magnetic loss requires a different formulation".into(),
            );
        }
    }
    // Row-streamed Householder QR; no tolerance-based deletion of any column.
    let mut rfactor = DMatrix::<f64>::zeros(0, re);
    let mut row = vec![0.; re];
    let mut lo = 0;
    while lo < nh {
        check(&mut cancel)?;
        let hi = (lo + options.row_chunk).min(nh);
        let mut joined = DMatrix::<f64>::zeros(rfactor.nrows() + hi - lo, re);
        joined.rows_mut(0, rfactor.nrows()).copy_from(&rfactor);
        for h in lo..hi {
            op.curl_row_times(h, ve, re, &mut row);
            let scale = mh[h].sqrt();
            for k in 0..re {
                let v = row[k] / scale;
                if !v.is_finite() {
                    return Err("Nonfinite native curl action".into());
                }
                joined[(rfactor.nrows() + h - lo, k)] = v;
            }
        }
        // LAPACK-convention Householder (scipy qr mode='r'); no truncation.
        rfactor = householder_r(joined);
        lo = hi;
    }
    let rh = rfactor.nrows();
    let rank = re + rh;
    let mut jr = vec![0.; rank * rank];
    for i in 0..rh {
        for k in 0..re {
            jr[(re + i) * rank + k] = -rfactor[(i, k)];
            jr[k * rank + re + i] = rfactor[(i, k)];
        }
    }
    let square = rank * rank;
    let mut masses = vec![0.; knots.len() * square];
    let mut losses = vec![0.; knots.len() * square];
    for (index, &w) in knots.iter().enumerate() {
        check(&mut cancel)?;
        law.coefficients_into(w, &mut mass, &mut loss)?;
        let mut mr = vec![0.; square];
        let mut rr = vec![0.; square];
        for i in 0..re {
            for k in 0..re {
                mr[i * rank + k] = gram[i * re + k];
            }
        }
        // Exact native support only: mass corrections relative to the identity
        // reference, and intrinsic loss; zero weights are skipped, not small ones.
        for (weights, shift, destination) in [(&mass, 1., &mut mr), (&loss, 0., &mut rr)] {
            let rows: Vec<usize> = (0..ne).filter(|&e| weights[e] - shift != 0.).collect();
            for (count, &e) in rows.iter().enumerate() {
                if count % options.row_chunk == 0 {
                    check(&mut cancel)?;
                }
                let w = weights[e] - shift;
                let v = &ve[e * re..(e + 1) * re];
                for i in 0..re {
                    for k in 0..re {
                        destination[i * rank + k] += v[i] * (w * v[k]);
                    }
                }
            }
        }
        for i in 0..rh {
            mr[(re + i) * rank + re + i] = 1.;
        }
        for i in 0..rank {
            for k in 0..rank {
                masses[index * square + i * rank + k] = (mr[i * rank + k] + mr[k * rank + i]) * 0.5;
                losses[index * square + i * rank + k] = (rr[i * rank + k] + rr[k * rank + i]) * 0.5;
            }
        }
    }
    let mut b = vec![0.; rank];
    for e in 0..ne {
        for i in 0..re {
            b[i] += ve[e * re + i] * op.terminal[e];
        }
    }
    let (mut evidence, invalidated) = filtered_metadata(options.metadata)?;
    let update = json!({"origin":"native_harp","electric_rank":re,"magnetic_rank":rh,
        "coefficient_law":"exact_piecewise_affine","coefficient_law_origin":"existing_native_family",
        "intrinsic_loss_excludes_source_termination":true,"fixed_coordinates":"reference_native_energy",
        "preparation_method":"native_curl_complete_electric_projection_streaming_QR",
        "magnetic_coordinate_representation":"implicit_thin_QR_range_of_Mh^-1/2_C_Ve",
        "magnetic_reconstruction":"separate native curl action from electric frequency state; old H basis invalid",
        "invalidated_prior_evidence":invalidated,
        "physical_convergence":{"status":"unqualified"},
        "curl_completion":{"full_native_curl_applied_before_magnetic_reduction":true,
            "independent_magnetic_POD_used":false,"singular_directions_truncated":false,
            "native_time_steps":0,"new_field_training_solves":0,
            "interpretation":"Exact magnetic stiffness within the supplied electric trial space, not a full-device error certificate"}});
    for (k, v) in update.as_object().unwrap() {
        evidence.insert(k.clone(), v.clone());
    }
    let model = AffineCoefficients::prepare_exact_piecewise_affine(
        CoefficientsInput {
            knots: &knots,
            masses: &masses,
            intrinsic_losses: &losses,
            skew: &jr,
            terminal: &b,
            z0,
            family_id,
            frequency_band_hz: band,
            full_dimension: n,
            accuracy_scope: "native_curl_complete_projection_unqualified",
        },
        ModelLimits::default(),
    )
    .map_err(|e| format!("Projected curl-complete family failed structural admission: {e:?}"))?;
    let new = rfactor.transpose() * &rfactor;
    let mut audit = json!({"electric_rank":re,"magnetic_auxiliary_rank":rh,
        "projected_native_stiffness_fro":new.norm(),
        "response_accuracy":"requires same-convention native verification",
        "omitted_large_basis_data":false,"prior_model_compared":false});
    if let Some(prior) = &options.prior {
        let p = prior.model;
        if p.family_id() != family_id || prior.electric_rank != Some(re) || p.rank() < re {
            return Err(
                "Prior stiffness audit requires the same native family and electric basis".into(),
            );
        }
        let pn = p.rank();
        let mut pm = vec![0.; pn * pn];
        let mut pr = vec![0.; pn * pn];
        p.assemble_into(knots[0], &mut pm, &mut pr)
            .map_err(|e| format!("{e:?}"))?;
        let pc = DMatrix::from_fn(pn - re, re, |i, k| -p.skew()[(re + i) * pn + k]);
        for (index, &knot) in knots.iter().enumerate() {
            p.assemble_into(knot, &mut pm, &mut pr)
                .map_err(|e| format!("{e:?}"))?;
            for (old, new_block) in [(&pm, &masses), (&pr, &losses)] {
                let mut diff = 0f64;
                let mut size = 0f64;
                for i in 0..re {
                    for k in 0..re {
                        let o = old[i * pn + k];
                        diff = diff.hypot(o - new_block[index * square + i * rank + k]);
                        size = size.hypot(o);
                    }
                }
                if diff > 1e-10 * size.max(1.) {
                    return Err(
                        "Prior electric coefficient blocks differ: basis/coordinate binding failed"
                            .into(),
                    );
                }
            }
        }
        let bdiff = frobenius((0..re).map(|i| p.terminal()[i] - b[i]));
        if bdiff > 1e-10 * frobenius(b[..re].iter().copied()).max(1.) {
            return Err("Prior electric port differs: basis/coordinate binding failed".into());
        }
        p.assemble_into(knots[0], &mut pm, &mut pr)
            .map_err(|e| format!("{e:?}"))?;
        let mhh = DMatrix::from_fn(pn - re, pn - re, |i, k| pm[(re + i) * pn + re + k]);
        let solved = mhh
            .cholesky()
            .ok_or("Prior magnetic mass is not positive definite")?
            .solve(&pc);
        let old = pc.transpose() * solved;
        let gap = (&new - &old + new.transpose() - old.transpose()) * 0.5;
        let scale = new.norm().max(f64::MIN_POSITIVE);
        let eigenvalues = sorted_eigenvalues(gap.clone())?;
        if eigenvalues[0] < -1e-10 * scale {
            return Err(
                "Negative curl stiffness gap exceeds roundoff: native/basis binding is inconsistent"
                    .into(),
            );
        }
        let old_values = sorted_eigenvalues((&old + old.transpose()) * 0.5)?;
        let new_values = sorted_eigenvalues((&new + new.transpose()) * 0.5)?;
        let normalized: Vec<f64> = eigenvalues.iter().map(|x| x / scale).collect();
        let a = audit.as_object_mut().unwrap();
        for (k, v) in json!({"prior_model_compared":true,
            "prior_basis_binding":"caller must verify same electric basis and native row map",
            "relative_stiffness_gap":gap.norm()/scale,"stiffness_gap_fro":gap.norm(),
            "gap_eigenvalues":eigenvalues,"gap_eigenvalues_normalized":normalized,
            "old_stiffness_eigenvalues":old_values,"new_stiffness_eigenvalues":new_values,
            "minimum_gap_eigenvalue_normalized":eigenvalues[0]/scale,
            "maximum_gap_eigenvalue_normalized":eigenvalues[eigenvalues.len()-1]/scale})
        .as_object()
        .unwrap()
        {
            a.insert(k.clone(), v.clone());
        }
    }
    let mut r = Vec::with_capacity(rh * re);
    for i in 0..rh {
        for k in 0..re {
            r.push(rfactor[(i, k)]);
        }
    }
    Ok(CurlCompleteFamily {
        model,
        electric_rank: re,
        magnetic_rank: rh,
        rfactor: r,
        metadata: Value::Object(evidence),
        audit,
    })
}
