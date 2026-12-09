//! Opt-in real DC defect refinement. No source/coefficient/grid modification.
use super::operator::{AttemptBudget, Limits, ResidualMetrics, System};
use super::precision::Dd;
use super::{C, Result, require};
use serde_json::{Value, json};
pub const PROFILE: &str = "pcb-dc-double-double-defect-refinement/3";
pub const MAX_CORRECTIONS: usize = 6;
// Per RHS: seven field/residual pairs and six forcing/inner-field pairs,
// each component pair is sixteen bytes. Three RHS plus96N safety allowance.
pub const EXTRA_ARTIFACT_BYTES_PER_NODE: usize = 1344;
pub const OBSERVER: &str = "metaclaw.pcb-dd-boundary-material-work/2";
fn residual_json(metrics: &ResidualMetrics) -> Value {
    let mut v = metrics.json();
    v["method"] = json!("independent-fresh-DD-CSR-row-flux/1");
    v
}
fn real_system(a: &System) -> Result<()> {
    require(
        !a.gauge_transformed
            && a.diagonal
                .iter()
                .all(|v| v.im == 0. && v.re.is_finite() && v.re > 0.)
            && a.mass.iter().all(|v| *v == C::default())
            && a.edges.iter().all(|v| {
                v.g.im == 0.
                    && v.g.re.is_finite()
                    && v.g.re > 0.
                    && v.a < a.diagonal.len()
                    && v.b < a.diagonal.len()
            })
            && a.boundary.iter().all(|v| {
                v.g.im == 0.
                    && v.g.re.is_finite()
                    && v.g.re > 0.
                    && v.cell < a.diagonal.len()
                    && v.terminal < 4
            }),
        "unchanged finite realDC operator required",
    )
}

/// Fresh row incidence, not iterative apply/scatter or its recursive residual.
pub fn residual(a: &System, x: &[Dd], b: &[C]) -> Result<(Vec<Dd>, ResidualMetrics)> {
    real_system(a)?;
    require(
        x.len() == a.diagonal.len() && b.len() == x.len(),
        "DD residual dimension",
    )?;
    let mut incidence = vec![vec![]; x.len()];
    for (i, e) in a.edges.iter().enumerate() {
        incidence[e.a].push((false, i));
        incidence[e.b].push((false, i));
    }
    for (i, e) in a.boundary.iter().enumerate() {
        incidence[e.cell].push((true, i));
    }
    let (mut raw, mut rhs, mut scaled, mut srhs, mut maximum) = (0_f64, 0_f64, 0_f64, 0_f64, 0_f64);
    let mut out = Vec::with_capacity(x.len());
    for row in 0..x.len() {
        require(
            b[row].im == 0. && a.mass[row].im == 0. && a.diagonal[row].re > 0.,
            "realDD residual only",
        )?;
        let mut lhs = Dd::from(a.mass[row].re) * x[row];
        for &(boundary, index) in &incidence[row] {
            let term = if boundary {
                let e = &a.boundary[index];
                Dd::from(e.g.re) * x[row]
            } else {
                let e = &a.edges[index];
                let other = if e.a == row { e.b } else { e.a };
                Dd::from(e.g.re) * (x[row] - x[other])
            };
            lhs = (lhs + term).checked()?;
        }
        let r = (Dd::from(b[row].re) - lhs).checked()?;
        let error = r.abs();
        let d = a.diagonal[row].re;
        raw = raw.hypot(error);
        rhs = rhs.hypot(b[row].re);
        scaled = scaled.hypot(error / d);
        srhs = srhs.hypot(b[row].re / d);
        maximum = maximum.max(error / d);
        out.push(r);
    }
    let relative = |x: f64, y: f64| {
        if y > 0. {
            x / y
        } else if x == 0. {
            0.
        } else {
            f64::INFINITY
        }
    };
    let metrics = ResidualMetrics {
        unscaled_l2: raw,
        unscaled_rhs_l2: rhs,
        unscaled_relative: relative(raw, rhs),
        row_equilibrated_l2: scaled,
        row_equilibrated_relative: relative(scaled, srhs),
        maximum_scaled_row: maximum,
    };
    require(
        [raw, rhs, scaled, srhs, maximum]
            .iter()
            .all(|v| v.is_finite()),
        "nonfiniteDD residual",
    )?;
    Ok((out, metrics))
}
fn retain(limits: &Limits, name: &str, x: &[Dd]) -> Result<()> {
    for v in x {
        v.checked()?;
    }
    limits.field(
        name,
        &x.iter().map(|v| C::new(v.hi, v.lo)).collect::<Vec<_>>(),
    )
}
pub fn solve_rhs(
    a: &System,
    b: &[C],
    limits: &Limits,
    terminal: usize,
) -> Result<(Vec<Dd>, Value)> {
    let mut budget = AttemptBudget::new();
    let seed = a.precision_seed(b, limits, &mut budget)?;
    let mut x = seed.x.iter().map(|v| Dd::from(v.re)).collect::<Vec<_>>();
    let mut stages = vec![];
    for correction in 0..=MAX_CORRECTIONS {
        limits.check()?;
        let (r, metrics) = residual(a, &x, b)?;
        retain(
            limits,
            &format!("precision-rhs{terminal}-stage{correction}-field-hi-lo"),
            &x,
        )?;
        retain(
            limits,
            &format!("precision-rhs{terminal}-stage{correction}-residual-hi-lo"),
            &r,
        )?;
        stages.push(json!({"correction":correction,"total_attempted_iterations":budget.used,
            "independent_DD_residual":residual_json(&metrics),"final_equation_guards_accepted":metrics.passed()}));
        limits.record("precision-stage", stages.last().unwrap())?;
        // Do not accept on these necessary equation guards alone: the outer
        // controller requires all3 corrected fields and the independent goal.
        if correction == MAX_CORRECTIONS || r.iter().all(|v| v.hi == 0. && v.lo == 0.) {
            break;
        }
        let forcing = r.iter().map(|v| C::new(v.value(), 0.)).collect::<Vec<_>>();
        require(
            forcing.iter().all(|v| v.re.is_finite()) && forcing.iter().any(|v| v.re != 0.),
            "DD correction forcing underflow",
        )?;
        limits.field(
            &format!("precision-rhs{terminal}-stage{correction}-forcing"),
            &forcing,
        )?;
        let result = a.precision_linear(&forcing, limits, &mut budget, true);
        limits.field(
            &format!("precision-rhs{terminal}-stage{correction}-inner-last-field"),
            &budget.last_field,
        )?;
        limits.record("precision-inner",&json!({"terminal":terminal,"correction":correction+1,"forcing_eta":0.01,
            "total_attempted_iterations":budget.used,"final_original_equation_qualification_claimed":false,
            "fresh_inner_f64_residual":result.as_ref().ok().map(|s|s.fresh.json()),
            "achieved_correction_forcing_relative":result.as_ref().ok().map(|s|s.fresh.unscaled_relative),
            "inner_iterations":result.as_ref().ok().map(|s|s.iterations),
            "status":result.as_ref().map(|_|"completed").map_err(|v|v.as_str())}))?;
        let update = result?;
        for (value, delta) in x.iter_mut().zip(update.x) {
            *value = (*value + Dd::from(delta.re)).checked()?;
        }
    }
    let (_, fresh) = residual(a, &x, b)?;
    require(fresh.passed(), "finalDD original3 equation guards failed")?;
    Ok((
        x,
        json!({"stages":stages,"total_attempted_iterations":budget.used,"max_total_iterations":5000,
        "maximum_corrections":MAX_CORRECTIONS,"fresh_final_DD_residual":residual_json(&fresh),"raw_encoding":"c64 pairs interpreted as realfield hi,lo; NOT complex physical field"}),
    ))
}
fn field_mode(fields: &[Vec<Dd>], cell: usize, mode: usize) -> Dd {
    let mut v = Dd::from(super::dc_observers::Q[3][mode]);
    for (i, f) in fields.iter().enumerate() {
        v = v + Dd::from(super::dc_observers::FACTOR[mode])
            * Dd::from(super::dc_observers::INTEGER[mode][i])
            * f[cell];
    }
    v
}
fn gradient(
    fields: &[Vec<Dd>],
    cell: usize,
    other: Option<usize>,
    terminal: usize,
    mode: usize,
) -> Dd {
    let mut v = Dd::default();
    for (i, f) in fields.iter().enumerate() {
        v = v + Dd::from(super::dc_observers::INTEGER[mode][i])
            * (f[cell] - other.map_or(Dd::from(if i == terminal { 1. } else { 0. }), |j| f[j]));
    }
    Dd::from(super::dc_observers::FACTOR[mode]) * v
}
fn material_product(g: f64, left: Dd, right: Dd) -> Dd {
    Dd::from(g) * (left * right)
}
pub fn observe_raw(a: &System, fields: &[Vec<Dd>], shares: &[f64]) -> Result<Value> {
    real_system(a)?;
    require(
        fields.len() == 3
            && fields
                .iter()
                .all(|f| f.len() == a.diagonal.len() && f.iter().all(|v| v.checked().is_ok()))
            && shares.len() == a.edges.len()
            && shares
                .iter()
                .all(|v| v.is_finite() && (0. ..=1.).contains(v))
            && a.mass.iter().all(|v| *v == C::default())
            && !a.gauge_transformed,
        "bound realDC DD fields/shares required",
    )?;
    let [mut cu, mut diel, mut total, mut work, mut volume] = [[[Dd::default(); 3]; 3]; 5];
    let mut currents = [[Dd::default(); 3]; 4];
    let mut rows = vec![[Dd::default(); 3]; a.diagonal.len()];
    for (e, share) in a.edges.iter().zip(shares) {
        let d = std::array::from_fn::<_, 3, _>(|m| gradient(fields, e.a, Some(e.b), 0, m));
        for m in 0..3 {
            let flux = Dd::from(e.g.re) * d[m];
            rows[e.a][m] = rows[e.a][m] + flux;
            rows[e.b][m] = rows[e.b][m] - flux;
        }
        for i in 0..3 {
            for j in 0..3 {
                let p = material_product(e.g.re, d[i], d[j]);
                total[i][j] = total[i][j] + p;
                cu[i][j] = cu[i][j] + p * Dd::from(*share);
                diel[i][j] = diel[i][j] + p * (Dd::from(1.) - Dd::from(*share));
            }
        }
    }
    for e in &a.boundary {
        let d = std::array::from_fn::<_, 3, _>(|m| gradient(fields, e.cell, None, e.terminal, m));
        for j in 0..3 {
            let flux = Dd::from(e.g.re) * d[j];
            rows[e.cell][j] = rows[e.cell][j] + flux;
            currents[e.terminal][j] = currents[e.terminal][j] - flux;
            for i in 0..3 {
                work[i][j] = work[i][j] - Dd::from(super::dc_observers::Q[e.terminal][i]) * flux;
                let p = material_product(e.g.re, d[i], d[j]);
                cu[i][j] = cu[i][j] + p;
                total[i][j] = total[i][j] + p;
            }
        }
    }
    for (cell, r) in rows.iter().enumerate() {
        for (i, row) in volume.iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value = *value + field_mode(fields, cell, i) * r[j];
            }
        }
    }
    let mut checks = vec![];
    let (mut green, mut scale) = (0_f64, 0_f64);
    for i in 0..3 {
        let defect = (work[i][i] - total[i][i]).abs();
        let tolerance = 1e-8 * work[i][i].abs().max(1e-12);
        checks.push(json!({"mode":i,"boundary_work_W":work[i][i].value(),"material_energy_W":total[i][i].value(),
            "defect_W":defect,"tolerance_W":tolerance,"accepted":defect<=tolerance}));
        for j in 0..3 {
            green = green.hypot((total[i][j] - work[i][j] - volume[i][j]).checked()?.abs());
            scale = scale.hypot(total[i][j].checked()?.value());
        }
    }
    let raw = |m: [[Dd; 3]; 3]| m.map(|r| r.map(Dd::raw));
    let values = |m: [[Dd; 3]; 3]| m.map(|r| r.map(Dd::value));
    for m in [&cu, &diel, &total, &work, &volume] {
        for v in m.iter().flatten() {
            v.checked()?;
        }
    }
    // One rounding for the legacy signed spectral observer; never replace
    // the retained DD Grams by these display/spectral matrices.
    let copper = values(cu);
    let dielectric = values(diel);
    let energy = values(total);
    Ok(json!({"observer_id":OBSERVER,
        "terminal_order":["signal_left","signal_right","ground_left","ground_right"],
        "mode_order":["signal-longitudinal-odd","ground-longitudinal-odd","signal-ground-common-even"],
        "terminal_mode_columns_V":super::dc_observers::Q,
        "gradient_integer_coefficients_from_first3_unit_fields":super::dc_observers::INTEGER,
        "gradient_factors":super::dc_observers::FACTOR,
        "copper_Gram_hi_lo_S":raw(cu),"dielectric_Gram_hi_lo_S":raw(diel),
        "total_Gram_hi_lo_S":raw(total),"boundary_work_Gram_hi_lo_S":raw(work),"volume_residual_work_Gram_hi_lo_S":raw(volume),
        "total_energy_Gram_S":energy,"copper_energy_Gram_S":copper,"dielectric_energy_Gram_S":dielectric,
        "spectral_status":"not_evaluated_raw_only",
        "bilinear_product_arithmetic":"canonical DD multiplication; g*(di*dj); every entry independently accumulated",
        "spectral_input_arithmetic":"DDGram rounded once; original signed fixed12Jacobi/no-threshold/no-clipping observer",
        "terminal_mode_currents_hi_lo_A":currents.map(|r|r.map(Dd::raw)),"diagonal_energy_gates":checks,
        "green_identity_defect_Frobenius_W":green,"full_matrix_tolerance_W":1e-8*scale.max(1e-12),
        "all_energy_gates_accepted":checks.iter().all(|v|v["accepted"]==true)&&green<=1e-8*scale.max(1e-12),
        "raw_signed_values_retained":true,"physical_qualified":false}))
}

fn enrich_spectra(mut observed: Value) -> Result<Value> {
    for (field, spectrum) in [
        ("copper_energy_Gram_S", "copper_spectrum"),
        ("dielectric_energy_Gram_S", "dielectric_spectrum"),
        ("total_energy_Gram_S", "total_energy_spectrum"),
    ] {
        let matrix: [[f64; 3]; 3] =
            serde_json::from_value(observed[field].clone()).map_err(|e| e.to_string())?;
        observed[spectrum] =
            super::dc_observers::spectrum(matrix).map_err(|e| format!("{spectrum}: {e}"))?;
    }
    observed["spectral_status"] = json!("strict_spectra_evaluated");
    Ok(observed)
}
#[cfg(test)]
fn observe(a: &System, fields: &[Vec<Dd>], shares: &[f64]) -> Result<Value> {
    enrich_spectra(observe_raw(a, fields, shares)?)
}
fn retain_and_enrich(raw: Value, limits: &Limits) -> Result<Value> {
    limits.record("precision-raw-observers", &raw)?;
    let observed = enrich_spectra(raw);
    limits.record(
        "precision-spectrum-status",
        &json!({"observer_id":OBSERVER,
        "status":observed.as_ref().map(|_|"strict_spectra_evaluated").map_err(|v|v.as_str())}),
    )?;
    observed
}

/// Original four-terminal tests, evaluated from corrected fields before rounding.
fn full_terminal(a: &System, fields: &[Vec<Dd>], shares: &[f64]) -> Result<(Value, [[Dd; 4]; 4])> {
    let mut f = fields.to_vec();
    f.push(
        (0..a.diagonal.len())
            .map(|k| Dd::from(1.) - fields.iter().fold(Dd::default(), |s, v| s + v[k]))
            .collect(),
    );
    let [mut k, mut cu, mut diel] = [[[Dd::default(); 4]; 4]; 3];
    for (e, share) in a.edges.iter().zip(shares) {
        for i in 0..4 {
            for j in 0..4 {
                let p = material_product(e.g.re, f[i][e.a] - f[i][e.b], f[j][e.a] - f[j][e.b]);
                cu[i][j] = cu[i][j] + p * Dd::from(*share);
                diel[i][j] = diel[i][j] + p * (Dd::from(1.) - Dd::from(*share));
            }
        }
    }
    for e in &a.boundary {
        for j in 0..4 {
            let d = f[j][e.cell] - Dd::from(if e.terminal == j { 1. } else { 0. });
            k[e.terminal][j] = k[e.terminal][j] - Dd::from(e.g.re) * d;
            for i in 0..4 {
                let di = f[i][e.cell] - Dd::from(if e.terminal == i { 1. } else { 0. });
                cu[i][j] = cu[i][j] + material_product(e.g.re, di, d);
            }
        }
    }
    let (mut scale, mut symmetry, mut kcl, mut material) = (0_f64, 0_f64, 0_f64, 0_f64);
    for i in 0..4 {
        let mut column = Dd::default();
        for j in 0..4 {
            k[i][j].checked()?;
            cu[i][j].checked()?;
            diel[i][j].checked()?;
            scale = scale.hypot(k[i][j].value());
            symmetry = symmetry.hypot((k[i][j] - k[j][i]).abs());
            material = material.hypot((cu[i][j] + diel[i][j] - k[i][j]).abs());
            column = column + k[j][i];
        }
        kcl = kcl.hypot(column.value());
    }
    require(scale > 0. && scale.is_finite(), "DD terminal scale")?;
    let matrix = nalgebra::Matrix4::from_fn(|i, j| k[i][j].value());
    let eig = matrix.symmetric_eigen().eigenvalues;
    let accepted = symmetry / scale <= 1e-10
        && kcl / scale <= 1e-10
        && material <= 1e-8 * scale
        && eig.iter().all(|v| v.is_finite() && *v >= -1e-10 * scale);
    Ok((
        json!({"conductance_hi_lo_S":k.map(|r|r.map(Dd::raw)),"copper_hi_lo_S":cu.map(|r|r.map(Dd::raw)),
        "conductance_S":k.map(|r|r.map(Dd::value)),"copper_dissipation_S":cu.map(|r|r.map(Dd::value)),"dielectric_dissipation_S":diel.map(|r|r.map(Dd::value)),
        "dielectric_hi_lo_S":diel.map(|r|r.map(Dd::raw)),"relative_reciprocity":symmetry/scale,
        "relative_KCL":kcl/scale,"full_material_matrix_defect_S":material,"full_material_matrix_tolerance_S":1e-8*scale,
        "raw_eigenvalues_S":eig.as_slice(),"all_original_full_terminal_guards_accepted":accepted}),
        k,
    ))
}

fn solve3(mut a: [[Dd; 3]; 3], mut b: [Dd; 3]) -> Result<[Dd; 3]> {
    for col in 0..3 {
        let mut pivot = col;
        for row in col + 1..3 {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        require(
            a[pivot][col].checked()?.abs() > 0.,
            "singularDD gauge reduction; no pivot floor",
        )?;
        a.swap(pivot, col);
        b.swap(pivot, col);
        let pivot_row = a[col];
        for row in col + 1..3 {
            let factor = (a[row][col] / a[col][col]).checked()?;
            for (value, pivot) in a[row][col..].iter_mut().zip(&pivot_row[col..]) {
                *value = (*value - factor * *pivot).checked()?;
            }
            b[row] = (b[row] - factor * b[col]).checked()?;
        }
    }
    let mut x = [Dd::default(); 3];
    for i in (0..3).rev() {
        let mut r = b[i];
        for j in i + 1..3 {
            r = r - a[i][j] * x[j];
        }
        x[i] = (r / a[i][i]).checked()?;
    }
    Ok(x)
}
fn small_residual<const N: usize>(a: &[[Dd; N]; N], x: &[Dd; N], b: &[Dd; N]) -> Result<Value> {
    let (mut raw, mut rhs, mut scaled, mut srhs, mut maximum) = (0_f64, 0_f64, 0_f64, 0_f64, 0_f64);
    for i in 0..N {
        let mut value = Dd::default();
        for j in 0..N {
            value = value + a[i][j] * x[j];
        }
        let e = (b[i] - value).checked()?.abs();
        let d = a[i][i].checked()?.abs();
        require(d > 0., "singularDD reduction diagonal")?;
        raw = raw.hypot(e);
        rhs = rhs.hypot(b[i].value());
        scaled = scaled.hypot(e / d);
        srhs = srhs.hypot(b[i].value() / d);
        maximum = maximum.max(e / d);
    }
    require(
        rhs > 0.
            && srhs > 0.
            && [raw, rhs, scaled, srhs, maximum]
                .iter()
                .all(|v| v.is_finite()),
        "nonfiniteDD reduction residual",
    )?;
    let r = ResidualMetrics {
        unscaled_l2: raw,
        unscaled_rhs_l2: rhs,
        unscaled_relative: raw / rhs,
        row_equilibrated_l2: scaled,
        row_equilibrated_relative: scaled / srhs,
        maximum_scaled_row: maximum,
    };
    require(
        r.passed(),
        "DD physicalport reduction original3 equation guards failed",
    )?;
    let mut value = r.json();
    value["method"] = json!("independent-DD-small-matrix-row-residual/1");
    Ok(value)
}
fn paired_y(k: [[Dd; 4]; 4], control: bool) -> Result<Value> {
    for v in k.iter().flatten() {
        v.checked()?;
    }
    if control {
        return Ok(
            json!({"Y_S":null,"Y_hi_lo_S":null,"reason":"exact source-owned zero-substrate control; no singular gauge inverse attempted"}),
        );
    }
    let a = std::array::from_fn::<_, 3, _>(|i| std::array::from_fn(|j| k[i][j]));
    let b = [
        [Dd::from(1.), Dd::default(), Dd::from(-1.)],
        [Dd::default(), Dd::from(1.), Dd::default()],
    ];
    let x = [solve3(a, b[0])?, solve3(a, b[1])?];
    let equations = [
        small_residual(&a, &x[0], &b[0])?,
        small_residual(&a, &x[1], &b[1])?,
    ];
    let z = std::array::from_fn::<_, 2, _>(|i| {
        std::array::from_fn::<_, 2, _>(|j| (0..3).fold(Dd::default(), |s, r| s + b[i][r] * x[j][r]))
    });
    let det = (z[0][0] * z[1][1] - z[0][1] * z[1][0]).checked()?;
    require(
        det.abs() > 0.,
        "singularDD differentialport impedance; no regularization",
    )?;
    let y = [
        [z[1][1] / det, -z[0][1] / det],
        [-z[1][0] / det, z[0][0] / det],
    ];
    for v in y.iter().flatten() {
        v.checked()?;
    }
    let inverse = [
        small_residual(&z, &[y[0][0], y[1][0]], &[Dd::from(1.), Dd::default()])?,
        small_residual(&z, &[y[0][1], y[1][1]], &[Dd::default(), Dd::from(1.)])?,
    ];
    Ok(
        json!({"Y_S":y.map(|r|r.map(Dd::value)),"Y_hi_lo_S":y.map(|r|r.map(Dd::raw)),"Z_hi_lo_ohm":z.map(|r|r.map(Dd::raw)),
        "gauge_terminal":"ground_right","terminal_order":["signal_left","signal_right","ground_left","ground_right"],
        "B_reduced_rows":[[1,0],[0,1],[-1,0]],"B_full_rows":[[1,0],[0,1],[-1,0],[0,-1]],
        "gauge_solution_columns_hi_lo_V":x.map(|r|r.map(Dd::raw)),"equation_residuals":equations,"inverse_residuals":inverse,
        "arithmetic":"DDpartialpivot3x3 solves,2x2inverse; originalB/gauge; no shift/pivotfloor/averaging/regularization"}),
    )
}

pub fn solve(a: &System, shares: &[f64], control: bool, limits: &Limits) -> Result<Value> {
    let forecast = limits.precision_preflight(a)?;
    limits.record("precision-preflight", &forecast)?;
    let mut fields = vec![];
    let mut solves = vec![];
    for terminal in 0..3 {
        let mut voltage = [C::default(); 4];
        voltage[terminal] = C::new(1., 0.);
        limits.voltage(&voltage);
        let (x, report) = solve_rhs(a, &a.rhs(&voltage), limits, terminal)?;
        fields.push(x);
        solves.push(report);
    }
    let observed = retain_and_enrich(observe_raw(a, &fields, shares)?, limits)?;
    let (terminal, k) = full_terminal(a, &fields, shares)?;
    let rounded = fields
        .iter()
        .map(|f| f.iter().map(|v| C::new(v.value(), 0.)).collect())
        .collect::<Vec<Vec<C>>>();
    let old = super::dc_boundary::observe(a, &rounded, shares)?;
    limits.record("precision-final-observers",&json!({"direct_DD_observers":observed,"full_terminal_DD":terminal,"rounded_field_observers":old,"old_failures_reclassified":false}))?;
    require(
        observed["all_energy_gates_accepted"] == true,
        "DD independent boundary/material goal failed",
    )?;
    require(
        terminal["all_original_full_terminal_guards_accepted"] == true,
        "DD original full terminal guards failed",
    )?;
    if !control {
        require(
            observed["dielectric_energy_Gram_S"][2][2]
                .as_f64()
                .is_some_and(|v| v > 0.),
            "nonzeroDD leakage missing",
        )?;
    }
    let interface = paired_y(k, control);
    limits.record("precision-port-reduction",&json!({"status":interface.as_ref().map(|_|"completed").map_err(|s|s.as_str()),"reduction":interface.as_ref().ok()}))?;
    let port = interface?;
    Ok(
        json!({"precision_schema":"metaclaw.pcb-dc-hi-lo-fields/1","profile":PROFILE,"unknowns":a.diagonal.len(),
        "solves":solves,"direct_DD_observers":observed,"full_terminal_DD":terminal,"rounded_field_observers":old,"forecast":forecast,
        "conductance_S":terminal["conductance_S"],"copper_dissipation_S":terminal["copper_dissipation_S"],"dielectric_dissipation_S":terminal["dielectric_dissipation_S"],
        "paired_current_port_Y_S":port["Y_S"],"paired_current_port_Y_hi_lo_S":port["Y_hi_lo_S"],"paired_current_reduction":port,
        "old_failures_reclassified":false,"physical_qualified":false}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_bilinear_entries_retain_signed_cross_and_analytic_weak_energy() {
        let left = Dd {
            hi: 2_f64.powi(-30),
            lo: 2_f64.powi(-90),
        };
        let right = Dd {
            hi: 2_f64.powi(20),
            lo: -2_f64.powi(-40),
        };
        // Exact dyadic cross: g(di*dj)=2^10-2^-110 for g=2^20.
        assert_eq!(
            material_product(2_f64.powi(20), left, right)
                .checked()
                .unwrap()
                .raw(),
            [2_f64.powi(10), -2_f64.powi(-110)]
        );
        assert_eq!(
            material_product(2_f64.powi(20), left, -right)
                .checked()
                .unwrap()
                .raw(),
            [-2_f64.powi(10), 2_f64.powi(-110)]
        );
        assert_eq!(
            material_product(
                2_f64.powi(20),
                Dd::from(2_f64.powi(-40)),
                Dd::from(2_f64.powi(-40))
            )
            .raw(),
            [2_f64.powi(-60), 0.]
        );
        let mut a = System::new(1);
        for terminal in 0..4 {
            a.boundary(0, terminal, C::new((terminal + 1) as f64, 0.))
                .unwrap();
        }
        let fields = vec![
            vec![Dd {
                hi: 1.3509432904214902,
                lo: -9.078198862911358e-17,
            }],
            vec![Dd {
                hi: 1.8894310116572677,
                lo: 8.838480679140157e-17,
            }],
            vec![Dd {
                hi: -0.25,
                lo: 2_f64.powi(-70),
            }],
        ];
        let observed = observe(&a, &fields, &[]).unwrap();
        for name in [
            "copper_Gram_hi_lo_S",
            "dielectric_Gram_hi_lo_S",
            "total_Gram_hi_lo_S",
        ] {
            for i in 0..3 {
                for j in 0..3 {
                    assert_eq!(observed[name][i][j], observed[name][j][i]);
                }
            }
        }
        assert_ne!(observed["copper_energy_Gram_S"][0][1], json!(0.));
        assert_eq!(observed["spectral_status"], "strict_spectra_evaluated");
    }
    #[test]
    fn raw_grams_and_strict_spectral_refusal_are_journaled_before_propagation() {
        let base = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap();
        let root = base.join(format!("pcb-dd3-spectral-refusal-{}", std::process::id()));
        let limits = Limits::new(5.)
            .unwrap()
            .diagnostics(&root, &json!({"synthetic_no_solve":true}), 64 << 20)
            .unwrap();
        let a = contrast();
        let fields = vec![vec![Dd::from(0.2), Dd::from(0.3)]; 3];
        let mut raw = observe_raw(&a, &fields, &[0.]).unwrap();
        // Deliberate bad input still hits the ORIGINAL strict symmetry gate.
        raw["copper_energy_Gram_S"][0][1] =
            json!(raw["copper_energy_Gram_S"][0][1].as_f64().unwrap() + 0.125);
        assert!(
            retain_and_enrich(raw.clone(), &limits)
                .unwrap_err()
                .contains("finite symmetric bilinear Gram")
        );
        let files = std::fs::read_dir(&root)
            .unwrap()
            .map(|v| v.unwrap().path())
            .collect::<Vec<_>>();
        let original = files
            .iter()
            .find(|p| p.to_string_lossy().contains("precision-raw-observers"))
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&std::fs::read(original).unwrap()).unwrap(),
            raw
        );
        let status = files
            .iter()
            .find(|p| p.to_string_lossy().contains("precision-spectrum-status"))
            .unwrap();
        assert!(
            std::fs::read_to_string(status)
                .unwrap()
                .contains("finite symmetric bilinear Gram")
        );
        let metadata_bytes =
            std::fs::metadata(original).unwrap().len() + std::fs::metadata(status).unwrap().len();
        println!("new raw/spectrum journal metadata bytes={metadata_bytes}; unchanged8MiBreserve");
        assert!(metadata_bytes < 8 << 20);
        let resolved = root.canonicalize().unwrap();
        assert_eq!(resolved.parent(), Some(base.as_path()));
        std::fs::remove_dir_all(resolved).unwrap();
    }
    fn contrast() -> System {
        let mut a = System::new(2);
        a.edge(0, 1, C::new(1.3, 0.)).unwrap();
        for t in 0..4 {
            a.boundary(t / 2, t, C::new(2_f64.powi(40), 0.)).unwrap();
        }
        a
    }
    #[test]
    fn actual_corrected_solve_closes_analytic_weak_goal_and_lost_lo_fails() {
        let a = contrast();
        let limits = Limits::new(5.).unwrap();
        let mut fields = vec![];
        for t in 0..3 {
            let mut v = [C::default(); 4];
            v[t] = C::new(1., 0.);
            let b = a.rhs(&v);
            let (x, r) = solve_rhs(&a, &b, &limits, t).unwrap();
            assert_eq!(
                r["fresh_final_DD_residual"]["all_three_frozen_guards_pass"],
                true
            );
            fields.push(x);
        }
        let good = observe(&a, &fields, &[0.]).unwrap();
        assert_eq!(good["all_energy_gates_accepted"], true);
        // Independent closed-form work in a well-conditioned f64 order;
        // the DD implementation is not used as its own arithmetic oracle.
        let exact = 1.3 / (1. + 1.3 / 2_f64.powi(40));
        let actual = good["diagonal_energy_gates"][2]["boundary_work_W"]
            .as_f64()
            .unwrap();
        assert!((actual - exact).abs() / exact < 1e-12);
        assert!(fields.iter().flatten().any(|v| v.lo != 0.));
        let rounded = fields
            .iter()
            .map(|f| f.iter().map(|v| C::new(v.value(), 0.)).collect())
            .collect::<Vec<Vec<C>>>();
        assert_eq!(
            super::super::dc_boundary::observe(&a, &rounded, &[0.]).unwrap()["diagonal_energy_gates"]
                [2]["accepted"],
            false
        );
        for (t, f) in rounded.iter().enumerate() {
            let mut v = [C::default(); 4];
            v[t] = C::new(1., 0.);
            assert!(a.residual(f, &a.rhs(&v)).passed());
        }
        assert_eq!(
            full_terminal(&a, &fields, &[0.]).unwrap().0["all_original_full_terminal_guards_accepted"],
            true
        );
    }
    #[test]
    fn all_three_signed_spectra_and_exact_physical_basis_are_explicit() {
        let a = contrast();
        let mut fields = vec![];
        let limits = Limits::new(5.).unwrap();
        for t in 0..3 {
            let mut v = [C::default(); 4];
            v[t] = C::new(1., 0.);
            fields.push(solve_rhs(&a, &a.rhs(&v), &limits, t).unwrap().0);
        }
        let value = observe(&a, &fields, &[0.]).unwrap();
        assert_eq!(
            value["terminal_mode_columns_V"],
            json!(super::super::dc_observers::Q)
        );
        assert_eq!(
            value["terminal_order"],
            json!(["signal_left", "signal_right", "ground_left", "ground_right"])
        );
        assert_eq!(value["mode_order"].as_array().unwrap().len(), 3);
        for name in [
            "copper_spectrum",
            "dielectric_spectrum",
            "total_energy_spectrum",
        ] {
            let spectrum = &value[name];
            assert_eq!(spectrum["eigenvalues_S"].as_array().unwrap().len(), 3);
            assert_eq!(spectrum["negative_values_retained"], true);
            assert!(
                spectrum["raw_eigen_residual_Frobenius_S"]
                    .as_f64()
                    .unwrap()
                    .is_finite()
            );
            assert!(
                spectrum["raw_orthogonality_defect_Frobenius"]
                    .as_f64()
                    .unwrap()
                    .is_finite()
            );
        }
        let signed =
            super::super::dc_observers::spectrum([[1., 0., 0.], [0., 2., 0.], [0., 0., -1e-20]])
                .unwrap();
        assert_eq!(signed["eigenvalues_S"][0], -1e-20);
        assert_eq!(value["copper_Gram_hi_lo_S"].as_array().unwrap().len(), 3);
    }
    #[test]
    fn true_residual_rejects_coefficient_field_and_complex_mutations() {
        let mut a = contrast();
        let b = a.rhs(&[C::new(1., 0.), C::default(), C::default(), C::default()]);
        let (x, _) = solve_rhs(&a, &b, &Limits::new(5.).unwrap(), 0).unwrap();
        assert!(residual(&a, &x, &b).unwrap().1.passed());
        let mut wrong = x.clone();
        wrong[0] = wrong[0] + Dd::from(1e-5);
        assert!(!residual(&a, &wrong, &b).unwrap().1.passed());
        a.edges[0].g.im = 1.;
        assert!(residual(&a, &x, &b).is_err());
    }
    #[test]
    fn physical_differential_port_reduction_matches_independent_resistor_network_and_refuses_singular_gauge()
     {
        let a = contrast();
        let limits = Limits::new(5.).unwrap();
        let mut fields = vec![];
        for t in 0..3 {
            let mut v = [C::default(); 4];
            v[t] = C::new(1., 0.);
            fields.push(solve_rhs(&a, &a.rhs(&v), &limits, t).unwrap().0);
        }
        let (_, k) = full_terminal(&a, &fields, &[0.]).unwrap();
        let p = paired_y(k, false).unwrap();
        assert_eq!(p["gauge_terminal"], "ground_right");
        assert_eq!(p["B_reduced_rows"], json!([[1, 0], [0, 1], [-1, 0]]));
        let get = |i: usize, j: usize| {
            let v = &p["Y_hi_lo_S"][i][j];
            Dd {
                hi: v[0].as_f64().unwrap(),
                lo: v[1].as_f64().unwrap(),
            }
            .checked()
            .unwrap()
        };
        // Independent star-network impedances: Zii=1/leak+2/g, Zij=1/leak.
        let common = (get(0, 0) + get(0, 1)).value();
        let exact_common = 0.5 * 1.3 / (1. + 1.3 / 2_f64.powi(40));
        assert!((common - exact_common).abs() / exact_common < 1e-10);
        assert!(((get(0, 0) - get(0, 1)).value() / (2_f64.powi(40) / 2.) - 1.).abs() < 1e-10);
        for name in ["equation_residuals", "inverse_residuals"] {
            for r in p[name].as_array().unwrap() {
                assert_eq!(r["all_three_frozen_guards_pass"], true);
            }
        }
        assert!(paired_y([[Dd::default(); 4]; 4], false).is_err());
        assert_eq!(paired_y(k, true).unwrap()["Y_S"], Value::Null);
    }
    #[test]
    fn shared_iteration_budget_counts_failure_and_limits_never_reset() {
        let a = contrast();
        let b = a.rhs(&[C::new(1., 0.), C::default(), C::default(), C::default()]);
        let mut budget = AttemptBudget::new();
        budget.used = 5000;
        assert!(
            a.precision_linear(&b, &Limits::new(5.).unwrap(), &mut budget, true)
                .is_err()
        );
        assert_eq!(budget.used, 5000);
        let mut budget = AttemptBudget::new();
        let mut broken = System::new(1);
        broken.mass[0] = C::new(-1., 0.);
        broken.diagonal[0] = C::new(1., 0.);
        assert!(
            broken
                .precision_linear(
                    &[C::new(1., 0.)],
                    &Limits::new(5.).unwrap(),
                    &mut budget,
                    true
                )
                .is_err()
        );
        assert_eq!(budget.used, 1);
        let mut one = System::new(1);
        one.boundary(0, 0, C::new(1., 0.)).unwrap();
        let mut total = AttemptBudget::new();
        total.used = 4999;
        assert!(
            one.precision_linear(
                &[C::new(1., 0.)],
                &Limits::new(5.).unwrap(),
                &mut total,
                true
            )
            .is_ok()
        );
        assert_eq!(total.used, 5000);
        assert!(
            one.precision_linear(
                &[C::new(1., 0.)],
                &Limits::new(5.).unwrap(),
                &mut total,
                true
            )
            .is_err()
        );
        assert_eq!(total.used, 5000);
        assert!(
            (Dd::from(f64::MIN_POSITIVE) * Dd::from(0.1))
                .checked()
                .is_err()
        );
    }
    #[test]
    fn raw_complete_hi_lo_and_early_artifact_refusal_preserve_old_phi() {
        let base = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap();
        let root = base.join(format!("pcb-dd-source-test-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let a = contrast();
        let refusal = Limits::new(5.)
            .unwrap()
            .diagnostics(&root.join("refused"), &json!({"analytic":true}), 8192)
            .unwrap();
        assert!(refusal.precision_preflight(&a).is_err());
        assert_eq!(std::fs::read_dir(root.join("refused")).unwrap().count(), 1);
        let limits = Limits::new(5.)
            .unwrap()
            .diagnostics(&root.join("accepted"), &json!({"analytic":true}), 64 << 20)
            .unwrap();
        assert!(solve(&a, &[0.], false, &limits).is_ok());
        let mut old = 0;
        let mut new = 0;
        let mut nonzero_low = false;
        for entry in std::fs::read_dir(root.join("accepted")).unwrap() {
            let p = entry.unwrap().path();
            let name = p.file_name().unwrap().to_string_lossy();
            if name.starts_with("solve") && name.ends_with("-field.c64") {
                old += 1;
            }
            if name.contains("field-hi-lo.c64") {
                new += 1;
                let raw = std::fs::read(p).unwrap();
                let f = super::super::precision::decode_raw(&raw, 2).unwrap();
                nonzero_low |= f.iter().any(|v| v.lo != 0.);
                assert!(super::super::precision::decode_raw(&raw[..16], 2).is_err());
            }
        }
        assert_eq!(old, 3);
        assert!(new >= 3 && nonzero_low);
        std::fs::remove_dir_all(root).unwrap();
    }
}
