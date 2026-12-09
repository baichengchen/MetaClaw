use super::*;
use num_complex::Complex64 as Z;
use std::collections::{BTreeMap, VecDeque};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Comparison {
    pub schema: String,
    pub native_cases: [Contract; 3],
    pub hb_readback: PathBuf,
    pub pss_readback: PathBuf,
}
fn num(v: &Value) -> Result<f64> {
    let x = v.as_f64().ok_or(Error::NonFinite)?;
    need(x.is_finite(), "finite observation")?;
    Ok(x)
}
fn vec(v: &Value, n: usize) -> Result<Vec<f64>> {
    let a = v.as_array().ok_or(Error::Dimension)?;
    need(a.len() == n, "exact complete observation dimension")?;
    a.iter().map(num).collect()
}
fn waves(v: &Value, n: usize) -> Result<Vec<Vec<f64>>> {
    let a = v.as_array().ok_or(Error::Dimension)?;
    need(a.len() == 35, "all35 states")?;
    a.iter().map(|v| vec(v, n)).collect()
}
fn abs(i: usize) -> f64 {
    if i == 29 {
        1e-8
    } else if i < 15 || (20..27).contains(&i) {
        1e-10
    } else {
        1e-12
    }
}
fn harmonic_abs(i: usize) -> f64 {
    if i < 15 || (20..27).contains(&i) {
        1e-13
    } else {
        abs(i)
    }
}
fn sum(v: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut c) = (0., 0.);
    for x in v {
        let y = x - c;
        let t = s + y;
        c = (t - s) - y;
        s = t;
    }
    s
}
fn fft(v: &[f64]) -> Vec<Z> {
    let mut z = v.iter().map(|x| Z::new(*x, 0.)).collect::<Vec<_>>();
    rustfft::FftPlanner::new()
        .plan_fft_forward(z.len())
        .process(&mut z);
    let n = z.len() as f64;
    z.iter_mut().for_each(|x| *x /= n);
    z
}
#[derive(Default, Serialize)]
pub struct Checks {
    pub count: usize,
    pub failed: usize,
    pub first_failures: Vec<Value>,
    pub maximum_ratio: f64,
}
impl Checks {
    fn add(&mut self, name: &str, error: f64, bound: f64) {
        self.count += 1;
        let pass = error.is_finite() && bound.is_finite() && bound >= 0. && error <= bound;
        let ratio = if bound > 0. {
            error / bound
        } else if error == 0. {
            0.
        } else {
            f64::MAX
        };
        self.maximum_ratio = self.maximum_ratio.max(ratio.min(f64::MAX));
        if !pass {
            self.failed += 1;
            if self.first_failures.len() < 32 {
                self.first_failures
                    .push(json!({"quantity":name,"error":error,"bound":bound,"ratio":ratio}));
            }
        }
    }
}
fn mixed(c: &mut Checks, name: &str, a: f64, b: f64, absolute: f64) {
    c.add(name, (a - b).abs(), absolute + 0.001 * a.abs().max(b.abs()));
}
fn power(c: &mut Checks, name: &str, a: f64, b: f64) {
    mixed(c, name, a, b, 1e-12);
    if a > 1e-9 || b > 1e-9 {
        c.add(
            &format!("{name}:meaningfulpositivepureRelative"),
            (a - b).abs(),
            0.001 * a.abs().max(b.abs()),
        );
    }
}
fn aligned(a: &[f64], b: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = a.len().min(b.len());
    need(
        [1024, 2048, 4096].contains(&n) && a.len().is_multiple_of(n) && b.len().is_multiple_of(n),
        "sourcephase aligned closed grids",
    )?;
    Ok((
        a.iter().step_by(a.len() / n).copied().collect(),
        b.iter().step_by(b.len() / n).copied().collect(),
    ))
}
fn wave(
    c: &mut Checks,
    label: &str,
    a: &[f64],
    b: &[f64],
    absolute: f64,
    dc: bool,
) -> Result<Value> {
    let (a, b) = aligned(a, b)?;
    let n = a.len() as f64;
    let ma = sum(a.iter().copied()) / n;
    let mb = sum(b.iter().copied()) / n;
    if dc {
        mixed(c, &format!("{label}:DC"), ma, mb, absolute);
    }
    let ar = (sum(a.iter().map(|x| (x - ma).powi(2))) / n).sqrt();
    let br = (sum(b.iter().map(|x| (x - mb).powi(2))) / n).sqrt();
    let er = (sum(a.iter().zip(&b).map(|(x, y)| ((x - ma) - (y - mb)).powi(2))) / n).sqrt();
    let ap = a.iter().map(|x| (x - ma).abs()).fold(0., f64::max);
    let bp = b.iter().map(|x| (x - mb).abs()).fold(0., f64::max);
    let ep = a
        .iter()
        .zip(&b)
        .map(|(x, y)| ((x - ma) - (y - mb)).abs())
        .fold(0., f64::max);
    c.add(
        &format!("{label}:AC_RMS"),
        er,
        absolute + 0.001 * ar.max(br),
    );
    c.add(
        &format!("{label}:AC_peak"),
        ep,
        absolute + 0.001 * ap.max(bp),
    );
    Ok(
        json!({"label":label,"DC":[ma,mb],"AC_RMS":[ar,br],"RMS_error":er,"AC_peak":[ap,bp],"peak_error":ep,"absolute":absolute,"relative":0.001}),
    )
}
fn compare_wave35(
    c: &mut Checks,
    label: &str,
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    harmonics: bool,
) -> Result<Vec<Value>> {
    need(a.len() == 35 && b.len() == 35, "all35 wave rows")?;
    let mut rows = Vec::new();
    for i in 0..35 {
        rows.push(wave(
            c,
            &format!("{label}:state{i}"),
            &a[i],
            &b[i],
            abs(i),
            true,
        )?);
        if harmonics {
            let aa = fft(&a[i]);
            let bb = fft(&b[i]);
            for h in 1..=19 {
                c.add(
                    &format!("{label}:state{i}:h{h}"),
                    (aa[h] - bb[h]).norm(),
                    harmonic_abs(i) + 0.001 * aa[h].norm().max(bb[h].norm()),
                );
            }
        }
    }
    Ok(rows)
}
pub fn settling(tail: &VecDeque<binary::Row>, map: &binary::Mapping, stop: f64) -> Result<Value> {
    let mut checks = Checks::default();
    let mut summaries = Vec::new();
    for cubic in [false, true] {
        let n = 1024;
        let last = (0..n)
            .map(|k| {
                signal::interpolate(
                    tail,
                    map,
                    stop - PERIOD + PERIOD * k as f64 / n as f64,
                    cubic,
                )
                .map(|v| v.0)
            })
            .collect::<Result<Vec<_>>>()?;
        let last = (0..35)
            .map(|i| last.iter().map(|x| x[i]).collect())
            .collect::<Vec<Vec<f64>>>();
        let mut blocks = [vec![vec![0.; n]; 35], vec![vec![0.; n]; 35]];
        let mut cycle_sources = Vec::new();
        for cycle in 0..128 {
            let start = stop - (128 - cycle) as f64 * PERIOD;
            let mut current = vec![vec![0.; n]; 35];
            let mut first = None;
            let mut last_index = 0;
            for k in 0..n {
                let (x, indices) =
                    signal::interpolate(tail, map, start + PERIOD * k as f64 / n as f64, cubic)?;
                first.get_or_insert(indices[0]);
                last_index = indices[1];
                for i in 0..35 {
                    current[i][k] = x[i];
                    blocks[cycle / 64][i][k] += x[i] / 64.;
                }
            }
            cycle_sources.push(json!({"cycle":cycle,"raw_first":first,"raw_last":last_index}));
            if cycle >= 64 {
                compare_wave35(
                    &mut checks,
                    &format!("{cubic}:last64cycle{cycle}"),
                    &current,
                    &last,
                    true,
                )?;
            }
        }
        let rows = compare_wave35(
            &mut checks,
            &format!("{cubic}:adjacent64Tmeans"),
            &blocks[0],
            &blocks[1],
            true,
        )?;
        summaries.push(
            json!({"cubic":cubic,"block_mean_comparison35":rows,"source_indices":cycle_sources}),
        );
    }
    Ok(
        json!({"all35_last64_cycles_and_adjacent64T_blocks":true,"checks":checks,"summaries":summaries,"passed":checks.failed==0,"phase_fit":false}),
    )
}
fn map_powers(v: &Value) -> Result<BTreeMap<String, f64>> {
    let m = v.as_object().ok_or(Error::Dimension)?;
    need(m.len() == 22, "exact22 physical branch powers")?;
    m.iter().map(|(k, v)| Ok((k.clone(), num(v)?))).collect()
}
fn compare_grid(
    c: &mut Checks,
    label: &str,
    a: &Value,
    b: &Value,
    scales: &[f64],
) -> Result<Value> {
    let na = a["samples"].as_u64().ok_or(Error::Dimension)? as usize;
    let nb = b["samples"].as_u64().ok_or(Error::Dimension)? as usize;
    let wa = waves(&a["physical35_wave"], na)?;
    let wb = waves(&b["physical35_wave"], nb)?;
    let rows = compare_wave35(c, label, &wa, &wb, true)?;
    let qa = waves(&a["canonical_qdot35"], na)?;
    let qb = waves(&b["canonical_qdot35"], nb)?;
    for i in 0..35 {
        let aa = qa[i].iter().map(|x| x / scales[i]).collect::<Vec<_>>();
        let bb = qb[i].iter().map(|x| x / scales[i]).collect::<Vec<_>>();
        wave(c, &format!("{label}:scaledQdot{i}"), &aa, &bb, 0., false)?;
    }
    let pa = map_powers(&a["native_mean_branch_absorbed_W"])?;
    let pb = map_powers(&b["native_mean_branch_absorbed_W"])?;
    need(pa.keys().eq(pb.keys()), "same22 exact branch identities")?;
    for (k, v) in pa {
        power(c, &format!("{label}:power:{k}"), v, pb[&k]);
    }
    power(
        c,
        &format!("{label}:coreBoundary"),
        num(&a["native_core_boundary_mean_W"])?,
        num(&b["native_core_boundary_mean_W"])?,
    );
    Ok(json!({"label":label,"states":rows}))
}
fn hb_wave(run: &Value, n: usize) -> Result<Vec<Vec<f64>>> {
    let k = run["order"].as_u64().ok_or(Error::Dimension)? as usize;
    need([79, 159].contains(&k), "original79/159 HB roster")?;
    let rows = run["physical35_observational_lift_spectrum"]
        .as_array()
        .ok_or(Error::Dimension)?;
    need(rows.len() == 35, "full35 HB lift")?;
    let mut out = Vec::new();
    for row in rows {
        let v = row.as_array().ok_or(Error::Dimension)?;
        need(v.len() == 2 * k + 1, "completeHBmodes")?;
        let mut z = vec![Z::new(0., 0.); n];
        for (j, x) in v.iter().enumerate() {
            let q = Z::new(num(&x["re"])?, num(&x["im"])?);
            let other = &v[2 * k - j];
            need(
                q == Z::new(num(&other["re"])?, -num(&other["im"])?),
                "exact realHBconjugacy",
            )?;
            z[(j as isize - k as isize).rem_euclid(n as isize) as usize] = q;
        }
        rustfft::FftPlanner::new()
            .plan_fft_inverse(n)
            .process(&mut z);
        out.push(z.iter().map(|x| x.re).collect());
    }
    Ok(out)
}
fn pss_waves(pss: &Value, b: &Bound) -> Result<Vec<Vec<Vec<f64>>>> {
    need(
        pss["schema"] == "metaclaw.bfq790-pss-trajectory-readback/1"
            && pss["physical_qualified"] == false,
        "actualopt-in PSSschema",
    )?;
    need(
        pss["public_report"]["numerical"]["completed"] == true
            && pss["public_report"]["numerical"]["cases"]
                .as_array()
                .is_some_and(|v| v.len() == 1),
        "actualPSSpublicreport complete",
    )?;
    let bind = &pss["source_binding"];
    need(
        bind["spec"] == b.spec
            && bind["request"] == b.request
            && bind["voltage_form"] == b.binding["voltage_form"]
            && bind["base_Norton"] == b.binding["base_Norton"],
        "PSS complete sourcebinding",
    )?;
    let records = pss["readbacks"].as_array().ok_or(Error::Dimension)?;
    need(records.len() == 1, "single frozenPSSpoint")?;
    let r = &records[0];
    let req: job::Request =
        serde_json::from_value(b.request.clone()).map_err(|_| Error::Dimension)?;
    need(
        r["physical_state_scales"] == json!(req.state_scales)
            && r["physical_equation_scales"] == json!(req.equation_scales)
            && r["input_per_tone_dbm"] == json!(-56.020599913279625),
        "actualnormalizedphysicalscaleprojection",
    )?;
    let orbits = r["scaled_orbits"].as_array().ok_or(Error::Dimension)?;
    need(orbits.len() == 3, "all3PSSorbits mandatory")?;
    let mut out = Vec::new();
    for (g, v) in orbits.iter().enumerate() {
        let orbit: metaclaw_circuit::periodic::PeriodicOrbit =
            serde_json::from_value(v.clone()).map_err(|e| invalid(&e.to_string()))?;
        let tr = &orbit.trajectory;
        let steps = 512 << g;
        need(
            tr.states.len() == steps + 1
                && tr.stage_states.len() == steps
                && tr.start_time_s == 0.
                && tr.step_s * steps as f64 == PERIOD
                && tr.method == metaclaw_circuit::periodic::IntegrationMethod::TrBdf2
                && tr.initial_projection.is_none()
                && orbit.closure_norm <= 1e-7,
            "exactthreePSSgrids/phase/method/closure",
        )?;
        let mut rows = VecDeque::new();
        for j in 0..=steps {
            for stage in [false, true] {
                if stage && j == steps {
                    continue;
                }
                let y = if stage {
                    &tr.stage_states[j]
                } else {
                    &tr.states[j]
                };
                need(y.len() == 33, "fullnormalized33PSSstates")?;
                let t = (j as f64
                    + if stage {
                        tr.method.stage_fraction().ok_or(Error::Dimension)?
                    } else {
                        0.
                    })
                    * tr.step_s;
                let physical = y
                    .iter()
                    .zip(&req.state_scales)
                    .map(|(x, s)| x * s)
                    .collect::<Vec<_>>();
                metaclaw_circuit::finite(&physical)?;
                let mut vals = [0.; 52];
                vals[0] = t;
                for (i, value) in physical.iter().enumerate() {
                    let state = if i < 14 { i } else { i + 1 };
                    vals[state + 1] = *value;
                }
                vals[15] = PEAK * (std::f64::consts::TAU * F * t).cos();
                vals[35] = -(vals[15] - vals[11]) / b.voltage.source_ohms;
                rows.push_back(binary::Row {
                    index: rows.len(),
                    values: vals,
                });
            }
        }
        let map = binary::Mapping {
            state: std::array::from_fn(|i| i + 1),
            caps: [0; 7],
            aux: 0,
            temp: 0,
        };
        let mut w = vec![vec![0.; 4096]; 35];
        let phase_times = (0..4096)
            .map(|k| PERIOD * k as f64 / 4096.)
            .collect::<Vec<_>>();
        for (k, t) in phase_times.iter().enumerate() {
            let (x, _) = signal::interpolate(&rows, &map, *t, true)?;
            for i in 0..35 {
                w[i][k] = x[i];
            }
        }
        out.push(w);
    }
    Ok(out)
}
fn model_powers(v: &Bfq790VoltageForm, w: &[Vec<f64>]) -> Result<(BTreeMap<String, f64>, f64)> {
    let n = w.first().ok_or(Error::Dimension)?.len();
    let dx = w
        .iter()
        .map(|r| signal::spectral_derivative(r).map(|x| x.0))
        .collect::<Result<Vec<_>>>()?;
    let mut p = BTreeMap::new();
    let mut core = 0.;
    for k in 0..n {
        let x = w.iter().map(|r| r[k]).collect::<Vec<_>>();
        let d = dx.iter().map(|r| r[k]).collect::<Vec<_>>();
        for row in v.branch_power_readback(&x, &d)? {
            *p.entry(row.name).or_default() += row.absorbed_power_w / n as f64;
        }
        let ix = v.package.device_element;
        let metaclaw_circuit::network::Element::StandardVbic {
            terminals,
            parameters,
            ambient_temperature_k,
        } = &v.network.elements[ix]
        else {
            return Err(Error::Dimension);
        };
        let range = v.network.internal_state_range(ix)?;
        let e = parameters.evaluate_slices(
            terminals.map(|j| j.map_or(0., |j| x[j])),
            &x[range.clone()],
            *ambient_temperature_k,
        )?;
        let dd = terminals
            .iter()
            .map(|j| j.map_or(0., |j| d[j]))
            .chain(range.map(|j| d[j]))
            .collect::<Vec<_>>();
        for (r, terminal) in terminals.iter().enumerate() {
            let current = e.current[r]
                + e.charge_jacobian[r]
                    .iter()
                    .zip(&dd)
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
            core += terminal.map_or(0., |j| x[j]) * current / n as f64;
        }
    }
    Ok((p, core))
}
pub fn run(c: &Comparison, output: &Path) -> Result<Value> {
    need(
        c.schema == "metaclaw.bfq790-native-rf-comparison/1",
        "closedcomparison schema",
    )?;
    let b = bind(&c.native_cases[0])?;
    for (i, id) in ["reference_coarse", "reference_middle", "reference_fine"]
        .iter()
        .enumerate()
    {
        need(
            c.native_cases[i].case_id == *id,
            "all3 fixednativegrids, no selectedpair",
        )?;
        let other = bind(&c.native_cases[i])?;
        need(
            other.spec == b.spec && other.request == b.request && other.binding == b.binding,
            "whole identical source/nativefamily",
        )?;
    }
    let hb = role_json::read(&c.hb_readback, role_json::Role::Result)?;
    need(
        hb["schema"] == "metaclaw.bfq790-hb-screen-readback/2"
            && hb["status"] == "HB_SCREEN_GATES_PASS"
            && hb["peak_V"] == json!(PEAK),
        "actualcompleteHBreadback",
    )?;
    let actual: job::Request =
        serde_json::from_value(hb["input_binding"].clone()).map_err(|e| invalid(&e.to_string()))?;
    let mut expected: job::Request =
        serde_json::from_value(b.request.clone()).map_err(|e| invalid(&e.to_string()))?;
    let base = b.voltage.recipe.build()?;
    let job::Analysis::PowerCharacterization { request: public } = &expected.analysis else {
        return Err(Error::Dimension);
    };
    let mut source = base
        .dc_source
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != 0.)
        .map(|(equation, x)| job::Coefficient {
            equation,
            mode: vec![0],
            re: *x,
            im: 0.,
        })
        .collect::<Vec<_>>();
    source.push(job::Coefficient {
        equation: base.source_port.positive,
        mode: vec![1],
        re: PEAK / (2. * base.recipe.source_ohms),
        im: 0.,
    });
    expected.analysis = job::Analysis::HbRefined {
        initial_fourier_guess: None,
        lattice: public.lattice.clone(),
        source,
        initial_physical_state: public.initial_state.clone(),
        options: public.controls.harmonic_balance.clone(),
        aft_tolerance: public.controls.aft_tolerance,
        harmonic_tolerance: public.controls.harmonic_tolerance,
        refinement_ladder: None,
        higher_orders: Some(vec![159]),
        require_model_limits: true,
        observations: vec![job::HarmonicObservation {
            port: base.load_port.clone(),
            modes: (1..=19).map(|h| vec![h]).collect(),
            relative_tolerance: 0.001,
            absolute_tolerance_v: 1e-13,
        }],
    };
    expected.network.elements.extend([
        metaclaw_circuit::network::Element::Resistor {
            positive: Some(base.source_port.positive),
            negative: base.source_port.negative,
            ohms: base.recipe.source_ohms,
        },
        metaclaw_circuit::network::Element::Resistor {
            positive: Some(base.load_port.positive),
            negative: base.load_port.negative,
            ohms: base.recipe.load_ohms,
        },
    ]);
    need(
        serde_json::to_value(expected).map_err(|_| Error::NonFinite)?
            == serde_json::to_value(actual).map_err(|_| Error::NonFinite)?,
        "HB fullregenerated79/159 source/network/options/phase/terminationidentity",
    )?;
    let hr = hb["proof"]["four_independent_HB_runs"]
        .as_array()
        .ok_or(Error::Dimension)?;
    need(hr.len() == 4, "all4 HB runs")?;
    for (i, r) in hr.iter().enumerate() {
        need(
            r["order"] == json!(if i < 2 { 79 } else { 159 })
                && r["AFT"] == json!(if i % 2 == 0 { 4 } else { 8 })
                && num(&r["true_residual"])? <= 1e-11,
            "unchangedall4HBcontrols",
        )?;
    }
    let pss = role_json::read(&c.pss_readback, role_json::Role::Result)?;
    let pw = pss_waves(&pss, &b)?;
    let pss_power = pw
        .iter()
        .map(|w| model_powers(&b.voltage, w))
        .collect::<Result<Vec<_>>>()?;
    let mut checks = Checks::default();
    let mut native = Vec::new();
    let mut comparisons = Vec::new();
    for (i, case) in c.native_cases.iter().enumerate() {
        model(case, &b)?;
        let d = observe::run(
            case,
            &b,
            &output.with_extension(format!("case{i}.journal.jsonl")),
        )?;
        need(
            d["complete_raw_coverage"] == true
                && d["native_source_ratings_passed"] == true
                && d["estimated_derivative_model_domain_passed"] == true
                && d["settling"]["passed"] == true,
            "actualcomplete native/model/settling gate",
        )?;
        let grids = d["spectral_phase_grids"]
            .as_array()
            .ok_or(Error::Dimension)?;
        need(grids.len() == 6, "allN/interpolation grids")?;
        for (j, g) in grids.iter().enumerate() {
            need(
                g["samples"] == json!([1024, 2048, 4096][j / 2])
                    && g["interpolation"]
                        == if j % 2 == 0 {
                            "linear"
                        } else {
                            "cubic_hermite_from_local_quadratics"
                        },
                "fixedgridorder",
            )?;
            need(
                g["all_rows_scaled_residual_le_1e_6"] == true
                    && g["model_domain"] == true
                    && g["Nyquist_envelope_below_one_percent_residual_gate"] == true
                    && g["native_full_power_balance_passed"] == true
                    && g["thermal_mean_close"] == true,
                "full35derivative/model/power gate",
            )?;
        }
        for (a, z) in [(0, 1), (2, 3), (4, 5), (0, 2), (2, 4), (1, 3), (3, 5)] {
            comparisons.push(compare_grid(
                &mut checks,
                &format!("native{i}:grid{a}-{z}"),
                &grids[a],
                &grids[z],
                &b.voltage.equation_scales,
            )?);
        }
        native.push(d);
    }
    for (a, z) in [(0, 1), (1, 2)] {
        let left = native[a]["spectral_phase_grids"]
            .as_array()
            .ok_or(Error::Dimension)?;
        let right = native[z]["spectral_phase_grids"]
            .as_array()
            .ok_or(Error::Dimension)?;
        for (g, (left, right)) in left.iter().zip(right).enumerate() {
            comparisons.push(compare_grid(
                &mut checks,
                &format!("native{a}-{z}:grid{g}"),
                left,
                right,
                &b.voltage.equation_scales,
            )?);
        }
    }
    for (g, native_grid) in native[2]["spectral_phase_grids"]
        .as_array()
        .ok_or(Error::Dimension)?
        .iter()
        .enumerate()
    {
        let n = [1024, 2048, 4096][g / 2];
        let nw = waves(&native_grid["physical35_wave"], n)?;
        for (i, r) in hr.iter().enumerate() {
            let hw = hb_wave(r, n)?;
            comparisons.push(json!({"Native_vs_HB":[g,i],"rows":compare_wave35(&mut checks,&format!("nativefine{g}:HB{i}"),&nw,&hw,true)?}));
            let pp = map_powers(&native_grid["native_mean_branch_absorbed_W"])?;
            let raw = r["physical_branch_mean_powers"]
                .as_array()
                .ok_or(Error::Dimension)?;
            need(raw.len() == 22, "all22HBbranchpowers")?;
            for item in raw {
                let name = item["name"].as_str().ok_or(Error::Dimension)?;
                power(
                    &mut checks,
                    &format!("nativefine{g}:HB{i}:{name}"),
                    *pp.get(name).ok_or(Error::Dimension)?,
                    num(&item["mean_absorbed_W"])?,
                );
            }
            power(
                &mut checks,
                "coreboundaryNativeHB",
                num(&native_grid["native_core_boundary_mean_W"])?,
                num(&r["core_boundary_mean_power_W"])?,
            );
        }
        for (i, w) in pw.iter().enumerate() {
            comparisons.push(json!({"Native_vs_PSS":[g,i],"rows":compare_wave35(&mut checks,&format!("nativefine{g}:PSS{i}"),&nw,w,true)?}));
            let (pp, cp) = &pss_power[i];
            let native_powers = map_powers(&native_grid["native_mean_branch_absorbed_W"])?;
            need(
                pp.keys().eq(native_powers.keys()),
                "all22PSSpoweridentities",
            )?;
            for (name, v) in pp {
                power(
                    &mut checks,
                    &format!("nativefine{g}:PSS{i}:{name}"),
                    native_powers[name],
                    *v,
                );
            }
            power(
                &mut checks,
                "nativePSS:coreboundary",
                num(&native_grid["native_core_boundary_mean_W"])?,
                *cp,
            );
        }
    }
    Ok(
        json!({"schema":"metaclaw.bfq790-native-rf-comparison-result/1","all_frozen_numeric_comparison_gates_passed":checks.failed==0,"checks":checks,"comparisons":comparisons,"native":native,"physical_qualified":false,"silicon_qualified":false,"native_PSS_HB_NOISE":false,"native_Qhistory_exported":false,"phase_fit":false}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mean_and_weak_ac_are_separate() {
        let a = (0..1024)
            .map(|i| 2. + 1e-5 * (std::f64::consts::TAU * i as f64 / 1024.).cos())
            .collect::<Vec<_>>();
        let mut b = a.clone();
        for v in &mut b {
            *v += 1e-6;
        }
        let mut c = Checks::default();
        wave(&mut c, "DC", &a, &b, 1e-10, true).unwrap();
        assert_eq!(c.failed, 0);
        for v in &mut b {
            *v = 2.;
        }
        wave(&mut c, "lostweakAC", &a, &b, 1e-10, true).unwrap();
        assert!(c.failed > 0);
    }
    #[test]
    fn meaningful_power_does_not_hide_in_abs() {
        let mut c = Checks::default();
        power(&mut c, "weak", 0., 5e-13);
        assert_eq!(c.failed, 0);
        power(&mut c, "meaningful", 1.1e-9, 1.1015e-9);
        assert_eq!(c.failed, 1);
    }
    #[test]
    fn qdot_no_absolute_fallback() {
        let a = vec![0.; 1024];
        let b = (0..1024)
            .map(|i| 1e-20 * (std::f64::consts::TAU * i as f64 / 1024.).sin())
            .collect::<Vec<_>>();
        let mut c = Checks::default();
        wave(&mut c, "weakQdot", &a, &b, 0., false).unwrap();
        assert!(c.failed > 0);
    }
    #[test]
    fn distinct_grid_and_source_census_refuse() {
        assert!(aligned(&[0.; 3], &[0.; 3]).is_err());
        assert!(waves(&json!([[0.]]), 1024).is_err());
    }
    #[test]
    fn every_physical_coordinate_and_fixed_harmonic_is_observed() {
        let a = (0..35)
            .map(|i| {
                (0..1024)
                    .map(|k| {
                        0.01 * (i + 1) as f64 * (std::f64::consts::TAU * k as f64 / 1024.).cos()
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut c = Checks::default();
        compare_wave35(&mut c, "same35", &a, &a, true).unwrap();
        assert_eq!(c.failed, 0);
        assert_eq!(c.count, 35 * (3 + 19));
        for i in 0..35 {
            let mut b = a.clone();
            for v in &mut b[i] {
                *v *= 1.01;
            }
            let mut c = Checks::default();
            compare_wave35(&mut c, "changedstate", &a, &b, true).unwrap();
            assert!(c.failed > 0, "coordinate{i}wasnotobserved");
        }
    }
    #[test]
    fn source_phase_and_hermitian_hb_data_cannot_be_fitted() {
        let mut r = json!({"order":79,"physical35_observational_lift_spectrum":(0..35).map(|_|vec![json!({"re":0.,"im":0.});159]).collect::<Vec<_>>()});
        r["physical35_observational_lift_spectrum"][14][78] = json!({"re":PEAK/2.,"im":0.});
        r["physical35_observational_lift_spectrum"][14][80] = json!({"re":PEAK/2.,"im":0.});
        let good = hb_wave(&r, 1024).unwrap();
        assert!((good[14][0] - PEAK).abs() < 1e-15);
        r["physical35_observational_lift_spectrum"][14][80]["im"] = json!(1e-6);
        assert!(hb_wave(&r, 1024).is_err());
    }
}
