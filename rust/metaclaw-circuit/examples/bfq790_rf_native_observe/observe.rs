use super::*;
use binary::{Mapping, Reader, Row};
use std::collections::VecDeque;
#[derive(Serialize)]
struct Stats {
    rows: usize,
    estimated_model_domain_failures: usize,
    native_rating_failures: usize,
    first_failed_rows: Vec<usize>,
    minimum: Vec<f64>,
    maximum: Vec<f64>,
    maximum_estimated_scaled_residual: Vec<f64>,
    maximum_source_error_v: f64,
    maximum_native_kcl_error_a: f64,
    maximum_total_current_difference_a: f64,
    nonzero_derivative_rows: usize,
    model_q_f_evaluations: usize,
}
impl Stats {
    fn new() -> Self {
        Self {
            rows: 0,
            estimated_model_domain_failures: 0,
            native_rating_failures: 0,
            first_failed_rows: Vec::new(),
            minimum: vec![f64::INFINITY; 35],
            maximum: vec![f64::NEG_INFINITY; 35],
            maximum_estimated_scaled_residual: vec![0.; 35],
            maximum_source_error_v: 0.,
            maximum_native_kcl_error_a: 0.,
            maximum_total_current_difference_a: 0.,
            nonzero_derivative_rows: 0,
            model_q_f_evaluations: 0,
        }
    }
}
fn close(a: f64, b: f64, abs: f64, rel: f64) -> bool {
    (a - b).abs() <= abs + rel * a.abs().max(b.abs())
}
fn resistor(v: &Bfq790VoltageForm, name: &str) -> Result<f64> {
    let i = v
        .package
        .branch_names
        .iter()
        .position(|n| n == name)
        .ok_or_else(|| invalid("physical named resistor"))?;
    if let metaclaw_circuit::network::Element::Resistor { ohms, .. } = v.network.elements[i] {
        Ok(ohms)
    } else {
        Err(invalid("physical resistor kind"))
    }
}
pub(super) fn native_total(row: &Row, map: &Mapping, v: &Bfq790VoltageForm) -> Result<[f64; 4]> {
    let x = map.x(row);
    let c = row.values[map.caps[0]];
    let ib = (x[9] - x[5]) / resistor(v, "RBL")? + row.values[map.caps[4]];
    let ie = (x[8] - x[7]) / resistor(v, "Rps")?;
    Ok([
        x[19] - c,
        ib,
        ie,
        c - (x[8] - x[6]) / resistor(v, "Rsub1")? - ie,
    ])
}
fn evaluate(
    rows: [&Row; 3],
    at: &Row,
    map: &Mapping,
    v: &Bfq790VoltageForm,
    s: &mut Stats,
) -> Result<()> {
    need(
        at.index == s.rows,
        "complete deterministic ordered raw-index coverage",
    )?;
    let x = map.x(at);
    let dx = signal::dx(rows, map, at.values[0])?;
    let t = at.values[0];
    let expected = PEAK * (std::f64::consts::TAU * F * t).cos();
    let source_error = source_readback(x[14], t, at.values[map.temp])?;
    s.maximum_source_error_v = s.maximum_source_error_v.max(source_error);
    need(
        source_error <= 1e-12 + 1e-9 * PEAK && at.values[map.temp] == 25.,
        "actual source/phase and native ambient units",
    )?;
    let total = native_total(at, map, v)?;
    let package = v.package_terminal_currents_a(&x)?;
    let mut physical = x[0] <= 6.1
        && x[1] >= -2.
        && x[0] - x[1] <= 18.
        && package[0].abs() <= 0.6
        && total[0].abs() <= 0.6
        && (273.15..=423.15).contains(&(298.15 + x[29]));
    let kcl = [
        x[32] + x[31],
        x[33] + x[30],
        x[34] + (x[14] - x[10]) / v.source_ohms,
        row_value(at, map, 5) + (x[34]),
        row_value(at, map, 6) - x[11] / v.load_ohms,
        total.iter().sum::<f64>(),
        at.values[map.aux] - x[28],
    ];
    for e in kcl {
        s.maximum_native_kcl_error_a = s.maximum_native_kcl_error_a.max(e.abs());
        physical &= e.abs()
            <= 1e-13
                + 1e-8
                    * total
                        .iter()
                        .chain(package.iter())
                        .map(|v| v.abs())
                        .fold(0., f64::max);
    }
    let reports = v.network.operating_limits(&x, &dx)?;
    let domain = reports.len() == 1 && reports.iter().all(|r| r.within_model_domain);
    if !domain {
        s.estimated_model_domain_failures += 1;
    }
    if !physical {
        s.native_rating_failures += 1;
    }
    if (!physical || !domain) && s.first_failed_rows.len() < 16 {
        s.first_failed_rows.push(at.index);
    }
    let j = v
        .network
        .analytic_jacobian(&x)?
        .ok_or_else(|| invalid("canonical analytic Q/F derivatives required"))?;
    let cdx = metaclaw_circuit::derivatives::apply_entries(&j, &dx)?.charge;
    let mut f = vec![0.; 35];
    v.network.current(&x, &mut f)?;
    for i in 0..35 {
        let source = if i == v.rf_source_equation {
            expected
        } else {
            v.dc_source[i]
        };
        s.maximum_estimated_scaled_residual[i] = s.maximum_estimated_scaled_residual[i]
            .max(((cdx[i] + f[i] - source) / v.equation_scales[i]).abs());
        s.minimum[i] = s.minimum[i].min(x[i]);
        s.maximum[i] = s.maximum[i].max(x[i]);
    }
    let index = v.package.device_element;
    let metaclaw_circuit::network::Element::StandardVbic {
        terminals,
        parameters,
        ambient_temperature_k,
    } = &v.network.elements[index]
    else {
        return Err(invalid("core"));
    };
    let range = v.network.internal_state_range(index)?;
    let map_core = terminals
        .iter()
        .copied()
        .chain(range.clone().map(Some))
        .collect::<Vec<_>>();
    let core = parameters.evaluate_slices(
        terminals.map(|i| i.map_or(0., |i| x[i])),
        &x[range],
        *ambient_temperature_k,
    )?;
    for (i, native_current) in total.iter().enumerate() {
        let model = core.current[i]
            + core.charge_jacobian[i]
                .iter()
                .zip(&map_core)
                .map(|(c, j)| c * j.map_or(0., |j| dx[j]))
                .sum::<f64>();
        s.maximum_total_current_difference_a = s
            .maximum_total_current_difference_a
            .max((model - native_current).abs());
    }
    if dx.iter().any(|x| *x != 0.) {
        s.nonzero_derivative_rows += 1;
    }
    s.model_q_f_evaluations += 1;
    s.rows += 1;
    Ok(())
}
fn row_value(r: &Row, m: &Mapping, cap: usize) -> f64 {
    r.values[m.caps[cap]]
}
fn spectral(
    tail: &VecDeque<Row>,
    map: &Mapping,
    v: &Bfq790VoltageForm,
    stop: f64,
    n: usize,
    cubic: bool,
) -> Result<Value> {
    let start = stop - PERIOD;
    let mut x = vec![vec![0.; n]; 35];
    let mut indices = Vec::with_capacity(n);
    let phase_times = (0..n)
        .map(|k| start + PERIOD * k as f64 / n as f64)
        .collect::<Vec<_>>();
    for (k, t) in phase_times.iter().enumerate() {
        let (state, source) = signal::interpolate(tail, map, *t, cubic)?;
        for i in 0..35 {
            x[i][k] = state[i];
        }
        indices.push(source);
    }
    let mut dx = vec![vec![0.; n]; 35];
    let mut q = vec![vec![0.; n]; 35];
    let reference = x.iter().map(|r| r[0]).collect::<Vec<_>>();
    for i in 0..35 {
        dx[i] = signal::spectral_derivative(&x[i])?.0;
    }
    for k in 0..n {
        let state = x.iter().map(|r| r[k]).collect::<Vec<_>>();
        let mut z = vec![0.; 35];
        v.network.charge_increment(&reference, &state, &mut z)?;
        for i in 0..35 {
            q[i][k] = z[i];
        }
    }
    let mut dq = vec![vec![0.; n]; 35];
    let mut imaginary = 0_f64;
    let mut nyquist = 0_f64;
    for i in 0..35 {
        let (d, im, ny) = signal::spectral_derivative(&q[i])?;
        dq[i] = d;
        imaginary = imaginary.max(im / v.equation_scales[i]);
        nyquist = nyquist.max(ny / v.equation_scales[i]);
    }
    let mut residual = vec![0_f64; 35];
    let mut powers = std::collections::BTreeMap::<String, f64>::new();
    let mut native_powers = std::collections::BTreeMap::<String, f64>::new();
    let mut native_boundary = 0_f64;
    let mut rated = true;
    let mut heat = 0.;
    let mut thermal_current = 0.;
    let mut winding = 0_f64;
    for k in 0..n {
        let state = x.iter().map(|r| r[k]).collect::<Vec<_>>();
        let derivative = dx.iter().map(|r| r[k]).collect::<Vec<_>>();
        let mut f = vec![0.; 35];
        v.network.current(&state, &mut f)?;
        for i in 0..35 {
            let source = if i == v.rf_source_equation {
                PEAK * (std::f64::consts::TAU * k as f64 / n as f64).cos()
            } else {
                v.dc_source[i]
            };
            residual[i] =
                residual[i].max(((dq[i][k] + f[i] - source) / v.equation_scales[i]).abs());
        }
        rated &= v
            .network
            .operating_limits(&state, &derivative)?
            .iter()
            .all(|r| r.within_model_domain);
        let raw = signal::interpolate_raw(tail, start + PERIOD * k as f64 / n as f64, cubic)?;
        let total = native_total(&raw, map, v)?;
        native_boundary += [3, 5, 7, 8]
            .iter()
            .zip(total)
            .map(|(i, a)| state[*i] * a)
            .sum::<f64>()
            / n as f64;
        for p in v.branch_power_readback(&state, &derivative)? {
            *powers.entry(p.name.clone()).or_default() += p.absorbed_power_w / n as f64;
            let cap = ["CCSPAR", "CBEPCK", "CBCPCK", "CCEPCK", "CBL", "Cin", "Cout"]
                .iter()
                .position(|name| *name == p.name);
            let native = cap.map_or(p.absorbed_power_w, |j| {
                p.voltage_v * raw.values[map.caps[j]]
            });
            *native_powers.entry(p.name).or_default() += native / n as f64;
        }
        for (i, e) in v.network.elements.iter().enumerate() {
            if let metaclaw_circuit::network::Element::Inductor {
                positive,
                negative,
                henries,
                series_ohms,
            } = e
            {
                let j = v.network.internal_state_range(i)?.start;
                let vv = positive.map_or(0., |i| state[i]) - negative.map_or(0., |i| state[i]);
                winding =
                    winding.max((vv - series_ohms * state[j] - henries * derivative[j]).abs());
            }
        }
        let idx = v.package.device_element;
        let metaclaw_circuit::network::Element::StandardVbic {
            terminals,
            parameters,
            ambient_temperature_k,
        } = &v.network.elements[idx]
        else {
            return Err(invalid("core"));
        };
        let range = v.network.internal_state_range(idx)?;
        let audit = parameters.parameter_audit()?;
        let rth = audit
            .iter()
            .find(|p| p.name == "RTH")
            .ok_or_else(|| invalid("RTH audit"))?
            .resolved;
        let cth = audit
            .iter()
            .find(|p| p.name == "CTH")
            .ok_or_else(|| invalid("CTH audit"))?
            .resolved;
        let e = parameters.evaluate_slices(
            terminals.map(|i| i.map_or(0., |i| state[i])),
            &state[range],
            *ambient_temperature_k,
        )?;
        heat += e.dissipated_power_w / n as f64;
        thermal_current += (state[29] / rth + cth * derivative[29]) / n as f64;
    }
    let mut spectra = Vec::new();
    for (i, row) in x.iter().enumerate() {
        let mut bins = row
            .iter()
            .map(|v| num_complex::Complex64::new(*v, 0.))
            .collect::<Vec<_>>();
        rustfft::FftPlanner::<f64>::new()
            .plan_fft_forward(n)
            .process(&mut bins);
        spectra.push(json!({"state":i,"DC":bins[0].re/n as f64,"positive1_19":(1..=19).map(|k|json!({"h":k,"re":bins[k].re/n as f64,"im":bins[k].im/n as f64})).collect::<Vec<_>>()}));
    }
    let native_balance = native_powers.values().sum::<f64>() + native_boundary;
    let dc_delivered = -(native_powers.get("VCC").ok_or(Error::Dimension)?
        + native_powers.get("VBB").ok_or(Error::Dimension)?);
    let power_balance_pass = native_balance.abs()
        <= 0.001 * (dc_delivered.abs() + PEAK * PEAK / (8. * v.source_ohms)).max(1e-30);
    Ok(
        json!({"physical35_wave":x,"canonical_qdot35":dq,"native_mean_branch_absorbed_W":native_powers,"native_core_boundary_mean_W":native_boundary,"native_full_power_balance_W":native_balance,"native_full_power_balance_passed":power_balance_pass,"samples":n,"interpolation":if cubic{"cubic_hermite_from_local_quadratics"}else{"linear"},"raw_interpolation_indices":indices,"model_charge_derivative":"spectral derivative of canonicalNetwork charge_increment, not nativeQhistory","maximum_scaled_row_residual":residual,"all_rows_scaled_residual_le_1e_6":residual.iter().all(|x|*x<=1e-6),"model_domain":rated,"Nyquist_sine_derivative_zero_at_nodes":true,"Nyquist_scaled_derivative_envelope":nyquist,"Nyquist_envelope_below_one_percent_residual_gate":nyquist<=1e-8,"maximum_scaled_imaginary_qdot_roundoff":imaginary,"maximum_estimated_winding_residual_V":winding,"mean_branch_absorbed_W":powers,"mean_canonical_core_heat_W":heat,"mean_native_thermal_R_C_law_W":thermal_current,"thermal_mean_close":close(heat,thermal_current,1e-12,0.001),"full35_spectrum":spectra,"representation_max_frequency_Hz":n as f64/2.*F,"continuous_tail_proved":false}),
    )
}
pub fn run(c: &Contract, b: &Bound, journal: &Path) -> Result<Value> {
    let (_, _, pilot) = c.controls()?;
    let stop = c.observation_stop()?;
    let mut r = Reader::open(&c.native_raw, c.maximum_raw_bytes)?;
    let map = Mapping::new(&r.columns)?;
    let mut log = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(journal)
        .map_err(io)?;
    let mut stats = Stats::new();
    let mut tail = VecDeque::new();
    let cutoff = stop - if pilot { 2. } else { 128. } * PERIOD;
    let mut previous = None;
    let mut maxstep = 0_f64;
    let mut read = |r: &mut Reader| -> Result<Option<Row>> {
        if let Some(row) = r.next()? {
            let t = row.values[0];
            if let Some(p) = previous {
                need(t > p, "strict accepted-time ordering")?;
                maxstep = maxstep.max(t - p);
            } else {
                need(t == 0., "nativeTIME0")?;
            }
            previous = Some(t);
            tail.push_back(row.clone());
            while tail.len() > 4 && tail[2].values[0] < cutoff {
                tail.pop_front();
            }
            need(
                tail.len() * std::mem::size_of::<Row>() <= c.maximum_tail_bytes,
                "bounded retained tail",
            )?;
            Ok(Some(row))
        } else {
            Ok(None)
        }
    };
    let a = read(&mut r)?.ok_or(Error::Dimension)?;
    let z = read(&mut r)?.ok_or(Error::Dimension)?;
    let d = read(&mut r)?.ok_or(Error::Dimension)?;
    let mut ring = [a, z, d];
    let result = (|| -> Result<()> {
        evaluate(
            [&ring[0], &ring[1], &ring[2]],
            &ring[0],
            &map,
            &b.voltage,
            &mut stats,
        )?;
        loop {
            evaluate(
                [&ring[0], &ring[1], &ring[2]],
                &ring[1],
                &map,
                &b.voltage,
                &mut stats,
            )?;
            if stats.rows.is_multiple_of(8192) {
                writeln!(log,"{}",json!({"coverage_exclusive":stats.rows,"source_last_index":ring[1].index,"time":ring[1].values[0],"statistics":stats})).map_err(io)?;
                log.flush().map_err(io)?;
            }
            if let Some(next) = read(&mut r)? {
                ring = [ring[1].clone(), ring[2].clone(), next]
            } else {
                evaluate(
                    [&ring[0], &ring[1], &ring[2]],
                    &ring[2],
                    &map,
                    &b.voltage,
                    &mut stats,
                )?;
                break;
            }
        }
        Ok(())
    })();
    drop(read);
    writeln!(log,"{}",json!({"terminal":true,"complete":result.is_ok(),"raw_points":r.points,"coverage_exclusive":stats.rows,"statistics":stats,"error":result.as_ref().err().map(ToString::to_string)})).map_err(io)?;
    log.flush().map_err(io)?;
    result?;
    need(
        stats.rows == r.points && r.read == r.points,
        "complete sourceindex coverage",
    )?;
    c.validate_trace_extent(previous.unwrap(), maxstep)?;
    let mut spectra = Vec::new();
    for n in [1024, 2048, 4096] {
        b.voltage.network.admit_frequencies(&[n as f64 / 2. * F])?;
        for cubic in [false, true] {
            spectra.push(spectral(&tail, &map, &b.voltage, stop, n, cubic)?);
        }
    }
    let settling = if pilot {
        json!({"passed":false,"pilot_only":true})
    } else {
        compare::settling(&tail, &map, stop)?
    };
    let mut result = json!({"settling":settling,"observed_points":r.points,"complete_raw_coverage":stats.rows==r.points,"binary_bytes":r.bytes,"actual_max_step_s":maxstep,"source_indices":"exact native sequence0..points,8192-row journals plus terminalpartial proof","statistics":stats,"pilot_only":pilot,"native_source_ratings_passed":stats.native_rating_failures==0,"estimated_derivative_model_domain_passed":stats.estimated_model_domain_failures==0,"derivative_scope":"threepointphysicalquadratics atallnativepoints; spectralcanonicalQ onfinalknownperiod; not nativeQhistory","spectral_phase_grids":spectra,"unrestricted_time_domain_admitted":false,"ordinary_solver_success":false,"native_PSS_HB_NOISE":false,"physical_qualified":false,"full_reference_qualified":false});
    if c.guarded() {
        result["guard_tail_policy"] = c.guard_record()?;
    }
    Ok(result)
}

/// Complete cheap format/cost pass; deliberately no model-derived qualification.
pub fn format_cost(c: &Contract, b: &Bound) -> Result<Value> {
    let (stop, hmax, _) = c.controls()?;
    need(c.case_id == "format_cost_pilot", "pilot only")?;
    let mut r = Reader::open(&c.native_raw, c.maximum_raw_bytes)?;
    let m = Mapping::new(&r.columns)?;
    let mut previous = None;
    let mut maxstep = 0_f64;
    let mut error = 0_f64;
    let mut count = 0usize;
    let mut kcl = 0_f64;
    let mut rating = true;
    let mut min = vec![f64::INFINITY; 35];
    let mut max = vec![f64::NEG_INFINITY; 35];
    while let Some(row) = r.next()? {
        need(row.index == count, "exact complete rawindices")?;
        let t = row.values[0];
        if let Some(old) = previous {
            need(t > old, "strict actualtime")?;
            maxstep = maxstep.max(t - old);
        } else {
            need(t == 0., "nativeTIME0")?;
        }
        previous = Some(t);
        let x = m.x(&row);
        let e = source_readback(x[14], t, row.values[m.temp])?;
        error = error.max(e);
        need(
            e <= 1e-12 + 1e-9 * PEAK && row.values[m.temp] == 25.,
            "actualsource/phase/temperature units",
        )?;
        let total = native_total(&row, &m, &b.voltage)?;
        let package = b.voltage.package_terminal_currents_a(&x)?;
        rating &= x[0] <= 6.1
            && x[1] >= -2.
            && x[0] - x[1] <= 18.
            && package[0].abs() <= 0.6
            && total[0].abs() <= 0.6
            && (273.15..=423.15).contains(&(298.15 + x[29]));
        let scale = total
            .iter()
            .chain(package.iter())
            .map(|a| a.abs())
            .fold(0., f64::max);
        for e in [
            x[32] + x[31],
            x[33] + x[30],
            x[34] + (x[14] - x[10]) / b.voltage.source_ohms,
            row.values[m.caps[5]] + x[34],
            row.values[m.caps[6]] - x[11] / b.voltage.load_ohms,
            total.iter().sum(),
            row.values[m.aux] - x[28],
        ] {
            kcl = kcl.max(e.abs());
            rating &= e.abs() <= 1e-13 + 1e-8 * scale;
        }
        for i in 0..35 {
            min[i] = min[i].min(x[i]);
            max[i] = max[i].max(x[i]);
        }
        count += 1;
    }
    need(
        count == r.points
            && close(previous.ok_or(Error::Dimension)?, stop, 1e-15, 2e-12)
            && maxstep <= hmax * (1. + 1e-8) + 1e-18,
        "complete TSTOP/hmax",
    )?;
    Ok(
        json!({"format_cost_only":true,"observed_points":count,"complete_raw_coverage":true,"binary_bytes":r.bytes,"actual_max_step_s":maxstep,"maximum_source_error_V":error,"maximum_native_CAP_KCL_error_A":kcl,"native_source_ratings_passed":rating,"minimum35":min,"maximum35":max,"model_Q_F_derivative_evaluated":false,"native_Qhistory_exported":false,"periodic_reference_qualified":false,"physical_qualified":false}),
    )
}
