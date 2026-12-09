//! Readback of actual accepted members. No solve, replacement state or rating law.
use super::*;
use operating_limits::Guard;

/// The established physical DC-to-Fourier route. None performs no model work.
#[allow(clippy::too_many_arguments)]
pub(super) fn seed(
    model: &ScaledModel<Model>,
    network: &Network,
    guard: Option<&Guard>,
    lattice: &hb::Lattice,
    source: &hb::Spectrum,
    physical: Option<&[f64]>,
    options: &crate::numerics::NewtonOptions,
    limits: &hb::AcceleratedLimits,
) -> Result<(Option<hb::Spectrum>, Option<Value>, Option<Value>)> {
    let Some(physical) = physical else {
        return Ok((None, None, None));
    };
    let initial = scale_initial(model, physical)?;
    model.admit_frequencies(&[0.])?;
    let zero = vec![0; lattice.orders.len()];
    let dc = (0..model.dimension())
        .map(|row| {
            source
                .get_accelerated(lattice, limits, row, &zero)
                .map(|v| v.re)
        })
        .collect::<Result<Vec<_>>>()?;
    let point = crate::linear::operating_point(model, &dc, &initial, options)?;
    let bias = guard
        .map(|g| g.point(model, network, &point.state, "actual_initialization_dc"))
        .transpose()?;
    let mut seed = hb::Spectrum::zeros_accelerated(model.dimension(), lattice, limits)?;
    for (row, value) in point.state.iter().enumerate() {
        seed.set_accelerated(
            lattice,
            limits,
            row,
            &zero,
            hb::Fourier { re: *value, im: 0. },
        )?;
    }
    Ok((
        Some(seed),
        Some(
            json!({"schema":"metaclaw.hb-dc-initialization/1","initial_physical_state_consumed":true,
        "initial_guess_only":true,"physical_dimension":model.dimension(),"dc_residual_norm":point.residual_norm,"dc_iterations":point.iterations}),
        ),
        bias,
    ))
}

pub(super) fn family(guard: &Guard, scope: &str, members: Vec<Value>) -> Result<Value> {
    if members.is_empty() && !guard.is_empty() {
        return Err(Error::InvalidInput("empty operating-limit family".into()));
    }
    let mut samples = 0usize;
    for member in &members {
        let count = member["checked_samples"].as_u64().ok_or(Error::Dimension)?;
        samples = samples
            .checked_add(usize::try_from(count).map_err(|_| Error::Budget)?)
            .ok_or(Error::Budget)?;
    }
    Ok(guard.member(
        scope,
        samples,
        json!({"members":members,"all_actual_members_checked":true}),
    ))
}

pub(super) fn spectrum(
    guard: &Guard,
    model: &ScaledModel<Model>,
    network: &Network,
    lattice: &hb::Lattice,
    spectrum: &hb::Spectrum,
    limits: &hb::AcceleratedLimits,
    slow: Option<&hb::Spectrum>,
) -> Result<Value> {
    model.admit_frequencies(&lattice.frequencies_accelerated(limits)?)?;
    let count = lattice.modes_accelerated(limits)?.len();
    let truncate = |s: &hb::Spectrum| -> Result<hb::Spectrum> {
        s.get_accelerated(lattice, limits, 0, &vec![0; lattice.orders.len()])?;
        if s.dimension < model.dimension()
            || s.coefficients.len() != s.dimension.checked_mul(count).ok_or(Error::Budget)?
        {
            return Err(Error::Dimension);
        }
        Ok(hb::Spectrum {
            dimension: model.dimension(),
            coefficients: s.coefficients[..model.dimension() * count].to_vec(),
        })
    };
    let state = truncate(spectrum)?;
    let slow = slow.map(truncate).transpose()?;
    let view = crate::characterization::refinement::RefinedSolution {
        continuation_history: vec![],
        base_lattice: None,
        lattice: lattice.clone(),
        spectrum: state,
        low_order_aft_indicator: 0.,
        high_order_aft_indicator: 0.,
        harmonic_indicator: 0.,
        reports: vec![],
    };
    let reader = operating_limits::DomainObserver {
        guard,
        model,
        network,
        dimension: model.dimension(),
    };
    let evidence = crate::characterization::check_operating_domain_with_slow(
        &reader,
        &view,
        limits,
        !guard.is_empty(),
        slow.as_ref(),
    )
    .map_err(|error| {
        refusal(
            error,
            "hb_aft_member",
            json!({"lattice":lattice,"source":"enclosing_request_analysis"}),
        )
    })?;
    bound(
        Ok(guard.member(
            "hb_aft_grid",
            if guard.is_empty() {
                0
            } else {
                evidence.samples
            },
            json!(evidence),
        )),
        json!({"kind":"hb_aft_grid","lattice":lattice,"source_reference":"enclosing_circuit_request.analysis"}),
    )
}

pub(super) fn refinement(
    guard: &Guard,
    model: &ScaledModel<Model>,
    network: &Network,
    solved: &crate::characterization::refinement::RefinedSolution,
    limits: &hb::AcceleratedLimits,
) -> Result<Value> {
    let mut members = Ledger::default();
    for item in &solved.continuation_history {
        let base: hb::Lattice =
            serde_json::from_value(item["base_lattice"].clone()).map_err(|_| Error::Dimension)?;
        let high: Vec<usize> =
            serde_json::from_value(item["higher_orders"].clone()).map_err(|_| Error::Dimension)?;
        let reports: Vec<hb::AcceleratedReport> =
            serde_json::from_value(item["refinement_refusal"]["reports"].clone())
                .map_err(|_| Error::Dimension)?;
        members.extend(refinement_reports(
            guard, model, network, &base, &high, &reports, limits,
        )?)?;
    }
    let base = solved.base_lattice.as_ref().ok_or(Error::Dimension)?;
    members.extend(refinement_reports(
        guard,
        model,
        network,
        base,
        &solved.lattice.orders,
        &solved.reports,
        limits,
    )?)?;
    family(guard, "every_hb_refinement_member", members.into_members())
}

fn refinement_reports(
    guard: &Guard,
    model: &ScaledModel<Model>,
    network: &Network,
    base: &hb::Lattice,
    high: &[usize],
    reports: &[hb::AcceleratedReport],
    limits: &hb::AcceleratedLimits,
) -> Result<Vec<Value>> {
    if reports.len() != 4 {
        return Err(Error::Dimension);
    }
    let mut result = Vec::new();
    for (index, report) in reports.iter().enumerate() {
        let l = hb::Lattice::new_accelerated(
            base.fundamentals_hz.clone(),
            if index < 2 {
                base.orders.clone()
            } else {
                high.to_vec()
            },
            if index % 2 == 0 {
                base.oversample
            } else {
                base.oversample.checked_mul(2).ok_or(Error::Budget)?
            },
            limits,
        )?;
        let solved = report.solution.as_ref().ok_or(Error::InvalidInput(
            "missing accepted refinement member".into(),
        ))?;
        result.push(bound(spectrum(guard,model,network,&l,&solved.spectrum,limits,None),json!({"kind":"hb_refinement_member","index":index,"lattice":l,"source_reference":"enclosing_circuit_request.analysis"}))?);
    }
    Ok(result)
}

pub(super) fn trajectory(
    guard: &Guard,
    model: &ScaledModel<Model>,
    network: &Network,
    trajectory: &periodic::Trajectory,
    options: &periodic::TimeOptions,
) -> Result<Value> {
    let dimension = trajectory.states.first().ok_or(Error::Dimension)?.len();
    if dimension < model.dimension() {
        return Err(Error::Dimension);
    }
    if options.method != trajectory.method {
        return Err(Error::InvalidInput(
            "trajectory sampling method differs from admitted time options".into(),
        ));
    }
    if guard.is_empty() {
        let mut count = 0usize;
        periodic::visit_trajectory_samples(trajectory, &mut |_, _| {
            count = count.checked_add(1).ok_or(Error::Budget)?;
            Ok(())
        })?;
        return Ok(guard.member("actual_endpoint_and_stage_samples",0,json!({
            "checked_state_samples":count,"checked_device_samples":0,"device_extrema":{},
            "continuous_time_bound":false,"not_applicable_reason":"no semiconductor operating contracts in the exact parsed network"
        })));
    }
    let reader = operating_limits::DomainObserver {
        guard,
        model,
        network,
        dimension,
    };
    let evidence=periodic::sampled_trajectory_operating_domain(&reader,trajectory,options).map_err(|error|refusal(error,"actual_trajectory",json!({"method":trajectory.method,"start_time_s":trajectory.start_time_s,"step_s":trajectory.step_s,"source":"enclosing_request_analysis"})))?;
    bound(
        Ok(guard.member(
            "actual_endpoint_and_stage_samples",
            evidence.checked_state_samples,
            json!(evidence),
        )),
        json!({"kind":"trajectory","method":trajectory.method,"start_time_s":trajectory.start_time_s,"step_s":trajectory.step_s,"steps":trajectory.states.len()-1,"source_reference":"enclosing_circuit_request.analysis"}),
    )
}

pub(super) fn envelope(
    guard: &Guard,
    model: &ScaledModel<Model>,
    network: &Network,
    lattice: &hb::Lattice,
    initial: &hb::Spectrum,
    points: &[envelope::Point],
    limits: &hb::AcceleratedLimits,
) -> Result<Value> {
    let mut members = Ledger::default();
    members.push(bound(spectrum(guard,model,network,lattice,initial,limits,None),json!({"kind":"envelope_initial_hb","index":0,"time_s":0.,"source_reference":"enclosing_circuit_request.analysis"}))?)?;
    let (mut previous, mut time) = (initial, 0.);
    for (index, point) in points.iter().enumerate() {
        let dt = point.time_s - time;
        if !dt.is_finite()
            || dt <= 0.
            || previous.dimension != point.spectrum.dimension
            || previous.coefficients.len() != point.spectrum.coefficients.len()
        {
            return Err(Error::Dimension);
        }
        let mut slow = point.spectrum.clone();
        for (d, (to, from)) in slow.coefficients.iter_mut().zip(
            point
                .spectrum
                .coefficients
                .iter()
                .zip(&previous.coefficients),
        ) {
            d.re = (to.re - from.re) / dt;
            d.im = (to.im - from.im) / dt;
        }
        members.push(bound(spectrum(
            guard,
            model,
            network,
            lattice,
            &point.spectrum,
            limits,
            Some(&slow),
        ),json!({"kind":"envelope_accepted_point","index":index,"time_s":point.time_s,"previous_time_s":time,"source_reference":"enclosing_circuit_request.analysis"}))?)?;
        previous = &point.spectrum;
        time = point.time_s;
    }
    family(
        guard,
        "two_time_carrier_plus_discrete_slow_derivative",
        members.into_members(),
    )
}

pub(super) fn periodic_receipt(guard: &Guard, value: &Value) -> Result<Value> {
    let members = value["sampled_model_domain"]
        .as_array()
        .ok_or(Error::Dimension)?;
    if members.len() != 3 {
        return Err(Error::Dimension);
    }
    let members=members.iter().enumerate().map(|(index,value)|{
        let domain=value.get("domain").ok_or(Error::Dimension)?;
        let count=domain["checked_state_samples"].as_u64().ok_or(Error::Dimension)?;
        let steps=value["steps"].as_u64().filter(|n|*n>0).ok_or(Error::Dimension)?;
        let period=value["period_s"].as_f64().filter(|p|p.is_finite()&&*p>0.).ok_or(Error::NonFinite)?;
        bound(Ok(guard.member("actual_periodic_grid",if guard.is_empty(){0}else{usize::try_from(count).map_err(|_|Error::Budget)?},domain.clone())),json!({"index":index,"steps":steps,"period_s":period,"method":value["method"],"source_reference":"analysis.request"}))
    }).collect::<Result<Vec<_>>>()?;
    family(guard, "all_three_actual_periodic_grids", members)
}

pub(super) fn bandlimited(
    guard: &Guard,
    model: &ScaledModel<Model>,
    network: &Network,
    report: &envelope::BandlimitedReport,
    limits: &hb::AcceleratedLimits,
) -> Result<Value> {
    let mut members = Ledger::default();
    for (index, member) in [
        &report.coarse,
        &report.refined,
        &report.aft_refined,
        &report.order_refined,
    ]
    .into_iter()
    .enumerate()
    {
        let Some(member) = member else {
            if report.completed {
                return Err(Error::Dimension);
            }
            continue;
        };
        let l = hb::Lattice::new_accelerated(
            report.lattice.fundamentals_hz.clone(),
            if index == 3 {
                report
                    .lattice
                    .orders
                    .iter()
                    .map(|k| {
                        k.checked_mul(2)
                            .and_then(|k| k.checked_add(1))
                            .ok_or(Error::Budget)
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                report.lattice.orders.clone()
            },
            if index >= 2 {
                report
                    .lattice
                    .oversample
                    .checked_mul(2)
                    .ok_or(Error::Budget)?
            } else {
                report.lattice.oversample
            },
            limits,
        )?;
        if let Some(initial) = &member.initial_hb.solution {
            members.push(envelope(
                guard,
                model,
                network,
                &l,
                &initial.spectrum,
                &member.points,
                limits,
            )?)?;
        } else if member.completed {
            return Err(Error::Dimension);
        }
    }
    family(
        guard,
        "all_actual_bandlimited_envelope_members",
        members.into_members(),
    )
}

pub(super) fn adaptive(
    guard: &Guard,
    model: &ScaledModel<Model>,
    network: &Network,
    points: &[crate::adaptive::Point],
) -> Result<Value> {
    let n = model.dimension();
    if points.len() < 2
        || points.windows(2).any(|p| {
            !p[0].time_s.is_finite() || !p[1].time_s.is_finite() || p[1].time_s <= p[0].time_s
        })
    {
        return Err(Error::Dimension);
    }
    for point in points {
        if point.state.len() != n {
            return Err(Error::Dimension);
        }
        crate::finite(&point.state)?;
    }
    let mut extrema =
        std::collections::BTreeMap::<String, std::collections::BTreeMap<String, [f64; 2]>>::new();
    let times = points.iter().map(|p| p.time_s).collect::<Vec<_>>();
    let states = points.iter().map(|p| p.state.clone()).collect::<Vec<_>>();
    periodic::visit_nonuniform_samples(&times, &states, &mut |i, state, derivative| {
        let point = &points[i];
        for report in guard.reports(model, network, state, derivative)? {
            if !report.within_model_domain {
                return Err(Error::AnalysisFailure {
                    stage: "actual adaptive point exceeds a declared model limit".into(),
                    receipt: json!({"schema":"metaclaw.circuit-operating-limits-refusal/1","all_passed":false,"member":{"kind":"adaptive_accepted_point","source":"enclosing_request_analysis"},"source_reference":"enclosing_circuit_request.analysis","sample_index":i,"time_s":point.time_s,"checked_samples":i+1,"planned_samples":points.len(),"operating_limit":report}),
                });
            }
            let ranges = extrema.entry(report.device_id).or_default();
            if let Some(values) = report.observations.as_object() {
                for (key, value) in values {
                    if let Some(value) = value.as_f64() {
                        if !value.is_finite() {
                            return Err(Error::NonFinite);
                        }
                        let range = ranges.entry(key.clone()).or_insert([value, value]);
                        range[0] = range[0].min(value);
                        range[1] = range[1].max(value);
                    }
                }
            }
        }
        Ok(())
    })?;
    Ok(guard.member("actual_adaptive_nonuniform_points",if guard.is_empty(){0}else{points.len()},json!({"device_extrema":extrema,"derivative_convention":"local nonuniform three-point polynomial; two-point secant when only two accepted points exist","all_actual_midpoints_and_endpoints":true})))
}

pub(super) fn existing_initialization(analysis: &Analysis, dimension: usize) -> Option<Value> {
    let (field, purpose, physical) = match analysis {
        Analysis::HbRefined {
            initial_fourier_guess,
            ..
        } => {
            if initial_fourier_guess.is_some() {
                (
                    "analysis.initial_fourier_guess",
                    "explicit_physical_fourier_guess",
                    false,
                )
            } else {
                (
                    "analysis.initial_physical_state",
                    "physical_dc_initial_guess",
                    true,
                )
            }
        }
        Analysis::BandlimitedEnvelope { options, .. } if options.initial_state.is_some() => (
            "analysis.options.initial_state",
            "fresh_dc_guess_per_actual_member",
            true,
        ),
        Analysis::Transient { .. }
        | Analysis::TransientSparse { .. }
        | Analysis::AdaptiveTransient { .. } => {
            ("analysis.initial", "physical_time_initial_guess", true)
        }
        Analysis::DrivenPss { .. } => ("analysis.initial", "physical_shooting_initial_guess", true),
        Analysis::PeriodicRf { .. } => (
            "analysis.request.initial",
            "physical_shooting_initial_guess",
            true,
        ),
        Analysis::AutonomousRf { .. } => (
            "analysis.request.initial",
            "physical_autonomous_initial_guess",
            true,
        ),
        Analysis::PowerCharacterization { .. } => (
            "analysis.request.initial_state",
            "fresh_dc_guess_per_termination",
            true,
        ),
        _ => return None,
    };
    Some(
        json!({"schema":"metaclaw.analysis-initialization/1","field":field,"purpose":purpose,"consumed":true,
        "initial_physical_state_consumed":physical,"initial_guess_only":true,"physical_dimension":dimension}),
    )
}

pub(super) fn refusal(error: Error, scope: &str, member: Value) -> Error {
    let (stage, original) = match error {
        Error::AnalysisFailure { stage, receipt } => (stage, receipt),
        other => (other.to_string(), Value::Null),
    };
    let checked = original
        .get("checked_samples")
        .cloned()
        .or_else(|| {
            original
                .get("partial")
                .and_then(|p| p.get("checked_state_samples"))
                .cloned()
        })
        .unwrap_or(Value::Null);
    Error::AnalysisFailure {
        stage: format!("required operating limit refused: {scope}"),
        receipt: json!({"schema":"metaclaw.circuit-operating-limits-refusal/1","all_passed":false,"scope":scope,"member":member,"source_reference":"enclosing_circuit_request.analysis","checked_samples":checked,"original_stage":stage,"original_receipt":original}),
    }
}

pub(super) fn bound(value: Result<Value>, binding: Value) -> Result<Value> {
    match value {
        Ok(mut value) => {
            value["member_binding"] = binding;
            Ok(value)
        }
        Err(error) => Err(refusal(error, "actual_analysis_member", binding)),
    }
}

pub(super) const MAX_EVIDENCE_BYTES: usize = 64 * 1024 * 1024;
#[derive(Default)]
pub(super) struct Ledger {
    members: Vec<Value>,
    bytes: usize,
}
impl Ledger {
    pub(super) fn push(&mut self, value: Value) -> Result<()> {
        let value = as_member(value);
        let bytes = serde_json::to_vec(&value)
            .map_err(|_| Error::NonFinite)?
            .len();
        let total = self.bytes.checked_add(bytes).ok_or(Error::Budget)?;
        if total > MAX_EVIDENCE_BYTES {
            return Err(Error::Budget);
        }
        self.members.push(value);
        self.bytes = total;
        Ok(())
    }
    fn extend(&mut self, values: Vec<Value>) -> Result<()> {
        for value in values {
            self.push(value)?;
        }
        Ok(())
    }
    fn into_members(self) -> Vec<Value> {
        self.members
    }
}
fn as_member(mut value: Value) -> Value {
    if value["schema"] == "metaclaw.circuit-operating-limits/1" {
        value
            .as_object_mut()
            .expect("certificate object")
            .remove("model_contracts");
        value["schema"] = json!("metaclaw.circuit-operating-limit-member/1");
        value["model_contracts_reference"] = json!("result.operating_limits.model_contracts");
    }
    value
}
pub(super) fn root_family(guard: &Guard, scope: &str, ledger: Ledger) -> Result<Value> {
    let member = family(guard, scope, ledger.into_members())?;
    let checked = member["checked_samples"].as_u64().ok_or(Error::Dimension)?;
    Ok(guard.certificate(
        scope,
        usize::try_from(checked).map_err(|_| Error::Budget)?,
        member["evidence"].clone(),
    ))
}

#[derive(Default)]
pub(super) struct AcceptedStages {
    summary: Option<Value>,
    coordinates: Vec<Value>,
    coordinate_bytes: usize,
}
impl AcceptedStages {
    pub(super) fn push(&mut self, trajectory: &periodic::Trajectory, value: Value) -> Result<()> {
        let start = trajectory.start_time_s;
        let end = start + trajectory.duration_s();
        crate::finite(&[start, end])?;
        if end <= start {
            return Err(Error::Dimension);
        }
        if let Some(prior) = self.coordinates.last()
            && prior["end_time_s"].as_f64() != Some(start)
        {
            return Err(Error::InvalidInput(
                "accepted halfstep coordinates must be contiguous".into(),
            ));
        }
        let coordinate = json!({"index":self.coordinates.len(),"start_time_s":start,"end_time_s":end,"step_s":trajectory.step_s,
            "steps":trajectory.states.len()-1,"stage_states":trajectory.stage_states.len(),"checked_samples":value["checked_samples"]});
        let bytes = serde_json::to_vec(&coordinate)
            .map_err(|_| Error::NonFinite)?
            .len();
        let total = self
            .coordinate_bytes
            .checked_add(bytes)
            .ok_or(Error::Budget)?;
        if total > MAX_EVIDENCE_BYTES {
            return Err(Error::Budget);
        }
        if let Some(summary) = &mut self.summary {
            let a = summary["checked_samples"]
                .as_u64()
                .ok_or(Error::Dimension)?;
            let b = value["checked_samples"].as_u64().ok_or(Error::Dimension)?;
            summary["checked_samples"] = json!(a.checked_add(b).ok_or(Error::Budget)?);
            for field in ["checked_state_samples", "checked_device_samples"] {
                let a = summary["evidence"][field]
                    .as_u64()
                    .ok_or(Error::Dimension)?;
                let b = value["evidence"][field].as_u64().ok_or(Error::Dimension)?;
                summary["evidence"][field] = json!(a.checked_add(b).ok_or(Error::Budget)?);
            }
            let incoming = value["evidence"]["device_extrema"]
                .as_object()
                .ok_or(Error::Dimension)?;
            let old = summary["evidence"]["device_extrema"]
                .as_object_mut()
                .ok_or(Error::Dimension)?;
            if old.keys().collect::<Vec<_>>() != incoming.keys().collect::<Vec<_>>() {
                return Err(Error::Dimension);
            }
            for (id, fields) in incoming {
                for (key, range) in fields.as_object().ok_or(Error::Dimension)? {
                    let lo = range[0].as_f64().ok_or(Error::NonFinite)?;
                    let hi = range[1].as_f64().ok_or(Error::NonFinite)?;
                    crate::finite(&[lo, hi])?;
                    if let Some(prior) = old
                        .get_mut(id)
                        .and_then(Value::as_object_mut)
                        .ok_or(Error::Dimension)?
                        .get_mut(key)
                    {
                        let a = prior[0].as_f64().ok_or(Error::NonFinite)?;
                        let b = prior[1].as_f64().ok_or(Error::NonFinite)?;
                        *prior = json!([a.min(lo), b.max(hi)]);
                    } else {
                        old.get_mut(id)
                            .and_then(Value::as_object_mut)
                            .ok_or(Error::Dimension)?
                            .insert(key.clone(), range.clone());
                    }
                }
            }
        } else {
            self.summary = Some(value);
        }
        self.coordinates.push(coordinate);
        self.coordinate_bytes = total;
        Ok(())
    }
    pub(super) fn finish(mut self) -> Result<Value> {
        let mut summary = self.summary.take().ok_or(Error::Dimension)?;
        summary["scope"] = json!("all_actual_adaptive_accepted_halfstep_samples");
        summary["member"]["scope"] = summary["scope"].clone();
        summary["member_binding"] = json!({"kind":"adaptive_accepted_halfsteps","segments":self.coordinates,
            "sample_count_basis":"actual_checked_visits_including_shared_boundaries","error_estimate_and_rejected_trials_included":false});
        Ok(summary)
    }
    pub(super) fn partial(&self) -> Value {
        json!({"schema":"metaclaw.partial-operating-limit-visits/1","all_passed":false,
        "completed_segments":self.coordinates,"checked_samples":self.summary.as_ref().map(|s|s["checked_samples"].clone()),
        "device_extrema":self.summary.as_ref().map(|s|s["evidence"]["device_extrema"].clone())})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compact_ledger_refuses_capacity_without_dropping_the_existing_prefix() {
        let mut ledger = Ledger {
            members: vec![json!({"prefix":true})],
            bytes: MAX_EVIDENCE_BYTES,
        };
        assert!(matches!(
            ledger.push(json!({"next":true})),
            Err(Error::Budget)
        ));
        assert_eq!(ledger.members, vec![json!({"prefix":true})]);
    }
    #[test]
    fn adaptive_summary_preserves_each_segment_counts_extrema_and_ideal_no_contract_case() {
        let guard = Guard::new(&Network {
            node_count: 1,
            elements: vec![],
        })
        .unwrap();
        let member = |samples, device_samples, lo, hi| {
            guard.member("actual_endpoint_and_stage_samples",samples,json!({
            "checked_state_samples":3,"checked_device_samples":device_samples,"device_extrema":{"example":{"dx":[lo,hi]}}
        }))
        };
        let trajectory = |start| periodic::Trajectory {
            periodic_reference: None,
            method: periodic::IntegrationMethod::TrBdf2,
            start_time_s: start,
            step_s: 0.5,
            states: vec![vec![0.], vec![1.]],
            stage_states: vec![vec![0.5]],
            maximum_step_equation_residual: 0.,
            nonlinear_iterations: 0,
            initial_projection: None,
            roundoff: None,
        };
        let mut summary = AcceptedStages::default();
        summary
            .push(&trajectory(0.), member(3, 3, -2., 4.))
            .unwrap();
        summary
            .push(&trajectory(0.5), member(3, 3, -5., 2.))
            .unwrap();
        assert!(
            summary
                .push(&trajectory(0.7), member(3, 3, 0., 0.))
                .is_err()
        );
        let value = summary.finish().unwrap();
        assert_eq!(value["checked_samples"], 6);
        assert_eq!(value["member"]["scope"], value["scope"]);
        assert_eq!(value["evidence"]["checked_state_samples"], 6);
        assert_eq!(value["evidence"]["checked_device_samples"], 6);
        assert_eq!(
            value["evidence"]["device_extrema"]["example"]["dx"],
            json!([-5., 4.])
        );
        assert_eq!(
            value["member_binding"]["segments"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        let mut ideal = AcceptedStages::default();
        let value = guard.member(
            "actual_endpoint_and_stage_samples",
            0,
            json!({"checked_state_samples":3,"checked_device_samples":0,"device_extrema":{}}),
        );
        ideal.push(&trajectory(0.), value.clone()).unwrap();
        ideal.push(&trajectory(0.5), value).unwrap();
        let value = ideal.finish().unwrap();
        assert_eq!(value["checked_samples"], 0);
        assert_eq!(value["evidence"]["checked_state_samples"], 6);
    }
}
