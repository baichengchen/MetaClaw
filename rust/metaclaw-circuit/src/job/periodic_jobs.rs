//! Physical-coordinate jobs with independently solved time/frequency rosters.
use super::*;
use crate::network::Element;
use num_complex::Complex64;

/// A known empty parsed guard roster permits shape/finite/count observation,
/// without introducing any device or equation evaluation.
fn ideal_domain(
    orbit: &periodic::PeriodicOrbit,
    options: &periodic::TimeOptions,
    dimension: usize,
) -> Result<periodic::SampledOperatingDomain> {
    let t = &orbit.trajectory;
    if t.method != options.method
        || t.start_time_s != 0.
        || !orbit.period_s.is_finite()
        || orbit.period_s <= 0.
        || (t.duration_s() - orbit.period_s).abs() > 1e-12 * orbit.period_s
        || orbit.source_samples.len() != t.states.len()
        || orbit.stage_source_samples.len() != t.stage_states.len()
    {
        return Err(Error::InvalidInput(
            "ideal periodic member shape/time/source binding".into(),
        ));
    }
    for vector in t
        .states
        .iter()
        .chain(&t.stage_states)
        .chain(&orbit.source_samples)
        .chain(&orbit.stage_source_samples)
    {
        if vector.len() != dimension {
            return Err(Error::Dimension);
        }
        crate::finite(vector)?;
    }
    let mut count = 0usize;
    periodic::visit_trajectory_samples(t, &mut |_, _| {
        count = count.checked_add(1).ok_or(Error::Budget)?;
        Ok(())
    })?;
    Ok(periodic::SampledOperatingDomain{checked_state_samples:count,checked_device_samples:0,device_extrema:Default::default(),
        derivative_convention:"actual method-specific finite-grid samples; no semiconductor model contracts in the parsed network".into(),continuous_time_bound:false})
}

#[cfg(test)]
#[path = "periodic_phase_receipt_tests.rs"]
mod phase_receipt_tests;

#[cfg(test)]
#[path = "periodic_matrix_error_tests.rs"]
mod matrix_error_tests;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PacProbe {
    pub offset_hz: f64,
    pub excitation: Vec<hb::Fourier>,
    pub output_orders: Vec<i32>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoiseRequest {
    pub passive_temperature_k: f64,
    pub em_temperature_k: f64,
    pub offsets_hz: Vec<f64>,
    pub input_orders: Vec<i32>,
    pub refined_input_orders: Vec<i32>,
    pub output_orders: Vec<i32>,
    /// PSD floor after dividing each state by its declared physical scale.
    pub absolute_scaled_psd_floor: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeriodicRfRequest {
    pub source: Waveform,
    pub initial: Vec<f64>,
    pub period_s: f64,
    pub steps_per_period: usize,
    /// All scales here are physical and must match the enclosing request.
    pub options: periodic::ShootingOptions,
    pub probes: Vec<PacProbe>,
    pub noise: Option<NoiseRequest>,
    pub state_refinement_tolerance: f64,
    pub response_refinement_tolerance: f64,
    pub noise_refinement_tolerance: f64,
    pub absolute_scaled_response_floor: f64,
    /// Fresh full-state stage/endpoint checks; not a continuous-time bound.
    #[serde(default)]
    pub require_model_limits: bool,
    #[serde(default)]
    pub output: Option<super::PeriodicOutput>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AutonomousRfRequest {
    pub dc_source: Vec<f64>,
    pub initial: Vec<f64>,
    pub initial_period_s: f64,
    pub period_bounds_s: [f64; 2],
    pub phase_reference: Vec<f64>,
    pub phase_normal: Vec<f64>,
    pub steps_per_period: usize,
    pub options: periodic::ShootingOptions,
    /// Output sideband orders are unused for phase projection and must be empty.
    pub phase_noise: Option<NoiseRequest>,
    pub state_refinement_tolerance: f64,
    pub period_refinement_tolerance: f64,
    pub noise_refinement_tolerance: f64,
    #[serde(default)]
    pub require_model_limits: bool,
    #[serde(default)]
    pub output: Option<super::PeriodicOutput>,
}

fn tolerance(value: f64, label: &str) -> Result<()> {
    if !value.is_finite() || value <= 0. || value >= 1. {
        return Err(Error::InvalidInput(label.into()));
    }
    Ok(())
}
fn physical_options(model: &ScaledModel<Model>, options: &periodic::ShootingOptions) -> Result<()> {
    if options.state_scales != model.state_scales
        || options.time.state_scales != model.state_scales
        || options.time.equation_scales != model.equation_scales
    {
        return Err(Error::InvalidInput(
            "periodic physical scales must match the enclosing circuit".into(),
        ));
    }
    Ok(())
}
fn periodic_source(source: &Waveform, n: usize, period: f64) -> Result<()> {
    source.validate(n)?;
    if source.rf_turn_on.is_some() {
        return Err(Error::InvalidInput(
            "finite RF turn-on is not a periodic source".into(),
        ));
    }
    if !period.is_finite() || period <= 0. {
        return Err(Error::InvalidInput("positive PSS period".into()));
    }
    for tone in &source.cosines {
        let cycles = period * tone.frequency_hz;
        if !cycles.is_finite() || (cycles - cycles.round()).abs() > 1e-10 * cycles.abs().max(1.) {
            return Err(Error::InvalidInput(
                "source is not periodic over the declared orbit".into(),
            ));
        }
    }
    Ok(())
}
fn counts(steps: usize) -> Result<[usize; 3]> {
    if steps < 8 {
        return Err(Error::InvalidInput(
            "at least eight base periodic steps".into(),
        ));
    }
    Ok([
        steps,
        steps.checked_mul(2).ok_or(Error::Budget)?,
        steps.checked_mul(4).ok_or(Error::Budget)?,
    ])
}
fn orbit_error(
    a: &periodic::PeriodicOrbit,
    b: &periodic::PeriodicOrbit,
    scales: &[f64],
) -> Result<f64> {
    let x = &a.trajectory.states;
    let y = &b.trajectory.states;
    if y.len() != 2 * (x.len() - 1) + 1 || scales.len() != x[0].len() {
        return Err(Error::Dimension);
    }
    let mut maximum = 0f64;
    for (i, state) in x.iter().enumerate() {
        for ((x, y), scale) in state.iter().zip(&y[2 * i]).zip(scales) {
            maximum = maximum.max((x - y).abs() / scale);
        }
    }
    crate::finite(&[maximum])?;
    Ok(maximum)
}
fn matrix_json(matrix: &[Vec<Complex64>]) -> Value {
    json!(
        matrix
            .iter()
            .map(|row| row
                .iter()
                .map(|z| hb::Fourier::from(*z))
                .collect::<Vec<_>>())
            .collect::<Vec<_>>()
    )
}
fn matrix_error(
    a: &[Vec<Complex64>],
    b: &[Vec<Complex64>],
    scales: &[f64],
    floor: f64,
    covariance: bool,
) -> Result<f64> {
    if a.len() != b.len() || !floor.is_finite() || floor <= 0. || scales.is_empty() {
        return Err(Error::Dimension);
    }
    if scales.iter().any(|s| !s.is_finite() || *s <= 0.) {
        return Err(Error::InvalidInput(
            "finite positive refinement scales".into(),
        ));
    }
    let mut error = 0f64;
    for (r, (a, b)) in a.iter().zip(b).enumerate() {
        if a.len() != b.len() {
            return Err(Error::Dimension);
        }
        for (c, (a, b)) in a.iter().zip(b).enumerate() {
            let value = complex_refinement_error(
                *a,
                *b,
                floor,
                scales[c % scales.len()],
                if covariance {
                    scales[r % scales.len()]
                } else {
                    1.
                },
            )?;
            error = error.max(value);
        }
    }
    crate::finite(&[error])?;
    Ok(error)
}
/// Algebraically cancel coordinate scaling from the relative indicator; only
/// its absolute floor needs the scale product. A common component reference
/// bounds complex norms/subtraction. Positive mantissa/exponent arithmetic
/// keeps the physical floor representable even when sr*sc would overflow or
/// underflow. A nonzero final indicator below binary64 range refuses rather
/// than becoming a false exact-zero refinement result.
fn complex_refinement_error(
    a: Complex64,
    b: Complex64,
    floor: f64,
    column_scale: f64,
    row_scale: f64,
) -> Result<f64> {
    crate::finite(&[a.re, a.im, b.re, b.im])?;
    if a == b {
        return Ok(0.);
    }
    let reference = a.re.abs().max(a.im.abs()).max(b.re.abs()).max(b.im.abs());
    if reference == 0. {
        return Ok(0.);
    }
    let a = a / reference;
    let b = b / reference;
    let difference = (a - b).norm();
    if difference == 0. {
        return Err(Error::InvalidInput(
            "nonzero periodic refinement difference below binary64 range".into(),
        ));
    }
    let magnitude = a.norm().max(b.norm());
    let parts = |value: f64| {
        let (bits, adjustment) = if value.is_subnormal() {
            ((value * 4_503_599_627_370_496.).to_bits(), -52)
        } else {
            (value.to_bits(), 0)
        };
        let exponent = ((bits >> 52) & 0x7ff) as i32 - 1023 + adjustment;
        let mantissa = f64::from_bits((bits & ((1u64 << 52) - 1)) | (1023u64 << 52));
        (mantissa, exponent)
    };
    let (mut mantissa, mut exponent) = (1., 0);
    for value in [floor, column_scale, row_scale] {
        let (m, e) = parts(value);
        mantissa *= m;
        exponent += e;
    }
    let (m, e) = parts(reference);
    mantissa /= m;
    exponent -= e;
    let (mantissa, adjustment) = parts(mantissa);
    exponent += adjustment;
    if exponent <= -2 {
        return Ok(difference / magnitude);
    }
    if exponent <= 1 {
        return Ok(difference / magnitude.max(mantissa * 2f64.powi(exponent)));
    }
    let mut value = difference / mantissa;
    while exponent > 0 {
        let step = exponent.min(512);
        value *= 2f64.powi(-step);
        exponent -= step;
        if value == 0. {
            return Err(Error::InvalidInput(
                "nonzero periodic refinement indicator below binary64 range".into(),
            ));
        }
    }
    crate::finite(&[value])?;
    Ok(value)
}
fn noise_admit(request: &NoiseRequest, phase: bool) -> Result<()> {
    if !request.passive_temperature_k.is_finite()
        || request.passive_temperature_k <= 0.
        || !request.em_temperature_k.is_finite()
        || request.em_temperature_k <= 0.
        || !request.absolute_scaled_psd_floor.is_finite()
        || request.absolute_scaled_psd_floor <= 0.
        || request.offsets_hz.is_empty()
        || request.offsets_hz.len() > 32
        || request
            .offsets_hz
            .iter()
            .enumerate()
            .any(|(i, f)| !f.is_finite() || *f == 0. || request.offsets_hz[..i].contains(f))
        || request.input_orders.is_empty()
        || request.refined_input_orders.len() <= request.input_orders.len()
        || request
            .input_orders
            .iter()
            .any(|k| !request.refined_input_orders.contains(k))
        || (phase && !request.output_orders.is_empty())
    {
        return Err(Error::InvalidInput(
            "explicit noise temperature, offsets and strictly expanded input-sideband roster"
                .into(),
        ));
    }
    for orders in [&request.input_orders, &request.refined_input_orders] {
        if orders.len() > 129
            || orders
                .iter()
                .enumerate()
                .any(|(i, k)| orders[..i].contains(k))
        {
            return Err(Error::InvalidInput("unique bounded noise sidebands".into()));
        }
    }
    Ok(())
}
fn covariance_job<M: DaeModel, N: periodic::NoiseModel>(
    model: &M,
    orbits: &[periodic::PeriodicOrbit],
    noise: &N,
    request: &NoiseRequest,
    options: &periodic::TimeOptions,
    scales: &[f64],
    tol: f64,
) -> Result<Value> {
    let mut records = Vec::new();
    let mut gate_errors = Vec::new();
    for &offset in &request.offsets_hz {
        let mut previous: Option<Vec<Vec<Complex64>>> = None;
        for (grid, orbit) in orbits.iter().enumerate() {
            let result = periodic::cyclostationary_noise(
                model,
                orbit,
                noise,
                offset,
                &request.refined_input_orders,
                &request.output_orders,
                options,
            )?;
            if let Some(old) = &previous {
                gate_errors.push(matrix_error(
                    old,
                    &result.covariance,
                    scales,
                    request.absolute_scaled_psd_floor,
                    true,
                )?);
            }
            previous = Some(result.covariance.clone());
            records.push(json!({"grid":grid,"offset_hz":offset,"input_frequencies_hz":result.input_frequencies_hz,"output_frequencies_hz":result.output_frequencies_hz,"channel_names":result.channel_names,"covariance":matrix_json(&result.covariance),"statistics":result.statistics}));
        }
        let reduced = periodic::cyclostationary_noise(
            model,
            &orbits[2],
            noise,
            offset,
            &request.input_orders,
            &request.output_orders,
            options,
        )?;
        let expanded = previous.as_ref().ok_or(Error::Dimension)?;
        gate_errors.push(matrix_error(
            &reduced.covariance,
            expanded,
            scales,
            request.absolute_scaled_psd_floor,
            true,
        )?);
        records.push(json!({"grid":2,"offset_hz":offset,"reduced_input_orders":request.input_orders,"covariance":matrix_json(&reduced.covariance),"statistics":reduced.statistics}));
    }
    let value = json!({"psd_convention":"two-sided PSD/Hz; full cross-sideband covariance","records":records,"grid_and_sideband_indicators":gate_errors,"omitted_sideband_error_bounded":false});
    if gate_errors.iter().any(|e| *e > tol) {
        return Err(Error::AnalysisFailure {
            stage: "periodic noise grid/sideband refinement failed".into(),
            receipt: value,
        });
    }
    Ok(value)
}
fn with_covariance(
    model: &Model,
    network: &Network,
    orbits: &[periodic::PeriodicOrbit],
    request: &NoiseRequest,
    options: &periodic::TimeOptions,
    scales: &[f64],
    tol: f64,
) -> Result<Value> {
    let inner = periodic::NetworkNoise::with_channel_limit(
        network,
        request.passive_temperature_k,
        options.maximum_noise_channels,
    )?;
    match &model.kind {
        ModelKind::Lumped(_) => {
            covariance_job(model, orbits, &inner, request, options, scales, tol)
        }
        ModelKind::Coupled(coupled) => {
            let noise = coupled.noise_with_channel_limit(
                &inner,
                request.em_temperature_k,
                options.maximum_noise_channels,
            )?;
            covariance_job(model, orbits, &noise, request, options, scales, tol)
        }
    }
}
pub(super) fn driven(
    model: &ScaledModel<Model>,
    network: &Network,
    request: PeriodicRfRequest,
) -> Result<Value> {
    driven_guarded(model, network, request, false)
}
pub(super) fn driven_guarded(
    model: &ScaledModel<Model>,
    network: &Network,
    request: PeriodicRfRequest,
    generic_guard: bool,
) -> Result<Value> {
    let known_ideal = generic_guard
        && model
            .model
            .limit_context
            .as_ref()
            .is_some_and(|(guard, _)| guard.is_empty());
    physical_options(model, &request.options)?;
    periodic_source(&request.source, model.dimension(), request.period_s)?;
    for (value, label) in [
        (request.state_refinement_tolerance, "orbit refinement"),
        (request.response_refinement_tolerance, "PAC refinement"),
        (request.noise_refinement_tolerance, "noise refinement"),
    ] {
        tolerance(value, label)?;
    }
    if request.probes.len() > 64
        || !request.absolute_scaled_response_floor.is_finite()
        || request.absolute_scaled_response_floor <= 0.
    {
        return Err(Error::Budget);
    }
    if let Some(noise) = &request.noise {
        noise_admit(noise, false)?;
    }
    if let Some(output) = &request.output {
        super::output::admit_periodic_output(
            output,
            model.dimension(),
            request.steps_per_period,
            &request.probes,
            request.noise.as_ref(),
        )?;
    }
    let mut receipt =
        json!({"analysis":"periodic_rf","physical_qualified":false,"orbits":[],"probes":[]});
    let run = (|| -> Result<()> {
        let mut orbits = Vec::new();
        let mut initial = request.initial.clone();
        for steps in counts(request.steps_per_period)? {
            let orbit = periodic::driven_pss(
                &model.model,
                &request.source,
                &initial,
                request.period_s,
                steps,
                &request.options,
            )?;
            if request.require_model_limits || known_ideal {
                let domain = if known_ideal && !request.require_model_limits {
                    ideal_domain(&orbit, &request.options.time, model.dimension())?
                } else if generic_guard {
                    periodic::validate_periodic_orbit(&model.model, &orbit, &request.options.time)?;
                    periodic::sampled_trajectory_operating_domain(&model.model,&orbit.trajectory,&request.options.time).map_err(|e|advanced_limits::refusal(e,"periodic_rf_actual_grid",json!({"steps":steps,"period_s":orbit.period_s,"source":"analysis.request.source"})))?
                } else {
                    periodic::sampled_operating_domain(&model.model, &orbit, &request.options.time)?
                };
                if receipt.get("sampled_model_domain").is_none() {
                    receipt["sampled_model_domain"] = json!([]);
                }
                receipt["sampled_model_domain"]
                    .as_array_mut()
                    .unwrap()
                    .push(if generic_guard{json!({"domain":domain,"steps":steps,"period_s":orbit.period_s,"method":orbit.trajectory.method})}else{json!(domain)});
            }
            initial = orbit.trajectory.states[0].clone();
            if request.output.is_none() {
                receipt["orbits"].as_array_mut().unwrap().push(json!(orbit));
            }
            orbits.push(orbit);
            if let Some(output) = &request.output {
                receipt.as_object_mut().unwrap().remove("orbits");
                receipt["output_projection"] =
                    super::output::periodic_output(&orbits, output, &vec![1.; model.dimension()])?;
            }
        }
        let errors = [
            orbit_error(&orbits[0], &orbits[1], &model.state_scales)?,
            orbit_error(&orbits[1], &orbits[2], &model.state_scales)?,
        ];
        receipt["state_refinement_indicators"] = json!(errors);
        if errors
            .iter()
            .any(|e| *e > request.state_refinement_tolerance)
        {
            return Err(Error::InvalidInput(
                "two successive full-state orbit refinements failed".into(),
            ));
        }
        let stability = periodic::floquet(&model.model, &orbits[2], &request.options.time)?;
        receipt["floquet"] = json!({"maximum_magnitude":stability.maximum_multiplier_magnitude,"multipliers":stability.multipliers.iter().map(|z|hb::Fourier::from(*z)).collect::<Vec<_>>()});
        for probe in &request.probes {
            let excitation = probe
                .excitation
                .iter()
                .copied()
                .map(Complex64::from)
                .collect::<Vec<_>>();
            let mut states = Vec::new();
            let mut responses = Vec::new();
            for orbit in &orbits {
                let response = periodic::periodic_small_signal(
                    &model.model,
                    orbit,
                    &excitation,
                    probe.offset_hz,
                    &probe.output_orders,
                    &request.options.time,
                )?;
                responses.push(json!({"physical_sideband_states":matrix_json(&response.sideband_states),"bloch_closure_norm":response.bloch_closure_norm,"maximum_equation_relative_residual":response.maximum_equation_relative_residual}));
                states.push(response.sideband_states);
            }
            let errors = [
                matrix_error(
                    &states[0],
                    &states[1],
                    &model.state_scales,
                    request.absolute_scaled_response_floor,
                    false,
                )?,
                matrix_error(
                    &states[1],
                    &states[2],
                    &model.state_scales,
                    request.absolute_scaled_response_floor,
                    false,
                )?,
            ];
            receipt["probes"].as_array_mut().unwrap().push(json!({"offset_hz":probe.offset_hz,"output_orders":probe.output_orders,"responses":responses,"grid_refinement_indicators":errors}));
            if errors
                .iter()
                .any(|e| *e > request.response_refinement_tolerance)
            {
                return Err(Error::InvalidInput(
                    "PAC time-grid refinement failed".into(),
                ));
            }
        }
        if let Some(noise) = &request.noise {
            receipt["noise"] = with_covariance(
                &model.model,
                network,
                &orbits,
                noise,
                &request.options.time,
                &model.state_scales,
                request.noise_refinement_tolerance,
            )?;
        }
        Ok(())
    })();
    match run {
        Ok(()) => Ok(receipt),
        Err(error) => Err(Error::AnalysisFailure {
            stage: error.to_string(),
            receipt: json!({"partial":receipt,"failure":error_receipt(&error)}),
        }),
    }
}
fn error_receipt(error: &Error) -> Value {
    match error {
        Error::AnalysisFailure { receipt, .. } => receipt.clone(),
        _ => Value::Null,
    }
}

struct Biased<'a> {
    model: &'a Model,
    source: &'a [f64],
}
impl DaeModel for Biased<'_> {
    fn frequency_jacobian_correction(
        &self,
        f: f64,
    ) -> Result<Vec<(usize, usize, num_complex::Complex64)>> {
        self.model.frequency_jacobian_correction(f)
    }
    fn admit_harmonic_balance(&self) -> Result<()> {
        self.model.admit_harmonic_balance()
    }

    fn linear_state_probes(&self) -> Result<Vec<crate::LinearStateProbe>> {
        self.model.linear_state_probes()
    }
    fn current_with_probes(&self, x: &[f64], probes: &[f64], out: &mut [f64]) -> Result<()> {
        self.model.current_with_probes(x, probes, out)?;
        for (value, bias) in out.iter_mut().zip(self.source) {
            *value -= bias;
        }
        crate::finite(out)
    }
    fn analytic_jacobian_with_probes(
        &self,
        x: &[f64],
        probes: &[f64],
    ) -> Result<Option<crate::JacobianEntries>> {
        self.model.analytic_jacobian_with_probes(x, probes)
    }
    fn nonlinear_charge_remainder(
        &self,
        reference: &[f64],
        state: &[f64],
        out: &mut [f64],
    ) -> Result<bool> {
        self.model.nonlinear_charge_remainder(reference, state, out)
    }
    fn dimension(&self) -> usize {
        self.model.dimension()
    }
    fn charge(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.model.charge(x, out)
    }
    fn charge_increment(&self, from: &[f64], to: &[f64], out: &mut [f64]) -> Result<()> {
        self.model.charge_increment(from, to, out)
    }
    fn charge_increment_with_witness(
        &self,
        from: &[f64],
        to: &[f64],
        out: &mut [f64],
    ) -> Result<Option<crate::ChargeIncrementWitness>> {
        self.model.charge_increment_with_witness(from, to, out)
    }
    fn current(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.model.current(x, out)?;
        for (v, b) in out.iter_mut().zip(self.source) {
            *v -= b;
        }
        crate::finite(out)
    }
    fn analytic_jacobian(&self, x: &[f64]) -> Result<Option<crate::JacobianEntries>> {
        self.model.analytic_jacobian(x)
    }
    fn admit_frequencies(&self, f: &[f64]) -> Result<()> {
        self.model.admit_frequencies(f)
    }
    fn admit_time_domain(&self) -> Result<()> {
        self.model.admit_time_domain()
    }
    fn admit_periodic_reference(
        &self,
        context: &crate::PeriodicReferenceContext,
    ) -> Result<Option<crate::PeriodicReferenceAdmission>> {
        self.model.admit_periodic_reference(context)
    }
    fn operating_limits(&self, x: &[f64], dx: &[f64]) -> Result<Vec<crate::OperatingLimit>> {
        self.model.operating_limits(x, dx)
    }
}
fn phase_job<N: periodic::NoiseModel>(
    model: &impl DaeModel,
    orbits: &[periodic::PeriodicOrbit],
    noise: &N,
    request: &NoiseRequest,
    options: &periodic::TimeOptions,
    tol: f64,
) -> Result<Value> {
    if orbits.len() != 3 {
        return Err(Error::Dimension);
    }
    let mut records = Vec::new();
    let mut psds = Vec::new();
    let mut errors = Vec::new();
    for (grid, orbit) in orbits.iter().enumerate() {
        let result = periodic::autonomous_phase_noise(
            model,
            orbit,
            noise,
            &request.offsets_hz,
            &request.refined_input_orders,
            options,
        )
        .map_err(|error| phase_failure(&records, request, options, tol,
            json!({"kind":"refined_time_grid","grid":grid,"intervals":orbit.trajectory.states.len()-1,"period_s":orbit.period_s,"input_orders":request.refined_input_orders}), error))?;
        psds.push(result.phase_two_sided_psd.clone());
        records.push(json!({"period_s":orbit.period_s,"phase_two_sided_psd":result.phase_two_sided_psd,"ssb_dbc_per_hz":result.ssb_dbc_per_hz,"maximum_adjoint_normalization_error":result.maximum_adjoint_normalization_error,"statistics":result.statistics}));
    }
    let reduced = periodic::autonomous_phase_noise(
        model,
        &orbits[2],
        noise,
        &request.offsets_hz,
        &request.input_orders,
        options,
    )
    .map_err(|error| phase_failure(&records, request, options, tol,
        json!({"kind":"reduced_input_bands","grid":2,"intervals":orbits[2].trajectory.states.len()-1,"period_s":orbits[2].period_s,"input_orders":request.input_orders}), error))?;
    for (a, b) in [
        (&psds[0], &psds[1]),
        (&psds[1], &psds[2]),
        (&reduced.phase_two_sided_psd, &psds[2]),
    ] {
        errors.push(
            a.iter()
                .zip(b)
                .map(|(a, b)| {
                    (a - b).abs() / request.absolute_scaled_psd_floor.max(a.abs()).max(b.abs())
                })
                .fold(0f64, f64::max),
        );
    }
    let value = json!({"offsets_hz":request.offsets_hz,"records":records,"reduced_sideband_phase_two_sided_psd":reduced.phase_two_sided_psd,"grid_and_sideband_indicators":errors,"omitted_sideband_error_bounded":false,"amplitude_noise_included":false});
    if errors.iter().any(|e| *e > tol) {
        return Err(Error::AnalysisFailure {
            stage: "phase noise grid/sideband refinement failed".into(),
            receipt: value,
        });
    }
    Ok(value)
}
/// An accepted per-grid solve is evidence of that computation only. A later
/// dependency or budget failure must retain it without admitting the requested
/// time/sideband refinement. Offset/channel details are unknown at this layer.
fn phase_failure(
    records: &[Value],
    request: &NoiseRequest,
    options: &periodic::TimeOptions,
    tolerance: f64,
    mut attempt: Value,
    error: Error,
) -> Error {
    attempt["offset_hz"] = Value::Null;
    attempt["channel"] = Value::Null;
    Error::AnalysisFailure {
        stage: error.to_string(),
        receipt: json!({
            "partial":true,"qualified":false,"refinement_passed":false,
            "records":records,"accepted_grid_computations":records.len(),
            "controls":{"noise":request,"time":options,"refinement_tolerance":tolerance},
            "failed_attempt":attempt,
            "failure":{"error":error.to_string(),"original_error":format!("{error:?}"),"receipt":error_receipt(&error)},
            "omitted_sideband_error_bounded":false,"amplitude_noise_included":false
        }),
    }
}
pub(super) fn autonomous(
    model: &ScaledModel<Model>,
    network: &Network,
    request: AutonomousRfRequest,
) -> Result<Value> {
    autonomous_guarded(model, network, request, false)
}
pub(super) fn autonomous_guarded(
    model: &ScaledModel<Model>,
    network: &Network,
    request: AutonomousRfRequest,
    generic_guard: bool,
) -> Result<Value> {
    let known_ideal = generic_guard
        && model
            .model
            .limit_context
            .as_ref()
            .is_some_and(|(guard, _)| guard.is_empty());
    physical_options(model, &request.options)?;
    if request.dc_source.len() != model.dimension() {
        return Err(Error::Dimension);
    }
    crate::finite(&request.dc_source)?;
    for (value, label) in [
        (
            request.state_refinement_tolerance,
            "autonomous state refinement",
        ),
        (
            request.period_refinement_tolerance,
            "autonomous period refinement",
        ),
        (
            request.noise_refinement_tolerance,
            "autonomous noise refinement",
        ),
    ] {
        tolerance(value, label)?;
    }
    if let Some(noise) = &request.phase_noise {
        noise_admit(noise, true)?;
    }
    if let Some(output) = &request.output {
        super::output::admit_autonomous_output(
            output,
            model.dimension(),
            request.steps_per_period,
            request.phase_noise.as_ref(),
        )?;
    }
    let biased = Biased {
        model: &model.model,
        source: &request.dc_source,
    };
    let mut receipt = json!({"analysis":"autonomous_rf","physical_qualified":false,"orbits":[]});
    let run = (|| -> Result<()> {
        let mut orbits = Vec::new();
        let mut initial = request.initial.clone();
        let mut period = request.initial_period_s;
        for steps in counts(request.steps_per_period)? {
            let orbit = periodic::autonomous_pss(
                &biased,
                &initial,
                period,
                request.period_bounds_s,
                &request.phase_reference,
                &request.phase_normal,
                steps,
                &request.options,
            )?;
            if request.require_model_limits || known_ideal {
                let domain = if known_ideal && !request.require_model_limits {
                    ideal_domain(&orbit, &request.options.time, model.dimension())?
                } else if generic_guard {
                    periodic::validate_periodic_orbit(&biased, &orbit, &request.options.time)?;
                    periodic::sampled_trajectory_operating_domain(&biased,&orbit.trajectory,&request.options.time).map_err(|e|advanced_limits::refusal(e,"autonomous_rf_actual_grid",json!({"steps":steps,"period_s":orbit.period_s,"source":"analysis.request.dc_source"})))?
                } else {
                    periodic::sampled_operating_domain(&biased, &orbit, &request.options.time)?
                };
                if receipt.get("sampled_model_domain").is_none() {
                    receipt["sampled_model_domain"] = json!([]);
                }
                receipt["sampled_model_domain"]
                    .as_array_mut()
                    .unwrap()
                    .push(if generic_guard{json!({"domain":domain,"steps":steps,"period_s":orbit.period_s,"method":orbit.trajectory.method})}else{json!(domain)});
            }
            initial = orbit.trajectory.states[0].clone();
            period = orbit.period_s;
            if request.output.is_none() {
                receipt["orbits"].as_array_mut().unwrap().push(json!(orbit));
            }
            orbits.push(orbit);
            if let Some(output) = &request.output {
                receipt.as_object_mut().unwrap().remove("orbits");
                receipt["output_projection"] =
                    super::output::periodic_output(&orbits, output, &vec![1.; model.dimension()])?;
            }
        }
        let states = [
            orbit_error(&orbits[0], &orbits[1], &model.state_scales)?,
            orbit_error(&orbits[1], &orbits[2], &model.state_scales)?,
        ];
        let periods = [
            (orbits[0].period_s / orbits[1].period_s - 1.).abs(),
            (orbits[1].period_s / orbits[2].period_s - 1.).abs(),
        ];
        receipt["state_refinement_indicators"] = json!(states);
        receipt["period_refinement_indicators"] = json!(periods);
        if states
            .iter()
            .any(|e| *e > request.state_refinement_tolerance)
            || periods
                .iter()
                .any(|e| *e > request.period_refinement_tolerance)
        {
            return Err(Error::InvalidInput(
                "autonomous state/period refinement failed".into(),
            ));
        }
        let stability = periodic::floquet(&biased, &orbits[2], &request.options.time)?;
        receipt["floquet"] = json!({"maximum_magnitude":stability.maximum_multiplier_magnitude,"multipliers":stability.multipliers.iter().map(|z|hb::Fourier::from(*z)).collect::<Vec<_>>()});
        if let Some(noise_request) = &request.phase_noise {
            let inner = periodic::NetworkNoise::with_channel_limit(
                network,
                noise_request.passive_temperature_k,
                request.options.time.maximum_noise_channels,
            )?;
            let phase_result = match &model.model.kind {
                ModelKind::Lumped(_) => phase_job(
                    &biased,
                    &orbits,
                    &inner,
                    noise_request,
                    &request.options.time,
                    request.noise_refinement_tolerance,
                ),
                ModelKind::Coupled(coupled) => {
                    let noise = coupled.noise_with_channel_limit(
                        &inner,
                        noise_request.em_temperature_k,
                        request.options.time.maximum_noise_channels,
                    )?;
                    phase_job(
                        &biased,
                        &orbits,
                        &noise,
                        noise_request,
                        &request.options.time,
                        request.noise_refinement_tolerance,
                    )
                }
            };
            match phase_result {
                Ok(value) => receipt["phase_noise"] = value,
                Err(error) => {
                    if let Error::AnalysisFailure {
                        receipt: partial, ..
                    } = &error
                    {
                        receipt["phase_noise"] = partial.clone();
                    }
                    return Err(error);
                }
            }
        }
        Ok(())
    })();
    match run {
        Ok(()) => Ok(receipt),
        Err(error) => Err(Error::AnalysisFailure {
            stage: error.to_string(),
            receipt: json!({"partial":receipt,"failure":error_receipt(&error)}),
        }),
    }
}

pub(super) fn validate_power_bindings(
    network: &Network,
    request: &crate::characterization::Request,
) -> Result<()> {
    for case in &request.terminations {
        case.source.port.validate(network.node_count)?;
        case.load.port.validate(network.node_count)?;
    }
    let mut declared = std::collections::BTreeSet::new();
    for supply in &request.supplies {
        supply.voltage.validate(network.node_count)?;
        if !declared.insert(supply.branch_current_state) {
            return Err(Error::InvalidInput("duplicate supply branch".into()));
        }
        let mut matched = false;
        for (i, element) in network.elements.iter().enumerate() {
            if let Element::VoltageSource { positive, negative } = element {
                if network.branch_equation(i)? != supply.branch_current_state {
                    continue;
                }
                let p = Some(supply.voltage.positive);
                let n = supply.voltage.negative;
                matched =
                    (*positive == p && *negative == n && supply.current_into_positive_factor == 1.)
                        || (*positive == n
                            && *negative == p
                            && supply.current_into_positive_factor == -1.);
            }
        }
        if !matched {
            return Err(Error::InvalidInput(
                "supply power must bind an actual voltage-source branch and polarity".into(),
            ));
        }
    }
    for (i, element) in network.elements.iter().enumerate() {
        if matches!(element, Element::VoltageSource { .. }) {
            let branch = network.branch_equation(i)?;
            if request.dc_source.get(branch).is_some_and(|v| *v != 0.)
                && !declared.contains(&branch)
            {
                return Err(Error::InvalidInput(
                    "every nonzero DC voltage supply must be included in power accounting".into(),
                ));
            }
        }
    }
    Ok(())
}
