use super::*;
#[path = "prepared_spectrum.rs"]
mod prepared_spectrum;
use prepared_spectrum::PreparedSpectrum;

fn common_period_harmonic(frequency: f64, period: f64) -> Result<i64> {
    let cycles = frequency * period;
    let harmonic = cycles.round();
    if !cycles.is_finite() || (cycles - harmonic).abs() > 1e-10 * cycles.abs().max(1.) {
        return Err(Error::Unsupported(
            "periodic physical power requires the admitted common period".into(),
        ));
    }
    if harmonic.abs() > (1u64 << 53) as f64 {
        return Err(Error::Unsupported(
            "periodic power harmonic identity is not exactly representable".into(),
        ));
    }
    Ok(harmonic as i64)
}

/// Metadata admission only. Harmonic IDs never replace raw physical frequencies.
pub(super) fn check_periodic_power_mapping(
    lattice: &hb::Lattice,
    tones: &[Tone],
    period: f64,
    limits: &hb::AcceleratedLimits,
) -> Result<()> {
    positive(period, "positive periodic physical-power period")?;
    for fundamental in &lattice.fundamentals_hz {
        common_period_harmonic(*fundamental, period)?;
    }
    let modes = lattice.modes_accelerated(limits)?;
    let frequencies = lattice.frequencies_accelerated(limits)?;
    let zero = modes
        .iter()
        .position(|mode| mode.iter().all(|index| *index == 0))
        .ok_or(Error::Dimension)?;
    if frequencies[zero] != 0. || common_period_harmonic(frequencies[zero], period)? != 0 {
        return Err(Error::InvalidInput(
            "actual retained DC mode/frequency identity".into(),
        ));
    }
    let refusal = |kind: &str, a: &Vec<i32>, fa: f64, b: &Vec<i32>, fb: f64, harmonic: i64| {
        Error::AnalysisFailure {
            stage: "ambiguous common-period physical-power lattice".into(),
            receipt: serde_json::json!({"kind":kind,"common_period_s":period,"harmonic_id":harmonic,
                "first_mode":a,"first_frequency_hz":fa,"second_mode":b,"second_frequency_hz":fb,
                "lattice":lattice}),
        }
    };
    let mut driven = BTreeMap::new();
    for tone in tones {
        let index = modes
            .iter()
            .position(|mode| mode == &tone.mode)
            .ok_or(Error::Dimension)?;
        positive(frequencies[index], "positive physical driven frequency")?;
        let harmonic = common_period_harmonic(frequencies[index], period)?;
        if let Some((previous, frequency)) =
            driven.insert(harmonic, (tone.mode.clone(), frequencies[index]))
        {
            return Err(refusal(
                "duplicate_driven_harmonic",
                &previous,
                frequency,
                &tone.mode,
                frequencies[index],
                harmonic,
            ));
        }
    }
    // Locate and insert the actual retained DC exactly once; never manufacture
    // a coefficient or collide that entry with itself in the following scan.
    let mut observed = BTreeMap::from([(0, (modes[zero].clone(), frequencies[zero]))]);
    for (index, (mode, frequency)) in modes.iter().zip(&frequencies).enumerate() {
        if index == zero {
            continue;
        }
        let harmonic = common_period_harmonic(*frequency, period)?;
        if let Some((previous, first)) = observed.insert(harmonic, (mode.clone(), *frequency)) {
            return Err(refusal(
                "retained_lattice_collision",
                &previous,
                first,
                mode,
                *frequency,
                harmonic,
            ));
        }
    }
    Ok(())
}

pub(super) fn admit_periodic_power_lattice(
    lattice: &hb::Lattice,
    tones: &[Tone],
    controls: &Controls,
) -> Result<()> {
    let period = controls.orbit.period_s;
    positive(period, "positive periodic physical-power period")?;
    let maximum_frequency = lattice
        .frequencies_accelerated(&controls.harmonic_balance.limits)?
        .iter()
        .fold(0f64, |maximum, frequency| maximum.max(frequency.abs()));
    let resolving_grid = if controls.orbit.finite_spectral_reference.is_some() {
        controls
            .orbit
            .base_steps
            .checked_mul(4)
            .ok_or(Error::Budget)?
    } else {
        controls.orbit.base_steps
    };
    if 2. * maximum_frequency * period >= resolving_grid as f64 {
        return Err(Error::Unsupported(
            "periodic validation grid does not resolve every retained HB harmonic".into(),
        ));
    }
    check_periodic_power_mapping(lattice, tones, period, &controls.harmonic_balance.limits)
}

/// Individual significant harmonics must converge even when a large DC bias
/// dominates the full-state norm. The three pairs are low/high AFT and order.
pub(super) fn spectral_check(
    solved: &refinement::RefinedSolution,
    port: &Port,
    scales: &[f64],
    controls: &Controls,
) -> Result<SpectralRefinementEvidence> {
    if solved.reports.len() != 4 {
        return Err(Error::Dimension);
    }
    let limits = &controls.harmonic_balance.limits;
    let mut lattices = Vec::new();
    let low_orders = solved.base_lattice.as_ref().map_or_else(
        || {
            solved
                .lattice
                .orders
                .iter()
                .map(|k| (k - 1) / 2)
                .collect::<Vec<_>>()
        },
        |l| l.orders.clone(),
    );
    for (orders, oversample) in [
        (low_orders.clone(), solved.lattice.oversample / 2),
        (low_orders, solved.lattice.oversample),
        (solved.lattice.orders.clone(), solved.lattice.oversample / 2),
        (solved.lattice.orders.clone(), solved.lattice.oversample),
    ] {
        lattices.push(hb::Lattice::new_accelerated(
            solved.lattice.fundamentals_hz.clone(),
            orders,
            oversample,
            limits,
        )?);
    }
    let views = solved
        .reports
        .iter()
        .zip(&lattices)
        .map(|(report, lattice)| {
            PreparedSpectrum::new(
                &report.solution.as_ref().ok_or(Error::Dimension)?.spectrum,
                lattice,
                scales,
                limits,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let mut evidence = SpectralRefinementEvidence {
        significant_floor_dbc: -60.,
        maximum_magnitude_change_db: [0.; 3],
        maximum_complex_relative_change: [0.; 3],
        compared_modes: [0; 3],
        magnitude_tolerance_db: 0.1,
        complex_relative_tolerance: 0.01,
    };
    for (pair, (a, b)) in [(0, 1), (2, 3), (1, 3)].iter().copied().enumerate() {
        let modes = &views[b].modes;
        let frequencies = &views[b].frequencies;
        let mut values = Vec::new();
        let mut peak = 0f64;
        for (mode, frequency) in modes.iter().zip(frequencies) {
            if *frequency <= 0. {
                continue;
            }
            let vb = port.phasor(&views[b].physical(mode)?)?;
            let va = if views[a].contains(mode) {
                port.phasor(&views[a].physical(mode)?)?
            } else {
                Complex64::default()
            };
            peak = peak.max(va.norm()).max(vb.norm());
            values.push((va, vb));
        }
        positive(peak, "resolved harmonic output")?;
        let floor = peak * 10f64.powf(evidence.significant_floor_dbc / 20.);
        for (a, b) in values {
            if a.norm().max(b.norm()) < floor {
                continue;
            }
            evidence.compared_modes[pair] += 1;
            let db = if a.norm() == 0. || b.norm() == 0. {
                f64::MAX
            } else {
                20. * (a.norm() / b.norm()).log10().abs()
            };
            let complex = (a - b).norm() / a.norm().max(b.norm()).max(1e-300);
            evidence.maximum_magnitude_change_db[pair] =
                evidence.maximum_magnitude_change_db[pair].max(db);
            evidence.maximum_complex_relative_change[pair] =
                evidence.maximum_complex_relative_change[pair].max(complex);
        }
    }
    if evidence
        .maximum_magnitude_change_db
        .iter()
        .any(|e| *e > evidence.magnitude_tolerance_db)
        || evidence
            .maximum_complex_relative_change
            .iter()
            .any(|e| *e > evidence.complex_relative_tolerance)
    {
        return Err(Error::AnalysisFailure {
            stage: "significant output harmonic magnitude/phase refinement failed".into(),
            receipt: serde_json::json!({"output_spectral_refinement":evidence,"refined":solved}),
        });
    }
    Ok(evidence)
}

/// Extract physical powers from the actual four recorded solutions. Aggregate
/// refinement indicators cannot stand in for these observations.
pub(super) fn saturation_refinement(
    solved: &refinement::RefinedSolution,
    load: &Termination,
    tones: &[Tone],
    scales: &[f64],
    controls: &Controls,
) -> Result<SaturationRefinementEvidence> {
    let base = solved.base_lattice.as_ref().ok_or(Error::Dimension)?;
    if solved.reports.len() != 4
        || base.fundamentals_hz != solved.lattice.fundamentals_hz
        || base.orders.len() != solved.lattice.orders.len()
        || base.oversample.checked_mul(2) != Some(solved.lattice.oversample)
        || base
            .orders
            .iter()
            .zip(&solved.lattice.orders)
            .any(|(a, b)| b <= a)
        || tones.is_empty()
    {
        return Err(Error::InvalidInput(
            "actual four-solution saturation lattice mapping".into(),
        ));
    }
    for (i, tone) in tones.iter().enumerate() {
        if tones[..i].iter().any(|previous| previous.mode == tone.mode) {
            return Err(Error::InvalidInput(
                "unique saturation output tone modes".into(),
            ));
        }
        frequency(base, &tone.mode)?;
    }
    for scale in scales {
        positive(*scale, "physical saturation state scale")?;
    }
    let limits = &controls.harmonic_balance.limits;
    let lattices = [
        base.clone(),
        hb::Lattice::new_accelerated(
            base.fundamentals_hz.clone(),
            base.orders.clone(),
            solved.lattice.oversample,
            limits,
        )?,
        hb::Lattice::new_accelerated(
            base.fundamentals_hz.clone(),
            solved.lattice.orders.clone(),
            base.oversample,
            limits,
        )?,
        solved.lattice.clone(),
    ];
    let mut powers = [0.; 4];
    for (index, (report, lattice)) in solved.reports.iter().zip(&lattices).enumerate() {
        let solution = report.solution.as_ref().ok_or(Error::Dimension)?;
        if report.failure.is_some() || solution.spectrum.dimension != scales.len() {
            return Err(Error::Dimension);
        }
        for tone in tones {
            let state =
                physical_coefficients(&solution.spectrum, lattice, &tone.mode, scales, limits)?;
            let voltage = load.port.phasor(&state)?;
            let conductance = load.admittance(frequency(lattice, &tone.mode)?)?.re;
            let power = 2. * voltage.norm_sqr() * conductance;
            finite(&[power])?;
            if power < 0. {
                return Err(Error::InvalidInput(
                    "nonnegative recorded saturation tone output power".into(),
                ));
            }
            powers[index] += power;
        }
        positive(
            powers[index],
            "positive finite total recorded saturation output power",
        )?;
    }
    Ok(SaturationRefinementEvidence {
        output_fundamental_powers_w: powers,
    })
}

/// Observe the three trajectories already computed by orbit_check. This uses
/// the same endpoint-weighted positive Fourier projection as periodic PAC.
pub(super) fn periodic_saturation_output(
    trajectories: [&periodic::Trajectory; 3],
    lattice: &hb::Lattice,
    load: &Termination,
    tones: &[Tone],
    scales: &[f64],
    controls: &Controls,
) -> Result<PeriodicSaturationEvidence> {
    let period = controls.orbit.period_s;
    positive(period, "periodic output observation period")?;
    load.port.validate(scales.len())?;
    for scale in scales {
        positive(*scale, "periodic output physical state scale")?;
    }
    if tones.is_empty() {
        return Err(Error::Dimension);
    }
    let limits = &controls.harmonic_balance.limits;
    let maximum_frequency = lattice
        .frequencies_accelerated(limits)?
        .iter()
        .fold(0f64, |maximum, frequency| maximum.max(frequency.abs()));
    if 2. * maximum_frequency * period >= controls.orbit.base_steps as f64 {
        return Err(Error::Unsupported(
            "periodic output grid does not resolve retained HB modes".into(),
        ));
    }
    for fundamental in &lattice.fundamentals_hz {
        let cycles = fundamental * period;
        if !cycles.is_finite() || (cycles - cycles.round()).abs() > 1e-10 * cycles.abs().max(1.) {
            return Err(Error::Unsupported(
                "periodic output requires the admitted common period".into(),
            ));
        }
    }
    for (index, tone) in tones.iter().enumerate() {
        if tones[..index]
            .iter()
            .any(|previous| previous.mode == tone.mode)
        {
            return Err(Error::InvalidInput(
                "unique periodic output tone modes".into(),
            ));
        }
        frequency(lattice, &tone.mode)?;
        // Refuse a shifted/unretained mode even when its dot-product frequency is finite.
        if !lattice.modes_accelerated(limits)?.contains(&tone.mode) {
            return Err(Error::InvalidInput(
                "retained periodic output tone mode".into(),
            ));
        }
    }
    let mut grids = Vec::with_capacity(3);
    for (trajectory, multiplier) in trajectories.into_iter().zip([1usize, 2, 4]) {
        let count = controls
            .orbit
            .base_steps
            .checked_mul(multiplier)
            .ok_or(Error::Budget)?;
        if count == 0
            || trajectory.states.len() != count.checked_add(1).ok_or(Error::Budget)?
            || trajectory.step_s != period / count as f64
        {
            return Err(Error::InvalidInput(
                "actual uniform periodic output grid and both endpoints".into(),
            ));
        }
        finite(&[trajectory.start_time_s, trajectory.step_s])?;
        positive(
            trajectory.step_s,
            "positive periodic output sample interval",
        )?;
        for state in &trajectory.states {
            if state.len() != scales.len() {
                return Err(Error::Dimension);
            }
            finite(state)?;
        }
        let mut observations = Vec::with_capacity(tones.len());
        let mut total = 0.;
        for tone in tones {
            let f = frequency(lattice, &tone.mode)?;
            let conductance = load.admittance(f)?.re;
            let mut voltage = Complex64::default();
            for (index, state) in trajectory.states.iter().enumerate() {
                let time = trajectory.start_time_s + index as f64 * trajectory.step_s;
                let angle = -std::f64::consts::TAU * f * time;
                finite(&[time, angle])?;
                let value = state[load.port.positive] * scales[load.port.positive]
                    - load
                        .port
                        .negative
                        .map_or(0., |negative| state[negative] * scales[negative]);
                finite(&[value])?;
                let weight = if index == 0 || index == count {
                    0.5
                } else {
                    1.
                };
                voltage += value * Complex64::from_polar(weight / count as f64, angle);
            }
            finite(&[voltage.re, voltage.im])?;
            let power = 2. * voltage.norm_sqr() * conductance;
            finite(&[power])?;
            if power < 0. {
                return Err(Error::InvalidInput(
                    "nonnegative periodic tone output power".into(),
                ));
            }
            total += power;
            observations.push(PeriodicSaturationTone {
                mode: tone.mode.clone(),
                frequency_hz: f,
                load_conductance_s: conductance,
                positive_fourier_voltage: voltage.into(),
                output_w: power,
            });
        }
        positive(total, "positive finite observed periodic output power")?;
        grids.push(PeriodicSaturationGrid {
            steps: count,
            start_time_s: trajectory.start_time_s,
            step_s: trajectory.step_s,
            tones: observations,
            output_fundamental_w: total,
        });
    }
    Ok(PeriodicSaturationEvidence {
        kind: "observed_periodic_fourier_projection".into(),
        total_accuracy_bound: false,
        load: load.clone(),
        physical_state_scales: scales.to_vec(),
        grids: grids.try_into().map_err(|_| Error::Dimension)?,
    })
}

fn periodic_output_powers(point: &Point) -> Result<[f64; 3]> {
    let proof = point.orbit.saturation_output.as_ref().ok_or_else(|| {
        Error::InvalidInput(
            "saturation requires all three actual periodic output observations".into(),
        )
    })?;
    if proof.kind != "observed_periodic_fourier_projection"
        || proof.total_accuracy_bound
        || proof.physical_state_scales.len() != point.refined.spectrum.dimension
    {
        return Err(Error::InvalidInput(
            "periodic saturation observation identity".into(),
        ));
    }
    proof
        .load
        .port
        .validate(proof.physical_state_scales.len())?;
    for scale in &proof.physical_state_scales {
        positive(*scale, "periodic saturation physical scale")?;
    }
    let mut powers = [0.; 3];
    for (index, grid) in proof.grids.iter().enumerate() {
        if grid.steps == 0
            || grid.steps != point.orbit.steps[index]
            || grid.step_s != point.orbit.period_s / grid.steps as f64
            || grid.tones.is_empty()
            || grid.tones.len() != proof.grids[0].tones.len()
        {
            return Err(Error::Dimension);
        }
        finite(&[grid.start_time_s, grid.step_s])?;
        for (tone_index, tone) in grid.tones.iter().enumerate() {
            let f = frequency(&point.refined.lattice, &tone.mode)?;
            let g = proof.load.admittance(f)?.re;
            if tone.mode != proof.grids[0].tones[tone_index].mode
                || tone.frequency_hz != f
                || tone.load_conductance_s != g
            {
                return Err(Error::InvalidInput(
                    "periodic tone/load source binding".into(),
                ));
            }
            let voltage: Complex64 = tone.positive_fourier_voltage.into();
            let power = 2. * voltage.norm_sqr() * g;
            finite(&[voltage.re, voltage.im, power, tone.output_w])?;
            if power < 0. || power != tone.output_w {
                return Err(Error::InvalidInput(
                    "raw periodic Fourier power consistency".into(),
                ));
            }
            powers[index] += power;
        }
        positive(powers[index], "positive periodic saturation power")?;
        if powers[index] != grid.output_fundamental_w {
            return Err(Error::InvalidInput(
                "summed periodic Fourier output power consistency".into(),
            ));
        }
    }
    Ok(powers)
}

fn power_range<const N: usize>(powers: &[f64; N]) -> Result<[f64; 2]> {
    let mut range = [f64::INFINITY, f64::NEG_INFINITY];
    for power in powers {
        positive(*power, "recorded saturation output power")?;
        let dbm = 10. * (power * 1000.).log10();
        finite(&[dbm])?;
        range[0] = range[0].min(dbm);
        range[1] = range[1].max(dbm);
    }
    Ok(range)
}

fn endpoint_slopes(ranges: &[[f64; 2]], points: &[Point]) -> Result<Vec<f64>> {
    ranges
        .windows(2)
        .zip(points.windows(2))
        .map(|(range, point)| {
            let step = point[1].input_per_tone_dbm - point[0].input_per_tone_dbm;
            positive(step, "saturation power ladder")?;
            let worst = (range[1][1] - range[0][0])
                .abs()
                .max((range[1][0] - range[0][1]).abs())
                / step;
            finite(&[worst])?;
            Ok(worst)
        })
        .collect()
}

/// A measured terminal plateau is reported only after consecutive final power
/// intervals pass a predeclared slope gate. It is not a global maximum claim.
pub(super) fn saturation(
    points: &[Point],
    controls: &SaturationControls,
) -> Result<Option<SaturationPlateau>> {
    if !controls.maximum_absolute_slope_db_per_db.is_finite()
        || !(0. ..1.).contains(&controls.maximum_absolute_slope_db_per_db)
        || controls.minimum_consecutive_intervals < 2
        || controls.minimum_consecutive_intervals > 64
    {
        return Err(Error::InvalidInput(
            "explicit saturation slope and consecutive-interval controls".into(),
        ));
    }
    if points.len() <= controls.minimum_consecutive_intervals {
        return Ok(None);
    }
    let db = points
        .iter()
        .map(|p| {
            positive(p.output_fundamental_w, "saturation output power")?;
            Ok(10. * (p.output_fundamental_w * 1000.).log10())
        })
        .collect::<Result<Vec<_>>>()?;
    let slopes = points
        .windows(2)
        .zip(db.windows(2))
        .map(|(p, y)| {
            let step = p[1].input_per_tone_dbm - p[0].input_per_tone_dbm;
            positive(step, "saturation power ladder")?;
            Ok((y[1] - y[0]) / step)
        })
        .collect::<Result<Vec<_>>>()?;
    let ranges = points
        .iter()
        .map(|point| {
            let powers = &point
                .saturation_refinement
                .as_ref()
                .ok_or_else(|| {
                    Error::InvalidInput(
                        "saturation requires all four recorded output powers".into(),
                    )
                })?
                .output_fundamental_powers_w;
            power_range(powers)
        })
        .collect::<Result<Vec<_>>>()?;
    let worst_slopes = endpoint_slopes(&ranges, points)?;
    let periodic_ranges = points
        .iter()
        .map(|point| power_range(&periodic_output_powers(point)?))
        .collect::<Result<Vec<_>>>()?;
    let periodic_slopes = endpoint_slopes(&periodic_ranges, points)?;
    let mut begin = slopes.len();
    while begin > 0
        && slopes[begin - 1].abs() <= controls.maximum_absolute_slope_db_per_db
        && worst_slopes[begin - 1] <= controls.maximum_absolute_slope_db_per_db
        && periodic_slopes[begin - 1] <= controls.maximum_absolute_slope_db_per_db
    {
        begin -= 1;
    }
    if slopes.len() - begin < controls.minimum_consecutive_intervals {
        return Ok(None);
    }
    let last = points.len() - 1;
    Ok(Some(SaturationPlateau {
        input_interval_dbm: [
            points[begin].input_per_tone_dbm,
            points[last].input_per_tone_dbm,
        ],
        output_range_dbm: [
            db[begin..].iter().copied().fold(f64::INFINITY, f64::min),
            db[begin..]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max),
        ],
        local_slopes_db_per_db: slopes[begin..].to_vec(),
        maximum_sampled_output_dbm: db.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        empirical_refinement: Some(SaturationEnvelopeEvidence {
            kind: "observed_hb_endpoint_envelope".into(),
            total_accuracy_bound: false,
            point_output_ranges_dbm: ranges[begin..].to_vec(),
            worst_absolute_slopes_db_per_db: worst_slopes[begin..].to_vec(),
        }),
        empirical_periodic_refinement: Some(SaturationEnvelopeEvidence {
            kind: "observed_pss_endpoint_envelope".into(),
            total_accuracy_bound: false,
            point_output_ranges_dbm: periodic_ranges[begin..].to_vec(),
            worst_absolute_slopes_db_per_db: periodic_slopes[begin..].to_vec(),
        }),
    }))
}
