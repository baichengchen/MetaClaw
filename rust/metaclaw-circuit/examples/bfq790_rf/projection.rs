//! Fourier readback and bounds for the represented polynomial, not physical tails.
use super::*;
use metaclaw_circuit::network::Element;
use num_complex::Complex64 as Z;
fn zero() -> Z {
    Z::new(0., 0.)
}
fn interval(name: &str, c: &[Z], k: usize, lo: Option<f64>, hi: Option<f64>) -> Result<Value> {
    let n = 65536;
    let mut bins = vec![zero(); n];
    let mut margin = 0.;
    for (j, v) in c.iter().enumerate() {
        let h = j as i32 - k as i32;
        bins[h.rem_euclid(n as i32) as usize] = *v;
        margin += (h as f64 * v.norm()).abs() * std::f64::consts::PI / n as f64;
    }
    rustfft::FftPlanner::<f64>::new()
        .plan_fft_inverse(n)
        .process(&mut bins);
    let min = bins.iter().map(|v| v.re).fold(f64::INFINITY, f64::min) - margin;
    let max = bins.iter().map(|v| v.re).fold(f64::NEG_INFINITY, f64::max) + margin;
    let passed = lo.is_none_or(|b| min >= b) && hi.is_none_or(|b| max <= b);
    if !min.is_finite() || !max.is_finite() {
        return Err(Error::NonFinite);
    }
    Ok(
        json!({"quantity":name,"minimum":min,"maximum":max,"Lipschitz_margin":margin,"lower":lo,"upper":hi,"passed":passed,"samples":n,"scope":"exact represented Fourierpolynomial envelope; no physicalcontinuous/infinite-tail claim"}),
    )
}
fn bound(a: Z, b: Z, absolute: f64, relative: f64) -> bool {
    (a - b).norm() <= absolute + relative * a.norm().max(b.norm())
}
fn diff(x: &[Vec<Z>], p: Option<usize>, n: Option<usize>, j: usize) -> Z {
    p.map_or_else(zero, |i| x[i][j]) - n.map_or_else(zero, |i| x[i][j])
}
pub fn qualify(
    base: &Bfq790Amplifier,
    refined: &ch::refinement::RefinedSolution,
    peak: f64,
    policy: RefinementPolicy,
) -> Result<Value> {
    policy.check(refined)?;
    if refined.reports.len() != 4
        || refined.low_order_aft_indicator > 1e-6
        || refined.high_order_aft_indicator > 1e-6
        || refined.harmonic_indicator > 1e-6
    {
        return Err(invalid("all4 independent HB refinements"));
    }
    let voltage = base.voltage_form()?;
    let (_, embedding) = base.network.with_added_nodes(1)?;
    let Element::StandardVbic {
        terminals,
        parameters,
        ambient_temperature_k,
    } = &base.network.elements[base.package.device_element]
    else {
        return Err(invalid("actual standard core"));
    };
    let audit = parameters.parameter_audit()?;
    for name in ["XRCX", "XRBX", "XRE", "XRS"] {
        if audit
            .iter()
            .find(|p| p.name == name)
            .ok_or_else(|| invalid("resistance exponent audit"))?
            .resolved
            != 0.
        {
            return Err(Error::Unsupported("constant outerterminal stamps required for exact current-polynomial Lipschitz enclosure".into()));
        }
    }
    let core_range = base
        .network
        .internal_state_range(base.package.device_element)?;
    let core_map = terminals
        .iter()
        .copied()
        .chain(core_range.clone().map(Some))
        .collect::<Vec<_>>();
    let pins = terminals.map(|i| i.map_or(0., |i| base.initial_state[i]));
    let e = parameters.evaluate_slices(
        pins,
        &base.initial_state[core_range],
        *ambient_temperature_k,
    )?;
    let mut runs = Vec::new();
    let mut physicals = Vec::new();
    for (index, report) in refined.reports.iter().enumerate() {
        let k = policy.orders()[usize::from(index >= 2)];
        let h = 2 * k + 1;
        let solution = report
            .solution
            .as_ref()
            .ok_or_else(|| invalid("complete4HB solution"))?;
        if report.failure.is_some()
            || solution.residual_norm > 1e-11
            || solution.spectrum.dimension != 33
            || solution.spectrum.coefficients.len() != 33 * h
        {
            return Err(invalid("true residual/full33retainedspectrum"));
        }
        let mut x = vec![vec![zero(); h]; 33];
        for (i, row) in x.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = Z::from(solution.spectrum.coefficients[i * h + j]) * base.state_scales[i];
                if !v.re.is_finite() || !v.im.is_finite() {
                    return Err(Error::NonFinite);
                }
            }
            for j in 0..h {
                if row[j] != row[h - 1 - j].conj() {
                    return Err(invalid("real conjugate fullstate spectrum"));
                }
            }
        }
        let mut lift = vec![vec![zero(); h]; 35];
        for (i, row) in x.iter().enumerate() {
            lift[embedding.map_state(i)?] = row.clone();
        }
        lift[base.network.node_count][k + 1] = Z::new(peak / 2., 0.);
        lift[base.network.node_count][k - 1] = Z::new(peak / 2., 0.);
        let source_voltage = lift[14].clone();
        for ((value, source), input) in lift[34]
            .iter_mut()
            .zip(source_voltage)
            .zip(&x[base.source_port.positive])
        {
            *value = -(source - input) / base.recipe.source_ohms;
        }

        // Independently check linear physical source/winding KCL for every mode.
        let eq_of = |name: &str| -> Result<usize> {
            let i = voltage
                .package
                .branch_names
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| invalid("physical branch roster"))?;
            Ok(voltage.network.internal_state_range(i)?.start)
        };
        for (j, _) in lift[14].iter().enumerate() {
            let w = std::f64::consts::TAU * 2e6 * (j as f64 - k as f64);
            for (name, node, value) in [
                ("VCC", 12, base.recipe.vcc_v),
                ("VBB", 13, base.recipe.vbb_v),
            ] {
                let expected = if j == k { Z::new(value, 0.) } else { zero() };
                if !bound(lift[node][j], expected, 1e-12, 1e-10) {
                    return Err(invalid("actual RF supply voltage binding"));
                }
                let l = if name == "VCC" { "LbiasC" } else { "LbiasB" };
                if !bound(lift[eq_of(name)?][j], -lift[eq_of(l)?][j], 1e-13, 1e-8) {
                    return Err(invalid("RF source-bias winding KCL"));
                }
            }
            let cin = Z::new(0., w * base.recipe.input_coupling_farads)
                * (lift[base.source_port.positive][j] - lift[1][j]);
            if !bound(-lift[34][j], cin, 1e-13, 1e-8) {
                return Err(invalid("physical Thevenin/Norton input current KCL"));
            }
            let cout = Z::new(0., w * base.recipe.output_coupling_farads)
                * (lift[0][j] - lift[base.load_port.positive][j]);
            if !bound(
                cout,
                lift[base.load_port.positive][j] / base.recipe.load_ohms,
                1e-13,
                1e-8,
            ) {
                return Err(invalid("RF output/load current KCL"));
            }
        }
        let mut core_i = vec![vec![zero(); h]; 4];
        for (row, values) in core_i.iter_mut().enumerate() {
            for (j, value) in values.iter_mut().enumerate() {
                let w = std::f64::consts::TAU * 2e6 * (j as f64 - k as f64);
                for (i, map) in core_map.iter().enumerate() {
                    let v = map.map_or_else(zero, |i| x[i][j]);
                    *value +=
                        (Z::new(e.current_jacobian[row][i], w * e.charge_jacobian[row][i])) * v;
                }
            }
        }
        let vbe = (0..h)
            .map(|j| diff(&x, terminals[1], terminals[2], j))
            .collect::<Vec<_>>();
        let vce = (0..h)
            .map(|j| diff(&x, terminals[0], terminals[2], j))
            .collect::<Vec<_>>();
        let mut temp = x[base.package.thermal_state].clone();
        temp[k] += *ambient_temperature_k;
        let region = &base.recipe.numerical_region;
        let mut stress = vec![
            interval(
                "coreexternalVBE",
                &vbe,
                k,
                Some(region.external_vbe_v[0]),
                Some(region.external_vbe_v[1]),
            )?,
            interval(
                "coreexternalVCE",
                &vce,
                k,
                Some(region.external_vce_v[0]),
                Some(region.external_vce_v[1]),
            )?,
            interval(
                "coretotalIc_includingqdot",
                &core_i[0],
                k,
                Some(region.signed_total_collector_current_a[0]),
                Some(region.signed_total_collector_current_a[1]),
            )?,
            interval(
                "junctionK",
                &temp,
                k,
                Some(region.junction_temperature_k[0]),
                Some(region.junction_temperature_k[1]),
            )?,
        ];
        stress.push(interval("packageVCE", &lift[0], k, None, Some(6.1))?);
        stress.push(interval("packageReverseVBE", &lift[1], k, Some(-2.), None)?);
        let vcb = (0..h).map(|j| lift[0][j] - lift[1][j]).collect::<Vec<_>>();
        stress.push(interval("packageVCB", &vcb, k, None, Some(18.))?);
        let pkg_ic = lift[voltage.package.external_cbe_current_into_package[0].state]
            .iter()
            .map(|v| *v * voltage.package.external_cbe_current_into_package[0].factor)
            .collect::<Vec<_>>();
        stress.push(interval(
            "packageTotalIc",
            &pkg_ic,
            k,
            Some(-0.6),
            Some(0.6),
        )?);
        if stress.iter().any(|s| s["passed"] != true) {
            return Err(Error::AnalysisFailure {
                stage: "65536 retained-polynomial stress/Lipschitz rating refusal".into(),
                receipt: json!({"report":index,"stress":stress}),
            });
        }
        let available = peak * peak / (8. * base.recipe.source_ohms);
        let vin = x[base.source_port.positive][k + 1];
        let vout = x[base.load_port.positive][k + 1];
        let source = Z::new(peak / (2. * base.recipe.source_ohms), 0.);
        let net = 2. * (vin * (source - vin / base.recipe.source_ohms).conj()).re;
        let output = 2. * vout.norm_sqr() / base.recipe.load_ohms;
        if net <= 0. || output <= 0. {
            return Err(invalid("positive actual RF powers"));
        }
        let mut branch_powers = Vec::new();
        let mut all_power = 0.;
        let mut max_winding = 0_f64;
        for (i, element) in voltage.network.elements.iter().enumerate() {
            let (p, n) = match element {
                Element::Resistor {
                    positive, negative, ..
                }
                | Element::Capacitor {
                    positive, negative, ..
                }
                | Element::Inductor {
                    positive, negative, ..
                }
                | Element::VoltageSource { positive, negative } => (*positive, *negative),
                _ => continue,
            };
            let mut power = 0.;
            for j in 0..h {
                let w = std::f64::consts::TAU * 2e6 * (j as f64 - k as f64);
                let v = diff(&lift, p, n, j);
                let current = match element {
                    Element::Resistor { ohms, .. } => v / ohms,
                    Element::Capacitor { farads, .. } => Z::new(0., w * farads) * v,
                    Element::Inductor {
                        henries,
                        series_ohms,
                        ..
                    } => {
                        let current = lift[voltage.network.internal_state_range(i)?.start][j];
                        let expected = Z::new(*series_ohms, w * henries) * current;
                        max_winding = max_winding.max((v - expected).norm());
                        if !bound(v, expected, 1e-12, 1e-10) {
                            return Err(Error::AnalysisFailure {
                                stage: "exactHBphysical winding Ohm law".into(),
                                receipt: json!({"name":voltage.package.branch_names[i],"mode":j as i32-k as i32,"difference_V":(v-expected).norm()}),
                            });
                        }
                        current
                    }
                    Element::VoltageSource { .. } => {
                        lift[voltage.network.internal_state_range(i)?.start][j]
                    }
                    _ => unreachable!(),
                };
                power += (v * current.conj()).re;
            }
            branch_powers
                .push(json!({"name":voltage.package.branch_names[i],"mean_absorbed_W":power}));
            all_power += power;
        }
        let mut core_boundary = 0.;
        for (row, map) in terminals.iter().enumerate() {
            for j in 0..h {
                core_boundary += (map.map_or_else(zero, |i| x[i][j]) * core_i[row][j].conj()).re;
            }
        }
        all_power += core_boundary;
        let dc_delivered = base
            .supplies
            .iter()
            .map(|s| {
                -s.voltage
                    .voltage(&x.iter().map(|v| v[k].re).collect::<Vec<_>>())
                    .unwrap_or(f64::NAN)
                    * x[s.branch_current_state][k].re
                    * s.current_into_positive_factor
            })
            .sum::<f64>();
        if !dc_delivered.is_finite()
            || !(0. ..=0.5).contains(&dc_delivered)
            || all_power.abs() > 0.001 * (dc_delivered.abs() + available).max(1e-30)
        {
            return Err(Error::AnalysisFailure {
                stage: "signedDCsupplies/fullRFmeanphysicalpowerbalance".into(),
                receipt: json!({"dc_delivered_W":dc_delivered,"balance_W":all_power}),
            });
        }
        let dc_pkg_ib = -lift[voltage.package.external_cbe_current_into_package[1].state][k].re;
        if !(0. ..=0.3).contains(&pkg_ic[k].re) || dc_pkg_ib.abs() > 0.01 {
            return Err(invalid("DC package current ratings"));
        }
        runs.push(json!({"order":k,"AFT":if index%2==0{4}else{8},"true_residual":solution.residual_norm,"available_W":available,"net_delivered_input_W":net,"output_fundamental_W":output,"signed_DC_supplies_delivered_W":dc_delivered,"fullmean_power_balance_W":all_power,"maximum_per_mode_winding_residual_V":max_winding,"core_boundary_mean_power_W":core_boundary,"physical_branch_mean_powers":branch_powers,"stress":stress,"physical35_observational_lift_spectrum":lift.iter().map(|v|v.iter().copied().map(hb::Fourier::from).collect::<Vec<_>>()).collect::<Vec<_>>(),"independent35solve_claim":false}));
        physicals.push((k, x));
    }
    let mut observers = Vec::new();
    for mode in 1..=19 {
        let values = physicals
            .iter()
            .map(|(k, x)| x[base.load_port.positive][k + mode])
            .collect::<Vec<_>>();
        for (a, b) in [(0, 1), (2, 3), (1, 3)] {
            if !bound(values[a], values[b], 1e-13, 0.001) {
                return Err(invalid("fixed1..19 coefficient observations"));
            }
            observers.push(
                json!({"mode":mode,"pair":[a,b],"difference_V":(values[a]-values[b]).norm()}),
            );
        }
    }
    Ok(
        json!({"four_independent_HB_runs":runs,"fixed_observers1through19":observers,"all_current_fourier_enclosures_use_existing_constant_outerterminalC_G":true,"physical_scope":"actual33Norton solution with exactalgebraic35physicalvoltageformlift; all35coordinates retained; no secondtrajectory/solve","physical_qualified":false}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inverse_fft_normalization_and_lipschitz_are_prospective() {
        let c = [Z::new(0.5, 0.), zero(), Z::new(0.5, 0.)];
        let v = interval("unitcos", &c, 1, Some(-1.01), Some(1.01)).unwrap();
        assert_eq!(v["passed"], true);
        assert!(
            (v["maximum"].as_f64().unwrap() - (1. + std::f64::consts::PI / 65536.)).abs() < 1e-14
        );
        assert_eq!(
            interval("unitcos", &c, 1, Some(-0.99), Some(0.99)).unwrap()["passed"],
            false
        );
    }
}
