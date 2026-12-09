//! Closed input-binding adapter. Retained data becomes only an initial guess.
use super::*;

/// Compact output is an explicit source-only transport choice. The field and
/// binary64 values are identical; it never widens the input parser's 4 MiB cap.
pub fn encode(spec: &Spec, compact: bool) -> Result<Vec<u8>> {
    let bytes = if compact {
        serde_json::to_vec(spec)
    } else {
        serde_json::to_vec_pretty(spec)
    }
    .map_err(|e| invalid(&e.to_string()))?;
    if compact && bytes.len() > 4 * 1024 * 1024 {
        return Err(Error::Budget);
    }
    Ok(bytes)
}

/// Bind a report to the actual completed refinement pair. A ladder may have
/// advanced beyond the request's original base; its earlier reports remain
/// initial guesses only and cannot silently change the final coordinates.
fn report_lattice(
    original: &hb::Lattice,
    higher_orders: Option<&[usize]>,
    ladder: Option<&[Vec<usize>]>,
    numerical: &Value,
    converged: bool,
    index: usize,
    limits: &hb::AcceleratedLimits,
) -> Result<hb::Lattice> {
    if index >= 4 || (higher_orders.is_some() && ladder.is_some()) {
        return Err(invalid("origin refinement pair/index"));
    }
    let pairs = if let Some(ladder) = ladder {
        if ladder.is_empty() || ladder.len() > 4 {
            return Err(invalid("origin bounded refinement ladder"));
        }
        ladder.to_vec()
    } else {
        vec![if let Some(orders) = higher_orders {
            orders.to_vec()
        } else {
            original
                .orders
                .iter()
                .map(|k| {
                    k.checked_mul(2)
                        .and_then(|n| n.checked_add(1))
                        .ok_or(Error::Budget)
                })
                .collect::<Result<_>>()?
        }]
    };
    let history = match numerical.get("continuation_history") {
        None => &[][..],
        Some(value) => value
            .as_array()
            .ok_or_else(|| invalid("origin continuation history array"))?
            .as_slice(),
    };
    if history.len() >= pairs.len() {
        return Err(invalid("origin continuation exceeds frozen ladder"));
    }
    let mut base = original.clone();
    let mut final_high = None;
    for (rung, orders) in pairs.iter().enumerate() {
        if orders.len() != base.orders.len() || orders.iter().zip(&base.orders).any(|(a, b)| a <= b)
        {
            return Err(invalid("origin strictly increasing refinement ladder"));
        }
        let high = hb::Lattice::new_accelerated(
            base.fundamentals_hz.clone(),
            orders.clone(),
            base.oversample.checked_mul(2).ok_or(Error::Budget)?,
            limits,
        )?;
        if rung < history.len() {
            let row = &history[rung];
            if row["base_lattice"] != serde_json::to_value(&base).map_err(|_| Error::NonFinite)?
                || row["higher_orders"] != json!(orders)
                || row["used_as_initial_guess_only"] != true
                || row["qualified"] != false
                || row["refinement_refusal"]["reports"]
                    .as_array()
                    .is_none_or(|v| v.len() != 4)
            {
                return Err(invalid("origin continuation chain differs from request"));
            }
            base.orders = orders.clone();
        } else {
            final_high = Some(high);
            break;
        }
    }
    let high = final_high.ok_or(Error::Dimension)?;
    if converged {
        let actual_base: hb::Lattice = serde_json::from_value(numerical["base_lattice"].clone())
            .map_err(|_| invalid("origin actual base lattice missing"))?;
        let actual_high: hb::Lattice = serde_json::from_value(numerical["lattice"].clone())
            .map_err(|_| invalid("origin actual high lattice missing"))?;
        if actual_base != base || actual_high != high {
            return Err(invalid(
                "origin actual lattices differ from frozen refinement chain",
            ));
        }
    }
    if index >= 2 {
        base.orders = high.orders;
    }
    if index % 2 == 1 {
        base.oversample = base.oversample.checked_mul(2).ok_or(Error::Budget)?;
    }
    hb::Lattice::new_accelerated(base.fundamentals_hz, base.orders, base.oversample, limits)
}
pub fn spec_from_retained(
    target: &Path,
    input: &Path,
    result: &Path,
    index: usize,
) -> Result<Spec> {
    let mut spec: Spec = serde_json::from_value(role_json::read(target, role_json::Role::Input)?)
        .map_err(|e| invalid(&e.to_string()))?;
    if spec.stage != Stage::HbScreen || spec.initial_fourier_guess.is_some() || index >= 4 {
        return Err(invalid("one fresh HbScreen Fourier initial guess"));
    }
    let (prepared, _, _) = prepare(&spec)?;
    let actual_input = role_json::read(input, role_json::Role::Input)?;
    let copied_input = result.parent().ok_or(Error::Dimension)?.join("input.json");
    if actual_input != role_json::read(&copied_input, role_json::Role::Input)? {
        return Err(invalid(
            "origin request differs from actual worker copied input",
        ));
    }
    let original: job::Request =
        serde_json::from_value(actual_input).map_err(|e| invalid(&e.to_string()))?;
    if original.em.is_some() {
        return Err(invalid(
            "origin Fourier guess requires exact lumped binding; EM origin unsupported",
        ));
    }
    let raw = role_json::read(result, role_json::Role::Result)?;
    if raw["schema"] != "metaclaw.circuit-result/1" {
        return Err(invalid("retained typed-worker result schema"));
    }
    let converged = raw["status"] == "numerical_converged";
    let (numerical, origin) = if converged && raw["result"]["analysis"] == "hb_refined" {
        (
            &raw["result"]["numerical"],
            job::FourierGuessOrigin::ConvergedSpectrum,
        )
    } else if raw["status"] == "failed"
        && raw["numerical_receipt"]["reports"]
            .as_array()
            .is_some_and(|r| r.len() == 4)
        && [
            "low_order_aft_indicator",
            "high_order_aft_indicator",
            "harmonic_indicator",
        ]
        .iter()
        .all(|k| {
            raw["numerical_receipt"][*k]
                .as_f64()
                .is_some_and(f64::is_finite)
        })
    {
        (
            &raw["numerical_receipt"],
            job::FourierGuessOrigin::RefusedRefinementApproximation,
        )
    } else {
        return Err(invalid(
            "origin must be an actual converged spectrum or explicit four-report refinement refusal",
        ));
    };
    let report = numerical["reports"]
        .as_array()
        .and_then(|v| v.get(index))
        .ok_or(Error::Dimension)?;
    if !report["failure"].is_null()
        || report["solution"]["residual_norm"]
            .as_f64()
            .is_none_or(|x| !x.is_finite() || x > 1e-11)
    {
        return Err(invalid("origin approximation true residual/solution"));
    }
    let spectrum: hb::Spectrum = serde_json::from_value(report["solution"]["spectrum"].clone())
        .map_err(|e| invalid(&e.to_string()))?;
    let job::Analysis::HbRefined {
        lattice,
        source,
        options,
        higher_orders,
        refinement_ladder,
        ..
    } = original.analysis
    else {
        return Err(invalid("origin typed HbRefined request"));
    };
    let origin_lattice = report_lattice(
        &lattice,
        higher_orders.as_deref(),
        refinement_ladder.as_deref(),
        numerical,
        converged,
        index,
        &options.limits,
    )?;
    let mut dc = vec![0.; original.network.dimension()];
    for c in source.iter().filter(|c| c.mode.iter().all(|m| *m == 0)) {
        if c.equation >= dc.len() || c.im != 0. {
            return Err(Error::Dimension);
        }
        dc[c.equation] = c.re;
    }
    let guess = job::PhysicalFourierGuess::from_scaled_report(
        job::FourierGuessTarget {
            network: &original.network,
            state_scales: &original.state_scales,
            equation_scales: &original.equation_scales,
            dc_source: &dc,
        },
        &origin_lattice,
        &spectrum,
        job::FourierGuessProvenance {
            input_reference: input.to_string_lossy().into(),
            output_reference: result.to_string_lossy().into(),
            report_index: index,
            origin,
        },
        &options.limits,
    )?;
    if serde_json::to_value(&guess.network).map_err(|_| Error::NonFinite)?
        != serde_json::to_value(&prepared.network).map_err(|_| Error::NonFinite)?
    {
        return Err(invalid("origin physical network differs from target"));
    }
    spec.initial_fourier_guess = Some(Box::new(guess));
    prepare(&spec)?;
    Ok(spec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_transport_keeps_exact_json_and_default_pretty_and_refuses_oversize() {
        let mut spec = super::super::tests::spec(
            Bfq790CompatibilityProfile::Ngspice44EffectiveV1,
            ThermalProfile::SelfHeatingCard2015,
        );
        let pretty = encode(&spec, false).unwrap();
        assert_eq!(pretty, serde_json::to_vec_pretty(&spec).unwrap());
        let compact = encode(&spec, true).unwrap();
        assert!(compact.len() < pretty.len());
        assert_eq!(
            serde_json::from_slice::<Value>(&pretty).unwrap(),
            serde_json::from_slice::<Value>(&compact).unwrap()
        );
        spec.provenance = json!({"manufactured_oversize_transport": "x".repeat(4 * 1024 * 1024)});
        assert!(matches!(encode(&spec, true), Err(Error::Budget)));
    }

    #[test]
    fn legacy_four_report_lattices_are_unchanged() {
        let base = hb::Lattice {
            fundamentals_hz: vec![2e6],
            orders: vec![79],
            oversample: 4,
        };
        let numerical = json!({"base_lattice":base,"lattice":{"fundamentals_hz":[2e6],"orders":[159],"oversample":8}});
        for (index, (order, aft)) in [(79, 4), (79, 8), (159, 4), (159, 8)]
            .into_iter()
            .enumerate()
        {
            let got = report_lattice(
                &base,
                None,
                None,
                &numerical,
                true,
                index,
                &options().limits,
            )
            .unwrap();
            assert_eq!(got.orders, [order]);
            assert_eq!(got.oversample, aft);
            assert_eq!(got.fundamentals_hz, base.fundamentals_hz);
        }
    }

    fn advanced() -> (hb::Lattice, Vec<Vec<usize>>, Value) {
        let base = hb::Lattice {
            fundamentals_hz: vec![2e6],
            orders: vec![255],
            oversample: 4,
        };
        let numerical = json!({
            "base_lattice":{"fundamentals_hz":[2e6],"orders":[511],"oversample":4},
            "lattice":{"fundamentals_hz":[2e6],"orders":[1023],"oversample":8},
            "continuation_history":[{"base_lattice":base,"higher_orders":[511],
                "used_as_initial_guess_only":true,"qualified":false,
                "refinement_refusal":{"reports":[{}, {}, {}, {}]}}]
        });
        (base, vec![vec![511], vec![1023]], numerical)
    }

    #[test]
    fn advanced_pair_uses_actual_base_instead_of_original_request_order() {
        let (base, ladder, numerical) = advanced();
        let limits = options_for(RefinementPolicy::Adaptive255To1023).limits;
        for (index, expected) in [(511, 4), (511, 8), (1023, 4), (1023, 8)]
            .into_iter()
            .enumerate()
        {
            let lattice =
                report_lattice(&base, None, Some(&ladder), &numerical, true, index, &limits)
                    .unwrap();
            assert_eq!((lattice.orders[0], lattice.oversample), expected);
        }
        // A normally refused final pair has no claimed final lattice; the exact
        // retained continuation chain still fixes its coordinates.
        let refused = json!({"continuation_history":numerical["continuation_history"]});
        assert_eq!(
            report_lattice(&base, None, Some(&ladder), &refused, false, 1, &limits)
                .unwrap()
                .orders,
            [511]
        );
    }

    #[test]
    fn stale_actual_lattice_or_forged_continuation_refuses() {
        let (base, ladder, numerical) = advanced();
        let limits = options_for(RefinementPolicy::Adaptive255To1023).limits;
        for which in 0..7 {
            let mut bad = numerical.clone();
            match which {
                0 => bad["base_lattice"]["orders"] = json!([255]),
                1 => bad["lattice"]["orders"] = json!([511]),
                2 => bad["base_lattice"]["fundamentals_hz"] = json!([1e6]),
                3 => bad["base_lattice"]["oversample"] = json!(8),
                4 => bad["continuation_history"] = json!([]),
                5 => bad["continuation_history"][0]["qualified"] = json!(true),
                6 => bad["continuation_history"][0]["higher_orders"] = json!([159]),
                _ => unreachable!(),
            }
            assert!(
                report_lattice(&base, None, Some(&ladder), &bad, true, 1, &limits).is_err(),
                "must refuse case {which} before interpreting spectrum coordinates"
            );
        }
    }
}
