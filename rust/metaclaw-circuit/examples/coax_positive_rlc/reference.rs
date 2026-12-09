use super::*;
use metaclaw_circuit::{
    DaeModel,
    coupling::{Binding, CoupledModel, TerminalPair},
    devices::vbic::{AmplifierCircuit, IhpRecipe},
    linear::{self, PreparedLinearSession},
    network::{Element, ScaledModel},
    numerics::NewtonOptions,
    periodic::{NetworkNoise, NoiseModel},
};
use nalgebra::{DMatrix, DVector};

pub(super) fn passive(model: &PassiveStateSpace) -> Result<Vec<PassiveRow>> {
    let n = model.states;
    let a = DMatrix::from_row_slice(n, n, &model.a).map(|v| C::new(v, 0.));
    let b = DMatrix::from_row_slice(n, 2, &model.b).map(|v| C::new(v, 0.));
    let cm = DMatrix::from_row_slice(2, n, &model.c).map(|v| C::new(v, 0.));
    let mut rows = Vec::new();
    for frequency_hz in FREQUENCIES {
        let s = C::new(0., std::f64::consts::TAU * frequency_hz);
        let matrix = DMatrix::identity(n, n) * s - &a;
        let z = matrix
            .clone()
            .lu()
            .solve(&b)
            .ok_or("singular passive reference operator")?;
        let residual = &matrix * &z - &b;
        require(
            residual.norm() / b.norm() <= 1e-10,
            "passive original-equation residual",
        )?;
        let mut y = &cm * &z;
        for p in 0..2 {
            for q in 0..2 {
                y[(p, q)] += model.d[p * 2 + q] + s * model.e[p * 2 + q];
            }
        }
        let columns = (0..2)
            .map(|p| PassiveColumn {
                state: (0..n).map(|i| Fourier::from(z[(i, p)])).collect(),
                entering_current_a: (0..2).map(|i| Fourier::from(y[(i, p)])).collect(),
            })
            .collect();
        rows.push(PassiveRow {
            frequency_hz,
            columns,
        });
    }
    Ok(rows)
}
fn quadratic(h: &[C], s: &[Vec<C>], start: usize) -> Result<f64> {
    let mut value = C::default();
    for i in start..h.len() {
        for j in start..h.len() {
            value += h[i] * s[i][j] * h[j].conj();
        }
    }
    require(
        value.re.is_finite()
            && value.im.is_finite()
            && value.re > 0.
            && value.im.abs() <= 1e-12 * value.re,
        "finite positive real source-noise reference required",
    )?;
    Ok(value.re)
}
pub(super) fn intrinsic_indices(
    ids: &[String],
    inner_count: usize,
) -> Result<Vec<(&'static str, usize)>> {
    require(
        inner_count == 21 && ids.len() == 221,
        "exact repaired original core/EM noise roster required",
    )?;
    let rust_names = [
        "ibei-shot",
        "ibei-flicker",
        "ibex-shot",
        "ibex-flicker",
        "forward-transport-shot",
        "ibep-shot",
        "ibep-flicker",
        "rcx-thermal",
        "rci-thermal",
        "rbx-thermal",
        "rbi-thermal",
        "re-thermal",
        "rbp-thermal",
        "parasitic-transport-shot",
        "rs-thermal",
    ];
    check::INTRINSIC_TYPES
        .into_iter()
        .zip(rust_names)
        .map(|(native, rust)| {
            let identity = format!("inner/element0/vbic/{rust}");
            let index = ids
                .iter()
                .position(|s| s == &identity)
                .ok_or("missing exact original VBIC primitive in source noise roster")?;
            require(
                index < inner_count,
                "intrinsic primitive outside exact inner roster",
            )?;
            Ok((native, index))
        })
        .collect()
}
pub(super) fn prepare(
    source: &PlanarCoaxReduction,
    composition: &Value,
    rlc: &Rlc,
) -> Result<References> {
    require(
        composition["numerical_composition_accepted"] == true
            && composition["total_states"] == 230
            && composition["producer"]["kind"] == "dc_completed_planar_surface_diffusion"
            && composition["producer"]["controls"] == serde_json::to_value(&source.controls)?
            && composition["producer"]["geometry"] == serde_json::to_value(&source.geometry)?,
        "exact accepted n8 source composition required",
    )?;
    let amp = AmplifierCircuit::ihp_emitter_degenerated(&IhpRecipe::default(), 1.16, 1.4, 100.)?;
    let (mut network, map) = amp.network.with_added_nodes(1)?;
    let load = amp.network.node_count;
    for port in [2, load] {
        network.elements.push(Element::Resistor {
            positive: Some(port),
            negative: None,
            ohms: 50.,
        });
    }
    require(
        serde_json::to_value(&network)? == composition["network"]
            && network.dimension() == 23
            && load == 7,
        "original Nx4 source/load/bias/choke network changed",
    )?;
    let binding: Binding = serde_json::from_value(composition["binding"].clone())?;
    require(
        binding.port_names == ["P1", "P2"]
            && binding.reference_ohms == [50., 50.]
            && binding.reference_planes == ["z=0m:annular-endplane", "z=0.001m:annular-endplane"]
            && binding.extraction_id == source.controls.plan_identity
            && binding.circuit_id == "unchanged-IHP-nx4-vbb1.16-vcc1.4-Re100-source50-coax-load50",
        "original terminal/plane/circuit binding required",
    )?;
    let n = 230;
    let mut dc = map.extend(&amp.dc_source, &[0.])?;
    dc.resize(n, 0.);
    let mut state_scales = map.extend(&amp.state_scales, &[1.])?;
    state_scales.resize(n, 1e-8);
    let mut equation_scales = map.extend(&amp.equation_scales, &[0.001])?;
    equation_scales.resize(n, 1e4);
    let mut frequencies = vec![0.];
    frequencies.extend(FREQUENCIES);
    let model = CoupledModel::new_with_limits(
        network.clone(),
        source.model.clone(),
        vec![
            TerminalPair {
                positive: 5,
                negative: None,
            },
            TerminalPair {
                positive: load,
                negative: None,
            },
        ],
        binding,
        &frequencies,
        LIMITS,
    )?;
    let scaled = ScaledModel {
        model,
        state_scales: state_scales.clone(),
        equation_scales,
    };
    let old: linear::OperatingPoint =
        serde_json::from_value(composition["dc_operating_point"].clone())?;
    let options = NewtonOptions {
        absolute_tolerance: 1e-9,
        relative_tolerance: 1e-10,
        max_iterations: 100,
        ..Default::default()
    };
    let point = linear::operating_point(&scaled, &scaled.scale_source(&dc)?, &old.state, &options)?;
    require(
        point.residual_norm <= 1e-9,
        "fresh source DC residual exceeds frozen absolute gate",
    )?;
    let physical = point
        .state
        .iter()
        .zip(&state_scales)
        .map(|(x, s)| x * s)
        .collect::<Vec<_>>();
    let inner = NetworkNoise::new(&network, 300.)?;
    let inner_count = inner.channel_names().len();
    let noise = scaled.model.noise_with_channel_limit(&inner, 300., 256)?;
    let count = noise.channel_names().len();
    require(
        inner_count == 21 && count == 221,
        "exact repaired full221-channel stationary roster required",
    )?;
    let mut prepared = PreparedLinearSession::with_backend_and_state_limit(
        &scaled,
        &point,
        &options,
        linear::LinearBackend::Dense,
        256,
    )?;
    let mut rows = Vec::new();
    let intrinsic_indices = intrinsic_indices(&noise.channel_names(), inner_count)?;
    for frequency_hz in FREQUENCIES {
        let covariance = noise.stationary_covariance(frequency_hz)?;
        let injection = noise.coupling(0., &physical, frequency_hz)?;
        let mut h = vec![C::default(); count];
        for (j, value) in h.iter_mut().enumerate() {
            let drive = injection
                .iter()
                .zip(&scaled.equation_scales)
                .map(|(row, s)| row[j] / s)
                .collect::<Vec<_>>();
            *value = prepared.response(frequency_hz, &drive)?[load] * state_scales[load];
        }
        let mut drive = vec![C::default(); n];
        drive[2] = C::new(1. / 50. / scaled.equation_scales[2], 0.);
        let gain = prepared.response(frequency_hz, &drive)?[load] * state_scales[load];
        require(
            gain.re.is_finite() && gain.im.is_finite() && gain.norm() > 0.,
            "finite nonzero source gain required",
        )?;
        let mut intrinsic = std::collections::BTreeMap::new();
        for &(native, j) in &intrinsic_indices {
            require(
                j < inner_count
                    && covariance[j][j] == C::new(1., 0.)
                    && covariance[j]
                        .iter()
                        .enumerate()
                        .all(|(k, s)| k == j || *s == C::default()),
                "independent unit primitive covariance required for per-source DNO reference",
            )?;
            let psd = h[j].norm_sqr();
            require(
                psd.is_finite() && psd >= 0.,
                "nonfinite intrinsic output-noise reference",
            )?;
            intrinsic.insert(native.to_string(), psd);
        }
        rows.push(NoiseRow {
            frequency_hz,
            total_two_sided_v2_hz: quadratic(&h, &covariance, 0)?,
            em_two_sided_v2_hz: quadratic(&h, &covariance, inner_count)?,
            gain: gain.into(),
            intrinsic_two_sided_v2_hz: intrinsic,
        });
    }
    Ok(References {
        passive: passive(&source.model)?,
        noise: rows,
        dc_state: physical,
        state_scales,
        dc_residual: point.residual_norm,
        source_model: source.model.clone(),
        rlc: rlc.clone(),
    })
}

/// Original normalized equation residual for native physical-state readbacks.
pub(super) fn residual(
    model: &PassiveStateSpace,
    z: &[C],
    port: usize,
    frequency: f64,
) -> Result<f64> {
    require(
        z.len() == STATES && port < 2,
        "complete passive state vector required",
    )?;
    let s = C::new(0., std::f64::consts::TAU * frequency);
    let matrix = DMatrix::identity(STATES, STATES) * s
        - DMatrix::from_row_slice(STATES, STATES, &model.a).map(|v| C::new(v, 0.));
    let b = DVector::from_iterator(
        STATES,
        (0..STATES).map(|i| C::new(model.b[i * 2 + port], 0.)),
    );
    let vector = DVector::from_column_slice(z);
    let r = &matrix * &vector - &b;
    // Same unrelaxed RHS-relative original-equation gate as PreparedLinearSession.
    let value = r.norm() / b.norm();
    require(
        value.is_finite(),
        "nonfinite native original-equation residual",
    )?;
    Ok(value)
}
