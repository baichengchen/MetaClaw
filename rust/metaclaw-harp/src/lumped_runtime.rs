//! Compact CPU scene state for passive lumped elements.
//!
//! Setup prepares all edge response factors and the scalar denominator. The
//! time loop performs no allocation; DFTs use the same midpoint clock as the
//! circuit solve. The empty runtime touches no electric field and allocates no
//! backing storage, preserving the previous scene route's arithmetic.

use crate::lumped::{State, Topology};
use crate::lumped_scene::PreparedElement;
use crate::observe::{Complex64, accumulate, phase};
use crate::port_models::{Real, crank_nicolson_close};
use crate::{Error, Layout};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Runtime {
    pub states: Vec<State>,
    pub old_voltage: Vec<f64>,
    /// `[element, frequency, {V,I,V_R,I_R}]`, unnormalised midpoint DFTs.
    pub dft: Vec<Complex64>,
}

impl Runtime {
    pub fn new<R: Real>(elements: &[PreparedElement], _cb: &[R], nf: usize) -> Self {
        Self {
            states: vec![State::default(); elements.len()],
            old_voltage: vec![0.; elements.len()],
            dft: vec![Complex64::default(); elements.len() * nf * 4],
        }
    }

    pub fn required_bytes(elements: &[PreparedElement], nf: usize) -> usize {
        let each = core::mem::size_of::<State>()
            .saturating_add(core::mem::size_of::<f64>())
            .saturating_add(nf.saturating_mul(4 * core::mem::size_of::<Complex64>()));
        elements.len().saturating_mul(each)
    }

    pub fn reset(&mut self) {
        self.states.fill(State::default());
        self.old_voltage.fill(0.);
        self.dft.fill(Complex64::default());
    }

    /// Electric initial conditions initialise every directly connected
    /// capacitor's terminal voltage. Internal series capacitor state is zero.
    pub fn initialize<R: Real>(&mut self, elements: &[PreparedElement], e: &[R]) {
        self.reset();
        self.begin(elements, e);
        for (element, (old, state)) in elements
            .iter()
            .zip(self.old_voltage.iter().zip(self.states.iter_mut()))
        {
            if element.coefficients.capacitor_is_terminal() {
                state.capacitor_voltage_v = *old;
            }
        }
    }

    /// Capture the old E-level voltage before the free Yee step.
    pub fn begin<R: Real>(&mut self, elements: &[PreparedElement], e: &[R]) {
        for (old, element) in self.old_voltage.iter_mut().zip(elements) {
            *old = element
                .indices
                .iter()
                .zip(&element.weights)
                .map(|(&i, &b)| b * e[i].to_f64())
                .sum();
        }
    }

    /// Apply each disjoint scalar passive correction after the free E step.
    pub fn finish<R: Real>(
        &mut self,
        elements: &[PreparedElement],
        e: &mut [R],
        frequencies: &[f64],
        step: usize,
        dt: f64,
    ) {
        for (j, element) in elements.iter().enumerate() {
            let free_voltage = element
                .indices
                .iter()
                .zip(&element.weights)
                .map(|(&i, &b)| b * e[i].to_f64())
                .sum();
            let sample = element.coefficients.solve_prepared(
                self.old_voltage[j],
                free_voltage,
                element.beta,
                element.inverse_denominator,
                &mut self.states[j],
            );
            let mut new_voltage = 0.;
            for ((&i, &response), &weight) in element
                .indices
                .iter()
                .zip(&element.response)
                .zip(&element.weights)
            {
                let value = R::from_f64(e[i].to_f64() - response * sample.current_a);
                e[i] = value;
                new_voltage += weight * value.to_f64();
            }
            self.old_voltage[j] = new_voltage;
            let values = [
                sample.voltage_v,
                sample.current_a,
                sample.resistor_voltage_v,
                sample.resistor_current_a,
            ];
            for (f, &frequency) in frequencies.iter().enumerate() {
                let clock = phase(frequency, step, dt, true);
                let factor = Complex64 {
                    re: clock.re * dt,
                    im: clock.im * dt,
                };
                for (channel, &value) in values.iter().enumerate() {
                    accumulate(
                        &mut self.dft[(j * frequencies.len() + f) * 4 + channel],
                        value,
                        factor,
                    );
                }
            }
        }
    }

    pub fn is_finite(&self) -> bool {
        self.states
            .iter()
            .all(|s| s.inductor_current_a.is_finite() && s.capacitor_voltage_v.is_finite())
            && self.old_voltage.iter().all(|x| x.is_finite())
            && self
                .dft
                .iter()
                .all(|x| x.re.is_finite() && x.im.is_finite())
    }

    pub fn bytes(&self) -> usize {
        core::mem::size_of_val(self.states.as_slice())
            + core::mem::size_of_val(self.old_voltage.as_slice())
            + core::mem::size_of_val(self.dft.as_slice())
    }
}

/// Heap storage borrowed from the scene; zero for no requested elements.
pub fn configuration_bytes(elements: &[PreparedElement]) -> usize {
    elements.iter().fold(0usize, |total, element| {
        total
            .saturating_add(element.id.len())
            .saturating_add(
                element
                    .indices
                    .len()
                    .saturating_mul(core::mem::size_of::<usize>()),
            )
            .saturating_add(
                (element.weights.len() + element.response.len())
                    .saturating_mul(core::mem::size_of::<f64>()),
            )
            .saturating_add(core::mem::size_of::<PreparedElement>())
    })
}

/// Reject stale preparation and combinations outside this passive update's
/// contract. The scene compiler provides the plain-language refusal text.
#[allow(clippy::too_many_arguments)]
pub fn validate<R: Real>(
    elements: &[PreparedElement],
    layout: &Layout,
    dt: f64,
    ca: &[R],
    cb: &[R],
    pec: &[u8],
    profiles: &[R],
    port_ids: &[usize],
    zero_ids: &[usize],
    copper_ids: &[usize],
) -> Result<(), Error> {
    if elements.is_empty() {
        return Ok(());
    }
    if !dt.is_finite() || dt <= 0. {
        return Err(Error::InvalidClock);
    }
    let ne = layout.count(true);
    if ca.len() != ne
        || cb.len() != ne
        || pec.len() != ne
        || profiles.len() != 3 * layout.profile_rows()
    {
        return Err(Error::Shape);
    }
    let mut all = BTreeSet::new();
    let mut ids = BTreeSet::new();
    for element in elements {
        let n = element.indices.len();
        if element.id.is_empty() || !ids.insert(&element.id) {
            return Err(Error::DuplicateIndex);
        }
        if n == 0 || element.weights.len() != n || element.response.len() != n {
            return Err(Error::Shape);
        }
        if !element.beta.is_finite()
            || element.beta <= 0.
            || !element.inverse_denominator.is_finite()
            || element.inverse_denominator <= 0.
            || !element.coefficients.conductance_s.is_finite()
            || element.coefficients.conductance_s <= 0.
        {
            return Err(Error::InvalidCoefficient);
        }
        let coefficients = &element.coefficients;
        if coefficients.topology > Topology::Parallel as u32
            || coefficients.has_inductor > 1
            || coefficients.has_capacitor > 1
            || [
                coefficients.history_i,
                coefficients.history_v,
                coefficients.inductor_step,
                coefficients.capacitor_step,
                coefficients.r_ohm,
            ]
            .iter()
            .any(|x| !x.is_finite())
            || coefficients.r_ohm < 0.
        {
            return Err(Error::InvalidCoefficient);
        }
        let mut beta = 0.;
        for ((&i, &b), &response) in element
            .indices
            .iter()
            .zip(&element.weights)
            .zip(&element.response)
        {
            if i >= ne {
                return Err(Error::InvalidIndex);
            }
            if !all.insert(i) {
                return Err(Error::Overlap);
            }
            if pec[i] != 0
                || port_ids.contains(&i)
                || zero_ids.contains(&i)
                || copper_ids.contains(&i)
            {
                return Err(Error::Overlap);
            }
            if !b.is_finite() || b == 0. || !response.is_finite() {
                return Err(Error::InvalidCoefficient);
            }
            let actual_cb = cb[i].to_f64();
            let actual_ca = ca[i].to_f64();
            if !actual_cb.is_finite()
                || actual_cb <= 0.
                || !actual_ca.is_finite()
                || !(-1. ..=1.).contains(&actual_ca)
                || !crank_nicolson_close(actual_cb, actual_ca, dt, R::EPSILON)
            {
                return Err(Error::InvalidCoefficient);
            }
            if response != actual_cb * b {
                return Err(Error::InvalidCoefficient);
            }
            beta += b * response;
            let (component, mut node) = layout.decode(i, true);
            for (axis, value) in node.iter_mut().enumerate() {
                if axis != component {
                    *value += 1;
                }
            }
            for (axis, &node_axis) in node.iter().enumerate() {
                if axis == component {
                    // The component spans these two E nodes and the H-profile
                    // midpoint. It is inside CPML if any of them is active,
                    // even though its own curl uses transverse derivatives.
                    for (position, electric) in [
                        (node_axis, true),
                        (node_axis + 1, true),
                        (node_axis, false),
                    ] {
                        let row = layout.profile_row(axis, position, electric);
                        if profiles[3 * row].to_f64() != 1. || profiles[3 * row + 1].to_f64() != 0.
                        {
                            return Err(Error::Overlap);
                        }
                    }
                    continue;
                }
                let row = layout.profile_row(axis, node_axis, true);
                if profiles[3 * row].to_f64() != 1. || profiles[3 * row + 1].to_f64() != 0. {
                    return Err(Error::Overlap);
                }
            }
        }
        if element.beta != beta
            || element
                .coefficients
                .inverse_denominator(beta)
                .map_err(|_| Error::InvalidCoefficient)?
                != element.inverse_denominator
        {
            return Err(Error::InvalidCoefficient);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lumped::Coefficients;

    fn element(topology: Topology) -> PreparedElement {
        let coefficients =
            Coefficients::new(topology, Some(50.), None, Some(1e-12), 1e-12).unwrap();
        let beta = 1.;
        PreparedElement {
            id: "load".into(),
            indices: vec![0],
            weights: vec![1e6],
            response: vec![1e-6],
            coefficients,
            beta,
            inverse_denominator: coefficients.inverse_denominator(beta).unwrap(),
            cell_capacitance_f: 1e-12,
        }
    }

    #[test]
    fn empty_runtime_preserves_fields_bitwise() {
        let mut runtime = Runtime::new(&[], &[1e-12], 3);
        let mut e = [0.3141592653589793_f64, -0., f64::MIN_POSITIVE];
        let original = e.map(f64::to_bits);
        runtime.begin(&[], &e);
        runtime.finish(&[], &mut e, &[1., 2., 3.], 0, 1e-12);
        assert_eq!(e.map(f64::to_bits), original);
        assert_eq!(runtime.bytes(), 0);
        assert_eq!(Runtime::required_bytes(&[], 3), 0);
        assert_eq!(configuration_bytes(&[]), 0);
    }

    #[test]
    fn parallel_capacitor_initializes_from_electric_voltage() {
        let elements = [element(Topology::Parallel)];
        let mut runtime = Runtime::new(&elements, &[1e-12], 1);
        runtime.initialize(&elements, &[3e-6]);
        assert_eq!(runtime.old_voltage, [3.]);
        assert_eq!(runtime.states[0].capacitor_voltage_v, 3.);
        assert_eq!(runtime.states[0].inductor_current_a, 0.);
        assert_eq!(runtime.bytes(), Runtime::required_bytes(&elements, 1));
    }

    #[test]
    fn singleton_series_capacitor_matches_parallel_from_nonzero_field() {
        let mut outputs = Vec::new();
        for topology in [Topology::Series, Topology::Parallel] {
            let mut prepared = element(topology);
            prepared.coefficients =
                Coefficients::new(topology, None, None, Some(1e-12), 1e-12).unwrap();
            prepared.inverse_denominator = prepared
                .coefficients
                .inverse_denominator(prepared.beta)
                .unwrap();
            assert!(prepared.coefficients.capacitor_is_terminal());
            let elements = [prepared];
            let mut runtime = Runtime::new(&elements, &[1e-12], 1);
            runtime.initialize(&elements, &[3e-6]);
            assert_eq!(runtime.states[0].capacitor_voltage_v, 3.);
            let mut e = [3.2e-6_f64];
            runtime.finish(&elements, &mut e, &[1e9], 0, 1e-12);
            assert!((e[0] - 3.1e-6).abs() < 1e-20);
            outputs.push(e[0]);
        }
        assert_eq!(outputs[0], outputs[1]);
    }

    #[test]
    fn compact_runtime_samples_resistor_branch_and_resets() {
        let mut load = element(Topology::Series);
        load.coefficients =
            Coefficients::new(Topology::Series, Some(50.), None, None, 1e-12).unwrap();
        load.inverse_denominator = load.coefficients.inverse_denominator(load.beta).unwrap();
        let elements = [load];
        let mut runtime = Runtime::new(&elements, &[1e-12], 1);
        let mut e = [1e-6_f64];
        runtime.initialize(&elements, &e);
        for n in 0..16 {
            runtime.begin(&elements, &e);
            e[0] = 1.02e-6;
            runtime.finish(&elements, &mut e, &[0.], n, 1e-12);
        }
        for (channel, expected) in [16e-12, 0.02 * 16e-12, 16e-12, 0.02 * 16e-12]
            .iter()
            .enumerate()
        {
            assert!((runtime.dft[channel].re - expected).abs() < 1e-25);
            assert_eq!(runtime.dft[channel].im, 0.);
        }
        assert!((e[0] - 1e-6).abs() < 1e-20);
        assert!(runtime.is_finite());
        runtime.reset();
        assert!(runtime.dft.iter().all(|x| *x == Complex64::default()));
        assert_eq!(runtime.states, [State::default()]);
    }

    #[test]
    fn low_level_validation_refuses_component_axis_cpml() {
        let layout = Layout::new([3, 3, 3]).unwrap();
        let n = layout.count(true);
        let elements = [element(Topology::Series)];
        let mut profiles = vec![0.; 3 * layout.profile_rows()];
        for row in profiles.as_chunks_mut::<3>().0 {
            row[0] = 1.;
        }
        let ca = vec![1.; n];
        let cb = vec![1e-12; n];
        let pec = vec![0; n];
        assert!(
            validate(
                &elements,
                &layout,
                1e-12,
                &ca,
                &cb,
                &pec,
                &profiles,
                &[],
                &[],
                &[]
            )
            .is_ok()
        );
        let row = layout.profile_row(0, 0, false);
        profiles[3 * row + 1] = 0.1;
        assert_eq!(
            validate(
                &elements,
                &layout,
                1e-12,
                &ca,
                &cb,
                &pec,
                &profiles,
                &[],
                &[],
                &[]
            ),
            Err(Error::Overlap)
        );
    }
}
