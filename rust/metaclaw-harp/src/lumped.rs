//! Passive lumped RLC companions at the electric-field time level.
//!
//! Voltage and all auxiliary states are at integer E times. `Step` contains
//! midpoint voltage/current. With `d = dt/2`, trapezoidal integration gives
//!
//! * series: `v_m = (R + L/d + d/C) i_m + v_C,n - (L/d) i_L,n`;
//! * parallel: `i_m = (1/R + d/L + C/d) v_m + i_L,n - (C/d) v_C,n`.
//!
//! Missing terms are omitted, including their auxiliary state. The current is
//! positive into the passive element. For a power-conjugate electric pattern
//! `b`, `v = b^T e`, the free Yee update is corrected by `e -= cb*b*i_m`.
//! Writing `beta = b^T cb b`, the coupled scalar solve is
//! `i_m = (g*(v_n+v_free)/2 + h)/(1+g*beta/2)`.
//!
//! Each companion is passive: its stored-energy increment equals midpoint
//! work minus `dt*R*i_R,m^2`. Coupling by the same pattern for voltage and
//! current preserves that identity and adds no restriction to the Yee CFL
//! limit. Trapezoidal integration is second order and maps physical angular
//! frequency to `Omega = 2*tan(omega*dt/2)/dt`.
//!
//! A specified capacitor ADDS its capacitance to the existing electromagnetic
//! gap capacitance. The latter is never subtracted: doing so could introduce
//! negative electric energy. Geometry compilation reports the gap capacitance.

/// Circuit connection, with absent positive-valued members omitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Topology {
    Series = 0,
    Parallel = 1,
}

/// Precomputed companion; no allocation during stepping.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Coefficients {
    pub topology: u32,
    pub has_inductor: u32,
    pub has_capacitor: u32,
    pub conductance_s: f64,
    pub history_i: f64,
    pub history_v: f64,
    /// `dt/L` for a parallel inductor; unused for a series inductor.
    pub inductor_step: f64,
    /// `dt/C` for a series capacitor; unused for a parallel capacitor.
    pub capacitor_step: f64,
    /// Zero denotes an omitted resistor, never a short circuit.
    pub r_ohm: f64,
}

/// The only circuit state retained between steps (16 bytes per element).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct State {
    pub inductor_current_a: f64,
    pub capacitor_voltage_v: f64,
}

/// Power-conjugate midpoint samples, including the resistor branch alone.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Step {
    pub voltage_v: f64,
    pub current_a: f64,
    pub resistor_voltage_v: f64,
    pub resistor_current_a: f64,
}

impl Coefficients {
    /// A capacitor directly across the terminal has no independent internal
    /// node: this covers parallel C and the series singleton C form.
    #[inline(always)]
    pub fn capacitor_is_terminal(&self) -> bool {
        self.has_capacitor != 0
            && (self.topology == Topology::Parallel as u32
                || (self.topology == Topology::Series as u32
                    && self.has_inductor == 0
                    && self.r_ohm == 0.))
    }

    pub fn new(
        topology: Topology,
        r_ohm: Option<f64>,
        l_h: Option<f64>,
        c_f: Option<f64>,
        dt: f64,
    ) -> Result<Self, &'static str> {
        if !dt.is_finite() || dt <= 0. {
            return Err("Lumped elements require a finite positive time step.");
        }
        if r_ohm.is_none() && l_h.is_none() && c_f.is_none() {
            return Err("A lumped element requires at least one R, L or C member.");
        }
        if [r_ohm, l_h, c_f]
            .iter()
            .flatten()
            .any(|x| !x.is_finite() || *x <= 0.)
        {
            return Err("Lumped element values must be finite and positive.");
        }
        let mut out = Self {
            topology: topology as u32,
            has_inductor: u32::from(l_h.is_some()),
            has_capacitor: u32::from(c_f.is_some()),
            conductance_s: 0.,
            history_i: 0.,
            history_v: 0.,
            inductor_step: 0.,
            capacitor_step: 0.,
            r_ohm: r_ohm.unwrap_or(0.),
        };
        match topology {
            Topology::Series => {
                let zl = l_h.map_or(0., |l| 2. * l / dt);
                let zc = c_f.map_or(0., |c| 0.5 * dt / c);
                let z = out.r_ohm + zl + zc;
                out.conductance_s = 1. / z;
                out.history_i = zl / z;
                out.history_v = if c_f.is_some() { -1. / z } else { 0. };
                out.capacitor_step = c_f.map_or(0., |c| dt / c);
            }
            Topology::Parallel => {
                let gl = l_h.map_or(0., |l| 0.5 * dt / l);
                let gc = c_f.map_or(0., |c| 2. * c / dt);
                out.conductance_s = r_ohm.map_or(0., |r| 1. / r) + gl + gc;
                out.history_i = f64::from(u32::from(l_h.is_some()));
                out.history_v = -gc;
                out.inductor_step = l_h.map_or(0., |l| dt / l);
            }
        }
        if !out.conductance_s.is_finite()
            || out.conductance_s <= 0.
            || !out.history_i.is_finite()
            || !out.history_v.is_finite()
            || !out.inductor_step.is_finite()
            || !out.capacitor_step.is_finite()
        {
            return Err("Lumped element companion coefficients exceed floating-point range.");
        }
        Ok(out)
    }

    #[inline(always)]
    pub fn history(&self, state: &State) -> f64 {
        self.history_i * state.inductor_current_a + self.history_v * state.capacitor_voltage_v
    }

    #[inline(always)]
    pub fn current(&self, state: &State, voltage_mid: f64) -> f64 {
        self.conductance_s * voltage_mid + self.history(state)
    }

    #[inline(always)]
    pub fn advance(&self, state: &State, voltage_mid: f64, current_mid: f64) -> State {
        if self.topology == Topology::Series as u32 {
            State {
                inductor_current_a: if self.has_inductor != 0 {
                    2. * current_mid - state.inductor_current_a
                } else {
                    0.
                },
                capacitor_voltage_v: if self.has_capacitor != 0 {
                    state.capacitor_voltage_v + self.capacitor_step * current_mid
                } else {
                    0.
                },
            }
        } else {
            State {
                inductor_current_a: if self.has_inductor != 0 {
                    state.inductor_current_a + self.inductor_step * voltage_mid
                } else {
                    0.
                },
                capacitor_voltage_v: if self.has_capacitor != 0 {
                    2. * voltage_mid - state.capacitor_voltage_v
                } else {
                    0.
                },
            }
        }
    }

    #[inline(always)]
    pub fn sample(&self, voltage_mid: f64, current_mid: f64) -> Step {
        let (resistor_voltage_v, resistor_current_a) = if self.r_ohm == 0. {
            (0., 0.)
        } else if self.topology == Topology::Series as u32 {
            (self.r_ohm * current_mid, current_mid)
        } else {
            (voltage_mid, voltage_mid / self.r_ohm)
        };
        Step {
            voltage_v: voltage_mid,
            current_a: current_mid,
            resistor_voltage_v,
            resistor_current_a,
        }
    }

    /// Freeze this factor with the geometry; a positive `beta = b^T cb b`
    /// gives a positive passive denominator for every admitted element.
    pub fn inverse_denominator(&self, beta: f64) -> Result<f64, &'static str> {
        if !beta.is_finite() || beta <= 0. {
            return Err("Lumped element coupling must be finite and positive.");
        }
        let denominator = 1. + 0.5 * beta * self.conductance_s;
        if !denominator.is_finite() {
            return Err("Lumped element coupling exceeds floating-point range.");
        }
        Ok(1. / denominator)
    }

    /// Correct a free electric update. Caller supplies positive finite `beta`
    /// and applies `e -= cb*b*step.current_a` to the same voltage pattern.
    #[inline(always)]
    pub fn solve(&self, old_voltage: f64, free_voltage: f64, beta: f64, state: &mut State) -> Step {
        self.solve_prepared(
            old_voltage,
            free_voltage,
            beta,
            1. / (1. + 0.5 * beta * self.conductance_s),
            state,
        )
    }

    /// Same solve with the geometry-dependent denominator prepared once.
    /// `inverse_denominator` must come from this coefficient set and `beta`.
    #[inline(always)]
    pub fn solve_prepared(
        &self,
        old_voltage: f64,
        free_voltage: f64,
        beta: f64,
        inverse_denominator: f64,
        state: &mut State,
    ) -> Step {
        // A directly connected capacitor is at the terminal voltage, not an
        // independent series-node voltage. Rebind to the actual (possibly
        // FP32-rounded) old E value instead of accumulating roundoff drift.
        if self.capacitor_is_terminal() {
            state.capacitor_voltage_v = old_voltage;
        }
        let open_mid = 0.5 * (old_voltage + free_voltage);
        let history = self.history(state);
        let current = (self.conductance_s * open_mid + history) * inverse_denominator;
        // The direct formula retains the small voltage at low impedance.
        let voltage = (open_mid - 0.5 * beta * history) * inverse_denominator;
        *state = self.advance(state, voltage, current);
        self.sample(voltage, current)
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use core::f64::consts::PI;

    #[derive(Clone, Copy)]
    struct Z(f64, f64);
    impl Z {
        fn inv(self) -> Self {
            let d = self.0 * self.0 + self.1 * self.1;
            Self(self.0 / d, -self.1 / d)
        }
        fn amplitude(self, phase: f64) -> f64 {
            self.0 * phase.cos() - self.1 * phase.sin()
        }
        fn abs(self) -> f64 {
            self.0.hypot(self.1)
        }
        fn divide(self, other: Self) -> Self {
            let inv = other.inv();
            Self(
                self.0 * inv.0 - self.1 * inv.1,
                self.0 * inv.1 + self.1 * inv.0,
            )
        }
    }

    fn admittance(
        topology: Topology,
        r: Option<f64>,
        l: Option<f64>,
        c: Option<f64>,
        omega: f64,
    ) -> Z {
        match topology {
            Topology::Series => Z(
                r.unwrap_or(0.),
                l.map_or(0., |x| omega * x) - c.map_or(0., |x| 1. / (omega * x)),
            )
            .inv(),
            Topology::Parallel => Z(
                r.map_or(0., |x| 1. / x),
                c.map_or(0., |x| omega * x) - l.map_or(0., |x| 1. / (omega * x)),
            ),
        }
    }

    #[test]
    fn rejects_invalid_members_and_timestep() {
        for bad in [0., -1., f64::NAN, f64::INFINITY] {
            assert!(Coefficients::new(Topology::Series, Some(bad), None, None, 1e-12).is_err());
            assert!(Coefficients::new(Topology::Parallel, None, Some(bad), None, 1e-12).is_err());
            assert!(Coefficients::new(Topology::Series, None, None, Some(bad), 1e-12).is_err());
            assert!(Coefficients::new(Topology::Parallel, Some(1.), None, None, bad).is_err());
        }
        assert!(Coefficients::new(Topology::Series, None, None, None, 1e-12).is_err());
    }

    #[test]
    fn single_edge_impedance_matches_bilinear_analytic_all_members() {
        let dt = 1e-12;
        let theta = 2. * PI / 512.;
        let omega = 2. * (0.5 * theta).tan() / dt;
        let beta = dt / 1e-12;
        let mut worst = 0_f64;
        for topology in [Topology::Series, Topology::Parallel] {
            for mask in 1..8 {
                let r = (mask & 1 != 0).then_some(50.);
                let l = (mask & 2 != 0).then_some(2e-9);
                let c = (mask & 4 != 0).then_some(0.7e-12);
                let coefficients = Coefficients::new(topology, r, l, c, dt).unwrap();
                let y = admittance(topology, r, l, c, omega);
                let mut state = State {
                    inductor_current_a: if topology == Topology::Series && l.is_some() {
                        y.0
                    } else {
                        0.
                    },
                    capacitor_voltage_v: if let Some(c) = c {
                        if topology == Topology::Series {
                            y.1 / (omega * c)
                        } else {
                            1.
                        }
                    } else {
                        0.
                    },
                };
                let mut old_v = 1.;
                let (mut vd, mut id) = (Z(0., 0.), Z(0., 0.));
                for n in 0..8192 {
                    let phase = theta * (n as f64 + 0.5);
                    let target_i = (0.5 * theta).cos() * y.amplitude(phase);
                    let free = (theta * (n as f64 + 1.)).cos() + beta * target_i;
                    let step = coefficients.solve(old_v, free, beta, &mut state);
                    old_v = free - beta * step.current_a;
                    vd.0 += step.voltage_v * phase.cos();
                    vd.1 -= step.voltage_v * phase.sin();
                    id.0 += step.current_a * phase.cos();
                    id.1 -= step.current_a * phase.sin();
                }
                let measured = vd.divide(id);
                let expected = y.inv();
                let relative =
                    Z(measured.0 - expected.0, measured.1 - expected.1).abs() / expected.abs();
                worst = worst.max(relative);
                assert!(
                    relative < 1e-9,
                    "{topology:?} mask={mask}, relative impedance error={relative:e}"
                );
            }
        }
        println!("lumped discrete impedance worst_relative_error={worst:.17e}");
    }

    #[test]
    fn million_step_extreme_values_preserve_passive_energy_bound() {
        let dt = 1e-12;
        let gap_c = 1e-12;
        let beta = dt / gap_c;
        let mut worst = 0_f64;
        let mut worst_increase = 0_f64;
        let mut cases = 0;
        for topology in [Topology::Series, Topology::Parallel] {
            for mask in 1..8 {
                for corner in 0..8 {
                    // Avoid duplicate corners when a member is absent.
                    if corner & !mask != 0 {
                        continue;
                    }
                    let r = (mask & 1 != 0).then_some(if corner & 1 == 0 { 1e-3 } else { 1e6 });
                    let l = (mask & 2 != 0).then_some(if corner & 2 == 0 { 1e-12 } else { 1e-3 });
                    let c = (mask & 4 != 0).then_some(if corner & 4 == 0 { 1e-15 } else { 1e-6 });
                    let coefficients = Coefficients::new(topology, r, l, c, dt).unwrap();
                    let mut state = State {
                        inductor_current_a: 0.,
                        capacitor_voltage_v: if c.is_some()
                            && (topology == Topology::Parallel || mask == 4)
                        {
                            1.
                        } else {
                            0.
                        },
                    };
                    let energy = |v: f64, s: State| {
                        0.5 * (gap_c * v * v
                            + l.unwrap_or(0.) * s.inductor_current_a.powi(2)
                            + c.unwrap_or(0.) * s.capacitor_voltage_v.powi(2))
                    };
                    let mut voltage = 1.;
                    let initial = energy(voltage, state);
                    let mut previous_ratio = 1.;
                    for _ in 0..1_000_000 {
                        let step = coefficients.solve(voltage, voltage, beta, &mut state);
                        voltage -= beta * step.current_a;
                        let ratio = energy(voltage, state) / initial;
                        worst = worst.max(ratio);
                        worst_increase = worst_increase.max(ratio - previous_ratio);
                        assert!(
                            ratio.is_finite()
                                && ratio <= 1. + 1e-9
                                && ratio <= previous_ratio + 1e-9,
                            "{topology:?} mask={mask} corner={corner} energy ratio={ratio:e}"
                        );
                        previous_ratio = ratio;
                    }
                    cases += 1;
                }
            }
        }
        println!(
            "lumped stability cases={cases}, steps_per_case=1000000, worst_energy_ratio={worst:.17e}, worst_step_energy_increase={worst_increase:.17e}"
        );
    }

    #[test]
    fn resistor_branch_power_and_trapezoidal_energy_identity() {
        let dt = 1e-12;
        for topology in [Topology::Series, Topology::Parallel] {
            let r = 50.;
            let l = 1e-9;
            let c = 1e-12;
            let coefficients = Coefficients::new(topology, Some(r), Some(l), Some(c), dt).unwrap();
            let old = State {
                inductor_current_a: 0.002,
                capacitor_voltage_v: 0.3,
            };
            let v = 0.6;
            let i = coefficients.current(&old, v);
            let new = coefficients.advance(&old, v, i);
            let step = coefficients.sample(v, i);
            let delta = 0.5 * l * (new.inductor_current_a.powi(2) - old.inductor_current_a.powi(2))
                + 0.5 * c * (new.capacitor_voltage_v.powi(2) - old.capacitor_voltage_v.powi(2));
            let loss = step.resistor_voltage_v * step.resistor_current_a;
            let expected = dt * (v * i - loss);
            assert!((delta - expected).abs() < 1e-25);
            assert!(loss >= 0.);
        }
    }

    #[test]
    fn capacitor_adds_to_existing_gap_capacitance() {
        let dt = 1e-12;
        let gap_c = 2e-12;
        let added_c = 3e-12;
        let drive_current = 0.01;
        for topology in [Topology::Series, Topology::Parallel] {
            let coefficients = Coefficients::new(topology, None, None, Some(added_c), dt).unwrap();
            let beta = dt / gap_c;
            let mut state = State::default();
            let free = beta * drive_current;
            let sample = coefficients.solve(0., free, beta, &mut state);
            let voltage = free - beta * sample.current_a;
            let expected = dt * drive_current / (gap_c + added_c);
            assert!((voltage - expected).abs() < 1e-18);
            assert!((state.capacitor_voltage_v - expected).abs() < 1e-18);
        }
    }

    #[test]
    fn combines_existing_material_cn_loss_without_splitting() {
        let dt = 1e-12;
        let gap_c = 2e-12;
        let material_g = 0.07;
        let resistor = 50.;
        let alpha = dt * material_g / (2. * gap_c);
        let ca = (1. - alpha) / (1. + alpha);
        let cb = dt / (1. + alpha);
        let beta = cb / gap_c;
        let coefficients =
            Coefficients::new(Topology::Series, Some(resistor), None, None, dt).unwrap();
        let sample = coefficients.solve(1., ca, beta, &mut State::default());
        let voltage = ca - beta * sample.current_a;
        let total_alpha = dt * (material_g + 1. / resistor) / (2. * gap_c);
        let expected = (1. - total_alpha) / (1. + total_alpha);
        assert!((voltage - expected).abs() < 1e-15);
    }
}
