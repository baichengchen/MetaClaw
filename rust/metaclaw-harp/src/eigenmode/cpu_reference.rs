//! Small CPU fixtures using the same canonical staggered field updates.
use super::{
    Prepared,
    cuda::{Drive, Executor, Output},
};
use crate::{
    float64::{Coefficients, update_e_cell, update_h_cell},
    observe::{Complex64, accumulate, phase},
};
use serde_json::{Value, json};
use std::time::Instant;

pub(super) struct Reference<'a> {
    pub prepared: &'a Prepared,
    pub sources: &'a [usize],
    pub probes: &'a [usize],
    pub max_energy_error: f64,
}

impl Executor for Reference<'_> {
    fn run(&mut self, drive: Drive<'_>) -> Result<Output, String> {
        let start = Instant::now();
        let p = self.prepared;
        let l = p.mesh.layout;
        let c = Coefficients {
            widths: &p.mesh.widths,
            sh: &p.mesh.sh,
            ie: &p.mesh.ie,
            ca: &p.ca,
            cb: &p.cb,
            profiles: &p.profiles,
            pec: &p.mesh.pec,
        };
        let mut e = vec![0.; l.count(true)];
        let mut h = vec![0.; l.count(false)];
        let mut pe = vec![[0.; 2]; e.len()];
        let mut ph = vec![[0.; 2]; h.len()];
        let mut probes = vec![Vec::with_capacity(drive.pulse.len()); self.probes.len()];
        let mut edft = vec![Complex64::default(); e.len()];
        let mut hdft = vec![Complex64::default(); h.len()];
        let source_last = drive.pulse.iter().rposition(|&p| p != 0.).unwrap_or(0);
        let mut energy_reference: Option<f64> = None;
        for (n, &pulse) in drive.pulse.iter().enumerate() {
            let mut h_product = 0.;
            for (i, (value, history)) in h.iter_mut().zip(&mut ph).enumerate() {
                let next = update_h_cell(i, &l, p.dt_s, &c, &e, *value, *history);
                h_product += *value * next.value;
                *value = next.value;
                *history = next.history;
            }
            if n > source_last {
                let energy = 0.5 * (e.iter().map(|v| v * v).sum::<f64>() + h_product);
                let base = *energy_reference.get_or_insert(energy);
                if base > 0. {
                    self.max_energy_error = self.max_energy_error.max((energy / base - 1.).abs());
                }
            }
            for (i, (value, history)) in e.iter_mut().zip(&mut pe).enumerate() {
                let next = update_e_cell(i, &l, &c, &h, *value, *history);
                *value = next.value;
                *history = next.history;
            }
            for (&i, &w) in self.sources.iter().zip(drive.weights) {
                e[i] += w * pulse;
            }
            for (&i, row) in self.probes.iter().zip(&mut probes) {
                row.push(e[i]);
            }
            if let Some(f) = drive
                .capture_frequency_hz
                .filter(|_| n >= drive.capture_start_step)
            {
                for (magnetic, field, dft) in [(false, &e, &mut edft), (true, &h, &mut hdft)] {
                    let mut w = phase(f, n, p.dt_s, magnetic);
                    w.re *= p.dt_s;
                    w.im *= p.dt_s;
                    for (&x, y) in field.iter().zip(dft) {
                        accumulate(y, x, w);
                    }
                }
            }
        }
        Ok(Output {
            probes,
            electric_dft: edft,
            magnetic_dft: hdft,
            steps: drive.pulse.len(),
            elapsed_s: start.elapsed().as_secs_f64(),
        })
    }

    fn close(&mut self) -> Result<Value, String> {
        Ok(json!({"backend":"cpu_unit_fixture"}))
    }
}

pub(super) fn cavity() -> Prepared {
    let axes = [6, 5, 4].map(|n| (0..=n).map(|x| x as f64 * 0.001).collect::<Vec<_>>());
    super::prepare(&json!({"analysis":{"type":"eigenmode","f_min_hz":35e9,"f_max_hz":58e9,"max_modes":8,"probe_count":4,"source_sets":2,"steps":4000},"scene":{"schema":"metaclaw.antenna-scene/1","mesh":{"axes_m":{"x":axes[0],"y":axes[1],"z":axes[2]},"pml_cells":0},"boundary":{"type":"pec"},"materials":[],"dielectrics":[],"conductors":[]}})).unwrap()
}

#[test]
fn cpu_cavity_matches_discrete_yee() {
    use super::{
        inversion::{PencilOptions, extract},
        pulse::Band,
        reference::{CavitySpec, rectangular_cavity_modes},
        solve::supports,
    };
    let p = cavity();
    let support = supports(&p).unwrap();
    let mut executor = Reference {
        prepared: &p,
        sources: &support.indices,
        probes: &support.probes,
        max_energy_error: 0.,
    };
    let shape = Band::guard(35e9, 58e9).pulse();
    let free = shape.first_free(p.dt_s);
    let pulse = shape.samples(p.dt_s, 4000).unwrap();
    let mut traces = Vec::new();
    for weights in &support.weights {
        let output = executor
            .run(Drive {
                steps: pulse.len(),
                pulse: &pulse,
                weights,
                capture_frequency_hz: None,
                capture_start_step: 0,
            })
            .unwrap();
        traces.push(
            output
                .probes
                .into_iter()
                .map(|mut row| row.split_off(free))
                .collect(),
        );
    }
    let fit = extract(&traces, p.dt_s, &PencilOptions::new(35e9, 58e9, 8)).unwrap();
    let reference = rectangular_cavity_modes(
        &CavitySpec {
            lengths_m: [0.006, 0.005, 0.004],
            cells: [6, 5, 4],
            dt_s: p.dt_s,
            epsilon_r: 1.,
            mu_r: 1.,
        },
        6,
    )
    .unwrap();
    let found = fit
        .modes
        .iter()
        .flat_map(|m| std::iter::repeat_n(m.frequency_hz, m.multiplicity))
        .collect::<Vec<_>>();
    assert_eq!(found.len(), reference.len(), "{fit:?}");
    for (f, r) in found.into_iter().zip(reference) {
        assert!((f / r.frequency_hz - 1.).abs() < 1e-9, "{f} vs {r:?}");
    }
    assert!(
        executor.max_energy_error < 1e-12,
        "{}",
        executor.max_energy_error
    );
}

#[test]
fn cpu_capture_is_pure() {
    let p = cavity();
    let support = super::solve::supports(&p).unwrap();
    let mut reference = Reference {
        prepared: &p,
        sources: &support.indices,
        probes: &support.probes,
        max_energy_error: 0.,
    };
    let result =
        super::solve::execute(&p, &support, &mut reference, &mut |_| {}, &mut |_, _, _| {
            Ok(())
        })
        .unwrap();
    let row = &result.report["modes"][0];
    assert!((row["frequency_hz"].as_f64().unwrap() / 38.691059561e9 - 1.).abs() < 1e-9);
    let detail = &row["capture"];
    let rayleigh = detail["rayleigh_relative_difference"].as_f64().unwrap();
    let balance = detail["electric_magnetic_imbalance"].as_f64().unwrap();
    assert!(rayleigh < 1e-6, "{detail}");
    assert!(balance < 1e-6, "{detail}");
    let sigma = detail["sigma_s"].as_f64().unwrap();
    let plan = super::capture::Plan::new(
        row["frequency_hz"].as_f64().unwrap(),
        0.,
        detail["neighbour_gap_hz"].as_f64().unwrap(),
        p.dt_s,
        1.,
    );
    assert_eq!(plan.start, (16. * sigma / p.dt_s).ceil() as usize + 2);
}
