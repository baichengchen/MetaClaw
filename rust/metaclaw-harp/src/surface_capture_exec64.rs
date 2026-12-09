//! Budgeted raw native surface harmonic capture. No incident subtraction.
//! Values retain native staggered locations in peak SI units and positive-time phasors. A captured
//! surface is not a convergence certificate or an accepted physical result.
use crate::{
    Error, field_storage64::FieldStorage64, source_transport64::DipoleTfsf64,
    surface_capture64::SurfaceCapturePlan64, tiled_grid::Field, yee_transport64::DielectricYee64,
};
use rustfft::num_complex::Complex64 as C;
use serde_json::{Value, json};
#[derive(Clone, Copy, Debug)]
pub struct CaptureBudget64 {
    pub max_traces: u64,
    pub max_samples: u64,
    pub segment: u64,
    pub max_bytes: u64,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    Collecting,
    Finished,
    Poisoned,
}
#[derive(Clone, Copy, Default, Debug)]
pub struct WindowClock64 {
    pub first_step: u64,
    pub last_step: u64,
    pub samples: u64,
}
#[derive(Clone, Copy, Debug)]
pub struct WindowComparison64 {
    pub relative_e_l2: f64,
    pub relative_h_l2: f64,
    pub absolute_e_l2: f64,
    pub absolute_h_l2: f64,
    pub current: WindowClock64,
    pub previous: WindowClock64,
}
pub struct SurfaceCapture64 {
    plan: SurfaceCapturePlan64,
    limits: [[u64; 2]; 3],
    axes: [Vec<f64>; 3],
    source_text: String,
    source_position: [f64; 3],
    source_moment: [C; 3],
    frequency: f64,
    dt: f64,
    run_id: u64,
    source_id: u64,
    fit: FieldStorage64,
    previous: FieldStorage64,
    gram: [[[f64; 3]; 3]; 2],
    clock: WindowClock64,
    previous_clock: Option<WindowClock64>,
    last_step: Option<u64>,
    state: State,
    max_samples: u64,
    allocated: u64,
}
fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::Overflow)
}
pub(crate) fn inverse(mut a: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3], Error> {
    let scale = a.iter().flatten().fold(0f64, |x, &y| x.max(y.abs()));
    if !scale.is_finite() || scale == 0. {
        return Err(Error::InvalidClock);
    }
    let mut b = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    for k in 0..3 {
        let p = (k..3)
            .max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))
            .unwrap();
        if a[p][k].abs() < 1e-12 * scale {
            return Err(Error::DecompositionDidNotConverge);
        }
        a.swap(k, p);
        b.swap(k, p);
        let pivot = a[k][k];
        for j in 0..3 {
            a[k][j] /= pivot;
            b[k][j] /= pivot;
        }
        for i in 0..3 {
            if i != k {
                let m = a[i][k];
                for j in 0..3 {
                    a[i][j] -= m * a[k][j];
                    b[i][j] -= m * b[k][j];
                }
            }
        }
    }
    if b.iter().flatten().any(|x| !x.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(b)
}
impl SurfaceCapture64 {
    /// Source must already be initialized on this exact run. The enclosing surface
    /// and all normal-adjacent traces must be vacuum, inside its total-field region.
    pub fn new(
        run: &DielectricYee64<'_>,
        source: &DipoleTfsf64<'_>,
        limits: [[u64; 2]; 3],
        budget: CaptureBudget64,
    ) -> Result<Self, Error> {
        if !source.matches_run(run)
            || !(6..=1_000_000).contains(&budget.max_samples)
            || budget.segment == 0
        {
            return Err(Error::InvalidClock);
        }
        let input = run.sampler().axes();
        let grid = run.sampler().layout();
        let plan = SurfaceCapturePlan64::new(grid, limits)?;
        if plan.traces() > budget.max_traces {
            return Err(Error::Shape);
        }
        let bounds = core::array::from_fn(|a| {
            [
                input[a][limits[a][0] as usize],
                input[a][limits[a][1] as usize],
            ]
        });
        let dx = input[0][1] - input[0][0];
        let sb = source.bounds();
        if !run.sampler().supports_inside(bounds, 2. * dx)
            || (0..3)
                .any(|a| bounds[a][0] < sb[a][0] + 2. * dx || bounds[a][1] > sb[a][1] - 2. * dx)
        {
            return Err(Error::InvalidGrid);
        }
        let three = plan.traces().checked_mul(3).ok_or(Error::Overflow)?;
        let two = plan.traces().checked_mul(2).ok_or(Error::Overflow)?;
        let fit_bytes = FieldStorage64::required_bytes(three, budget.segment)?;
        let prev_bytes = FieldStorage64::required_bytes(two, budget.segment)?;
        let text = source.dipole().provenance();
        let mut estimated = core::mem::size_of::<Self>() as u64;
        for a in input {
            estimated = add(
                estimated,
                (a.len() as u64).checked_mul(8).ok_or(Error::Overflow)?,
            )?;
        }
        estimated = add(estimated, text.len() as u64)?;
        if add(add(estimated, fit_bytes)?, prev_bytes)? > budget.max_bytes {
            return Err(Error::Shape);
        }
        let mut axes: [Vec<f64>; 3] = core::array::from_fn(|_| Vec::new());
        let mut actual = core::mem::size_of::<Self>() as u64;
        for a in 0..3 {
            axes[a]
                .try_reserve_exact(input[a].len())
                .map_err(|_| Error::Shape)?;
            actual = add(
                actual,
                (axes[a].capacity() as u64)
                    .checked_mul(8)
                    .ok_or(Error::Overflow)?,
            )?;
            axes[a].extend_from_slice(&input[a]);
        }
        let mut source_text = String::new();
        source_text
            .try_reserve_exact(text.len())
            .map_err(|_| Error::Shape)?;
        actual = add(actual, source_text.capacity() as u64)?;
        source_text.push_str(text);
        if add(add(actual, fit_bytes)?, prev_bytes)? > budget.max_bytes {
            return Err(Error::Shape);
        }
        let fit = FieldStorage64::zeroed(
            three,
            budget.segment,
            budget.max_bytes - actual - prev_bytes,
        )?;
        actual = add(actual, fit.allocated_bytes())?;
        let previous = FieldStorage64::zeroed(
            two,
            budget.segment,
            budget.max_bytes.checked_sub(actual).ok_or(Error::Shape)?,
        )?;
        actual = add(actual, previous.allocated_bytes())?;
        Ok(Self {
            plan,
            limits,
            axes,
            source_text,
            source_position: source.dipole().position_m(),
            source_moment: source.dipole().moment_c_m(),
            frequency: source.dipole().frequency_hz(),
            dt: run.dt_s(),
            run_id: run.identity(),
            source_id: source.identity(),
            fit,
            previous,
            gram: [[[0.; 3]; 3]; 2],
            clock: WindowClock64::default(),
            previous_clock: None,
            last_step: None,
            state: State::Collecting,
            max_samples: budget.max_samples,
            allocated: actual,
        })
    }
    pub fn plan(&self) -> &SurfaceCapturePlan64 {
        &self.plan
    }
    /// Owned payload and segment metadata; excludes allocator/runtime and writer workspaces.
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated
    }
    fn validate_run(&self, run: &DielectricYee64<'_>) -> Result<u64, Error> {
        let step = run.transport.completed_steps();
        if self.state == State::Poisoned
            || run.identity() != self.run_id
            || run.dt_s() != self.dt
            || !run.source_is_current(self.source_id)
            || run.source_completion_span() != Some(1)
            || !run.transport.at_full_step()
            || run.sampler().axes() != &self.axes
            || step == 0
            || step >= (1u64 << 52)
        {
            return Err(Error::InvalidClock);
        }
        Ok(step)
    }
    pub fn push(&mut self, run: &DielectricYee64<'_>) -> Result<(), Error> {
        let step = self.validate_run(run)?;
        if self.state != State::Collecting
            || self.clock.samples >= self.max_samples
            || self
                .previous_clock
                .is_some_and(|p| self.clock.samples >= p.samples)
            || self
                .last_step
                .is_some_and(|n| n.checked_add(1) != Some(step))
        {
            return Err(Error::InvalidClock);
        }
        self.accumulate(step, |field, index| {
            let (component, q) = run
                .sampler()
                .layout()
                .decode(field, index)
                .ok_or(Error::InvalidIndex)?;
            let normalization = if field == Field::Electric {
                run.sampler().electric(component, q)?.mass.sqrt()
            } else {
                crate::physical::MU0 * run.sampler().magnetic(component, q)?
            };
            if !normalization.is_finite() || normalization <= 0. {
                return Err(Error::InvalidCoefficient);
            }
            Ok(run.transport.field(field).get(index)? / normalization)
        })
    }
    fn accumulate(
        &mut self,
        step: u64,
        mut read: impl FnMut(Field, u64) -> Result<f64, Error>,
    ) -> Result<(), Error> {
        let omega = 2. * core::f64::consts::PI * self.frequency;
        let phase = [
            omega * step as f64 * self.dt,
            omega * (step as f64 - 0.5) * self.dt,
        ];
        let x = phase.map(|p| [1., p.cos(), p.sin()]);
        if x.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        self.state = State::Poisoned;
        for (b, block) in self.plan.blocks().iter().enumerate() {
            let slot = usize::from(block.field == Field::Magnetic);
            for local in 0..block.bounds.count()? {
                let value = read(block.field, self.plan.global_index(b, local)?)?;
                if !value.is_finite() {
                    return Err(Error::NonFinite);
                }
                let trace = block.offset + local;
                for (j, &basis) in x[slot].iter().enumerate() {
                    let i = 3 * trace + j as u64;
                    self.fit.set(i, self.fit.get(i)? + value * basis)?;
                }
            }
        }
        for (slot, xx) in x.iter().enumerate() {
            for i in 0..3 {
                for j in 0..3 {
                    self.gram[slot][i][j] += xx[i] * xx[j];
                }
            }
        }
        if self.clock.samples == 0 {
            self.clock.first_step = step;
        }
        self.clock.last_step = step;
        self.clock.samples += 1;
        self.last_step = Some(step);
        self.state = State::Collecting;
        Ok(())
    }
    pub fn finish_window(&mut self, run: &DielectricYee64<'_>) -> Result<(), Error> {
        let step = self.validate_run(run)?;
        if self.state != State::Collecting
            || self.last_step != Some(step)
            || self.clock.samples < 6
            || self
                .previous_clock
                .is_some_and(|p| p.samples != self.clock.samples)
        {
            return Err(Error::InvalidClock);
        }
        let inv = [inverse(self.gram[0])?, inverse(self.gram[1])?];
        self.state = State::Poisoned;
        for block in self.plan.blocks() {
            let slot = usize::from(block.field == Field::Magnetic);
            for local in 0..block.bounds.count()? {
                let i = 3 * (block.offset + local);
                let rhs = [self.fit.get(i)?, self.fit.get(i + 1)?, self.fit.get(i + 2)?];
                let c: [f64; 3] =
                    core::array::from_fn(|j| (0..3).map(|k| inv[slot][j][k] * rhs[k]).sum());
                for (j, &v) in c.iter().enumerate() {
                    self.fit.set(i + j as u64, if j == 2 { -v } else { v })?;
                }
            }
        }
        self.state = State::Finished;
        Ok(())
    }
    /// Rolling two-window storage: save current complex phasors, then clear sums.
    /// Persist the completed window first when its DC values are needed later.
    pub fn begin_next_window(&mut self, run: &DielectricYee64<'_>) -> Result<(), Error> {
        let step = self.validate_run(run)?;
        if self.state != State::Finished || self.last_step != Some(step) {
            return Err(Error::InvalidClock);
        }
        self.state = State::Poisoned;
        for t in 0..self.plan.traces() {
            self.previous.set(2 * t, self.fit.get(3 * t + 1)?)?;
            self.previous.set(2 * t + 1, self.fit.get(3 * t + 2)?)?;
            for j in 0..3 {
                self.fit.set(3 * t + j, 0.)?;
            }
        }
        self.previous_clock = Some(self.clock);
        self.clock = WindowClock64::default();
        self.gram = [[[0.; 3]; 3]; 2];
        self.state = State::Collecting;
        Ok(())
    }
    pub fn trace(&self, trace: u64) -> Result<(f64, C), Error> {
        if self.state != State::Finished || trace >= self.plan.traces() {
            return Err(Error::InvalidClock);
        }
        Ok((
            self.fit.get(3 * trace)?,
            C::new(self.fit.get(3 * trace + 1)?, self.fit.get(3 * trace + 2)?),
        ))
    }
    pub fn comparison(&self, floor: [f64; 2]) -> Result<WindowComparison64, Error> {
        if self.state != State::Finished || floor.iter().any(|x| !x.is_finite() || *x <= 0.) {
            return Err(Error::InvalidClock);
        }
        let previous = self.previous_clock.ok_or(Error::InvalidClock)?;
        let mut error = [0.0_f64; 2];
        let mut norm = [0.0_f64; 2];
        for b in self.plan.blocks() {
            let slot = usize::from(b.field == Field::Magnetic);
            for j in 0..b.bounds.count()? {
                let t = b.offset + j;
                let (_, z) = self.trace(t)?;
                let old = C::new(self.previous.get(2 * t)?, self.previous.get(2 * t + 1)?);
                error[slot] = error[slot].hypot(z.re - old.re).hypot(z.im - old.im);
                norm[slot] = norm[slot].hypot(z.re).hypot(z.im);
            }
        }
        if error.iter().chain(&norm).any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        let relative = core::array::from_fn::<_, 2, _>(|i| error[i] / norm[i].max(floor[i]));
        if relative.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(WindowComparison64 {
            relative_e_l2: relative[0],
            relative_h_l2: relative[1],
            absolute_e_l2: error[0],
            absolute_h_l2: error[1],
            current: self.clock,
            previous,
        })
    }
    pub fn manifest(&self) -> Result<Value, Error> {
        if self.state != State::Finished {
            return Err(Error::InvalidClock);
        }
        let blocks=self.plan.blocks().iter().map(|b|json!({"field":if b.field==Field::Electric{"E"}else{"H"},"component":b.component,"start":b.bounds.start,"end_exclusive":b.bounds.end,"trace_offset":b.offset})).collect::<Vec<_>>();
        Ok(
            json!({"schema":"metaclaw.harp.raw-surface-harmonics/1","runtime_identity_scope":"process-local binding only; not persistent authenticity","geometry_definition_included":false,"external_run_manifest_required":true,"run_identity":self.run_id,"source_identity":self.source_id,"source_model":"ideal vacuum Hertzian electric dipole","source_position_m":self.source_position,"source_moment_c_m":self.source_moment.map(|z|[z.re,z.im]),"source_provenance":self.source_text,"frequency_hz":self.frequency,"dt_s":self.dt,"phasor_convention":"exp(+i omega t)","values":"raw total E/H at native staggered locations in peak SI units; no incident subtraction","electric_units":"V/m","magnetic_units":"A/m","unit_conversion":"native energy field divided by exact local sqrt(epsilon*volume) or sqrt(mu*volume) on vacuum capture traces","electric_clock":"step*dt","magnetic_clock":"(step-0.5)*dt","fit":"DC + a*cos(omega*t) + b*sin(omega*t); phasor=a-i*b","first_step":self.clock.first_step,"last_step":self.clock.last_step,"samples":self.clock.samples,"limits":self.limits,"axes_m":self.axes,"trace_count":self.plan.traces(),"blocks":blocks,"ordering":"block order then x outer,y middle,z inner; intentional face-local duplicates","native_positions":"E half-cell on component axis and nodes on other axes; H nodes on component axis and half-cells on other axes","charged_allocation_bytes":self.allocated,"charged_allocation_scope":"owned segment capacity payload and metadata, axes/source text, inline executor; not allocator or process RSS","electric_first_time_s":self.clock.first_step as f64*self.dt,"electric_last_time_s":self.clock.last_step as f64*self.dt,"magnetic_first_time_s":(self.clock.first_step as f64-0.5)*self.dt,"magnetic_last_time_s":(self.clock.last_step as f64-0.5)*self.dt,"os_rss_limit_enforced":false,"physical_qualification_passed":false}),
        )
    }
    /// Stream current DC/re/im f64 triples, little endian. Header SCAP64V1,
    /// u64 JSON byte length, JSON manifest, triples, then ENDCPV1!. Caller owns
    /// atomic file creation/flush. Failure may leave a partial stream, never success.
    pub fn write_window(
        &self,
        mut writer: impl std::io::Write,
        max_bytes: u64,
        max_metadata_bytes: u64,
        run_manifest_reference: &str,
    ) -> std::io::Result<u64> {
        if run_manifest_reference.is_empty() || run_manifest_reference.len() > 4096 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "bounded external run manifest reference required",
            ));
        }
        let invalid = |e| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{e:?}"));
        let worst = self
            .axes
            .iter()
            .try_fold(32768u64, |n, a| {
                add(n, (a.len() as u64).checked_mul(128).ok_or(Error::Overflow)?)
            })
            .and_then(|n| {
                add(
                    n,
                    (self.source_text.len() as u64)
                        .checked_mul(6)
                        .ok_or(Error::Overflow)?,
                )
            })
            .map_err(invalid)?;
        if worst > max_metadata_bytes {
            return Err(invalid(Error::Shape));
        }
        let mut manifest = self.manifest().map_err(invalid)?;
        manifest["external_run_manifest_reference"] = json!(run_manifest_reference);
        manifest["external_reference_validation"] =
            json!("caller supplied; not authenticated by this stream");
        let metadata = serde_json::to_vec(&manifest)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let bytes = add(
            add(metadata.len() as u64, 24).map_err(invalid)?,
            self.plan
                .traces()
                .checked_mul(24)
                .ok_or_else(|| invalid(Error::Overflow))?,
        )
        .map_err(invalid)?;
        if metadata.len() as u64 > max_metadata_bytes || bytes > max_bytes {
            return Err(invalid(Error::Shape));
        }
        writer.write_all(b"SCAP64V1")?;
        writer.write_all(&(metadata.len() as u64).to_le_bytes())?;
        writer.write_all(&metadata)?;
        for t in 0..self.plan.traces() {
            let (dc, z) = self.trace(t).map_err(invalid)?;
            for v in [dc, z.re, z.im] {
                writer.write_all(&v.to_le_bytes())?;
            }
        }
        writer.write_all(b"ENDCPV1!")?;
        Ok(bytes)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        incident_field::{Dipole, ReciprocalElectricTarget},
        physical::{CpmlSettings, boundary64::exterior_cpml, sampler64::PhysicalSampler64},
        source_transport64::SourceBudget64,
        target_stream64::TargetStream64,
    };
    fn fixture(test: impl FnOnce(&mut DielectricYee64<'_>, &mut DipoleTfsf64<'_>)) {
        fixture_steps(200,test);
    }
    fn fixture_steps(max_steps:u64,test: impl FnOnce(&mut DielectricYee64<'_>, &mut DipoleTfsf64<'_>)) {
        let axes: [Vec<f64>; 3] =
            core::array::from_fn(|_| (0..=24).map(|i| i as f64 * 0.00025).collect());
        let dt = 0.25e-12;
        let cpml = exterior_cpml(
            &axes,
            dt,
            [[2; 2]; 3],
            CpmlSettings {
                reflection: 1e-8,
                kappa: 3.,
                alpha_rate: 0.,
                grading_order: 3.,
            },
        )
        .unwrap();
        let sampler = PhysicalSampler64::new(&axes, &[], &[], &[], false).unwrap();
        let dipole = Dipole::from_power(
            [0.0025, 0.0025, -5.],
            60e9,
            1.,
            [C::new(1., 0.), C::new(0., 0.), C::new(0., 0.)],
            "bounded raw-capture verification source",
        )
        .unwrap();
        let mut source = DipoleTfsf64::prepare(
            &axes,
            &sampler,
            &cpml,
            dt,
            dipole,
            [[axes[0][5], axes[0][19]]; 3],
            SourceBudget64 {
                max_candidates: 1_000_000,
                max_bytes: 10_000_000,
                max_steps,
            },
        )
        .unwrap();
        let mut run = DielectricYee64::new(
            sampler,
            &axes,
            &cpml,
            dt,
            [7, 6, 8],
            127,
            10_000_000,
            1_000_000,
        )
        .unwrap();
        source.initialize(&mut run).unwrap();
        test(&mut run, &mut source);
    }
    fn budget() -> CaptureBudget64 {
        CaptureBudget64 {
            max_traces: 10000,
            max_samples: 128,
            segment: 31,
            max_bytes: 1_000_000,
        }
    }
    #[test]
    fn known_dc_and_staggered_phasors_two_windows_and_stream() {
        fixture(|run, source| {
            let mut cap = SurfaceCapture64::new(run, source, [[8, 16]; 3], budget()).unwrap();
            // Independent analytic fixture exercises the fit without certifying synthetic
            // production fields. This private test-only accumulator is not a public API.
            for step in 1..=64 {
                cap.accumulate(step, |field, index| {
                    let phase = 2.
                        * core::f64::consts::PI
                        * 60e9
                        * (step as f64 - if field == Field::Magnetic { 0.5 } else { 0. })
                        * run.dt_s();
                    let z = C::new(0.1 + index as f64 * 1e-6, -0.3);
                    Ok(0.7 + (z * C::from_polar(1., phase)).re)
                })
                .unwrap();
                source.advance(run).unwrap();
            }
            cap.finish_window(run).unwrap();
            for (b, block) in cap.plan.blocks().iter().enumerate() {
                for local in 0..block.bounds.count().unwrap() {
                    let index = cap.plan.global_index(b, local).unwrap();
                    let (dc, z) = cap.trace(block.offset + local).unwrap();
                    assert!((dc - 0.7).abs() < 1e-12);
                    assert!((z - C::new(0.1 + index as f64 * 1e-6, -0.3)).norm() < 1e-12);
                }
            }
            let mut output = Vec::new();
            assert!(
                cap.write_window(&mut output, 1, 1_000_000, "fixture://vacuum")
                    .is_err()
            );
            assert!(output.is_empty());
            let bytes = cap
                .write_window(&mut output, 1_000_000, 1_000_000, "fixture://vacuum")
                .unwrap();
            assert_eq!(bytes, output.len() as u64);
            assert_eq!(&output[..8], b"SCAP64V1");
            assert_eq!(&output[output.len() - 8..], b"ENDCPV1!");
            let length = u64::from_le_bytes(output[8..16].try_into().unwrap()) as usize;
            let m: Value = serde_json::from_slice(&output[16..16 + length]).unwrap();
            assert_eq!(m["samples"], 64);
            assert_eq!(m["physical_qualification_passed"], false);
            cap.begin_next_window(run).unwrap();
            for step in 65..=128 {
                cap.accumulate(step, |field, index| {
                    let phase = 2.
                        * core::f64::consts::PI
                        * 60e9
                        * (step as f64 - if field == Field::Magnetic { 0.5 } else { 0. })
                        * run.dt_s();
                    Ok(0.7
                        + (C::new(0.1 + index as f64 * 1e-6, -0.3) * C::from_polar(1., phase)).re)
                })
                .unwrap();
                source.advance(run).unwrap();
            }
            cap.finish_window(run).unwrap();
            let q = cap.comparison([1e-20; 2]).unwrap();
            assert!(q.relative_e_l2 < 1e-12 && q.relative_h_l2 < 1e-12);
        });
    }
    #[test]
    fn actual_native_capture_matches_streamed_target_without_incident_subtraction() {
        fixture(|run, source| {
            let mut cap = SurfaceCapture64::new(run, source, [[8, 16]; 3], budget()).unwrap();
            let axes = cap.axes.clone();
            let bounds = core::array::from_fn(|a| [axes[a][8], axes[a][16]]);
            let target = [0.0025, 0.0025, 3000.];
            let mut target_stream =
                TargetStream64::new(&axes, run, source, bounds, target, 0, 10000, 128).unwrap();
            let mut direct_history = Vec::new();
            let first = cap.plan.global_index(0, 0).unwrap();
            for _ in 0..64 {
                source.advance(run).unwrap();
                let (c, q) = run
                    .sampler()
                    .layout()
                    .decode(Field::Electric, first)
                    .unwrap();
                direct_history.push(
                    run.transport.field(Field::Electric).get(first).unwrap()
                        / run.sampler().electric(c, q).unwrap().mass.sqrt(),
                );
                cap.push(run).unwrap();
                target_stream.push(run).unwrap();
            }
            cap.finish_window(run).unwrap();
            // Independent rectangular QR fit to the actual scalar time history.
            let design = nalgebra::DMatrix::from_fn(64, 3, |i, j| {
                let p = 2. * core::f64::consts::PI * 60e9 * (i + 1) as f64 * run.dt_s();
                [1., p.cos(), p.sin()][j]
            });
            let y = nalgebra::DVector::from_vec(direct_history);
            let svd = design.svd(true, true);
            let fit = svd.solve(&y, 1e-14).unwrap();
            let (dc, z) = cap.trace(0).unwrap();
            assert!((dc - fit[0]).abs() < 1e-12);
            assert!((z - C::new(fit[1], -fit[2])).norm() < 1e-12);
            let grid = run.sampler().layout();
            let mut traces = std::collections::HashMap::new();
            for (b, block) in cap.plan.blocks().iter().enumerate() {
                for local in 0..block.bounds.count().unwrap() {
                    let key = (
                        usize::from(block.field == Field::Magnetic),
                        cap.plan.global_index(b, local).unwrap(),
                    );
                    let z = cap.trace(block.offset + local).unwrap().1;
                    if let Some(old) = traces.insert(key, z) {
                        assert_eq!(old, z);
                    }
                }
            }
            let kernel = ReciprocalElectricTarget::new(60e9, target, 0).unwrap();
            let mut projected = C::new(0., 0.);
            for normal in 0..3 {
                let a = (normal + 1) % 3;
                let b = (normal + 2) % 3;
                for side in [8, 16] {
                    for i in 8..16 {
                        for j in 8..16 {
                            let mut q = [0usize; 3];
                            q[normal] = side;
                            q[a] = i;
                            q[b] = j;
                            let mut point =
                                core::array::from_fn(|k| (axes[k][q[k]] + axes[k][q[k] + 1]) / 2.);
                            point[normal] = axes[normal][side];
                            let mut n = [0.; 3];
                            n[normal] = if side == 8 { -1. } else { 1. };
                            let weights = kernel.weights(point, n, 0.00025f64.powi(2)).unwrap();
                            for field in [Field::Electric, Field::Magnetic] {
                                let slot = usize::from(field == Field::Magnetic);
                                for c in 0..3 {
                                    if c == normal {
                                        continue;
                                    }
                                    let mut value = C::new(0., 0.);
                                    let other = if c == a { b } else { a };
                                    let count = if field == Field::Electric { 2 } else { 4 };
                                    for bits in 0..count {
                                        let mut index = q.map(|x| x as u64);
                                        if field == Field::Electric {
                                            index[other] += (bits & 1) as u64;
                                        } else {
                                            index[c] += (bits & 1) as u64;
                                            index[normal] =
                                                side as u64 - 1 + ((bits >> 1) & 1) as u64;
                                        }
                                        let id = grid.index(field, c, index).unwrap();
                                        value += traces[&(slot, id)] / count as f64;
                                    }
                                    projected += weights[slot * 3 + c].conj() * value;
                                }
                            }
                        }
                    }
                }
            }
            let expected = target_stream.reading().unwrap().raw_enclosed_e;
            assert!(
                (projected - expected).norm() < 1e-10 * expected.norm().max(1e-15),
                "{projected:?} != {expected:?}"
            );
        });
    }
    #[test]
    fn tiny_changed_windows_do_not_underflow_to_false_stability() {
        fixture(|run, source| {
            let mut cap = SurfaceCapture64::new(run, source, [[8, 16]; 3], budget()).unwrap();
            cap.state = State::Finished;
            cap.previous_clock = Some(WindowClock64::default());
            for t in 0..cap.plan.traces() {
                cap.fit.set(3 * t + 1, 1e-200).unwrap();
                cap.previous.set(2 * t, 2e-200).unwrap();
            }
            let result = cap.comparison([1e-300; 2]).unwrap();
            assert!((result.relative_e_l2 - 1.).abs() < 1e-13);
            assert!((result.relative_h_l2 - 1.).abs() < 1e-13);
            assert!(result.absolute_e_l2 > 0. && result.absolute_h_l2 > 0.);
            for t in 0..cap.plan.traces() {
                cap.fit.set(3 * t + 1, 1e-300).unwrap();
                cap.previous.set(2 * t, 1e100).unwrap();
            }
            assert!(cap.comparison([1e-320; 2]).is_err());
        });
    }
    #[test]
    fn refuses_budget_bad_clock_and_mutated_transport() {
        fixture(|run, source| {
            let mut b = budget();
            b.max_bytes = 1;
            assert!(SurfaceCapture64::new(run, source, [[8, 16]; 3], b).is_err());
            let mut cap = SurfaceCapture64::new(run, source, [[8, 16]; 3], budget()).unwrap();
            assert!(cap.push(run).is_err());
            source.advance(run).unwrap();
            cap.push(run).unwrap();
            assert!(cap.push(run).is_err());
            assert!(cap.finish_window(run).is_err());
            run.transport
                .add_after_half_step(Field::Electric, &[(0, 1e-9)])
                .unwrap();
            assert!(cap.push(run).is_err());
            assert!(SurfaceCapture64::new(run, source, [[8, 16]; 3], budget()).is_err());
        });
        assert!(inverse([[1.; 3]; 3]).is_err());
    }
    #[test]
    fn raw_resident_fit_matches_actual_surface_accumulation() {
        use crate::resident_harmonic_contract64::{RawWindowFit, Trace};
        fixture(|run, source| {
            let budget = CaptureBudget64 {
                max_bytes: 16 * 1024 * 1024,
                segment: 97,
                max_traces: 10000,
                max_samples: 32,
            };
            let mut cap = SurfaceCapture64::new(run, source, [[8, 16]; 3], budget).unwrap();
            let mut map = Vec::new();
            for (b, block) in cap.plan.blocks().iter().enumerate() {
                for local in 0..block.bounds.count().unwrap() {
                    let index = cap.plan.global_index(b, local).unwrap();
                    let (c, q) = run.sampler().layout().decode(block.field, index).unwrap();
                    let divisor = if block.field == Field::Electric {
                        run.sampler().electric(c, q).unwrap().mass.sqrt()
                    } else {
                        crate::physical::MU0 * run.sampler().magnetic(c, q).unwrap()
                    };
                    map.push(Trace {
                        field: block.field,
                        index: index as usize,
                        divisor,
                    });
                }
            }
            let e: Vec<f64> = (0..run.transport.field(Field::Electric).len())
                .map(|i| ((i % 17) as f64 - 8.) * 1e-10)
                .collect();
            let h: Vec<f64> = (0..run.transport.field(Field::Magnetic).len())
                .map(|i| ((i % 19) as f64 - 9.) * 1e-10)
                .collect();
            let mut raw = RawWindowFit::new(
                &map,
                [e.len(), h.len()],
                1,
                16,
                cap.frequency,
                cap.dt,
                16 * 1024 * 1024,
            )
            .unwrap();
            for step in 1..=16 {
                cap.accumulate(step, |field, index| {
                    let t = map
                        .iter()
                        .find(|t| t.field == field && t.index == index as usize)
                        .unwrap();
                    Ok(if field == Field::Electric {
                        e[index as usize]
                    } else {
                        h[index as usize]
                    } / t.divisor)
                })
                .unwrap();
                raw.push(step, &e, &h).unwrap();
            }
            raw.finish().unwrap();
            let inv = [inverse(cap.gram[0]).unwrap(), inverse(cap.gram[1]).unwrap()];
            for (i, t) in map.iter().enumerate() {
                let rhs =
                    core::array::from_fn::<_, 3, _>(|j| cap.fit.get((3 * i + j) as u64).unwrap());
                let c: [f64; 3] = core::array::from_fn(|j| {
                    (0..3)
                        .map(|k| inv[usize::from(t.field == Field::Magnetic)][j][k] * rhs[k])
                        .sum()
                });
                assert_eq!(
                    raw.values(0).unwrap()[i].map(f64::to_bits),
                    [c[0], c[1], -c[2]].map(f64::to_bits)
                );
            }
        });
    }

    #[cfg(feature = "canonical-cuda")]
    #[test]
    fn observation_plan_derived_binding_and_late_fit_refusals() {
        use crate::resident_observation64::ObservationPlan64;
        fixture(|run, source| {
            let token = run.state_token();
            assert!(ObservationPlan64::new(run, source, [[8, 16]; 3], 1).is_err());
            let plan = ObservationPlan64::new(run, source, [[8, 16]; 3], 32 * 1024 * 1024).unwrap();
            assert_eq!(plan.traces().len(), 83_880);
            assert!(plan.conditions().iter().all(|c| *c <= 20_000.));
            assert!(plan.owned_bytes() < plan.simultaneous_observation_bound());
            plan.validate_binding(run, source).unwrap();
            let e = run.transport.field(Field::Electric);
            let h = run.transport.field(Field::Magnetic);
            let before_e: Vec<_> = (0..e.len()).map(|i| e.get(i).unwrap().to_bits()).collect();
            let before_h: Vec<_> = (0..h.len()).map(|i| h.get(i).unwrap().to_bits()).collect();
            let histories: [Vec<u64>; 2] = core::array::from_fn(|slot| {
                let f = if slot == 0 {
                    Field::Electric
                } else {
                    Field::Magnetic
                };
                (0..2 * run.sampler().layout().count(f))
                    .map(|i| run.history(f).get(i).unwrap().to_bits())
                    .collect()
            });
            let mut sums = vec![[0.; 3]; plan.traces().len()];
            sums.last_mut().unwrap()[2] = f64::NAN;
            assert!(plan.finish_raw(sums).is_err());
            assert!(
                plan.finish_raw(vec![[f64::MAX; 3]; plan.traces().len()])
                    .is_err()
            );
            assert!(
                plan.finish_raw(vec![[0.; 3]; plan.traces().len() - 1])
                    .is_err()
            );
            assert_eq!(token, run.state_token());
            for (i, bits) in before_e.into_iter().enumerate() {
                assert_eq!(bits, e.get(i as u64).unwrap().to_bits());
            }
            for (i, bits) in before_h.into_iter().enumerate() {
                assert_eq!(bits, h.get(i as u64).unwrap().to_bits());
            }
            for (slot, values) in histories.iter().enumerate() {
                let f = if slot == 0 {
                    Field::Electric
                } else {
                    Field::Magnetic
                };
                for (i, bits) in values.iter().enumerate() {
                    assert_eq!(*bits, run.history(f).get(i as u64).unwrap().to_bits());
                }
            }
            source.advance(run).unwrap();
            assert!(plan.validate_binding(run, source).is_err());
        });
    }

    #[cfg(feature = "resident-observation")]
    #[test]
    fn observation_host_faults_never_publish_endpoint_or_fit() {
        use crate::resident_warmup64::{OBSERVATION_HOST_FAILURE, ResidentBudget64};
        for fault in 1..=3 {
            fixture(|run, source| {
                let before: [Vec<u64>; 4] = core::array::from_fn(|slot| {
                    let f = if slot % 2 == 0 {
                        Field::Electric
                    } else {
                        Field::Magnetic
                    };
                    let n = run.sampler().layout().count(f) * if slot < 2 { 1 } else { 2 };
                    (0..n)
                        .map(|i| {
                            if slot < 2 {
                                run.transport.field(f).get(i)
                            } else {
                                run.history(f).get(i)
                            }
                            .unwrap()
                            .to_bits()
                        })
                        .collect()
                });
                let step = run.transport.completed_steps();
                struct Reset;
                impl Drop for Reset {
                    fn drop(&mut self) {
                        OBSERVATION_HOST_FAILURE.with(|v| v.set(0));
                    }
                }
                let _reset = Reset;
                OBSERVATION_HOST_FAILURE.with(|v| v.set(fault));
                let error = source
                    .advance_resident_observation(
                        run,
                        [[8, 16]; 3],
                        ResidentBudget64 {
                            total_bytes: 256 * 1024 * 1024,
                            packet_bytes: 64 * 1024 * 1024,
                            external_bytes: 8 * 1024 * 1024,
                        },
                        0,
                        metaclaw_cuda_driver::fixed_image::CanonicalArchitecture::Sm89,
                    )
                    .unwrap_err();
                assert!(error.operation.unwrap().contains("host-only"));
                assert!(!error.receipt.unwrap().explicit_close_ok);
                assert!(run.transport.is_poisoned());
                assert_eq!(step, run.transport.completed_steps());
                for (slot, values) in before.iter().enumerate() {
                    let f = if slot % 2 == 0 {
                        Field::Electric
                    } else {
                        Field::Magnetic
                    };
                    for (i, bits) in values.iter().enumerate() {
                        let value = if slot < 2 {
                            run.transport.field(f).get(i as u64)
                        } else {
                            run.history(f).get(i as u64)
                        }
                        .unwrap();
                        assert_eq!(*bits, value.to_bits());
                    }
                }
                assert!(source.advance(run).is_err());
            });
        }
    }

    #[cfg(feature = "resident-observation")]
    #[test]
    fn observation_complete_host_preflight_no_device() {
        use crate::resident_warmup64::{FAIL_BEFORE_DEVICE, ResidentBudget64};
        fixture(|run, source| {
            struct Reset;
            impl Drop for Reset {
                fn drop(&mut self) {
                    FAIL_BEFORE_DEVICE.with(|v| v.set(false));
                }
            }
            let _reset = Reset;
            FAIL_BEFORE_DEVICE.with(|v| v.set(true));
            let error = source
                .advance_resident_observation(
                    run,
                    [[8, 16]; 3],
                    ResidentBudget64 {
                        total_bytes: 256 * 1024 * 1024,
                        packet_bytes: 64 * 1024 * 1024,
                        external_bytes: 76_207_392,
                    },
                    0,
                    metaclaw_cuda_driver::fixed_image::CanonicalArchitecture::Sm89,
                )
                .unwrap_err();
            assert!(
                error
                    .operation
                    .as_deref()
                    .unwrap_or("")
                    .contains("complete host preparation"),
                "{error:?}"
            );
            let receipt = error.receipt.unwrap();
            assert!(receipt.backend_actual_bound_bytes <= receipt.backend_bound_bytes);
            assert!(receipt.admitted_peak_bytes <= 256 * 1024 * 1024);
            assert!(receipt.device_payload_bytes <= 128 * 1024 * 1024);
            assert!(!receipt.explicit_close_ok);
            assert_eq!(receipt.launches, 0);
            println!("OBSERVATION_HOST_PREFLIGHT {}", receipt.to_json());
        });
    }
    #[cfg(feature = "resident-observation")]
    #[test]
    fn observation_host_atomic_success_matches_independent_cpu_window() {
        use crate::{
            resident_harmonic_contract64::RawWindowFit,
            resident_observation64::ObservationPlan64,
            resident_warmup64::{OBSERVATION_HOST_FAILURE, ResidentBudget64},
        };
        fixture(|run, source| {
            fixture(|reference, ref_source| {
                let plan =
                    ObservationPlan64::new(reference, ref_source, [[8, 16]; 3], 24 * 1024 * 1024)
                        .unwrap();
                let dofs = [
                    reference.sampler().layout().count(Field::Electric) as usize,
                    reference.sampler().layout().count(Field::Magnetic) as usize,
                ];
                let mut expected = RawWindowFit::new(
                    plan.traces(),
                    dofs,
                    1,
                    8,
                    ref_source.dipole().frequency_hz(),
                    reference.dt_s(),
                    16 * 1024 * 1024,
                )
                .unwrap();
                for step in 1..=8 {
                    ref_source.advance(reference).unwrap();
                    let e: Vec<_> = (0..dofs[0])
                        .map(|i| {
                            reference
                                .transport
                                .field(Field::Electric)
                                .get(i as u64)
                                .unwrap()
                        })
                        .collect();
                    let h: Vec<_> = (0..dofs[1])
                        .map(|i| {
                            reference
                                .transport
                                .field(Field::Magnetic)
                                .get(i as u64)
                                .unwrap()
                        })
                        .collect();
                    expected.push(step, &e, &h).unwrap();
                }
                expected.finish().unwrap();
                struct Reset;
                impl Drop for Reset {
                    fn drop(&mut self) {
                        OBSERVATION_HOST_FAILURE.with(|v| v.set(0));
                    }
                }
                let _reset = Reset;
                OBSERVATION_HOST_FAILURE.with(|v| v.set(4));
                let result = source
                    .advance_resident_observation(
                        run,
                        [[8, 16]; 3],
                        ResidentBudget64 {
                            total_bytes: 256 * 1024 * 1024,
                            packet_bytes: 64 * 1024 * 1024,
                            external_bytes: 32 * 1024 * 1024,
                        },
                        0,
                        metaclaw_cuda_driver::fixed_image::CanonicalArchitecture::Sm89,
                    )
                    .unwrap();
                assert_eq!(result.samples, 8);
                assert_eq!(result.first_step, 1);
                assert_eq!(result.last_step, 8);
                assert_eq!(result.metadata.dt_s.to_bits(), run.dt_s().to_bits());
                assert!(result.trajectory.image.is_none());
                assert_eq!(result.trajectory.launches, 0);
                for (a, b) in result.fitted.iter().zip(expected.values(0).unwrap()) {
                    assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
                }
                for f in [Field::Electric, Field::Magnetic] {
                    for i in 0..run.sampler().layout().count(f) {
                        assert_eq!(
                            run.transport.field(f).get(i).unwrap().to_bits(),
                            reference.transport.field(f).get(i).unwrap().to_bits()
                        );
                    }
                    for i in 0..2 * run.sampler().layout().count(f) {
                        assert_eq!(
                            run.history(f).get(i).unwrap().to_bits(),
                            reference.history(f).get(i).unwrap().to_bits()
                        );
                    }
                }
                let mut cap = SurfaceCapture64::new(
                    run,
                    source,
                    [[8, 16]; 3],
                    CaptureBudget64 {
                        max_traces: 10000,
                        max_samples: 32,
                        segment: 97,
                        max_bytes: 16 * 1024 * 1024,
                    },
                )
                .unwrap();
                assert!(cap.push(run).is_err());
                source.advance(run).unwrap();
                cap.push(run).unwrap();
            })
        });
    }

    #[cfg(feature="resident-observation")]
    #[test]
    fn persistent_run_derived_24_map_two_full_windows_host_only(){
        use crate::{persistent_window64::PersistentWindow64,resident_observation64::ObservationPlan64};
        fixture(|run,source|{
            let token=run.state_token();
            let plan=ObservationPlan64::new(run,source,[[8,16];3],24*1024*1024).unwrap();
            let metadata=plan.metadata();
            let mut fit=PersistentWindow64::new(&plan,64*1024*1024).unwrap();
            let e=vec![2.;metadata.full_electric_count as usize];
            let h=vec![3.;metadata.full_magnetic_count as usize];
            // Synthetic DC exercises the actual full-volume/surface map only.
            // No evolution, source clock update, endpoint promotion or GPU occurs.
            for b in 0..64 {fit.begin_batch(source.identity(),b).unwrap();for k in 0..8{fit.push(plan.first_step()+(8*b+k)as u64,&e,&h).unwrap();}fit.end_batch(b).unwrap();}
            let result=fit.finish().unwrap();
            assert_eq!(result.fitted.len(),2*plan.traces().len());
            for w in 0..2{for(t,v)in plan.traces().iter().zip(&result.fitted[w*plan.traces().len()..(w+1)*plan.traces().len()]){
                let want=if t.field==Field::Electric{2.}else{3.}/t.divisor;
                assert!((v[0]-want).abs()<=1e-12*want.abs());
                assert!(v[1].abs()<=1e-12*want.abs()&&v[2].abs()<=1e-12*want.abs());
            }}
            assert_eq!(run.state_token(),token);assert!(source.matches_run(run));
        });
    }


    #[cfg(feature="resident-persistent")]
    #[test]
    fn persistent_host_failure_poison_preserves_original_and_old_span_gate(){
        use crate::{persistent_resident64::HOST_CONTROL,resident_warmup64::ResidentBudget64};
        fixture_steps(600,|run,source|{
            let before=run.state_token();let first=run.transport.field(Field::Electric).get(0).unwrap();
            assert!(run.admit_resident_commit(9).is_err());
            struct Reset;impl Drop for Reset{fn drop(&mut self){HOST_CONTROL.with(|v|v.set(0));}}let _reset=Reset;
            HOST_CONTROL.with(|v|v.set(1));
            assert!(source.advance_resident_persistent(run,[[8,16];3],ResidentBudget64{total_bytes:256*1024*1024,packet_bytes:64*1024*1024,external_bytes:32*1024*1024},0,metaclaw_cuda_driver::fixed_image::CanonicalArchitecture::Sm89).is_err());
            assert_eq!(run.transport.completed_steps(),0);assert_eq!(run.transport.field(Field::Electric).get(0).unwrap().to_bits(),first.to_bits());assert_ne!(run.state_token(),before);assert!(run.transport.is_poisoned());assert!(source.advance(run).is_err());
        });
    }


    #[cfg(feature="resident-persistent")]
    #[test]
    #[ignore="optimized CPU-only 512-step control with checked120s work cap; no GPU"]
    fn persistent_host_512_trajectory_and_two_windows_match_independent_run(){
        use crate::{persistent_resident64::HOST_CONTROL,persistent_window64::PersistentWindow64,resident_observation64::ObservationPlan64,resident_warmup64::ResidentBudget64};
        fixture_steps(600,|run,source|fixture_steps(600,|reference,ref_source|{
            let mut old_capture=SurfaceCapture64::new(run,source,[[8,16];3],budget()).unwrap();
            let plan=ObservationPlan64::new(reference,ref_source,[[8,16];3],24*1024*1024).unwrap();
            let mut oracle=PersistentWindow64::new(&plan,64*1024*1024).unwrap();
            let counts=[reference.sampler().layout().count(Field::Electric)as usize,reference.sampler().layout().count(Field::Magnetic)as usize];
            let mut e=vec![0.;counts[0]];let mut h=vec![0.;counts[1]];let timer=std::time::Instant::now();
            for b in 0..64{assert!(timer.elapsed().as_secs()<120,"bounded host oracle work cap");oracle.begin_batch(ref_source.identity(),b).unwrap();for k in 0..8{ref_source.advance(reference).unwrap();for(i,v)in e.iter_mut().enumerate(){*v=reference.transport.field(Field::Electric).get(i as u64).unwrap();}for(i,v)in h.iter_mut().enumerate(){*v=reference.transport.field(Field::Magnetic).get(i as u64).unwrap();}oracle.push((b*8+k+1)as u64,&e,&h).unwrap();}oracle.end_batch(b).unwrap();}
            let expected=oracle.finish().unwrap();
            struct Reset;impl Drop for Reset{fn drop(&mut self){HOST_CONTROL.with(|v|v.set(0));}}let _reset=Reset;HOST_CONTROL.with(|v|v.set(2));
            let result=source.advance_resident_persistent(run,[[8,16];3],ResidentBudget64{total_bytes:256*1024*1024,packet_bytes:64*1024*1024,external_bytes:32*1024*1024},0,metaclaw_cuda_driver::fixed_image::CanonicalArchitecture::Sm89).unwrap();
            assert_eq!(result.receipt.launches,0);assert!(result.receipt.image.is_none());assert_eq!(run.transport.completed_steps(),512);assert!(source.matches_run(run));assert_eq!(run.source_completion_span(),None);
            assert!(old_capture.push(run).is_err());let mut fresh_capture=SurfaceCapture64::new(run,source,[[8,16];3],budget()).unwrap();assert!(fresh_capture.push(run).is_err());assert!(fresh_capture.begin_next_window(run).is_err());
            for(a,b)in result.fit.fitted.iter().zip(&expected.fitted){assert_eq!(a.map(f64::to_bits),b.map(f64::to_bits));}
            for f in[Field::Electric,Field::Magnetic]{for i in 0..run.sampler().layout().count(f){assert_eq!(run.transport.field(f).get(i).unwrap().to_bits(),reference.transport.field(f).get(i).unwrap().to_bits());}for i in 0..2*run.sampler().layout().count(f){assert_eq!(run.history(f).get(i).unwrap().to_bits(),reference.history(f).get(i).unwrap().to_bits());}}
            source.advance(run).unwrap();ref_source.advance(reference).unwrap();assert_eq!(run.source_completion_span(),Some(1));fresh_capture.push(run).unwrap();
            for f in[Field::Electric,Field::Magnetic]{for i in 0..run.sampler().layout().count(f){assert_eq!(run.transport.field(f).get(i).unwrap().to_bits(),reference.transport.field(f).get(i).unwrap().to_bits());}}

            // Swap/restore cannot resurrect the persistent/ordinary source certificate after a real half-step.
            let grid=run.sampler().layout();let temp=crate::field_storage64::FieldTransport64::zeroed_with_metric_cache(crate::tiled_grid::TilePlan64::new(grid,[7,6,8]).unwrap(),127,10_000_000,1_000_000).unwrap();
            let original=core::mem::replace(&mut run.transport,temp);
            run.transport.initialize(Field::Electric,0,1.).unwrap();
            run.half_step(Field::Magnetic).unwrap();
            run.transport=original;
            assert!(!source.matches_run(run));assert_eq!(run.source_completion_span(),None);assert!(fresh_capture.push(run).is_err());
            println!("persistent host512: {} fit triples; no GPU; {:?}",expected.fitted.len(),timer.elapsed());
        }));
    }


    #[cfg(feature="resident-persistent")]
    #[test]
    #[ignore="optimized CPU-only late-fit transaction; no GPU"]
    fn persistent_host_512_late_fit_never_publishes(){
        use crate::{persistent_resident64::HOST_CONTROL,resident_warmup64::ResidentBudget64};
        fixture_steps(600,|run,source|{
            let snapshot=|r:&DielectricYee64<'_>|{let mut v=Vec::new();for f in[Field::Electric,Field::Magnetic]{for i in 0..r.sampler().layout().count(f){v.push(r.transport.field(f).get(i).unwrap().to_bits());}for i in 0..2*r.sampler().layout().count(f){v.push(r.history(f).get(i).unwrap().to_bits());}}v};
            let before=snapshot(run);struct Reset;impl Drop for Reset{fn drop(&mut self){HOST_CONTROL.with(|v|v.set(0));}}let _reset=Reset;HOST_CONTROL.with(|v|v.set(3));
            let error=source.advance_resident_persistent(run,[[8,16];3],ResidentBudget64{total_bytes:256*1024*1024,packet_bytes:64*1024*1024,external_bytes:32*1024*1024},0,metaclaw_cuda_driver::fixed_image::CanonicalArchitecture::Sm89).err().unwrap();
            assert!(error.operation.as_deref().unwrap().contains("post-close fit"));assert_eq!(error.receipt.unwrap().actual_output_bytes,0);
            assert_eq!(snapshot(run),before);assert_eq!(run.transport.completed_steps(),0);assert!(run.transport.is_poisoned());assert!(source.advance(run).is_err());
            println!("persistent host late-fit preserved {} values, no GPU",before.len());
        });
    }


    #[cfg(feature="resident-persistent")]
    #[test]
    fn persistent_host_import_failures_retain_receipt_and_preserve_all_state(){
        use crate::{persistent_resident64::HOST_CONTROL,resident_warmup64::ResidentBudget64};
        for mode in 4..=6{fixture_steps(600,|run,source|{
            let snapshot=|r:&DielectricYee64<'_>|{let mut v=Vec::new();for f in[Field::Electric,Field::Magnetic]{for i in 0..r.sampler().layout().count(f){v.push(r.transport.field(f).get(i).unwrap().to_bits());}for i in 0..2*r.sampler().layout().count(f){v.push(r.history(f).get(i).unwrap().to_bits());}}v};
            let before=snapshot(run);struct Reset;impl Drop for Reset{fn drop(&mut self){HOST_CONTROL.with(|v|v.set(0));}}let _reset=Reset;HOST_CONTROL.with(|v|v.set(mode));
            let error=source.advance_resident_persistent(run,[[8,16];3],ResidentBudget64{total_bytes:256*1024*1024,packet_bytes:64*1024*1024,external_bytes:32*1024*1024},0,metaclaw_cuda_driver::fixed_image::CanonicalArchitecture::Sm89).err().unwrap();
            let receipt=error.receipt.unwrap();assert_eq!(receipt.actual_output_bytes,0);assert!(receipt.total_seconds>0.);assert!(receipt.import_seconds>0.);assert!(!receipt.explicit_close_ok);assert!(receipt.image.is_none());
            assert_eq!(snapshot(run),before);assert_eq!(run.transport.completed_steps(),0);assert!(run.transport.is_poisoned());assert!(source.advance(run).is_err());
        });}
    }

}
