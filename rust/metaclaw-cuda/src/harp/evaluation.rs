//! Whole-horizon caller for physical rank-one modes. Qualification and later
//! evaluations share reset, propagation, extraction and the same output sink.
//! Adaptive prices those complete evaluations, never a kernel-only interval.
//! Application identity, artifact schema and durable readback belong to the
//! caller-supplied sink; a callback return is not an independent artifact audit.
use super::{
    Outputs,
    modes::{GpuResident, GpuSelection, Ptx, Resources},
    storage::invalid,
};
use metaclaw_contracts::ApiError;
use metaclaw_harp::local_coupling::{
    outputs::{self, FrequencyOutput},
    physical::PreparedRankOne,
    qualification::{Mode, ModeTrial, OutputView, SourceFloors, Spectra, spectra_outputs},
};
use std::{
    num::NonZeroUsize,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    Hybrid,
    Reduced,
    Adaptive,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose {
    Qualification,
    Evaluation,
}
pub struct OutputFrame<'a> {
    pub prepared: &'a PreparedRankOne,
    pub mode: Mode,
    pub purpose: Purpose,
    pub raw: &'a Outputs,
    pub frequencies: &'a [FrequencyOutput],
}
pub struct Delivery<R> {
    pub receipt: R,
    pub durable_bytes: u64,
    pub artifact_count: usize,
}
/// Trusted application boundary. Implementations must write all mandatory raw
/// and extracted outputs to fresh owned artifacts, flush/sync, and perform their
/// contract's readback before returning. They must refuse stale paths or partial
/// delivery. The same object is used for qualification and user evaluations.
pub trait DurableOutput {
    type Receipt;
    fn write_and_verify(
        &mut self,
        frame: OutputFrame<'_>,
    ) -> Result<Delivery<Self::Receipt>, ApiError>;
}
#[derive(Clone, Copy, Debug)]
pub struct Phases {
    pub reset_s: f64,
    pub propagation_s: f64,
    pub finite_readback_s: f64,
    pub extraction_s: f64,
    pub durable_output_s: f64,
    /// Reset through successful output sink, including comparison-normalization
    /// work. Excludes owner construction and explicit owner close.
    pub complete_evaluation_s: f64,
}
pub struct Complete<R> {
    pub mode: Mode,
    pub solve_counter: u64,
    pub completed_steps: usize,
    pub phases: Phases,
    pub spectra: Spectra,
    pub delivery: Delivery<R>,
}
pub enum Evaluation<R> {
    Complete(Complete<R>),
    Cancelled {
        completed_steps_before_reset: usize,
        started_solves: u64,
        wall_s: f64,
    },
}

/// An immutable prepared model and complete-output mode decision. No serialized
/// trial or external timing can construct it. This owns no live device context;
/// each reference was explicitly closed before successful construction.
pub struct PreparedEvaluation<'a, S: DurableOutput> {
    selection: GpuSelection<'a>,
    sink: S,
    floors: SourceFloors,
    chunk: NonZeroUsize,
    references: Vec<Complete<S::Receipt>>,
    prepare_s: f64,
    requested: Request,
}
impl<'a, S: DurableOutput> PreparedEvaluation<'a, S> {
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        prepared: &'a PreparedRankOne,
        requested: Request,
        floors: SourceFloors,
        ptx: Ptx<'_>,
        resources: Resources,
        chunk: NonZeroUsize,
        cancel: &AtomicBool,
        mut sink: S,
    ) -> Result<Self, ApiError> {
        if cancel.load(Ordering::Acquire) {
            return Err(invalid(
                "mode preparation cancelled before device construction",
            ));
        }
        let start = Instant::now();
        let mut references = Vec::new();
        let request = if requested == Request::Hybrid {
            Mode::Hybrid
        } else {
            Mode::Reduced
        };
        let mut selection =
            GpuSelection::qualify_with(prepared, request, floors, ptx, resources, |resident| {
                match evaluate(
                    resident,
                    prepared,
                    floors,
                    chunk,
                    cancel,
                    &mut sink,
                    Purpose::Qualification,
                )? {
                    Evaluation::Complete(output) => {
                        if output.solve_counter != 1 {
                            return Err(invalid("qualification must use a new owner"));
                        }
                        let result = (
                            output.spectra.clone(),
                            Some(output.phases.complete_evaluation_s),
                        );
                        references.push(output);
                        Ok(result)
                    }
                    Evaluation::Cancelled { .. } => {
                        Err(invalid("qualification cancelled; no mode admitted"))
                    }
                }
            })?;
        if requested == Request::Adaptive {
            selection.select_fastest_admitted()?;
        }
        Ok(Self {
            selection,
            sink,
            floors,
            chunk,
            references,
            prepare_s: start.elapsed().as_secs_f64(),
            requested,
        })
    }
    pub fn requested(&self) -> Request {
        self.requested
    }
    pub fn selected(&self) -> Mode {
        self.selection.selected()
    }
    pub fn trials(&self) -> &[ModeTrial] {
        self.selection.trials()
    }
    pub fn references(&self) -> &[Complete<S::Receipt>] {
        &self.references
    }
    /// Includes rank construction, all reference owners, complete evaluations,
    /// explicit closes and mode selection. Physical compile precedes this API.
    pub fn preparation_wall_s(&self) -> f64 {
        self.prepare_s
    }
    pub fn qualification_steps(&self) -> usize {
        self.selection.qualification_steps()
    }
    /// New zero-state owner; no reference fields or reference answers are reused.
    /// Its construction is measured separately and must be charged by callers.
    pub fn resident(&mut self) -> Result<ResidentEvaluation<'_, S>, ApiError> {
        let start = Instant::now();
        let engine = self.selection.resident()?;
        Ok(ResidentEvaluation {
            engine,
            sink: &mut self.sink,
            floors: self.floors,
            chunk: self.chunk,
            construction_s: start.elapsed().as_secs_f64(),
        })
    }
}
pub struct ResidentEvaluation<'a, S: DurableOutput> {
    engine: GpuResident<'a>,
    sink: &'a mut S,
    floors: SourceFloors,
    chunk: NonZeroUsize,
    construction_s: f64,
}
impl<S: DurableOutput> ResidentEvaluation<'_, S> {
    pub fn mode(&self) -> Mode {
        self.engine.mode()
    }
    pub fn allocation_bytes(&self) -> usize {
        self.engine.allocated_bytes()
    }
    pub fn construction_wall_s(&self) -> f64 {
        self.construction_s
    }
    pub fn evaluate(&mut self, cancel: &AtomicBool) -> Result<Evaluation<S::Receipt>, ApiError> {
        let prepared = self.engine.prepared;
        evaluate(
            &mut self.engine,
            prepared,
            self.floors,
            self.chunk,
            cancel,
            self.sink,
            Purpose::Evaluation,
        )
    }
    /// Returns the measured explicit fence/close interval. A failed close is an
    /// error and must not be converted to successful cleanup by the caller.
    pub fn close(self) -> Result<f64, ApiError> {
        let start = Instant::now();
        self.engine.close()?;
        Ok(start.elapsed().as_secs_f64())
    }
}

// Private seam exercises the same caller with CPU state in tests, without
// exposing a way to install fabricated GPU proof or bypass native ownership.
trait Engine {
    fn mode(&self) -> Mode;
    fn started_solves(&self) -> u64;
    fn reset(&mut self) -> Result<(), ApiError>;
    fn advance(&mut self, count: usize) -> Result<(), ApiError>;
    fn collect(&mut self) -> Result<Outputs, ApiError>;
    fn invalidate(&mut self);
}
impl Engine for GpuResident<'_> {
    fn mode(&self) -> Mode {
        self.mode()
    }
    fn started_solves(&self) -> u64 {
        self.started_solves()
    }
    fn reset(&mut self) -> Result<(), ApiError> {
        self.reset()
    }
    fn advance(&mut self, count: usize) -> Result<(), ApiError> {
        self.advance(count)
    }
    fn collect(&mut self) -> Result<Outputs, ApiError> {
        self.outputs()
    }
    fn invalidate(&mut self) {
        self.invalidate();
    }
}
fn view(out: &Outputs) -> OutputView<'_> {
    OutputView {
        port: &out.port,
        port_dft: &out.port_dft,
        history: &out.history,
        copper: &out.copper_state,
        observer_dft: &out.observer_dft,
        observer_samples: &out.observer_samples,
        surface_dft: &out.surface_dft,
        completed_steps: out.completed_steps,
    }
}
#[allow(clippy::too_many_arguments)]
fn evaluate<E: Engine, S: DurableOutput>(
    engine: &mut E,
    prepared: &PreparedRankOne,
    floors: SourceFloors,
    chunk: NonZeroUsize,
    cancel: &AtomicBool,
    sink: &mut S,
    purpose: Purpose,
) -> Result<Evaluation<S::Receipt>, ApiError> {
    let start = Instant::now();
    let result = (|| {
        engine.reset()?;
        let reset_s = start.elapsed().as_secs_f64();
        let expected = engine
            .started_solves()
            .checked_add(1)
            .ok_or_else(|| invalid("solve counter overflow"))?;
        let steps = prepared.direct_config().pulse.len();
        let propagation = Instant::now();
        let mut completed = 0;
        loop {
            // Every previous block returned after its explicit completion fence.
            // Even cancellation after the final block must not publish outputs.
            if cancel.load(Ordering::Acquire) {
                engine.reset()?;
                return Ok(Evaluation::Cancelled {
                    completed_steps_before_reset: completed,
                    started_solves: engine.started_solves(),
                    wall_s: start.elapsed().as_secs_f64(),
                });
            }
            if completed == steps {
                break;
            }
            let count = (steps - completed).min(chunk.get());
            engine.advance(count)?;
            completed += count;
        }
        let propagation_s = propagation.elapsed().as_secs_f64();
        let readback = Instant::now();
        let raw = engine.collect()?;
        if raw.completed_steps != steps || raw.solve_counter != expected {
            return Err(invalid("fresh whole-horizon completion counter mismatch"));
        }
        let finite_readback_s = readback.elapsed().as_secs_f64();
        let extraction = Instant::now();
        let frequencies =
            outputs::extract(prepared, view(&raw), &raw.copper_electric_endpoint, floors)
                .map_err(|e| invalid(format!("independent physical output extraction: {e:?}")))?;
        let spectra = spectra_outputs(prepared.direct_config(), view(&raw), floors)
            .map_err(|e| invalid(format!("mode comparison output: {e:?}")))?;
        let extraction_s = extraction.elapsed().as_secs_f64();
        let output = Instant::now();
        let delivery = sink.write_and_verify(OutputFrame {
            prepared,
            mode: engine.mode(),
            purpose,
            raw: &raw,
            frequencies: &frequencies,
        })?;
        if delivery.artifact_count == 0 || delivery.durable_bytes == 0 {
            return Err(invalid(
                "complete nonempty durable output delivery required",
            ));
        }
        let durable_output_s = output.elapsed().as_secs_f64();
        Ok(Evaluation::Complete(Complete {
            mode: engine.mode(),
            solve_counter: raw.solve_counter,
            completed_steps: steps,
            phases: Phases {
                reset_s,
                propagation_s,
                finite_readback_s,
                extraction_s,
                durable_output_s,
                complete_evaluation_s: start.elapsed().as_secs_f64(),
            },
            spectra,
            delivery,
        }))
    })();
    if result.is_err() {
        engine.invalidate();
    }
    result
}

#[cfg(test)]
#[path = "evaluation_tests.rs"]
mod tests;
