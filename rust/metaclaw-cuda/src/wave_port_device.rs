//! Resident transaction for broadband source and record device stages.
use crate::driver::KernelArena;
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_harp::wave_port::{
    broadband::{BroadbandSource, RecordPlan},
    cuda::{RecordDescriptor, SourceDescriptor},
};

type Result<T> = std::result::Result<T, ApiError>;
fn invalid(error: impl Into<String>) -> ApiError {
    ApiError::new(ErrorCode::InvalidInput, error)
}

#[derive(Clone, Copy, Debug)]
pub enum Precision {
    Float32,
    Float64,
}
impl Precision {
    fn bytes(self) -> usize {
        match self {
            Self::Float32 => 4,
            Self::Float64 => 8,
        }
    }
    fn inject(self) -> &'static str {
        match self {
            Self::Float32 => "harp_wave_inject32",
            Self::Float64 => "harp_wave_inject64",
        }
    }
    fn record(self) -> &'static str {
        match self {
            Self::Float32 => "harp_wave_record32",
            Self::Float64 => "harp_wave_record64",
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct FieldBuffer {
    pub allocation: usize,
    pub elements: usize,
}
#[derive(Clone, Copy)]
struct Stage {
    descriptor: usize,
    count: usize,
}
struct SourceStages {
    e: Stage,
    h: Stage,
}

pub(super) struct Upload<'a> {
    pub arena: &'a mut KernelArena,
    pub used: usize,
    pub cap: usize,
}
impl Upload<'_> {
    fn charge(&mut self, n: usize) -> Result<()> {
        self.used = self
            .used
            .checked_add(n)
            .filter(|x| *x <= self.cap)
            .ok_or_else(|| invalid("Wave allocation exceeds its explicit cap."))?;
        Ok(())
    }
    pub fn bytes(&mut self, v: &[u8]) -> Result<usize> {
        if v.is_empty() {
            return self.zero(8);
        }
        self.charge(v.len())?;
        self.arena.upload(v)
    }
    pub fn words(&mut self, v: impl IntoIterator<Item = u64>) -> Result<usize> {
        self.bytes(&v.into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>())
    }
    pub fn doubles(&mut self, v: &[f64]) -> Result<usize> {
        self.words(v.iter().map(|x| x.to_bits()))
    }
    pub fn zero(&mut self, n: usize) -> Result<usize> {
        self.charge(n)?;
        self.arena.allocate_zeroed(n)
    }
    pub fn pointer(&self, i: usize) -> Result<u64> {
        self.arena.pointer(i)
    }
}

pub struct ModalDevice {
    module: usize,
    precision: Precision,
    electric: FieldBuffer,
    magnetic: FieldBuffer,
    e_pointer: u64,
    h_pointer: u64,
    record: Stage,
    record_buffer: usize,
    clock: usize,
    sources: Vec<SourceStages>,
}
impl ModalDevice {
    /// # Safety
    /// `module` must be the reviewed image containing the exact wave kernels.
    /// Graph replays must be ordered on this arena, with exactly `steps` clocks
    /// between resets. E/H must remain live and uniquely owned by the caller.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn bind(
        upload: &mut Upload<'_>,
        module: usize,
        precision: Precision,
        electric: FieldBuffer,
        magnetic: FieldBuffer,
        plan: &RecordPlan,
        sources: &[BroadbandSource],
        steps: usize,
    ) -> Result<Self> {
        plan.validate(electric.elements, magnetic.elements)
            .map_err(invalid)?;
        if sources.is_empty()
            || steps == 0
            || electric.allocation == magnetic.allocation
            || upload.arena.bytes(electric.allocation)?
                != electric
                    .elements
                    .checked_mul(precision.bytes())
                    .ok_or_else(|| invalid("Wave electric extent overflow."))?
            || upload.arena.bytes(magnetic.allocation)?
                != magnetic
                    .elements
                    .checked_mul(precision.bytes())
                    .ok_or_else(|| invalid("Wave magnetic extent overflow."))?
        {
            return Err(invalid("Wave-port device field extents are invalid."));
        }
        let e_pointer = upload.pointer(electric.allocation)?;
        let h_pointer = upload.pointer(magnetic.allocation)?;
        let clock = upload.zero(8)?;
        let step = upload.pointer(clock)?;
        let record_buffer = upload.zero(plan.record_words(steps).map_err(invalid)? * 8)?;
        let eo = upload.words(plan.e_offsets.iter().copied())?;
        let ei = upload.words(plan.e_indices.iter().copied())?;
        let ew = upload.doubles(&plan.e_weights)?;
        let ho = upload.words(plan.h_offsets.iter().copied())?;
        let hi = upload.words(plan.h_indices.iter().copied())?;
        let hw = upload.doubles(&plan.h_weights)?;
        let channels = plan.channels.len();
        let d = RecordDescriptor {
            electric: e_pointer,
            magnetic: h_pointer,
            e_offsets: upload.pointer(eo)?,
            e_indices: upload.pointer(ei)?,
            e_weights: upload.pointer(ew)?,
            h_offsets: upload.pointer(ho)?,
            h_indices: upload.pointer(hi)?,
            h_weights: upload.pointer(hw)?,
            record: upload.pointer(record_buffer)?,
            step,
            channels: channels as u64,
        };
        let record = Stage {
            descriptor: upload.bytes(&d.bytes())?,
            count: channels,
        };
        let mut stages = Vec::new();
        for src in sources {
            let mut pack = |data: &[(u64, f64)],
                            waveform: &[f64],
                            buf: FieldBuffer,
                            pointer: u64|
             -> Result<Stage> {
                if data.is_empty()
                    || data.windows(2).any(|w| w[0].0 >= w[1].0)
                    || data
                        .iter()
                        .any(|(i, x)| *i >= buf.elements as u64 || !x.is_finite())
                    || waveform.len() != steps
                    || waveform.iter().any(|x| !x.is_finite())
                {
                    return Err(invalid(
                        "Wave source requires ordered unique indices and a finite waveform.",
                    ));
                }
                let indices = upload.words(data.iter().map(|&(i, _)| i))?;
                let coefficients = upload.words(data.iter().map(|&(_, c)| c.to_bits()))?;
                let waveform = upload.doubles(waveform)?;
                let descriptor = SourceDescriptor {
                    field: pointer,
                    indices: upload.pointer(indices)?,
                    coefficients: upload.pointer(coefficients)?,
                    waveform: upload.pointer(waveform)?,
                    step,
                    count: data.len() as u64,
                };
                Ok(Stage {
                    descriptor: upload.bytes(&descriptor.bytes())?,
                    count: data.len(),
                })
            };
            let h = pack(&src.h, &src.aux.vinc, magnetic, h_pointer)?;
            let e = pack(&src.e, &src.aux.iinc, electric, e_pointer)?;
            stages.push(SourceStages { e, h });
        }
        Ok(Self {
            module,
            precision,
            electric,
            magnetic,
            e_pointer,
            h_pointer,
            record,
            record_buffer,
            clock,
            sources: stages,
        })
    }
    fn verify_arena(&self, arena: &KernelArena) -> Result<()> {
        if arena.pointer(self.electric.allocation)? != self.e_pointer
            || arena.pointer(self.magnetic.allocation)? != self.h_pointer
        {
            return Err(invalid("Wave-port stages belong to another CUDA arena."));
        }
        Ok(())
    }
    fn stage(&self, arena: &KernelArena, name: &str, stage: Stage) -> Result<()> {
        self.verify_arena(arena)?;
        // SAFETY: Bind checked all extents/ownership. The graph owner respects
        // the complete-step clock and records only on this arena.
        unsafe { arena.launch_descriptor(self.module, name, stage.descriptor, stage.count) }
    }
    pub fn inject_magnetic(&self, arena: &KernelArena, source: usize) -> Result<()> {
        self.stage(arena, self.precision.inject(), self.sources[source].h)
    }
    pub fn inject_electric(&self, arena: &KernelArena, source: usize) -> Result<()> {
        self.stage(arena, self.precision.inject(), self.sources[source].e)
    }
    pub fn record(&self, arena: &KernelArena) -> Result<()> {
        self.stage(arena, self.precision.record(), self.record)
    }
    pub fn clock(&self, arena: &KernelArena) -> Result<()> {
        self.stage(
            arena,
            "harp_wave_clock",
            Stage {
                descriptor: self.clock,
                count: 1,
            },
        )
    }
    pub fn reset(&self, arena: &KernelArena) -> Result<()> {
        self.verify_arena(arena)?;
        arena.zero(self.clock)?;
        arena.zero(self.record_buffer)
    }
    pub fn read(&self, arena: &KernelArena, completed: usize) -> Result<Vec<f64>> {
        self.verify_arena(arena)?;
        if arena.read(self.clock)? != (completed as u64).to_le_bytes() {
            return Err(invalid(
                "Wave device clock disagrees with the completed trajectory.",
            ));
        }
        decode(arena.read(self.record_buffer)?)
    }
}

pub(super) fn decode(data: Vec<u8>) -> Result<Vec<f64>> {
    let (rows, tail) = data.as_chunks::<8>();
    if !tail.is_empty() {
        return Err(invalid("Wave CUDA f64 buffer length changed."));
    }
    let out: Vec<_> = rows.iter().copied().map(f64::from_le_bytes).collect();
    if out.iter().any(|x| !x.is_finite()) {
        return Err(invalid("Wave CUDA readback contains a nonfinite value."));
    }
    Ok(out)
}
