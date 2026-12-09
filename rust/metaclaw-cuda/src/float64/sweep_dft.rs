//! Optional integer-clock field DFT capture on the resident Direct owner.
use super::{CudaNative, invalid};
use metaclaw_contracts::ApiError;
use metaclaw_harp::copper_edit::C64;
use metaclaw_harp_device::frequency_sweep::DftView;

pub(super) struct FieldDft {
    pub graph: usize,
    pub accum: usize,
    pub bytes: usize,
}

impl CudaNative {
    /// Capture native energy-normalized E on its integer clock. This uses the
    /// sweep entry points in the same PTX module as the existing Direct graph.
    pub fn enable_field_dft(&mut self, frequencies: &[f64]) -> Result<(), ApiError> {
        if self.failed
            || self.completed != 0
            || self.field_dft.is_some()
            || !self.field_dft_supported
        {
            return Err(invalid(
                "Field DFT requires a fresh supported FP64 Direct owner.",
            ));
        }
        if !(1..=8).contains(&frequencies.len())
            || frequencies
                .iter()
                .any(|&f| !f.is_finite() || f <= 0.0 || f * self.dt >= 0.5)
            || frequencies.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(invalid(
                "Polish frequencies must be 1 to 8 increasing values below the discrete Nyquist limit.",
            ));
        }
        let ne = self.arena.bytes(self.buffers.device_id(0))? / 8;
        let count = frequencies.len();
        let accum_bytes = ne
            .checked_mul(count * 16)
            .ok_or_else(|| invalid("Field DFT size overflowed."))?;
        let bytes = accum_bytes
            .checked_add(count * 24 + std::mem::size_of::<DftView>())
            .ok_or_else(|| invalid("Field DFT size overflowed."))?;
        if bytes > self.cap.saturating_sub(self.buffers.bytes) {
            return Err(invalid(
                "Frequency polish device memory exceeds the admitted cap.",
            ));
        }
        let setup = (|| {
            let cycles: Vec<_> = frequencies
                .iter()
                .flat_map(|&f| (f * self.dt).to_ne_bytes())
                .collect();
            let frequencies = self.arena.upload(&cycles)?;
            let phase = self.arena.allocate_zeroed(count * 16)?;
            let accum = self.arena.allocate_zeroed(accum_bytes)?;
            let descriptor: Vec<_> = [
                ne as u64,
                count as u64,
                self.arena.pointer(self.buffers.device_id(0))?,
                self.arena.pointer(self.buffers.device_id(4))?,
                self.arena.pointer(frequencies)?,
                self.arena.pointer(phase)?,
                self.arena.pointer(accum)?,
            ]
            .into_iter()
            .flat_map(u64::to_ne_bytes)
            .collect();
            if descriptor.len() != std::mem::size_of::<DftView>() {
                return Err(invalid("Field DFT descriptor ABI differs."));
            }
            let descriptor = self.arena.upload(&descriptor)?;
            self.arena.begin_capture()?;
            // SAFETY: All pointers bind owned device allocations with checked
            // extents. A single phase stage precedes disjoint field writes.
            unsafe {
                self.arena
                    .launch_descriptor(self.module, "sweep_dft_phase", descriptor, 1)?;
                self.arena.launch_descriptor(
                    self.module,
                    "sweep_dft_accumulate",
                    descriptor,
                    ne,
                )?;
            }
            let graph = self.arena.end_capture()?;
            Ok(FieldDft {
                graph,
                accum,
                bytes,
            })
        })();
        match setup {
            Ok(dft) => {
                self.field_dft = Some(dft);
                Ok(())
            }
            Err(error) => {
                self.failed = true;
                Err(error)
            }
        }
    }
    /// Download frequency-major native E accumulators without normalizing them.
    pub fn field_dft(&self) -> Result<Vec<C64>, ApiError> {
        let dft = self
            .field_dft
            .as_ref()
            .filter(|_| !self.failed)
            .ok_or_else(|| invalid("Field DFT is unavailable."))?;
        let bytes = self.arena.read(dft.accum)?;
        let values: Vec<_> = bytes
            .chunks_exact(16)
            .map(|z| {
                C64::new(
                    f64::from_ne_bytes(z[..8].try_into().expect("real bytes")),
                    f64::from_ne_bytes(z[8..].try_into().expect("imaginary bytes")),
                )
            })
            .collect();
        if values
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(invalid("Field DFT contains nonfinite values."));
        }
        Ok(values)
    }
}
