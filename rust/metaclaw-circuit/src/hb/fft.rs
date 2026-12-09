//! Tensor Fourier transform with the same exp(+j*k.theta) synthesis convention
//! as the direct torus sums. FFT plans and line/scratch buffers are reused.
use crate::{Error, Result};
use num_complex::Complex64;
use rustfft::{Fft, FftPlanner};
use std::{cell::RefCell, sync::Arc};

pub(super) struct FftTorus {
    counts: Vec<usize>,
    samples: usize,
    bins: Vec<usize>,
    forward: Vec<Arc<dyn Fft<f64>>>,
    inverse: Vec<Arc<dyn Fft<f64>>>,
    scratch: RefCell<Vec<Complex64>>,
    line: RefCell<Vec<Complex64>>,
}
impl FftTorus {
    pub(super) fn new(counts: &[usize], modes: &[Vec<i32>]) -> Result<Self> {
        let samples = counts
            .iter()
            .try_fold(1usize, |a, b| a.checked_mul(*b))
            .ok_or(Error::Budget)?;
        let mut planner = FftPlanner::new();
        let mut forward = Vec::new();
        let mut inverse = Vec::new();
        let mut scratch = 0;
        for &n in counts {
            let f = planner.plan_fft_forward(n);
            let b = planner.plan_fft_inverse(n);
            scratch = scratch
                .max(f.get_inplace_scratch_len())
                .max(b.get_inplace_scratch_len());
            forward.push(f);
            inverse.push(b);
        }
        let bins = modes
            .iter()
            .map(|mode| {
                mode.iter().zip(counts).fold(0usize, |index, (&k, &n)| {
                    index * n + k.rem_euclid(n as i32) as usize
                })
            })
            .collect();
        Ok(Self {
            counts: counts.into(),
            samples,
            bins,
            forward,
            inverse,
            scratch: RefCell::new(vec![Complex64::default(); scratch]),
            line: RefCell::new(vec![
                Complex64::default();
                *counts.iter().max().ok_or(Error::Dimension)?
            ]),
        })
    }
    fn transform(&self, data: &mut [Complex64], inverse: bool) {
        let plans = if inverse {
            &self.inverse
        } else {
            &self.forward
        };
        let mut scratch = self.scratch.borrow_mut();
        let mut line = self.line.borrow_mut();
        let mut stride = 1;
        for axis in (0..self.counts.len()).rev() {
            let n = self.counts[axis];
            let blocks = self.samples / (n * stride);
            if stride == 1 {
                for block in data.chunks_exact_mut(n) {
                    plans[axis].process_with_scratch(block, &mut scratch);
                }
            } else {
                for block in 0..blocks {
                    for offset in 0..stride {
                        let base = block * n * stride + offset;
                        for i in 0..n {
                            line[i] = data[base + i * stride];
                        }
                        plans[axis].process_with_scratch(&mut line[..n], &mut scratch);
                        for i in 0..n {
                            data[base + i * stride] = line[i];
                        }
                    }
                }
            }
            stride *= n;
        }
    }
    pub(super) fn synthesize(&self, coefficients: &[Complex64], states: usize) -> Result<Vec<f64>> {
        let h = self.bins.len();
        if coefficients.len() != states * h {
            return Err(Error::Dimension);
        }
        let mut result = vec![0.; states * self.samples];
        let mut data = vec![Complex64::default(); self.samples];
        for s in 0..states {
            data.fill(Complex64::default());
            for (k, &bin) in self.bins.iter().enumerate() {
                data[bin] = coefficients[s * h + k];
            }
            self.transform(&mut data, true);
            let scale = data.iter().map(|z| z.re.abs()).fold(1., f64::max);
            for (t, z) in data.iter().enumerate() {
                if !z.re.is_finite() || !z.im.is_finite() || z.im.abs() > 1e-10 * scale {
                    return Err(Error::NonFinite);
                }
                result[s * self.samples + t] = z.re;
            }
        }
        Ok(result)
    }
    pub(super) fn project(&self, samples: &[f64], states: usize) -> Result<Vec<Complex64>> {
        if samples.len() != states * self.samples {
            return Err(Error::Dimension);
        }
        let h = self.bins.len();
        let mut result = vec![Complex64::default(); states * h];
        let mut data = vec![Complex64::default(); self.samples];
        for s in 0..states {
            for (t, z) in data.iter_mut().enumerate() {
                let value = samples[s * self.samples + t];
                if !value.is_finite() {
                    return Err(Error::NonFinite);
                }
                *z = Complex64::new(value, 0.);
            }
            self.transform(&mut data, false);
            for (k, &bin) in self.bins.iter().enumerate() {
                result[s * h + k] = data[bin] / self.samples as f64;
            }
        }
        Ok(result)
    }
    pub(super) fn workspace_bytes(&self) -> usize {
        (self.samples + self.line.borrow().capacity() + self.scratch.borrow().capacity()) * 16
    }
}
