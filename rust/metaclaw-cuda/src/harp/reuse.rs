//! Exact host bindings for mutable resident coefficients. No content digest or
//! approximate float comparison may authorize skipping a device write.

pub(super) struct CoefficientBinding {
    ca: Vec<u32>,
    cb: Vec<u32>,
    pec: Vec<u8>,
}

fn same(bits: &[u32], values: &[f32]) -> bool {
    bits.iter().copied().eq(values.iter().map(|v| v.to_bits()))
}

impl CoefficientBinding {
    pub(super) fn new(ca: &[f32], cb: &[f32], pec: &[u8]) -> Self {
        Self {
            ca: ca.iter().map(|v| v.to_bits()).collect(),
            cb: cb.iter().map(|v| v.to_bits()).collect(),
            pec: pec.to_vec(),
        }
    }

    pub(super) fn reused(&self, ca: &[f32], cb: &[f32], pec: &[u8]) -> [bool; 3] {
        [same(&self.ca, ca), same(&self.cb, cb), self.pec == pec]
    }

    pub(super) fn replace(&mut self, ca: &[f32], cb: &[f32], pec: &[u8]) {
        // Retain capacity across requests, including the unchanged fast path.
        if !same(&self.ca, ca) {
            self.ca.clear();
            self.ca.extend(ca.iter().map(|v| v.to_bits()));
        }
        if !same(&self.cb, cb) {
            self.cb.clear();
            self.cb.extend(cb.iter().map(|v| v.to_bits()));
        }
        if self.pec != pec {
            self.pec.clear();
            self.pec.extend_from_slice(pec);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_requires_exact_float_bits_and_lengths_for_each_array() {
        let ca = [0.0, 1.0];
        let cb = [0.25, 0.5];
        let mut binding = CoefficientBinding::new(&ca, &cb, &[0, 1]);
        assert_eq!(binding.reused(&ca, &cb, &[0, 1]), [true; 3]);
        assert_eq!(
            binding.reused(&[-0.0, 1.0], &cb, &[0, 1]),
            [false, true, true]
        );
        assert_eq!(
            binding.reused(&ca, &[0.25, 0.5f32.next_up()], &[0, 1]),
            [true, false, true]
        );
        assert_eq!(binding.reused(&ca, &cb, &[1, 0]), [true, true, false]);
        assert_eq!(binding.reused(&ca[..1], &cb[..1], &[0]), [false; 3]);
        binding.replace(&[-0.0, 1.0], &cb, &[1, 0]);
        assert_eq!(binding.reused(&[-0.0, 1.0], &cb, &[1, 0]), [true; 3]);
    }

    #[test]
    fn replace_keeps_allocated_capacity_for_identical_and_smaller_bindings() {
        let mut binding = CoefficientBinding::new(&[1.0; 64], &[2.0; 64], &[0; 64]);
        let pointers = (
            binding.ca.as_ptr(),
            binding.cb.as_ptr(),
            binding.pec.as_ptr(),
        );
        binding.replace(&[1.0; 64], &[2.0; 64], &[0; 64]);
        binding.replace(&[3.0; 32], &[4.0; 32], &[1; 32]);
        assert_eq!(
            pointers,
            (
                binding.ca.as_ptr(),
                binding.cb.as_ptr(),
                binding.pec.as_ptr()
            )
        );
    }
}
