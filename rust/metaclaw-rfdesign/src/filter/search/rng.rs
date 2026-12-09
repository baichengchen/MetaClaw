//! `np.random.default_rng(seed)` draws used by the Filter Studio search and the Hydra
//! coupling-matrix fit.
//!
//! The SeedSequence -> PCG64 stream, `next_double` and the double-ziggurat `random_standard_normal`
//! are the workspace's existing NumPy translation (`metaclaw-lens/src/numpy_rng.rs`, retained
//! notices in `rust/third-party/NUMPY_RNG_NOTICES.txt`), compiled here from the same source file.
//! This layer adds the parts that file leaves out and the search needs, translated from NumPy's
//! `_pcg64.pyx` / `pcg64.h` (`pcg64_next32`: the `has_uint32` half-word buffer kept in the bit
//! generator state), `_bounded_integers.pyx.in` (`_rand_int64` range handling) and
//! `distributions.c` (`random_bounded_uint64_fill` -> `buffered_bounded_lemire_uint32` /
//! `bounded_lemire_uint64`, `random_standard_cauchy`, `random_uniform`).  Equality with the pinned
//! NumPy is checked by the tests below (documented NumPy values and the oracle stream), not assumed.
//!
//! Notices: these translated functions come from the same NumPy files whose notices are retained in
//! `rust/third-party/NUMPY_RNG_NOTICES.txt` (NumPy BSD-3-Clause, Copyright (c) 2005-2023 NumPy
//! Developers; numpy/random NCSA / BSD-3-Clause, Copyright (c) 2019 Kevin Sheppard; PCG64 MIT,
//! Copyright 2014 Melissa O'Neill and 2015 Robert Kern).  That file's component list names only
//! `metaclaw-lens/src/numpy_rng.rs`; it must also list this file before binaries are distributed.
#[path = "../../../../metaclaw-lens/src/numpy_rng.rs"]
#[allow(dead_code, clippy::all)]
mod numpy_rng;

use numpy_rng::NumpyRng;

/// `Generator(PCG64(SeedSequence(seed)))` with the bit generator's 32-bit buffer.
#[derive(Clone, Debug)]
pub(crate) struct Generator {
    bits: NumpyRng,
    has_uint32: bool,
    uinteger: u32,
}

impl Generator {
    pub(crate) fn new(seed: u64) -> Self {
        Self { bits: NumpyRng::new(seed), has_uint32: false, uinteger: 0 }
    }

    /// `pcg64_next32`: the low half of a fresh 64-bit draw, the high half buffered for the next call.
    fn next_uint32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.bits.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        (next & 0xffff_ffff) as u32
    }

    /// `Generator.random()`.
    pub(crate) fn random(&mut self) -> f64 {
        self.bits.next_double()
    }

    /// `Generator.normal(loc, scale)`: `loc + scale * random_standard_normal`.
    pub(crate) fn normal(&mut self, loc: f64, scale: f64) -> f64 {
        self.bits.normal(loc, scale)
    }

    /// `random_standard_cauchy`: ratio of two standard normals.
    pub(crate) fn standard_cauchy(&mut self) -> f64 {
        let a = self.bits.standard_normal();
        let b = self.bits.standard_normal();
        a / b
    }

    /// `Generator.uniform(low, high)`: `random_uniform(low, high - low)`.
    pub(crate) fn uniform(&mut self, low: f64, high: f64) -> f64 {
        let range = high - low;
        low + range * self.bits.next_double()
    }

    /// `buffered_bounded_lemire_uint32` for an inclusive range `rng < 2^32 - 1`.
    fn bounded_lemire_uint32(&mut self, rng: u32) -> u32 {
        let rng_excl = rng.wrapping_add(1);
        let mut m = u64::from(self.next_uint32()) * u64::from(rng_excl);
        let mut leftover = (m & 0xffff_ffff) as u32;
        if leftover < rng_excl {
            let threshold = (u32::MAX - rng) % rng_excl;
            while leftover < threshold {
                m = u64::from(self.next_uint32()) * u64::from(rng_excl);
                leftover = (m & 0xffff_ffff) as u32;
            }
        }
        (m >> 32) as u32
    }

    /// `bounded_lemire_uint64` for an inclusive range `rng >= 2^32`.
    fn bounded_lemire_uint64(&mut self, rng: u64) -> u64 {
        let rng_excl = rng.wrapping_add(1);
        let mut m = u128::from(self.bits.next_u64()) * u128::from(rng_excl);
        let mut leftover = m as u64;
        if leftover < rng_excl {
            let threshold = (u64::MAX - rng) % rng_excl;
            while leftover < threshold {
                m = u128::from(self.bits.next_u64()) * u128::from(rng_excl);
                leftover = m as u64;
            }
        }
        (m >> 64) as u64
    }

    /// `Generator.integers(low, high)` (int64, `endpoint=False`): `random_bounded_uint64_fill`.
    pub(crate) fn integers(&mut self, low: i64, high: i64) -> i64 {
        assert!(low < high, "low >= high");
        let rng = (high - 1).wrapping_sub(low) as u64;
        let off = low as u64;
        let value = if rng == 0 {
            0
        } else if rng <= 0xffff_ffff {
            if rng == 0xffff_ffff {
                u64::from(self.next_uint32())
            } else {
                u64::from(self.bounded_lemire_uint32(rng as u32))
            }
        } else if rng == u64::MAX {
            self.bits.next_u64()
        } else {
            self.bounded_lemire_uint64(rng)
        };
        off.wrapping_add(value) as i64
    }

    /// `Generator.integers(low, high, size)` as indices.
    pub(crate) fn integers_vec(&mut self, low: usize, high: usize, size: usize) -> Vec<usize> {
        (0..size).map(|_| self.integers(low as i64, high as i64) as usize).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numpy_default_rng_docstring_values() {
        // numpy.random.default_rng docstring: default_rng(12345).random() == 0.22733602246716966 and
        // a fresh default_rng(12345).integers(low=0, high=10, size=3) == [6, 2, 7].
        assert_eq!(Generator::new(12345).random(), 0.22733602246716966);
        let mut rng = Generator::new(12345);
        assert_eq!((0..3).map(|_| rng.integers(0, 10)).collect::<Vec<_>>(), [6, 2, 7]);
    }

    #[test]
    #[ignore = "reads tests/filter-search-original.py output; set METACLAW_FILTER_SEARCH_ORACLE"]
    fn stream_matches_the_pinned_numpy() {
        let root = std::path::PathBuf::from(std::env::var("METACLAW_FILTER_SEARCH_ORACLE").expect("oracle directory"));
        let case: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("rng-default-rng-12345.json")).unwrap()).unwrap();
        let o = &case["output"];
        let mut rng = Generator::new(12345);
        let floats = |v: &serde_json::Value| v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect::<Vec<f64>>();
        let ints = |v: &serde_json::Value| v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect::<Vec<i64>>();
        assert_eq!(rng.random(), o["random"].as_f64().unwrap());
        assert_eq!((0..3).map(|_| rng.integers(0, 10)).collect::<Vec<_>>(), ints(&o["integers_0_10"]));
        // Bit equality is expected on the ziggurat fast path; wedge/tail draws use the platform exp/log1p.
        let close = |a: f64, b: f64| (a - b).abs() <= 4.0 * f64::EPSILON * b.abs().max(1.0);
        for (k, v) in floats(&o["normal"]).into_iter().enumerate() {
            let a = rng.normal(0.25, 3.0);
            assert!(close(a, v), "normal[{k}]: {a} vs {v}");
        }
        for (k, v) in floats(&o["standard_cauchy"]).into_iter().enumerate() {
            let a = rng.standard_cauchy();
            assert!(close(a, v), "standard_cauchy[{k}]: {a} vs {v}");
        }
        for (k, v) in floats(&o["uniform"]).into_iter().enumerate() {
            let a = rng.uniform(-1.5, 2.5);
            assert_eq!(a, v, "uniform[{k}]");
        }
        assert_eq!((0..5).map(|_| rng.integers(0, 7)).collect::<Vec<_>>(), ints(&o["integers_0_7"]));
        assert_eq!(vec![rng.random(), rng.random()], floats(&o["random_2"]));
        assert_eq!((0..4).map(|_| rng.integers(0, 300)).collect::<Vec<_>>(), ints(&o["integers_0_300"]));
    }
}
