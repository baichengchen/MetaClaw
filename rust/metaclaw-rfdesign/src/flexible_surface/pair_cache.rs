//! Original proper-rigid local frame, exact physics binding and bounded LRU.
//! Rounded coordinates index entries; every hit checks actual coordinates.
use super::{
    C, Error, Result, adaptive, basis::Basis, math::*, operator::Local, rows::LocalEvaluator,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
const TOLERANCE: f64 = 1e-14;
#[derive(Clone, Debug, PartialEq)]
pub struct Signature {
    pub frequency_hz: f64,
    pub epsilon_r: C,
    pub order: usize,
    pub policy: String,
}
struct Entry {
    coordinates: [f64; 18],
    values: [C; 27],
    age: u64,
}
#[derive(Serialize)]
pub struct Diagnostics {
    pub hits: usize,
    pub misses: usize,
    pub retained_entries: usize,
    pub entry_limit: usize,
}
pub struct Cache {
    max_entries: usize,
    entries: BTreeMap<[i64; 18], Entry>,
    ages: BTreeSet<(u64, [i64; 18])>,
    clock: u64,
    hits: usize,
    misses: usize,
    signature: Option<Signature>,
}
impl Cache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_entries: max_bytes / 4096,
            entries: BTreeMap::new(),
            ages: BTreeSet::new(),
            clock: 0,
            hits: 0,
            misses: 0,
            signature: None,
        }
    }
    pub fn diagnostics(&self) -> Diagnostics {
        Diagnostics {
            hits: self.hits,
            misses: self.misses,
            retained_entries: self.entries.len(),
            entry_limit: self.max_entries,
        }
    }
    fn tick(&mut self) -> Result<u64> {
        self.clock = self
            .clock
            .checked_add(1)
            .ok_or_else(|| Error::domain("Rigid-pair cache age overflow"))?;
        Ok(self.clock)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &mut self,
        basis: &Basis,
        test: usize,
        sources: &[usize],
        signature: Signature,
        adaptive_policy: bool,
        evaluator: &mut LocalEvaluator<'_>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Local> {
        if test >= basis.triangles.len()
            || sources.len() > 192
            || sources.iter().any(|i| *i >= basis.triangles.len())
        {
            return Err(Error::domain(
                "Rigid cache triangle indices or source block invalid",
            ));
        }
        if self.signature.as_ref().is_some_and(|s| s != &signature) {
            return Err(Error::domain(
                "Rigid-pair cache medium, frequency or integration policy changed",
            ));
        }
        if !signature.frequency_hz.is_finite()
            || signature.frequency_hz <= 0.
            || !signature.epsilon_r.finite()
        {
            return Err(Error::domain("Rigid-pair physics is nonfinite"));
        }
        self.signature = Some(signature.clone());
        let triangle = basis.triangle_vertices_m[test];
        let v = sub(triangle[1], triangle[0]);
        let axis = scale(v, 1. / norm(v));
        let normal = basis.normals[test];
        let frame = [axis, cross(normal, axis), normal];
        let transform = |p| {
            let p = sub(p, triangle[0]);
            frame.map(|a| dot(p, a))
        };
        let local_test = triangle.map(transform);
        let local_sources: Vec<_> = sources
            .iter()
            .map(|s| basis.triangle_vertices_m[*s].map(transform))
            .collect();
        let n = sources.len();
        let mut result = vec![[C::ZERO; 27]; n];
        let mut missing = Vec::new();
        let mut descriptors = Vec::with_capacity(n);
        let mut keys = Vec::with_capacity(n);
        let mut cacheable = Vec::with_capacity(n);
        for (slot, source) in local_sources.iter().enumerate() {
            if cancel() {
                return Err(Error {
                    code: "cancelled",
                    message: "Rigid-pair cache cancelled".into(),
                });
            }
            let descriptor: [f64; 18] = std::array::from_fn(|i| {
                if i < 9 {
                    local_test[i / 3][i % 3]
                } else {
                    source[(i - 9) / 3][(i - 9) % 3]
                }
            });
            if descriptor
                .iter()
                .any(|v| !v.is_finite() || (v / TOLERANCE).abs() > i64::MAX as f64)
            {
                return Err(Error::domain(
                    "Rigid-pair descriptor is nonfinite or out of range",
                ));
            }
            let key = descriptor.map(|v| (v / TOLERANCE).round_ties_even() as i64);
            let allowed = !adaptive_policy || adaptive::pair_class(local_test, *source)? != "far";
            let age = self.tick()?;
            if let Some(entry) = self.entries.get_mut(&key).filter(|_| allowed) {
                if descriptor
                    .iter()
                    .zip(entry.coordinates)
                    .any(|(a, b)| (*a - b).abs() > TOLERANCE)
                {
                    return Err(Error::numerical(
                        "Rigid triangle cache coordinate tolerance was exceeded",
                    ));
                }
                result[slot] = entry.values;
                self.ages.remove(&(entry.age, key));
                entry.age = age;
                self.ages.insert((age, key));
                self.hits += 1;
            } else {
                missing.push(slot);
                self.misses += 1;
            }
            descriptors.push(descriptor);
            keys.push(key);
            cacheable.push(allowed);
        }
        if !missing.is_empty() {
            let mut physical: Vec<_> = missing.iter().map(|i| local_sources[*i]).collect();
            physical.push(local_test);
            let mut areas: Vec<_> = missing
                .iter()
                .map(|i| basis.areas_m2[sources[*i]])
                .collect();
            areas.push(basis.areas_m2[test]);
            let count = physical.len();
            let normals = physical
                .iter()
                .map(|t| {
                    let c = cross(sub(t[1], t[0]), sub(t[2], t[0]));
                    scale(c, 1. / norm(c))
                })
                .collect();
            let proxy = Basis {
                vertices_m: physical.iter().flatten().copied().collect(),
                triangles: (0..count).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect(),
                triangle_vertices_m: physical,
                areas_m2: areas,
                normals,
                triangle_basis: vec![[0, 1, 2]; count],
                triangle_signs: vec![[1.; 3]; count],
                basis_triangles: vec![],
                basis_edges: vec![],
            };
            let raw = evaluator(
                &proxy,
                missing.len(),
                &(0..missing.len()).collect::<Vec<_>>(),
                signature.frequency_hz,
                signature.epsilon_r,
                signature.order,
            )?;
            if raw.source_count != missing.len()
                || [&raw.electric, &raw.magnetic, &raw.curl]
                    .iter()
                    .any(|v| v.len() != 9 * missing.len() || v.iter().any(|c| !c.finite()))
            {
                return Err(Error::numerical(
                    "Cached evaluator changed dimensions or returned nonfinite coefficients",
                ));
            }
            for (i, &slot) in missing.iter().enumerate() {
                let values = std::array::from_fn(|k| {
                    let op = k / 9;
                    let row = (k % 9) / 3;
                    let col = k % 3;
                    [&raw.electric, &raw.magnetic, &raw.curl][op]
                        [row * missing.len() * 3 + i * 3 + col]
                });
                result[slot] = values;
                if self.max_entries > 0 && cacheable[slot] {
                    let age = self.tick()?;
                    if let Some(old) = self.entries.insert(
                        keys[slot],
                        Entry {
                            coordinates: descriptors[slot],
                            values,
                            age,
                        },
                    ) {
                        self.ages.remove(&(old.age, keys[slot]));
                    }
                    self.ages.insert((age, keys[slot]));
                    while self.entries.len() > self.max_entries {
                        let oldest = self
                            .ages
                            .pop_first()
                            .ok_or_else(|| Error::domain("Rigid cache LRU inventory missing"))?;
                        self.entries.remove(&oldest.1);
                    }
                }
            }
        }
        let mut out = Local {
            source_count: n,
            electric: vec![C::ZERO; 9 * n],
            magnetic: vec![C::ZERO; 9 * n],
            curl: vec![C::ZERO; 9 * n],
        };
        for (slot, &source) in sources.iter().enumerate() {
            for a in 0..3 {
                for b in 0..3 {
                    let signs = basis.triangle_signs[test][a] * basis.triangle_signs[source][b];
                    let i = a * n * 3 + slot * 3 + b;
                    let j = a * 3 + b;
                    out.electric[i] = result[slot][j] * signs;
                    out.magnetic[i] = result[slot][9 + j] * signs;
                    out.curl[i] = result[slot][18 + j] * signs;
                }
            }
        }
        Ok(out)
    }
}
