//! Original whole_device_native.export_native equations. Offline only: retain
//! the exact port-connected, unstretched component without quotienting charge
//! or gradient states. This descriptor is never an online reduced artifact.
use crate::{
    direct::{Config, Port},
    physical::PhysicalMesh,
};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeError {
    Shape,
    NonFinite,
    Budget,
    Port,
    Copper,
    Cpml,
    Geometry,
    Cancelled,
}
#[derive(Clone, Copy)]
pub struct Limits {
    pub maximum_full_states: usize,
    pub maximum_workspace_bytes: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            maximum_full_states: 3_000_000,
            maximum_workspace_bytes: 2 * 1024 * 1024 * 1024,
        }
    }
}

pub struct Descriptor<'a> {
    mesh: &'a PhysicalMesh,
    electric: Vec<usize>,
    magnetic: Vec<usize>,
    offsets: Vec<usize>,
    columns: Vec<usize>,
    values: Vec<f64>,
    terminal: Vec<f64>,
    loss: Vec<f64>,
    port_indices: Vec<usize>,
    port_geometry: Vec<f64>,
}
fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}
fn same_metric(a: &[f64], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.is_finite() && (*x as f32).to_bits() == y.to_bits())
}
impl<'a> Descriptor<'a> {
    /// The FP64 geometry/profiles must cast exactly to the admitted Config.
    /// No field state or propagation is allocated. Cancellation checks occur
    /// during both complete-grid scans; no partial descriptor is published.
    pub fn prepare(
        config: Config<'_>,
        mesh: &'a PhysicalMesh,
        profiles: &[f64],
        port_geometry: &[f64],
        limits: Limits,
        mut cancel: impl FnMut() -> bool,
    ) -> Result<Self, NativeError> {
        let l = mesh.layout;
        l.validate().map_err(|_| NativeError::Shape)?;
        config
            .coefficients
            .validate(&l)
            .map_err(|_| NativeError::Shape)?;
        let ne = l.count(true);
        let nh = l.count(false);
        let total = ne.checked_add(nh).ok_or(NativeError::Budget)?;
        // Union-find, triplets, row-sorting, compact CSR and retained vectors.
        // Caller-owned mesh arrays are additional; no dense full matrix exists.
        if limits.maximum_full_states == 0
            || total > limits.maximum_full_states
            || total
                .checked_mul(256)
                .is_none_or(|n| n > limits.maximum_workspace_bytes)
        {
            return Err(NativeError::Budget);
        }
        let Port::RankOne { indices, g } = config.port else {
            return Err(NativeError::Port);
        };
        if config.resistance != 50.
            || indices.is_empty()
            || indices.len() != g.len()
            || !same_metric(port_geometry, g)
        {
            return Err(NativeError::Port);
        }
        if config.copper.is_some()
            || config.surface.is_some()
            || mesh.h_excluded.iter().any(|&v| v != 0)
            || mesh.copper_loss.iter().any(|&v| v != 0.)
        {
            return Err(NativeError::Copper);
        }
        if config.layout != l
            || config.coefficients.pec != mesh.pec
            || !same_metric(&mesh.ie, config.coefficients.ie)
            || !same_metric(&mesh.sh, config.coefficients.sh)
            || !same_metric(&mesh.widths, config.coefficients.widths)
            || !same_metric(profiles, config.coefficients.profiles)
        {
            return Err(NativeError::Geometry);
        }
        if mesh.mass.len() != ne
            || mesh.loss.len() != ne
            || mesh.mass.iter().any(|v| !v.is_finite() || *v <= 0.)
            || mesh.loss.iter().any(|v| !v.is_finite() || *v < 0.)
            || mesh.sh.iter().any(|v| *v <= 0.)
        {
            return Err(NativeError::NonFinite);
        }
        if indices.iter().any(|&e| e >= ne || mesh.pec[e] != 0) {
            return Err(NativeError::Port);
        }
        let mut parent: Vec<_> = (0..total).collect();
        let mut triples = Vec::with_capacity(ne.checked_mul(4).ok_or(NativeError::Budget)?);
        for e in 0..ne {
            if e % 4096 == 0 && cancel() {
                return Err(NativeError::Cancelled);
            }
            if mesh.pec[e] != 0 {
                continue;
            }
            let (component, q) = l.decode(e, true);
            let mut grid = q.map(|v| v as i32);
            for (a, v) in grid.iter_mut().enumerate() {
                *v += i32::from(a != component);
            }
            for a in 0..3 {
                if a == component {
                    continue;
                }
                let b = 3 - a - component;
                let sign = if component == (a + 2) % 3 { 1. } else { -1. };
                for (shift, orientation) in [(0, -1.), (-1, 1.)] {
                    let mut point = grid;
                    point[b] += shift;
                    let h = l.magnetic_index(a, point).ok_or(NativeError::Shape)?;
                    let value = mesh.ie[e] * sign * orientation * mesh.sh[h]
                        / mesh.widths[l.v[28 + b] as usize + point[b] as usize];
                    if !value.is_finite() {
                        return Err(NativeError::NonFinite);
                    }
                    let re = root(&mut parent, e);
                    let rh = root(&mut parent, ne + h);
                    parent[rh] = re;
                    triples.push((h, e, value));
                }
            }
        }
        let owners: BTreeSet<_> = indices.iter().map(|&i| root(&mut parent, i)).collect();
        let electric: Vec<_> = (0..ne)
            .filter(|&i| mesh.pec[i] == 0 && owners.contains(&root(&mut parent, i)))
            .collect();
        let magnetic: Vec<_> = (0..nh)
            .filter(|&i| owners.contains(&root(&mut parent, ne + i)))
            .collect();
        for (is_electric, ids) in [(true, electric.as_slice()), (false, magnetic.as_slice())] {
            for (number, &id) in ids.iter().enumerate() {
                if number % 4096 == 0 && cancel() {
                    return Err(NativeError::Cancelled);
                }
                let (component, q) = l.decode(id, is_electric);
                for (axis, &node) in q.iter().enumerate() {
                    if axis == component {
                        continue;
                    }
                    let p = 3 * l.profile_row(axis, node + usize::from(is_electric), is_electric);
                    if profiles[p] != 1. || profiles[p + 1] != 0. {
                        return Err(NativeError::Cpml);
                    }
                }
            }
        }
        let mut e_map = vec![usize::MAX; ne];
        for (i, &e) in electric.iter().enumerate() {
            e_map[e] = i;
        }
        let mut h_map = vec![usize::MAX; nh];
        for (i, &h) in magnetic.iter().enumerate() {
            h_map[h] = i;
        }
        triples.retain(|(h, e, _)| h_map[*h] != usize::MAX && e_map[*e] != usize::MAX);
        triples.sort_unstable_by_key(|&(h, e, _)| (h, e));
        let mut offsets = vec![0; magnetic.len() + 1];
        let mut columns = Vec::with_capacity(triples.len());
        let mut values = Vec::with_capacity(triples.len());
        for (h, e, value) in triples {
            offsets[h_map[h] + 1] += 1;
            columns.push(e_map[e]);
            values.push(value);
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        let mut terminal = vec![0.; electric.len() + magnetic.len()];
        for (&e, &value) in indices.iter().zip(port_geometry) {
            terminal[e_map[e]] += value;
        }
        let mut loss: Vec<_> = electric.iter().map(|&e| mesh.loss[e]).collect();
        loss.resize(terminal.len(), 0.);
        if terminal.iter().any(|v| !v.is_finite()) {
            return Err(NativeError::NonFinite);
        }
        if cancel() {
            return Err(NativeError::Cancelled);
        }
        Ok(Self {
            mesh,
            electric,
            magnetic,
            offsets,
            columns,
            values,
            terminal,
            loss,
            port_indices: indices.to_vec(),
            port_geometry: port_geometry.to_vec(),
        })
    }
    pub fn electric_indices(&self) -> &[usize] {
        &self.electric
    }
    pub fn magnetic_indices(&self) -> &[usize] {
        &self.magnetic
    }
    pub fn curl_offsets(&self) -> &[usize] {
        &self.offsets
    }
    pub fn curl_columns(&self) -> &[usize] {
        &self.columns
    }
    pub fn curl_values(&self) -> &[f64] {
        &self.values
    }
    pub fn terminal(&self) -> &[f64] {
        &self.terminal
    }
    pub fn baseline_loss(&self) -> &[f64] {
        &self.loss
    }
    pub fn dimension(&self) -> usize {
        self.terminal.len()
    }
    pub fn reference_mesh(&self) -> &PhysicalMesh {
        self.mesh
    }
    /// Original fixed-coordinate diagonal constitutive map. Intrinsic loss
    /// excludes the terminal resistor; it is stamped once by the reduced solve.
    pub fn coefficients(
        &self,
        mesh: &PhysicalMesh,
        indices: &[usize],
        g: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>), NativeError> {
        if mesh.h_excluded.iter().any(|&v| v != 0) || mesh.copper_loss.iter().any(|&v| v != 0.) {
            return Err(NativeError::Copper);
        }
        if mesh.layout != self.mesh.layout
            || mesh.axes != self.mesh.axes
            || mesh.pec != self.mesh.pec
            || indices != self.port_indices
            || g.len() != indices.len()
            || mesh.mass.len() != self.mesh.mass.len()
            || mesh.loss.len() != mesh.mass.len()
            || mesh.sh.len() != self.mesh.sh.len()
        {
            return Err(NativeError::Geometry);
        }
        for ((&e, &g), &reference) in indices.iter().zip(g).zip(&self.port_geometry) {
            let actual = g * mesh.mass[e].sqrt();
            let expected = reference * self.mesh.mass[e].sqrt();
            if !actual.is_finite() || (actual - expected).abs() > 2e-15 * expected.abs() {
                return Err(NativeError::Port);
            }
        }
        let mut mass = Vec::with_capacity(self.dimension());
        let mut loss = Vec::with_capacity(self.dimension());
        for &e in &self.electric {
            let m = mesh.mass[e] / self.mesh.mass[e];
            mass.push(m);
            loss.push(mesh.loss[e] * m);
        }
        for &h in &self.magnetic {
            mass.push((self.mesh.sh[h] / mesh.sh[h]).powi(2));
            loss.push(0.);
        }
        if mass.iter().any(|v| !v.is_finite() || *v <= 0.)
            || loss.iter().any(|v| !v.is_finite() || *v < 0.)
        {
            return Err(NativeError::NonFinite);
        }
        Ok((mass, loss))
    }
    /// Offline reconstruction only. E remains at n*dt and H at (n-.5)*dt;
    /// no implicit collocation or phase shift is performed.
    pub fn fixed_to_native(
        &self,
        input: &[f64],
        mesh: &PhysicalMesh,
        indices: &[usize],
        g: &[f64],
        electric: &mut [f64],
        magnetic: &mut [f64],
    ) -> Result<(), NativeError> {
        let (mass, _) = self.coefficients(mesh, indices, g)?;
        if input.len() != self.dimension()
            || electric.len() != mesh.mass.len()
            || magnetic.len() != mesh.sh.len()
        {
            return Err(NativeError::Shape);
        }
        if input.iter().any(|x| !x.is_finite()) {
            return Err(NativeError::NonFinite);
        }
        electric.fill(0.);
        magnetic.fill(0.);
        for (i, &e) in self.electric.iter().enumerate() {
            electric[e] = input[i] * mass[i].sqrt();
        }
        for (i, &h) in self.magnetic.iter().enumerate() {
            magnetic[h] = input[self.electric.len() + i] * (self.mesh.sh[h] / mesh.sh[h]);
        }
        if electric
            .iter()
            .chain(magnetic.iter())
            .any(|x| !x.is_finite())
        {
            return Err(NativeError::NonFinite);
        }
        Ok(())
    }
    /// Inverse offline coordinate map, preserving the original native stagger.
    /// Input slices contain the complete native arrays; excluded coordinates
    /// are ignored, as they are exactly disconnected from the retained drive.
    pub fn native_to_fixed(
        &self,
        electric: &[f64],
        magnetic: &[f64],
        mesh: &PhysicalMesh,
        indices: &[usize],
        g: &[f64],
        output: &mut [f64],
    ) -> Result<(), NativeError> {
        self.coefficients(mesh, indices, g)?;
        if electric.len() != mesh.mass.len()
            || magnetic.len() != mesh.sh.len()
            || output.len() != self.dimension()
        {
            return Err(NativeError::Shape);
        }
        if electric.iter().chain(magnetic).any(|x| !x.is_finite()) {
            return Err(NativeError::NonFinite);
        }
        for (i, &e) in self.electric.iter().enumerate() {
            output[i] = electric[e] * (self.mesh.mass[e] / mesh.mass[e]).sqrt();
        }
        for (i, &h) in self.magnetic.iter().enumerate() {
            output[self.electric.len() + i] = magnetic[h] * (mesh.sh[h] / self.mesh.sh[h]);
        }
        if output.iter().any(|x| !x.is_finite()) {
            return Err(NativeError::NonFinite);
        }
        Ok(())
    }
    /// Exact sparse skew action [C.T*h, -C*e], for one fixed-coordinate vector.
    pub fn j_action(&self, input: &[f64], output: &mut [f64]) -> Result<(), NativeError> {
        if input.len() != self.dimension() || output.len() != input.len() {
            return Err(NativeError::Shape);
        }
        if input.iter().any(|x| !x.is_finite()) {
            return Err(NativeError::NonFinite);
        }
        output.fill(0.);
        let ne = self.electric.len();
        for h in 0..self.magnetic.len() {
            for p in self.offsets[h]..self.offsets[h + 1] {
                let e = self.columns[p];
                let c = self.values[p];
                output[e] += c * input[ne + h];
                output[ne + h] -= c * input[e];
            }
        }
        if output.iter().any(|x| !x.is_finite()) {
            return Err(NativeError::NonFinite);
        }
        Ok(())
    }
}
