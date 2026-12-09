//! Native preparation of the original closed Yee power-monitor quadrature.
//! Output extraction is separate; no power is inferred from energy balance.
use crate::{
    Error,
    physical::{MU0, PhysicalMesh, PhysicalPort, Solid, SurfaceGeometry},
};
use std::collections::HashMap;

pub struct FluxBox {
    pub planes: [[usize; 2]; 3],
    pub bounds: [[f64; 2]; 3],
    /// (E probe,H below,H above,w below,w above,signed area), original order.
    pub terms: Vec<[f64; 6]>,
}

pub struct PowerPlan {
    pub indices: Vec<usize>,
    pub magnetic: Vec<bool>,
    pub scales: Vec<f64>,
    pub boxes: Vec<FluxBox>,
    pub loss_indices: Vec<usize>,
    pub loss_start: usize,
    pub skin_start: usize,
    pub mode_start: usize,
    pub zero_start: usize,
}

impl PowerPlan {
    /// Empty requested boxes select the original geometry two-plane offset.
    pub fn compile(
        mesh: &PhysicalMesh,
        geometry: &[Solid],
        port: &PhysicalPort,
        port_bounds: [f64; 6],
        skin: &SurfaceGeometry,
        pml: usize,
        requested: &[[f64; 6]],
    ) -> Result<Self, Error> {
        if geometry.is_empty() || requested.len() > 8 {
            return Err(Error::Shape);
        }
        if requested
            .iter()
            .enumerate()
            .any(|(i, b)| requested[..i].contains(b))
        {
            return Err(Error::Overlap);
        }
        let mut selections = Vec::new();
        if requested.is_empty() {
            let mut planes = [[0; 2]; 3];
            for (a, pair) in planes.iter_mut().enumerate() {
                let low = geometry
                    .iter()
                    .map(|b| b.bounds[2 * a])
                    .fold(f64::INFINITY, f64::min);
                let high = geometry
                    .iter()
                    .map(|b| b.bounds[2 * a + 1])
                    .fold(f64::NEG_INFINITY, f64::max);
                let axis = &mesh.axes[a];
                pair[0] = axis
                    .partition_point(|&x| x < low)
                    .checked_sub(2)
                    .ok_or(Error::InvalidGrid)?;
                pair[1] = axis.partition_point(|&x| x < high) + 2;
            }
            selections.push(planes);
        } else {
            for b in requested {
                if b.iter().any(|x| !x.is_finite()) || (0..3).any(|a| b[2 * a] >= b[2 * a + 1]) {
                    return Err(Error::InvalidCoefficient);
                }
                let mut planes = [[0; 2]; 3];
                for (a, pair) in planes.iter_mut().enumerate() {
                    for (side, index) in pair.iter_mut().enumerate() {
                        let axis = &mesh.axes[a];
                        *index = axis.partition_point(|&x| x < b[2 * a + side]);
                        if axis.get(*index) != Some(&b[2 * a + side]) {
                            return Err(Error::InvalidGrid);
                        }
                    }
                }
                for body in geometry
                    .iter()
                    .map(|s| &s.bounds)
                    .chain(core::iter::once(&port_bounds))
                {
                    if (0..3).any(|a| {
                        !(b[2 * a] < body[2 * a]
                            && body[2 * a] <= body[2 * a + 1]
                            && body[2 * a + 1] < b[2 * a + 1])
                    }) {
                        return Err(Error::Overlap);
                    }
                }
                selections.push(planes);
            }
        }
        let mut plan = Self {
            indices: Vec::new(),
            magnetic: Vec::new(),
            scales: Vec::new(),
            boxes: Vec::new(),
            loss_indices: Vec::new(),
            loss_start: 0,
            skin_start: 0,
            mode_start: 0,
            zero_start: 0,
        };
        let mut keys = HashMap::new();
        for planes in selections {
            if planes
                .iter()
                .enumerate()
                .any(|(a, &[lo, hi])| lo <= pml || hi >= mesh.axes[a].len() - pml - 1 || lo >= hi)
            {
                return Err(Error::InvalidGrid);
            }
            let mut terms = Vec::new();
            for normal in 0..3 {
                for side in 0..2 {
                    let plane = planes[normal][side];
                    for ec in 0..3 {
                        if ec == normal {
                            continue;
                        }
                        let hc = 3 - normal - ec;
                        let sign = if ec == (normal + 1) % 3 { 1. } else { -1. }
                            * if side == 0 { -1. } else { 1. };
                        for u in planes[ec][0]..planes[ec][1] {
                            for v in planes[hc][0]..=planes[hc][1] {
                                let mut g = [0; 3];
                                g[normal] = plane;
                                g[ec] = u;
                                g[hc] = v;
                                let ei = plan.register(mesh, &mut keys, false, ec, g)?;
                                let mut gm = g;
                                gm[normal] -= 1;
                                let h0 = plan.register(mesh, &mut keys, true, hc, gm)?;
                                let h1 = plan.register(mesh, &mut keys, true, hc, g)?;
                                let left = mesh.axes[normal][plane] - mesh.axes[normal][plane - 1];
                                let right = mesh.axes[normal][plane + 1] - mesh.axes[normal][plane];
                                let vl = ((mesh.axes[hc][v - 1] + mesh.axes[hc][v]) / 2.)
                                    .max(mesh.axes[hc][planes[hc][0]]);
                                let vh = ((mesh.axes[hc][v + 1] + mesh.axes[hc][v]) / 2.)
                                    .min(mesh.axes[hc][planes[hc][1]]);
                                let area = (mesh.axes[ec][u + 1] - mesh.axes[ec][u]) * (vh - vl);
                                terms.push([
                                    ei as f64,
                                    h0 as f64,
                                    h1 as f64,
                                    right / (left + right),
                                    left / (left + right),
                                    sign * area,
                                ]);
                            }
                        }
                    }
                }
            }
            let bounds = core::array::from_fn(|a| planes[a].map(|i| mesh.axes[a][i]));
            plan.boxes.push(FluxBox {
                planes,
                bounds,
                terms,
            });
        }
        plan.loss_start = plan.indices.len();
        plan.loss_indices = mesh
            .loss
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0.)
            .map(|(i, _)| i)
            .collect();
        for &i in &plan.loss_indices {
            plan.indices.push(i);
            plan.scales.push(1.);
            plan.magnetic.push(false);
        }
        plan.skin_start = plan.indices.len();
        for &i in &skin.indices {
            plan.indices.push(i);
            plan.scales.push(1.);
            plan.magnetic.push(false);
        }
        plan.mode_start = plan.indices.len();
        for &i in &port.indices {
            plan.indices.push(i);
            plan.scales.push(1.);
            plan.magnetic.push(false);
        }
        plan.zero_start = plan.indices.len();
        for &i in &port.zero_indices {
            plan.indices.push(i);
            plan.scales.push(1.);
            plan.magnetic.push(false);
        }
        Ok(plan)
    }

    fn register(
        &mut self,
        mesh: &PhysicalMesh,
        keys: &mut HashMap<(bool, usize, [usize; 3]), usize>,
        magnetic: bool,
        c: usize,
        g: [usize; 3],
    ) -> Result<usize, Error> {
        let key = (magnetic, c, g);
        if let Some(&i) = keys.get(&key) {
            return Ok(i);
        }
        let gi = g.map(|x| x as i32);
        let index = if magnetic {
            mesh.layout.magnetic_index(c, gi)
        } else {
            mesh.layout.electric_index(c, gi)
        }
        .ok_or(Error::InvalidIndex)?;
        let scale = if magnetic {
            1. / (MU0 * mesh.sh[index])
        } else {
            mesh.ie[index]
        };
        if !scale.is_finite() || scale <= 0. {
            return Err(Error::InvalidCoefficient);
        }
        let i = self.indices.len();
        self.indices.push(index);
        self.scales.push(scale);
        self.magnetic.push(magnetic);
        keys.insert(key, i);
        Ok(i)
    }
}
