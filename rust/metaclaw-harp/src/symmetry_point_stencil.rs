//! Constant-size physical stencil staging for experimental sampled symmetry.
//! Calls unchanged native FP64 kernels; no alternative Maxwell recurrence.
use crate::{
    Error, Layout,
    float64::{CellUpdate, Coefficients, update_e_cell, update_h_cell},
    physical::sampler64::PhysicalSampler64,
    tiled_grid::{Field, GlobalYee64},
    yee_transport64::AxisCpml64,
};
pub(crate) struct PointStencil {
    layout: Layout,
    grid: GlobalYee64,
    input: [f64; 108],
    widths: [f64; 9],
    ie: [f64; 36],
    sh: [f64; 108],
    ca: [f64; 36],
    cb: [f64; 36],
    pec: [u8; 36],
    profiles: [f64; 63],
}
/// Compact immutable coefficients extracted from the unchanged point staging.
#[derive(Clone, Copy)]
pub(crate) struct PreparedPoint {
    component: usize,
    widths: [f64; 9],
    neighbor_metric: [f64; 4],
    own: [f64; 3],
    profiles: [[f64; 3]; 2],
}
impl PreparedPoint {
    pub(crate) fn bit_key(&self) -> [u64; 23] {
        let mut key = [0; 23];
        key[0] = self.component as u64;
        for (i, v) in self
            .widths
            .iter()
            .chain(&self.neighbor_metric)
            .chain(&self.own)
            .chain(self.profiles.iter().flatten())
            .enumerate()
        {
            key[i + 1] = v.to_bits();
        }
        key
    }
}
impl PointStencil {
    pub(crate) fn new() -> Result<Self, Error> {
        Ok(Self {
            layout: Layout::new([3; 3])?,
            grid: GlobalYee64::new([3; 3])?,
            input: [0.; 108],
            widths: [1.; 9],
            ie: [1.; 36],
            sh: [1.; 108],
            ca: [1.; 36],
            cb: [1.; 36],
            pec: [0; 36],
            profiles: [0.; 63],
        })
    }
    pub(crate) fn prepare(
        &mut self,
        sampler: &PhysicalSampler64<'_>,
        profiles: &AxisCpml64,
        dt: f64,
        field: Field,
        component: usize,
        point: [u64; 3],
    ) -> Result<PreparedPoint, Error> {
        self.update(
            sampler,
            profiles,
            dt,
            field,
            component,
            point,
            0.,
            [0.; 2],
            |_, _, _| Ok(0.),
        )?;
        let i = self
            .grid
            .index(field, component, [1; 3])
            .ok_or(Error::InvalidIndex)? as usize;
        let reads = self
            .grid
            .curl_sources(field, i as u64)
            .ok_or(Error::InvalidIndex)?;
        let neighbor_metric = core::array::from_fn(|j| {
            let k = reads[j].unwrap().index as usize;
            if field == Field::Electric {
                self.sh[k]
            } else {
                self.ie[k]
            }
        });
        let mut rows = [[0.; 3]; 2];
        for (t, a) in (0..3).filter(|&a| a != component).enumerate() {
            let row = self.layout.profile_row(a, 1, field == Field::Electric);
            rows[t].copy_from_slice(&self.profiles[3 * row..3 * row + 3]);
        }
        // Canonicalize only entries the native kernel never reads for this
        // component/field; relevant floating coefficients retain their bits.
        let mut widths = [1.; 9];
        for a in (0..3).filter(|&a| a != component) {
            let offset = self.layout.v[28 + a] as usize;
            widths[offset + 1] = self.widths[offset + 1];
            if field == Field::Electric {
                widths[offset] = self.widths[offset];
            }
        }
        Ok(PreparedPoint {
            component,
            widths,
            neighbor_metric,
            own: if field == Field::Electric {
                [self.ie[i], self.ca[i], self.cb[i]]
            } else {
                [self.sh[i], 0., 0.]
            },
            profiles: rows,
        })
    }
    pub(crate) fn apply_prepared(
        &mut self,
        p: &PreparedPoint,
        field: Field,
        dt: f64,
        input: [f64; 4],
        old: f64,
        history: [f64; 2],
    ) -> Result<CellUpdate, Error> {
        let i = self
            .grid
            .index(field, p.component, [1; 3])
            .ok_or(Error::InvalidIndex)? as usize;
        let reads = self
            .grid
            .curl_sources(field, i as u64)
            .ok_or(Error::InvalidIndex)?;
        for j in 0..4 {
            let k = reads[j].ok_or(Error::InvalidIndex)?.index as usize;
            self.input[k] = input[j];
            if field == Field::Electric {
                self.sh[k] = p.neighbor_metric[j]
            } else {
                self.ie[k] = p.neighbor_metric[j]
            }
        }
        self.widths = p.widths;
        for (t, a) in (0..3).filter(|&a| a != p.component).enumerate() {
            let row = self.layout.profile_row(a, 1, field == Field::Electric);
            self.profiles[3 * row..3 * row + 3].copy_from_slice(&p.profiles[t]);
        }
        if field == Field::Electric {
            self.ie[i] = p.own[0];
            self.ca[i] = p.own[1];
            self.cb[i] = p.own[2];
        } else {
            self.sh[i] = p.own[0];
        }
        let coeff = Coefficients {
            widths: &self.widths,
            sh: &self.sh,
            ie: &self.ie,
            ca: &self.ca,
            cb: &self.cb,
            profiles: &self.profiles,
            pec: &self.pec,
        };
        let out = if field == Field::Electric {
            update_e_cell(i, &self.layout, &coeff, &self.input, old, history)
        } else {
            update_h_cell(i, &self.layout, dt, &coeff, &self.input, old, history)
        };
        if !out.value.is_finite() || out.history.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(out)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update(
        &mut self,
        sampler: &PhysicalSampler64<'_>,
        profiles: &AxisCpml64,
        dt: f64,
        field: Field,
        component: usize,
        point: [u64; 3],
        old: f64,
        history: [f64; 2],
        mut read: impl FnMut(Field, usize, [u64; 3]) -> Result<f64, Error>,
    ) -> Result<CellUpdate, Error> {
        let global = sampler.layout();
        let gi = global
            .index(field, component, point)
            .ok_or(Error::InvalidIndex)?;
        let li = self
            .grid
            .index(field, component, [1; 3])
            .ok_or(Error::InvalidIndex)?;
        let reads = global.curl_sources(field, gi).ok_or(Error::InvalidIndex)?;
        let local = self
            .grid
            .curl_sources(field, li)
            .ok_or(Error::InvalidIndex)?;
        for j in 0..4 {
            let index = local[j].ok_or(Error::InvalidIndex)?.index as usize;
            if let Some(r) = reads[j] {
                self.input[index] = read(field.opposite(), r.component, r.point)?;
                if field == Field::Electric {
                    self.sh[index] = sampler.magnetic(r.component, r.point)?;
                } else {
                    self.ie[index] = sampler.electric(r.component, r.point)?.ie;
                }
            } else {
                self.input[index] = 0.;
                if field == Field::Electric {
                    self.sh[index] = 1.;
                } else {
                    self.ie[index] = 1.;
                }
            }
        }
        for a in 0..3 {
            if a == component {
                continue;
            }
            let k = point[a] as usize;
            let axes = sampler.axes();
            let offset = self.layout.v[28 + a] as usize;
            self.widths[offset + 1] = axes[a][k + 1] - axes[a][k];
            if field == Field::Electric {
                self.widths[offset] = axes[a][k] - axes[a][k - 1];
            }
            let p = if field == Field::Electric {
                profiles.electric[a][k]
            } else {
                profiles.magnetic[a][k]
            };
            let row = self.layout.profile_row(a, 1, field == Field::Electric);
            self.profiles[3 * row..3 * row + 3].copy_from_slice(&p);
        }
        let index = li as usize;
        if field == Field::Electric {
            let m = sampler.electric(component, point)?;
            self.ie[index] = m.ie;
            self.ca[index] = (1. - 0.5 * dt * m.loss) / (1. + 0.5 * dt * m.loss);
            self.cb[index] = dt / (1. + 0.5 * dt * m.loss);
        } else {
            self.sh[index] = sampler.magnetic(component, point)?;
        }
        let coefficients = Coefficients {
            widths: &self.widths,
            sh: &self.sh,
            ie: &self.ie,
            ca: &self.ca,
            cb: &self.cb,
            profiles: &self.profiles,
            pec: &self.pec,
        };
        let result = if field == Field::Electric {
            update_e_cell(
                index,
                &self.layout,
                &coefficients,
                &self.input,
                old,
                history,
            )
        } else {
            update_h_cell(
                index,
                &self.layout,
                dt,
                &coefficients,
                &self.input,
                old,
                history,
            )
        };
        if !result.value.is_finite() || result.history.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physical::{
        CpmlSettings, HeightField, Material, PhysicalMesh, boundary64::exterior_cpml, cpml_profiles,
    };
    #[test]
    fn template_keys_preserve_every_floating_bit() {
        let p = PreparedPoint {
            component: 0,
            widths: [1.; 9],
            neighbor_metric: [1.; 4],
            own: [1.; 3],
            profiles: [[0.; 3]; 2],
        };
        let mut q = p;
        q.profiles[0][0] = -0.;
        assert_ne!(p.bit_key(), q.bit_key());
        let mut q = p;
        q.own[0] = f64::from_bits(1f64.to_bits() + 1);
        assert_ne!(p.bit_key(), q.bit_key());
        let mut q = p;
        q.component = 1;
        assert_ne!(p.bit_key(), q.bit_key());
    }
    #[test]
    fn constant_stencil_matches_full_native_all_components_and_boundaries() {
        let axes =
            core::array::from_fn(|_| (0..=8).map(|i| (i as f64 - 4.) * 0.001).collect::<Vec<_>>());
        let materials = [Material {
            id: "stencil PLA".into(),
            epsilon_r: [2.57; 3],
            mu_r: [1.; 3],
            sigma_s_m: 0.15,
        }];
        let heights = [HeightField {
            id: "steps".into(),
            material: 0,
            origin_m: [-0.001, -0.001, 0.],
            pitch_m: [0.001; 2],
            shape: [2; 2],
            heights_m: vec![0.001, 0.0015, 0.002, 0.0025],
        }];
        let mesh = PhysicalMesh::compile_with_height_fields(
            axes.clone(),
            &materials,
            &[],
            &[],
            &heights,
            true,
        )
        .unwrap();
        let sampler = PhysicalSampler64::new(&axes, &materials, &[], &heights, true).unwrap();
        let dt = 0.7 * mesh.cfl_limit();
        let settings = || CpmlSettings {
            reflection: 1e-8,
            kappa: 3.,
            alpha_rate: 0.,
            grading_order: 3.,
        };
        let flat = cpml_profiles(&mesh, dt, [[2; 2]; 3], settings()).unwrap();
        let profiles = exterior_cpml(&axes, dt, [[2; 2]; 3], settings()).unwrap();
        let ca = mesh
            .loss
            .iter()
            .map(|r| (1. - 0.5 * dt * r) / (1. + 0.5 * dt * r))
            .collect::<Vec<_>>();
        let cb = mesh
            .loss
            .iter()
            .map(|r| dt / (1. + 0.5 * dt * r))
            .collect::<Vec<_>>();
        let coefficients = Coefficients {
            widths: &mesh.widths,
            sh: &mesh.sh,
            ie: &mesh.ie,
            ca: &ca,
            cb: &cb,
            profiles: &flat,
            pec: &mesh.pec,
        };
        let fields = [
            (0..sampler.layout().count(Field::Electric))
                .map(|i| (i as f64 * 0.123).sin())
                .collect::<Vec<_>>(),
            (0..sampler.layout().count(Field::Magnetic))
                .map(|i| (i as f64 * 0.217).cos())
                .collect::<Vec<_>>(),
        ];
        let mut scratch = PointStencil::new().unwrap();
        for f in [Field::Electric, Field::Magnetic] {
            for i in 0..sampler.layout().count(f) {
                let (c, q) = sampler.layout().decode(f, i).unwrap();
                let old = 0.321;
                let history = [0.123, -0.456];
                let actual = scratch
                    .update(&sampler, &profiles, dt, f, c, q, old, history, |f, c, q| {
                        Ok(fields[usize::from(f == Field::Magnetic)]
                            [sampler.layout().index(f, c, q).unwrap() as usize])
                    })
                    .unwrap();
                let expected = if f == Field::Electric {
                    update_e_cell(
                        i as usize,
                        &mesh.layout,
                        &coefficients,
                        &fields[1],
                        old,
                        history,
                    )
                } else {
                    update_h_cell(
                        i as usize,
                        &mesh.layout,
                        dt,
                        &coefficients,
                        &fields[0],
                        old,
                        history,
                    )
                };
                assert_eq!(
                    actual.value.to_bits(),
                    expected.value.to_bits(),
                    "{f:?} component {c} at {q:?}"
                );
                assert_eq!(
                    actual.history.map(f64::to_bits),
                    expected.history.map(f64::to_bits)
                );
            }
        }
    }
}
