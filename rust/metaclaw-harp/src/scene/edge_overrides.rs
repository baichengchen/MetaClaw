//! Sparse preparation-only overrides. Runtime uses the original dense metrics.
use super::{Result, geometry};
use crate::{grid::Layout, physical::PhysicalMesh};
use serde_json::Value;
use std::collections::BTreeSet;

#[derive(Clone)]
pub(super) struct Overrides {
    pec: Vec<[i32; 4]>,
    mass: Vec<([i32; 4], f64)>,
    sh: Vec<([i32; 4], f64)>,
    pub(super) certified: bool,
}

fn check_count(n: usize) -> Result<()> {
    if n > 4_194_304 {
        return Err("edge_overrides: more than 4194304 entries".into());
    }
    Ok(())
}

fn coordinates(value: &Value) -> Result<Vec<[i32; 4]>> {
    value
        .as_array()
        .ok_or("edge_overrides: list lengths differ")?
        .iter()
        .map(|row| {
            let row = row
                .as_array()
                .filter(|a| a.len() == 4)
                .ok_or("edge_overrides: index outside native storage")?;
            let mut q = [0; 4];
            for (out, value) in q.iter_mut().zip(row) {
                *out = value
                    .as_u64()
                    .and_then(|v| i32::try_from(v).ok())
                    .ok_or("edge_overrides: index outside native storage")?;
            }
            if q[0] >= 3 {
                return Err("edge_overrides: index outside native storage".into());
            }
            Ok(q)
        })
        .collect()
}

fn weighted(
    value: &Value,
    keys: [&str; 2],
    max: f64,
    message: &str,
) -> Result<Vec<([i32; 4], f64)>> {
    let indices = coordinates(&value[keys[0]])?;
    let weights = value[keys[1]]
        .as_array()
        .filter(|a| a.len() == indices.len())
        .ok_or("edge_overrides: list lengths differ")?;
    indices
        .into_iter()
        .zip(weights)
        .map(|(q, w)| {
            Ok((
                q,
                w.as_f64()
                    .filter(|v| (1. ..=max).contains(v))
                    .ok_or(message)?,
            ))
        })
        .collect()
}

fn index(layout: &Layout, q: [i32; 4], magnetic: bool) -> Result<usize> {
    let p = [q[1], q[2], q[3]];
    let c = q[0] as usize;
    (if magnetic {
        layout.magnetic_index(c, p)
    } else {
        layout.electric_index(c, p)
    })
    .ok_or_else(|| "edge_overrides: index outside native storage".into())
}

const CERTIFIED_LIMIT: f64 = 1.8;

/// Largest admitted `sh` scale `1 / sqrt(f_A_eff)`, i.e. `f_A_eff >= 0.0625`.
/// Owner Decision 112 (2026-12-04) widened it from 2 (`f_A_eff >= 0.25`) so
/// the conformal clamp of the generic rotated directions (3,1), (3,2), (4,1)
/// and (4,3), which needs up to 3.623, is admitted natively.
pub(crate) const MAX_SH_SCALE: f64 = 4.;

pub(crate) fn certified_bound(mesh: &PhysicalMesh) -> Result<f64> {
    let omega = crate::edge_hodge::omega_max(mesh)
        .map_err(|error| format!("edge_overrides: cannot certify the prepared mesh: {error}"))?;
    if !omega.is_finite() || omega < 0. {
        return Err("edge_overrides: nonfinite or negative certified curl bound".into());
    }
    Ok(omega)
}

pub(crate) fn clamp_certified_clock(proposed: f64, omega: f64) -> f64 {
    if proposed * omega <= CERTIFIED_LIMIT {
        return proposed;
    }
    let cap = CERTIFIED_LIMIT / omega;
    if cap * omega > CERTIFIED_LIMIT {
        cap.next_down()
    } else {
        cap
    }
}

pub(crate) fn check_certified_clock(mesh: &PhysicalMesh, dt: f64) -> Result<()> {
    if !(dt.is_finite() && dt > 0. && dt * certified_bound(mesh)? <= CERTIFIED_LIMIT) {
        return Err("edge_overrides: requested clock exceeds the certified curl bound".into());
    }
    Ok(())
}

impl Overrides {
    pub(super) fn entities(&self, layout: &Layout) -> Result<(BTreeSet<usize>, BTreeSet<usize>)> {
        let electric = self.pec.iter().copied().chain(self.mass.iter().map(|&(q, _)| q))
            .map(|q| index(layout, q, false)).collect::<Result<_>>()?;
        let magnetic = self.sh.iter().map(|&(q, _)| index(layout, q, true)).collect::<Result<_>>()?;
        Ok((electric, magnetic))
    }

    pub(super) fn parse(value: &Value) -> Result<Self> {
        let keys = ["pec_edges", "mass_scale_edges", "sh_scale_faces"];
        let certified = match value.get("face_clock") {
            None => false,
            Some(mode) if mode.as_str() == Some("certified") => true,
            Some(_) => return Err("edge_overrides: face_clock must be certified".into()),
        };
        if value["schema"] != "metaclaw.edge-overrides/1"
            || value.as_object().is_none_or(|obj| {
                obj.len() != 6 + usize::from(certified)
                    || obj.keys().any(|k| {
                        ![
                            "schema",
                            "pec_edges",
                            "mass_scale_edges",
                            "mass_scales",
                            "sh_scale_faces",
                            "sh_scales",
                            "face_clock",
                        ]
                        .contains(&k.as_str())
                    })
            })
        {
            return Err("edge_overrides: unknown schema".into());
        }
        check_count(
            keys.iter()
                .map(|k| value[*k].as_array().map_or(0, Vec::len))
                .sum::<usize>(),
        )?;
        let pec = coordinates(&value["pec_edges"])?;
        let mass = weighted(
            value,
            ["mass_scale_edges", "mass_scales"],
            20.,
            "edge_overrides: mass scale must be finite in [1, 20]",
        )?;
        let sh = weighted(
            value,
            ["sh_scale_faces", "sh_scales"],
            MAX_SH_SCALE,
            "edge_overrides: sh scale must be finite in [1, 4]",
        )?;
        let zero: BTreeSet<_> = pec.iter().copied().collect();
        let scaled: BTreeSet<_> = mass.iter().map(|(q, _)| *q).collect();
        let faces: BTreeSet<_> = sh.iter().map(|(q, _)| *q).collect();
        if zero.len() != pec.len() || scaled.len() != mass.len() || faces.len() != sh.len() {
            return Err("edge_overrides: duplicate entry".into());
        }
        if !zero.is_disjoint(&scaled) {
            return Err("edge_overrides: an edge is both PEC and scaled".into());
        }
        Ok(Self { pec, mass, sh, certified })
    }

    pub(super) fn apply(
        &self,
        mesh: &mut PhysicalMesh,
        source: &[geometry::Edge],
        dt: f64,
        defer_certificate: bool,
    ) -> Result<()> {
        let driven = source
            .iter()
            .map(|&q| geometry::index(&mesh.layout, q))
            .collect::<Result<BTreeSet<_>>>()?;
        let electric = |q| -> Result<usize> {
            let i = index(&mesh.layout, q, false)?;
            if driven.contains(&i) {
                return Err("edge_overrides: overlaps a driven port edge".into());
            }
            Ok(i)
        };
        if !self.certified {
            let max_sh = self.sh.iter().map(|(_, s)| *s).fold(1., f64::max);
            if dt * max_sh >= mesh.cfl_limit() {
                return Err("edge_overrides: requested clock exceeds the scaled CFL bound".into());
            }
        }
        for &q in &self.pec {
            mesh.pec[electric(q)?] = 1;
        }
        for &(q, m) in &self.mass {
            let i = electric(q)?;
            if mesh.pec[i] != 0 {
                return Err("edge_overrides: an edge is both PEC and scaled".into());
            }
            mesh.mass[i] *= m;
            mesh.ie[i] = 1. / mesh.mass[i].sqrt();
        }
        for &(q, s) in &self.sh {
            let i = index(&mesh.layout, q, true)?;
            if mesh.h_excluded[i] != 0 || mesh.sh[i] == 0. {
                return Err("edge_overrides: scaled H face lies inside a conductor".into());
            }
            mesh.sh[i] *= s;
        }
        if self.certified && !defer_certificate {
            check_certified_clock(mesh, dt)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn uniform_mesh() -> PhysicalMesh {
        PhysicalMesh::compile_with(
            std::array::from_fn(|_| (0..=6).map(|i| i as f64 * 0.001).collect()),
            &[],
            &[],
            &[],
            false,
        )
        .unwrap()
    }

    #[test]
    fn face_clock_clamp_engages_when_synthetic_mesh_exceeds_limit() {
        let mut mesh = uniform_mesh();
        for scale in &mut mesh.sh {
            *scale *= 2.;
        }
        let proposed = 0.8 * mesh.cfl_limit();
        let omega = certified_bound(&mesh).unwrap();
        assert!(omega * proposed > 1.8);
        let dt = clamp_certified_clock(proposed, omega);
        assert!(dt < proposed && omega * dt <= 1.8);
        assert!(omega * dt.next_up() > 1.8);
        check_certified_clock(&mesh, dt).unwrap();
    }

    #[test]
    fn face_clock_guard_accepts_certified_clock_and_refuses_uncertified_clock() {
        let mut value = json!({"schema":"metaclaw.edge-overrides/1","pec_edges":[],
            "mass_scale_edges":[],"mass_scales":[],"sh_scale_faces":[[0,2,2,2]],"sh_scales":[2.]});
        let mut mesh = uniform_mesh();
        let dt = mesh.cfl_limit() * 0.55;
        assert_eq!(
            Overrides::parse(&value).unwrap().apply(&mut mesh, &[], dt, false).unwrap_err(),
            "edge_overrides: requested clock exceeds the scaled CFL bound"
        );
        value["face_clock"] = json!("certified");
        let overrides = Overrides::parse(&value).unwrap();
        overrides.apply(&mut mesh, &[], dt, false).unwrap();
        let mut mesh = uniform_mesh();
        let unsafe_dt = mesh.cfl_limit() * 0.99;
        assert_eq!(
            overrides.apply(&mut mesh, &[], unsafe_dt, false).unwrap_err(),
            "edge_overrides: requested clock exceeds the certified curl bound"
        );
    }

    #[test]
    fn sh_scale_range_admits_four_and_refuses_above() {
        let value = |s: f64| {
            json!({"schema":"metaclaw.edge-overrides/1","pec_edges":[],
                "mass_scale_edges":[],"mass_scales":[],"sh_scale_faces":[[2,2,2,2]],"sh_scales":[s]})
        };
        assert_eq!(MAX_SH_SCALE, 4.);
        for s in [1., 2., 2.01, 3.623, 4.] {
            assert_eq!(Overrides::parse(&value(s)).unwrap().sh, vec![([2, 2, 2, 2], s)]);
        }
        for s in [0.99, 4f64.next_up(), 4.01, f64::INFINITY] {
            assert_eq!(
                Overrides::parse(&value(s)).err().unwrap(),
                "edge_overrides: sh scale must be finite in [1, 4]"
            );
        }
    }

    #[test]
    fn count_and_excluded_face_guards() {
        assert!(check_count(4_194_304).is_ok());
        assert_eq!(
            check_count(4_194_305).unwrap_err(),
            "edge_overrides: more than 4194304 entries"
        );
        let q = [0, 2, 2, 2];
        let mut mesh = PhysicalMesh::compile_with(
            std::array::from_fn(|_| (0..=6).map(|i| i as f64 * 0.001).collect()),
            &[],
            &[],
            &[],
            false,
        )
        .unwrap();
        let face = index(&mesh.layout, q, true).unwrap();
        mesh.h_excluded[face] = 1;
        let value = json!({"schema":"metaclaw.edge-overrides/1","pec_edges":[],
            "mass_scale_edges":[],"mass_scales":[],"sh_scale_faces":[q],"sh_scales":[1.1]});
        let dt = mesh.cfl_limit() * 0.8;
        assert_eq!(
            Overrides::parse(&value)
                .unwrap()
                .apply(&mut mesh, &[], dt, false)
                .unwrap_err(),
            "edge_overrides: scaled H face lies inside a conductor"
        );
    }
}
