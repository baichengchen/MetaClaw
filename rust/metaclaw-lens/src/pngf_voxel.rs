//! Exact stepped-solid voxelization and dense admission for the dielectric
//! discrete-dipole PNGF path.
//!
//! Port of `voxelize_candidate` and `_dense_preflight` from
//! python/metaclaw_solvers/lens/pngf.py. Each tile of a transmissive
//! `dielectric_thickness` lens is partitioned into equal cuboids, ordered
//! y-tile-major / x-tile-minor and, inside a tile, x/y/z with z fastest
//! (`meshgrid(indexing="ij")`). Cells are represented by their centers and
//! equivalent-volume CM polarizability. There is no implicit refinement,
//! rounding, family substitution or reduction of lens, band or range.
//!
//! [`dense_preflight`] performs only count/byte arithmetic; it allocates no
//! dense matrix. Its rejection is returned unchanged; consulting the
//! uniform-lattice FFT route after a dense rejection is a separate follow-on
//! owner and is not performed here.
use crate::pngf_dense::{
    C0, MAX_BANK_BYTES, MAX_CACHE_BYTES, MAX_MATERIAL_CELL_PHASE, MAX_PROBES, MAX_VOXELS, METHOD,
    dense_estimate_bytes, general_format,
};
use crate::planar_weights::rotation_matrix;
use metaclaw_contracts::ApiError;
use num_complex::Complex64;
use serde_json::{Value, json};
use std::f64::consts::PI;

type Result<T> = std::result::Result<T, ApiError>;

fn admission(message: impl Into<String>) -> ApiError {
    ApiError::invalid(message)
}
fn real(value: Option<&Value>, name: &str) -> Result<f64> {
    value
        .and_then(Value::as_f64)
        .filter(|x| x.is_finite())
        .ok_or_else(|| admission(format!("{name} must be a finite number")))
}
fn index(value: Option<&Value>, name: &str) -> Result<usize> {
    value
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| admission(format!("{name} must be a nonnegative integer")))
}
fn reals<const N: usize>(value: Option<&Value>, name: &str) -> Result<[f64; N]> {
    let items = value
        .and_then(Value::as_array)
        .filter(|a| a.len() == N)
        .ok_or_else(|| admission(format!("{name} must contain {N} finite numbers")))?;
    let mut out = [0.0; N];
    for (slot, item) in out.iter_mut().zip(items) {
        *slot = real(Some(item), name)?;
    }
    Ok(out)
}

/// Typed voxel catalogue. `evidence` is the original geometry dictionary.
#[derive(Debug, Clone)]
pub struct VoxelGeometry {
    pub positions_m: Vec<[f64; 3]>,
    pub volumes_m3: Vec<f64>,
    pub permittivity: Vec<Complex64>,
    pub cell_sizes_m: Vec<[f64; 3]>,
    pub maximum_cell_aspect_ratio: f64,
    pub evidence: Value,
}

/// Original `voxelize_candidate(spec, candidate)`.
///
/// An empty `lenses` list returns no cells and evidence `{"voxel_count": 0}`.
pub fn voxelize_candidate(spec: &Value, candidate: &Value) -> Result<VoxelGeometry> {
    let solver = spec.get("solver").ok_or_else(|| admission("spec.solver is required"))?;
    let pitch = solver.get("voxel_size_m").and_then(Value::as_f64);
    let pitch = match pitch {
        Some(p) if p.is_finite() && p > 0.0 => p,
        _ => return Err(admission("voxel_size_m must be positive")),
    };
    let declared = match solver.get("max_voxels") {
        None => i128::try_from(MAX_VOXELS).unwrap_or(384),
        Some(v) => match (v.as_i64(), v.as_f64()) {
            (Some(n), _) => i128::from(n),
            (None, Some(x)) if x.is_finite() && x.abs() < 1e30 => x.trunc() as i128,
            _ => return Err(admission("solver.max_voxels must be a finite number")),
        },
    };
    let maximum = declared.min(i128::try_from(MAX_VOXELS).unwrap_or(384));
    let lower = reals::<3>(solver.get("domain_min_m"), "solver.domain_min_m")?;
    let upper = reals::<3>(solver.get("domain_max_m"), "solver.domain_max_m")?;
    let lenses = match candidate.get("lenses") {
        None | Some(Value::Null) => &[][..],
        Some(v) => v
            .as_array()
            .map(Vec::as_slice)
            .ok_or_else(|| admission("candidate.lenses must be a list"))?,
    };
    if lenses.is_empty() {
        return Ok(VoxelGeometry {
            positions_m: Vec::new(),
            volumes_m3: Vec::new(),
            permittivity: Vec::new(),
            cell_sizes_m: Vec::new(),
            maximum_cell_aspect_ratio: 1.0,
            evidence: json!({"voxel_count": 0}),
        });
    }
    let mut positions: Vec<[f64; 3]> = Vec::new();
    let mut volumes = Vec::new();
    let mut permittivity = Vec::new();
    let mut ratios: Vec<f64> = Vec::new();
    let mut cell_sizes: Vec<[f64; 3]> = Vec::new();
    for lens in lenses {
        if lens.get("family").and_then(Value::as_str) != Some("dielectric_thickness")
            || lens.get("interaction").and_then(Value::as_str) != Some("transmissive")
        {
            return Err(admission(
                "PNGF dielectric evaluation requires a realized transmissive thickness lens; no phase sheet or metal-backed substitution",
            ));
        }
        let shape = lens
            .get("grid_shape")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .ok_or_else(|| admission("lens.grid_shape must contain two integers"))?;
        let (nx, ny) = (index(shape.first(), "lens.grid_shape")?, index(shape.get(1), "lens.grid_shape")?);
        let [width, height] = reals::<2>(lens.get("size_m"), "lens.size_m")?;
        let thickness = lens
            .get("thickness_m")
            .and_then(Value::as_array)
            .filter(|a| Some(a.len()) == nx.checked_mul(ny))
            .ok_or_else(|| admission("lens.thickness_m must contain grid_shape[0]*grid_shape[1] values"))?;
        let material = lens.get("material").ok_or_else(|| admission("lens.material is required"))?;
        let epsilon_r = real(material.get("epsilon_r"), "material.epsilon_r")?;
        let loss_tangent = real(material.get("loss_tangent"), "material.loss_tangent")?;
        let eps = Complex64::new(epsilon_r, -(epsilon_r * loss_tangent));
        if !(1.0 <= eps.re && eps.re <= 4.0 && -1.0 <= eps.im && eps.im <= 0.0 && (eps - 1.0).norm() <= 3.0) {
            return Err(admission(
                "Volume PNGF only admits passive low-contrast dielectrics, Re(epsilon) from 1 to 4 and -1<=Im(epsilon)<=0",
            ));
        }
        let frequencies = spec
            .get("frequencies_Hz")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
            .ok_or_else(|| admission("spec.frequencies_Hz must be a nonempty list"))?;
        let mut highest = f64::NEG_INFINITY;
        for frequency in frequencies {
            highest = highest.max(real(Some(frequency), "frequencies_Hz")?);
        }
        let required = MAX_MATERIAL_CELL_PHASE * C0 / (2.0 * PI * highest * eps.sqrt().norm());
        if pitch > required * (1.0 + 1e-12) {
            return Err(admission(format!(
                "Requested voxel size {} m exceeds this material/band bound {} m. Set a finer explicit mesh; no resolution was changed.",
                general_format(pitch, 6),
                general_format(required, 6)
            )));
        }
        let transform = lens.get("transform").ok_or_else(|| admission("lens.transform is required"))?;
        let angles = match transform.get("rotation_deg") {
            None => [0.0; 3],
            value => reals::<3>(value, "transform.rotation_deg")?,
        };
        let rotation = rotation_matrix(angles)?;
        let origin = reals::<3>(transform.get("position_m"), "transform.position_m")?;
        let circle = lens.get("shape").and_then(Value::as_str) == Some("circle");
        let (nx_f, ny_f) = (nx as f64, ny as f64);
        for iy in 0..ny {
            for ix in 0..nx {
                let h = real(thickness.get(iy * nx + ix), "lens.thickness_m")?;
                if h <= 0.0 {
                    continue;
                }
                let (fx, fy) = (ix as f64, iy as f64);
                let center_x = (fx + 0.5) * width / nx_f - width / 2.0;
                let center_y = (fy + 0.5) * height / ny_f - height / 2.0;
                if circle
                    && (center_x / (width / 2.0)).powi(2) + (center_y / (height / 2.0)).powi(2) > 1.0
                {
                    continue;
                }
                let dimensions = [width / nx_f, height / ny_f, h];
                let mut subdivisions = [1u64; 3];
                for (slot, d) in subdivisions.iter_mut().zip(dimensions) {
                    let raw = (d / pitch - 1e-10).ceil();
                    *slot = if raw >= 1.0 {
                        if raw < 1e18 { raw as u64 } else { u64::MAX }
                    } else {
                        1
                    };
                }
                let count = subdivisions.iter().fold(1u128, |a, n| a.saturating_mul(u128::from(*n)));
                let reach = i128::try_from(positions.len()).unwrap_or(i128::MAX)
                    .saturating_add(i128::try_from(count).unwrap_or(i128::MAX));
                if reach > maximum {
                    return Err(admission(format!(
                        "Physical lens requires more than {maximum} volume cells (next tile reaches {reach}); increase compute capability or explicitly choose a smaller physical example. No lens, band or range was reduced."
                    )));
                }
                let n = subdivisions.map(|v| v as f64);
                let sizes = [dimensions[0] / n[0], dimensions[1] / n[1], dimensions[2] / n[2]];
                let largest = sizes.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let smallest = sizes.iter().copied().fold(f64::INFINITY, f64::min);
                let ratio = largest / smallest;
                if ratio > 1.5 + 1e-10 {
                    return Err(admission(
                        "Volume cells have aspect ratio above 1.5; select a finer isotropic mesh compatible with the physical thickness",
                    ));
                }
                let corner = [fx * width / nx_f - width / 2.0, fy * height / ny_f - height / 2.0, 0.0];
                let half: [f64; 3] = std::array::from_fn(|j| {
                    0.5 * rotation[j][0].abs() * sizes[0]
                        + 0.5 * rotation[j][1].abs() * sizes[1]
                        + 0.5 * rotation[j][2].abs() * sizes[2]
                });
                let volume = sizes[0] * sizes[1] * sizes[2];
                let mut tile = Vec::new();
                for a in 0..subdivisions[0] {
                    for b in 0..subdivisions[1] {
                        for c in 0..subdivisions[2] {
                            let local = [
                                (a as f64 + 0.5) * dimensions[0] / n[0] + corner[0],
                                (b as f64 + 0.5) * dimensions[1] / n[1] + corner[1],
                                (c as f64 + 0.5) * dimensions[2] / n[2] + corner[2],
                            ];
                            let world: [f64; 3] = std::array::from_fn(|j| {
                                local[0] * rotation[j][0] + local[1] * rotation[j][1] + local[2] * rotation[j][2]
                                    + origin[j]
                            });
                            tile.push(world);
                        }
                    }
                }
                let outside = tile.iter().any(|w| {
                    (0..3).any(|j| w[j] - half[j] < lower[j] - 1e-12 || w[j] + half[j] > upper[j] + 1e-12)
                });
                if outside {
                    return Err(admission(
                        "Physical lens extends outside the explicitly bounded full-wave domain; update domain bounds",
                    ));
                }
                let cells = tile.len();
                positions.extend(tile);
                volumes.extend(std::iter::repeat_n(volume, cells));
                permittivity.extend(std::iter::repeat_n(eps, cells));
                ratios.extend(std::iter::repeat_n(ratio, cells));
                cell_sizes.extend(std::iter::repeat_n(sizes, cells));
            }
        }
    }
    let maximum_cell_aspect_ratio = if ratios.is_empty() {
        1.0
    } else {
        ratios.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    };
    let evidence = json!({
        "voxel_count": positions.len(),
        "requested_voxel_size_m": pitch,
        "maximum_cell_aspect_ratio": maximum_cell_aspect_ratio,
        "voxel_representation": "Exact stepped-solid cell volumes; equivalent-volume isotropic dipole quadrature",
        "positions_m": positions,
        "cell_sizes_m": cell_sizes,
        "volumes_m3": volumes,
        "material_epsilon_real": permittivity.iter().map(|e| e.re).collect::<Vec<_>>(),
        "material_epsilon_imag": permittivity.iter().map(|e| e.im).collect::<Vec<_>>(),
    });
    Ok(VoxelGeometry {
        positions_m: positions,
        volumes_m3: volumes,
        permittivity,
        cell_sizes_m: cell_sizes,
        maximum_cell_aspect_ratio,
        evidence,
    })
}

/// Dense-route admission result; `evidence` is the original dictionary.
#[derive(Debug, Clone)]
pub struct DensePreflight {
    pub admissible: bool,
    pub reason: Option<String>,
    pub evidence: Value,
}

fn aperture_elements(aperture: Option<&Value>, side: &str) -> Result<u128> {
    let aperture = aperture.ok_or_else(|| admission(format!("spec.{side} is required")))?;
    let count = |position: usize| -> Result<u128> {
        aperture
            .get("counts")
            .and_then(|c| c.get(position))
            .and_then(Value::as_u64)
            .map(u128::from)
            .ok_or_else(|| admission(format!("{side}.counts must contain nonnegative integers")))
    };
    match aperture.get("kind").and_then(Value::as_str) {
        Some("custom") => aperture
            .get("elements")
            .and_then(Value::as_array)
            .map(|e| e.len() as u128)
            .ok_or_else(|| admission(format!("{side}.elements must be a list"))),
        Some("single") => Ok(1),
        Some("ula") => count(0),
        Some(_) => Ok(count(0)?.saturating_mul(count(1)?)),
        None => Err(admission(format!("{side}.kind is required"))),
    }
}

fn dense_checked(spec: &Value, candidate: &Value, observation_count: Option<usize>) -> Result<Value> {
    let geometry = voxelize_candidate(spec, candidate)?;
    let count = geometry.positions_m.len();
    let estimate = dense_estimate_bytes(count).ok_or_else(|| admission("Dense estimate overflows"))?;
    let megabytes = spec.get("optimization").and_then(|o| o.get("max_memory_mb"));
    let memory: i128 = match megabytes {
        None => 512 * 1024 * 1024,
        Some(v) => match (v.as_i64(), v.as_f64()) {
            (Some(n), _) => i128::from(n) * 1024 * 1024,
            (None, Some(x)) if x.is_finite() => (x * 1_048_576.0).trunc() as i128,
            _ => return Err(admission("optimization.max_memory_mb must be a finite number")),
        },
    };
    let points: u128 = match observation_count {
        Some(n) => n as u128,
        None => {
            let shape = spec
                .get("observation")
                .and_then(|o| o.get("grid_shape"))
                .and_then(Value::as_array)
                .ok_or_else(|| admission("spec.observation.grid_shape is required"))?;
            let mut product = 1u128;
            for value in shape {
                let n = value
                    .as_u64()
                    .ok_or_else(|| admission("observation.grid_shape must contain nonnegative integers"))?;
                product = product.saturating_mul(u128::from(n));
            }
            product
        }
    };
    if points > MAX_PROBES as u128 {
        return Err(admission(format!(
            "Requested {points} field observations exceed the {MAX_PROBES}-point bounded slice; no points were dropped"
        )));
    }
    let sources = aperture_elements(spec.get("tx"), "tx")?.saturating_add(aperture_elements(spec.get("rx"), "rx")?);
    let workspace = (count as u128 + points).saturating_mul(6 * 3 * 16).saturating_mul(sources);
    let total = u128::from(estimate)
        .saturating_add(u128::from(MAX_CACHE_BYTES))
        .saturating_add(workspace);
    if estimate > MAX_BANK_BYTES || i128::try_from(total).map_or(true, |t| t > memory) {
        return Err(admission(format!(
            "Estimated dense solve, source bases and bounded cache require {total} bytes, above the supplied {memory}-byte budget or dense solver cap"
        )));
    }
    let length = |key: &str| -> Result<usize> {
        spec.get(key)
            .and_then(Value::as_array)
            .map(Vec::len)
            .ok_or_else(|| admission(format!("spec.{key} must be a list")))
    };
    Ok(json!({
        "admissible": true, "method": METHOD, "voxel_count": count,
        "dense_peak_bytes_per_frequency": estimate, "observation_count": points as u64,
        "cache_resident_byte_limit": MAX_CACHE_BYTES,
        "source_basis_columns": sources as u64, "source_basis_workspace_bytes": workspace as u64,
        "total_working_estimate_bytes": total as u64,
        "frequency_count": length("frequencies_Hz")?, "beam_count": length("beams")?,
        "complex_field_bytes_per_state": points as u64 * 3 * 16 * 4,
        "factorization_complexity": format!("O(({})^3) per physical material/frequency", 3 * count),
        "range_changes_physical_bank": false, "native_yee_preparation": false,
        "maximum_cell_aspect_ratio": geometry.maximum_cell_aspect_ratio,
    }))
}

/// Original `_dense_preflight`: voxelization and bounded count/byte arithmetic
/// before any dense allocation. A rejection keeps the original reason so a
/// future explicit FFT fallback can consult it; none is consulted here.
pub fn dense_preflight(spec: &Value, candidate: &Value, observation_count: Option<usize>) -> DensePreflight {
    match dense_checked(spec, candidate, observation_count) {
        Ok(evidence) => DensePreflight { admissible: true, reason: None, evidence },
        Err(error) => DensePreflight {
            admissible: false,
            reason: Some(error.message.clone()),
            evidence: json!({
                "admissible": false, "method": METHOD, "reason": error.message,
                "max_voxels": MAX_VOXELS, "native_yee_preparation": false,
            }),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene(thickness: Value, shape: &str) -> (Value, Value) {
        let spec = json!({
            "frequencies_Hz": [63e9], "beams": [{}],
            "solver": {"voxel_size_m": 1e-4, "max_voxels": 384,
                       "domain_min_m": [-0.002, -0.002, 0.009], "domain_max_m": [0.002, 0.002, 0.012]},
            "observation": {"grid_shape": [5, 7]},
            "tx": {"kind": "single"}, "rx": {"kind": "planar", "counts": [2, 2]},
        });
        let candidate = json!({"id": "c", "lenses": [{
            "family": "dielectric_thickness", "interaction": "transmissive", "shape": shape,
            "grid_shape": [2, 1], "size_m": [0.0004, 0.0002], "thickness_m": thickness,
            "material": {"epsilon_r": 2.57, "loss_tangent": 0.015},
            "transform": {"position_m": [0.0, 0.0, 0.01], "rotation_deg": [0.0, 0.0, 0.0]},
        }]});
        (spec, candidate)
    }

    #[test]
    fn tiles_subdivide_in_original_order_with_exact_volumes() {
        let (spec, candidate) = scene(json!([0.0002, 0.0001]), "rectangle");
        let geometry = voxelize_candidate(&spec, &candidate).unwrap();
        assert_eq!(geometry.positions_m.len(), 2 * 2 * 2 + 2 * 2);
        assert_eq!(geometry.evidence["voxel_count"], 12);
        let first = geometry.positions_m[0];
        assert!((first[0] + 0.00015).abs() < 1e-15 && (first[1] + 0.00005).abs() < 1e-15);
        assert!((first[2] - 0.01005).abs() < 1e-15);
        assert!((geometry.positions_m[1][2] - 0.01015).abs() < 1e-15);
        assert!(geometry.volumes_m3.iter().all(|v| (v - 1e-12).abs() < 1e-27));
        assert_eq!(geometry.permittivity[0], Complex64::new(2.57, -(2.57 * 0.015)));
        let report = dense_preflight(&spec, &candidate, None);
        assert!(report.admissible, "{:?}", report.reason);
        assert_eq!(report.evidence["observation_count"], 35);
        assert_eq!(report.evidence["source_basis_columns"], 5);
    }

    #[test]
    fn empty_circle_domain_ratio_phase_and_count_rules() {
        let (spec, mut candidate) = scene(json!([0.0002, 0.0001]), "rectangle");
        candidate["lenses"] = json!([]);
        let empty = voxelize_candidate(&spec, &candidate).unwrap();
        assert_eq!(empty.evidence, json!({"voxel_count": 0}));
        assert!(dense_preflight(&spec, &candidate, Some(1)).admissible);
        // 4x4 tiles: the four corner centers lie at normalized radius^2 1.125.
        for (shape, cells) in [("circle", 48), ("rectangle", 64)] {
            let (spec, mut candidate) = scene(json!([]), shape);
            let lens = &mut candidate["lenses"][0];
            lens["grid_shape"] = json!([4, 4]);
            lens["size_m"] = json!([0.0008, 0.0008]);
            lens["thickness_m"] = json!(vec![0.0001; 16]);
            assert_eq!(voxelize_candidate(&spec, &candidate).unwrap().positions_m.len(), cells);
        }
        let (mut spec, candidate) = scene(json!([0.0002, 0.0001]), "rectangle");
        spec["solver"]["domain_max_m"][2] = json!(0.0101);
        let error = voxelize_candidate(&spec, &candidate).unwrap_err();
        assert!(error.message.contains("outside"));
        let (spec, candidate) = scene(json!([0.00011, 0.0001]), "rectangle");
        let error = voxelize_candidate(&spec, &candidate).unwrap_err();
        assert!(error.message.contains("aspect ratio"));
        let (mut spec, candidate) = scene(json!([0.0002, 0.0001]), "rectangle");
        spec["solver"]["voxel_size_m"] = json!(0.001);
        let error = voxelize_candidate(&spec, &candidate).unwrap_err();
        assert!(error.message.contains("material/band bound"), "{}", error.message);
        let (mut spec, candidate) = scene(json!([0.0002, 0.0001]), "rectangle");
        spec["solver"]["max_voxels"] = json!(10);
        let rejected = dense_preflight(&spec, &candidate, None);
        assert!(!rejected.admissible);
        assert!(rejected.reason.unwrap().contains("next tile reaches 12"));
        let (spec, candidate) = scene(json!([0.0002, 0.0001]), "rectangle");
        let rejected = dense_preflight(&spec, &candidate, Some(MAX_PROBES + 1));
        assert!(rejected.reason.unwrap().contains("no points were dropped"));
        let (spec, mut candidate) = scene(json!([0.0002, 0.0001]), "rectangle");
        candidate["lenses"][0]["family"] = json!("reflective");
        assert!(voxelize_candidate(&spec, &candidate).unwrap_err().message.contains("no phase sheet"));
    }
}
