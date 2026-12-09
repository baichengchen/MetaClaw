//! Bounded frequency-domain field and PEC sheet-current sampling.
//!
//! These plans reuse the native sparse observer and its device-side DFT. No
//! time-domain field history is retained. Sheet currents use a two-point
//! one-sided extrapolation of each tangential H trace to the sheet, followed
//! by `J = n x (H_plus - H_minus)` with n along the positive normal axis.
//! This is second order on a smoothly graded grid, away from edge singularities.
use crate::physical::{Material, MetricSampler, PhysicalObserver, Solid};
use serde_json::{Value, json};

type Result<T> = core::result::Result<T, String>;

#[derive(Clone, Debug)]
struct FieldRegion {
    bounds: [f64; 6],
    stride: [usize; 3],
    components: Vec<usize>,
    max_bytes: usize,
}

#[derive(Clone, Debug)]
struct SheetRequest {
    conductor_ids: Vec<String>,
    max_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct ExportRequest {
    pub frequencies: Vec<f64>,
    field: Option<FieldRegion>,
    current: Option<SheetRequest>,
}

pub struct PreparedExports {
    pub observer: PhysicalObserver,
    /// Ranges are scalar rows; native DFT layout is [scalar, frequency].
    pub header: Value,
    pub frequencies: Vec<f64>,
    pub scalar_count: usize,
    pub estimated_output_bytes: usize,
}

fn exact_keys(v: &Value, required: &[&str], optional: &[&str]) -> Result<()> {
    let map = v.as_object().ok_or("export request must be an object")?;
    if required.iter().any(|k| !map.contains_key(*k))
        || map
            .keys()
            .any(|k| !required.contains(&k.as_str()) && !optional.contains(&k.as_str()))
    {
        return Err("export request has missing or unsupported keys".into());
    }
    Ok(())
}

fn cap(v: &Value) -> Result<usize> {
    let n = v.as_u64().and_then(|n| usize::try_from(n).ok());
    match n {
        Some(n) if n > 0 && n <= 512 * 1024 * 1024 => Ok(n),
        _ => Err("export max_bytes must be between 1 and 536870912".into()),
    }
}

fn frequency_list(v: &Value, rf: &[f64]) -> Result<Vec<f64>> {
    let a = v
        .as_array()
        .ok_or("export frequencies_hz must be an array")?;
    let frequencies: Vec<f64> = a
        .iter()
        .map(|x| x.as_f64().ok_or("invalid export frequency"))
        .collect::<core::result::Result<_, _>>()?;
    if frequencies.is_empty() || frequencies != rf {
        return Err("export frequencies_hz must equal the scene RF frequency roster".into());
    }
    Ok(frequencies)
}

/// Parse independently of mesh allocation. Omitted settings preserve the old route.
pub fn parse_requests(settings: &Value, rf: &[f64]) -> Result<Option<ExportRequest>> {
    let mut frequencies = Vec::new();
    let field = settings
        .get("field_export")
        .map(|v| -> Result<FieldRegion> {
            exact_keys(
                v,
                &["frequencies_hz", "max_bytes", "bounds_m", "components"],
                &["stride"],
            )?;
            frequencies = frequency_list(&v["frequencies_hz"], rf)?;
            let b = v["bounds_m"]
                .as_array()
                .ok_or("field_export bounds_m must contain six numbers")?;
            if b.len() != 6 {
                return Err("field_export bounds_m must contain six numbers".into());
            }
            let mut bounds = [0.; 6];
            for i in 0..6 {
                bounds[i] = b[i]
                    .as_f64()
                    .filter(|x| x.is_finite())
                    .ok_or("field_export bounds must be finite")?;
            }
            if (0..3).any(|a| bounds[2 * a] > bounds[2 * a + 1])
                || (0..3)
                    .filter(|&a| bounds[2 * a] == bounds[2 * a + 1])
                    .count()
                    > 1
            {
                return Err("field_export requires a bounded volume or plane".into());
            }
            let mut stride = [1; 3];
            if let Some(s) = v.get("stride") {
                let s = s
                    .as_array()
                    .filter(|a| a.len() == 3)
                    .ok_or("field_export stride must contain three positive integers")?;
                for a in 0..3 {
                    stride[a] = s[a]
                        .as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .filter(|&n| n > 0)
                        .ok_or("field_export stride must contain three positive integers")?;
                }
            }
            let names = ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"];
            let mut components = Vec::new();
            for name in v["components"]
                .as_array()
                .ok_or("field_export components must be an array")?
            {
                let c = names
                    .iter()
                    .position(|&n| name.as_str() == Some(n))
                    .ok_or("unsupported field_export component")?;
                if components.contains(&c) {
                    return Err("duplicate field_export component".into());
                }
                components.push(c);
            }
            if components.is_empty() {
                return Err("field_export requires at least one component".into());
            }
            Ok(FieldRegion {
                bounds,
                stride,
                components,
                max_bytes: cap(&v["max_bytes"])?,
            })
        })
        .transpose()?;
    let current = settings
        .get("surface_current")
        .map(|v| -> Result<SheetRequest> {
            exact_keys(v, &["frequencies_hz", "max_bytes", "conductor_ids"], &[])?;
            frequencies = frequency_list(&v["frequencies_hz"], rf)?;
            let mut ids = Vec::new();
            for item in v["conductor_ids"]
                .as_array()
                .ok_or("surface_current conductor_ids must be an array")?
            {
                let id = item
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or("invalid surface_current conductor id")?
                    .to_owned();
                if ids.contains(&id) {
                    return Err("duplicate surface_current conductor id".into());
                }
                ids.push(id);
            }
            if ids.is_empty() {
                return Err("surface_current requires at least one PEC sheet".into());
            }
            Ok(SheetRequest {
                conductor_ids: ids,
                max_bytes: cap(&v["max_bytes"])?,
            })
        })
        .transpose()?;
    Ok(
        (field.is_some() || current.is_some()).then_some(ExportRequest {
            frequencies,
            field,
            current,
        }),
    )
}

/// Concatenate CSR scalar rows without changing the arithmetic within each row.
pub fn append_observer(destination: &mut PhysicalObserver, source: &PhysicalObserver) {
    let base = destination.indices.len();
    destination
        .offsets
        .extend(source.offsets.iter().skip(1).map(|n| base + n));
    destination.indices.extend_from_slice(&source.indices);
    destination
        .coefficients
        .extend_from_slice(&source.coefficients);
    destination.magnetic.extend_from_slice(&source.magnetic);
}

pub fn empty_observer() -> PhysicalObserver {
    PhysicalObserver {
        offsets: vec![0],
        indices: Vec::new(),
        coefficients: Vec::new(),
        magnetic: Vec::new(),
    }
}

fn bounded_bytes(points: usize, scalars: usize, nf: usize, limit: usize) -> Result<usize> {
    // Complex FP64 payload, positions, and conservative pretty-printed JSON
    // allowances (including per-sheet headers and the raw normalization roster).
    let bytes = scalars
        .checked_mul(nf)
        .and_then(|v| v.checked_mul(16))
        .and_then(|v| points.checked_mul(1024).and_then(|p| v.checked_add(p)))
        .and_then(|v| nf.checked_mul(512).and_then(|f| v.checked_add(f)))
        .and_then(|v| v.checked_add(8192))
        .ok_or("export size overflow")?;
    if bytes > limit {
        return Err("requested export exceeds max_bytes".into());
    }
    Ok(bytes)
}

fn positions(
    region: &FieldRegion,
    axes: &[Vec<f64>; 3],
    nf: usize,
) -> Result<(Vec<[f64; 3]>, usize)> {
    let mut coordinates: [Vec<f64>; 3] = core::array::from_fn(|_| Vec::new());
    for a in 0..3 {
        let lo = region.bounds[2 * a];
        let hi = region.bounds[2 * a + 1];
        if lo < axes[a][0] || hi > *axes[a].last().unwrap() {
            return Err("field_export bounds exceed the grid".into());
        }
        if lo == hi {
            coordinates[a].push(lo);
        } else {
            coordinates[a] = axes[a]
                .windows(2)
                .map(|w| (w[0] + w[1]) / 2.)
                .filter(|x| *x >= lo && *x <= hi)
                .step_by(region.stride[a])
                .collect();
        }
        if coordinates[a].is_empty() {
            return Err("field_export region contains no samples".into());
        }
    }
    let count = coordinates
        .iter()
        .try_fold(1usize, |n, a| n.checked_mul(a.len()))
        .ok_or("export size overflow")?;
    let scalars = count
        .checked_mul(region.components.len())
        .ok_or("export size overflow")?;
    let bytes = bounded_bytes(count, scalars, nf, region.max_bytes)?;
    let mut points = Vec::with_capacity(count);
    for &x in &coordinates[0] {
        for &y in &coordinates[1] {
            for &z in &coordinates[2] {
                points.push([x, y, z]);
            }
        }
    }
    Ok((points, bytes))
}

fn grid_index(axis: &[f64], x: f64) -> Result<usize> {
    axis.iter()
        .position(|a| (*a - x).abs() <= crate::physical::GEOMETRY_COINCIDENCE_M)
        .ok_or("surface_current sheet must align with the Yee grid".into())
}

fn supports_touch(a: &[f64; 6], b: &[f64; 6]) -> bool {
    (0..3).all(|k| a[2 * k] <= b[2 * k + 1] && b[2 * k] <= a[2 * k + 1])
}

fn source_crosses_sheet(
    mesh: &MetricSampler<'_>,
    index: usize,
    sheet: &Solid,
    normal: usize,
) -> bool {
    let (component, q) = mesh.layout().decode(index, true);
    let axes = mesh.axes();
    let plane = sheet.bounds[2 * normal];
    let tolerance = crate::physical::GEOMETRY_COINCIDENCE_M;
    let position: [f64; 3] = core::array::from_fn(|a| axes[a][q[a] + usize::from(a != component)]);
    if normal == component {
        axes[normal][q[normal]] + tolerance < plane
            && plane + tolerance < axes[normal][q[normal] + 1]
            && (0..3)
                .filter(|&a| a != normal)
                .all(|a| sheet.bounds[2 * a] < position[a] && position[a] < sheet.bounds[2 * a + 1])
    } else {
        let other = 3 - normal - component;
        (position[normal] - plane).abs() <= tolerance
            && sheet.bounds[2 * other] < position[other]
            && position[other] < sheet.bounds[2 * other + 1]
            && axes[component][q[component]].max(sheet.bounds[2 * component])
                < axes[component][q[component] + 1].min(sheet.bounds[2 * component + 1])
    }
}

fn validate_pec_cell(
    mesh: &MetricSampler<'_>,
    normal: usize,
    tangents: [usize; 2],
    cell: [usize; 3],
) -> Result<()> {
    for component in tangents {
        let transverse = 3 - normal - component;
        for side in 0..=1 {
            let mut g = cell;
            g[transverse] += side;
            let index = mesh
                .layout()
                .electric_index(component, g.map(|i| i as i32))
                .ok_or("surface_current sheet tangential edge is outside the grid")?;
            if !mesh.electric(index).is_some_and(|v| v.pec) {
                return Err("surface_current requires PEC on every sheet tangential edge".into());
            }
        }
    }
    Ok(())
}

/// Sparse physical H at a point. A dielectric interface may coincide with the
/// sheet, but a one-sided interpolation/extrapolation cannot cross another one.
#[allow(clippy::too_many_arguments)]
fn h_sample(
    mesh: &MetricSampler<'_>,
    point: [f64; 3],
    component: usize,
    factor: f64,
    layers: [[usize; 2]; 3],
    other_conductors: &[&Solid],
    dielectrics: &[Solid],
    side_material: &mut Option<Option<usize>>,
    out: &mut PhysicalObserver,
) -> Result<()> {
    let axes = mesh.axes();
    let layout = mesh.layout();
    let mut choices = [[(0usize, 0.); 2]; 3];
    let mut counts = [0usize; 3];
    for a in 0..3 {
        let len = axes[a].len() - usize::from(a != component);
        let coord = |i: usize| {
            if a == component {
                axes[a][i]
            } else {
                (axes[a][i] + axes[a][i + 1]) / 2.
            }
        };
        if point[a] < coord(0) || point[a] > coord(len - 1) {
            return Err("surface_current stencil exceeds the grid".into());
        }
        let (mut lo, mut hi) = (0, len);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if coord(mid) <= point[a] {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let i = lo - 1;
        if point[a] == coord(i) {
            choices[a][0] = (i, 1.);
            counts[a] = 1;
        } else {
            let t = (point[a] - coord(i)) / (coord(i + 1) - coord(i));
            choices[a] = [(i, 1. - t), (i + 1, t)];
            counts[a] = 2;
        }
    }
    for &(x, wx) in &choices[0][..counts[0]] {
        for &(y, wy) in &choices[1][..counts[1]] {
            for &(z, wz) in &choices[2][..counts[2]] {
                let index = layout
                    .magnetic_index(component, [x as i32, y as i32, z as i32])
                    .ok_or("invalid current magnetic sample")?;
                let control = mesh.control(index, true);
                for a in 0..3 {
                    if control[2 * a] <= axes[a][layers[a][0]]
                        || control[2 * a + 1] >= axes[a][axes[a].len() - 1 - layers[a][1]]
                    {
                        return Err("surface_current stencil must stay outside the absorber".into());
                    }
                }
                if other_conductors
                    .iter()
                    .any(|s| supports_touch(&control, &s.bounds))
                {
                    return Err("surface_current stencil touches another conductor".into());
                }
                let mut material = None;
                for (j, solid) in dielectrics.iter().enumerate() {
                    if (0..3).all(|a| {
                        control[2 * a].max(solid.bounds[2 * a])
                            < control[2 * a + 1].min(solid.bounds[2 * a + 1])
                    }) {
                        if material.is_some()
                            || (0..3).any(|a| {
                                control[2 * a] < solid.bounds[2 * a]
                                    || control[2 * a + 1] > solid.bounds[2 * a + 1]
                            })
                        {
                            return Err(
                                "surface_current one-sided stencil crosses a dielectric interface"
                                    .into(),
                            );
                        }
                        material = Some(j);
                    }
                }
                if side_material.is_some_and(|prior| prior != material) {
                    return Err(
                        "surface_current one-sided stencil crosses a dielectric interface".into(),
                    );
                }
                *side_material = Some(material);
                let volume = (control[1] - control[0])
                    * (control[3] - control[2])
                    * (control[5] - control[4]);
                let scale = mesh
                    .magnetic(index)
                    .ok_or("missing current magnetic metric")?
                    / volume;
                out.indices.push(index);
                out.coefficients.push(factor * wx * wy * wz * scale);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_export(
    request: &ExportRequest,
    mesh: &MetricSampler<'_>,
    materials: &[Material],
    dielectrics: &[Solid],
    conductors: &[Solid],
    port_bounds: &[[f64; 6]],
    port_indices: &[usize],
    layers: [[usize; 2]; 3],
    profiles: &[f64],
) -> Result<PreparedExports> {
    let mut observer = empty_observer();
    let mut header = json!({"schema":"metaclaw.harp-frequency-exports/1","layout":"scalar-major, frequency-minor complex FP64 little-endian","frequencies_hz":request.frequencies,
        "field_dft":"dt*sum(field(t)*exp(-j*2*pi*f*t)); E=(n+1)dt, H=(n+1/2)dt","normalization":"raw pulse Fourier integral; divide by the same-run source_voltage DFT for response per drive volt","units":{"field_E":"V*s/m","field_H":"A*s/m","sheet_J":"A*s/m"}});
    let mut output_bytes = 0usize;
    if let Some(region) = &request.field {
        let (points, bytes) = positions(region, mesh.axes(), request.frequencies.len())?;
        output_bytes += bytes;
        for chunk in points.chunks(8192) {
            let rows = PhysicalObserver::compile_sampled(mesh,chunk,&region.components,materials,dielectrics,conductors,
                port_bounds,port_indices,layers,profiles).map_err(|_| "field_export support intersects a material interface, conductor, port or absorber")?;
            append_observer(&mut observer, &rows);
        }
        let names = ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"];
        header["field"] = json!({"scalar_offset":0,"scalar_count":observer.magnetic.len(),"points_m":points,"components":region.components.iter().map(|&c| names[c]).collect::<Vec<_>>(),"max_bytes":region.max_bytes,"estimated_output_bytes":bytes});
    }
    if let Some(current) = &request.current {
        let start = observer.magnetic.len();
        let mut sheets = Vec::new();
        let mut point_total = 0usize;
        // Admission and output-cap accounting precede allocation of sheet rows.
        let mut specifications = Vec::new();
        for id in &current.conductor_ids {
            let s = conductors
                .iter()
                .find(|s| &s.id == id)
                .ok_or("surface_current requires an active PEC sheet")?;
            let normals: Vec<usize> = (0..3)
                .filter(|&a| s.bounds[2 * a] == s.bounds[2 * a + 1])
                .collect();
            if normals.len() != 1 {
                return Err("surface_current supports zero-thickness PEC sheets only".into());
            }
            let n = normals[0];
            let limits: [[usize; 2]; 3] = core::array::from_fn(|a| {
                [
                    grid_index(&mesh.axes()[a], s.bounds[2 * a]).unwrap_or(usize::MAX),
                    grid_index(&mesh.axes()[a], s.bounds[2 * a + 1]).unwrap_or(usize::MAX),
                ]
            });
            if limits.iter().flatten().any(|&i| i == usize::MAX) {
                return Err("surface_current sheet must align with the Yee grid".into());
            }
            let k = limits[n][0];
            if k < 2 || k + 2 >= mesh.axes()[n].len() {
                return Err(
                    "surface_current requires two magnetic sample layers on both sides".into(),
                );
            }
            let t: Vec<usize> = (0..3).filter(|&a| a != n).collect();
            let count = (limits[t[0]][1] - limits[t[0]][0])
                .checked_mul(limits[t[1]][1] - limits[t[1]][0])
                .ok_or("export size overflow")?;
            point_total = point_total
                .checked_add(count)
                .ok_or("export size overflow")?;
            specifications.push((s, n, limits, [t[0], t[1]]));
        }
        let bytes = bounded_bytes(
            point_total,
            point_total.checked_mul(2).ok_or("export size overflow")?,
            request.frequencies.len(),
            current.max_bytes,
        )?;
        output_bytes = output_bytes
            .checked_add(bytes)
            .ok_or("export size overflow")?;
        for (sheet, n, limits, t) in specifications {
            let k = limits[n][0];
            let axis = &mesh.axes()[n];
            let plane = axis[k];
            let other: Vec<&Solid> = conductors.iter().filter(|s| s.id != sheet.id).collect();
            if port_indices
                .iter()
                .any(|&i| source_crosses_sheet(mesh, i, sheet, n))
            {
                return Err(
                    "surface_current sheet interior intersects a driven source edge".into(),
                );
            }
            let first = observer.magnetic.len();
            let mut points = Vec::new();
            for i in limits[t[0]][0]..limits[t[0]][1] {
                for j in limits[t[1]][0]..limits[t[1]][1] {
                    let mut cell = [0; 3];
                    cell[n] = k;
                    cell[t[0]] = i;
                    cell[t[1]] = j;
                    validate_pec_cell(mesh, n, t, cell)?;
                    let mut p = [0.; 3];
                    p[n] = plane;
                    p[t[0]] = (mesh.axes()[t[0]][i] + mesh.axes()[t[0]][i + 1]) / 2.;
                    p[t[1]] = (mesh.axes()[t[1]][j] + mesh.axes()[t[1]][j + 1]) / 2.;
                    points.push(p);
                    for &jc in &t {
                        let hc = 3 - n - jc;
                        let cross = if jc == (n + 1) % 3 { -1. } else { 1. };
                        for (near, far, jump) in [(k, k + 1, 1.), (k - 1, k - 2, -1.)] {
                            let mut side_material = None;
                            let x1 = (axis[near] + axis[near + 1]) / 2.;
                            let x2 = (axis[far] + axis[far + 1]) / 2.;
                            let w1 = (x2 - plane) / (x2 - x1);
                            let w2 = (plane - x1) / (x2 - x1);
                            for (x, w) in [(x1, w1), (x2, w2)] {
                                let mut hp = p;
                                hp[n] = x;
                                h_sample(
                                    mesh,
                                    hp,
                                    hc,
                                    cross * jump * w,
                                    layers,
                                    &other,
                                    dielectrics,
                                    &mut side_material,
                                    &mut observer,
                                )?;
                            }
                        }
                        observer.offsets.push(observer.indices.len());
                        observer.magnetic.push(true);
                    }
                }
            }
            sheets.push(json!({"conductor_id":sheet.id,"positive_normal_axis":n,"scalar_offset":first,"scalar_count":observer.magnetic.len()-first,"points_m":points,"components":t.map(|a| ["Jx","Jy","Jz"][a])}));
        }
        header["surface_current"] = json!({"scalar_offset":start,"scalar_count":observer.magnetic.len()-start,"sheets":sheets,"max_bytes":current.max_bytes,"estimated_output_bytes":bytes,"trace_rule":"two-point one-sided linear extrapolation to sheet; second order for piecewise smooth fields away from edges","admission":"actual tangential edges must be PEC; each one-sided trace stays in one dielectric region; source interior intersections refused, source endpoint contacts allowed","definition":"J = positive_axis_normal cross (H_plus - H_minus)"});
    }
    let scalar_count = observer.magnetic.len();
    header["scalar_count"] = json!(scalar_count);
    Ok(PreparedExports {
        observer,
        header,
        frequencies: request.frequencies.clone(),
        scalar_count,
        estimated_output_bytes: output_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cap_is_checked_before_region_cartesian_product() {
        let request=parse_requests(&json!({"field_export":{"frequencies_hz":[1e9],"max_bytes":4096,"bounds_m":[0.,10.,0.,10.,0.,10.],"components":["Ex"]}}),&[1e9]).unwrap().unwrap();
        let a: Vec<f64> = (0..=10).map(|n| n as f64).collect();
        assert_eq!(
            positions(
                request.field.as_ref().unwrap(),
                &[a.clone(), a.clone(), a],
                1
            )
            .unwrap_err(),
            "requested export exceeds max_bytes"
        );
    }
    #[test]
    fn explicit_cap_and_matching_roster_are_required() {
        assert!(
            parse_requests(
                &json!({"surface_current":{"frequencies_hz":[1.],"conductor_ids":["metal"]}}),
                &[1.]
            )
            .is_err()
        );
        assert!(parse_requests(&json!({"surface_current":{"frequencies_hz":[2.],"max_bytes":10000,"conductor_ids":["metal"]}}),&[1.]).is_err());
        assert!(parse_requests(&json!({}), &[1.]).unwrap().is_none());
    }
    #[test]
    fn source_endpoint_contacts_are_distinct_from_sheet_interior_drives() {
        let a: Vec<f64> = (0..=12).map(|n| n as f64).collect();
        let mut mesh =
            crate::physical::PhysicalMesh::compile([a.clone(), a.clone(), a], &[], &[], &[])
                .unwrap();
        let sheet = Solid {
            id: "sheet".into(),
            material: 0,
            bounds: [4., 8., 4., 8., 6., 6.],
        };
        let end = mesh.layout.electric_index(2, [6, 6, 5]).unwrap();
        let inline = mesh.layout.electric_index(0, [5, 6, 6]).unwrap();
        assert!(!source_crosses_sheet(
            &MetricSampler::Full(&mesh),
            end,
            &sheet,
            2
        ));
        assert!(source_crosses_sheet(
            &MetricSampler::Full(&mesh),
            inline,
            &sheet,
            2
        ));
        assert!(validate_pec_cell(&MetricSampler::Full(&mesh), 2, [0, 1], [5, 5, 6]).is_err());
        mesh.pec.fill(1);
        assert!(validate_pec_cell(&MetricSampler::Full(&mesh), 2, [0, 1], [5, 5, 6]).is_ok());
    }
    #[test]
    fn current_admission_refuses_solid_and_insufficient_cap() {
        let a: Vec<f64> = (0..=12).map(|n| n as f64).collect();
        let mesh = crate::physical::PhysicalMesh::compile([a.clone(), a.clone(), a], &[], &[], &[])
            .unwrap();
        let request = parse_requests(
            &json!({"surface_current":{
                "frequencies_hz":[1.],"max_bytes":4096,"conductor_ids":["metal"]
            }}),
            &[1.],
        )
        .unwrap()
        .unwrap();
        let solid = Solid {
            id: "metal".into(),
            material: 0,
            bounds: [4., 8., 4., 8., 5., 6.],
        };
        let profiles = vec![0.; 3 * mesh.layout.profile_rows()];
        let outcome = prepare_export(
            &request,
            &MetricSampler::Full(&mesh),
            &[],
            &[],
            &[solid],
            &[],
            &[],
            [[0, 0]; 3],
            &profiles,
        );
        assert_eq!(
            outcome.err().unwrap(),
            "surface_current supports zero-thickness PEC sheets only"
        );
        let sheet = Solid {
            id: "metal".into(),
            material: 0,
            bounds: [4., 8., 4., 8., 6., 6.],
        };
        let outcome = prepare_export(
            &request,
            &MetricSampler::Full(&mesh),
            &[],
            &[],
            &[sheet],
            &[],
            &[],
            [[0, 0]; 3],
            &profiles,
        );
        assert_eq!(outcome.err().unwrap(), "requested export exceeds max_bytes");
    }
    #[test]
    fn sheet_jump_preserves_constant_trace_and_linear_extrapolation() {
        let a: Vec<f64> = (0..=12).map(|n| n as f64).collect();
        let mut mesh =
            crate::physical::PhysicalMesh::compile([a.clone(), a.clone(), a], &[], &[], &[])
                .unwrap();
        mesh.pec.fill(1);
        let sheet = Solid {
            id: "sheet".into(),
            material: 0,
            bounds: [4., 8., 4., 8., 6., 6.],
        };
        let request=parse_requests(&json!({"surface_current":{"frequencies_hz":[1.],"max_bytes":100000,"conductor_ids":["sheet"]}}),&[1.]).unwrap().unwrap();
        let prepared = prepare_export(
            &request,
            &MetricSampler::Full(&mesh),
            &[],
            &[],
            &[sheet],
            &[],
            &[],
            [[0, 0]; 3],
            &vec![0.; 3 * mesh.layout.profile_rows()],
        )
        .unwrap();
        assert_eq!(prepared.scalar_count, 32);
        for row in 0..prepared.scalar_count {
            let values = |plus: bool| {
                let mut value = 0.;
                for k in prepared.observer.offsets[row]..prepared.observer.offsets[row + 1] {
                    let index = prepared.observer.indices[k];
                    let (c, q) = mesh.layout.decode(index, false);
                    let z = (mesh.axes[2][q[2]] + mesh.axes[2][q[2] + 1]) / 2.;
                    let control = mesh.control(index, true);
                    let volume = (control[1] - control[0])
                        * (control[3] - control[2])
                        * (control[5] - control[4]);
                    let h = if plus && z > 6. {
                        2. + 0.3 * (z - 6.)
                    } else {
                        0.
                    };
                    let _ = c;
                    value += prepared.observer.coefficients[k] * h * volume / mesh.sh[index];
                }
                value
            };
            assert!((values(true).abs() - 2.).abs() < 1e-12);
            assert!(values(false).abs() < 1e-12);
        }
    }

    #[test]
    fn graded_sheet_jump_has_the_signed_cross_product_for_every_normal() {
        let axis: Vec<f64> = (0..=12)
            .map(|i| 0.7 * i as f64 + 0.01 * (i * i) as f64)
            .collect();
        let plus = [2., -3., 5.];
        let minus = [-1., 4., 0.5];
        for normal in 0..3 {
            let mut mesh = crate::physical::PhysicalMesh::compile(
                [axis.clone(), axis.clone(), axis.clone()],
                &[],
                &[],
                &[],
            )
            .unwrap();
            mesh.pec.fill(1);
            let mut bounds = [0.; 6];
            for a in 0..3 {
                bounds[2 * a] = axis[if a == normal { 6 } else { 4 }];
                bounds[2 * a + 1] = axis[if a == normal { 6 } else { 8 }];
            }
            let sheet = Solid {
                id: "sheet".into(),
                material: 0,
                bounds,
            };
            let request = parse_requests(
                &json!({"surface_current":{"frequencies_hz":[1.],"max_bytes":100000,"conductor_ids":["sheet"]}}),
                &[1.],
            )
            .unwrap()
            .unwrap();
            let prepared = prepare_export(
                &request,
                &MetricSampler::Full(&mesh),
                &[],
                &[],
                &[sheet],
                &[],
                &[],
                [[0, 0]; 3],
                &vec![0.; 3 * mesh.layout.profile_rows()],
            )
            .unwrap();
            let tangents: Vec<usize> = (0..3).filter(|a| *a != normal).collect();
            for row in 0..prepared.scalar_count {
                let jc = tangents[row % 2];
                let hc = 3 - normal - jc;
                let sign = if jc == (normal + 1) % 3 { -1. } else { 1. };
                let expected = sign * (plus[hc] - minus[hc]);
                let mut actual = 0.;
                for term in prepared.observer.offsets[row]..prepared.observer.offsets[row + 1] {
                    let index = prepared.observer.indices[term];
                    let (component, q) = mesh.layout.decode(index, false);
                    assert_eq!(component, hc);
                    let distance = (axis[q[normal]] + axis[q[normal] + 1]) / 2. - axis[6];
                    let h = if distance > 0. {
                        plus[hc] + 0.3 * distance
                    } else {
                        minus[hc] - 0.2 * distance
                    };
                    let control = mesh.control(index, true);
                    let volume = (control[1] - control[0])
                        * (control[3] - control[2])
                        * (control[5] - control[4]);
                    actual += prepared.observer.coefficients[term] * h * volume / mesh.sh[index];
                }
                assert!(
                    (actual - expected).abs() < 1e-12,
                    "normal={normal}, row={row}, actual={actual}, expected={expected}"
                );
            }
        }
    }
}
