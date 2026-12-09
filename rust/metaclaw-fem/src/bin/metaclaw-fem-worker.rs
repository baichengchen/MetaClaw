//! JSON/NPZ process boundary for the Python FEM consumers.
#![forbid(unsafe_code)]

use metaclaw_fem::fem::materials::Material;
use metaclaw_fem::fem::maxwell::{
    BoundaryKind, MaxwellProblem, assemble_cavity_pencil, assemble_maxwell, cavity_eigenvalues,
    dirichlet_labels, restrict_free,
};
use metaclaw_fem::fem::space::build_hcurl_space;
use metaclaw_fem::fem::{DofMap, HCurlFamily, SpaceSpec};
use metaclaw_fem::mesh::cdt2d::{Cdt2dOptions, Pslg, triangulate};
use metaclaw_fem::mesh::extrude::{ExtrudeSpec, Layer, LayerRegion, extrude};
use metaclaw_fem::mesh::io::{self, npy};
use metaclaw_fem::mesh::quality::tet_quality;
use metaclaw_fem::mesh::structured::{BoxRegion, StructuredSpec, graded_axis, structured_tet_mesh};
use metaclaw_fem::mesh::topology::{build_topology, build_topology2};
use metaclaw_fem::mesh::{TetMesh, Topology, TriMesh2};
use metaclaw_fem::port::waveguide::{
    ModeMaterial, ModeOptions, ModeProblem, ModeSet, WallKind, solve_modes,
};
use metaclaw_fem::{C64, FemError, Point2, Point3, Result};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};
use zip::ZipWriter;
use zip::write::SimpleFileOptions;

const REQUEST_SCHEMA: &str = "metaclaw-fem-worker-request/1";
const RESULT_SCHEMA: &str = "metaclaw-fem-worker-result/1";
const ARTIFACTS: [&str; 5] = [
    "mesh.npz",
    "mesh2d.npz",
    "modes.npz",
    "operator.npz",
    "fields.npz",
];
const DENSE_LIMIT: usize = 4000;

fn invalid(message: impl Into<String>) -> FemError {
    FemError::Invalid(message.into())
}

fn error_class(error: &FemError) -> &'static str {
    match error {
        FemError::Invalid(_) => "Invalid",
        FemError::Refused(_) => "Refused",
        FemError::Numerical(_) => "Numerical",
        FemError::Geometry(_) => "Geometry",
        FemError::Io(_) => "Io",
        FemError::Cancelled => "Cancelled",
    }
}

fn error_message(error: &FemError) -> &str {
    match error {
        FemError::Invalid(message)
        | FemError::Refused(message)
        | FemError::Numerical(message)
        | FemError::Geometry(message)
        | FemError::Io(message) => message,
        FemError::Cancelled => "cancelled",
    }
}

// Convert epoch days to Gregorian years and months in 400-year cycles.
fn timestamp(time: SystemTime) -> String {
    let millis = match time.duration_since(UNIX_EPOCH) {
        Ok(duration) => duration.as_millis() as i128,
        Err(error) => -(error.duration().as_millis() as i128),
    };
    let seconds = millis.div_euclid(1000);
    let day_seconds = seconds.rem_euclid(86400);
    let days = seconds.div_euclid(86400) + 719468;
    let cycle = days.div_euclid(146097);
    let day_of_cycle = days.rem_euclid(146097);
    let year_of_cycle =
        (day_of_cycle - day_of_cycle / 1460 + day_of_cycle / 36524 - day_of_cycle / 146096) / 365;
    let day_of_year =
        day_of_cycle - (365 * year_of_cycle + year_of_cycle / 4 - year_of_cycle / 100);
    let march_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * march_month + 2) / 5 + 1;
    let month = (march_month + 2) % 12 + 1;
    let year = 400 * cycle + year_of_cycle + i128::from(month <= 2);
    let hour = day_seconds / 3600;
    let minute = day_seconds / 60 % 60;
    let second = day_seconds % 60;
    let fraction = millis.rem_euclid(1000);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{fraction:03}+00:00")
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Operation {
    MeshStructured,
    MeshExtrude,
    #[serde(rename = "mesh_2d")]
    Mesh2d,
    MeshQuality,
    MeshPlc,
    CavityEigen,
    WaveguideModes,
    DrivenPorts,
    AssembleOperator,
}

#[derive(Debug, Deserialize)]
struct Request {
    schema: String,
    operation: Operation,
    #[serde(default = "default_threads")]
    threads: usize,
    #[serde(flatten)]
    inputs: BTreeMap<String, Value>,
}

fn default_threads() -> usize {
    4
}

impl Request {
    fn validate(&self) -> Result<()> {
        if self.schema != REQUEST_SCHEMA {
            return Err(invalid(format!("expected schema {REQUEST_SCHEMA}")));
        }
        if !(1..=64).contains(&self.threads) {
            return Err(invalid("threads must be in 1..=64"));
        }
        Ok(())
    }

    fn dispatch(self, out: &Path) -> Result<Value> {
        self.validate()?;
        let inputs = Value::Object(self.inputs.into_iter().collect());
        let threads = self.threads;
        match self.operation {
            Operation::MeshStructured => mesh_structured(decode(inputs)?, out),
            Operation::MeshExtrude => mesh_extrude(decode(inputs)?, out),
            Operation::Mesh2d => mesh_2d(decode(inputs)?, out),
            Operation::MeshQuality => {
                let input: MeshPath = decode(inputs)?;
                quality(&io::read_tet_mesh_npz(&input.mesh_path)?)
                    .map(|report| json!({"quality": report}))
            }
            Operation::MeshPlc => Err(FemError::Refused(
                "operation mesh_plc not available in this build".into(),
            )),
            Operation::CavityEigen => cavity_eigen(decode(inputs)?, threads),
            Operation::WaveguideModes => waveguide_modes(decode(inputs)?, out, threads),
            Operation::DrivenPorts => driven_ports(inputs, out, threads),
            Operation::AssembleOperator => assemble_operator(decode(inputs)?, out, threads),
        }
    }
}

fn decode<T: DeserializeOwned>(inputs: Value) -> Result<T> {
    serde_json::from_value(inputs).map_err(|error| invalid(error.to_string()))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MeshPath {
    mesh_path: PathBuf,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Axis {
    Lines(Vec<f64>),
    Graded(GradedAxis),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GradedAxis {
    a: f64,
    b: f64,
    h_max: f64,
    #[serde(default)]
    refine: Vec<(f64, f64)>,
    grading: f64,
}

impl Axis {
    fn lines(self) -> Result<Vec<f64>> {
        match self {
            Self::Lines(lines) => Ok(lines),
            Self::Graded(g) if g.grading < 1.0 => {
                graded_axis(g.a, g.b, g.h_max, &g.refine, g.grading)
            }
            Self::Graded(_) => Err(invalid("graded-axis grading must be strictly less than 1")),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BoxInput {
    min: Point3,
    max: Point3,
    region: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StructuredInput {
    x: Axis,
    y: Axis,
    z: Axis,
    background_region: u32,
    #[serde(default)]
    boxes: Vec<BoxInput>,
    region_names: Vec<String>,
    #[serde(default)]
    void_regions: Vec<u32>,
    outer_names: [String; 6],
}

fn nonempty(count: usize) -> Result<()> {
    if count == 0 {
        return Err(invalid("mesh has no elements"));
    }
    Ok(())
}

fn quality(mesh: &TetMesh) -> Result<Value> {
    let report = tet_quality(mesh)?;
    let extrema = |value| (report.tets != 0).then_some(value);
    Ok(json!({
        "tets": report.tets,
        "min_dihedral_deg": extrema(report.min_dihedral_deg),
        "max_dihedral_deg": extrema(report.max_dihedral_deg),
        "max_radius_edge": extrema(report.max_radius_edge),
        "min_volume": extrema(report.min_volume),
        "max_volume": extrema(report.max_volume),
        "region_volumes": report.region_volumes,
        "dihedral_histogram": report.dihedral_histogram,
    }))
}

fn mesh_structured(input: StructuredInput, out: &Path) -> Result<Value> {
    let spec = StructuredSpec {
        x: input.x.lines()?,
        y: input.y.lines()?,
        z: input.z.lines()?,
        background_region: input.background_region,
        boxes: input
            .boxes
            .into_iter()
            .map(|b| BoxRegion {
                min: b.min,
                max: b.max,
                region: b.region,
            })
            .collect(),
        region_names: input.region_names,
        void_regions: input.void_regions,
        outer_names: input.outer_names,
    };
    let mesh = structured_tet_mesh(&spec)?;
    nonempty(mesh.tets.len())?;
    let report = quality(&mesh)?;
    io::write_tet_mesh_npz(&out.join("mesh.npz"), &mesh)?;
    Ok(json!({"mesh": "mesh.npz", "quality": report}))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PslgInput {
    points: Vec<Point2>,
    segments: Vec<[u32; 2]>,
    segment_label: Vec<u32>,
    label_names: Vec<String>,
    #[serde(default)]
    holes: Vec<Point2>,
    #[serde(default)]
    region_seeds: Vec<(Point2, u32)>,
    region_names: Vec<String>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct CdtInput {
    min_angle_deg: Option<f64>,
    max_area: Option<f64>,
    #[serde(default)]
    region_max_area: Vec<(u32, f64)>,
    max_steiner: Option<usize>,
    max_segment_length: Option<f64>,
}

fn triangulate_input(input: PslgInput, options: CdtInput) -> Result<TriMesh2> {
    let default = Cdt2dOptions::default();
    let mesh = triangulate(
        &Pslg {
            points: input.points,
            segments: input.segments,
            segment_label: input.segment_label,
            label_names: input.label_names,
            holes: input.holes,
            region_seeds: input.region_seeds,
            region_names: input.region_names,
        },
        &Cdt2dOptions {
            min_angle_deg: options.min_angle_deg.unwrap_or(default.min_angle_deg),
            max_area: options.max_area,
            region_max_area: options.region_max_area,
            max_steiner: options.max_steiner.unwrap_or(default.max_steiner),
            max_segment_length: options.max_segment_length,
        },
    )?;
    nonempty(mesh.tris.len())?;
    Ok(mesh)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mesh2dInput {
    pslg: PslgInput,
    #[serde(default)]
    options: CdtInput,
}

fn mesh_2d(input: Mesh2dInput, out: &Path) -> Result<Value> {
    let mesh = triangulate_input(input.pslg, input.options)?;
    build_topology2(&mesh)?;
    io::write_tri_mesh_npz(&out.join("mesh2d.npz"), &mesh)?;
    Ok(json!({"mesh": "mesh2d.npz"}))
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum LayerRegionInput {
    Solid(u32),
    Void(u32),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LayerInput {
    z0: f64,
    z1: f64,
    divisions: u32,
    regions: Vec<LayerRegionInput>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExtrudeInput {
    #[serde(alias = "pslg")]
    base: PslgInput,
    #[serde(default)]
    options: CdtInput,
    layers: Vec<LayerInput>,
    region_names: Vec<String>,
    #[serde(default)]
    void_names: Vec<String>,
    bottom_name: String,
    top_name: String,
}

fn mesh_extrude(input: ExtrudeInput, out: &Path) -> Result<Value> {
    let base = triangulate_input(input.base, input.options)?;
    build_topology2(&base)?;
    let spec = ExtrudeSpec {
        base,
        layers: input
            .layers
            .into_iter()
            .map(|layer| Layer {
                z0: layer.z0,
                z1: layer.z1,
                divisions: layer.divisions,
                regions: layer
                    .regions
                    .into_iter()
                    .map(|region| match region {
                        LayerRegionInput::Solid(id) => LayerRegion::Solid(id),
                        LayerRegionInput::Void(id) => LayerRegion::Void(id),
                    })
                    .collect(),
            })
            .collect(),
        region_names: input.region_names,
        void_names: input.void_names,
        bottom_name: input.bottom_name,
        top_name: input.top_name,
    };
    let mesh = extrude(&spec)?;
    nonempty(mesh.tets.len())?;
    io::write_tet_mesh_npz(&out.join("mesh.npz"), &mesh)?;
    Ok(json!({"mesh": "mesh.npz"}))
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Label {
    Id(u32),
    Name(String),
}

impl Label {
    fn resolve(&self, names: &[String]) -> Result<u32> {
        match self {
            Self::Id(id) if (*id as usize) < names.len() => Ok(*id),
            Self::Id(id) => Err(invalid(format!("unknown mesh label ID {id}"))),
            Self::Name(name) => {
                let mut matches = names.iter().enumerate().filter(|(_, value)| *value == name);
                let (index, _) = matches
                    .next()
                    .ok_or_else(|| invalid(format!("unknown mesh label {name:?}")))?;
                if matches.next().is_some() {
                    return Err(invalid(format!(
                        "ambiguous mesh label {name:?}; use its numeric ID"
                    )));
                }
                u32::try_from(index).map_err(|_| invalid("mesh label index exceeds u32"))
            }
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ByLabel<T> {
    Indexed(Vec<T>),
    Named(BTreeMap<String, T>),
}

impl<T> ByLabel<T> {
    fn ordered(self, names: &[String], description: &str) -> Result<Vec<T>> {
        match self {
            Self::Indexed(values) if values.len() == names.len() => Ok(values),
            Self::Indexed(_) => Err(invalid(format!(
                "expected one {description} per mesh label"
            ))),
            Self::Named(values) => {
                let mut indexed: Vec<_> = (0..names.len()).map(|_| None).collect();
                for (name, value) in values {
                    let index = Label::Name(name).resolve(names)? as usize;
                    indexed[index] = Some(value);
                }
                indexed
                    .into_iter()
                    .zip(names)
                    .map(|(value, name)| {
                        value.ok_or_else(|| invalid(format!("missing {description} for {name:?}")))
                    })
                    .collect()
            }
        }
    }
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Family {
    Ned1,
    #[default]
    Ned2,
}

impl From<Family> for HCurlFamily {
    fn from(family: Family) -> Self {
        match family {
            Family::Ned1 => Self::Ned1,
            Family::Ned2 => Self::Ned2,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MaterialInput {
    #[serde(alias = "eps_r")]
    epsilon_r: f64,
    mu_r: f64,
    #[serde(default)]
    conductivity_s_m: f64,
    #[serde(default)]
    loss_tangent: f64,
}

fn materials(input: ByLabel<MaterialInput>, names: &[String]) -> Result<Vec<Material>> {
    input
        .ordered(names, "material")?
        .into_iter()
        .map(|m| {
            let material = Material {
                epsilon_r: m.epsilon_r,
                mu_r: m.mu_r,
                conductivity_s_m: m.conductivity_s_m,
                loss_tangent: m.loss_tangent,
            };
            material.validate()?;
            Ok(material)
        })
        .collect()
}

#[derive(Clone, Copy, Deserialize)]
#[serde(untagged)]
enum ComplexInput {
    Real(f64),
    Pair([f64; 2]),
    Parts { re: f64, im: f64 },
}

impl From<ComplexInput> for C64 {
    fn from(value: ComplexInput) -> Self {
        match value {
            ComplexInput::Real(re) => Self::new(re, 0.0),
            ComplexInput::Pair([re, im]) | ComplexInput::Parts { re, im } => Self::new(re, im),
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Kind<T> {
    Plain(T),
    Options {
        kind: T,
        value: Option<ComplexInput>,
        id: Option<u32>,
    },
}

impl<T> Kind<T> {
    fn parts(self) -> (T, Option<C64>, Option<u32>) {
        match self {
            Self::Plain(kind) => (kind, None, None),
            Self::Options { kind, value, id } => (kind, value.map(C64::from), id),
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Boundary {
    #[serde(alias = "Pec")]
    Pec,
    #[serde(alias = "surface_impedance")]
    Impedance,
    #[serde(alias = "radiation_admittance")]
    Admittance,
    Port,
    Interface,
}

fn boundaries(input: ByLabel<Kind<Boundary>>, names: &[String]) -> Result<Vec<BoundaryKind>> {
    input
        .ordered(names, "boundary condition")?
        .into_iter()
        .enumerate()
        .map(|(index, kind)| match kind.parts() {
            (Boundary::Pec, None, None) => Ok(BoundaryKind::Pec),
            (Boundary::Interface, None, None) => Ok(BoundaryKind::Interface),
            (Boundary::Impedance, Some(value), None) => Ok(BoundaryKind::SurfaceImpedance(value)),
            (Boundary::Admittance, Some(value), None) => {
                Ok(BoundaryKind::RadiationAdmittance(value))
            }
            (Boundary::Port, None, id) => Ok(BoundaryKind::Port(id.unwrap_or(index as u32))),
            _ => Err(invalid(format!(
                "invalid boundary condition parameters for {:?}",
                names[index]
            ))),
        })
        .collect()
}

fn load_volume(path: &Path) -> Result<(TetMesh, Topology)> {
    let mesh = io::read_tet_mesh_npz(path)?;
    nonempty(mesh.tets.len())?;
    let topo = build_topology(&mesh)?;
    Ok((mesh, topo))
}

fn load_section(path: &Path) -> Result<(TriMesh2, metaclaw_fem::mesh::Topology2)> {
    let mesh = io::read_tri_mesh_npz(path)?;
    nonempty(mesh.tris.len())?;
    let topo = build_topology2(&mesh)?;
    Ok((mesh, topo))
}

fn volume_space(
    problem: &MaxwellProblem<'_>,
    order: u8,
    boundary_orders: Vec<(u32, u8)>,
) -> Result<DofMap> {
    build_hcurl_space(
        problem.mesh,
        problem.topo,
        &SpaceSpec {
            family: problem.family,
            base_order: order,
            boundary_orders,
            dirichlet_labels: dirichlet_labels(problem),
        },
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CavityInput {
    mesh_path: PathBuf,
    order: u8,
    #[serde(default)]
    family: Family,
    materials: ByLabel<MaterialInput>,
    pec: Vec<Label>,
    nev: usize,
    sigma: f64,
}

fn cavity_eigen(input: CavityInput, threads: usize) -> Result<Value> {
    if input.nev == 0 {
        return Err(invalid("cavity nev must be positive"));
    }
    let (mesh, topo) = load_volume(&input.mesh_path)?;
    let mut conditions = vec![BoundaryKind::Interface; mesh.boundary_names.len()];
    for label in &input.pec {
        conditions[label.resolve(&mesh.boundary_names)? as usize] = BoundaryKind::Pec;
    }
    let problem = MaxwellProblem {
        mesh: &mesh,
        topo: &topo,
        frequency_hz: 0.0,
        family: input.family.into(),
        materials: materials(input.materials, &mesh.region_names)?,
        boundaries: conditions,
    };
    let map = volume_space(&problem, input.order, Vec::new())?;
    let nfree = map.free.iter().filter(|&&keep| keep).count();
    if nfree == 0 {
        return Err(invalid("cavity has no free DOFs"));
    }
    if !cfg!(feature = "harp-lu") && nfree > DENSE_LIMIT {
        return Err(no_harp());
    }
    let (k, m) = assemble_cavity_pencil(&problem, &map, threads)?;
    let result = cavity_eigenvalues(
        &restrict_free(&k, &map)?,
        &restrict_free(&m, &map)?,
        input.nev,
        input.sigma,
        DENSE_LIMIT,
    )?;
    Ok(json!({
        "eigenvalues": result.values, "residuals": result.residuals,
        "null_count": result.null_count, "path": result.path,
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModeMaterialInput {
    eps_re: f64,
    #[serde(default)]
    eps_im: f64,
    mu_r: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Wall {
    #[serde(alias = "Pec")]
    Pec,
    #[serde(alias = "Pmc", alias = "interface")]
    Pmc,
    Impedance,
}

#[derive(Deserialize)]
struct ModeInput {
    mesh_path: PathBuf,
    order: u8,
    materials: ByLabel<ModeMaterialInput>,
    walls: ByLabel<Kind<Wall>>,
    #[serde(alias = "target_beta_squared")]
    target: ComplexInput,
    modes: usize,
    candidates: Option<usize>,
    #[serde(default)]
    admit_evanescent: bool,
}

impl ModeInput {
    fn problem<'a>(
        self,
        mesh: &'a TriMesh2,
        topo: &'a metaclaw_fem::mesh::Topology2,
        f: f64,
        threads: usize,
    ) -> Result<(ModeProblem<'a>, ModeOptions)> {
        if self.modes == 0 {
            return Err(invalid("waveguide modes must be positive"));
        }
        let problem = ModeProblem {
            mesh,
            topo,
            order: self.order,
            frequency_hz: f,
            materials: self
                .materials
                .ordered(&mesh.region_names, "mode material")?
                .into_iter()
                .map(|m| ModeMaterial {
                    eps: C64::new(m.eps_re, m.eps_im),
                    mu_r: m.mu_r,
                })
                .collect(),
            walls: self
                .walls
                .ordered(&mesh.boundary_names, "wall condition")?
                .into_iter()
                .map(|wall| match wall.parts() {
                    (Wall::Pec, None, None) => Ok(WallKind::Pec),
                    (Wall::Pmc, None, None) => Ok(WallKind::Pmc),
                    (Wall::Impedance, Some(value), None) => Ok(WallKind::Impedance(value)),
                    _ => Err(invalid("invalid wall condition parameters")),
                })
                .collect::<Result<_>>()?,
        };
        let opts = ModeOptions {
            modes: self.modes,
            candidates: self.candidates.unwrap_or_else(|| self.modes.max(4)),
            target_beta_squared: self.target.into(),
            admit_evanescent: self.admit_evanescent,
            threads,
            ..ModeOptions::default()
        };
        Ok((problem, opts))
    }
}

fn compute_modes(problem: &ModeProblem<'_>, options: &ModeOptions) -> Result<ModeSet> {
    solve_modes(problem, options).map_err(|error| match &error {
        FemError::Refused(message)
            if !cfg!(feature = "harp-lu") && message.ends_with("enable harp-lu") =>
        {
            no_harp()
        }
        _ => error,
    })
}

#[derive(Deserialize)]
struct WaveguideInput {
    #[serde(alias = "frequency_hz")]
    f: f64,
    #[serde(flatten)]
    section: ModeInput,
}

fn waveguide_modes(input: WaveguideInput, out: &Path, threads: usize) -> Result<Value> {
    let (mesh, topo) = load_section(&input.section.mesh_path)?;
    let (problem, options) = input.section.problem(&mesh, &topo, input.f, threads)?;
    let set = compute_modes(&problem, &options)?;
    let count = set.modes.len();
    write_npz(out, "modes.npz", |zip| {
        zip.complex(
            "u",
            &[count, set.hcurl.ndof],
            set.modes.iter().flat_map(|m| m.u.iter().copied()),
        )?;
        zip.complex(
            "p",
            &[count, set.h1.ndof],
            set.modes.iter().flat_map(|m| m.p.iter().copied()),
        )?;
        zip.complex("beta", &[count], set.modes.iter().map(|m| m.beta))
    })?;
    let modes: Vec<_> = set.modes.iter().map(|m| json!({
        "beta": complex_json(m.beta), "beta_squared": complex_json(m.beta_squared),
        "power": complex_json(m.power), "relative_residual": m.relative_residual, "pivot": m.pivot,
    })).collect();
    Ok(json!({
        "modes_npz": "modes.npz", "modes": modes, "path": set.path,
        "rejected": set.rejected, "free_dofs": set.free_dofs,
    }))
}

fn complex_json(value: C64) -> Value {
    json!({"re": value.re, "im": value.im})
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MaxwellInput {
    mesh_path: PathBuf,
    order: u8,
    #[serde(default)]
    family: Family,
    #[serde(alias = "frequency_hz")]
    f: f64,
    materials: ByLabel<MaterialInput>,
    boundaries: ByLabel<Kind<Boundary>>,
}

impl MaxwellInput {
    fn problem<'a>(self, mesh: &'a TetMesh, topo: &'a Topology) -> Result<MaxwellProblem<'a>> {
        Ok(MaxwellProblem {
            mesh,
            topo,
            frequency_hz: self.f,
            family: self.family.into(),
            materials: materials(self.materials, &mesh.region_names)?,
            boundaries: boundaries(self.boundaries, &mesh.boundary_names)?,
        })
    }
}

fn assemble_operator(input: MaxwellInput, out: &Path, threads: usize) -> Result<Value> {
    let (mesh, topo) = load_volume(&input.mesh_path)?;
    let order = input.order;
    let problem = input.problem(&mesh, &topo)?;
    let map = volume_space(&problem, order, Vec::new())?;
    let csr = assemble_maxwell(&problem, &map, threads)?;
    let indptr: Vec<_> = csr
        .indptr
        .iter()
        .map(|&i| i64::try_from(i).map_err(|_| FemError::Refused("CSR indptr exceeds i64".into())))
        .collect::<Result<_>>()?;
    let entity: Vec<_> = map
        .dof_entity
        .iter()
        .flat_map(|&(kind, index)| [u32::from(kind), index])
        .collect();
    let re: Vec<_> = csr.data.iter().map(|c| c.re).collect();
    let im: Vec<_> = csr.data.iter().map(|c| c.im).collect();
    write_npz(out, "operator.npz", |zip| {
        zip.raw(
            "indptr",
            "<i8",
            &[indptr.len()],
            indptr.iter().map(|i| i.to_le_bytes()),
        )?;
        zip.u32("indices", &[csr.indices.len()], &csr.indices)?;
        zip.f64("data_re", &[re.len()], &re)?;
        zip.f64("data_im", &[im.len()], &im)?;
        zip.raw(
            "free",
            "|b1",
            &[map.ndof],
            map.free.iter().map(|&f| [u8::from(f)]),
        )?;
        zip.u32("dof_entity", &[map.ndof, 2], &entity)?;
        zip.raw(
            "dof_order",
            "|u1",
            &[map.ndof],
            map.dof_order.iter().map(|&o| [o]),
        )
    })?;
    Ok(json!({"operator": "operator.npz", "shape": [csr.nrows, csr.ncols], "nnz": csr.data.len()}))
}

type Archive = ZipWriter<BufWriter<File>>;

struct Npz(Archive);

impl Npz {
    fn start(&mut self, name: &str) -> Result<()> {
        let options = SimpleFileOptions::default()
            .last_modified_time(zip::DateTime::default())
            .large_file(true);
        self.0
            .start_file(format!("{name}.npy"), options)
            .map_err(zip_error)
    }

    fn u32(&mut self, name: &str, shape: &[usize], data: &[u32]) -> Result<()> {
        self.start(name)?;
        npy::write_u32(&mut self.0, shape, data)
    }

    fn f64(&mut self, name: &str, shape: &[usize], data: &[f64]) -> Result<()> {
        self.start(name)?;
        npy::write_f64(&mut self.0, shape, data)
    }

    fn complex(
        &mut self,
        name: &str,
        shape: &[usize],
        data: impl Iterator<Item = C64>,
    ) -> Result<()> {
        self.raw(
            name,
            "<c16",
            shape,
            data.map(|value| {
                let mut bytes = [0; 16];
                bytes[..8].copy_from_slice(&value.re.to_le_bytes());
                bytes[8..].copy_from_slice(&value.im.to_le_bytes());
                bytes
            }),
        )
    }

    // Mesh I/O covers f64 and u32. This handles the additional wire dtypes.
    fn raw<const WIDTH: usize>(
        &mut self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        data: impl Iterator<Item = [u8; WIDTH]>,
    ) -> Result<()> {
        self.start(name)?;
        let tuple = shape
            .iter()
            .map(|n| format!("{n},"))
            .collect::<Vec<_>>()
            .join(" ");
        let header =
            format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': ({tuple}), }}");
        let padding = (64 - (10 + header.len() + 1) % 64) % 64;
        let length = u16::try_from(header.len() + padding + 1)
            .map_err(|_| invalid("NPY header exceeds version 1.0 limit"))?;
        self.0.write_all(b"\x93NUMPY\x01\x00")?;
        self.0.write_all(&length.to_le_bytes())?;
        self.0.write_all(header.as_bytes())?;
        self.0.write_all(&[b' '; 64][..padding])?;
        self.0.write_all(b"\n")?;
        let mut buffer = BufWriter::new(&mut self.0);
        let mut count = 0;
        for bytes in data {
            buffer.write_all(&bytes)?;
            count += 1;
        }
        if shape
            .iter()
            .try_fold(1usize, |size, n| size.checked_mul(*n))
            != Some(count)
        {
            return Err(FemError::Io(format!("wrong element count in {name}.npy")));
        }
        buffer.flush()?;
        Ok(())
    }
}

fn zip_error(error: zip::result::ZipError) -> FemError {
    FemError::Io(error.to_string())
}

fn write_npz(out: &Path, name: &str, write: impl FnOnce(&mut Npz) -> Result<()>) -> Result<()> {
    let mut zip = Npz(ZipWriter::new(BufWriter::new(File::create(
        out.join(name),
    )?)));
    write(&mut zip)?;
    zip.0.finish().map_err(zip_error)?.flush()?;
    Ok(())
}

fn no_harp() -> FemError {
    FemError::Refused("built without harp-lu".into())
}

#[cfg(not(feature = "harp-lu"))]
fn driven_ports(_inputs: Value, _out: &Path, _threads: usize) -> Result<Value> {
    Err(no_harp())
}

#[cfg(feature = "harp-lu")]
fn driven_ports(inputs: Value, out: &Path, threads: usize) -> Result<Value> {
    driven::run(decode(inputs)?, out, threads)
}

#[cfg(feature = "harp-lu")]
mod driven {
    use super::*;
    use metaclaw_fem::MU0;
    use metaclaw_fem::fem::interpolate::{FieldRequest, SampleStatus, evaluate_fields};
    use metaclaw_fem::mesh::locate::TetLocator;
    use metaclaw_fem::port::modal::{PortMode, SResult, solve_s_parameters, terminate};
    use metaclaw_fem::port::transfer::{PortFrame, PortTransfer, transfer_mode};
    use metaclaw_fem::solve::condense::{condense, reconstruct};
    use metaclaw_fem::solve::direct::HarpLuFactory;
    use metaclaw_fem::sparse::Csr;
    use std::collections::BTreeSet;
    use std::f64::consts::TAU;

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct FrameInput {
        origin: Point3,
        tangent_u: Point3,
        tangent_v: Point3,
        incident_normal: Point3,
        plane_tolerance_m: f64,
    }

    #[derive(Deserialize)]
    struct PortInput {
        label: Label,
        frame: FrameInput,
        rule_degree: Option<u32>,
        #[serde(flatten)]
        section: ModeInput,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct SamplingInput {
        points: Vec<Point3>,
        #[serde(default)]
        expected_region: Vec<Label>,
        #[serde(default)]
        clearance_m: f64,
    }

    #[derive(Deserialize)]
    pub(super) struct Input {
        #[serde(flatten)]
        volume: MaxwellInput,
        ports: Vec<PortInput>,
        #[serde(default)]
        condense: bool,
        fields: Option<SamplingInput>,
    }

    pub(super) fn run(input: Input, out: &Path, threads: usize) -> Result<Value> {
        let (mesh, topo) = load_volume(&input.volume.mesh_path)?;
        let order = input.volume.order;
        let f = input.volume.f;
        let problem = input.volume.problem(&mesh, &topo)?;
        let expected: BTreeSet<_> = problem
            .boundaries
            .iter()
            .enumerate()
            .filter_map(|(i, kind)| matches!(kind, BoundaryKind::Port(_)).then_some(i as u32))
            .collect();
        let mut seen = BTreeSet::new();
        let mut orders = Vec::new();
        for port in &input.ports {
            let label = port.label.resolve(&mesh.boundary_names)?;
            if !expected.contains(&label) || !seen.insert(label) {
                return Err(invalid(
                    "port descriptions must uniquely match port boundaries",
                ));
            }
            orders.push((label, port.section.order));
        }
        if seen.is_empty() || seen != expected {
            return Err(invalid(
                "one port description is required for every port boundary",
            ));
        }
        let map = volume_space(&problem, order, orders.clone())?;
        let a = assemble_maxwell(&problem, &map, threads)?;
        let mut transfers = Vec::new();
        for (port, (label, trace_order)) in input.ports.into_iter().zip(orders) {
            let (section, topology) = load_section(&port.section.mesh_path)?;
            let (section_problem, opts) = port.section.problem(&section, &topology, f, threads)?;
            let modes = compute_modes(&section_problem, &opts)?;
            let frame = PortFrame {
                origin: port.frame.origin,
                tangent_u: port.frame.tangent_u,
                tangent_v: port.frame.tangent_v,
                incident_normal: port.frame.incident_normal,
                plane_tolerance_m: port.frame.plane_tolerance_m,
            };
            let degree = port
                .rule_degree
                .unwrap_or(2 * u32::from(order.max(trace_order)) + 4);
            for mode in 0..modes.modes.len() {
                transfers.push(transfer_mode(
                    &mesh,
                    &topo,
                    &map,
                    problem.family,
                    label,
                    &section_problem,
                    &modes,
                    mode,
                    &frame,
                    degree,
                    threads,
                )?);
            }
        }
        let (solved, columns) = if input.condense {
            solve_condensed(&a, &map, &transfers, f, threads)?
        } else {
            solve(&a, &map, &transfers, f)?
        };
        let fields = input
            .fields
            .map(|sampling| sample(out, &problem, &map, &solved.fields, sampling, threads))
            .transpose()?;
        let part = |select: fn(&C64) -> f64| {
            solved
                .s
                .iter()
                .map(|row| row.iter().map(select).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        let projections: Vec<_> = transfers
            .iter()
            .map(|port| port.electric_relative_projection_error)
            .collect();
        let mut receipt = json!({
            "s_re": part(|z| z.re), "s_im": part(|z| z.im),
            "columns": columns, "residuals": solved.residuals,
            "projection_errors": projections, "condensed": input.condense,
        });
        if let Some(fields) = fields {
            receipt["fields"] = json!(fields);
            receipt["field_status"] = json!(["ok", "outside", "skeleton", "region_mismatch"]);
        }
        Ok(receipt)
    }

    type Solution = (SResult, Vec<(u32, usize)>);

    fn solve(a: &Csr<C64>, map: &DofMap, transfers: &[PortTransfer], f: f64) -> Result<Solution> {
        let modes: Vec<_> = transfers
            .iter()
            .map(|transfer| PortMode {
                port_label: transfer.port_label,
                transfer,
            })
            .collect();
        let system = terminate(a, map, &modes, f)?;
        // Harp can choose a different pivoted panel width at higher worker
        // counts. Keep its arithmetic path fixed across requests.
        let factory = HarpLuFactory {
            threads: 1,
            ..HarpLuFactory::default()
        };
        let result = solve_s_parameters(&system, map, &modes, f, &factory)?;
        Ok((result, system.columns))
    }

    fn solve_condensed(
        a: &Csr<C64>,
        map: &DofMap,
        transfers: &[PortTransfer],
        f: f64,
        threads: usize,
    ) -> Result<Solution> {
        let system = condense(a, map, threads)?;
        let kept = &system.kept;
        let restrict = |values: &[C64]| kept.iter().map(|&d| values[d as usize]).collect();
        let reduced_map = DofMap {
            ndof: kept.len(),
            free: kept.iter().map(|&d| map.free[d as usize]).collect(),
            dof_entity: kept.iter().map(|&d| map.dof_entity[d as usize]).collect(),
            dof_order: kept.iter().map(|&d| map.dof_order[d as usize]).collect(),
            ..DofMap::default()
        };
        let reduced_transfers = transfers
            .iter()
            .map(|port| {
                let port_dofs = port
                    .port_dofs
                    .iter()
                    .map(|d| {
                        kept.binary_search(d)
                            .map(|index| index as u32)
                            .map_err(|_| {
                                FemError::Numerical(
                                    "condensation eliminated a port trace DOF".into(),
                                )
                            })
                    })
                    .collect::<Result<_>>()?;
                if port
                    .magnetic_load
                    .iter()
                    .zip(&map.dof_entity)
                    .any(|(&load, &(kind, _))| {
                        kind == metaclaw_fem::fem::space::KIND_CELL && load != C64::ZERO
                    })
                {
                    return Err(FemError::Numerical(
                        "port load acts on an eliminated cell DOF".into(),
                    ));
                }
                Ok(PortTransfer {
                    port_label: port.port_label,
                    port_dofs,
                    electric_trace: restrict(&port.electric_trace),
                    magnetic_load: restrict(&port.magnetic_load),
                    flux: port.flux,
                    electric_relative_projection_error: port.electric_relative_projection_error,
                    expected_power_w: port.expected_power_w,
                    actual_power_w: port.actual_power_w,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let (mut result, columns) = solve(&system.schur, &reduced_map, &reduced_transfers, f)?;
        let scale = C64::new(0.0, 2.0 * (TAU * f * MU0));
        for (field, port) in result.fields.iter_mut().zip(transfers) {
            let rhs: Vec<_> = port.magnetic_load.iter().map(|load| scale * load).collect();
            *field = reconstruct(&system, &rhs, field, threads)?;
        }
        Ok((result, columns))
    }

    fn sample(
        out: &Path,
        problem: &MaxwellProblem<'_>,
        map: &DofMap,
        fields: &[Vec<C64>],
        sampling: SamplingInput,
        threads: usize,
    ) -> Result<&'static str> {
        let expected = sampling
            .expected_region
            .iter()
            .map(|label| label.resolve(&problem.mesh.region_names))
            .collect::<Result<Vec<_>>>()?;
        let mu: Vec<_> = problem
            .materials
            .iter()
            .map(|m| C64::new(m.mu_r, 0.0))
            .collect();
        let locator = TetLocator::new(problem.mesh)?;
        let samples = fields
            .iter()
            .map(|coefficients| {
                evaluate_fields(
                    &locator,
                    &FieldRequest {
                        mesh: problem.mesh,
                        map,
                        family: problem.family,
                        coefficients,
                        points: &sampling.points,
                        expected_region: &expected,
                        clearance_m: sampling.clearance_m,
                        frequency_hz: problem.frequency_hz,
                        mu_r: &mu,
                    },
                    threads,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let shape = [fields.len(), sampling.points.len(), 3];
        write_npz(out, "fields.npz", |zip| {
            zip.complex(
                "E",
                &shape,
                samples
                    .iter()
                    .flat_map(|set| set.e.iter().flatten().copied()),
            )?;
            zip.complex(
                "H",
                &shape,
                samples
                    .iter()
                    .flat_map(|set| set.h.iter().flatten().copied()),
            )?;
            zip.raw(
                "status",
                "|u1",
                &shape[..2],
                samples.iter().flat_map(|set| {
                    set.status.iter().map(|status| {
                        [match status {
                            SampleStatus::Ok => 0,
                            SampleStatus::Outside => 1,
                            SampleStatus::Skeleton => 2,
                            SampleStatus::RegionMismatch => 3,
                        }]
                    })
                }),
            )
        })?;
        Ok("fields.npz")
    }
}

fn reserve_output(out: &Path) -> Result<File> {
    fs::create_dir_all(out)?;
    if fs::read_dir(out)?.next().transpose()?.is_some() {
        return Err(invalid("output directory must be empty"));
    }
    File::create_new(out.join("result.json")).map_err(|error| {
        if error.kind() == std::io::ErrorKind::AlreadyExists {
            invalid("output directory must be empty")
        } else {
            error.into()
        }
    })
}

fn execute(request: &Path, out: &Path, started: SystemTime) -> (u8, &'static str) {
    let file = match reserve_output(out) {
        Ok(file) => file,
        Err(error) => {
            eprintln!("{error}");
            return (2, error_class(&error));
        }
    };
    let run = std::panic::catch_unwind(|| {
        let file = File::open(request)?;
        let request: Request = serde_json::from_reader(BufReader::new(file)).map_err(|error| {
            if error.is_io() {
                FemError::Io(error.to_string())
            } else {
                invalid(error.to_string())
            }
        })?;
        request.validate()?;
        metaclaw_fem::par::with_threads(request.threads, || request.dispatch(out))?
    });
    let (mut result, mut code, mut class) = match run {
        Ok(Ok(Value::Object(data))) => (Value::Object(data), 0, ""),
        Ok(Err(error)) => {
            let class = error_class(&error);
            (
                json!({"error_class": class, "message": error_message(&error)}),
                2,
                class,
            )
        }
        Ok(Ok(_)) | Err(_) => (
            json!({"error_class": "Numerical", "message": "internal worker failure"}),
            1,
            "Numerical",
        ),
    };
    if code != 0 {
        for name in ARTIFACTS {
            if let Err(error) = fs::remove_file(out.join(name))
                && error.kind() != std::io::ErrorKind::NotFound
            {
                eprintln!("remove incomplete {name}: {error}");
            }
        }
    }
    result["schema"] = json!(RESULT_SCHEMA);
    result["ok"] = json!(code == 0);
    result["started"] = json!(timestamp(started));
    result["finished"] = json!(timestamp(SystemTime::now()));
    let mut file = BufWriter::new(file);
    if let Err(error) = serde_json::to_writer_pretty(&mut file, &result)
        .map_err(|error| FemError::Io(error.to_string()))
        .and_then(|()| Ok(file.flush()?))
    {
        eprintln!("{error}");
        code = 1;
        class = "Io";
    }
    (code, class)
}

fn main() -> ExitCode {
    let started = SystemTime::now();
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let (code, class) = if let [request, out] = args.as_slice() {
        execute(Path::new(request), Path::new(out), started)
    } else {
        eprintln!("usage: metaclaw-fem-worker <request.json> <out-dir>");
        (2, "Invalid")
    };
    if code == 0 {
        println!("ok");
    } else {
        println!("error {class}");
    }
    ExitCode::from(code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn request(operation: &str, inputs: Value) -> Request {
        let mut value = inputs;
        value["schema"] = json!(REQUEST_SCHEMA);
        value["operation"] = json!(operation);
        decode(value).unwrap()
    }

    #[test]
    fn envelope_defaults_and_rejects_bad_schema_threads_and_operation() {
        assert_eq!(request("mesh_plc", json!({})).threads, 4);
        assert!(matches!(
            request("mesh_2d", json!({})).operation,
            Operation::Mesh2d
        ));
        for threads in [json!(0), json!(65)] {
            let result = request("mesh_plc", json!({"threads": threads})).validate();
            assert!(matches!(result, Err(FemError::Invalid(_))));
        }
        assert!(
            request("mesh_plc", json!({"threads": 64}))
                .validate()
                .is_ok()
        );
        let operation = json!({"schema": REQUEST_SCHEMA, "operation": "unknown"});
        assert!(matches!(
            decode::<Request>(operation),
            Err(FemError::Invalid(_))
        ));
        let schema = json!({"schema": "unknown", "operation": "mesh_plc"});
        assert!(matches!(
            decode::<Request>(schema).unwrap().validate(),
            Err(FemError::Invalid(_))
        ));
    }

    #[test]
    fn refuses_plc_with_frozen_message() {
        assert_eq!(
            request("mesh_plc", json!({})).dispatch(Path::new("")),
            Err(FemError::Refused(
                "operation mesh_plc not available in this build".into()
            )),
        );
    }

    #[cfg(not(feature = "harp-lu"))]
    #[test]
    fn refuses_driven_without_sparse_solver() {
        assert_eq!(
            request("driven_ports", json!({})).dispatch(Path::new("")),
            Err(FemError::Refused("built without harp-lu".into())),
        );
    }

    #[test]
    fn rejects_nonfinite_json_and_invalid_grading() {
        for raw in ["NaN", "Infinity", "1e999"] {
            let raw = format!(
                r#"{{"schema":"{REQUEST_SCHEMA}","operation":"mesh_structured","x":[{raw}]}}"#
            );
            assert!(serde_json::from_str::<Request>(&raw).is_err());
        }
        for grading in [0.0, 1.0, 1.1] {
            let axis: Axis =
                decode(json!({"a": 0.0, "b": 1.0, "h_max": 0.5, "grading": grading})).unwrap();
            assert!(matches!(axis.lines(), Err(FemError::Invalid(_))));
        }
        let axis: Axis = decode(json!({"a": 0.0, "b": 1.0, "h_max": 0.5, "grading": 0.5})).unwrap();
        assert_eq!(axis.lines().unwrap(), [0.0, 0.5, 1.0]);
    }

    #[test]
    fn empty_quality_has_null_extrema() {
        let mesh = TetMesh {
            points: vec![],
            tets: vec![],
            tet_region: vec![],
            region_names: vec![],
            boundary_tris: vec![],
            boundary_label: vec![],
            boundary_names: vec![],
        };
        let report = quality(&mesh).unwrap();
        assert_eq!(report["tets"], 0);
        for key in [
            "min_volume",
            "max_volume",
            "min_dihedral_deg",
            "max_dihedral_deg",
            "max_radius_edge",
        ] {
            assert!(report.get(key).is_some_and(Value::is_null));
        }
    }

    #[test]
    fn validates_named_and_numeric_labels() {
        let names = ["wall".to_string(), "end".to_string()];
        assert_eq!(Label::Name("end".into()).resolve(&names).unwrap(), 1);
        assert!(Label::Name("unknown".into()).resolve(&names).is_err());
        assert!(Label::Id(2).resolve(&names).is_err());
        assert!(
            ByLabel::Named(BTreeMap::from([("wall".into(), true)]))
                .ordered(&names, "test")
                .is_err()
        );
    }

    #[test]
    fn formats_real_clock_as_iso_utc_milliseconds() {
        assert_eq!(timestamp(UNIX_EPOCH), "1970-01-01T00:00:00.000+00:00");
        assert_eq!(
            timestamp(UNIX_EPOCH + Duration::from_millis(951_827_696_789)),
            "2000-02-29T12:34:56.789+00:00",
        );
        assert_eq!(
            timestamp(UNIX_EPOCH - Duration::from_millis(1)),
            "1969-12-31T23:59:59.999+00:00",
        );
    }
}
