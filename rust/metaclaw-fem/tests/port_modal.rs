//! Driven WR-90 regressions with modes solved on the receiving mesh's port traces.

#![cfg(feature = "harp-lu")]

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::TAU;
use std::time::Instant;

use metaclaw_fem::fem::interpolate::eval_hcurl_at;
use metaclaw_fem::fem::materials::{Material, conductor_surface_impedance};
use metaclaw_fem::fem::maxwell::{
    BoundaryKind, MaxwellProblem, assemble_maxwell, dirichlet_labels,
};
use metaclaw_fem::fem::quadrature::tri_rule;
use metaclaw_fem::fem::space::build_hcurl_space;
use metaclaw_fem::fem::{DofMap, HCurlFamily, SpaceSpec};
use metaclaw_fem::mesh::predicates::orient2d_sign;
use metaclaw_fem::mesh::structured::{BoxRegion, StructuredSpec, structured_tet_mesh};
use metaclaw_fem::mesh::topology::{build_topology, build_topology2};
use metaclaw_fem::mesh::{TRI_EDGES, TetMesh, Topology, Topology2, TriMesh2};
use metaclaw_fem::oracle::analytic::{rect_waveguide_beta, shorted_guide_gamma, te10_cascade_s};
use metaclaw_fem::par;
use metaclaw_fem::port::modal::{
    PortMode, SResult, excitation, reflection, solve_s_parameters, terminate,
};
use metaclaw_fem::port::observables::line_voltage;
use metaclaw_fem::port::transfer::{PortFrame, PortTransfer, transfer_mode};
use metaclaw_fem::port::waveguide::{
    ModeMaterial, ModeOptions, ModeProblem, ModeSet, WallKind, solve_modes,
};
use metaclaw_fem::solve::condense::{condense, condense_rhs, reconstruct};
use metaclaw_fem::solve::direct::HarpLuFactory;
use metaclaw_fem::sparse::Csr;
use metaclaw_fem::{C64, FemError, MU0};
use nalgebra::{DMatrix, DVector};

const A: f64 = 22.86e-3;
const B: f64 = 10.16e-3;
const L: f64 = 30e-3;
const F: f64 = 10e9;
const AIR: C64 = C64::new(1.0, 0.0);
const FAMILY: HCurlFamily = HCurlFamily::Ned2;
const INPUT: u32 = 4;
const OUTPUT: u32 = 5;
const Z_RULE: u32 = 10;
const LEVELS: [[usize; 3]; 3] = [[4, 2, 6], [8, 4, 12], [16, 8, 24]];

#[derive(Clone, Copy)]
enum GuideKind {
    Short,
    Slab,
    Copper(C64),
}

struct Guide {
    mesh: TetMesh,
    topo: Topology,
    map: DofMap,
    order: u8,
    frequency: f64,
    kind: GuideKind,
}

fn axis(lower: f64, upper: f64, divisions: usize) -> Vec<f64> {
    (0..=divisions)
        .map(|i| match i {
            0 => lower,
            end if end == divisions => upper,
            _ => lower + (upper - lower) * i as f64 / divisions as f64,
        })
        .collect()
}

fn maxwell_problem<'a>(
    mesh: &'a TetMesh,
    topo: &'a Topology,
    frequency: f64,
    kind: GuideKind,
) -> MaxwellProblem<'a> {
    let mut boundaries = vec![BoundaryKind::Pec; mesh.boundary_names.len()];
    let mut materials = vec![Material::vacuum()];
    boundaries[INPUT as usize] = BoundaryKind::Port(INPUT);
    match kind {
        GuideKind::Slab => {
            boundaries[OUTPUT as usize] = BoundaryKind::Port(OUTPUT);
            boundaries[6] = BoundaryKind::Interface;
            materials.push(Material {
                epsilon_r: 2.2,
                ..Material::vacuum()
            });
        }
        GuideKind::Copper(z) => boundaries[..4].fill(BoundaryKind::SurfaceImpedance(z)),
        GuideKind::Short => {}
    }
    MaxwellProblem {
        mesh,
        topo,
        frequency_hz: frequency,
        family: FAMILY,
        materials,
        boundaries,
    }
}

impl Guide {
    fn new([nx, ny, nz]: [usize; 3], order: u8, frequency: f64, kind: GuideKind) -> Self {
        let mut spec = StructuredSpec {
            x: axis(0.0, A, nx),
            y: axis(0.0, B, ny),
            z: axis(0.0, L, nz),
            background_region: 0,
            boxes: Vec::new(),
            region_names: vec!["air".into()],
            void_regions: Vec::new(),
            outer_names: ["xmin", "xmax", "ymin", "ymax", "zmin", "zmax"].map(str::to_owned),
        };
        if matches!(kind, GuideKind::Slab) {
            let first = nz / 3;
            let second = nz / 3;
            spec.z = axis(0.0, 10e-3, first);
            spec.z
                .extend(axis(10e-3, 18e-3, second).into_iter().skip(1));
            spec.z
                .extend(axis(18e-3, L, nz - first - second).into_iter().skip(1));
            spec.region_names.push("slab".into());
            spec.boxes.push(BoxRegion {
                min: [0.0, 0.0, 10e-3],
                max: [A, B, 18e-3],
                region: 1,
            });
        }
        let (mesh, topo) = par::with_threads(1, || {
            let mesh = structured_tet_mesh(&spec).unwrap();
            let topo = build_topology(&mesh).unwrap();
            (mesh, topo)
        })
        .unwrap();
        let problem = maxwell_problem(&mesh, &topo, frequency, kind);
        let map = build_hcurl_space(
            &mesh,
            &topo,
            &SpaceSpec {
                family: FAMILY,
                base_order: order,
                boundary_orders: vec![],
                dirichlet_labels: dirichlet_labels(&problem),
            },
        )
        .unwrap();
        Self {
            mesh,
            topo,
            map,
            order,
            frequency,
            kind,
        }
    }

    fn assemble(&self, threads: usize) -> Csr<C64> {
        assemble_maxwell(
            &maxwell_problem(&self.mesh, &self.topo, self.frequency, self.kind),
            &self.map,
            threads,
        )
        .unwrap()
    }

    fn transfer(&self, label: u32) -> PortTransfer {
        let frame = frame(label);
        let port = port_mesh(&self.mesh, label, &frame);
        let topology = build_topology2(&port).unwrap();
        let problem = self.mode_problem(&port, &topology);
        let modes = te10(&problem);
        self.project(label, &problem, &modes, &frame).unwrap()
    }

    fn mode_problem<'a>(&self, mesh: &'a TriMesh2, topo: &'a Topology2) -> ModeProblem<'a> {
        ModeProblem {
            mesh,
            topo,
            order: self.order,
            frequency_hz: self.frequency,
            materials: vec![ModeMaterial {
                eps: AIR,
                mu_r: 1.0,
            }],
            walls: vec![WallKind::Pec],
        }
    }

    fn project(
        &self,
        label: u32,
        problem: &ModeProblem<'_>,
        modes: &ModeSet,
        frame: &PortFrame,
    ) -> metaclaw_fem::Result<PortTransfer> {
        transfer_mode(
            &self.mesh, &self.topo, &self.map, FAMILY, label, problem, modes, 0, frame, Z_RULE, 1,
        )
    }
}

fn frame(label: u32) -> PortFrame {
    let (origin, sense) = if label == INPUT {
        ([0.0; 3], 1.0)
    } else {
        ([A, 0.0, L], -1.0)
    };
    PortFrame {
        origin,
        tangent_u: [sense, 0.0, 0.0],
        tangent_v: [0.0, 1.0, 0.0],
        incident_normal: [0.0, 0.0, sense],
        plane_tolerance_m: 1e-10,
    }
}

fn port_mesh(mesh: &TetMesh, label: u32, frame: &PortFrame) -> TriMesh2 {
    let tris: Vec<_> = mesh
        .boundary_tris
        .iter()
        .zip(&mesh.boundary_label)
        .filter_map(|(&tri, &side)| (side == label).then_some(tri))
        .collect();
    let vertices: BTreeSet<_> = tris.iter().flatten().copied().collect();
    let numbering: BTreeMap<_, _> = vertices
        .iter()
        .enumerate()
        .map(|(i, &vertex)| (vertex, i as u32))
        .collect();
    let points: Vec<_> = vertices
        .iter()
        .map(|&vertex| {
            let x = mesh.points[vertex as usize];
            let offset: [f64; 3] = std::array::from_fn(|i| x[i] - frame.origin[i]);
            [frame.tangent_u, frame.tangent_v]
                .map(|axis| offset.iter().zip(axis).map(|(x, y)| x * y).sum())
        })
        .collect();
    let mut edges = BTreeMap::new();
    let tris: Vec<_> = tris
        .iter()
        .map(|tri| {
            let mut tri = tri.map(|vertex| numbering[&vertex]);
            let [a, b, c] = tri.map(|vertex| points[vertex as usize]);
            if orient2d_sign(a, b, c) < 0 {
                tri.swap(1, 2);
            }
            for edge in TRI_EDGES {
                let mut edge = edge.map(|v| tri[v]);
                edge.sort_unstable();
                *edges.entry(edge).or_insert(0) += 1;
            }
            tri
        })
        .collect();
    let boundary_edges: Vec<_> = edges
        .into_iter()
        .filter_map(|(edge, count)| (count == 1).then_some(edge))
        .collect();
    TriMesh2 {
        points,
        tri_region: vec![0; tris.len()],
        tris,
        region_names: vec!["air".into()],
        boundary_label: vec![0; boundary_edges.len()],
        boundary_edges,
        boundary_names: vec!["wall".into()],
    }
}

fn te10(problem: &ModeProblem<'_>) -> ModeSet {
    let beta = rect_waveguide_beta(A, B, 1, 0, problem.frequency_hz, AIR, 1.0);
    let mut modes = solve_modes(
        problem,
        &ModeOptions {
            target_beta_squared: beta * beta * 1.003,
            candidates: 1,
            dense_limit: 0,
            ..ModeOptions::default()
        },
    )
    .unwrap();
    // Orient both port bases to the same physical voltage reference (+y).
    let voltage = line_voltage(problem, &modes, 0, [A / 2.0, 0.0], [A / 2.0, B]).unwrap();
    assert!(voltage.norm() > 0.0);
    let phase = voltage.conj() / voltage.norm();
    let mode = &mut modes.modes[0];
    for coefficient in mode.u.iter_mut().chain(&mut mode.p) {
        *coefficient *= phase;
    }
    modes
}

fn factory(threads: usize) -> HarpLuFactory {
    HarpLuFactory {
        threads,
        ..Default::default()
    }
}

fn port_mode(transfer: &PortTransfer) -> PortMode<'_> {
    PortMode {
        port_label: transfer.port_label,
        transfer,
    }
}

fn short_reflection(divisions: [usize; 3], order: u8, threads: usize) -> C64 {
    let guide = Guide::new(divisions, order, F, GuideKind::Short);
    let transfer = guide.transfer(INPUT);
    let mode = port_mode(&transfer);
    let a = guide.assemble(threads);
    let system = terminate(&a, &guide.map, std::slice::from_ref(&mode), F).unwrap();
    drop(a);
    reflection(&system, &guide.map, &mode, F, &factory(threads)).unwrap()
}

#[test]
fn shorted_guide_energy_identity() {
    for order in 1..=3 {
        let gamma = short_reflection(LEVELS[0], order, 1);
        let defect = (gamma.norm() - 1.0).abs();
        println!("WR-90 short, order {order}: Gamma={gamma}, unit-magnitude defect={defect:.6e}");
        assert!(defect <= 1e-9, "order {order}: {defect:.6e}");
    }
}

#[test]
fn shorted_guide_converges() {
    let analytic = shorted_guide_gamma(A, L, F, AIR);
    let results = [1, 2, 3].map(|order| {
        let errors = LEVELS.map(|divisions| {
            let error = (short_reflection(divisions, order, 4) - analytic).norm();
            println!("WR-90 short, order {order}, divisions {divisions:?}: error={error:.6e}");
            error
        });
        let rates = [
            (errors[0] / errors[1]).log2(),
            (errors[1] / errors[2]).log2(),
        ];
        println!("WR-90 short, order {order}: errors={errors:?}, rates={rates:.6?}");
        (errors, rates)
    });
    for (index, ((errors, rates), cap)) in results.into_iter().zip([3e-2, 1e-3, 1e-4]).enumerate() {
        let order = index + 1;
        let floor = 2.0 * order as f64 - 0.7;
        assert!(
            rates.iter().all(|&rate| rate >= floor) && errors[2] <= cap,
            "order {order}: finest error {:.6e} (cap {cap:.6e}), rates {rates:?} (floor {floor})",
            errors[2]
        );
    }
}

fn slab_scattering(divisions: [usize; 3], frequency: f64, threads: usize) -> SResult {
    let guide = Guide::new(divisions, 2, frequency, GuideKind::Slab);
    let transfers = [guide.transfer(INPUT), guide.transfer(OUTPUT)];
    let modes = transfers.each_ref().map(port_mode);
    let a = guide.assemble(threads);
    let system = terminate(&a, &guide.map, &modes, frequency).unwrap();
    drop(a);
    solve_s_parameters(&system, &guide.map, &modes, frequency, &factory(threads)).unwrap()
}

#[test]
fn two_port_slab_reciprocal_unitary() {
    for frequency in [8.5e9, F, 12e9] {
        let result = slab_scattering(LEVELS[0], frequency, 1);
        let s = &result.s;
        let exact = te10_cascade_s(
            A,
            frequency,
            &[(10e-3, AIR), (8e-3, C64::new(2.2, 0.0)), (12e-3, AIR)],
            AIR,
        )
        .unwrap();
        let analytic_error = s
            .iter()
            .flatten()
            .zip(exact.into_iter().flatten())
            .map(|(&computed, expected)| (computed - expected).norm())
            .fold(0.0, f64::max);
        let reciprocity = (s[0][1] - s[1][0]).norm();
        let unitarity = (s[0][0].norm_sqr() + s[1][0].norm_sqr() - 1.0).abs();
        println!(
            "WR-90 slab, {} GHz: reciprocity={reciprocity:.6e}, power defect={unitarity:.6e}, max analytic error={analytic_error:.6e}, residuals={:?}",
            frequency / 1e9,
            result.residuals
        );
        assert!(reciprocity <= 1e-10, "reciprocity: {reciprocity:.6e}");
        assert!(unitarity <= 1e-9, "power: {unitarity:.6e}");
        assert!(result.residuals.iter().all(|&residual| residual <= 1e-10));
    }
}

fn synthetic_transfer(
    label: u32,
    dofs: &[u32],
    electric_trace: Vec<C64>,
    magnetic_load: Vec<C64>,
) -> PortTransfer {
    let flux: C64 = electric_trace
        .iter()
        .zip(&magnetic_load)
        .map(|(&e, &h)| e.conj() * h)
        .sum();
    PortTransfer {
        port_label: label,
        port_dofs: dofs.to_vec(),
        electric_trace,
        magnetic_load,
        flux,
        electric_relative_projection_error: 0.0,
        expected_power_w: flux.re / 2.0,
        actual_power_w: flux.re / 2.0,
    }
}

fn dense_termination(
    a: &Csr<C64>,
    lift: &[Vec<C64>],
    modes: &[PortMode<'_>],
    n_interior: usize,
    frequency: f64,
) -> Vec<Vec<C64>> {
    let omega_mu = C64::new(0.0, TAU * frequency * MU0);
    let mut expected = vec![vec![C64::ZERO; lift.len()]; lift.len()];
    for (i, (row, output)) in lift.iter().zip(&mut expected).enumerate() {
        for (j, (col, entry)) in lift.iter().zip(output).enumerate() {
            for (r, &left) in row.iter().enumerate() {
                for (c, &right) in col.iter().enumerate() {
                    *entry += left.conj() * a.get(r, c) * right;
                }
            }
            if i >= n_interior && j >= n_interior {
                let test = &modes[i - n_interior];
                let trial = &modes[j - n_interior];
                if test.port_label == trial.port_label {
                    let pairing: C64 = row
                        .iter()
                        .zip(&trial.transfer.magnetic_load)
                        .map(|(&e, &h)| e.conj() * h)
                        .sum();
                    *entry += omega_mu * pairing;
                }
            }
        }
    }
    expected
}

#[test]
fn single_mode_equals_python_formula() {
    let n = 6;
    let map = DofMap {
        ndof: n,
        free: vec![true, true, true, true, true, false],
        ..Default::default()
    };
    let mut a = Csr::zeros(n, n);
    for r in 0..n {
        for c in 0..n {
            a.indices.push(c as u32);
            a.data.push(C64::new(
                (r + c + 1) as f64 / 8.0 + 2.0 * f64::from(r == c),
                (r as f64 - c as f64) / 16.0,
            ));
        }
        a.indptr[r + 1] = a.data.len();
    }
    let z = C64::ZERO;
    let one = C64::new(1.0, 0.0);
    let j = C64::new(0.0, 1.0);
    let e = vec![z, z, j, z, z, z];
    let h = vec![z, z, j, z, z, one];
    let input = synthetic_transfer(INPUT, &[2, 3, 5], e.clone(), h);
    let output = synthetic_transfer(
        OUTPUT,
        &[4, 5],
        vec![z, z, z, z, one, z],
        vec![z, z, z, z, one, one],
    );
    // This mode shares a nonzero trace entry with the first mode, has a
    // nonzero cross pairing, and carries twice its incident power.
    let additional = synthetic_transfer(
        INPUT,
        &[2, 3, 5],
        vec![z, z, one, j, z, z],
        vec![z, z, one, j, z, j],
    );
    let e0 = vec![one, z, z, z, z, z];
    let e1 = vec![z, one, z, z, z, z];
    let e4 = output.electric_trace.clone();
    let frequency = 1.0 / (TAU * MU0);
    for (modes, lift, labels, interior) in [
        (
            vec![port_mode(&input)],
            vec![e0.clone(), e1.clone(), e4.clone(), e.clone()],
            vec![(INPUT, 0)],
            vec![0, 1, 4],
        ),
        (
            vec![
                port_mode(&input),
                port_mode(&output),
                port_mode(&additional),
            ],
            vec![e0, e1, e, e4, additional.electric_trace.clone()],
            vec![(INPUT, 0), (OUTPUT, 0), (INPUT, 1)],
            vec![0, 1],
        ),
    ] {
        let actual = terminate(&a, &map, &modes, frequency).unwrap();
        assert_eq!(actual.columns, labels);
        assert_eq!(actual.interior, interior);
        let expected = dense_termination(&a, &lift, &modes, interior.len(), frequency);
        for (i, row) in expected.iter().enumerate() {
            for (j, &entry) in row.iter().enumerate() {
                assert!((actual.reduced.get(i, j) - entry).norm() <= 1e-13);
            }
        }
        let factor = DMatrix::from_fn(lift.len(), lift.len(), |i, j| expected[i][j]).lu();
        let solved = solve_s_parameters(&actual, &map, &modes, frequency, &factory(1)).unwrap();
        for (column, mode) in modes.iter().enumerate() {
            let rhs = excitation(&actual, &map, &modes, column, frequency).unwrap();
            let dense_rhs = DVector::from_iterator(
                lift.len(),
                lift.iter().map(|trace| {
                    let sum: C64 = trace
                        .iter()
                        .zip(&mode.transfer.magnetic_load)
                        .map(|(&left, &right)| left.conj() * right)
                        .sum();
                    (2.0 * j * TAU * frequency * MU0) * sum
                }),
            );
            for (&entry, &expected_rhs) in rhs.iter().zip(dense_rhs.iter()) {
                assert!((entry - expected_rhs).norm() <= 1e-13);
            }
            let amplitude = factor.solve(&dense_rhs).unwrap();
            for (row, outgoing) in modes.iter().enumerate() {
                let scattering = (amplitude[interior.len() + row] - f64::from(row == column))
                    * (outgoing.transfer.flux.re / mode.transfer.flux.re).sqrt();
                assert!((solved.s[row][column] - scattering).norm() <= 1e-13);
            }
            for (dof, &field) in solved.fields[column].iter().enumerate() {
                let expected_field: C64 = lift
                    .iter()
                    .zip(amplitude.iter())
                    .map(|(basis, &coefficient)| basis[dof] * coefficient)
                    .sum();
                assert!((field - expected_field).norm() <= 1e-13);
            }
        }
    }
}

#[test]
fn projection_error_small_for_te10() {
    let guide = Guide::new(LEVELS[1], 2, F, GuideKind::Short);
    let port = guide.transfer(INPUT);
    println!(
        "WR-90 TE10, order 2, 8x4: trace projection error={:.6e}, transferred power={:.12e} W, expected power={:.12e} W",
        port.electric_relative_projection_error, port.actual_power_w, port.expected_power_w
    );
    assert!(port.electric_relative_projection_error <= 1e-3);
}

fn wall_power(guide: &Guide, field: &[C64], impedance: C64) -> f64 {
    let mut integral = 0.0;
    let rule = tri_rule(2 * u32::from(guide.order) + 2).unwrap();
    for (triangle, (&label, vertices)) in guide
        .mesh
        .boundary_label
        .iter()
        .zip(&guide.mesh.boundary_tris)
        .enumerate()
    {
        if label >= INPUT {
            continue;
        }
        let tet = guide.topo.face_tets[guide.topo.boundary_tri_face[triangle] as usize][0] as usize;
        let gids = guide.mesh.tets[tet];
        let local = vertices.map(|vertex| gids.iter().position(|&gid| gid == vertex).unwrap());
        let [a, b, c] = vertices.map(|v| guide.mesh.points[v as usize]);
        // The structured side is normal to axis label/2. The other two axes
        // span the wall, so their two-dimensional determinant gives its area.
        let normal = label as usize / 2;
        let i = (normal + 1) % 3;
        let j = (normal + 2) % 3;
        let twice_area = ((b[i] - a[i]) * (c[j] - a[j]) - (b[j] - a[j]) * (c[i] - a[i])).abs();
        for (&lambda, &weight) in rule.points.iter().zip(&rule.weights) {
            let mut tet_lambda = [0.0; 4];
            for (i, value) in local.into_iter().zip(lambda) {
                tet_lambda[i] = value;
            }
            let (e, _) =
                eval_hcurl_at(&guide.mesh, &guide.map, FAMILY, field, tet, tet_lambda).unwrap();
            integral += weight * twice_area * (e[i].norm_sqr() + e[j].norm_sqr());
        }
    }
    0.5 * (AIR / impedance).re * integral
}

#[test]
fn copper_walls_reduce_gamma() {
    let z = conductor_surface_impedance(F, 5.8e7, 1.0).unwrap();
    let guide = Guide::new(LEVELS[0], 2, F, GuideKind::Copper(z));
    let port = guide.transfer(INPUT);
    let modes = [port_mode(&port)];
    let system = terminate(&guide.assemble(1), &guide.map, &modes, F).unwrap();
    let result = solve_s_parameters(&system, &guide.map, &modes, F, &factory(1)).unwrap();
    let gamma = result.s[0][0];
    let accepted = port.actual_power_w * (1.0 - gamma.norm_sqr());
    let loss = wall_power(&guide, &result.fields[0], z);
    println!(
        "WR-90 copper, order 2: |Gamma|={:.12e}, accepted power={accepted:.12e} W, integrated wall loss={loss:.12e} W",
        gamma.norm()
    );
    assert!(gamma.norm() < 1.0 && loss > 0.0);
    assert!((accepted - loss).abs() <= 1e-9 * port.actual_power_w);
}

#[test]
fn condensed_path_equals_direct() {
    let guide = Guide::new(LEVELS[0], 3, F, GuideKind::Short);
    let port = guide.transfer(INPUT);
    let a = guide.assemble(1);
    let modes = [port_mode(&port)];
    let direct_system = terminate(&a, &guide.map, &modes, F).unwrap();
    let direct = solve_s_parameters(&direct_system, &guide.map, &modes, F, &factory(1)).unwrap();
    let condensed = condense(&a, &guide.map, 1).unwrap();
    assert!(condensed.kept.len() < guide.map.ndof);
    let restrict = |values: &[C64]| condensed.kept.iter().map(|&d| values[d as usize]).collect();
    let reduced_port = PortTransfer {
        port_label: port.port_label,
        port_dofs: port
            .port_dofs
            .iter()
            .map(|d| condensed.kept.binary_search(d).unwrap() as u32)
            .collect(),
        electric_trace: restrict(&port.electric_trace),
        magnetic_load: restrict(&port.magnetic_load),
        flux: port.flux,
        electric_relative_projection_error: port.electric_relative_projection_error,
        expected_power_w: port.expected_power_w,
        actual_power_w: port.actual_power_w,
    };
    let reduced_map = DofMap {
        ndof: condensed.kept.len(),
        free: condensed
            .kept
            .iter()
            .map(|&d| guide.map.free[d as usize])
            .collect(),
        dof_entity: condensed
            .kept
            .iter()
            .map(|&d| guide.map.dof_entity[d as usize])
            .collect(),
        dof_order: condensed
            .kept
            .iter()
            .map(|&d| guide.map.dof_order[d as usize])
            .collect(),
        ..Default::default()
    };
    let reduced_modes = [port_mode(&reduced_port)];
    let system = terminate(&condensed.schur, &reduced_map, &reduced_modes, F).unwrap();
    let result = solve_s_parameters(&system, &reduced_map, &reduced_modes, F, &factory(1)).unwrap();
    // The magnetic source has zero action on the eliminated cell functions.
    let force_scale = C64::new(0.0, 2.0 * TAU * F * MU0);
    let rhs: Vec<_> = port
        .magnetic_load
        .iter()
        .map(|&load| force_scale * load)
        .collect();
    let reduced_rhs = condense_rhs(&condensed, &rhs, 1).unwrap();
    assert_eq!(reduced_rhs, restrict(&rhs));
    let reconstructed = reconstruct(&condensed, &rhs, &result.fields[0], 1).unwrap();
    let gamma_error = (direct.s[0][0] - result.s[0][0]).norm();
    let direct_field = &direct.fields[0];
    let field_error = (reconstructed
        .iter()
        .zip(direct_field)
        .map(|(&a, &b)| (a - b).norm_sqr())
        .sum::<f64>()
        / direct_field.iter().map(|v| v.norm_sqr()).sum::<f64>())
    .sqrt();
    println!(
        "WR-90 order 3: condensed Gamma difference={gamma_error:.6e}, reconstructed relative field difference={field_error:.6e}"
    );
    assert!(gamma_error <= 1e-10 && field_error <= 1e-10);
}

#[test]
fn refusals() {
    let guide = Guide::new(LEVELS[0], 1, F, GuideKind::Short);
    let correct_frame = frame(INPUT);
    let mesh = port_mesh(&guide.mesh, INPUT, &correct_frame);
    let topo = build_topology2(&mesh).unwrap();
    let problem = guide.mode_problem(&mesh, &topo);
    let mut modes = te10(&problem);
    let mut invalid_frame = frame(OUTPUT);
    invalid_frame.origin[2] = 0.0;
    assert!(matches!(
        guide.project(INPUT, &problem, &modes, &invalid_frame),
        Err(FemError::Invalid(_))
    ));
    let mut off_plane = frame(INPUT);
    off_plane.origin[2] = 1e-6;
    assert!(matches!(
        guide.project(INPUT, &problem, &modes, &off_plane),
        Err(FemError::Invalid(_))
    ));
    modes.modes[0].u.fill(C64::ZERO);
    modes.modes[0].p.fill(C64::ZERO);
    assert!(matches!(
        guide.project(INPUT, &problem, &modes, &correct_frame),
        Err(FemError::Refused(message)) if message.contains("nonpositive incident flux")
    ));

    let map = DofMap {
        ndof: 2,
        free: vec![true; 2],
        ..Default::default()
    };
    let trace = vec![C64::ZERO, AIR];
    let zero = synthetic_transfer(INPUT, &[1], trace.clone(), vec![C64::ZERO; 2]);
    assert!(matches!(
        terminate(&Csr::identity(2), &map, &[port_mode(&zero)], F),
        Err(FemError::Refused(message)) if message.contains("positive incident flux")
    ));
    let good = synthetic_transfer(INPUT, &[1], trace.clone(), trace);
    assert!(matches!(
        terminate(&Csr::zeros(2, 2), &map, &[port_mode(&good)], F),
        Err(FemError::Refused(message)) if message.contains("structurally empty")
    ));
    let good_modes = [port_mode(&good)];
    let system = terminate(&Csr::identity(2), &map, &good_modes, F).unwrap();
    assert!(matches!(
        excitation(&system, &map, &good_modes, 0, F * 1.01),
        Err(FemError::Numerical(message)) if message.contains("excitation mismatch")
    ));
    let mut leaky = good;
    leaky.magnetic_load[0] = AIR;
    assert!(matches!(
        excitation(&system, &map, &[port_mode(&leaky)], 0, F),
        Err(FemError::Numerical(message)) if message.contains("excitation mismatch")
    ));
}

#[test]
#[ignore]
fn bench_two_port_order2() {
    let time = Instant::now();
    let result = slab_scattering(LEVELS[1], F, 4);
    println!(
        "WR-90 two-port slab, order 2, 8x4x12: elapsed={:?}, residuals={:?}",
        time.elapsed(),
        result.residuals
    );
}
