//! Complete original surface solve owner. Successful iteration alone is never
//! a result: the uncompressed residual and passive port gates run afterward.
use super::{
    C, Error, Result, Vec3, adaptive, assembly, compile, compressed, dense, factor, iterative,
    operator, pair_cache, postprocess, preconditioner, quadrature, rows, spool::RawRowSpool,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{path::PathBuf, time::Instant};
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub geometry: compile::Config,
    pub quadrature_order: usize,
    pub frequency_hz: f64,
    pub epsilon_r: f64,
    pub solve_method: String,
    pub memory_budget_bytes: usize,
    pub source_block_size: usize,
    pub gmres_restart: usize,
    pub max_iterations: usize,
    pub relative_residual: f64,
    pub angular_order: usize,
    pub compression_tolerance: f64,
    pub compression_block_size: usize,
    pub formulation: String,
    pub rigid_pair_reuse: bool,
    pub quadrature_policy: String,
    pub adaptive_relative_tolerance: f64,
    pub assembly_workers: usize,
    pub rigid_pair_cache_bytes: usize,
    pub true_residual_method: String,
    pub operator_spool_budget_bytes: usize,
    pub preconditioner_policy: String,
    pub port_only: bool,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            geometry: Default::default(),
            quadrature_order: 4,
            frequency_hz: 2.4e9,
            epsilon_r: 2.2,
            solve_method: "dense".into(),
            memory_budget_bytes: 1_500_000_000,
            source_block_size: 192,
            gmres_restart: 40,
            max_iterations: 600,
            relative_residual: 1e-6,
            angular_order: 16,
            compression_tolerance: 1e-8,
            compression_block_size: 96,
            formulation: "direct_sheet".into(),
            rigid_pair_reuse: false,
            quadrature_policy: "fixed_reference".into(),
            adaptive_relative_tolerance: 1e-4,
            assembly_workers: 1,
            rigid_pair_cache_bytes: 64 * 1024 * 1024,
            true_residual_method: "reassembled".into(),
            operator_spool_budget_bytes: 4 * 1024 * 1024 * 1024,
            preconditioner_policy: "geometric_budget_thin_layer_v2".into(),
            port_only: false,
        }
    }
}
/// The exact existing production numerical policy; admission/qualification of a
/// process using it remains separate from these requested settings.
pub fn original_policy() -> Config {
    Config {
        geometry: compile::Config {
            max_step_m: 0.0025,
            mesh_policy: "graded".into(),
            local_refinement: 1,
            ..Default::default()
        },
        solve_method: "compressed".into(),
        memory_budget_bytes: 8 * 1024 * 1024 * 1024,
        rigid_pair_reuse: true,
        quadrature_policy: "adaptive_near".into(),
        assembly_workers: 2,
        rigid_pair_cache_bytes: 256 * 1024 * 1024,
        true_residual_method: "spooled_uncompressed".into(),
        preconditioner_policy: preconditioner::DIRECT_POLICY.into(),
        ..Default::default()
    }
}
pub struct SpoolOwner {
    pub root: PathBuf,
    pub child: String,
    pub identity: Value,
    pub safety_reserve_bytes: u64,
}
#[derive(Serialize)]
pub struct Output {
    pub discretization: compile::Discretization,
    pub solution: dense::Solution,
    pub postprocessing: postprocess::Output,
    pub diagnostics: Value,
}
fn check(cancel: &dyn Fn() -> bool) -> Result<()> {
    if cancel() {
        Err(Error {
            code: "cancelled",
            message: "Surface calculation cancelled".into(),
        })
    } else {
        Ok(())
    }
}
fn bytes(v: u128) -> Result<usize> {
    usize::try_from(v).map_err(|_| Error::domain("Surface allocation dimensions overflow"))
}
fn merge(a: &mut Value, b: Value) {
    if let (Some(a), Some(b)) = (a.as_object_mut(), b.as_object()) {
        a.extend(b.clone());
    }
}
pub fn validate(c: &Config, points: Option<&[Vec3]>, spool: Option<&SpoolOwner>) -> Result<()> {
    validate_settings(c, points, spool.is_some())
}
fn validate_settings(c: &Config, points: Option<&[Vec3]>, has_spool: bool) -> Result<()> {
    let preconditions = [
        "geometric_budget_thin_layer_v2",
        "equilibrated_geometric_budget_thin_layer_v3",
        "equilibrated_geometric_shift_1e_minus4_v4",
        "equilibrated_geometric_shift_1e_minus3_v4",
        "equilibrated_geometric_shift_1e_minus2_v4",
        preconditioner::POLICY,
        preconditioner::DIRECT_POLICY,
    ];
    if !c.frequency_hz.is_finite()
        || c.frequency_hz <= 0.
        || !c.epsilon_r.is_finite()
        || c.epsilon_r < 1.
        || !["dense", "matrix_free", "compressed"].contains(&c.solve_method.as_str())
        || !["reassembled", "spooled_uncompressed"].contains(&c.true_residual_method.as_str())
        || c.true_residual_method == "spooled_uncompressed"
            && (c.solve_method != "compressed" || !has_spool)
        || !preconditions.contains(&c.preconditioner_policy.as_str())
        || c.operator_spool_budget_bytes == 0
        || !(1..=8).contains(&c.assembly_workers)
        || !(1..=192).contains(&c.source_block_size)
        || !["trace", "direct_sheet"].contains(&c.formulation.as_str())
        || !["fixed_reference", "adaptive_near"].contains(&c.quadrature_policy.as_str())
        || !c.adaptive_relative_tolerance.is_finite()
        || c.adaptive_relative_tolerance <= 0.
        || c.adaptive_relative_tolerance >= 1.
        || c.memory_budget_bytes < 1_000_000
        || c.memory_budget_bytes as u64 > 8 * 1024 * 1024 * 1024
        || !(2..=32).contains(&c.quadrature_order)
        || !(2..=64).contains(&c.angular_order)
        || c.relative_residual <= 0.
        || c.relative_residual >= 1.
        || !c.relative_residual.is_finite()
        || c.gmres_restart == 0
        || c.max_iterations == 0
        || c.gmres_restart > c.memory_budget_bytes / 16
        || c.max_iterations > c.memory_budget_bytes / 8
        || c.rigid_pair_cache_bytes > c.memory_budget_bytes
        || !c.compression_tolerance.is_finite()
        || c.compression_tolerance <= 0.
        || c.compression_tolerance >= 1.
        || c.port_only && points.is_some()
        || points.is_some_and(|p| p.len() > 200000 || p.iter().flatten().any(|v| !v.is_finite()))
    {
        return Err(Error::domain(
            "Surface physical, numerical, postprocessing or owned-spool input is not admitted",
        ));
    }
    #[cfg(not(feature = "flexible-superlu"))]
    if c.solve_method == "compressed"
        && ![preconditioner::POLICY, preconditioner::DIRECT_POLICY]
            .contains(&c.preconditioner_policy.as_str())
    {
        return Err(Error::domain(
            "Requested sparse policy requires the explicit native SuperLU build; no other inverse is substituted",
        ));
    }
    Ok(())
}
/// Static physical mesh and worst-case array plan. This neither reserves a
/// process nor grants scientific qualification. A runtime must separately own
/// the returned hard-memory policy and a writable spool before dispatch.
pub fn estimate(c: &Config, observation_count: usize) -> Result<Value> {
    validate_settings(c, None, c.true_residual_method == "spooled_uncompressed")?;
    if observation_count > 200000 || c.port_only && observation_count != 0 {
        return Err(Error::domain(
            "Observation roster exceeds the declared postprocessing domain",
        ));
    }
    let d = compile::compile(&c.geometry)?;
    let nc = d.conductor_basis_indices.len();
    let nd = d.basis.count();
    let n = nc + 2 * nd;
    let quad = |block: usize| -> Result<usize> {
        Ok((64 * 1024 * 1024).max(bytes(
            2048 * d.basis.triangles.len().min(block) as u128
                * (c.quadrature_order * c.quadrature_order).max(24) as u128
                + 16 * 1024 * 1024,
        )?))
    };
    let mut block = c.source_block_size;
    if c.solve_method != "dense" {
        while block > 1 && quad(block)? > (64 * 1024 * 1024).max(c.memory_budget_bytes / 4) {
            block = (block / 2).max(1);
        }
    }
    let cache = if c.rigid_pair_reuse {
        c.rigid_pair_cache_bytes
    } else {
        0
    };
    let spool_bytes = if c.true_residual_method == "spooled_uncompressed" {
        bytes(16 * (n as u128).pow(2))?
    } else {
        0
    };
    if spool_bytes > c.operator_spool_budget_bytes {
        return Err(Error::domain(
            "Complete exact rows exceed the declared spool budget",
        ));
    }
    let (peak, plan) = if c.solve_method == "compressed" {
        let p = assembly::estimate(
            &d,
            &assembly::Config {
                frequency_hz: c.frequency_hz,
                epsilon_r: c.epsilon_r,
                quadrature_order: c.quadrature_order,
                source_block_size: block,
                block_size: c.compression_block_size,
                tolerance: c.compression_tolerance,
                memory_budget: c.memory_budget_bytes,
                restart: c.gmres_restart,
                formulation: &c.formulation,
                preconditioner_policy: &c.preconditioner_policy,
                assembly_workers: c.assembly_workers,
                cache_reserved_bytes: cache,
            },
            if spool_bytes > 0 {
                Some((32 * 1024 * 1024).min(spool_bytes))
            } else {
                None
            },
        )?;
        (
            p.planned_peak_bytes,
            json!({"operator_upper_bytes":p.operator_upper_bytes,"row_groups":p.grouping.groups.len(),"reserved_workspace_bytes":p.reserved_workspace_bytes,"runtime_reserve_bytes":p.runtime_reserve_bytes,"preconditioner":p.plan}),
        )
    } else if c.solve_method == "dense" {
        let peak = bytes(
            16 * (6 * (nd as u128).pow(2) + (n as u128).pow(2))
                .max(3 * (n as u128).pow(2) + 32 * n as u128)
                + quad(block)? as u128 * c.assembly_workers as u128
                + cache as u128,
        )?;
        (peak, json!({"dense_array_limit_bytes":512*1024*1024usize}))
    } else {
        let peak = bytes(
            iterative::workspace_bytes(
                n,
                iterative::Config {
                    restart: c.gmres_restart,
                    max_iterations: c.max_iterations,
                    relative_tolerance: c.relative_residual,
                    max_bytes: c.memory_budget_bytes,
                },
            )? as u128
                + quad(block)? as u128 * c.assembly_workers as u128
                + cache as u128,
        )?;
        (peak, json!({"matrix_free":true}))
    };
    if peak > c.memory_budget_bytes {
        return Err(Error::domain("Static array plan exceeds declared budget"));
    }
    Ok(
        json!({"schema":"metaclaw.flexible-surface-resource-plan/1","unknowns":n,"conductor_unknowns":nc,"dielectric_unknowns":nd,"triangles":d.basis.triangles.len(),"array_peak_bound_bytes":peak,"requested_memory_budget_bytes":c.memory_budget_bytes,"exact_spool_bytes":spool_bytes,"requested_spool_budget_bytes":c.operator_spool_budget_bytes,"spool_buffer_bytes":(32*1024*1024).min(spool_bytes),"observation_count":observation_count,"source_block_size":block,"physical_mesh_and_quadrature_unchanged":true,"assembly_worker_limit":c.assembly_workers,"actual_assembly_workers":1,"plan":plan,"runtime_resource_admitted":false,"scientifically_qualified":false}),
    )
}
pub fn solve(
    c: &Config,
    points: Option<&[Vec3]>,
    owner: Option<&SpoolOwner>,
    cancel: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(Value) -> Result<()>,
) -> Result<Output> {
    execute(c, points, owner, None, cancel, progress)
}
/// Recovery consumes an already immutable reader. The exact physical binding
/// is checked before any rows enter a fresh spool or a new preconditioner.
pub fn solve_recovered(
    c: &Config,
    points: Option<&[Vec3]>,
    owner: Option<&SpoolOwner>,
    mut artifact: super::retained::VerifiedArtifact,
    cancel: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(Value) -> Result<()>,
) -> Result<Output> {
    let result = if c.port_only
        || c.solve_method != "compressed"
        || c.true_residual_method != "spooled_uncompressed"
    {
        Err(Error::domain(
            "Retained operator recovery requires full postprocessing, compressed iteration and a fresh exact residual spool",
        ))
    } else {
        execute(c, points, owner, Some(&mut artifact), cancel, progress)
    };
    match artifact.close() {
        Ok(receipt) => result.map(|mut v| {
            v.diagnostics["operator_recovery_cleanup"] = receipt;
            v
        }),
        Err(cleanup) => Err(Error::numerical(format!(
            "{}; recovered reader cleanup remains unverified: {cleanup}",
            result
                .as_ref()
                .err()
                .map_or("Calculation finished".into(), ToString::to_string)
        ))),
    }
}
fn execute(
    c: &Config,
    points: Option<&[Vec3]>,
    owner: Option<&SpoolOwner>,
    mut recovered: Option<&mut super::retained::VerifiedArtifact>,
    cancel: &dyn Fn() -> bool,
    progress: &mut dyn FnMut(Value) -> Result<()>,
) -> Result<Output> {
    validate(c, points, owner)?;
    check(cancel)?;
    let start = Instant::now();
    progress(json!({"phase":"geometry","elapsed_s":start.elapsed().as_secs_f64()}))?;
    let d = compile::compile(&c.geometry)?;
    let nc = d.conductor_basis_indices.len();
    let nd = d.basis.count();
    let n = nc + 2 * nd;
    let quad = |block: usize| -> Result<usize> {
        Ok((64 * 1024 * 1024).max(bytes(
            2048 * d.basis.triangles.len().min(block) as u128
                * (c.quadrature_order * c.quadrature_order).max(24) as u128
                + 16 * 1024 * 1024,
        )?))
    };
    let mut block = c.source_block_size;
    if c.solve_method != "dense" {
        while block > 1 && quad(block)? > (64 * 1024 * 1024).max(c.memory_budget_bytes / 4) {
            block = (block / 2).max(1);
        }
    }
    if let Some(source) = recovered.as_mut() {
        source.validate_binding(&d,&json!({"frequency_hz":c.frequency_hz,"epsilon_r":c.epsilon_r,"max_step_m":c.geometry.max_step_m,"mesh_policy":c.geometry.mesh_policy,"local_refinement":c.geometry.local_refinement,"formulation":c.formulation,"quadrature_order":c.quadrature_order,"quadrature_policy":c.quadrature_policy,"adaptive_relative_tolerance":c.adaptive_relative_tolerance,"source_block_size":block,"rigid_pair_reuse":c.rigid_pair_reuse,"rigid_pair_cache_bytes":c.rigid_pair_cache_bytes,"assembly_workers":c.assembly_workers,"operator_kernel_revision":quadrature::KERNEL_REVISION}),cancel)?;
        let timing = source.diagnostics();
        if timing["producer_elapsed_to_complete_rows_s"]
            .as_f64()
            .is_none_or(|v| !v.is_finite() || v <= 0.)
            || ["capture_copy_s", "validation_s"]
                .iter()
                .any(|k| timing[k].as_f64().is_none_or(|v| !v.is_finite() || v < 0.))
        {
            return Err(Error::domain(
                "Recovered operator has invalid original/copy/validation timing provenance",
            ));
        }
    }
    let cache_reserved = if c.rigid_pair_reuse {
        c.rigid_pair_cache_bytes
    } else {
        0
    };
    let mut ext = pair_cache::Cache::new(cache_reserved / 2);
    let mut interior = pair_cache::Cache::new(cache_reserved / 2);
    let mut adaptive_diagnostics = adaptive::Diagnostics::default();
    let policy = format!(
        "{}:{}:{:.17}:{}",
        c.quadrature_policy,
        quadrature::KERNEL_REVISION,
        c.adaptive_relative_tolerance,
        c.quadrature_order
    );
    let mut evaluator =
        |basis: &super::basis::Basis, t: usize, s: &[usize], f: f64, e: C, o: usize| {
            let mut direct =
                |b: &super::basis::Basis, t: usize, s: &[usize], f: f64, e: C, o: usize| {
                    if c.quadrature_policy == "adaptive_near" {
                        adaptive::local(
                            b,
                            t,
                            s,
                            f,
                            e,
                            o,
                            adaptive::Config {
                                relative_tolerance: c.adaptive_relative_tolerance,
                                ..Default::default()
                            },
                            &mut adaptive_diagnostics,
                            cancel,
                        )
                    } else {
                        operator::local(b, t, s, f, e, o)
                    }
                };
            if c.rigid_pair_reuse {
                let cache = if e == C(1., 0.) {
                    &mut ext
                } else {
                    &mut interior
                };
                cache.evaluate(
                    basis,
                    t,
                    s,
                    pair_cache::Signature {
                        frequency_hz: f,
                        epsilon_r: e,
                        order: o,
                        policy: policy.clone(),
                    },
                    c.quadrature_policy == "adaptive_near",
                    &mut direct,
                    cancel,
                )
            } else {
                direct(basis, t, s, f, e, o)
            }
        };
    let eta = (operator::MU0 / operator::EPS0).sqrt();
    let scaling: Vec<_> = (0..n)
        .map(|i| if i >= nc + nd { eta } else { 1. })
        .collect();
    let mut rhs = vec![C::ZERO; n];
    for (i, &w) in d.port_vector.iter().enumerate() {
        rhs[i] = C(w, 0.);
    }
    let mut diagnostics = json!({"backend":"flex_surface_mom_v1","frequency_hz":c.frequency_hz,"epsilon_r":c.epsilon_r,"curvature_m_inv":c.geometry.curvature_m_inv,"max_step_m":c.geometry.max_step_m,"quadrature_order":c.quadrature_order,"source_block_size":block,"requested_source_block_size":c.source_block_size,"memory_scheduler":{"source_block_reduced":block<c.source_block_size,"physical_mesh_and_quadrature_unchanged":true},"mesh_policy":c.geometry.mesh_policy,"local_refinement":c.geometry.local_refinement,"rigid_pair_reuse":c.rigid_pair_reuse,"rigid_pair_cache_bytes":c.rigid_pair_cache_bytes,"rigid_pair_coordinate_tolerance_m":if c.rigid_pair_reuse{Some(1e-14)}else{None},"quadrature_policy":c.quadrature_policy,"adaptive_relative_tolerance":c.adaptive_relative_tolerance,"operator_kernel_revision":quadrature::KERNEL_REVISION,"field_kernel_revision":quadrature::KERNEL_REVISION,"assembly_workers":c.assembly_workers,"actual_assembly_workers":1,"rigid_rotation":c.geometry.rotation,"rigid_translation_m":c.geometry.translation_m,"gmres_restart":c.gmres_restart,"max_iterations":c.max_iterations,"compression_tolerance":c.compression_tolerance,"compression_block_size":c.compression_block_size,"preconditioner_policy":if c.solve_method=="compressed"{c.preconditioner_policy.as_str()}else{"not_applicable"},"memory_budget_bytes":c.memory_budget_bytes,"unknowns":n,"conductor_unknowns":nc,"dielectric_unknowns":nd,"triangle_count":d.basis.triangles.len(),"solve_method":c.solve_method,"true_residual_method":if c.solve_method=="dense"{"dense_original_matrix"}else{c.true_residual_method.as_str()},"operator_spool_budget_bytes":c.operator_spool_budget_bytes,"preparation_s":start.elapsed().as_secs_f64()});
    let mut spool = if c.true_residual_method == "spooled_uncompressed" {
        let own = owner.unwrap();
        Some(RawRowSpool::create(
            n,
            &own.root,
            &own.child,
            own.identity.clone(),
            c.operator_spool_budget_bytes,
            32 * 1024 * 1024,
            own.safety_reserve_bytes,
            cancel,
        )?)
    } else {
        None
    };
    let assembly_started = Instant::now();
    let execution = (|| -> Result<dense::Solution> {
        if c.solve_method == "dense" {
            let planned = bytes(
                16 * (6 * (nd as u128).pow(2) + (n as u128).pow(2))
                    .max(3 * (n as u128).pow(2) + 32 * n as u128)
                    + quad(block)? as u128 * c.assembly_workers as u128
                    + cache_reserved as u128,
            )?;
            if planned > c.memory_budget_bytes {
                return Err(Error::domain(
                    "Dense assembly/solve actual array lifetime exceeds declared budget",
                ));
            }
            let mut matrix = rows::assemble(
                &d,
                &(0..n).collect::<Vec<_>>(),
                c.frequency_hz,
                C(c.epsilon_r, 0.),
                c.quadrature_order,
                block,
                &c.formulation,
                c.memory_budget_bytes,
                &mut evaluator,
                cancel,
            )?;
            for i in 0..n {
                for j in 0..n {
                    matrix[i * n + j] = matrix[i * n + j] / (scaling[i] * scaling[j]);
                }
            }
            diagnostics["assembly_s"] = json!(assembly_started.elapsed().as_secs_f64());
            diagnostics["planned_peak_array_bytes"] = json!(planned);
            progress(
                json!({"phase":"linear_solve","elapsed_s":start.elapsed().as_secs_f64(),"unknowns":n}),
            )?;
            let solved = Instant::now();
            let result = dense::solve(
                &d,
                &operator::Coupled {
                    count: n,
                    values: matrix,
                    formulation: c.formulation.clone(),
                },
                c.relative_residual,
                c.memory_budget_bytes.min(512 * 1024 * 1024),
                cancel,
            )?;
            diagnostics["linear_solve_s"] = json!(solved.elapsed().as_secs_f64());
            return Ok(result);
        }
        let request_tolerance = c.relative_residual
            * if c.solve_method == "compressed" {
                0.1
            } else {
                1.
            };
        let settings = iterative::Config {
            restart: c.gmres_restart,
            max_iterations: c.max_iterations,
            relative_tolerance: request_tolerance,
            max_bytes: c.memory_budget_bytes,
        };
        let planned = iterative::workspace_bytes(n, settings)?
            .checked_add(quad(block)? * c.assembly_workers + cache_reserved)
            .ok_or_else(|| Error::domain("Iterative workspace overflow"))?;
        if planned > c.memory_budget_bytes {
            return Err(Error::domain(
                "Matrix-free Krylov and quadrature workspace exceed budget",
            ));
        }
        let prepared = if c.solve_method == "compressed" {
            let has_recovered = recovered.is_some();
            let mut source = |indices: &[usize], cancel: &dyn Fn() -> bool| {
                recovered.as_mut().unwrap().read_rows(indices, cancel)
            };
            Some(assembly::prepare_with_rows(
                &d,
                &assembly::Config {
                    frequency_hz: c.frequency_hz,
                    epsilon_r: c.epsilon_r,
                    quadrature_order: c.quadrature_order,
                    source_block_size: block,
                    block_size: c.compression_block_size,
                    tolerance: c.compression_tolerance,
                    memory_budget: c.memory_budget_bytes,
                    restart: c.gmres_restart,
                    formulation: &c.formulation,
                    preconditioner_policy: &c.preconditioner_policy,
                    assembly_workers: c.assembly_workers,
                    cache_reserved_bytes: cache_reserved,
                },
                &mut evaluator,
                spool.as_mut(),
                if has_recovered {
                    Some(&mut source)
                } else {
                    None
                },
                cancel,
                &mut |detail| {
                    let mut p = json!({"phase":"compressed_assembly","elapsed_s":start.elapsed().as_secs_f64()});
                    merge(&mut p, detail);
                    progress(p)
                },
            )?)
        } else {
            None
        };
        if prepared.is_some() {
            diagnostics["block_assembly_and_compression_s"] =
                json!(assembly_started.elapsed().as_secs_f64());
        }
        let mut factor = if let Some(p) = &prepared {
            progress(
                json!({"phase":"preconditioner","elapsed_s":start.elapsed().as_secs_f64(),"unknowns":n}),
            )?;
            let f = factor::build(
                p,
                &c.preconditioner_policy,
                c.memory_budget_bytes,
                &rhs,
                cancel,
            )?;
            merge(&mut diagnostics, p.diagnostics.clone());
            merge(&mut diagnostics, f.diagnostics().clone());
            Some(f)
        } else {
            None
        };
        // Explicitly close the native factor on every post-build path, including
        // cancellation, progress delivery errors and rejected GMRES iterates.
        let solved_result = (|| -> Result<dense::Solution> {
            diagnostics["assembly_s"] = json!(assembly_started.elapsed().as_secs_f64());
            let solved = Instant::now();
            progress(
                json!({"phase":"linear_solve","elapsed_s":start.elapsed().as_secs_f64(),"unknowns":n}),
            )?;
            let mut action = |x: &[C]| {
                if let Some(p) = &prepared {
                    compressed::action(&p.blocks, n, x, cancel)
                } else {
                    rows::action(
                        &d,
                        x,
                        c.frequency_hz,
                        C(c.epsilon_r, 0.),
                        c.quadrature_order,
                        block,
                        &c.formulation,
                        c.memory_budget_bytes,
                        &mut evaluator,
                        cancel,
                    )
                }
            };
            let has_factor = factor.is_some();
            let mut precondition = |x: &[C]| factor.as_mut().unwrap().solve(x, cancel);
            let result = iterative::solve(
                &rhs,
                settings,
                &mut action,
                if has_factor {
                    Some(&mut precondition)
                } else {
                    None
                },
                cancel,
                &mut |i, r| {
                    progress(
                        json!({"phase":"linear_solve","elapsed_s":start.elapsed().as_secs_f64(),"unknowns":n,"completed_iterations":i,"maximum_iterations":c.max_iterations,"preconditioned_relative_residual":r}),
                    )
                },
            )?;
            diagnostics["gmres_s"] = json!(solved.elapsed().as_secs_f64());
            progress(json!({"phase":"true_residual","elapsed_s":start.elapsed().as_secs_f64()}))?;
            let residual_started = Instant::now();
            let mut original = |x: &[C]| {
                if let Some(s) = spool.as_mut() {
                    s.matvec(x, cancel)
                } else {
                    rows::action(
                        &d,
                        x,
                        c.frequency_hz,
                        C(c.epsilon_r, 0.),
                        c.quadrature_order,
                        block,
                        &c.formulation,
                        c.memory_budget_bytes,
                        &mut evaluator,
                        cancel,
                    )
                }
            };
            let residual =
                iterative::relative_residual(&rhs, &result.solution, &mut original, cancel)?;
            diagnostics["true_residual_s"] = json!(residual_started.elapsed().as_secs_f64());
            diagnostics["gmres_iterations"] = json!(result.iterations);
            diagnostics["gmres_exit_code"] = json!(result.exit_code);
            diagnostics["gmres_preconditioned_relative_history"] =
                json!(result.preconditioned_relative_history);
            diagnostics["gmres_requested_relative_tolerance"] = json!(request_tolerance);
            diagnostics["linear_solve_s"] = json!(solved.elapsed().as_secs_f64());
            if result.exit_code != 0 {
                return Err(Error::numerical(format!(
                    "Surface GMRES failed after {} inner iterations (code{}, true residual{residual})",
                    result.iterations, result.exit_code
                )));
            }
            dense::normalize_coefficients(
                &d,
                result
                    .solution
                    .iter()
                    .zip(&scaling)
                    .map(|(x, s)| *x * *s)
                    .collect(),
                residual,
                c.relative_residual,
                &c.formulation,
            )
        })();
        if let Some(f) = factor.as_mut() {
            match f.close() {
                Ok(receipt) => diagnostics["preconditioner_cleanup"] = receipt,
                Err(cleanup) => {
                    return Err(Error::numerical(format!(
                        "{}; factor cleanup remains unverified: {cleanup}",
                        solved_result
                            .as_ref()
                            .err()
                            .map_or("Calculation finished".into(), ToString::to_string)
                    )));
                }
            }
        }
        solved_result
    })();
    // On both success and error, release the exact owned spool before returning.
    if let Some(s) = spool.as_mut() {
        if let Err(cleanup) = s.close() {
            return Err(Error::numerical(format!(
                "{}; spool cleanup remains unverified: {cleanup}",
                execution
                    .as_ref()
                    .err()
                    .map_or("Calculation finished".into(), ToString::to_string)
            )));
        }
        diagnostics["operator_spool"] = json!(s.diagnostics());
    }
    let solution = execution?;
    drop(evaluator);
    diagnostics["rigid_pair_cache"] =
        json!({"exterior":ext.diagnostics(),"interior":interior.diagnostics()});
    diagnostics["adaptive_integration"] = json!(adaptive_diagnostics);
    progress(
        json!({"phase":if c.port_only {"port_diagnostics"}else{"fields_and_radiation"},"elapsed_s":start.elapsed().as_secs_f64(),"observation_count":points.map_or(0,|p|p.len())}),
    )?;
    let post_started = Instant::now();
    let postprocessing = postprocess::evaluate(
        &d,
        &solution,
        points,
        postprocess::Config {
            frequency_hz: c.frequency_hz,
            epsilon_r: c.epsilon_r,
            quadrature_order: c.quadrature_order,
            angular_order: c.angular_order,
            port_only: c.port_only,
        },
        cancel,
    )?;
    merge(&mut diagnostics, postprocessing.diagnostics.clone());
    diagnostics["field_and_radiation_s"] = json!(if c.port_only {
        0.
    } else {
        post_started.elapsed().as_secs_f64()
    });
    diagnostics["total_s"] = json!(start.elapsed().as_secs_f64());
    diagnostics["angular_order"] = json!(c.angular_order);
    if let Some(source) = recovered.as_ref() {
        let mut provenance = source.diagnostics();
        provenance["fresh_operator_assembly"] = json!(false);
        provenance["new_preconditioner_policy"] = json!(c.preconditioner_policy);
        provenance["recovery_execution_s"] = diagnostics["total_s"].clone();
        provenance["recompression_s"] = diagnostics["block_assembly_and_compression_s"].clone();
        provenance["preconditioner_preparation_s"] =
            diagnostics["preconditioner_preparation_s"].clone();
        provenance["assembly_timing_semantics"] =
            json!("retained exact rows recompressed; original elapsed is separate");
        let original = provenance["producer_elapsed_to_complete_rows_s"]
            .as_f64()
            .unwrap();
        let extra = provenance["capture_copy_s"].as_f64().unwrap()
            + provenance["validation_s"].as_f64().unwrap();
        let total = diagnostics["total_s"].as_f64().unwrap() + original + extra;
        if !total.is_finite() {
            return Err(Error::domain("Cumulative recovery timing overflow"));
        }
        diagnostics["total_s"] = json!(total);
        diagnostics["total_timing_semantics"] = json!(
            "cumulative original elapsed through rows plus capture, validation and recovery execution"
        );
        diagnostics["operator_recovery"] = provenance;
    }

    progress(
        json!({"phase":"completed","elapsed_s":start.elapsed().as_secs_f64(),"true_scaled_relative_residual":solution.true_scaled_relative_residual}),
    )?;
    Ok(Output {
        discretization: d,
        solution,
        postprocessing,
        diagnostics,
    })
}
