#![cfg(all(feature = "flexible-numerics", target_os = "windows"))]
use metaclaw_rfdesign::flexible_surface::solve;

#[test]
fn original_policy_estimate_preserves_physics_and_requires_separate_resource_owner() {
    let c = solve::original_policy();
    let v = solve::estimate(&c, 129 * 129 + 6).unwrap();
    assert_eq!(v["unknowns"], 13754);
    assert_eq!(v["triangles"], 4296);
    assert_eq!(v["exact_spool_bytes"], 3_026_760_256_u64);
    assert_eq!(
        v["array_peak_bound_bytes"],
        v["plan"]["preconditioner"]["planned_peak_bytes"]
    );
    assert_eq!(v["runtime_resource_admitted"], false);
    assert_eq!(v["scientifically_qualified"], false);
    assert_eq!(v["actual_assembly_workers"], 1);
    assert!(solve::validate(&c, None, None).is_err());
    let mut low = c.clone();
    low.memory_budget_bytes = 512 * 1024 * 1024;
    assert!(solve::estimate(&low, 129 * 129 + 6).is_err());
    low = c.clone();
    low.operator_spool_budget_bytes = 1024;
    assert!(solve::estimate(&low, 129 * 129 + 6).is_err());
}

#[test]
fn allocation_overflow_and_port_observations_refuse_before_physical_work() {
    let mut c = solve::Config::default();
    c.gmres_restart = usize::MAX;
    assert!(solve::estimate(&c, 0).is_err());
    c = solve::Config::default();
    c.max_iterations = usize::MAX;
    assert!(solve::estimate(&c, 0).is_err());
    c = solve::Config::default();
    c.rigid_pair_cache_bytes = usize::MAX;
    assert!(solve::estimate(&c, 0).is_err());
    c = solve::Config::default();
    c.port_only = true;
    assert!(solve::estimate(&c, 1).is_err());
    c = solve::Config::default();
    c.compression_tolerance = f64::NAN;
    assert!(solve::estimate(&c, 0).is_err());
}
