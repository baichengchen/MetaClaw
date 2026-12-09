//! Model-specific admission. Array estimates, process limits and currently
//! available host resources are separate facts, never numerical qualification.
use super::*;
pub(super) const PRINTED_BYTES: u64 = 8 * 1024 * 1024 * 1024;
#[cfg(any(test, all(windows, feature = "flexible-printed")))]
pub(super) const HOST_RESERVE: u64 = 2 * 1024 * 1024 * 1024;
#[cfg(any(test, all(windows, feature = "flexible-printed")))]
pub(super) const DISK_RESERVE: u64 = 1024 * 1024 * 1024;

pub(super) fn cap(config: &Config, model: Model) -> Result<u64> {
    match model {
        Model::Wire => Ok(config.memory_limit_bytes),
        Model::Printed if config.printed_memory_limit_bytes == Some(PRINTED_BYTES) => {
            #[cfg(all(windows,feature="flexible-printed"))]
            { super::printed::validate_profile()?; Ok(PRINTED_BYTES) }
            #[cfg(not(all(windows,feature="flexible-printed")))]
            { Err("This worker build has no original printed numerical backend".into()) }
        }
        Model::Printed => Err("Printed execution requires its explicit original 8 GiB process policy; the wire limit is never reused".into()),
    }
}

#[cfg(any(test, all(windows, feature = "flexible-printed")))]
pub(super) fn admit(plan: &Value, cap: u64, available: u64, disk: u64) -> Result<Value> {
    let peak = plan["array_peak_bound_bytes"]
        .as_u64()
        .ok_or("Array bound missing")?;
    let spool = plan["exact_spool_bytes"]
        .as_u64()
        .ok_or("Spool bound missing")?;
    if plan["schema"] != "metaclaw.flexible-surface-resource-plan/1"
        || cap != PRINTED_BYTES
        || plan["requested_memory_budget_bytes"].as_u64() != Some(cap)
        || peak == 0
        || peak > cap
        || spool == 0
        || plan["requested_spool_budget_bytes"]
            .as_u64()
            .is_none_or(|n| spool > n)
        || plan["observation_count"] != 16647
        || plan["physical_mesh_and_quadrature_unchanged"] != true
        || cap.checked_add(HOST_RESERVE).is_none_or(|n| n > available)
        || spool.checked_add(DISK_RESERVE).is_none_or(|n| n > disk)
    {
        return Err("Printed original plan, process cap, current free memory or spool reserve is not admitted".into());
    }
    let mut public = json!({});
    for k in [
        "unknowns",
        "conductor_unknowns",
        "dielectric_unknowns",
        "triangles",
        "array_peak_bound_bytes",
        "exact_spool_bytes",
        "observation_count",
        "assembly_worker_limit",
        "actual_assembly_workers",
    ] {
        public[k] = plan[k].clone();
    }
    Ok(
        json!({"schema":"metaclaw.flexible-model-resource-admission/1",
        "model":"printed","plan":public,"process_memory_limit_bytes":cap,
        "available_physical_memory_bytes":available,"host_reserve_bytes":HOST_RESERVE,
        "available_spool_bytes":disk,"spool_reserve_bytes":DISK_RESERVE,
        "runtime_resource_admitted":true,"scientifically_qualified":false,
        "measured_peak_memory_bytes":null,"recorded_at":now()?}),
    )
}

#[cfg(all(windows, feature = "flexible-printed"))]
pub(super) fn current(root: &Path) -> Result<(u64, u64)> {
    use std::os::windows::ffi::OsStrExt;
    #[repr(C)]
    struct Memory {
        length: u32,
        load: u32,
        total: u64,
        available: u64,
        total_page: u64,
        available_page: u64,
        total_virtual: u64,
        available_virtual: u64,
        extended: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(memory: *mut Memory) -> i32;
        fn GetDiskFreeSpaceExW(
            path: *const u16,
            available: *mut u64,
            total: *mut u64,
            free: *mut u64,
        ) -> i32;
    }
    store::safe(root)?;
    let mut m = Memory {
        length: std::mem::size_of::<Memory>() as u32,
        load: 0,
        total: 0,
        available: 0,
        total_page: 0,
        available_page: 0,
        total_virtual: 0,
        available_virtual: 0,
        extended: 0,
    };
    let path: Vec<u16> = root.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut disk = 0;
    // SAFETY: exact MEMORYSTATUSEX layout, initialized length, writable outputs
    // and a NUL-terminated immutable path to the checked owned directory.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0
        || unsafe {
            GetDiskFreeSpaceExW(
                path.as_ptr(),
                &mut disk,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        } == 0
    {
        return Err(std::io::Error::last_os_error().to_string());
    }
    Ok((m.available, disk))
}

#[cfg(all(windows, feature = "flexible-printed"))]
pub(super) fn printed(root: &Path, state: usize, limit: u64) -> Result<Value> {
    let mut c = metaclaw_rfdesign::flexible_surface::solve::original_policy();
    c.geometry.curvature_m_inv = contract::curvature(state)?;
    let plan = metaclaw_rfdesign::flexible_surface::solve::estimate(&c, 16647)
        .map_err(|e| e.to_string())?;
    let (memory, disk) = current(root)?;
    admit(&plan, limit, memory, disk)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn plan() -> Value {
        json!({"schema":"metaclaw.flexible-surface-resource-plan/1",
        "array_peak_bound_bytes":8239631024u64,"requested_memory_budget_bytes":PRINTED_BYTES,
        "exact_spool_bytes":3026760256u64,"requested_spool_budget_bytes":4u64<<30,
        "observation_count":16647,"physical_mesh_and_quadrature_unchanged":true,
        "plan":{"large_private_mask":"never public"}})
    }
    #[test]
    fn printed_resource_limits_never_inherit_wire_or_promote_array_plan() {
        let p = plan();
        let r = admit(&p, PRINTED_BYTES, PRINTED_BYTES + HOST_RESERVE, 5 << 30).unwrap();
        assert_eq!(r["scientifically_qualified"], false);
        assert!(r["measured_peak_memory_bytes"].is_null());
        assert!(r["plan"].get("plan").is_none());
        for (cap, mem, disk) in [
            (512 << 20, 12 << 30, 5 << 30),
            (PRINTED_BYTES, PRINTED_BYTES + HOST_RESERVE - 1, 5 << 30),
            (PRINTED_BYTES, 12 << 30, 3026760256 + DISK_RESERVE - 1),
        ] {
            assert!(admit(&p, cap, mem, disk).is_err());
        }
        let mut p = p;
        p["array_peak_bound_bytes"] = json!(PRINTED_BYTES + 1);
        assert!(admit(&p, PRINTED_BYTES, 20 << 30, 10 << 30).is_err());
    }
}
