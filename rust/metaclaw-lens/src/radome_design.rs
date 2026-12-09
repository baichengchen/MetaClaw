//! Embedded HARP periodic-cell design table for the v2 procedural radome
//! (`metahz.lens-radome-harp-design/1`), the `polar-rings-square-footprint/1`
//! tessellation and the commanded-phase level rule.
//! The table supplies cell responses; it is not itself a field solve.
use crate::radome_contract::C0;
use metaclaw_contracts::ApiError;
use num_complex::Complex64 as C;
use serde_json::Value;
use std::{f64::consts::PI, sync::OnceLock};

type Result<T> = std::result::Result<T, ApiError>;

pub const DESIGN_SCHEMA: &str = "metahz.lens-radome-harp-design/1";
pub const DESIGN_ID: &str = "radome-60ghz-1m-harp-v1";
pub const STATUS_RETAINED: &str = "retained_harp_study";
pub const STATUS_PLACEHOLDER: &str = "development_placeholder_not_for_release";
pub const TESSELLATION_RULE: &str = "polar-rings-square-footprint/1";
pub const FREQUENCY_HZ: f64 = 60e9;
pub const CAP_RADIUS_M: f64 = 0.5;
pub const FOOTPRINT_CELLS: u64 = 1000;
pub const RING_COUNT: usize = 866;
pub const FULL_RING_COUNT: usize = 540;
pub const CELL_COUNT: u64 = 1_188_973;
pub const LEVEL_COUNT: usize = 87;
/// Source and target the retained coupled-strip data were solved for.
pub const SOURCE_M: [f64; 3] = [0., 0., 0.];
pub const TARGET_M: [f64; 3] = [0., 0., 3000.];
/// Assumed material and realization the HARP cell library was solved for. The
/// asset must carry exactly these values; the built-in preset and the page's
/// validator use the same constants.
pub const EPSILON_R: f64 = 2.57;
pub const LOSS_TANGENT: f64 = 0.015;
pub const MIN_THICKNESS_M: f64 = 0.0004;
pub const MAX_THICKNESS_M: f64 = 0.009;
pub const THICKNESS_STEP_M: f64 = 0.0001;
/// Bounds shared with the page's validator (`lens-radome-design.ts`).
const MAX_TEXT_UNITS: usize = 20_000;
const MAX_SECTORS: u64 = 10_000_000;
const MAX_DEPTH: usize = 12;
/// Byte-identical copy of the frontend's `radome-1m/design.json`.
pub const RAW_DESIGN: &str = include_str!("../assets/radome_v2_harp_design.json");
const TWO_PI: f64 = 2. * PI;

/// Cell arc `a` = lambda/8 at 60 GHz.
pub fn cell_arc_m() -> f64 {
    C0 / FREQUENCY_HZ / 8.
}
/// Half footprint `H` = 1000 a / 2.
pub fn half_footprint_m() -> f64 {
    FOOTPRINT_CELLS as f64 * cell_arc_m() / 2.
}
/// Free-space wavenumber at the design frequency.
pub fn wavenumber() -> f64 {
    2. * PI * FREQUENCY_HZ / C0
}

/// Maps a phase to (-pi, pi].
pub fn wrap_phase(x: f64) -> f64 {
    let y = x.rem_euclid(TWO_PI);
    if y > PI { y - TWO_PI } else { y }
}
/// The level in `0..principal` minimising |wrap(delay[l] - d)|; ties resolve to the smaller level.
pub fn level_for_delay(delay: &[f64], principal: usize, d: f64) -> usize {
    let mut best = 0;
    let mut error = f64::INFINITY;
    for (level, value) in delay.iter().enumerate().take(principal) {
        let e = wrap_phase(value - d).abs();
        if e < error {
            best = level;
            error = e;
        }
    }
    best
}
/// Focal ring phase k (R + |t - q_r| - |t|) with `t` = target - source.
pub fn focal_phase(k: f64, radius: f64, theta: f64, t: [f64; 3]) -> f64 {
    let q = [radius * theta.sin(), 0., radius * theta.cos()];
    let d = [t[0] - q[0], t[1] - q[1], t[2] - q[2]];
    k * (radius + (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
        - (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt())
}

/// One polar ring of the tessellation.
#[derive(Clone, Debug)]
pub struct Ring {
    pub index: usize,
    pub theta: f64,
    pub rho: f64,
    /// R cos(theta): the z coordinate of every sector centre relative to the source.
    pub z: f64,
    pub sectors: usize,
    pub cells: usize,
    /// Exact spherical band area shared equally between the ring's sectors.
    pub area: f64,
}
impl Ring {
    fn new(index: usize, arc: f64, radius: f64) -> Self {
        let theta = (index as f64 + 0.5) * arc / radius;
        let rho = radius * theta.sin();
        let sectors = ((TWO_PI * rho / arc + 0.5).floor() as usize).max(1);
        let area = TWO_PI
            * radius
            * radius
            * ((index as f64 * arc / radius).cos() - ((index + 1) as f64 * arc / radius).cos())
            / sectors as f64;
        Self {
            index,
            theta,
            rho,
            z: radius * theta.cos(),
            sectors,
            cells: 0,
            area,
        }
    }
    /// Sector centre relative to the source, and whether it lies in the footprint.
    pub fn sector(&self, j: usize, half: f64) -> ([f64; 3], bool) {
        let phi = TWO_PI * (j as f64 + 0.5) / self.sectors as f64;
        let x = self.rho * phi.cos();
        let y = self.rho * phi.sin();
        ([x, y, self.z], x.abs() <= half && y.abs() <= half)
    }
}
/// The recomputed `polar-rings-square-footprint/1` tessellation.
#[derive(Clone, Debug)]
pub struct Tessellation {
    pub arc: f64,
    pub radius: f64,
    pub half: f64,
    pub rings: Vec<Ring>,
    pub cell_count: u64,
    pub full_ring_count: usize,
}
pub fn tessellate(arc: f64, radius: f64, half: f64) -> Tessellation {
    let mut rings = Vec::new();
    let mut cell_count = 0u64;
    for index in 0..1_000_000 {
        let mut ring = Ring::new(index, arc, radius);
        ring.cells = (0..ring.sectors)
            .filter(|&j| ring.sector(j, half).1)
            .count();
        if ring.cells == 0 && ring.rho > half {
            break;
        }
        cell_count += ring.cells as u64;
        rings.push(ring);
    }
    let full_ring_count = rings.iter().take_while(|r| r.cells == r.sectors).count();
    Tessellation {
        arc,
        radius,
        half,
        rings,
        cell_count,
        full_ring_count,
    }
}
/// Ring-order cell cursor: yields (ring index, centre relative to the source).
pub struct Cells<'a> {
    tessellation: &'a Tessellation,
    ring: usize,
    sector: usize,
}
impl<'a> Cells<'a> {
    pub fn new(tessellation: &'a Tessellation) -> Self {
        Self {
            tessellation,
            ring: 0,
            sector: 0,
        }
    }
}
impl Iterator for Cells<'_> {
    type Item = (usize, [f64; 3]);
    fn next(&mut self) -> Option<Self::Item> {
        let t = self.tessellation;
        while self.ring < t.rings.len() {
            let ring = &t.rings[self.ring];
            while self.sector < ring.sectors {
                let j = self.sector;
                self.sector += 1;
                let (q, inside) = ring.sector(j, t.half);
                if inside {
                    return Some((self.ring, q));
                }
            }
            self.ring += 1;
            self.sector = 0;
        }
        None
    }
}

/// Per-ring data of one retained design.
#[derive(Clone, Debug)]
pub struct Profile {
    pub levels: Vec<usize>,
    pub coupled_transmission: Vec<C>,
}
/// Validated embedded design asset.
#[derive(Clone, Debug)]
pub struct Design {
    pub status: String,
    pub revision_utc: String,
    pub source: [f64; 3],
    pub target: [f64; 3],
    pub material_name: String,
    pub epsilon_r: f64,
    pub loss_tangent: f64,
    pub min_thickness: f64,
    pub max_thickness: f64,
    pub thickness_step: f64,
    pub principal_level_count: usize,
    pub transmission: Vec<C>,
    pub airy: Vec<C>,
    pub delay: Vec<f64>,
    pub theta: Vec<f64>,
    pub target_phase: Vec<f64>,
    pub phase_command: Vec<f64>,
    pub focal: Profile,
    pub compensated: Profile,
    pub sectors_per_ring: Vec<usize>,
    pub cells_per_ring: Vec<usize>,
    pub tessellation: Tessellation,
}
impl Design {
    pub fn level_for_delay(&self, d: f64) -> usize {
        level_for_delay(&self.delay, self.principal_level_count, d)
    }
    pub fn thickness(&self, level: usize) -> f64 {
        self.min_thickness + level as f64 * self.thickness_step
    }
    pub fn is_retained(&self) -> bool {
        self.status == STATUS_RETAINED
    }
}

fn fail<T>(message: impl Into<String>) -> Result<T> {
    Err(ApiError::invalid(format!(
        "Radome HARP design asset invalid: {}",
        message.into()
    )))
}
fn finite(v: &Value, name: &str) -> Result<f64> {
    match v.as_f64().filter(|x| x.is_finite()) {
        Some(x) => Ok(x),
        None => fail(format!("{name} must be a finite number")),
    }
}
fn bounded(v: &Value, lo: f64, hi: f64, name: &str) -> Result<f64> {
    match finite(v, name)? {
        x if lo <= x && x <= hi => Ok(x),
        _ => fail(format!("{name} must lie in [{lo}, {hi}]")),
    }
}
fn non_negative(v: &Value, name: &str) -> Result<f64> {
    bounded(v, 0., f64::INFINITY, name)
}
/// An integer in `lo..=hi`. An integral float token such as `12.0` counts: the
/// page reads the same bytes through `JSON.parse`, which cannot tell it from `12`.
fn integer(v: &Value, lo: u64, hi: u64, name: &str) -> Result<u64> {
    let n = v.as_u64().or_else(|| {
        v.as_f64()
            .filter(|x| x.fract() == 0. && (0. ..=9_007_199_254_740_992.).contains(x))
            .map(|x| x as u64)
    });
    match n.filter(|n| (lo..=hi).contains(n)) {
        Some(n) => Ok(n),
        None => fail(format!("{name} must be an integer in {lo}..={hi}")),
    }
}
/// ECMAScript `String.prototype.trim` white space, so both validators agree on a blank string.
fn js_white_space(c: char) -> bool {
    matches!(
        c,
        '\u{9}'..='\u{d}'
            | ' '
            | '\u{a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
            | '\u{feff}'
    )
}
/// Text of at most 20,000 UTF-16 units; blank only where `allow_blank` says so.
fn text_of(v: &Value, name: &str, allow_blank: bool) -> Result<String> {
    match v.as_str().filter(|s| {
        (allow_blank || !s.chars().all(js_white_space))
            && s.encode_utf16().count() <= MAX_TEXT_UNITS
    }) {
        Some(s) => Ok(s.to_owned()),
        None => fail(format!("{name} must be text")),
    }
}
fn text(v: &Value, name: &str) -> Result<String> {
    text_of(v, name, false)
}
fn list<'a>(v: &'a Value, name: &str) -> Result<&'a [Value]> {
    match v.as_array() {
        Some(a) => Ok(a),
        None => fail(format!("{name} must be an array")),
    }
}
fn array<'a>(v: &'a Value, len: usize, name: &str) -> Result<&'a [Value]> {
    match v.as_array().filter(|a| a.len() == len) {
        Some(a) => Ok(a),
        None => fail(format!("{name} must be an array of length {len}")),
    }
}
fn numbers(v: &Value, len: usize, name: &str) -> Result<Vec<f64>> {
    array(v, len, name)?
        .iter()
        .map(|x| finite(x, name))
        .collect()
}
fn levels(values: &[Value], name: &str) -> Result<Vec<usize>> {
    values
        .iter()
        .map(|x| integer(x, 0, LEVEL_COUNT as u64 - 1, name).map(|n| n as usize))
        .collect()
}
fn texts(v: &Value, name: &str) -> Result<()> {
    for line in list(v, name)? {
        text(line, name)?;
    }
    Ok(())
}
fn complexes(v: &Value, len: usize, name: &str) -> Result<Vec<C>> {
    array(v, len, name)?
        .iter()
        .map(|pair| {
            let p = array(pair, 2, name)?;
            Ok(C::new(finite(&p[0], name)?, finite(&p[1], name)?))
        })
        .collect()
}
fn vector3(v: &Value, name: &str) -> Result<[f64; 3]> {
    let a = numbers(v, 3, name)?;
    Ok([a[0], a[1], a[2]])
}
fn object<'a>(v: &'a Value, name: &str) -> Result<&'a serde_json::Map<String, Value>> {
    match v.as_object() {
        Some(o) => Ok(o),
        None => fail(format!("{name} must be an object")),
    }
}
/// Every number is finite and nothing nests deeper than the page's validator allows.
fn all_finite(v: &Value, depth: usize) -> bool {
    depth <= MAX_DEPTH
        && match v {
            Value::Number(n) => n.as_f64().is_some_and(f64::is_finite),
            Value::Array(a) => a.iter().all(|x| all_finite(x, depth + 1)),
            Value::Object(o) => o.values().all(|x| all_finite(x, depth + 1)),
            _ => true,
        }
}
fn profile(v: &Value, name: &str) -> Result<Profile> {
    object(v, name)?;
    Ok(Profile {
        levels: levels(
            array(&v["levels"], RING_COUNT, &format!("{name}.levels"))?,
            &format!("{name}.levels"),
        )?,
        coupled_transmission: complexes(
            &v["coupled_transmission"],
            RING_COUNT,
            &format!("{name}.coupled_transmission"),
        )?,
    })
}

/// The value of an optional key: `None` only when the key is absent. A present
/// `null` is a value and fails the caller's type check, as on the page.
fn optional<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.as_object().and_then(|o| o.get(key))
}
/// Optional non-negative finite numbers of one object.
fn optional_non_negative(v: &Value, keys: &[&str], name: &str) -> Result<()> {
    for key in keys {
        if let Some(x) = optional(v, key) {
            non_negative(x, &format!("{name}.{key}"))?;
        }
    }
    Ok(())
}
/// The three numerical profiles of the mesh check and the ablation table.
const MESH_PROFILES: [&str; 3] = ["search", "production", "long"];
/// The three scalar Kirchhoff cases the study driver recorded.
pub const KIRCHHOFF_CASES: [&str; 3] = ["focal", "compensated", "focal_unit_cell_model"];
const MAX_KIRCHHOFF_PROBES: usize = 1000;

/// One row table of the group coupling study (display data). Rows may carry the
/// optional window metric fields; unknown row keys are tolerated.
fn group_study(v: &Value, name: &str) -> Result<()> {
    object(v, name)?;
    non_negative(
        &v["unit_cell_rms_relative_error"],
        &format!("{name}.unit_cell_rms_relative_error"),
    )?;
    for row in list(&v["rows"], &format!("{name}.rows"))? {
        object(row, &format!("{name}.rows entries"))?;
        integer(&row["n"], 1, 1000, &format!("{name}.rows n"))?;
        integer(
            &row["groups"],
            0,
            MAX_SECTORS,
            &format!("{name}.rows groups"),
        )?;
        non_negative(&row["rms_relative_error"], "rms_relative_error")?;
        non_negative(&row["max_relative_error"], "max_relative_error")?;
        optional_non_negative(
            row,
            &[
                "window_rms_error",
                "window_unit_cell_rms_error",
                "ascent_efficiency",
            ],
            &format!("{name}.rows"),
        )?;
        if let Some(windows) = optional(row, "windows") {
            integer(windows, 0, MAX_SECTORS, &format!("{name}.rows windows"))?;
        }
    }
    Ok(())
}
/// Optional `performance.scalar_kirchhoff_check`: per case, probe offsets, the
/// lens and bare intensities at them (same length) and the target enhancement.
fn kirchhoff_check(performance: &Value) -> Result<()> {
    let Some(check) = optional(performance, "scalar_kirchhoff_check") else {
        return Ok(());
    };
    object(check, "performance.scalar_kirchhoff_check")?;
    for case in KIRCHHOFF_CASES {
        let Some(entry) = optional(check, case) else {
            continue;
        };
        let name = format!("performance.scalar_kirchhoff_check.{case}");
        object(entry, &name)?;
        let offsets = list(&entry["offsets_m"], &format!("{name}.offsets_m"))?;
        if offsets.is_empty() || offsets.len() > MAX_KIRCHHOFF_PROBES {
            return fail(format!(
                "{name}.offsets_m must hold 1 to {MAX_KIRCHHOFF_PROBES} offsets"
            ));
        }
        for offset in offsets {
            vector3(offset, &format!("{name}.offsets_m"))?;
        }
        for key in ["intensity", "bare_intensity"] {
            for x in array(&entry[key], offsets.len(), &format!("{name}.{key}"))? {
                non_negative(x, &format!("{name}.{key}"))?;
            }
        }
        finite(
            &entry["target_enhancement_dB"],
            &format!("{name}.target_enhancement_dB"),
        )?;
    }
    Ok(())
}
/// `performance.mesh_check` is an object; its optional `focal` and `compensated`
/// entries hold optional efficiencies per profile, and `profiles` optional texts.
fn mesh_check(performance: &Value) -> Result<()> {
    let check = &performance["mesh_check"];
    object(check, "performance.mesh_check")?;
    for design in ["focal", "compensated"] {
        if let Some(entry) = optional(check, design) {
            let name = format!("performance.mesh_check.{design}");
            object(entry, &name)?;
            optional_non_negative(entry, &MESH_PROFILES, &name)?;
        }
    }
    if let Some(profiles) = optional(check, "profiles") {
        object(profiles, "performance.mesh_check.profiles")?;
        for key in MESH_PROFILES {
            if let Some(line) = optional(profiles, key) {
                text(line, &format!("performance.mesh_check.profiles.{key}"))?;
            }
        }
    }
    Ok(())
}
/// Optional `performance.ablation` rows: design text, efficiency and profile.
fn ablation(performance: &Value) -> Result<()> {
    let Some(rows) = optional(performance, "ablation") else {
        return Ok(());
    };
    for row in list(rows, "performance.ablation")? {
        object(row, "performance.ablation entries")?;
        text(&row["design"], "performance.ablation design")?;
        non_negative(&row["efficiency"], "performance.ablation efficiency")?;
        if !row["profile"]
            .as_str()
            .is_some_and(|p| MESH_PROFILES.contains(&p))
        {
            return fail("performance.ablation profile must be search, production or long");
        }
    }
    Ok(())
}
/// Display data (contract section 2): types, ranges and finiteness only; the
/// values are not hard-coded. The checks mirror `validateRadomeDesign` in the
/// page's `lens-radome-design.ts`, so both accept the same files.
fn display_data(v: &Value) -> Result<()> {
    for zone in list(&v["zone_curves"], "zone_curves")? {
        object(zone, "zone_curves entries")?;
        integer(
            &zone["period_cells"],
            1,
            100_000,
            "zone_curves period_cells",
        )?;
        bounded(
            &zone["deflection_deg"],
            -180.,
            180.,
            "zone_curves deflection_deg",
        )?;
        for key in ["naive_levels", "best_levels"] {
            levels(
                list(&zone[key], &format!("zone_curves {key}"))?,
                &format!("zone_curves {key}"),
            )?;
        }
        for key in ["naive_power_efficiency", "best_power_efficiency"] {
            finite(&zone[key], &format!("zone_curves {key}"))?;
        }
    }
    object(&v["group_study"], "group_study")?;
    for key in ["focal", "compensated"] {
        group_study(&v["group_study"][key], &format!("group_study.{key}"))?;
    }
    let performance = &v["performance"];
    object(performance, "performance")?;
    text_of(&performance["reference"], "performance.reference", true)?;
    for key in [
        "focal_unit_cell_model_efficiency",
        "focal_coupled_efficiency",
        "compensated_coupled_efficiency",
        "improvement_dB",
    ] {
        finite(&performance[key], key)?;
    }
    for band in list(&performance["bands"], "performance.bands")? {
        object(band, "performance.bands entries")?;
        numbers(
            &band["theta_range_deg"],
            2,
            "performance.bands theta_range_deg",
        )?;
        integer(&band["cells"], 0, CELL_COUNT, "performance.bands cells")?;
        finite(&band["focal"], "performance.bands focal")?;
        finite(&band["compensated"], "performance.bands compensated")?;
    }
    optional_non_negative(
        performance,
        &[
            "focal_coupled_efficiency_volume_route",
            "compensated_coupled_efficiency_volume_route",
        ],
        "performance",
    )?;
    if let Some(quantity) = optional(performance, "bands_quantity") {
        text(quantity, "performance.bands_quantity")?;
    }
    kirchhoff_check(performance)?;
    mesh_check(performance)?;
    ablation(performance)?;
    let provenance = &v["provenance"];
    object(provenance, "provenance")?;
    text(&provenance["solver"], "provenance.solver")?;
    for key in ["mesh", "search_mesh"] {
        // `mesh` is required; `search_mesh` only when present.
        if key == "search_mesh" && optional(provenance, key).is_none() {
            continue;
        }
        let mesh = &provenance[key];
        object(mesh, &format!("provenance.{key}"))?;
        non_negative(&mesh["per_pitch"], &format!("provenance.{key}.per_pitch"))?;
        non_negative(&mesh["dz_m"], &format!("provenance.{key}.dz_m"))?;
    }
    text_of(&provenance["study_root"], "provenance.study_root", true)?;
    text(&provenance["created_utc"], "provenance.created_utc")?;
    texts(&provenance["notes"], "provenance.notes")?;
    texts(&v["limitations"], "limitations")
}

/// Parses and validates a design asset per contract section 2.
pub fn parse_design(raw: &str) -> Result<Design> {
    let v: Value = serde_json::from_str(raw)
        .map_err(|e| ApiError::invalid(format!("Radome HARP design asset is not JSON: {e}")))?;
    object(&v, "design asset")?;
    if !all_finite(&v, 0) {
        return fail("every number must be finite and nesting at most 12 levels deep");
    }
    if v["schema"] != DESIGN_SCHEMA || v["id"] != DESIGN_ID {
        return fail("schema or id differs");
    }
    let status = text(&v["status"], "status")?;
    if status != STATUS_RETAINED && status != STATUS_PLACEHOLDER {
        return fail("unknown status");
    }
    let revision_utc = text(&v["revision_utc"], "revision_utc")?;
    let arc = cell_arc_m();
    if v["frequency_Hz"].as_f64() != Some(FREQUENCY_HZ)
        || v["cell_arc_m"].as_f64() != Some(arc)
        || v["cap_radius_m"].as_f64() != Some(CAP_RADIUS_M)
        || array(&v["footprint_cells"], 2, "footprint_cells")?
            .iter()
            .any(|n| n.as_f64() != Some(FOOTPRINT_CELLS as f64))
    {
        return fail("frequency, cell arc, radius or footprint differs from the fixed geometry");
    }
    let source = vector3(&v["source_m"], "source_m")?;
    let target = vector3(&v["target_m"], "target_m")?;
    if source != SOURCE_M || target != TARGET_M {
        return fail(format!(
            "source_m and target_m must be {SOURCE_M:?} m and {TARGET_M:?} m, the positions the coupled data were solved for"
        ));
    }
    let material = &v["material"];
    object(material, "material")?;
    let material_name = text(&material["name"], "material.name")?;
    let epsilon_r = finite(&material["epsilon_r"], "epsilon_r")?;
    let loss_tangent = finite(&material["loss_tangent"], "loss_tangent")?;
    let realization = &v["realization"];
    object(realization, "realization")?;
    let min_thickness = finite(&realization["min_thickness_m"], "min_thickness_m")?;
    let max_thickness = finite(&realization["max_thickness_m"], "max_thickness_m")?;
    let thickness_step = finite(&realization["thickness_step_m"], "thickness_step_m")?;
    if epsilon_r != EPSILON_R || loss_tangent != LOSS_TANGENT {
        return fail(format!(
            "material must be the HARP library material: epsilon_r {EPSILON_R}, loss tangent {LOSS_TANGENT}"
        ));
    }
    if min_thickness != MIN_THICKNESS_M
        || max_thickness != MAX_THICKNESS_M
        || thickness_step != THICKNESS_STEP_M
    {
        return fail(format!(
            "realization must be the HARP library thickness range: {MIN_THICKNESS_M} m to {MAX_THICKNESS_M} m in {THICKNESS_STEP_M} m steps"
        ));
    }

    let t = &v["tessellation"];
    object(t, "tessellation")?;
    if t["rule"] != TESSELLATION_RULE
        || t["ring_count"].as_f64() != Some(RING_COUNT as f64)
        || t["full_ring_count"].as_f64() != Some(FULL_RING_COUNT as f64)
        || t["cell_count"].as_f64() != Some(CELL_COUNT as f64)
    {
        return fail("tessellation rule or counts differ");
    }
    // Each entry is bounded before the sum: 866 rings of at most 10^7 sectors cannot overflow.
    let sectors_per_ring: Vec<usize> =
        array(&t["sectors_per_ring"], RING_COUNT, "sectors_per_ring")?
            .iter()
            .map(|n| integer(n, 1, MAX_SECTORS, "sectors_per_ring").map(|n| n as usize))
            .collect::<Result<_>>()?;
    let cells_per_ring: Vec<usize> = array(&t["cells_per_ring"], RING_COUNT, "cells_per_ring")?
        .iter()
        .zip(&sectors_per_ring)
        .map(|(n, &sectors)| integer(n, 0, sectors as u64, "cells_per_ring").map(|n| n as usize))
        .collect::<Result<_>>()?;
    if cells_per_ring.iter().map(|&n| n as u64).sum::<u64>() != CELL_COUNT {
        return fail("cells_per_ring does not sum to cell_count");
    }
    let tessellation = tessellate(arc, CAP_RADIUS_M, half_footprint_m());
    if tessellation.rings.len() != RING_COUNT
        || tessellation.cell_count != CELL_COUNT
        || tessellation.full_ring_count != FULL_RING_COUNT
        || tessellation
            .rings
            .iter()
            .zip(sectors_per_ring.iter().zip(&cells_per_ring))
            .any(|(r, (&s, &c))| r.sectors != s || r.cells != c)
    {
        return fail("recomputed tessellation differs from the stored per-ring arrays");
    }

    let u = &v["unit_cell_library"];
    object(u, "unit_cell_library")?;
    if u["level_count"].as_f64() != Some(LEVEL_COUNT as f64) {
        return fail("level_count must be 87");
    }
    if ((min_thickness + (LEVEL_COUNT - 1) as f64 * thickness_step) - max_thickness).abs() > 1e-9 {
        return fail("87 levels do not span the realization thickness range");
    }
    let transmission = complexes(&u["transmission"], LEVEL_COUNT, "transmission")?;
    let airy = complexes(&u["airy"], LEVEL_COUNT, "airy")?;
    let delay = numbers(&u["delay_rad"], LEVEL_COUNT, "delay_rad")?;
    if delay[0] != 0. || delay.windows(2).any(|w| w[1] <= w[0]) {
        return fail("delay_rad must start at 0 and increase strictly");
    }
    let principal_level_count = integer(
        &u["principal_level_count"],
        2,
        LEVEL_COUNT as u64,
        "principal_level_count",
    )? as usize;
    if delay.iter().filter(|&&d| d < TWO_PI).count() != principal_level_count {
        return fail("principal_level_count differs from the number of delays below 2 pi");
    }
    non_negative(
        &u["max_abs_difference_from_airy"],
        "max_abs_difference_from_airy",
    )?;
    non_negative(&u["max_abs_power_closure"], "max_abs_power_closure")?;
    if transmission.iter().any(|t| t.norm() == 0.) {
        return fail("unit-cell transmission must be nonzero");
    }

    let rings = &v["rings"];
    object(rings, "rings")?;
    let theta = numbers(&rings["theta_rad"], RING_COUNT, "theta_rad")?;
    let target_phase = numbers(&rings["target_phase_rad"], RING_COUNT, "target_phase_rad")?;
    let focal = profile(&rings["focal"], "focal")?;
    let compensated = profile(&rings["compensated"], "compensated")?;
    let phase_command = numbers(
        &rings["compensated"]["phase_command_rad"],
        RING_COUNT,
        "compensated.phase_command_rad",
    )?;

    display_data(&v)?;
    Ok(Design {
        status,
        revision_utc,
        source,
        target,
        material_name,
        epsilon_r,
        loss_tangent,
        min_thickness,
        max_thickness,
        thickness_step,
        principal_level_count,
        transmission,
        airy,
        delay,
        theta,
        target_phase,
        phase_command,
        focal,
        compensated,
        sectors_per_ring,
        cells_per_ring,
        tessellation,
    })
}

/// The embedded asset, parsed and validated once.
pub fn design() -> Result<&'static Design> {
    static DESIGN: OnceLock<std::result::Result<Design, String>> = OnceLock::new();
    DESIGN
        .get_or_init(|| parse_design(RAW_DESIGN).map_err(|e| e.message))
        .as_ref()
        .map_err(|message| ApiError::invalid(message.clone()))
}
