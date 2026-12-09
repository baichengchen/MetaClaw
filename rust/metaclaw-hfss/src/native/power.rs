//! Independent native field-integral power primitives. No balance remainder,
//! geometry mutation, solver launch, or implicit normalization is permitted.
use super::{
    scripting::{Client, Positional},
    wire as w,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeSet, io::Read, path::Path};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    CopperSurface,
    CopperVolume,
    DielectricVolume,
    CartesianFlux {
        axis: usize,
    },
    /// Diagnostic only: the native whole-object normal is not automatically
    /// the explicit outward normal of a closed vacuum sampling surface.
    NativeNormalFlux,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Integral {
    pub kind: Kind,
    pub object: String,
    pub solution: String,
    pub frequency_hz: f64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    pub quantity: String,
    pub object: String,
    pub surface: bool,
    pub cartesian_component: Option<usize>,
    pub value_w: f64,
    pub frequency_hz: f64,
    pub solution: String,
    pub operations: Value,
    pub intrinsics: Value,
    pub raw_path: std::path::PathBuf,
}
impl Integral {
    pub fn validate(&self) -> Result<(), String> {
        let Some((setup, sweep)) = self.solution.split_once(" : ") else {
            return Err("Explicit setup and solved sweep required".into());
        };
        if !super::name(&self.object)
            || !super::name(setup)
            || !super::name(sweep)
            || !self.frequency_hz.is_finite()
            || self.frequency_hz <= 0.
            || self.frequency_hz > 1e15
            || matches!(self.kind, Kind::CartesianFlux { axis } if axis > 2)
        {
            return Err("Invalid independent power integral contract".into());
        }
        Ok(())
    }
    pub fn quantity(&self) -> &'static str {
        match self.kind {
            Kind::CopperSurface => "SurfaceLossDensity",
            Kind::CopperVolume | Kind::DielectricVolume => "VolumeLossDensity",
            Kind::CartesianFlux { .. } | Kind::NativeNormalFlux => "Poynting",
        }
    }
    pub fn surface(&self) -> bool {
        !matches!(self.kind, Kind::CopperVolume | Kind::DielectricVolume)
    }
    pub fn component(&self) -> Option<usize> {
        match self.kind {
            Kind::CartesianFlux { axis } => Some(axis),
            _ => None,
        }
    }
    /// Exact method order used by the original production scalar_integral.
    pub fn operations(&self) -> Result<Value, String> {
        self.validate()?;
        let mut ops = vec![
            json!(["CalcStack", ["clear"]]),
            json!(["EnterQty", [self.quantity()]]),
        ];
        match self.kind {
            Kind::CartesianFlux { axis } => ops.extend([
                json!(["CalcOp", ["Real"]]),
                json!(["CalcOp", [(["ScalarX", "ScalarY", "ScalarZ"][axis])]]),
                json!(["EnterSurf", [self.object]]),
                json!(["CalcOp", ["SurfaceValue"]]),
            ]),
            Kind::NativeNormalFlux => ops.extend([
                json!(["CalcOp", ["Real"]]),
                json!(["CalcOp", ["Normal"]]),
                json!(["CalcOp", ["Dot"]]),
                json!(["EnterSurf", [self.object]]),
                json!(["CalcOp", ["SurfaceValue"]]),
            ]),
            Kind::CopperSurface => ops.push(json!(["EnterSurf", [self.object]])),
            Kind::CopperVolume | Kind::DielectricVolume => {
                ops.push(json!(["EnterVol", [self.object]]))
            }
        }
        ops.push(json!(["CalcOp", ["Integrate"]]));
        Ok(json!(ops))
    }
    pub fn intrinsics(&self) -> Result<Value, String> {
        self.validate()?;
        Ok(json!([
            "Freq:=",
            format!("{}Hz", self.frequency_hz),
            "Phase:=",
            "0deg"
        ]))
    }
    pub fn record(&self, value_w: f64, path: &Path) -> Result<Record, String> {
        self.validate()?;
        // Preserve signed raw values; passive aggregate admission is separate.
        if !value_w.is_finite() {
            return Err("Nonfinite power integral".into());
        }
        Ok(Record {
            quantity: self.quantity().into(),
            object: self.object.clone(),
            surface: self.surface(),
            cartesian_component: self.component(),
            value_w,
            frequency_hz: self.frequency_hz,
            solution: self.solution.clone(),
            operations: self.operations()?,
            intrinsics: self.intrinsics()?,
            raw_path: path.into(),
        })
    }
}

/// Parse the exact final real scalar, preserving signed diagnostic flux. A
/// finite decimal grammar excludes Rust-only spellings such as `inf`/`NaN`.
pub fn parse_scalar(text: &str) -> Result<f64, String> {
    if text.is_empty() || text.len() > 1024 * 1024 || text.contains('\0') {
        return Err("Native scalar empty, oversized or contains NUL".into());
    }
    let token = text
        .trim_start_matches('\u{feff}')
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .ok_or("Missing native scalar")?
        .trim();
    let b = token.as_bytes();
    let mut p = usize::from(b.first().is_some_and(|v| *v == b'+' || *v == b'-'));
    let mut digits = 0;
    while p < b.len() && b[p].is_ascii_digit() {
        p += 1;
        digits += 1;
    }
    if p < b.len() && b[p] == b'.' {
        p += 1;
        while p < b.len() && b[p].is_ascii_digit() {
            p += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return Err("Native scalar is not explicit decimal".into());
    }
    if p < b.len() && (b[p] == b'e' || b[p] == b'E') {
        p += 1;
        if p < b.len() && (b[p] == b'+' || b[p] == b'-') {
            p += 1;
        }
        let start = p;
        while p < b.len() && b[p].is_ascii_digit() {
            p += 1;
        }
        if p == start {
            return Err("Native scalar exponent missing".into());
        }
    }
    if p != b.len() {
        return Err("Native scalar has extra content".into());
    }
    token
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or("Nonfinite native scalar".into())
}
pub fn read_scalar(path: &Path) -> Result<f64, String> {
    super::reject_links(path)?;
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let before = file.metadata().map_err(|e| e.to_string())?;
    if !before.is_file() || before.len() == 0 || before.len() > 1024 * 1024 {
        return Err("Bounded regular integral file required".into());
    }
    let mut text = String::new();
    (&mut file)
        .take(1024 * 1024 + 1)
        .read_to_string(&mut text)
        .map_err(|e| e.to_string())?;
    let after = file.metadata().map_err(|e| e.to_string())?;
    if before.len() != after.len() || before.modified().ok() != after.modified().ok() {
        return Err("Integral changed during read".into());
    }
    parse_scalar(&text)
}
/// The caller owns verified geometry, material/source readback and session.
/// This primitive neither supplies a missing channel nor certifies that owner.
pub async fn export(
    client: &mut Client,
    calc: &w::Service,
    path: &Path,
    request: &Integral,
) -> Result<Record, String> {
    request.validate()?;
    super::reject_links(path)?;
    if !path.is_absolute() || path.exists() || !path.parent().is_some_and(Path::is_dir) {
        return Err("Fresh owned absolute integral destination required".into());
    }
    let ops = request.operations()?;
    // Always attempt calculator stack cleanup, including after export errors.
    let result = async {
        for row in ops.as_array().expect("constructed") {
            let method = match row[0].as_str().expect("constructed") {
                "CalcStack" => w::Method::CalcStack,
                "EnterQty" => w::Method::EnterQty,
                "EnterSurf" => w::Method::EnterSurf,
                "EnterVol" => w::Method::EnterVol,
                "CalcOp" => w::Method::CalcOp,
                _ => return Err("Unsupported integral operation".into()),
            };
            let _: w::Empty = client
                .call(
                    calc,
                    method,
                    w::text(row[1][0].as_str().expect("constructed")),
                )
                .await?;
        }
        let _: w::Empty = client
            .call(
                calc,
                w::Method::CalculatorWrite,
                Positional(vec![
                    json!(path),
                    json!(["Solution:=", request.solution]),
                    request.intrinsics()?,
                ]),
            )
            .await?;
        let value = read_scalar(path)?;
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|e| e.to_string())?
            .sync_all()
            .map_err(|e| e.to_string())?;
        request.record(value, path)
    }
    .await;
    let cleanup: Result<w::Empty, String> = client
        .call(calc, w::Method::CalcStack, w::text("clear"))
        .await;
    match (result, cleanup) {
        (Ok(value), Ok(_)) => Ok(value),
        (Err(e), Ok(_)) => Err(e),
        (r, Err(e)) => Err(format!(
            "Integral result: {}; calculator cleanup failed: {e}",
            r.err().unwrap_or_else(|| "exported".into())
        )),
    }
}

/// Ordered physical loss owners with caller-selected original filenames. The
/// caller must already have independently verified material, geometry and
/// source identity. This helper preserves addition order and performs no
/// normalization, alias merging or scientific qualification.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LossBatch {
    pub kind: Kind,
    pub owners: Vec<String>,
    pub filenames: Vec<String>,
    pub solution: String,
    pub frequency_hz: f64,
    pub require_each_nonnegative: bool,
}
impl LossBatch {
    pub fn validate(&self) -> Result<(), String> {
        if !matches!(
            self.kind,
            Kind::CopperSurface | Kind::CopperVolume | Kind::DielectricVolume
        ) || self.owners.is_empty()
            || self.owners.len() > 4096
            || self.filenames.len() != self.owners.len()
            || self.owners.iter().collect::<BTreeSet<_>>().len() != self.owners.len()
            || self.filenames.iter().collect::<BTreeSet<_>>().len() != self.filenames.len()
        {
            return Err("Complete unique ordered loss owners and filenames required".into());
        }
        for (owner, file) in self.owners.iter().zip(&self.filenames) {
            Integral {
                kind: self.kind,
                object: owner.clone(),
                solution: self.solution.clone(),
                frequency_hz: self.frequency_hz,
            }
            .validate()?;
            if file.len() > 128
                || !file.ends_with(".fld")
                || file.matches('.').count() != 1
                || !file
                    .bytes()
                    .all(|v| v.is_ascii_alphanumeric() || matches!(v, b'_' | b'-' | b'.'))
            {
                return Err("Loss filename must be a bounded owned .fld basename".into());
            }
        }
        Ok(())
    }
    pub fn total(&self, root: &Path, records: &[Record]) -> Result<f64, String> {
        self.validate()?;
        if records.len() != self.owners.len() {
            return Err("Loss owner count differs".into());
        }
        for ((owner, file), r) in self.owners.iter().zip(&self.filenames).zip(records) {
            if &r.object != owner
                || r.raw_path != root.join(file)
                || (self.require_each_nonnegative && r.value_w < 0.)
            {
                return Err(
                    "Loss owner order, raw path or passive per-owner constraint differs".into(),
                );
            }
        }
        sum_losses(
            self.kind,
            &self.owners,
            self.frequency_hz,
            &self.solution,
            records,
        )
    }
}
pub async fn export_losses(
    client: &mut Client,
    calc: &w::Service,
    root: &Path,
    request: &LossBatch,
) -> Result<(f64, Vec<Record>), String> {
    request.validate()?;
    super::reject_links(root)?;
    if !root.is_absolute() || !root.is_dir() {
        return Err("Existing owned absolute loss directory required".into());
    }
    // Refuse every collision before exporting the first owner.
    if request
        .filenames
        .iter()
        .any(|file| root.join(file).exists())
    {
        return Err("Loss artifact already exists; never overwrite or reuse it".into());
    }
    let mut records = Vec::with_capacity(request.owners.len());
    for (owner, file) in request.owners.iter().zip(&request.filenames) {
        let spec = Integral {
            kind: request.kind,
            object: owner.clone(),
            solution: request.solution.clone(),
            frequency_hz: request.frequency_hz,
        };
        let record = export(client, calc, &root.join(file), &spec).await?;
        if request.require_each_nonnegative && record.value_w < 0. {
            return Err("Invalid passive power integral".into());
        }
        records.push(record);
    }
    let total = request.total(root, &records)?;
    Ok((total, records))
}

/// Match explicit anchors exactly to the native roster. Never interpolate or
/// use the first RF samples for a different-frequency power request.
pub fn selected_frequencies(
    roster: &[f64],
    anchors: Option<&[f64]>,
) -> Result<Vec<(usize, f64)>, String> {
    if roster.is_empty()
        || roster.len() > 10001
        || roster.iter().any(|v| !v.is_finite() || *v <= 0.)
        || roster.windows(2).any(|p| p[0] >= p[1])
    {
        return Err("Ordered unique native frequency roster required".into());
    }
    let selected = anchors.unwrap_or(roster);
    if selected.is_empty()
        || selected.len() > roster.len()
        || selected.windows(2).any(|p| p[0] >= p[1])
    {
        return Err("Ordered nonempty power anchors required".into());
    }
    selected
        .iter()
        .map(|f| {
            roster
                .iter()
                .position(|v| v == f)
                .map(|i| (i, *f))
                .ok_or_else(|| "Power anchor missing from exact native RF roster".into())
        })
        .collect()
}

/// Sum exactly one independently exported record per physical owner.
pub fn sum_losses(
    kind: Kind,
    owners: &[String],
    frequency_hz: f64,
    solution: &str,
    records: &[Record],
) -> Result<f64, String> {
    if !matches!(
        kind,
        Kind::CopperSurface | Kind::CopperVolume | Kind::DielectricVolume
    ) || owners.is_empty()
        || owners.len() > 4096
        || owners.iter().collect::<BTreeSet<_>>().len() != owners.len()
        || records.len() != owners.len()
    {
        return Err("Complete unique physical loss-owner roster required".into());
    }
    let mut seen = BTreeSet::new();
    let mut total = 0.;
    for record in records {
        if !owners.contains(&record.object) || !seen.insert(&record.object) {
            return Err("Duplicate or foreign physical loss owner".into());
        }
        let spec = Integral {
            kind,
            object: record.object.clone(),
            solution: solution.into(),
            frequency_hz,
        };
        let expected = spec.record(record.value_w, &record.raw_path)?;
        if expected != *record {
            return Err("Loss record differs from frequency, solution or representation".into());
        }
        total += record.value_w;
    }
    if !total.is_finite() || total < -1e-12 {
        return Err("Independent passive loss sum invalid".into());
    }
    Ok(total)
}

/// Physical outward flux from peak complex E/H tangential components. This
/// uses 0.5 Re(E cross conj(H)); native Poynting integrals already include 0.5
/// and must not be passed here as fields or multiplied by 0.5 again.
pub fn signed_flux(
    side: usize,
    weight_m2: f64,
    eu: &[[f64; 2]],
    ev: &[[f64; 2]],
    hu: &[[f64; 2]],
    hv: &[[f64; 2]],
) -> Result<f64, String> {
    if side > 1
        || !weight_m2.is_finite()
        || weight_m2 <= 0.
        || eu.is_empty()
        || [ev.len(), hu.len(), hv.len()]
            .iter()
            .any(|n| *n != eu.len())
        || [eu, ev, hu, hv]
            .iter()
            .any(|a| a.iter().flatten().any(|v| !v.is_finite()))
    {
        return Err("Exact finite tangential field roster, side and area required".into());
    }
    let sum: f64 = (0..eu.len())
        .map(|i| {
            eu[i][0] * hv[i][0] + eu[i][1] * hv[i][1] - ev[i][0] * hu[i][0] - ev[i][1] * hu[i][1]
        })
        .sum();
    let value = (2. * side as f64 - 1.) * weight_m2 * 0.5 * sum;
    if !value.is_finite() {
        return Err("Independent flux overflow".into());
    }
    Ok(value)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Channels {
    pub frequency_hz: f64,
    pub incident_power_w: f64,
    pub accepted_power_w: f64,
    pub radiated_power_w: f64,
    pub copper_loss_w: f64,
    pub dielectric_loss_w: f64,
    pub closure_over_incident: f64,
    pub closure_acceptance: bool,
}
/// One single-mode matched-reference frequency. All three dissipated/radiated
/// inputs must have independent native evidence; a small residual alone never
/// attests those inputs or establishes numerical/reference qualification.
pub fn channels(
    frequency_hz: f64,
    incident_power_w: f64,
    s11: [f64; 2],
    radiation_w: f64,
    copper_w: f64,
    dielectric_w: f64,
) -> Result<Channels, String> {
    if !frequency_hz.is_finite()
        || frequency_hz <= 0.
        || !incident_power_w.is_finite()
        || incident_power_w <= 0.
        || s11.iter().any(|v| !v.is_finite())
        || [radiation_w, copper_w, dielectric_w]
            .iter()
            .any(|v| !v.is_finite() || *v < -1e-12)
    {
        return Err("Complete finite independent power channels required".into());
    }
    let reflected = s11[0] * s11[0] + s11[1] * s11[1];
    let accepted = incident_power_w * (1. - reflected);
    let closure = (1.
        - reflected
        - radiation_w / incident_power_w
        - copper_w / incident_power_w
        - dielectric_w / incident_power_w)
        .abs();
    if !accepted.is_finite() || accepted < -1e-12 || !closure.is_finite() {
        return Err("Passive accepted power or finite closure invalid".into());
    }
    Ok(Channels {
        frequency_hz,
        incident_power_w,
        accepted_power_w: accepted,
        radiated_power_w: radiation_w,
        copper_loss_w: copper_w,
        dielectric_loss_w: dielectric_w,
        closure_over_incident: closure,
        closure_acceptance: closure <= 0.005,
    })
}
