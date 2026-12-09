//! Bounded harmonic response reuse contracts (`response_reuse.py`); no runtime
//! dispatch and no new solver.
//!
//! Layer keys are the Python structural serialization (`json.dumps(...,
//! sort_keys=True)` with repr floats), not a digest. The ROM estimate uses a
//! full singular-value decomposition and is limited to small qualification
//! systems. It is a floating-point error indicator, not an interval
//! certificate or a passive causal macromodel.
use super::dense::{C64, CDense};
use nalgebra::Complex;
use serde_json::{Map, Value, json};

pub const SCHEMA: &str = "metahz.harp-response-reuse/1";
pub const LAYERS: [&str; 4] = ["operator", "basis", "response", "observable"];
const ALL: &[&str] = &LAYERS;
/// Field dependencies. A reference-plane change only changes the observation.
pub const DEPENDENCIES: [(&str, &[&str]); 10] = [
    ("geometry", ALL),
    ("mesh", ALL),
    ("boundary_pml", ALL),
    ("material_frequency_law", ALL),
    ("frequency_set", ALL),
    ("precision", ALL),
    ("implementation", ALL),
    ("source_basis", &["basis", "response", "observable"]),
    ("port_reference_plane", &["observable"]),
    ("label", &[]),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReuseError {
    /// Unsupported identity or extrapolation; never replaced silently.
    Refused(&'static str),
    /// A proposed reuse result requires a fresh solve.
    ValidationFailed(&'static str),
}
impl core::fmt::Display for ReuseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Refused(m) => write!(f, "reuse refused: {m}"),
            Self::ValidationFailed(m) => write!(f, "validation failed: {m}"),
        }
    }
}
impl std::error::Error for ReuseError {}

/// Python `json.dumps(value, sort_keys=True)` with default separators.
pub fn identity_token(value: &Value) -> Result<String, ReuseError> {
    if !value.as_object().is_some_and(|m| !m.is_empty()) {
        return Err(ReuseError::ValidationFailed(
            "identity must be a nonempty dict",
        ));
    }
    let mut out = String::new();
    write_json(value, &mut out);
    Ok(out)
}
fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else {
                out.push_str(&python_float_repr(n.as_f64().unwrap_or(f64::NAN)));
            }
        }
        Value::String(s) => write_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, key) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_string(key, out);
                out.push_str(": ");
                write_json(&map[key], out);
            }
            out.push('}');
        }
    }
}
fn write_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(ch),
            _ => {
                let mut units = [0u16; 2];
                for unit in ch.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
}
/// Python `repr(float)`: shortest round-trip digits, exponent form when the
/// decimal exponent is below -4 or at least 16.
pub fn python_float_repr(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0. { "Infinity" } else { "-Infinity" }.into();
    }
    if x == 0. {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    let scientific = format!("{x:e}");
    let (mantissa, exponent) = scientific.split_once('e').expect("Rust exponent form");
    let exponent: i32 = exponent.parse().expect("integer exponent");
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let sign = if negative { "-" } else { "" };
    if !(-4..16).contains(&exponent) {
        let mut m = digits[..1].to_string();
        if digits.len() > 1 {
            m.push('.');
            m.push_str(&digits[1..]);
        }
        let e_sign = if exponent < 0 { '-' } else { '+' };
        return format!("{sign}{m}e{e_sign}{:02}", exponent.abs());
    }
    let point = exponent + 1;
    if point <= 0 {
        format!("{sign}0.{}{digits}", "0".repeat((-point) as usize))
    } else if point as usize >= digits.len() {
        format!(
            "{sign}{digits}{}.0",
            "0".repeat(point as usize - digits.len())
        )
    } else {
        let (a, b) = digits.split_at(point as usize);
        format!("{sign}{a}.{b}")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Complex64,
    Complex128,
}
impl Precision {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "complex64" => Some(Self::Complex64),
            "complex128" => Some(Self::Complex128),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Complex64 => "complex64",
            Self::Complex128 => "complex128",
        }
    }
    /// NumPy little-endian dtype string.
    pub fn dtype(self) -> &'static str {
        match self {
            Self::Complex64 => "<c8",
            Self::Complex128 => "<c16",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResponseIdentity {
    pub geometry: String,
    pub mesh: String,
    pub boundary_pml: String,
    pub material_frequency_law: String,
    pub frequency_set: Vec<f64>,
    pub precision: String,
    pub source_basis: String,
    pub port_reference_plane: String,
    pub implementation: String,
    pub label: String,
}
impl ResponseIdentity {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        geometry: &str,
        mesh: &str,
        boundary_pml: &str,
        material_frequency_law: &str,
        frequency_set: &[f64],
        precision: &str,
        source_basis: &str,
        port_reference_plane: &str,
        implementation: &str,
        label: &str,
    ) -> Result<Self, ReuseError> {
        Self {
            geometry: geometry.into(),
            mesh: mesh.into(),
            boundary_pml: boundary_pml.into(),
            material_frequency_law: material_frequency_law.into(),
            frequency_set: frequency_set.to_vec(),
            precision: precision.into(),
            source_basis: source_basis.into(),
            port_reference_plane: port_reference_plane.into(),
            implementation: implementation.into(),
            label: label.into(),
        }
        .validated()
    }
    /// Re-run the dataclass admission (Python `__post_init__`/`replace`).
    pub fn validated(self) -> Result<Self, ReuseError> {
        for value in [
            &self.geometry,
            &self.mesh,
            &self.boundary_pml,
            &self.material_frequency_law,
            &self.precision,
            &self.implementation,
            &self.source_basis,
            &self.port_reference_plane,
        ] {
            if value.is_empty() {
                return Err(ReuseError::Refused("explicit identity field required"));
            }
        }
        let f = &self.frequency_set;
        if f.is_empty()
            || f.iter().any(|v| !v.is_finite() || *v <= 0.)
            || f.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(ReuseError::Refused(
                "positive increasing unique frequency set required",
            ));
        }
        if Precision::parse(&self.precision).is_none() {
            return Err(ReuseError::Refused("unsupported precision or label"));
        }
        Ok(self)
    }
    pub fn precision(&self) -> Precision {
        Precision::parse(&self.precision).expect("validated precision")
    }
    fn field(&self, name: &str) -> Value {
        match name {
            "geometry" => json!(self.geometry),
            "mesh" => json!(self.mesh),
            "boundary_pml" => json!(self.boundary_pml),
            "material_frequency_law" => json!(self.material_frequency_law),
            "frequency_set" => json!(self.frequency_set),
            "precision" => json!(self.precision),
            "implementation" => json!(self.implementation),
            "source_basis" => json!(self.source_basis),
            "port_reference_plane" => json!(self.port_reference_plane),
            _ => json!(self.label),
        }
    }
    pub fn key(&self, layer: &str) -> Result<String, ReuseError> {
        if !LAYERS.contains(&layer) {
            return Err(ReuseError::Refused("unknown cache layer"));
        }
        let mut fields = Map::new();
        for (name, layers) in DEPENDENCIES {
            if layers.contains(&layer) {
                fields.insert(name.into(), self.field(name));
            }
        }
        identity_token(&json!({"schema": SCHEMA, "layer": layer, "identity": fields}))
    }
}

pub fn invalidated_layers(old: &ResponseIdentity, new: &ResponseIdentity) -> Vec<&'static str> {
    LAYERS
        .into_iter()
        .filter(|layer| old.key(layer).ok() != new.key(layer).ok())
        .collect()
}

/// Typed retained payload.
#[derive(Clone, Debug, PartialEq)]
pub enum ResponseValues {
    Complex64(Vec<Complex<f32>>),
    Complex128(Vec<C64>),
}
impl ResponseValues {
    pub fn precision(&self) -> Precision {
        match self {
            Self::Complex64(_) => Precision::Complex64,
            Self::Complex128(_) => Precision::Complex128,
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Self::Complex64(v) => v.len(),
            Self::Complex128(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn is_finite(&self) -> bool {
        match self {
            Self::Complex64(v) => v.iter().all(|z| z.re.is_finite() && z.im.is_finite()),
            Self::Complex128(v) => v.iter().all(|z| z.re.is_finite() && z.im.is_finite()),
        }
    }
    /// NumPy `tobytes()` on little-endian hosts.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            Self::Complex64(v) => v.iter().for_each(|z| {
                out.extend(z.re.to_le_bytes());
                out.extend(z.im.to_le_bytes());
            }),
            Self::Complex128(v) => v.iter().for_each(|z| {
                out.extend(z.re.to_le_bytes());
                out.extend(z.im.to_le_bytes());
            }),
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ResponseEntry {
    pub schema: String,
    pub layer: String,
    pub key: String,
    pub provenance: String,
    pub values: ResponseValues,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub payload_bytes: Vec<u8>,
}
impl ResponseEntry {
    pub fn create(
        identity: &ResponseIdentity,
        layer: &str,
        values: ResponseValues,
        shape: &[usize],
        provenance: &Value,
    ) -> Result<Self, ReuseError> {
        if values.precision() != identity.precision()
            || values.is_empty()
            || !values.is_finite()
            || shape.iter().product::<usize>() != values.len()
        {
            return Err(ReuseError::ValidationFailed(
                "finite nonempty precision-matched response required",
            ));
        }
        let key = identity.key(layer)?;
        Ok(Self {
            schema: SCHEMA.into(),
            layer: layer.into(),
            key,
            provenance: identity_token(provenance)?,
            payload_bytes: values.to_bytes(),
            dtype: values.precision().dtype().into(),
            shape: shape.to_vec(),
            values,
        })
    }
    /// Never exposes mutable cache storage: returns an owned validated copy.
    pub fn retrieve(
        &self,
        identity: &ResponseIdentity,
        layer: &str,
        provenance: &Value,
    ) -> Result<ResponseValues, ReuseError> {
        if self.schema != SCHEMA
            || self.layer != layer
            || identity.key(layer).ok().as_deref() != Some(self.key.as_str())
            || identity_token(provenance).ok().as_deref() != Some(self.provenance.as_str())
        {
            return Err(ReuseError::ValidationFailed(
                "cache schema, layer, identity or provenance mismatch",
            ));
        }
        let v = &self.values;
        if self.shape.iter().product::<usize>() != v.len()
            || v.precision().dtype() != self.dtype
            || v.precision() != identity.precision()
            || v.is_empty()
            || !v.is_finite()
            || v.to_bytes() != self.payload_bytes
        {
            return Err(ReuseError::ValidationFailed(
                "corrupt response shape, dtype or nonfinite content",
            ));
        }
        Ok(v.clone())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RomDomain {
    pub identity: ResponseIdentity,
    pub frequency_hz: (f64, f64),
    pub edit: (f64, f64),
}
impl RomDomain {
    pub fn new(
        identity: ResponseIdentity,
        frequency_hz: (f64, f64),
        edit: (f64, f64),
    ) -> Result<Self, ReuseError> {
        Self {
            identity,
            frequency_hz,
            edit,
        }
        .validated()
    }
    pub fn validated(self) -> Result<Self, ReuseError> {
        for (a, b) in [self.frequency_hz, self.edit] {
            if !a.is_finite() || !b.is_finite() || a > b {
                return Err(ReuseError::Refused("finite ordered ROM domain required"));
            }
        }
        if self.frequency_hz.0 <= 0. {
            return Err(ReuseError::Refused("positive ROM frequency required"));
        }
        Ok(self)
    }
    pub fn admit(
        &self,
        identity: &ResponseIdentity,
        frequency_hz: f64,
        edit: f64,
    ) -> Result<(), ReuseError> {
        if !invalidated_layers(&self.identity, identity).is_empty() {
            return Err(ReuseError::Refused("ROM identity outside validated domain"));
        }
        for (value, (lo, hi)) in [(frequency_hz, self.frequency_hz), (edit, self.edit)] {
            if !value.is_finite() || !(lo <= value && value <= hi) {
                return Err(ReuseError::Refused(
                    "ROM extrapolation outside validated domain",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProjectionResult {
    pub state: CDense,
    pub output: CDense,
    pub estimated_output_error: f64,
    pub relative_residual: f64,
    pub stability_lower: f64,
}

/// Complex Galerkin projection with fresh full-residual output estimation.
#[derive(Clone, Debug)]
pub struct ProjectionRom {
    basis: CDense,
    domain: RomDomain,
}
impl ProjectionRom {
    pub const MAX_STATES: usize = 512;
    pub fn new(snapshots: &CDense, rank: usize, domain: RomDomain) -> Result<Self, ReuseError> {
        if snapshots.rows == 0
            || snapshots.rows > Self::MAX_STATES
            || snapshots.cols == 0
            || snapshots.cols > 512
            || !snapshots.is_finite()
            || rank == 0
            || rank > snapshots.rows.min(snapshots.cols)
        {
            return Err(ReuseError::Refused(
                "bounded finite complex snapshot matrix and domain required",
            ));
        }
        let (u, singular) = snapshots
            .thin_left_singular()
            .map_err(|_| ReuseError::Refused("ROM snapshot decomposition failed"))?;
        if singular[rank - 1] <= singular[0] * 1e-13 {
            return Err(ReuseError::Refused("ROM snapshot rank is deficient"));
        }
        let mut basis = CDense::zeros(u.rows, rank);
        for i in 0..u.rows {
            for j in 0..rank {
                basis.data[i * rank + j] = u.get(i, j);
            }
        }
        Ok(Self { basis, domain })
    }
    /// Library-convention column phases; only the spanned subspace is unique.
    pub fn basis(&self) -> &CDense {
        &self.basis
    }
    pub fn domain(&self) -> &RomDomain {
        &self.domain
    }
    pub fn evaluate(
        &self,
        matrix: &CDense,
        rhs: &CDense,
        output_map: &CDense,
        identity: &ResponseIdentity,
        frequency_hz: f64,
        edit: f64,
    ) -> Result<ProjectionResult, ReuseError> {
        self.domain.admit(identity, frequency_hz, edit)?;
        let n = self.basis.rows;
        if matrix.rows != n || matrix.cols != n {
            return Err(ReuseError::ValidationFailed(
                "ROM operator dimension mismatch",
            ));
        }
        if rhs.rows != n
            || output_map.cols != n
            || !matrix.is_finite()
            || !rhs.is_finite()
            || !output_map.is_finite()
        {
            return Err(ReuseError::ValidationFailed(
                "finite matching ROM equation and output map required",
            ));
        }
        let singular_err = |_| ReuseError::ValidationFailed("singular projection");
        let vh = self.basis.adjoint();
        let reduced = vh.matmul(matrix).matmul(&self.basis);
        let state = self
            .basis
            .matmul(&reduced.solve(&vh.matmul(rhs)).map_err(singular_err)?);
        let applied = matrix.matmul(&state);
        let mut residual = rhs.clone();
        for (r, a) in residual.data.iter_mut().zip(&applied.data) {
            *r -= a;
        }
        let singular = matrix.singular_values().map_err(singular_err)?;
        let eps = f64::EPSILON;
        let smax = singular[0];
        let lower = singular[n - 1] - 16. * n as f64 * eps * smax;
        if lower <= 0. {
            return Err(ReuseError::ValidationFailed(
                "ROM stability estimate is unresolved",
            ));
        }
        let envelope = residual.frobenius()
            + 16. * n as f64 * eps * (smax * state.frobenius() + rhs.frobenius());
        let c_norm = output_map
            .singular_values()
            .map_err(singular_err)?
            .first()
            .copied()
            .unwrap_or(0.);
        let estimate = c_norm * envelope / lower;
        let output = output_map.matmul(&state);
        if !output.is_finite() || !estimate.is_finite() {
            return Err(ReuseError::ValidationFailed("nonfinite ROM output"));
        }
        Ok(ProjectionResult {
            relative_residual: residual.frobenius() / rhs.frobenius().max(f64::MIN_POSITIVE),
            state,
            output,
            estimated_output_error: estimate,
            stability_lower: lower,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReuseReceipt {
    pub route: &'static str,
    pub reason: Option<&'static str>,
}

/// Fresh fallback on numerical validation failure; extrapolation stays refused.
/// Both routes must pass the caller's original-equation/output policy.
pub fn validated_or_fresh<T>(
    propose: impl FnOnce() -> Result<T, ReuseError>,
    fresh: impl FnOnce() -> Result<T, ReuseError>,
    validate: impl Fn(&T) -> bool,
) -> Result<(T, ReuseReceipt), ReuseError> {
    let reason = match propose() {
        Ok(result) if validate(&result) => {
            return Ok((
                result,
                ReuseReceipt {
                    route: "reuse",
                    reason: None,
                },
            ));
        }
        Ok(_) => "reused response failed validation",
        Err(ReuseError::ValidationFailed(message)) => message,
        Err(refused) => return Err(refused),
    };
    let result = fresh()?;
    if !validate(&result) {
        return Err(ReuseError::ValidationFailed(
            "fresh fallback failed validation",
        ));
    }
    Ok((
        result,
        ReuseReceipt {
            route: "fresh",
            reason: Some(reason),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn python_float_repr_matches_cpython() {
        for (x, s) in [
            (1., "1.0"),
            (1.5, "1.5"),
            (60e9, "60000000000.0"),
            (1e16, "1e+16"),
            (1e-5, "1e-05"),
            (1.5e-5, "1.5e-05"),
            (0.0001, "0.0001"),
            (123456789012345678., "1.2345678901234568e+17"),
            (-2.5, "-2.5"),
            (0.1, "0.1"),
        ] {
            assert_eq!(python_float_repr(x), s);
        }
    }
}
