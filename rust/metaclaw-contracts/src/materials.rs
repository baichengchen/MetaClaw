//! The shared material catalogue (`metaclaw.material-catalogue/1`).
//!
//! One table for every consumer. The document is the Python package's
//! `python/metaclaw_core/materials/catalogue.json`, embedded at compile time
//! with `include_str!` across the source tree (one file, no copy): this crate
//! therefore builds only from a checkout or a `git archive` export of the
//! whole repository, which is how the workspace and its release builds are
//! made (release builds run in a full export of a `main` commit). Validation
//! follows the Python `parse` rules; a consumer names a material by its id
//! and reads the numbers from here.
//!
//! Values are frequency-independent constants. `SolverNumbers` turns a loss
//! tangent into a conductivity at a stated frequency; nothing here is a
//! measured or frequency-dispersive material model.
use crate::Hertz;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fmt, sync::OnceLock};

pub const SCHEMA: &str = "metaclaw.material-catalogue/1";
/// The embedded catalogue document, byte for byte as committed.
pub const DOCUMENT: &str = include_str!("../../../python/metaclaw_core/materials/catalogue.json");
/// Vacuum permittivity in F/m (CODATA 2018).
pub const EPSILON_0: f64 = 8.854_187_812_8e-12;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Category {
    Dielectric,
    Conductor,
    Magnetic,
    Vacuum,
}

/// How a material loses energy: tagged by `kind` exactly as in the JSON.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Loss {
    LossTangent { tan_delta: f64 },
    Conductivity { sigma_s_m: f64 },
    PerfectConductor,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Material {
    pub id: String,
    pub label: String,
    pub category: Category,
    pub epsilon_r: f64,
    pub mu_r: f64,
    pub loss: Loss,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Catalogue {
    pub schema: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    pub materials: Vec<Material>,
}

/// Conduction a solver applies: a finite conductivity, or the ideal conductor
/// (never stood in for by a large number).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Conduction {
    SiemensPerMetre(f64),
    Perfect,
}

/// The numbers a solver reads for one material at one frequency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolverNumbers {
    pub epsilon_r: f64,
    pub mu_r: f64,
    pub conduction: Conduction,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MaterialError {
    /// The catalogue document is not valid; the text says what is wrong.
    Invalid(String),
    /// The id is not in the catalogue; `allowed` lists every id in order.
    Unknown { id: String, allowed: Vec<String> },
}
impl fmt::Display for MaterialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(text) => f.write_str(text),
            Self::Unknown { id, allowed } => write!(
                f,
                "unknown material '{id}'; the catalogue has: {}",
                allowed.join(", ")
            ),
        }
    }
}
impl std::error::Error for MaterialError {}

/// Comparison key of a material name: lower case, ASCII letters and digits only.
pub fn key(text: &str) -> String {
    text.to_lowercase()
        .chars()
        .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        .collect()
}

fn valid_id(id: &str) -> bool {
    let b = id.as_bytes();
    (1..=64).contains(&b.len())
        && (b[0].is_ascii_lowercase() || b[0].is_ascii_digit())
        && b.iter()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_')
}

fn finite(value: f64, what: &str) -> Result<f64, MaterialError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(MaterialError::Invalid(format!(
            "{what} must be a finite number"
        )))
    }
}

/// Parses and validates a catalogue document with the Python `parse` rules:
/// the schema string, the id pattern, unique ids, names (id, label, aliases)
/// that name one material only, finite numbers, epsilon_r >= 1, mu_r > 0,
/// tan_delta >= 0 and sigma > 0.
pub fn parse(text: &str) -> Result<Catalogue, MaterialError> {
    let raw: serde_json::Value = serde_json::from_str(text)
        .map_err(|e| MaterialError::Invalid(format!("the catalogue is not JSON: {e}")))?;
    if raw["schema"] != SCHEMA {
        return Err(MaterialError::Invalid(format!(
            "expected a {SCHEMA} document"
        )));
    }
    if raw["materials"]
        .as_array()
        .is_none_or(|rows| rows.is_empty())
    {
        return Err(MaterialError::Invalid(
            "the catalogue has no materials".into(),
        ));
    }
    let document: Catalogue = serde_json::from_value(raw)
        .map_err(|e| MaterialError::Invalid(format!("bad material record: {e}")))?;
    let mut ids = BTreeMap::new();
    let mut names: BTreeMap<String, &str> = BTreeMap::new();
    for row in &document.materials {
        let id = row.id.as_str();
        if !valid_id(id) {
            return Err(MaterialError::Invalid(format!("bad material id {id:?}")));
        }
        if ids.insert(id, ()).is_some() {
            return Err(MaterialError::Invalid(format!(
                "duplicate material id {id}"
            )));
        }
        for (field, value) in [("label", &row.label), ("source", &row.source)] {
            if value.trim().is_empty() {
                return Err(MaterialError::Invalid(format!("{id}: {field} is required")));
            }
        }
        if finite(row.epsilon_r, &format!("{id}.epsilon_r"))? < 1.0 {
            return Err(MaterialError::Invalid(format!(
                "{id}.epsilon_r must be at least 1"
            )));
        }
        if finite(row.mu_r, &format!("{id}.mu_r"))? <= 0.0 {
            return Err(MaterialError::Invalid(format!(
                "{id}.mu_r must be positive"
            )));
        }
        match row.loss {
            Loss::LossTangent { tan_delta } => {
                if finite(tan_delta, &format!("{id}.loss.tan_delta"))? < 0.0 {
                    return Err(MaterialError::Invalid(format!(
                        "{id}.loss.tan_delta must be at least 0"
                    )));
                }
            }
            Loss::Conductivity { sigma_s_m } => {
                if finite(sigma_s_m, &format!("{id}.loss.sigma_s_m"))? <= 0.0 {
                    return Err(MaterialError::Invalid(format!(
                        "{id}.loss.sigma_s_m must be positive"
                    )));
                }
            }
            Loss::PerfectConductor => {}
        }
        if row.aliases.iter().any(|a| a.trim().is_empty()) {
            return Err(MaterialError::Invalid(format!(
                "{id}: aliases must be a list of names"
            )));
        }
        for name in std::iter::once(id)
            .chain(std::iter::once(row.label.as_str()))
            .chain(row.aliases.iter().map(String::as_str))
        {
            let owner = *names.entry(key(name)).or_insert(id);
            if owner != id {
                return Err(MaterialError::Invalid(format!(
                    "the name {name:?} of {id} also names {owner}"
                )));
            }
        }
    }
    Ok(document)
}

struct Table {
    catalogue: Catalogue,
    names: BTreeMap<String, usize>,
}

fn table() -> Result<&'static Table, MaterialError> {
    static TABLE: OnceLock<Result<Table, MaterialError>> = OnceLock::new();
    TABLE
        .get_or_init(|| {
            let catalogue = parse(DOCUMENT)?;
            let mut names = BTreeMap::new();
            for (index, row) in catalogue.materials.iter().enumerate() {
                for name in std::iter::once(&row.id)
                    .chain(std::iter::once(&row.label))
                    .chain(row.aliases.iter())
                {
                    names.insert(key(name), index);
                }
            }
            Ok(Table { catalogue, names })
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// The embedded catalogue, parsed and validated once. A broken embedded file
/// is an error value here (and fails this module's tests), never a panic.
pub fn catalogue() -> Result<&'static Catalogue, MaterialError> {
    table().map(|t| &t.catalogue)
}

/// Material ids in catalogue order, optionally of one category only.
pub fn ids(category: Option<Category>) -> Result<Vec<&'static str>, MaterialError> {
    Ok(catalogue()?
        .materials
        .iter()
        .filter(|m| category.is_none_or(|c| m.category == c))
        .map(|m| m.id.as_str())
        .collect())
}

/// The record of one id. An unknown id is refused with every allowed id, in
/// the Python wording: `unknown material 'x'; the catalogue has: a, b, ...`.
pub fn record(id: &str) -> Result<&'static Material, MaterialError> {
    let catalogue = catalogue()?;
    catalogue
        .materials
        .iter()
        .find(|m| m.id == id)
        .ok_or_else(|| MaterialError::Unknown {
            id: id.to_owned(),
            allowed: catalogue.materials.iter().map(|m| m.id.clone()).collect(),
        })
}

/// The id a free-text name refers to (id, label or alias, compared by `key`),
/// or `None` when no material has that name or the catalogue is not valid.
pub fn resolve(name: &str) -> Option<&'static str> {
    let table = table().ok()?;
    let index = *table.names.get(&key(name))?;
    Some(table.catalogue.materials[index].id.as_str())
}

impl Material {
    /// The solver-side numbers at `frequency`. A loss-tangent dielectric gets
    /// the equivalent conductivity `sigma = 2*pi*f*eps0*eps_r*tan_delta` in
    /// S/m (zero for a lossless one); a conductor keeps its sigma; the ideal
    /// conductor is `Conduction::Perfect`, never a large number.
    pub fn solver_numbers(&self, frequency: Hertz) -> SolverNumbers {
        let conduction = match self.loss {
            Loss::LossTangent { tan_delta } => Conduction::SiemensPerMetre(
                2.0 * std::f64::consts::PI
                    * frequency.get()
                    * EPSILON_0
                    * self.epsilon_r
                    * tan_delta,
            ),
            Loss::Conductivity { sigma_s_m } => Conduction::SiemensPerMetre(sigma_s_m),
            Loss::PerfectConductor => Conduction::Perfect,
        };
        SolverNumbers {
            epsilon_r: self.epsilon_r,
            mu_r: self.mu_r,
            conduction,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_catalogue_is_valid_and_ordered() {
        let ids = ids(None).expect("embedded catalogue must validate");
        assert_eq!(
            ids,
            [
                "vacuum",
                "air",
                "fr4_epoxy",
                "ro4003",
                "ro4350",
                "rt5880",
                "teflon",
                "alumina_92",
                "alumina_96",
                "silicon",
                "pla",
                "head_tissue",
                "finger_tissue",
                "sweat_film",
                "copper",
                "aluminum",
                "gold",
                "silver",
                "pec"
            ]
        );
        assert_eq!(
            super::ids(Some(Category::Conductor)).unwrap(),
            ["copper", "aluminum", "gold", "silver", "pec"]
        );
        assert!(super::ids(Some(Category::Magnetic)).unwrap().is_empty());
        assert_eq!(catalogue().unwrap().schema, SCHEMA);
    }

    #[test]
    fn exact_records() {
        let ro = record("ro4350").unwrap();
        assert_eq!(ro.label, "Rogers RO4350 (tm)");
        assert_eq!(ro.category, Category::Dielectric);
        assert_eq!((ro.epsilon_r, ro.mu_r), (3.66, 1.0));
        assert_eq!(ro.loss, Loss::LossTangent { tan_delta: 0.004 });
        let cu = record("copper").unwrap();
        assert_eq!(cu.category, Category::Conductor);
        assert_eq!(
            cu.loss,
            Loss::Conductivity {
                sigma_s_m: 58_000_000.0
            }
        );
        assert_eq!(cu.aliases, ["Cu"]);
        // HARP-054: the saline moisture film on the temple, a lossy dielectric with a constant conductivity.
        let sweat = record("sweat_film").unwrap();
        assert_eq!(sweat.category, Category::Dielectric);
        assert_eq!((sweat.epsilon_r, sweat.mu_r), (76.0, 1.0));
        assert_eq!(sweat.loss, Loss::Conductivity { sigma_s_m: 2.5 });
        assert_eq!(resolve("perspiration"), Some("sweat_film"));
        let pec = record("pec").unwrap();
        assert_eq!(pec.loss, Loss::PerfectConductor);
        assert_eq!(
            serde_json::to_value(pec.loss).unwrap(),
            serde_json::json!({"kind":"perfect_conductor"})
        );
        assert_eq!(
            serde_json::to_value(ro.loss).unwrap(),
            serde_json::json!({"kind":"loss_tangent","tan_delta":0.004})
        );
    }

    #[test]
    fn resolve_by_id_label_and_alias() {
        assert_eq!(resolve("Rogers RO4350B"), Some("ro4350"));
        assert_eq!(resolve("FR-4"), Some("fr4_epoxy"));
        assert_eq!(resolve("Cu"), Some("copper"));
        assert_eq!(resolve("ro4350"), Some("ro4350"));
        assert_eq!(resolve("Rogers RO4350 (tm)"), Some("ro4350"));
        assert_eq!(resolve("unobtainium"), None);
        assert_eq!(key("Rogers RO4350B"), "rogersro4350b");
        assert_eq!(key(" FR-4 epoxy_ "), "fr4epoxy");
    }

    #[test]
    fn unknown_id_lists_the_allowed_ids() {
        let error = record("x").unwrap_err();
        assert_eq!(
            error.to_string(),
            "unknown material 'x'; the catalogue has: vacuum, air, fr4_epoxy, ro4003, ro4350, rt5880, teflon, alumina_92, alumina_96, silicon, pla, head_tissue, finger_tissue, sweat_film, copper, aluminum, gold, silver, pec"
        );
    }

    #[test]
    fn solver_numbers_at_a_frequency() {
        let f = Hertz::new(10e9).unwrap();
        let numbers = record("ro4350").unwrap().solver_numbers(f);
        // 2*pi*10e9*8.8541878128e-12*3.66*0.004 = 0.008144... S/m
        let expected = 2.0 * std::f64::consts::PI * 1e10 * 8.854_187_812_8e-12 * 3.66 * 0.004;
        let Conduction::SiemensPerMetre(sigma) = numbers.conduction else {
            panic!("dielectric must have a finite conductivity");
        };
        assert!((sigma - expected).abs() < 1e-15);
        assert!((sigma - 0.008_144_2).abs() < 1e-6, "{sigma}");
        assert_eq!(
            record("copper").unwrap().solver_numbers(f).conduction,
            Conduction::SiemensPerMetre(58e6)
        );
        assert_eq!(
            record("pec").unwrap().solver_numbers(f).conduction,
            Conduction::Perfect
        );
        assert_eq!(
            record("air").unwrap().solver_numbers(f).conduction,
            Conduction::SiemensPerMetre(0.0)
        );
    }

    fn document(rows: &str) -> String {
        format!(r#"{{"schema":"{SCHEMA}","materials":[{rows}]}}"#)
    }
    const ROW: &str = r#"{"id":"a","label":"A","category":"dielectric","epsilon_r":2.0,"mu_r":1.0,"loss":{"kind":"loss_tangent","tan_delta":0.01},"aliases":["alpha"],"source":"test"}"#;

    #[test]
    fn validation_refuses_bad_documents() {
        assert!(parse(&document(ROW)).is_ok());
        let bad = |text: String, want: &str| {
            let error = parse(&text).unwrap_err().to_string();
            assert!(error.contains(want), "{error} should contain {want}");
        };
        bad(
            r#"{"schema":"other/1","materials":[]}"#.into(),
            "expected a",
        );
        bad(document(""), "no materials");
        bad(
            document(&ROW.replace(r#""id":"a""#, r#""id":"A b""#)),
            "bad material id",
        );
        bad(document(&format!("{ROW},{ROW}")), "duplicate material id a");
        bad(
            document(&format!(
                "{ROW},{}",
                ROW.replace(r#""id":"a""#, r#""id":"b""#)
                    .replace("\"A\"", "\"B\"")
            )),
            "also names a",
        );
        bad(
            document(&ROW.replace("2.0", "0.5")),
            "epsilon_r must be at least 1",
        );
        bad(
            document(&ROW.replace(r#""mu_r":1.0"#, r#""mu_r":0"#)),
            "mu_r must be positive",
        );
        bad(
            document(&ROW.replace("0.01", "-0.01")),
            "tan_delta must be at least 0",
        );
        bad(
            document(&ROW.replace(
                r#"{"kind":"loss_tangent","tan_delta":0.01}"#,
                r#"{"kind":"conductivity","sigma_s_m":0}"#,
            )),
            "sigma_s_m must be positive",
        );
        bad(
            document(&ROW.replace(r#""kind":"loss_tangent""#, r#""kind":"magic""#)),
            "bad material record",
        );
        bad(
            document(&ROW.replace("dielectric", "plasma")),
            "bad material record",
        );
        bad(
            document(&ROW.replace("\"test\"", "\" \"")),
            "source is required",
        );
        bad(
            document(&ROW.replace("\"alpha\"", "\"\"")),
            "aliases must be a list",
        );
        bad(document(&ROW.replace("2.0", "1e999")), "");
    }
}
