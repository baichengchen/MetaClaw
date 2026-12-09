//! Closed-form EM study library. The original YAML records stay canonical; Rust owns
//! the reader filters, cross-indices, coverage audit, study-skill contracts and the
//! public projections. Retrieval and export never run a model, solver or evaluator.
mod data;
pub mod calculator;
pub mod evaluation;
mod pattern;
mod schema;
pub mod view;

use crate::model::Result;
use data::{Data, count, js_space, js_string, js_trim, locale_compare, map, text, texts};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

pub use schema::{entry_schema, skill_schema};

pub const API_BASE: &str = "/api/closed-form/v1";
pub const ACTIONS: [&str; 4] = ["describe", "derive", "verify", "extend"];
pub const FAMILIES: [(&str, &str); 13] = [
    ("ST", "Electrostatics & magnetostatics"),
    ("QS", "Quasi-static fields"),
    ("PW", "Plane waves & layered media"),
    ("GW", "Guided waves & transmission lines"),
    ("RS", "Resonators & cavities"),
    ("RD", "Sources & radiation"),
    ("SC", "Scattering & diffraction"),
    ("BM", "Beams & localized waves"),
    ("TD", "Transients & moving systems"),
    ("CM", "Complex & engineered media"),
    ("GF", "Green functions & representations"),
    ("SG", "Solution-generating principles"),
    ("BR", "Bridges & reduced nonlinear models"),
];
pub const CLASSES: [(&str, &str); 7] = [
    ("E0", "Exact · elementary"),
    ("E1", "Exact · special functions"),
    ("E2", "Exact · convergent series"),
    ("E3", "Exact · integral representation"),
    ("S", "Semi-analytic"),
    ("R", "Exact in a reduced model"),
    ("A", "Asymptotic"),
];
const FAMILY_IDS: [&str; 13] = [
    "ST", "QS", "PW", "GW", "RS", "RD", "SC", "BM", "TD", "CM", "GF", "SG", "BR",
];
const CLASS_IDS: [&str; 7] = ["E0", "E1", "E2", "E3", "S", "R", "A"];
/// `coordinates.mjs`: conservative geometry-name index (case-insensitive sources),
/// not a proof of scalar/vector separability.
pub const COORDINATES: [(&str, &str); 14] = [
    (
        "Cartesian",
        "cartesian|rectangular|planar|plane|slab|layer|sheet|plate",
    ),
    (
        "Circular cylindrical",
        "circular|coax|wire|loop|fiber|\\bcylindrical\\b",
    ),
    ("Elliptic cylindrical", "elliptic(?:al)? cylind|mathieu"),
    ("Parabolic cylindrical", "parabolic cylind"),
    ("Spherical", "\\bspher(?:e|es|ical)\\b|\\bpoint\\b"),
    ("Conical", "\\bcone\\b|\\bconical\\b"),
    ("Parabolic", "\\bparabolic\\b(?! cylind)"),
    ("Prolate spheroidal", "prolate"),
    ("Oblate spheroidal", "oblate|\\bdisk\\b"),
    ("Ellipsoidal", "ellipsoid"),
    ("Paraboloidal", "paraboloid"),
    ("Bispherical (Laplace)", "bispher"),
    ("Toroidal (Laplace)", "toroid"),
    (
        "General / operator",
        "general|arbitrary|operator|coordinate.independent",
    ),
];
/// Repository sources compiled into this module, in catalog concatenation order.
pub const SOURCES: [&str; 5] = [
    "demos/metaRayBan_antenna/site/lib/closed-form/catalog-classical.yaml",
    "demos/metaRayBan_antenna/site/lib/closed-form/catalog-modern.yaml",
    "demos/metaRayBan_antenna/site/lib/closed-form/coverage-target.yaml",
    "demos/metaRayBan_antenna/site/lib/closed-form/coverage-review.yaml",
    "demos/metaRayBan_antenna/site/lib/closed-form/evaluators.yaml",
];
pub const CLASSICAL: &str =
    include_str!("../../../demos/metaRayBan_antenna/site/lib/closed-form/catalog-classical.yaml");
pub const MODERN: &str =
    include_str!("../../../demos/metaRayBan_antenna/site/lib/closed-form/catalog-modern.yaml");
pub const COVERAGE_TARGET: &str =
    include_str!("../../../demos/metaRayBan_antenna/site/lib/closed-form/coverage-target.yaml");
pub const COVERAGE_REVIEW: &str =
    include_str!("../../../demos/metaRayBan_antenna/site/lib/closed-form/coverage-review.yaml");
pub const EVALUATORS: &str =
    include_str!("../../../demos/metaRayBan_antenna/site/lib/closed-form/evaluators.yaml");

const DERIVE_CHECK: &str = "Check every boundary condition, source normalization and the stated uniqueness or radiation condition. A proof outline is not a formal proof certificate.";
const EVIDENCE: &str = "A consumer executes this procedure; retrieving it does not generate an answer or validate a numerical result.";
const CONSTRAINTS: [&str; 3] = [
    "Use SI units and exp(jωt).",
    "Do not promote reduced/asymptotic results to exact full Maxwell solutions.",
    "Retain review flags; do not invent missing coefficients, historical attribution or citations.",
];
const GEOMETRY_REASON: &str = "Geometry-name index; inspect each record for its actual scalar/vector separation and boundary coupling.";
const UNREVIEWED_REASON: &str = "No explicit matching geometry name in this edition. Coverage remains unreviewed; absence is not proof that no standard closed form exists.";

pub(crate) struct Library {
    /// File order: classical then modern, as the public projection writes them.
    entries: Vec<Data>,
    /// `catalog.ts` reader order: family taxonomy, then entry ID.
    reader: Vec<usize>,
    /// `JSON.stringify(entry).toLocaleLowerCase()` for free-text search.
    search: Vec<String>,
    counts: Data,
}
struct Support {
    target: Data,
    review: Data,
    evaluators: Data,
}

fn library() -> Result<&'static Library> {
    static LIBRARY: OnceLock<Result<Library>> = OnceLock::new();
    LIBRARY
        .get_or_init(|| Library::parse(&[CLASSICAL, MODERN]))
        .as_ref()
        .map_err(String::clone)
}
fn support() -> Result<&'static Support> {
    static SUPPORT: OnceLock<Result<Support>> = OnceLock::new();
    SUPPORT
        .get_or_init(|| {
            Ok(Support {
                target: data::from_yaml(COVERAGE_TARGET)?,
                review: data::from_yaml(COVERAGE_REVIEW)?,
                evaluators: data::from_yaml(EVALUATORS)?,
            })
        })
        .as_ref()
        .map_err(String::clone)
}

impl Library {
    fn parse(sources: &[&str]) -> Result<Library> {
        let mut entries = vec![];
        for source in sources {
            match data::from_yaml(source)? {
                Data::List(items) => entries.extend(items),
                _ => return Err("A closed-form catalog document must be a YAML sequence".into()),
            }
        }
        let counts = validate_list(&entries)?;
        let rank = |e: &Data| {
            FAMILY_IDS
                .iter()
                .position(|f| *f == e.str_at("family"))
                .unwrap_or(usize::MAX)
        };
        let mut reader: Vec<usize> = (0..entries.len()).collect();
        reader.sort_by(|&a, &b| {
            rank(&entries[a])
                .cmp(&rank(&entries[b]))
                .then_with(|| locale_compare(entries[a].str_at("id"), entries[b].str_at("id")))
        });
        let search = entries
            .iter()
            .map(|e| e.stringify(false).to_lowercase())
            .collect();
        Ok(Library {
            entries,
            reader,
            search,
            counts,
        })
    }
    fn find(&self, id: &str) -> Option<&Data> {
        self.entries.iter().find(|e| e.str_at("id") == id)
    }
    fn reader_entries(&self) -> Vec<&Data> {
        self.reader.iter().map(|&i| &self.entries[i]).collect()
    }
    /// `filterCatalog(catalog, query, family, exactness, application)` in reader order.
    fn filter(&self, f: &Filters) -> Vec<usize> {
        let lowered = f.query.to_lowercase();
        let words: Vec<&str> = js_trim(&lowered)
            .split(js_space)
            .filter(|w| !w.is_empty())
            .collect();
        self.reader
            .iter()
            .copied()
            .filter(|&i| {
                let e = &self.entries[i];
                (f.family.is_empty() || e.str_at("family") == f.family)
                    && (f.exactness.is_empty() || e.str_at("class") == f.exactness)
                    && (f.application.is_empty()
                        || e.list_at("applications")
                            .iter()
                            .any(|a| a.str_at("domain") == f.application))
                    && words.iter().all(|w| self.search[i].contains(*w))
            })
            .collect()
    }
    /// Library application options: unique domains, JavaScript default sort.
    fn domains(&self) -> Vec<&str> {
        let mut seen = HashSet::new();
        let mut out: Vec<&str> = self
            .reader_entries()
            .into_iter()
            .flat_map(|e| e.list_at("applications").iter().map(|a| a.str_at("domain")))
            .filter(|d| seen.insert(*d))
            .collect();
        out.sort_by(|a, b| a.encode_utf16().cmp(b.encode_utf16()));
        out
    }
}

/// Reader filter state; empty strings disable a filter, as in the original.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Filters {
    pub query: String,
    pub family: String,
    pub exactness: String,
    pub application: String,
}
impl Filters {
    pub fn parse(v: &Value) -> Result<Filters> {
        let mut f = Filters::default();
        let Some(fields) = v.as_object() else {
            return if v.is_null() {
                Ok(f)
            } else {
                Err("Closed-form filters must be an object".into())
            };
        };
        for (key, value) in fields {
            let value = value
                .as_str()
                .ok_or_else(|| format!("Closed-form filter {key} must be a string"))?
                .to_string();
            match key.as_str() {
                "query" => f.query = value,
                "family" => f.family = value,
                "exactness" => f.exactness = value,
                "application" => f.application = value,
                _ => return Err(format!("Unsupported closed-form filter {key}")),
            }
        }
        Ok(f)
    }
    pub fn to_json(&self) -> Value {
        json!({"query": self.query, "family": self.family, "exactness": self.exactness, "application": self.application})
    }
}

/// `validateCatalog(entries)`: schema, unique IDs and internal cross-references.
/// Returns `{entries, skills, families}` counts.
pub fn validate_catalog(entries: &Value) -> Result<Value> {
    match Data::from_json(entries) {
        Data::List(items) => validate_list(&items).map(|c| c.to_json()),
        _ => Err("Catalog must contain entries.".into()),
    }
}
/// Parse YAML catalog documents (concatenated in order) with the packaged rules and
/// return the public catalog document. Used for root-loaded or test catalogs.
pub fn parse_catalog(sources: &[&str]) -> Result<Value> {
    Library::parse(sources).map(|lib| catalog_document(&lib).to_json())
}

fn id_matches(family: &str, id: &str) -> bool {
    id.strip_prefix(family)
        .and_then(|rest| rest.strip_prefix('-'))
        .is_some_and(|d| d.len() == 3 && d.bytes().all(|b| b.is_ascii_digit()))
}
fn validate_list(entries: &[Data]) -> Result<Data> {
    if entries.is_empty() {
        return Err("Catalog must contain entries.".into());
    }
    let mut ids: HashSet<&str> = HashSet::new();
    for entry in entries {
        let path = match entry.get("id") {
            None | Some(Data::Null | Data::Undefined) => "entry".to_string(),
            Some(id) => js_string(id),
        };
        schema::assert_schema(entry, entry_schema(), &path)?;
        let id = entry.str_at("id");
        let family = entry.str_at("family");
        if !FAMILY_IDS.contains(&family) || !id_matches(family, id) || ids.contains(id) {
            return Err(format!("Invalid or duplicate entry {id}."));
        }
        ids.insert(id);
        if !CLASS_IDS.contains(&entry.str_at("class")) {
            return Err(format!("Invalid class: {id}"));
        }
        for field in [
            "name",
            "history",
            "problem",
            "equation",
            "reduction",
            "geometry",
            "method",
            "limitCheck",
            "dimensionCheck",
        ] {
            if !entry
                .get(field)
                .and_then(Data::text)
                .is_some_and(|t| !js_trim(t).is_empty())
            {
                return Err(format!("Missing {field}: {id}"));
            }
        }
        for field in [
            "proof",
            "extensions",
            "validity",
            "results",
            "applications",
            "references",
            "seedCoverage",
        ] {
            if !matches!(entry.get(field), Some(Data::List(items)) if !items.is_empty()) {
                return Err(format!("Missing {field}: {id}"));
            }
        }
        for reference in entry.list_at("references") {
            let url = reference.str_at("url");
            if !pattern::absolute_url(url) {
                return Err("TypeError: Invalid URL".into());
            }
            if !url.to_ascii_lowercase().starts_with("https:")
                || reference.str_at("title").is_empty()
                || reference.str_at("locator").is_empty()
            {
                return Err(format!("Invalid reference: {id}"));
            }
        }
        let benchmark = entry.get("benchmark");
        let nonempty = |key: &str| benchmark.is_some_and(|b| !b.list_at(key).is_empty());
        if !nonempty("tests")
            || !nonempty("pitfalls")
            || !matches!(entry.get("facets"), Some(Data::Map(_)))
            || !matches!(entry.get("verificationNotes"), Some(Data::List(_)))
        {
            return Err(format!("Incomplete evidence fields: {id}"));
        }
    }
    for entry in entries {
        for related in entry.list_at("related") {
            let related = js_string(related);
            if !ids.contains(related.as_str()) {
                return Err(format!(
                    "Broken cross-reference {} → {related}",
                    entry.str_at("id")
                ));
            }
        }
    }
    let families: HashSet<&str> = entries.iter().map(|e| e.str_at("family")).collect();
    Ok(map(vec![
        ("entries", count(entries.len())),
        ("skills", count(entries.len() * ACTIONS.len())),
        ("families", count(families.len())),
    ]))
}

fn conventions() -> Data {
    map(vec![
        ("units", text("SI")),
        ("timeHarmonic", text("exp(jωt)")),
        ("outgoing", text("exp(−jkr)")),
        ("wavenumber", text("k = ω sqrt(με)")),
        ("impedance", text("η = sqrt(μ/ε)")),
        (
            "branches",
            text("Passive outgoing branches; inspect material and frequency assumptions per entry."),
        ),
    ])
}
fn catalog_document(lib: &Library) -> Data {
    map(vec![
        ("schema", text("metahz.closed-form-catalog/1")),
        ("conventions", conventions()),
        ("counts", lib.counts.clone()),
        ("entries", Data::List(lib.entries.clone())),
    ])
}
fn entry_document(entry: &Data) -> Data {
    map(vec![
        ("schema", text("metahz.closed-form-entry/1")),
        ("conventions", conventions()),
        ("entry", entry.clone()),
    ])
}
fn skills_document(lib: &Library) -> Data {
    let collections = lib.entries.iter().map(|e| {
        let id = e.str_at("id");
        let skills = ACTIONS.iter().map(|action| {
            map(vec![
                ("id", Data::Text(format!("{id}.{action}"))),
                ("action", text(action)),
                ("execution", text("study-procedure")),
                ("href", Data::Text(format!("{API_BASE}/skills/{id}.{action}.yaml"))),
            ])
        });
        map(vec![
            ("entryId", e.prop("id")),
            ("name", e.prop("name")),
            ("exactness", e.prop("class")),
            ("skills", Data::List(skills.collect())),
        ])
    });
    map(vec![
        ("schema", text("metahz.closed-form-skills/1")),
        (
            "execution",
            text("Study procedures; retrieving a record does not execute a model or prove a result."),
        ),
        ("collections", Data::List(collections.collect())),
    ])
}

/// `coordinateMatrix(entries, families)`.
fn coordinate_matrix(entries: &[&Data], families: &[&str]) -> Data {
    Data::List(
        COORDINATES
            .iter()
            .map(|(coordinate, source)| {
                let pattern = pattern::Pattern::new(source, true).ok();
                let cells = families.iter().map(|family| {
                    let ids: Vec<Data> = entries
                        .iter()
                        .filter(|e| {
                            e.str_at("family") == *family
                                && pattern
                                    .as_ref()
                                    .is_some_and(|p| p.test(&js_string(&e.prop("geometry"))))
                        })
                        .map(|e| e.prop("id"))
                        .collect();
                    let found = !ids.is_empty();
                    map(vec![
                        ("family", text(family)),
                        ("entries", Data::List(ids)),
                        (
                            "status",
                            text(if found { "geometry-indexed" } else { "unreviewed" }),
                        ),
                        (
                            "reason",
                            text(if found { GEOMETRY_REASON } else { UNREVIEWED_REASON }),
                        ),
                    ])
                });
                map(vec![
                    ("coordinate", text(coordinate)),
                    ("families", Data::List(cells.collect())),
                ])
            })
            .collect(),
    )
}

/// `crossIndex(entries, values)`: first-seen keys, sorted with `localeCompare`.
fn cross_index(entries: &[&Data], values: impl Fn(&Data) -> Vec<String>) -> Index {
    let mut index: Index = vec![];
    let mut position: HashMap<String, usize> = HashMap::new();
    for entry in entries {
        let mut seen = HashSet::new();
        for value in values(entry) {
            if !seen.insert(value.clone()) {
                continue;
            }
            let id = entry.str_at("id").to_string();
            match position.get(&value) {
                Some(&i) => index[i].1.push(id),
                None => {
                    position.insert(value.clone(), index.len());
                    index.push((value, vec![id]));
                }
            }
        }
    }
    index.sort_by(|a, b| locale_compare(&a.0, &b.0));
    index
}
fn facet_values(e: &Data, key: &str) -> Vec<String> {
    e.get("facets")
        .map(|f| f.list_at(key))
        .unwrap_or_default()
        .iter()
        .map(js_string)
        .collect()
}
type Index = Vec<(String, Vec<String>)>;
/// The library's four cross-indices: (key, heading, index) in reader order.
fn indices(lib: &Library) -> Vec<(&'static str, &'static str, Index)> {
    let entries = lib.reader_entries();
    vec![
        (
            "method",
            "Method → solutions",
            cross_index(&entries, |e: &Data| facet_values(e, "method")),
        ),
        (
            "application",
            "Application → solutions",
            cross_index(&entries, |e: &Data| {
                e.list_at("applications")
                    .iter()
                    .map(|a| js_string(&a.prop("domain")))
                    .collect()
            }),
        ),
        (
            "specialFunction",
            "Special function → solutions",
            cross_index(&entries, |e: &Data| facet_values(e, "specialFunctions")),
        ),
        (
            "geometry",
            "Coordinate / geometry → solutions",
            cross_index(&entries, |e: &Data| vec![js_string(&e.prop("geometry"))]),
        ),
    ]
}

fn audit_document(lib: &Library, support: &Support) -> Data {
    let entries: Vec<&Data> = lib.entries.iter().collect();
    let classes: Vec<(&str, Data)> = CLASS_IDS
        .iter()
        .map(|c| (*c, count(entries.iter().filter(|e| e.str_at("class") == *c).count())))
        .collect();
    let appendix = [
        (
            "Hammerstad–Jensen microstrip models",
            "https://doi.org/10.1109/MWSYM.1980.1124303",
            "[VERIFY] Consult the original fitted electrostatic/dispersive data and separate finite-thickness corrections before assigning a geometry range or accuracy.",
        ),
        (
            "Kirschning–Jansen microstrip dispersion",
            "https://doi.org/10.1049/el:19820186",
            "[VERIFY] Accuracy against original numerical data is not a universal measured tolerance. Independent published measured-data comparisons have percent-level deviations: https://doi.org/10.1109/22.3561.",
        ),
        (
            "Wheeler microstrip approximation (1977)",
            "https://doi.org/10.1109/TMTT.1977.1129179",
            "[VERIFY] Transmission-Line Properties of a Strip on a Dielectric Sheet on a Plane, IEEE T-MTT 25(8), 631–647 (1977). Bibliographic identity verified; review the original approximations, regime and source comparisons before quoting coefficients or accuracy.",
        ),
        (
            "Kraus helix design rules",
            "https://doi.org/10.1109/JRPROC.1949.231279",
            "[VERIFY] Original axial-mode measurements and dimensional design region; no universal gain/axial-ratio error bound asserted.",
        ),
    ];
    map(vec![
        ("schema", text("metahz.closed-form-audit/1")),
        (
            "scope",
            text("Versioned survey, not a claim of all historical solutions. See retained study-scope.md for the full requested floor."),
        ),
        ("counts", lib.counts.clone()),
        ("requestedFloor", support.target.clone()),
        ("researchReview", support.review.clone()),
        ("coordinates", coordinate_matrix(&entries, &FAMILY_IDS)),
        ("classes", map(classes)),
        (
            "coveredSeeds",
            Data::List(
                entries
                    .iter()
                    .map(|e| map(vec![("id", e.prop("id")), ("seeds", e.prop("seedCoverage"))]))
                    .collect(),
            ),
        ),
        (
            "mergedVariants",
            Data::List(
                entries
                    .iter()
                    .filter(|e| e.list_at("seedCoverage").len() > 1)
                    .map(|e| {
                        map(vec![
                            ("id", e.prop("id")),
                            ("variants", e.prop("seedCoverage")),
                            (
                                "reason",
                                text("Shared problem/method or explicitly labeled subcases; read reductions before reuse."),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "classificationDecisions",
            Data::List(
                entries
                    .iter()
                    .filter(|e| ["S", "R", "A"].contains(&e.str_at("class")))
                    .map(|e| {
                        map(vec![
                            ("id", e.prop("id")),
                            ("class", e.prop("class")),
                            ("reason", e.prop("reduction")),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "review",
            Data::List(
                entries
                    .iter()
                    .filter(|e| !e.list_at("verificationNotes").is_empty())
                    .map(|e| map(vec![("id", e.prop("id")), ("notes", e.prop("verificationNotes"))]))
                    .collect(),
            ),
        ),
        (
            "leastComplete",
            texts(&[
                "Exotic localized and curved-spacetime fields",
                "Complex and time-varying media",
                "Advanced diffraction and generating operators",
            ]),
        ),
        (
            "empiricalAppendix",
            Data::List(
                appendix
                    .iter()
                    .map(|(name, source, detail)| {
                        map(vec![
                            ("name", text(name)),
                            ("classification", text("empirical / not a Maxwell solution")),
                            ("source", text(source)),
                            ("dataAndAccuracy", text(detail)),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

fn openapi_document(lib: &Library) -> Data {
    let operation = |summary: &str, schema: Data| {
        let content = map(vec![("application/yaml", map(vec![("schema", schema)]))]);
        map(vec![(
            "get",
            map(vec![
                ("summary", text(summary)),
                (
                    "responses",
                    map(vec![
                        (
                            "200",
                            map(vec![
                                ("description", text("Public YAML reference record; no computation")),
                                ("content", content),
                            ]),
                        ),
                        ("404", map(vec![("description", text("Unknown static record"))])),
                    ]),
                ),
            ]),
        )])
    };
    let with_parameters = |parameters: Vec<Data>, operation: Data| {
        let mut fields = vec![("parameters".to_string(), Data::List(parameters))];
        if let Data::Map(rest) = operation {
            fields.extend(rest);
        }
        Data::object(fields)
    };
    let ids = Data::List(lib.entries.iter().map(|e| e.prop("id")).collect());
    let parameter = |name: &str, values: Data| {
        map(vec![
            ("name", text(name)),
            ("in", text("path")),
            ("required", Data::Bool(true)),
            ("schema", map(vec![("type", text("string")), ("enum", values)])),
        ])
    };
    let reference = |name: &str| map(vec![("$ref", Data::Text(format!("#/components/schemas/{name}")))]);
    let paths = map(vec![
        (
            format!("{API_BASE}/catalog.yaml"),
            operation(
                "Read complete catalog",
                map(vec![
                    ("type", text("object")),
                    ("required", texts(&["schema", "conventions", "counts", "entries"])),
                    (
                        "properties",
                        map(vec![
                            ("schema", map(vec![("const", text("metahz.closed-form-catalog/1"))])),
                            (
                                "entries",
                                map(vec![("type", text("array")), ("items", reference("Entry"))]),
                            ),
                        ]),
                    ),
                ]),
            ),
        ),
        (
            format!("{API_BASE}/skills.yaml"),
            operation(
                "Discover skill collections",
                map(vec![
                    ("type", text("object")),
                    ("required", texts(&["schema", "collections"])),
                ]),
            ),
        ),
        (
            format!("{API_BASE}/entries/{{id}}.yaml"),
            with_parameters(
                vec![parameter("id", ids.clone())],
                operation(
                    "Read a solution",
                    map(vec![
                        ("type", text("object")),
                        ("required", texts(&["schema", "entry"])),
                        (
                            "properties",
                            map(vec![
                                ("schema", map(vec![("const", text("metahz.closed-form-entry/1"))])),
                                ("entry", reference("Entry")),
                            ]),
                        ),
                    ]),
                ),
            ),
        ),
        (
            format!("{API_BASE}/skills/{{id}}.{{action}}.yaml"),
            with_parameters(
                vec![parameter("id", ids), parameter("action", texts(&ACTIONS))],
                operation("Retrieve a study procedure", reference("StudySkill")),
            ),
        ),
        (
            format!("{API_BASE}/audit.yaml"),
            operation(
                "Read coverage and review items",
                map(vec![("type", text("object"))]),
            ),
        ),
        (
            format!("{API_BASE}/evaluators.yaml"),
            operation(
                "Read local evaluator schemas and launch instructions",
                map(vec![("type", text("object"))]),
            ),
        ),
    ]);
    map(vec![
        ("openapi", text("3.1.0")),
        (
            "info",
            map(vec![
                ("title", text("MetaHz closed-form study skills")),
                ("version", text("1.0.0")),
                (
                    "description",
                    text("Public static read API. No server-side filtering or model execution. Numerical service is a separate explicitly started local process."),
                ),
            ]),
        ),
        ("servers", Data::List(vec![map(vec![("url", text("https://metahz.ai"))])])),
        ("paths", paths),
        (
            "components",
            map(vec![(
                "schemas",
                map(vec![
                    ("Entry", Data::from_json(entry_schema())),
                    ("StudySkill", Data::from_json(skill_schema())),
                ]),
            )]),
        ),
    ])
}

fn input_schema() -> Data {
    map(vec![
        ("type", text("object")),
        (
            "properties",
            map(vec![
                (
                    "question",
                    map(vec![("type", text("string")), ("maxLength", count(4000))]),
                ),
                (
                    "assumptions",
                    map(vec![
                        ("type", text("array")),
                        ("items", map(vec![("type", text("string"))])),
                    ]),
                ),
            ]),
        ),
        ("additionalProperties", Data::Bool(false)),
    ])
}

/// `createSkill(entry, action)`, including JavaScript property-read and spread
/// semantics for caller-supplied entries. TypeErrors are reported with a
/// `TypeError:` prefix; contract failures keep the original schema messages.
fn skill(entry: &Data, action: &str) -> Result<Data> {
    if !ACTIONS.contains(&action) {
        return Err("Unknown closed-form skill action.".into());
    }
    let get = |value: &Data, key: &str| -> Result<Data> {
        match value {
            Data::Undefined | Data::Null => Err(format!(
                "TypeError: Cannot read properties of {} (reading '{key}')",
                js_string(value)
            )),
            _ => Ok(value.prop(key)),
        }
    };
    let spread = |value: Data, what: &str| -> Result<Vec<Data>> {
        match value {
            Data::List(items) => Ok(items),
            Data::Text(s) => Ok(s.chars().map(|c| Data::Text(c.to_string())).collect()),
            _ => Err(format!("TypeError: {what} is not iterable")),
        }
    };
    let mut describe = vec![
        get(entry, "problem")?,
        get(entry, "equation")?,
        get(entry, "reduction")?,
        get(entry, "method")?,
    ];
    describe.extend(spread(get(entry, "validity")?, "entry.validity")?);
    let mut derive = spread(get(entry, "proof")?, "entry.proof")?;
    derive.push(text(DERIVE_CHECK));
    let benchmark = get(entry, "benchmark")?;
    let mut verify = vec![get(entry, "dimensionCheck")?, get(entry, "limitCheck")?];
    verify.extend(spread(get(&benchmark, "tests")?, "entry.benchmark.tests")?);
    match get(&benchmark, "pitfalls")? {
        Data::List(items) => verify.extend(
            items
                .iter()
                .map(|item| Data::Text(format!("Pitfall: {}", js_string(item)))),
        ),
        _ => return Err("TypeError: entry.benchmark.pitfalls.map is not a function".into()),
    }
    let Data::List(extensions) = get(entry, "extensions")? else {
        return Err("TypeError: entry.extensions.flatMap is not a function".into());
    };
    let mut extend = vec![];
    for item in &extensions {
        extend.push(get(item, "title")?);
        extend.extend(spread(get(item, "steps")?, "item.steps")?);
        let class = match get(item, "changesClassTo")? {
            Data::Undefined | Data::Null => get(entry, "class")?,
            class => class,
        };
        extend.push(Data::Text(format!(
            "Resulting exactness: {}; retain the stated assumptions.",
            js_string(&class)
        )));
    }
    let steps = match action {
        "describe" => describe,
        "derive" => derive,
        "verify" => verify,
        _ => extend,
    };
    let id = js_string(&get(entry, "id")?);
    let title = format!(
        "{}{}: {}",
        action[..1].to_uppercase(),
        &action[1..],
        js_string(&get(entry, "name")?)
    );
    let skill = map(vec![
        ("schema", text("metahz.closed-form-skill/1")),
        ("id", Data::Text(format!("{id}.{action}"))),
        ("entryId", get(entry, "id")?),
        ("title", Data::Text(title)),
        ("action", text(action)),
        ("execution", text("study-procedure")),
        ("exactness", get(entry, "class")?),
        ("equation", get(entry, "equation")?),
        ("inputSchema", input_schema()),
        (
            "outputContract",
            map(vec![
                ("required", texts(&schema::OUTPUT_REQUIRED)),
                ("evidence", text(EVIDENCE)),
            ]),
        ),
        ("steps", Data::List(steps)),
        ("equations", get(entry, "results")?),
        ("assumptions", get(entry, "validity")?),
        ("constraints", texts(&CONSTRAINTS)),
        ("reviewItems", get(entry, "verificationNotes")?),
        ("references", get(entry, "references")?),
        (
            "links",
            map(vec![
                ("entry", Data::Text(format!("{API_BASE}/entries/{id}.yaml"))),
                ("self", Data::Text(format!("{API_BASE}/skills/{id}.{action}.yaml"))),
            ]),
        ),
    ]);
    schema::assert_schema(&skill, skill_schema(), "$")?;
    Ok(skill)
}

/// Original public `catalog.yaml` document: conventions, counts and every entry in
/// source file order (classical, then modern).
pub fn catalog() -> Result<Value> {
    Ok(catalog_document(library()?).to_json())
}

/// Reader query: `{query?, family?, exactness?, application?}` (strings; empty
/// disables). Returns matching IDs and complete entries in reader order, plus the
/// reader facets. Unknown family/class/domain values match nothing, as in the original.
pub fn query(filters: &Value) -> Result<Value> {
    let lib = library()?;
    let f = Filters::parse(filters)?;
    let ids = lib.filter(&f);
    let families: serde_json::Map<String, Value> = FAMILY_IDS
        .iter()
        .map(|k| {
            let n = lib.entries.iter().filter(|e| e.str_at("family") == *k).count();
            (k.to_string(), json!(n))
        })
        .collect();
    let classes: serde_json::Map<String, Value> = CLASS_IDS
        .iter()
        .map(|k| {
            let n = lib.entries.iter().filter(|e| e.str_at("class") == *k).count();
            (k.to_string(), json!(n))
        })
        .collect();
    Ok(json!({
        "schema": "metaclaw.closed-form-query/1",
        "filters": f.to_json(),
        "count": ids.len(),
        "ids": ids.iter().map(|&i| lib.entries[i].str_at("id")).collect::<Vec<_>>(),
        "entries": ids.iter().map(|&i| lib.entries[i].to_json()).collect::<Vec<_>>(),
        "facets": {"families": families, "classes": classes, "applicationDomains": lib.domains()},
    }))
}

/// `{entryId, action}` for a packaged entry, or `{entry, action}` for a
/// caller-supplied entry object (original `createSkill` semantics).
pub fn create_skill(request: &Value) -> Result<Value> {
    let r = request
        .as_object()
        .ok_or("Closed-form skill request must be an object")?;
    if let Some(key) = r
        .keys()
        .find(|k| !["entryId", "entry", "action"].contains(&k.as_str()))
    {
        return Err(format!("Unsupported closed-form skill request field {key}"));
    }
    let action = r.get("action").and_then(Value::as_str).unwrap_or("");
    if !ACTIONS.contains(&action) {
        return Err("Unknown closed-form skill action.".into());
    }
    let skill = match (r.get("entryId"), r.get("entry")) {
        (Some(id), None) => {
            let id = id.as_str().ok_or("Closed-form entryId must be a string")?;
            let entry = library()?
                .find(id)
                .ok_or_else(|| format!("Unknown closed-form entry {id}."))?;
            skill(entry, action)?
        }
        (None, Some(entry)) => skill(&Data::from_json(entry), action)?,
        _ => return Err("Provide exactly one of entryId or entry".into()),
    };
    Ok(skill.to_json())
}

/// Reader cross-indices (`method`, `application`, `specialFunction`, `geometry`),
/// each `[[label, [ids…]], …]`, plus the reader coordinate × family matrix.
pub fn cross_indices() -> Result<Value> {
    let lib = library()?;
    let mut out = serde_json::Map::new();
    for (key, _, index) in indices(lib) {
        out.insert(key.into(), json!(index));
    }
    out.insert(
        "coordinates".into(),
        coordinate_matrix(&lib.reader_entries(), &FAMILY_IDS).to_json(),
    );
    Ok(Value::Object(out))
}
/// Original public `audit.yaml` document.
pub fn audit() -> Result<Value> {
    Ok(audit_document(library()?, support()?).to_json())
}
/// Original public `skills.yaml` collection document.
pub fn skills() -> Result<Value> {
    Ok(skills_document(library()?).to_json())
}
/// Original public `openapi.yaml` document.
pub fn openapi() -> Result<Value> {
    Ok(openapi_document(library()?).to_json())
}
/// Original `evaluators.yaml`: schemas for a separate Python service. Studio never
/// starts or calls that service.
pub fn evaluators() -> Result<Value> {
    Ok(support()?.evaluators.to_json())
}
/// Original public `entries/{id}.yaml` document.
pub fn entry(id: &str) -> Result<Value> {
    let lib = library()?;
    let entry = lib
        .find(id)
        .ok_or_else(|| format!("Unknown closed-form entry {id}."))?;
    Ok(entry_document(entry).to_json())
}
/// Pure contract constants: API base, actions, taxonomy, coordinate sources and schemas.
pub fn contracts() -> Value {
    let labels = |pairs: &[(&str, &str)]| -> Value {
        Value::Object(
            pairs
                .iter()
                .map(|(k, v)| (k.to_string(), json!(v)))
                .collect(),
        )
    };
    let coordinates: Vec<Value> = COORDINATES
        .iter()
        .map(|(name, source)| json!([name, source, "i"]))
        .collect();
    json!({
        "apiBase": API_BASE,
        "actions": ACTIONS,
        "families": labels(&FAMILIES),
        "classes": labels(&CLASSES),
        "coordinates": coordinates,
        "entrySchema": entry_schema(),
        "skillSchema": skill_schema(),
        "sources": SOURCES,
    })
}

/// Serialized download: `{document, entryId?, action?, format?: "yaml"|"json"}` where
/// document is catalog, skills, audit, openapi, evaluators, entry, skill,
/// entry-schema or skill-schema. Returns `{name, mediaType, text, document}`.
pub fn export(request: &Value) -> Result<Value> {
    let r = request
        .as_object()
        .ok_or("Closed-form export request must be an object")?;
    let document = r
        .get("document")
        .and_then(Value::as_str)
        .ok_or("Closed-form export document is required")?;
    let format = match r.get("format") {
        None | Some(Value::Null) => "yaml",
        Some(f) => f
            .as_str()
            .filter(|f| ["yaml", "json"].contains(f))
            .ok_or("Closed-form export format must be yaml or json")?,
    };
    let lib = library()?;
    let entry = || -> Result<&Data> {
        let id = r
            .get("entryId")
            .and_then(Value::as_str)
            .ok_or("Closed-form export entryId is required")?;
        lib.find(id)
            .ok_or_else(|| format!("Unknown closed-form entry {id}."))
    };
    let (name, value) = match document {
        "catalog" => ("catalog".to_string(), catalog_document(lib)),
        "skills" => ("skills".into(), skills_document(lib)),
        "audit" => ("audit".into(), audit_document(lib, support()?)),
        "openapi" => ("openapi".into(), openapi_document(lib)),
        "evaluators" => ("evaluators".into(), support()?.evaluators.clone()),
        "entry" => {
            let e = entry()?;
            (e.str_at("id").to_string(), entry_document(e))
        }
        "skill" => {
            let e = entry()?;
            let action = r.get("action").and_then(Value::as_str).unwrap_or("");
            (format!("{}.{action}", e.str_at("id")), skill(e, action)?)
        }
        "entry-schema" => (
            "closed-form-entry.schema".into(),
            Data::from_json(entry_schema()),
        ),
        "skill-schema" => (
            "closed-form-skill.schema".into(),
            Data::from_json(skill_schema()),
        ),
        _ => return Err(format!("Unknown closed-form export {document}")),
    };
    let text = serialize(&value, format)?;
    Ok(json!({
        "name": format!("{name}.{format}"),
        "mediaType": if format == "json" { "application/json" } else { "application/yaml" },
        "text": text,
        "document": document,
    }))
}
fn serialize(value: &Data, format: &str) -> Result<String> {
    if format == "json" {
        Ok(value.stringify(true) + "\n")
    } else {
        serde_yaml_ng::to_string(&value.to_yaml()).map_err(|e| format!("YAML export failed: {e}"))
    }
}

/// Initial persisted reader state.
pub fn initial_state() -> Value {
    view::initial_state()
}
/// Apply one `data-action="closed-form-*"` event to persisted state.
pub fn apply(state: &Value, event: &Value) -> Result<Value> {
    view::apply(state, event)
}
/// Complete reader HTML for persisted state. Never fails; load errors render an alert.
pub fn render(state: &Value) -> String {
    view::render(state)
}
