//! Rust-rendered closed-form reader. Every control carries `data-action="closed-form-*"`
//! with `data-parameter`, `data-value` or `data-entry-id`; root browser effects pass
//! them to [`apply`], persist the returned state and re-render. Equations are escaped
//! LaTeX source in `data-closed-form-latex`; an optional external KaTeX bootstrap may
//! typeset them (trust off, strict errors) and keeps the source on failure. No
//! evaluator, model or solver is executable from this view.
use super::data::{Data, js_string};
use super::{
    ACTIONS, API_BASE, CLASS_IDS, CLASSES, FAMILIES, FAMILY_IDS, Filters, Library,
    coordinate_matrix, indices, library, serialize, skill, support,
};
use crate::model::Result;
use crate::view::escape;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fmt::Write;

const VIEWS: [(&str, &str); 4] = [
    ("catalog", "Solution library"),
    ("index", "Cross-indices"),
    ("audit", "Scope & audit"),
    ("api", "Skills & API"),
];
const VIEW_KEYS: [&str; 4] = ["catalog", "index", "audit", "api"];
const FORMATS: [&str; 2] = ["yaml", "json"];
const NOTATION: [(&str, &str); 6] = [
    ("Units", "SI throughout. Dimensional checks accompany every record."),
    ("Time convention", "Re{E exp(jωt)}; outgoing waves use exp(−jkr)."),
    (
        "Homogeneous isotropic media",
        "k = ω√(με), η = √(μ/ε). Choose passive branches consistently in lossy media.",
    ),
    (
        "Static limit",
        "Static Maxwell / Laplace–Poisson solutions retain their explicit static reduction.",
    ),
    (
        "Proof evidence",
        "Boundary/source checks, construction and uniqueness arguments are explanatory outlines. Numerical spot checks have a separate, bounded meaning.",
    ),
    (
        "Separability",
        "Scalar separability alone does not establish vector separability. Coupled vector boundary conditions may require a semi-analytic system.",
    ),
];
const NEGATIVE_SPACE: [(&str, &str); 6] = [
    (
        "Finite cylinder, cube & finite plate scattering",
        "Finite ends and corners couple modes. Use MoM/BEM, FEM or FDTD; compare local cylinder, sphere, wedge and physical-optics limits.",
    ),
    (
        "Finite dipole current & mutually coupled finite arrays",
        "Hallén/Pocklington or surface integral equations determine the unknown current. An assumed sinusoidal current or array factor does not solve that coupled boundary-value problem.",
    ),
    (
        "Full-wave microstrip line & patch",
        "Open, inhomogeneous boundaries require spectral-domain, integral-equation or full-wave numerical methods. Quasi-static line fits and patch cavity models have reduced scope.",
    ),
    (
        "Rectangular dielectric guide, ridge guide & general dielectric resonator",
        "Vector interface conditions generally couple separated modes. Use mode matching, FEM or integral equations; slab, fiber and cavity solutions provide limits.",
    ),
    (
        "General penetrable wedge & rough surface",
        "No universal finite closed form. Material interfaces and arbitrary surface spectra require numerical or semi-analytic matching; distinguish special geometries from the general problem.",
    ),
    (
        "Townes profile",
        "The radial stationary nonlinear Schrödinger boundary-value problem is solved numerically; the one-dimensional sech soliton is a different reduced problem.",
    ),
];

/// Persisted reader state (`metaclaw.closed-form-state/1`).
pub(super) struct State {
    view: &'static str,
    filters: Filters,
    selected: String,
    action: &'static str,
    format: &'static str,
}
impl State {
    fn to_json(&self) -> Value {
        json!({
            "schema": "metaclaw.closed-form-state/1",
            "view": self.view,
            "query": self.filters.query,
            "family": self.filters.family,
            "exactness": self.filters.exactness,
            "application": self.filters.application,
            "selected": self.selected,
            "action": self.action,
            "format": self.format,
        })
    }
}

fn pick(value: Option<&str>, allowed: &[&'static str]) -> Option<&'static str> {
    value.and_then(|v| allowed.iter().copied().find(|a| *a == v))
}
fn family_label(code: &str) -> &'static str {
    FAMILIES.iter().find(|(k, _)| *k == code).map_or("", |(_, v)| v)
}
fn class_label(code: &str) -> &'static str {
    CLASSES.iter().find(|(k, _)| *k == code).map_or("", |(_, v)| v)
}

/// Normalize persisted state. Unknown values fall back to defaults with a notice;
/// an unknown entry falls back to the first reader entry, as the original does.
fn normalize(v: &Value, lib: &'static Library) -> (State, Vec<&'static str>) {
    let mut notes: Vec<&'static str> = vec![];
    let field = |key: &str| v.get(key).and_then(Value::as_str);
    let mut families = vec![""];
    families.extend(FAMILY_IDS);
    let mut classes = vec![""];
    classes.extend(CLASS_IDS);
    let mut domains = vec![""];
    domains.extend(lib.domains());
    let mut choose = |key: &str,
                      allowed: &[&'static str],
                      fallback: &'static str,
                      note: &'static str| {
        match field(key) {
            None => fallback,
            Some(x) => pick(Some(x), allowed).unwrap_or_else(|| {
                notes.push(note);
                fallback
            }),
        }
    };
    let view = choose("view", &VIEW_KEYS, "catalog", "Unknown view restored to the solution library.");
    let family = choose("family", &families, "", "Unknown family filter cleared.");
    let exactness = choose("exactness", &classes, "", "Unknown exactness filter cleared.");
    let application = choose("application", &domains, "", "Unknown application filter cleared.");
    let action = choose("action", &ACTIONS, "describe", "Unknown skill procedure restored to describe.");
    let format = choose("format", &FORMATS, "yaml", "Unknown skill output format restored to YAML.");
    let first = lib
        .reader
        .first()
        .map(|&i| lib.entries[i].str_at("id"))
        .unwrap_or("");
    let selected = match field("selected") {
        Some(id) if lib.find(id).is_some() => id,
        Some(id) if !id.is_empty() => {
            notes.push("Saved entry is not in this catalog; the first solution is shown.");
            first
        }
        _ => first,
    };
    let state = State {
        view,
        filters: Filters {
            query: field("query").unwrap_or("").to_string(),
            family: family.into(),
            exactness: exactness.into(),
            application: application.into(),
        },
        selected: selected.into(),
        action,
        format,
    };
    (state, notes)
}

pub fn initial_state() -> Value {
    match library() {
        Ok(lib) => normalize(&Value::Null, lib).0.to_json(),
        Err(_) => json!({
            "schema": "metaclaw.closed-form-state/1", "view": "catalog", "query": "", "family": "",
            "exactness": "", "application": "", "selected": "", "action": "describe", "format": "yaml",
        }),
    }
}

/// Apply `{action, parameter?, value?, entryId?}` from a `closed-form-*` control.
/// `closed-form-export` is not a state change; call `closed_form::export` instead.
pub fn apply(state: &Value, event: &Value) -> Result<Value> {
    let lib = library()?;
    let (mut s, _) = normalize(state, lib);
    let action = event
        .get("action")
        .and_then(Value::as_str)
        .ok_or("Closed-form event action is required")?;
    let value = event.get("value").and_then(Value::as_str);
    match action {
        "closed-form-view" => {
            s.view = pick(value, &VIEW_KEYS).ok_or("Unknown closed-form view")?;
        }
        "closed-form-filter" => {
            let v = value.ok_or("Closed-form filter value must be a string")?;
            match event.get("parameter").and_then(Value::as_str) {
                Some("query") => s.filters.query = v.to_string(),
                Some("family") => {
                    if !v.is_empty() && !FAMILY_IDS.contains(&v) {
                        return Err("Unknown solution family".into());
                    }
                    s.filters.family = v.into();
                }
                Some("exactness") => {
                    if !v.is_empty() && !CLASS_IDS.contains(&v) {
                        return Err("Unknown exactness class".into());
                    }
                    s.filters.exactness = v.into();
                }
                Some("application") => {
                    if !v.is_empty() && !lib.domains().contains(&v) {
                        return Err("Unknown application domain".into());
                    }
                    s.filters.application = v.into();
                }
                _ => return Err("Unknown closed-form filter parameter".into()),
            }
        }
        "closed-form-clear" => s.filters = Filters::default(),
        "closed-form-select" => {
            let id = event
                .get("entryId")
                .and_then(Value::as_str)
                .or(value)
                .ok_or("Closed-form entry ID is required")?;
            if lib.find(id).is_none() {
                return Err(format!("Unknown closed-form entry {id}."));
            }
            s.selected = id.into();
            s.view = "catalog";
            s.action = "describe";
        }
        "closed-form-skill-action" => {
            s.action = pick(value, &ACTIONS).ok_or("Unknown closed-form skill action.")?;
        }
        "closed-form-format" => {
            s.format = pick(value, &FORMATS).ok_or("Unknown skill output format")?;
        }
        "closed-form-export" => {
            return Err("closed-form-export is served by closed_form::export".into());
        }
        _ => return Err(format!("Unsupported closed-form action {action}")),
    }
    Ok(s.to_json())
}

fn list(h: &mut String, items: &[Data]) {
    h.push_str("<ul>");
    for item in items {
        let _ = write!(h, "<li>{}</li>", escape(&js_string(item)));
    }
    h.push_str("</ul>");
}
fn ordered(h: &mut String, items: &[Data], class: &str) {
    let _ = write!(h, "<ol class=\"{class}\">");
    for item in items {
        let _ = write!(h, "<li>{}</li>", escape(&js_string(item)));
    }
    h.push_str("</ol>");
}
fn select_button(h: &mut String, id: &str, label: &str) {
    let _ = write!(
        h,
        "<button type=\"button\" data-action=\"closed-form-select\" data-entry-id=\"{}\">{}</button>",
        escape(id),
        escape(label)
    );
}
fn export_button(h: &mut String, document: &str, extra: &str, label: &str) {
    let _ = write!(
        h,
        "<button type=\"button\" class=\"download\" data-action=\"closed-form-export\" data-document=\"{document}\"{extra}>{}</button>",
        escape(label)
    );
}

pub fn render(state: &Value) -> String {
    let lib = match library() {
        Ok(lib) => lib,
        Err(e) => {
            return format!(
                "<main class=\"closed-form\" data-closed-form-ready=\"false\"><section role=\"alert\"><h2>Closed-form catalog unavailable</h2><p>{}</p><p>No records, skills or exports are presented.</p></section></main>",
                escape(&e)
            );
        }
    };
    let (s, notes) = normalize(state, lib);
    let total = lib.entries.len();
    let evaluators = support().map_or(0, |s| s.evaluators.list_at("evaluators").len());
    let mut h = format!(
        "<main class=\"closed-form\" data-closed-form-ready=\"true\" data-closed-form-view=\"{}\" data-closed-form-selected=\"{}\"><header class=\"closed-form-hero\"><p class=\"eyebrow\">The analytical electromagnetics library</p><h1>Closed-form solutions</h1><p class=\"lead\">What they solve. Why they work.<br>How to take the equations further.</p><p class=\"stats\"><span><strong>{total}</strong> solution records</span><span><strong>{}</strong> families</span><span><strong>{}</strong> study skills</span><span><strong>{evaluators}</strong> evaluator schemas · separate source service, not run by Studio</span></p></header>",
        s.view,
        escape(&s.selected),
        FAMILIES.len(),
        total * ACTIONS.len()
    );
    for note in notes {
        let _ = write!(h, "<p role=\"status\" class=\"notice\">{}</p>", escape(note));
    }
    h.push_str("<nav class=\"tabs\" aria-label=\"Closed-form library sections\">");
    for (key, label) in VIEWS {
        let _ = write!(
            h,
            "<button type=\"button\" data-action=\"closed-form-view\" data-value=\"{key}\"{}>{}</button>",
            if key == s.view { " aria-current=\"page\"" } else { "" },
            escape(label)
        );
    }
    h.push_str("</nav>");
    match s.view {
        "index" => index_view(&mut h, lib),
        "audit" => audit_view(&mut h, lib),
        "api" => api_view(&mut h),
        _ => catalog_view(&mut h, lib, &s),
    }
    h.push_str("</main>");
    h
}

fn catalog_view(h: &mut String, lib: &Library, s: &State) {
    let f = &s.filters;
    let _ = write!(
        h,
        "<section class=\"filters\" aria-label=\"Solution filters\"><label class=\"search\"><span class=\"sr-only\">Search solutions</span><input type=\"search\" data-action=\"closed-form-filter\" data-parameter=\"query\" value=\"{}\" placeholder=\"Search a solution, equation, application or scientist…\"></label><label>Exactness <select data-action=\"closed-form-filter\" data-parameter=\"exactness\"><option value=\"\">All classes</option>",
        escape(&f.query)
    );
    for (key, label) in CLASSES {
        let _ = write!(
            h,
            "<option value=\"{key}\"{}>{key} · {}</option>",
            if f.exactness == key { " selected" } else { "" },
            escape(label)
        );
    }
    h.push_str("</select></label><label>Application <select data-action=\"closed-form-filter\" data-parameter=\"application\"><option value=\"\">All applications</option>");
    for domain in lib.domains() {
        let _ = write!(
            h,
            "<option value=\"{}\"{}>{}</option>",
            escape(domain),
            if f.application == domain { " selected" } else { "" },
            escape(domain)
        );
    }
    let _ = write!(
        h,
        "</select></label></section><div class=\"layout\"><aside class=\"sidebar\"><h2>Solution families</h2><button type=\"button\" data-action=\"closed-form-filter\" data-parameter=\"family\" data-value=\"\" aria-pressed=\"{}\">All families <span>{}</span></button>",
        f.family.is_empty(),
        lib.entries.len()
    );
    for (key, label) in FAMILIES {
        let n = lib.entries.iter().filter(|e| e.str_at("family") == key).count();
        let _ = write!(
            h,
            "<button type=\"button\" data-action=\"closed-form-filter\" data-parameter=\"family\" data-value=\"{key}\" aria-pressed=\"{}\"><span><b>{key}</b> {}</span><small>{n}</small></button>",
            f.family == key,
            escape(label)
        );
    }
    let matches = lib.filter(f);
    let _ = write!(
        h,
        "</aside><div class=\"results\"><div class=\"result-heading\"><span role=\"status\">{} solutions</span><button type=\"button\" data-action=\"closed-form-clear\">Clear filters</button></div><div class=\"result-list\" aria-label=\"Solution results\">",
        matches.len()
    );
    for &i in &matches {
        let e = &lib.entries[i];
        let id = e.str_at("id");
        let _ = write!(
            h,
            "<button type=\"button\" data-action=\"closed-form-select\" data-entry-id=\"{}\" aria-pressed=\"{}\"><span>{}<small>{}</small></span><strong>{}</strong><p>{}</p></button>",
            escape(id),
            id == s.selected,
            escape(id),
            escape(e.str_at("class")),
            escape(e.str_at("name")),
            escape(e.str_at("equation"))
        );
    }
    if matches.is_empty() {
        h.push_str("<p class=\"empty\">No solutions match these filters. Clear a filter or try a broader term.</p>");
    }
    h.push_str("</div></div><div class=\"reading\">");
    if let Some(e) = lib.find(&s.selected) {
        detail(h, lib, e, s);
    }
    h.push_str("</div></div>");
}

fn detail(h: &mut String, lib: &Library, e: &Data, s: &State) {
    let id = e.str_at("id");
    let class = e.str_at("class");
    let _ = write!(
        h,
        "<article class=\"closed-form-detail\" aria-label=\"Selected solution\" data-entry-id=\"{}\"><div class=\"badges\"><span>{}</span><span data-kind=\"{}\">{}</span><span>{} confidence</span></div><h2>{}</h2><p class=\"history\">{}</p><p class=\"problem\">{}</p><div class=\"fact-grid\"><div><strong>Equation actually solved</strong><p>{}</p></div><div><strong>Reduction &amp; idealizations</strong><p>{}</p></div></div><section><h3>Key equations</h3>",
        escape(id),
        escape(id),
        escape(class),
        escape(class_label(class)),
        escape(e.str_at("confidence")),
        escape(e.str_at("name")),
        escape(e.str_at("history")),
        escape(e.str_at("problem")),
        escape(e.str_at("equation")),
        escape(e.str_at("reduction"))
    );
    for result in e.list_at("results") {
        let latex = escape(result.str_at("latex"));
        let _ = write!(
            h,
            "<figure><figcaption>{}</figcaption><div class=\"closed-form-equation\" data-closed-form-latex=\"{latex}\"><pre class=\"code\"><code>{latex}</code></pre><small>Equation source · typeset only by the optional external KaTeX presentation</small></div><p class=\"units\">{}</p><details><summary>LaTeX source</summary><pre class=\"code\">{latex}</pre></details></figure>",
            escape(result.str_at("label")),
            escape(result.str_at("units"))
        );
    }
    let _ = write!(
        h,
        "</section><section><h3>How it is solved</h3><p>{}</p></section><section><h3>Derivation &amp; proof outline</h3><p class=\"muted\">Read with the stated assumptions and cited source. These are explanatory proof steps, not formal proof certificates.</p>",
        escape(e.str_at("method"))
    );
    ordered(h, e.list_at("proof"), "proof");
    h.push_str("</section><section><h3>Validity &amp; checks</h3>");
    list(h, e.list_at("validity"));
    let _ = write!(
        h,
        "<div class=\"check\"><strong>Dimensional check</strong><p>{}</p><strong>Limiting case</strong><p>{}</p></div></section><section><h3>Expand the equations</h3>",
        escape(e.str_at("dimensionCheck")),
        escape(e.str_at("limitCheck"))
    );
    for extension in e.list_at("extensions") {
        let _ = write!(h, "<div class=\"extension\"><h4>{}</h4>", escape(extension.str_at("title")));
        ordered(h, extension.list_at("steps"), "steps");
        let resulting = match extension.get("changesClassTo") {
            Some(Data::Text(c)) => c.as_str(),
            _ => class,
        };
        let _ = write!(
            h,
            "<p class=\"muted\">Resulting class: {}. Read the new assumptions before reuse.</p></div>",
            escape(resulting)
        );
    }
    h.push_str("</section><section><h3>What it is used for</h3>");
    for app in e.list_at("applications") {
        let _ = write!(
            h,
            "<div class=\"application\"><p class=\"eyebrow\">{}</p><h4>{}</h4><p><strong>{}</strong></p><p>Adequacy limit: {}</p></div>",
            escape(app.str_at("domain")),
            escape(app.str_at("device")),
            escape(app.str_at("useMode")),
            escape(app.str_at("limit"))
        );
    }
    let benchmark = e.get("benchmark").cloned().unwrap_or(Data::Null);
    let _ = write!(
        h,
        "</section><section><h3>Numerical benchmark recipe</h3><p>{}</p>",
        escape(benchmark.str_at("parameters"))
    );
    list(h, benchmark.list_at("tests"));
    h.push_str("<h4>Numerical pitfalls</h4>");
    list(h, benchmark.list_at("pitfalls"));
    skill_section(h, e, s);
    let _ = write!(
        h,
        "<details class=\"facets\"><summary>Taxonomy &amp; facets</summary><dl><dt>Geometry</dt><dd>{}</dd>",
        escape(e.str_at("geometry"))
    );
    if let Some(Data::Map(facets)) = e.get("facets") {
        for (key, value) in facets {
            let shown = match value {
                Data::List(items) => items.iter().map(js_string).collect::<Vec<_>>().join(" · "),
                other => js_string(other),
            };
            let _ = write!(h, "<div><dt>{}</dt><dd>{}</dd></div>", escape(key), escape(&shown));
        }
    }
    h.push_str("</dl></details>");
    let related = e.strings_at("related");
    if !related.is_empty() {
        h.push_str("<section><h3>Related solutions</h3><div class=\"actions\">");
        for rid in related {
            let name = lib.find(rid).map_or("", |r| r.str_at("name"));
            select_button(h, rid, &format!("{rid} · {name}"));
        }
        h.push_str("</div></section>");
    }
    let notes = e.list_at("verificationNotes");
    if !notes.is_empty() {
        h.push_str("<section class=\"review\"><h3>Review notes</h3>");
        list(h, notes);
        h.push_str("</section>");
    }
    h.push_str("<section><h3>Sources</h3><ol>");
    for reference in e.list_at("references") {
        let _ = write!(
            h,
            "<li><a href=\"{}\" target=\"_blank\" rel=\"noreferrer noopener\" data-closed-form-reference>{} ↗</a><p class=\"muted\">{}</p></li>",
            escape(reference.str_at("url")),
            escape(reference.str_at("title")),
            escape(reference.str_at("locator"))
        );
    }
    h.push_str("</ol></section></article>");
}

fn skill_section(h: &mut String, e: &Data, s: &State) {
    let id = e.str_at("id");
    h.push_str("</section><section class=\"closed-form-skill\"><h3>Reusable skill collection</h3><p>Choose a procedure, then retrieve its versioned contract. A consumer follows the steps and reports the required evidence; Studio does not execute it.</p><div class=\"actions\" role=\"group\" aria-label=\"Skill procedures\">");
    for action in ACTIONS {
        let _ = write!(
            h,
            "<button type=\"button\" data-action=\"closed-form-skill-action\" data-value=\"{action}\" aria-pressed=\"{}\">{action}</button>",
            action == s.action
        );
    }
    h.push_str("</div>");
    let procedure = match skill(e, s.action) {
        Ok(procedure) => procedure,
        Err(error) => {
            let _ = write!(
                h,
                "<p role=\"alert\">Study procedure unavailable: {}</p></section>",
                escape(&error)
            );
            return;
        }
    };
    ordered(h, procedure.list_at("steps"), "steps");
    h.push_str("<div class=\"actions\" role=\"group\" aria-label=\"Skill output format\">");
    for format in FORMATS {
        let _ = write!(
            h,
            "<button type=\"button\" data-action=\"closed-form-format\" data-value=\"{format}\" aria-pressed=\"{}\">{}</button>",
            format == s.format,
            format.to_uppercase()
        );
    }
    let text = serialize(&procedure, s.format).unwrap_or_else(|e| e);
    let _ = write!(
        h,
        "</div><details><summary>Skill contract {}.{} · {}</summary><pre class=\"code\" data-closed-form-skill=\"{}.{}\" data-format=\"{}\">{}</pre></details><div class=\"actions\">",
        escape(id),
        s.action,
        s.format.to_uppercase(),
        escape(id),
        s.action,
        s.format,
        escape(&text)
    );
    let entry_attr = format!(" data-entry-id=\"{}\" data-format=\"{}\"", escape(id), s.format);
    export_button(
        h,
        "skill",
        &format!("{entry_attr} data-skill-action=\"{}\"", s.action),
        &format!("Download {id}.{}.{}", s.action, s.format),
    );
    export_button(h, "entry", &entry_attr, "Download complete entry");
    h.push_str("</div></section>");
}

fn index_view(h: &mut String, lib: &Library) {
    let names: HashMap<&str, &str> = lib
        .entries
        .iter()
        .map(|e| (e.str_at("id"), e.str_at("name")))
        .collect();
    h.push_str("<div class=\"document\"><h2>Find a solution from another direction</h2><p>Indices are generated from the same records used by the reader and exports. Open an entry to see its application use-mode and adequacy limit.</p><div class=\"class-grid\">");
    for (key, label) in CLASSES {
        let n = lib.entries.iter().filter(|e| e.str_at("class") == key).count();
        let _ = write!(h, "<div><strong>{n}</strong><span>{key} · {}</span></div>", escape(label));
    }
    h.push_str("</div><section><h3>Coordinate system × family</h3><p class=\"muted\">Counts index explicit geometry names. “?” means unreviewed coverage, not absence of a closed form. Vector boundary coupling and scalar separability must be checked in the record.</p><div class=\"table-scroll\"><table><thead><tr><th>Coordinates</th>");
    for key in FAMILY_IDS {
        let _ = write!(h, "<th>{key}</th>");
    }
    h.push_str("</tr></thead><tbody>");
    for row in coordinate_matrix(&lib.reader_entries(), &FAMILY_IDS).list() {
        let coordinate = row.str_at("coordinate");
        let _ = write!(h, "<tr><th>{}</th>", escape(coordinate));
        for cell in row.list_at("families") {
            let ids = cell.strings_at("entries");
            let _ = write!(
                h,
                "<td title=\"{}\" data-closed-form-coordinate=\"{}\" data-family=\"{}\" data-status=\"{}\">",
                escape(cell.str_at("reason")),
                escape(coordinate),
                escape(cell.str_at("family")),
                escape(cell.str_at("status"))
            );
            if ids.is_empty() {
                h.push('?');
            } else {
                let _ = write!(h, "<details><summary>{}</summary>", ids.len());
                for id in ids {
                    select_button(h, id, id);
                }
                h.push_str("</details>");
            }
            h.push_str("</td>");
        }
        h.push_str("</tr>");
    }
    h.push_str("</tbody></table></div></section>");
    for (key, heading, index) in indices(lib) {
        let _ = write!(h, "<section data-closed-form-index=\"{key}\"><h3>{}</h3>", escape(heading));
        for (label, ids) in index {
            let _ = write!(
                h,
                "<details><summary>{} <span class=\"muted\">({})</span></summary><div class=\"actions\">",
                escape(&label),
                ids.len()
            );
            for id in &ids {
                let name = names.get(id.as_str()).copied().unwrap_or("");
                select_button(h, id, &format!("{id} · {name}"));
            }
            h.push_str("</div></details>");
        }
        h.push_str("</section>");
    }
    h.push_str("</div>");
}

fn audit_view(h: &mut String, lib: &Library) {
    h.push_str("<div class=\"document\"><h2>Scope, classification &amp; open research</h2><p>This is a growing catalog of standard solution families, not a completeness theorem for the history of electromagnetics. Exact series and integral representations are included under their own classes. Unreviewed details are flagged in each record.</p><section><h3>Notation &amp; conventions</h3><table><tbody>");
    for (name, detail) in NOTATION {
        let _ = write!(h, "<tr><th>{}</th><td>{}</td></tr>", escape(name), escape(detail));
    }
    h.push_str("</tbody></table></section><section><h3>Exactness classes</h3><table><tbody>");
    for (key, label) in CLASSES {
        let _ = write!(h, "<tr><th>{key}</th><td>{}</td></tr>", escape(label));
    }
    h.push_str("</tbody></table><p>Transcendental eigenvalues, infinite extent, prescribed currents, ideal materials and finite-energy limits belong in the assumptions. A special-function basis with numerically matched coefficients belongs to S.</p></section><section><h3>Negative space</h3>");
    for (name, detail) in NEGATIVE_SPACE {
        let _ = write!(
            h,
            "<div class=\"application\"><h4>{}</h4><p>{}</p></div>",
            escape(name),
            escape(detail)
        );
    }
    h.push_str("</section><section><h3>Appendix B · empirical formulas are not solutions</h3><p>Hammerstad–Jensen and Wheeler microstrip fits, Kirschning–Jansen dispersion and Kraus helix design rules are excluded from the solution records. Their fitted geometry/frequency ranges and source-data accuracy must be checked in the original publication before use; this release does not certify a universal accuracy range.</p><div class=\"actions\">");
    export_button(h, "audit", " data-format=\"yaml\"", "Download the coverage and review audit");
    let review: Vec<&Data> = lib
        .reader_entries()
        .into_iter()
        .filter(|e| {
            e.strings_at("verificationNotes")
                .iter()
                .any(|n| n.contains("[VERIFY]"))
        })
        .collect();
    let _ = write!(
        h,
        "</div></section><section><h3>Outstanding verification</h3><p>{} entries carry explicit [VERIFY] work. Retrieving a derive or verify skill preserves these flags.</p>",
        review.len()
    );
    for e in review {
        let _ = write!(
            h,
            "<details data-entry-id=\"{}\"><summary>{} · {}</summary>",
            escape(e.str_at("id")),
            escape(e.str_at("id")),
            escape(e.str_at("name"))
        );
        list(h, e.list_at("verificationNotes"));
        h.push_str("</details>");
    }
    h.push_str("</section><section><h3>Remaining derivation work</h3><p>These named gaps are separate from record counts. A representation or an indexed subcase does not imply that all of its coefficients have been evaluated.</p>");
    let support = support();
    if let Err(error) = &support {
        let _ = write!(h, "<p role=\"alert\">Coverage records unavailable: {}</p>", escape(error));
    }
    if let Ok(support) = &support {
        for audit in support.review.list_at("audits") {
            h.push_str("<div>");
            for gap in audit.list_at("omittedSeedProblems") {
                let _ = write!(
                    h,
                    "<details><summary>{} · {}</summary><p>{}</p></details>",
                    escape(gap.str_at("family")),
                    escape(&gap.strings_at("seeds").join("; ")),
                    escape(gap.str_at("reason"))
                );
            }
            for gap in audit.list_at("partialSeedCoverage") {
                let ids = gap.strings_at("ids");
                let _ = write!(
                    h,
                    "<details><summary>{} · partial derivation</summary><p>{}</p><div class=\"actions\">",
                    escape(&ids.join(", ")),
                    escape(gap.str_at("detail"))
                );
                for id in ids.into_iter().filter(|id| lib.find(id).is_some()) {
                    select_button(h, id, &format!("{id} · open solution"));
                }
                h.push_str("</div></details>");
            }
            h.push_str("</div>");
        }
    }
    h.push_str("</section><section><h3>Requested coverage floor</h3><p>The seed list remains visible for future coverage reviews. A named seed may be a subcase, an extension, or an outstanding review item.</p>");
    if let Ok(support) = &support {
        for item in support.target.list_at("families") {
            let family = item.str_at("family");
            let _ = write!(
                h,
                "<details><summary>{} · {}</summary><p>{}</p></details>",
                escape(family),
                escape(family_label(family)),
                escape(item.str_at("requested"))
            );
        }
    }
    h.push_str("</section><section><h3>Completeness limits</h3><p>Exotic localized/curved-spacetime fields, complex/time-varying media and advanced diffraction/solution-generating families are the least confidently complete. The audit reports coordinate-family gaps as unreviewed; an empty cell is never used as proof that no closed form exists.</p></section></div>");
}

fn api_view(h: &mut String) {
    h.push_str("<div class=\"document\"><p class=\"eyebrow\">Version 1 · public read contracts</p><h2>Reuse the mathematics in your own tools</h2><p>Every solution is a collection of four study skills: describe, derive, verify and extend. Each contract includes steps, equations, assumptions, references and an output contract. Study skills are procedures for a human or agent; Studio does not execute them.</p><div class=\"actions\">");
    for (document, label) in [
        ("catalog", "Catalog YAML"),
        ("skills", "Skill collections"),
        ("openapi", "OpenAPI"),
        ("audit", "Coverage audit"),
        ("evaluators", "Evaluator schemas"),
        ("entry-schema", "Entry JSON Schema"),
        ("skill-schema", "Skill JSON Schema"),
    ] {
        export_button(h, document, " data-format=\"yaml\"", label);
    }
    let _ = write!(
        h,
        "</div><h3>Read a solution and its proof procedure</h3><pre class=\"code\">curl.exe https://metahz.ai{API_BASE}/entries/ST-001.yaml\ncurl.exe https://metahz.ai{API_BASE}/skills/ST-001.derive.yaml</pre><p>The public read API serves the same contracts as YAML with no authentication and performs no calculation. Studio generates them locally from the packaged records and makes no network request. IDs stay stable within this API version.</p><h3>Numerical evaluator schemas</h3><p>Seven bounded analytical formulas are available in the calculator below. Its inputs, domains and outputs use these same contracts. The remaining catalog entries provide study procedures.</p>"
    );
    match support() {
        Ok(support) => {
            h.push_str("<table><thead><tr><th>Evaluator</th><th>Name</th><th>Class</th><th>Model</th><th>Studio status</th></tr></thead><tbody>");
            for evaluator in support.evaluators.list_at("evaluators") {
                let _ = write!(
                    h,
                    "<tr data-closed-form-evaluator=\"{}\"><th>{}</th><td>{}</td><td>{}</td><td>{}</td><td>Executable in the formula calculator</td></tr>",
                    escape(evaluator.str_at("id")),
                    escape(evaluator.str_at("id")),
                    escape(evaluator.str_at("name")),
                    escape(evaluator.str_at("exactness_class")),
                    escape(evaluator.str_at("model"))
                );
            }
            h.push_str("</tbody></table>");
        }
        Err(error) => {
            let _ = write!(h, "<p role=\"alert\">Evaluator schemas unavailable: {}</p>", escape(&error));
        }
    }
    h.push_str("<h3>Use the installed runtime</h3><p>The formula calculator on this page works locally in your browser. The same seven evaluators are available through your installed MetaClaw runtime after connecting it from the Dashboard. Programmatic clients use its authenticated <code>POST /api/closed-form/v1/evaluate</code> endpoint; the public website read API does not execute calculations.</p><p>Example JSON request:</p><pre class=\"code\">{\n  \"evaluator\": \"fresnel_normal\",\n  \"inputs\": {\n    \"eta1_ohm\": 377.0,\n    \"eta2_ohm\": 188.5\n  }\n}</pre><p>This example returns reflectance 1/9 and transmittance 8/9. Read the returned assumptions and checks with the values. No separate source checkout or calculation service is required.</p><h3>Admission &amp; evidence</h3><p>Numerical methods accept typed SI inputs for named models. Unsupported models, invalid inputs and out-of-domain approximations reject explicitly. An evaluated reduced model is not a new full-wave simulation, convergence certificate or experimental validation. The remaining entries are study procedures with no numerical evaluator advertised.</p></div>");
}
