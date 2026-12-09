//! Filter Studio desktop screens: specification, exact-design views and runtime runs.
//! Every number shown is a returned engine or runtime field of the displayed design;
//! regions with ids are re-rendered alone while a search is followed.
use super::{Session, analysis as a, edit, engine, key, plots, text};
use crate::view::{escape, pretty};
use serde_json::Value;
use std::fmt::Write;

fn disabled(off: bool) -> &'static str {
    if off { " disabled" } else { "" }
}
fn button(action: &str, title: &str, off: bool) -> String {
    format!("<button data-action=\"filter-{action}\"{}>{}</button>", disabled(off), escape(title))
}
fn item(action: &str, id: &str, title: &str, off: bool) -> String {
    format!("<button data-action=\"filter-{action}\" data-id=\"{}\"{}>{}</button>", escape(id), disabled(off), escape(title))
}
fn pressed(action: &str, id: &str, title: &str, on: bool, off: bool) -> String {
    format!(
        "<button data-action=\"filter-{action}\" data-id=\"{}\" aria-pressed=\"{on}\"{} style=\"text-align:left\">{}</button>",
        escape(id),
        disabled(off),
        escape(title)
    )
}
fn note(text: &str) -> String {
    format!("<p class=\"property-note\">{}</p>", escape(text))
}
fn warning(text: &str) -> String {
    format!("<p class=\"notice error\" role=\"status\">{}</p>", escape(text))
}
fn n6(v: &Value) -> String {
    v.as_f64().map(edit::num6).unwrap_or_default()
}
fn ghz6(v: &Value) -> String {
    v.as_f64().map(|x| edit::num6(x / 1e9)).unwrap_or_default()
}
fn options(list: &[(&str, &str)]) -> Vec<(String, String)> {
    list.iter().map(|(v, l)| ((*v).to_string(), (*l).to_string())).collect()
}

struct Form<'a> {
    s: &'a Session,
    off: bool,
}
impl Form<'_> {
    fn value(&self, key: &str, committed: String) -> (String, bool) {
        match self.s.pending.get(key) {
            Some(v) => (v.clone(), true),
            None => (committed, false),
        }
    }
    fn input(&self, key: &str, label: &str, committed: String) -> String {
        let (value, pending) = self.value(key, committed);
        format!(
            "<label>{}{}<input id=\"filter-spec-{}\" data-filter-input=\"spec:{}\" value=\"{}\" style=\"width:100%\"{}></label>",
            escape(label),
            if pending { " · pending" } else { "" },
            escape(key),
            escape(key),
            escape(&value),
            disabled(self.off)
        )
    }
    fn select(&self, key: &str, label: &str, committed: &str, choices: &[(String, String)]) -> String {
        let (value, pending) = self.value(key, committed.to_string());
        let mut s = format!(
            "<label>{}{}<select id=\"filter-spec-{}\" data-filter-input=\"spec:{}\" style=\"width:100%\"{}>",
            escape(label),
            if pending { " · pending" } else { "" },
            escape(key),
            escape(key),
            disabled(self.off)
        );
        for (v, l) in choices {
            let _ = write!(s, "<option value=\"{}\"{}>{}</option>", escape(v), if *v == value { " selected" } else { "" }, escape(l));
        }
        s.push_str("</select></label>");
        s
    }
    fn check(&self, key: &str, label: &str, committed: bool) -> String {
        let (value, pending) = self.value(key, committed.to_string());
        format!(
            "<label><input type=\"checkbox\" id=\"filter-spec-{}\" data-filter-input=\"spec:{}\"{}{}> {}{}</label>",
            escape(key),
            escape(key),
            if value == "true" { " checked" } else { "" },
            disabled(self.off),
            escape(label),
            if pending { " · pending" } else { "" }
        )
    }
}

fn presets_section(s: &Session, off: bool) -> String {
    let spec = &s.work.draft.spec;
    let current = s.preset_for(spec);
    let current_id = current.map(|p| text(&p["id"]));
    let mut h = String::from("<details open><summary>Step 1 · Presets</summary><div style=\"display:flex;flex-direction:column;gap:4px\">");
    for p in s.presets["presets"].as_array().into_iter().flatten() {
        let id = text(&p["id"]);
        h.push_str(&pressed("preset", id, text(&p["label"]), current_id == Some(id), off));
    }
    h.push_str("</div>");
    match current {
        Some(p) => h.push_str(&note(text(&p["description"]))),
        None => h.push_str(&note("Custom specification: no engine preset matches it exactly, so preset stories and claim limits do not apply.")),
    }
    let seed = &spec["seed"];
    if seed.is_object() {
        h.push_str(&note(&format!(
            "Search seeded from a coupling-matrix fit of {} GHz centre, {} MHz bandwidth, {} dB ideal return loss and normalized zeros {} (kind {}). The seed is a starting design; its drawn-copper response and reported fit residual determine what it achieves.",
            a::trimmed(seed["f0_hz"].as_f64().unwrap_or(f64::NAN) / 1e9, 6),
            a::trimmed(seed["bw_hz"].as_f64().unwrap_or(f64::NAN) / 1e6, 6),
            a::trimmed(seed["return_loss_db"].as_f64().unwrap_or(f64::NAN), 3),
            a::floats(&seed["tx_zeros"]).iter().map(|z| a::trimmed(*z, 4)).collect::<Vec<_>>().join(", "),
            text(&seed["kind"])
        )));
        h.push_str(&button("remove-seed", "Remove seed hint", off));
    }
    h.push_str("</details>");
    h
}

fn models_section(s: &Session, off: bool) -> String {
    let mut h = format!(
        "<details open><summary>Named models and draft</summary><p class=\"property-note\">Committed draft revision {}{}. Named models store the committed draft only.</p><label>Model name<input id=\"filter-name\" data-filter-input=\"name\" maxlength=\"80\" value=\"{}\" style=\"width:100%\"></label>{}",
        s.work.revision,
        s.work.draft.preset.as_deref().map_or(String::new(), |p| format!(" · preset {}", escape(p))),
        escape(&s.name_draft),
        button("save-model", "Save draft as named model", off || s.name_draft.trim().is_empty())
    );
    for (i, named) in s.work.models.iter().enumerate() {
        let _ = write!(
            h,
            "<p data-filter-model=\"{i}\"><strong>{}</strong> {} {}</p>",
            escape(&named.name),
            item("open-model", &i.to_string(), "Open", off),
            item("delete-model", &i.to_string(), "Delete", off)
        );
    }
    if s.work.previous.is_some() {
        h.push_str(&button("previous", "Swap with previous draft", off));
    }
    h.push_str("</details>");
    h
}

fn window_section(f: &Form) -> String {
    let spec = &f.s.work.draft.spec;
    format!(
        "<details open><summary>Frequency window</summary>{}{}{}{}</details>",
        f.input("f_start_ghz", "Start (GHz)", ghz6(&spec["f_start_hz"])),
        f.input("f_stop_ghz", "Stop (GHz)", ghz6(&spec["f_stop_hz"])),
        f.input("points", "Frequency points (41–1601)", n6(&spec["points"])),
        f.input("z0_ohm", "Reference impedance (Ω)", n6(&spec["z0_ohm"]))
    )
}

fn mask_section(f: &Form, off: bool) -> String {
    let spec = &f.s.work.draft.spec;
    let mut h = String::from("<details open><summary>Mask</summary>");
    let passbands = spec["mask"]["passbands"].as_array().cloned().unwrap_or_default();
    for (i, band) in passbands.iter().enumerate() {
        let _ = write!(
            h,
            "<fieldset class=\"property-fields\"><legend>Passband {}</legend>{}{}{}{}{}{}{}</fieldset>",
            i + 1,
            f.input(&format!("pass.{i}.start_ghz"), "From (GHz)", ghz6(&band["start_hz"])),
            f.input(&format!("pass.{i}.stop_ghz"), "To (GHz)", ghz6(&band["stop_hz"])),
            f.input(&format!("pass.{i}.min_s21_db"), "S21 at least (dB)", n6(&band["min_s21_db"])),
            f.input(&format!("pass.{i}.max_s11_db"), "S11 at most (dB)", n6(&band["max_s11_db"])),
            f.input(
                &format!("pass.{i}.max_dissipated_percent"),
                "Dissipated at most (%; empty = no limit)",
                band["max_dissipated_fraction"].as_f64().map(|d| edit::num6(100.0 * d)).unwrap_or_default()
            ),
            f.input(&format!("pass.{i}.max_group_delay_ripple_ns"), "Group-delay ripple at most (ns; empty = no limit)", n6(&band["max_group_delay_ripple_ns"])),
            item("remove-pass", &i.to_string(), "Remove passband", off || passbands.len() <= 1)
        );
    }
    for (i, band) in spec["mask"]["stopbands"].as_array().into_iter().flatten().enumerate() {
        let _ = write!(
            h,
            "<fieldset class=\"property-fields\"><legend>Stopband {}</legend>{}{}{}{}</fieldset>",
            i + 1,
            f.input(&format!("stop.{i}.start_ghz"), "From (GHz)", ghz6(&band["start_hz"])),
            f.input(&format!("stop.{i}.stop_ghz"), "To (GHz)", ghz6(&band["stop_hz"])),
            f.input(&format!("stop.{i}.max_s21_db"), "S21 at most (dB)", n6(&band["max_s21_db"])),
            item("remove-stop", &i.to_string(), "Remove stopband", off)
        );
    }
    let _ = write!(h, "{}{}</details>", button("add-pass", "Add passband", off), button("add-stop", "Add stopband", off));
    h
}

fn robustness_section(f: &Form, off: bool) -> String {
    let spec = &f.s.work.draft.spec;
    let mode = spec["robustness"]["mode"].as_str().unwrap_or("absent");
    let mut h = format!(
        "<details open><summary>Robustness objective and tolerance corners</summary>{}{}",
        f.select(
            "robustness.mode",
            "Tolerance corners",
            mode,
            &options(&[
                ("worst_case", "Scored: worst case over the nominal board and every corner"),
                ("nominal", "Reported only: score the drawn board"),
                ("absent", "Not specified (drawn board; engine default corners reported)"),
            ])
        ),
        note(&a::objective_text(spec))
    );
    match spec["robustness"]["corners"].as_array() {
        Some(corners) => {
            for (i, c) in corners.iter().enumerate() {
                let _ = write!(
                    h,
                    "<fieldset class=\"property-fields\"><legend>Corner {} · {}</legend>{}{}{}{}{}</fieldset>",
                    i + 1,
                    escape(&a::corner_short(a::deltas(c).unwrap_or((0.0, 0.0, 0.0)))),
                    f.input(&format!("corner.{i}.label"), "Label (optional)", text(&c["label"]).to_string()),
                    f.input(&format!("corner.{i}.er_delta"), "εr step", n6(&c["er_delta"])),
                    f.input(&format!("corner.{i}.h_percent"), "Height change (%)", c["h_fraction"].as_f64().map(|v| edit::num6(100.0 * v)).unwrap_or_default()),
                    f.input(&format!("corner.{i}.etch_um"), "Etch bias (µm; > 0 under-etch: widths up, gaps down)", c["etch_mm"].as_f64().map(|v| edit::num6(1000.0 * v)).unwrap_or_default()),
                    item("remove-corner", &i.to_string(), "Remove corner", off)
                );
            }
        }
        None => h.push_str(&note("Engine default corners: εr ±0.05, height ±5 % and etch ±13 µm, one at a time (6 corners).")),
    }
    let _ = write!(
        h,
        "{}{}{}{}{}</details>",
        button("corners-single", "Use 6 single corners", off),
        button("corners-combined", "Use 14 combined corners", off),
        button("corners-default", "Engine default corners", off),
        button("add-corner", "Add corner", off),
        note("Corners move laminate permittivity, thickness and etch only; drawn lengths are held. A corner check is not a yield estimate.")
    );
    h
}

fn substrate_section(f: &Form, s: &Session) -> String {
    let spec = &s.work.draft.spec;
    let sub = &spec["substrate"];
    let substrates = s.substrates();
    let id = text(&sub["id"]);
    let mut choices: Vec<(String, String)> =
        substrates.iter().map(|x| (text(&x["id"]).to_string(), text(&x["label"]).to_string())).collect();
    choices.push(("custom".into(), "Custom laminate".into()));
    let committed = if substrates.iter().any(|x| x["id"] == id) { id } else { "custom" };
    let mut h = format!("<details open><summary>Substrate</summary>{}", f.select("substrate.id", "Board material", committed, &choices));
    for (key, label) in [
        ("er", "Relative permittivity εr"),
        ("h_mm", "Height h (mm)"),
        ("tan_d", "Loss tangent tan δ"),
        ("t_um", "Copper thickness (µm)"),
        ("sigma_s_per_m", "Copper conductivity (S/m)"),
    ] {
        h.push_str(&f.input(&format!("substrate.{key}"), label, n6(&sub[key])));
    }
    h.push_str(&note(&format!(
        "{} · εr {} · h {} mm · tan δ {} · copper {} µm. Editing a value makes the laminate custom.",
        id,
        n6(&sub["er"]),
        n6(&sub["h_mm"]),
        n6(&sub["tan_d"]),
        n6(&sub["t_um"])
    )));
    h.push_str("</details>");
    h
}

fn topology_section(f: &Form, off: bool) -> String {
    let spec = &f.s.work.draft.spec;
    let topo = &spec["topology"];
    let kind = edit::kind(spec);
    let per = edit::per_path(spec);
    let max = edit::max_resonators(kind);
    let mut h = format!(
        "<details open><summary>Topology</summary>{}",
        f.select(
            "topology.kind",
            "Structure",
            kind,
            &options(&[("parallel_paths", "Divider → parallel paths → combiner"), ("cascade", "In-line cascade (one path)")])
        )
    );
    if kind == "parallel_paths" {
        h.push_str(&f.input("topology.paths", "Paths (1–3)", n6(&topo["paths"])));
    }
    for (p, n) in per.iter().enumerate() {
        let label = if kind == "cascade" { format!("Resonators (1–{max})") } else { format!("Path {} resonators (1–{max})", p + 1) };
        h.push_str(&f.input(&format!("topology.res.{p}"), &label, n.to_string()));
    }
    if kind == "parallel_paths" {
        let dmode = topo["divider"]["mode"].as_str().unwrap_or("free");
        h.push_str(&f.select(
            "divider.mode",
            "Divider split",
            dmode,
            &options(&[("free", "Free (search chooses)"), ("equal", "Equal"), ("fixed", "Fixed shares")]),
        ));
        if dmode == "fixed" {
            for p in 0..per.len() {
                h.push_str(&f.input(&format!("divider.split.{p}"), &format!("Path {} share (%)", p + 1), n6(&topo["divider"]["split_percent"][p])));
            }
        }
        let pmode = topo["phase"]["mode"].as_str().unwrap_or("free");
        h.push_str(&f.select(
            "phase.mode",
            "Path phase",
            pmode,
            &options(&[("free", "Free (search chooses)"), ("zero", "No phase offset"), ("fixed", "Fixed phases")]),
        ));
        if pmode == "fixed" {
            for p in 0..per.len() {
                h.push_str(&f.input(&format!("phase.deg.{p}"), &format!("Path {} phase (°)", p + 1), n6(&topo["phase"]["deg"][p])));
            }
        }
        h.push_str(&f.input(
            "min_path_power_percent",
            "Path power floor at band centre (%; empty = none)",
            topo["min_path_power_fraction"].as_f64().map(|v| edit::num6(100.0 * v)).unwrap_or_default(),
        ));
        let resonators = edit::resonator_options(spec);
        let cross = topo["cross_couplings"].as_array().cloned().unwrap_or_default();
        let _ = write!(h, "<h3>Cross couplings ({})</h3>", cross.len());
        if cross.is_empty() {
            h.push_str(&note("No cross-coupling lines. Add one to let two paths exchange energy between chosen resonators."));
        }
        for (i, c) in cross.iter().enumerate() {
            let (ea, eb) = edit::ends(c);
            let _ = write!(
                h,
                "<fieldset class=\"property-fields\"><legend>Cross coupling {}</legend>{}{}{}</fieldset>",
                i + 1,
                f.select(&format!("cross.{i}.a"), "From", &edit::reference_value(ea), &resonators),
                f.select(&format!("cross.{i}.b"), "To", &edit::reference_value(eb), &resonators),
                item("remove-cross", &i.to_string(), "Remove cross coupling", off)
            );
        }
        h.push_str(&button("add-cross", "Add cross coupling", off || per.len() < 2 || edit::add_cross(spec).is_none()));
    }
    h.push_str("</details>");
    h
}

fn search_section(f: &Form, s: &Session) -> String {
    let q = &s.work.draft.search;
    let mut h = format!(
        "<details open><summary>Search budget (runtime job)</summary>{}{}{}{}{}",
        f.input("search.population", "Population (8–256)", n6(&q["population"])),
        f.input("search.generations", "Generations (1–2000)", n6(&q["generations"])),
        f.input("search.max_seconds", "Time budget (s, 1–600)", n6(&q["max_seconds"])),
        f.input("search.seed", "Seed", n6(&q["seed"])),
        f.check("search.include_controls", "Run negative controls with the same budget", q["include_controls"] == true)
    );
    if let Some(p) = s.preset_for(&s.work.draft.spec)
        && p["search"].is_object()
    {
        let ps = &p["search"];
        h.push_str(&note(&format!(
            "Preset budget: population {}, {} s per search{}.{}",
            ps["population"],
            n6(&ps["max_seconds"]),
            if ps["include_controls"] == true { ", plus the same for each control" } else { "" },
            p["evaluations_warning_below"]
                .as_u64()
                .map_or(String::new(), |n| format!(" A search that ends below {n} evaluations is flagged as short."))
        )));
    }
    h.push_str("</details>");
    h
}

fn spec_panel(s: &Session, blocked: bool) -> String {
    let off = blocked || s.editable().is_err();
    let structure_off = off || !s.pending.is_empty() || !s.design_pending.is_empty();
    let f = Form { s, off };
    let mut h = String::from("<aside class=\"project\" aria-label=\"Filter specification\">");
    h.push_str(&presets_section(s, structure_off));
    h.push_str(&models_section(s, off));
    h.push_str(&window_section(&f));
    h.push_str(&mask_section(&f, structure_off));
    h.push_str(&robustness_section(&f, structure_off));
    h.push_str(&substrate_section(&f, s));
    h.push_str(&topology_section(&f, structure_off));
    h.push_str(&search_section(&f, s));
    let _ = write!(
        h,
        "<div style=\"padding:8px 12px\">{}{}{}{}</div>",
        button("validate", "Validate pending", off || s.pending.is_empty()),
        button("apply", "Apply pending", off || s.pending.is_empty()),
        button("discard", "Discard pending", blocked || s.pending.is_empty()),
        note(&format!(
            "{} pending field(s). Fields wait until applied together; the engine's normalize_spec validates every commit. Structural edits need no pending fields.",
            s.pending.len()
        ))
    );
    h.push_str("</aside>");
    h
}

fn fidelity_badge(c: &Value) -> String {
    let model = text(&c["fidelity"]["model"]);
    let full = text(&c["fidelity"]["full_wave_validation"]);
    let model_text = if model == engine::MODEL_ID {
        "Quasi-static microstrip network solved from the drawn dimensions".to_string()
    } else {
        format!("Model {model} (not this engine's quasi-static network)")
    };
    let wave = if full == "not_run" {
        "full-wave validation not run".to_string()
    } else {
        format!("full-wave validation recorded as “{full}” by its producer; not verified here")
    };
    format!("<p class=\"property-note\" data-filter-fidelity=\"{}\"><strong>{}</strong> · {}</p>", escape(model), escape(&model_text), escape(&wave))
}

fn source_label(tag: &str) -> &'static str {
    match tag {
        "best" => "Best so far (runtime search)",
        "search" => "Search candidate (runtime)",
        "observed" => "Earlier polled best (display only)",
        "manual" => "Exact draft design (this page's engine)",
        "seed" => "Preset seed design (this page's engine)",
        _ => "Negative control (runtime)",
    }
}

fn controls_table(s: &Session) -> String {
    let Some(job) = s.bound_job() else {
        return String::new();
    };
    let best = &job["result"]["best"];
    let controls = s.controls();
    let mut h = String::from("<section class=\"field-results\" aria-label=\"Negative controls\"><h3>Same-budget controls</h3>");
    if !best.is_object() || controls.is_empty() {
        h.push_str(&note(if best.is_object() && s.run.as_ref().is_some_and(|r| r.search["include_controls"] == true) {
            "Controls run after the main search finishes."
        } else {
            "Enable negative controls and run a search to compare the branched design with an in-line cascade and an equal-split version without phase lines under the same objective and budget."
        }));
        h.push_str("</section>");
        return h;
    }
    let rows = a::control_rows(best, controls);
    let worst_case = rows[0].mode == "worst_case";
    let _ = write!(
        h,
        "<table><thead><tr><th>Design</th><th>{}</th><th>Nominal margin</th><th>{}</th><th>Worst corner</th><th>Worst stopband S21</th><th>Passband IL</th><th>Max passband loss</th></tr></thead><tbody>",
        if worst_case { format!("Verdict (nominal + {} corners)", rows[0].scored.saturating_sub(1)) } else { "Verdict (drawn board)".into() },
        if worst_case { "Worst-corner margin" } else { "Worst reported corner" }
    );
    for row in &rows {
        let _ = write!(
            h,
            "<tr><td>{}{}</td><td style=\"color:{}\">{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
            item("select", &row.id, &if row.design { format!("Branched: {}", row.label) } else { row.label.clone() }, false),
            if row.complete { "" } else { " · stopped early" },
            a::tone_color(row.tone),
            escape(row.verdict.trim_end_matches(&format!(" · nominal + {} corners", row.scored.saturating_sub(1))).trim_end_matches(" · drawn board only")),
            a::fmt(Some(row.nominal), 2, "dB"),
            a::fmt(row.worst, 2, "dB"),
            if row.worst.is_none() { "—".to_string() } else { escape(&row.worst_corner) },
            a::fmt(row.stopband, 1, "dB"),
            a::fmt(row.loss, 2, "dB"),
            row.dissipated.map_or("—".into(), |d| format!("{:.0}%", 100.0 * d))
        );
    }
    let completed = job["status"] == "completed"
        && job["result"]["status"] == "completed"
        && job["result"]["control_runs"].as_array().is_none_or(|r| r.iter().all(|x| x["status"] == "completed"));
    let _ = write!(
        h,
        "</tbody></table><p>{}</p>{}</section>",
        escape(&a::controls_sentence(&rows, completed)),
        note(if worst_case {
            "Verdicts cover the nominal board and every scored corner (εr ±0.05, height ±5 %, etch ±13 µm) with drawn lengths held. Passband IL and the other columns describe the nominal board; max passband loss is 1 − |S11|² − |S21|². A failed control failed under this optimizer and budget, not every design of that kind."
        } else {
            "Verdicts cover the drawn board only; corners are reported, not scored. A failed control failed under this optimizer and budget, not every design of that kind."
        })
    );
    h
}

fn interference(c: &Value, index: usize) -> String {
    let contributions = c["path_contributions"].as_array().cloned().unwrap_or_default();
    if contributions.is_empty() {
        return note("This candidate did not report per-path contributions.");
    }
    let f = a::floats(&c["frequencies_hz"]);
    let sum = a::phasor_sum(c, index);
    let mut magnitude: Vec<plots::Trace> = contributions
        .iter()
        .map(|item| plots::Trace {
            label: a::path_label(&item["path"]),
            color: a::path_color(&item["path"]),
            dashed: false,
            points: f.iter().zip(a::floats(&item["magnitude"])).map(|(x, y)| (x / 1e9, y)).collect(),
        })
        .collect();
    magnitude.push(plots::Trace {
        label: "|S21| total".into(),
        color: "#1c3430",
        dashed: true,
        points: f.iter().zip(a::floats(&c["s21_db"])).map(|(x, db)| (x / 1e9, 10f64.powf(db / 20.0))).collect(),
    });
    let phase: Vec<plots::Trace> = contributions
        .iter()
        .map(|item| plots::Trace {
            label: a::path_label(&item["path"]),
            color: a::path_color(&item["path"]),
            dashed: false,
            points: f.iter().zip(a::unwrap_degrees(&a::floats(&item["phase_deg"]))).map(|(x, y)| (x / 1e9, y)).collect(),
        })
        .collect();
    let at = sum.frequency_hz;
    let mut h = format!(
        "<section class=\"field-results\" aria-label=\"Path interference\"><h3>Steps 3 and 5 · Phase and recombination</h3><h4>Contribution magnitude at the combiner</h4>{}<h4>Contribution phase (unwrapped for display)</h4>{}<h4>Phasors add head-to-tail at {} GHz</h4>{}",
        plots::line_chart(&magnitude, "Frequency (GHz)", "|a| (linear)", None, Some((at / 1e9, format!("{} GHz", a::ghz(at, 3))))),
        plots::line_chart(&phase, "Frequency (GHz)", "Phase (deg)", None, None),
        a::ghz(at, 4),
        plots::phasor(&sum)
    );
    h.push_str("<table><thead><tr><th>Wave</th><th>|a|</th><th>Phase</th></tr></thead><tbody>");
    for p in &sum.phasors {
        let _ = write!(h, "<tr><td><span style=\"color:{}\">■</span> {}</td><td>{:.4}</td><td>{:.1}°</td></tr>", p.color, escape(&p.label), p.magnitude, p.phase_deg);
    }
    let (m, ph) = a::polar(sum.total);
    let _ = write!(h, "<tr><th>Sum</th><td>{m:.4}</td><td>{ph:.1}°</td></tr>");
    if let Some(point) = sum.s21 {
        let (m, ph) = a::polar(point);
        let _ = write!(h, "<tr><td>Returned S21</td><td>{m:.4}</td><td>{ph:.1}°</td></tr>");
    }
    h.push_str("</tbody></table>");
    if let Some(closure) = sum.closure {
        h.push_str(&note(&format!(
            "The contributions are the currents entering the combiner node; their sum differs from the returned S21 by {closure:.1e} (linear). Where the path arrows point in opposing directions they cancel; that is a transmission zero forming."
        )));
    }
    h.push_str("</section>");
    h
}

fn layout_view(c: &Value, keys: &plots::Binding) -> String {
    let geometry = &c["geometry"];
    let model = a::layout(geometry);
    let mut h = format!(
        "<section class=\"field-results\" aria-label=\"Layout\"><h3>Layout · copper from the solved dimensions</h3>{}<p class=\"property-note\">",
        plots::layout(geometry, &model, keys)
    );
    for role in &model.roles {
        let (fill, label) = a::role_style(role);
        let _ = write!(h, "<span style=\"color:{fill}\">■</span> {label} ({}) ", model.shapes.iter().filter(|s| s.role == *role).count());
    }
    let _ = write!(
        h,
        "</p>{}",
        note(&format!(
            "Board {} × {} mm · {} polygons on the {} layer · units {}. Hover a copper shape for its size.",
            a::fmt(geometry["board"]["width_mm"].as_f64(), 1, ""),
            a::fmt(geometry["board"]["height_mm"].as_f64(), 1, ""),
            model.shapes.len(),
            text(&geometry["polygons"][0]["layer"]),
            text(&geometry["units"])
        ))
    );
    if geometry["layout_feasible"] == false {
        h.push_str(&warning(&format!(
            "This arrangement does not fit the drawn rows (layout shortfall {} mm), so some copper overlaps or bends are drawn out of place. The search penalizes it; do not fabricate this layout.",
            a::fmt(geometry["layout_shortfall_mm"].as_f64(), 2, "")
        )));
    }
    h.push_str("</section>");
    h
}

fn design_editor(s: &Session, shown: Option<&super::Shown>, blocked: bool) -> String {
    let off = blocked || s.editable().is_err();
    let mut h = String::from("<section class=\"field-results\" aria-label=\"Physical design\"><h3>Physical design (draft)</h3>");
    if let Some(shown) = shown
        && shown.candidate["design"].is_object()
        && shown.tag != "observed"
    {
        let title = if shown.tag == "control" { "Open this control's spec and design as the draft" } else { "Adopt this candidate's design" };
        h.push_str(&item("adopt", text(&shown.candidate["id"]), title, off || !s.pending.is_empty() || !s.design_pending.is_empty()));
    }
    match &s.work.draft.design {
        None => h.push_str(&note("No explicit design: Evaluate seed design uses the engine's coupling-matrix seed. Adopt a candidate's design to edit its widths, gaps, lengths and phases.")),
        Some(design) => {
            h.push_str("<table><thead><tr><th>Parameter</th><th>Committed</th><th>Edit</th></tr></thead><tbody>");
            for (name, value) in design.as_object().into_iter().flatten() {
                let pending = s.design_pending.get(name);
                let _ = write!(
                    h,
                    "<tr><th>{}</th><td>{}</td><td><input id=\"filter-design-{}\" data-filter-input=\"design:{}\" value=\"{}\" style=\"width:100%{}\"{}></td></tr>",
                    escape(name),
                    escape(&n6(value)),
                    escape(name),
                    escape(name),
                    escape(pending.map_or(n6(value).as_str(), String::as_str)),
                    if pending.is_some() { ";background:#fff7d6" } else { "" },
                    disabled(off)
                );
            }
            let _ = write!(
                h,
                "</tbody></table>{}{}{}{}",
                button("evaluate-design", "Evaluate edited design", off || !s.pending.is_empty() || s.local_allowed().is_err()),
                button("discard-design", "Discard design edits", blocked || s.design_pending.is_empty()),
                button("clear-design", "Clear design", off || !s.pending.is_empty() || !s.design_pending.is_empty()),
                note("The engine checks every parameter against this topology's bounds; an accepted design is committed and its response recomputed. Lengths are drawn millimetres; phases are degrees at band centre.")
            );
        }
    }
    h.push_str("</section>");
    h
}

fn verification(s: &Session, c: &Value) -> String {
    let Some(v) = &s.verification else {
        return String::new();
    };
    if v["candidate"] != c["id"] || v["design"] != key(&c["design"]).as_str() {
        return String::new();
    }
    let identity = &v["runtime_fidelity"];
    let same_engine = identity["studio"] == engine::STUDIO_VERSION && identity["engine"] == engine::ENGINE_VERSION;
    note(&format!(
        "Re-solved here by {} / {}: {} · runtime margin {} vs local {}.{}",
        engine::STUDIO_VERSION,
        engine::ENGINE_VERSION,
        if v["same_grid"] == true {
            format!("max |ΔS21| {:.2e} dB, max |ΔS11| {:.2e} dB on the same grid", v["max_s21_db"].as_f64().unwrap_or(f64::NAN), v["max_s11_db"].as_f64().unwrap_or(f64::NAN))
        } else {
            "the frequency grid differs from the runtime record".into()
        },
        a::fmt(v["margin_runtime"].as_f64(), 4, "dB"),
        a::fmt(v["margin_local"].as_f64(), 4, "dB"),
        if same_engine { "" } else { " The runtime record names a different engine version." }
    ))
}

fn scalar(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "—".into(),
        other => other.to_string(),
    }
}
/// One explicit report with the exact inputs it is bound to.
fn report_view(r: &super::Report) -> String {
    let title = match r.kind.as_str() {
        "ablation" => "Cross-coupling ablation",
        "conditions" => "Loss and condition diagnostics",
        "monte_carlo" => "Tolerance Monte Carlo",
        _ => "CAD readback",
    };
    let mut h = format!(
        "<div class=\"readiness\" data-filter-report=\"{}\" data-filter-report-candidate=\"{}\" data-filter-report-spec=\"{}\" data-filter-report-design=\"{}\"><h4>{title}</h4>{}",
        escape(&r.kind),
        escape(r.candidate.as_deref().unwrap_or("")),
        escape(&r.spec),
        escape(&r.design),
        note(&format!(
            "Computed by this page's engine for {} · spec {} · {} {} · parameters {}.",
            r.candidate.as_deref().map_or("pasted CAD text".to_string(), |c| format!("candidate {c}")),
            r.spec,
            if r.kind == "readback" { "text" } else { "design" },
            r.design,
            r.params
        ))
    );
    if let Some(o) = r.value.as_object() {
        h.push_str("<dl style=\"display:grid;grid-template-columns:200px 1fr;gap:6px\">");
        for (k, v) in o.iter().filter(|(_, v)| !v.is_object() && !v.is_array()) {
            let _ = write!(h, "<dt>{}</dt><dd>{}</dd>", escape(k), escape(&scalar(v)));
        }
        h.push_str("</dl>");
    }
    let _ = write!(h, "<details><summary>Complete report</summary><pre>{}</pre></details></div>", escape(&pretty(&r.value)));
    h
}
fn reports(s: &Session, shown: &super::Shown, blocked: bool) -> String {
    let off = blocked || s.local_allowed().is_err();
    let input = |k: &str, label: &str, placeholder: String| {
        format!(
            "<label>{label}<input id=\"filter-report-{k}\" data-filter-input=\"report:{k}\" value=\"{}\" placeholder=\"{}\" style=\"width:100%\"{}></label>",
            escape(s.report_inputs.get(k).map_or("", String::as_str)),
            escape(&placeholder),
            disabled(blocked)
        )
    };
    let crossed = shown.spec["topology"]["cross_couplings"].as_array().is_some_and(|c| !c.is_empty());
    let mut h = format!(
        "<section class=\"field-results\" aria-label=\"Report-only analyses\"><h3>Report-only analyses of this exact design</h3>{}{}{}{}{}{}{}{}{}",
        note("Each report re-solves the shown candidate's drawn design with this page's engine when you ask; none is part of a search objective, and any committed draft change clears it."),
        button("report-ablation", "Cross-coupling ablation", off || !crossed),
        input("loss.conductor", "Conductor-loss factors K (comma list)", engine::LOSS_CONDUCTOR_FACTORS.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ")),
        input("loss.tan_d", "Dielectric-loss factor", engine::LOSS_TAN_D_FACTOR.to_string()),
        button("report-conditions", "Loss and condition diagnostics", off),
        input("mc.samples", &format!("Monte Carlo boards (1–{})", engine::MONTE_CARLO_SAMPLES), engine::MONTE_CARLO_SAMPLES.to_string()),
        input("mc.length_errors", "Length errors (mm, comma list or none)", engine::MONTE_CARLO_LENGTH_ERRORS_MM.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ")),
        input("mc.seed", "Monte Carlo seed", engine::MONTE_CARLO_SEED.to_string()),
        button("report-monte-carlo", "Bounded tolerance Monte Carlo", off)
    );
    if !crossed {
        h.push_str(&note("Cross-coupling ablation needs drawn cross couplings in this candidate's specification."));
    }
    match (s.bound_report(), &s.report) {
        (Some(r), _) if r.kind != "readback" => h.push_str(&report_view(r)),
        (_, Some(r)) if r.kind != "readback" => h.push_str(&note(&format!(
            "The last {} report belongs to candidate {} with another design or specification; it is hidden.",
            r.kind,
            r.candidate.as_deref().unwrap_or("")
        ))),
        _ => {}
    }
    h.push_str("</section>");
    h
}

/// Center views of the displayed candidate; re-rendered alone while following a search.
pub fn views(s: &Session, blocked: bool) -> String {
    let mut h = String::from("<div id=\"filter-views\">");
    let spec = &s.work.draft.spec;
    if let Some(run) = &s.run
        && s.job.is_some()
        && s.bound_job().is_none()
    {
        h.push_str(&warning(&format!(
            "The draft differs from the specification of run {}. Its results are hidden because they belong to that specification.",
            run.job_id
        )));
        h.push_str(&button("restore-run-spec", "Restore that specification", blocked || s.editable().is_err()));
    }
    if s.local.is_some() && s.bound_local().is_none() {
        h.push_str(&note("A local evaluation belongs to an earlier specification and is hidden."));
        h.push_str(&button("restore-local-spec", "Restore the evaluated specification", blocked || s.editable().is_err()));
    }
    let Some(shown) = s.shown() else {
        h.push_str(&note("No evaluated design for this specification. Evaluate the seed or the draft design with this page's engine, or open a runtime run. Nothing is computed automatically."));
        h.push_str(&design_editor(s, None, blocked));
        h.push_str("</div>");
        return h;
    };
    let c = shown.candidate;
    let (tone, verdict) = a::verdict(c);
    let index = s.inspected(c);
    let keys = (text(&c["id"]).to_string(), key(shown.spec), key(&c["design"]));
    let binding = plots::Binding { candidate: &keys.0, spec: &keys.1, design: &keys.2 };
    let delay = s.view.quantity == "delay";
    let _ = write!(
        h,
        "<section class=\"field-results\" aria-label=\"Response\"><h3>Step 6 · S-parameters against the mask · {}</h3><p>{} · <span style=\"color:{}\">{}</span></p>{}<nav class=\"pane-tabs\" aria-label=\"Response quantity\">{}{}</nav>{}{}",
        escape(text(&c["label"])),
        escape(source_label(shown.tag)),
        a::tone_color(tone),
        escape(&verdict),
        fidelity_badge(c),
        pressed("quantity", "s", "S-parameters", !delay, false),
        pressed("quantity", "delay", "Group delay", delay, false),
        plots::response(c, &shown.spec["mask"], Some(index), delay, &binding),
        verification(s, c)
    );
    if !matches!(shown.tag, "manual" | "seed") {
        h.push_str(&button("verify", "Re-solve this design with this page's engine", blocked || s.local_allowed().is_err()));
    }
    h.push_str("</section>");
    h.push_str(&controls_table(s));
    h.push_str(&interference(c, index));
    h.push_str(&layout_view(c, &binding));
    h.push_str(&reports(s, &shown, blocked));
    h.push_str(&design_editor(s, Some(&shown), blocked));
    let _ = spec;
    h.push_str("</div>");
    h
}

fn center(s: &Session, blocked: bool) -> String {
    let spec = &s.work.draft.spec;
    let shown = s.shown();
    let flow_spec = shown.as_ref().map_or(spec, |x| x.spec);
    let flow = a::flow_model(flow_spec, shown.as_ref().map(|x| x.candidate));
    let step = s.view.step.as_deref();
    let mut h = format!(
        "<section class=\"center\" aria-label=\"Design views\"><section class=\"field-results\"><h3>Split → shift → recombine</h3><p>{}</p><nav class=\"pane-tabs\" aria-label=\"Design flow stages\">",
        escape(&a::studio_lead(spec))
    );
    for (i, (id, label)) in a::STEPS.iter().enumerate() {
        h.push_str(&pressed("step", id, &format!("{} {label}", i + 1), step == Some(*id), false));
    }
    let _ = write!(
        h,
        "</nav>{}{}",
        note(&step.map_or_else(|| "Select a stage to see what it does. Values come from the selected candidate.".to_string(), |id| a::step_detail(&flow, id))),
        plots::flow(&flow, step)
    );
    if !flow.evaluated {
        h.push_str(&note("Topology only: no design has been evaluated for this specification, so split, phase and line values are blank."));
    }
    if let Some(p) = s.preset_for(spec)
        && p["story"].is_string()
    {
        h.push_str(&format!("<p>{}</p>", escape(text(&p["story"]))));
        if p["evidence"].is_string() {
            h.push_str(&note(&format!(
                "Numbers from the retained runs in {}. The controls failed under this optimizer and budget, not every possible in-line or equal-split design; a run on this host can give different numbers.",
                text(&p["evidence"])
            )));
        }
    }
    h.push_str("</section>");
    if let Some(shown) = &shown {
        let f = a::floats(&shown.candidate["frequencies_hz"]);
        let index = s.inspected(shown.candidate);
        let _ = write!(
            h,
            "<section class=\"field-results\"><label for=\"filter-inspect\">Inspect frequency (marker and phasors) <output id=\"filter-inspect-label\">{} GHz</output></label><input type=\"range\" id=\"filter-inspect\" data-filter-input=\"phasor\" min=\"0\" max=\"{}\" step=\"1\" value=\"{index}\" style=\"width:100%\"{}></section>",
            a::ghz(f.get(index).copied().unwrap_or(f64::NAN), 4),
            f.len().saturating_sub(1),
            disabled(blocked)
        );
    }
    h.push_str(&views(s, blocked));
    h.push_str("</section>");
    h
}

/// Request and run ownership, with the runtime's last reported status.
pub fn job(s: &Session, blocked: bool, connected: bool) -> String {
    let mut h = String::from("<div id=\"filter-job\">");
    if let Some(p) = &s.request {
        let _ = write!(
            h,
            "<section class=\"readiness\"><h3>Saved request awaiting exact reconciliation</h3><p>Request {} · namespace {}. The exact input is durable; nothing is resubmitted automatically.</p>{}{}{}<details><summary>Exact saved input</summary><pre>{}</pre></details></section>",
            escape(text(&p.body["client_request_id"])),
            escape(&p.owner.namespace),
            button("recover", "Find saved request", blocked || !connected),
            button("retry", "Explicitly retry exact request", blocked || !connected),
            button("release-request", "Release without reconciling", blocked),
            escape(&pretty(&p.body))
        );
    }
    if let Some(run) = &s.run {
        let job = s.job.as_ref().filter(|j| j["job_id"] == run.job_id.as_str());
        let _ = write!(
            h,
            "<section class=\"readiness\" data-filter-job=\"{}\" data-filter-status=\"{}\"><h3>Run {}</h3><p>Status {} · {}{}</p>",
            escape(&run.job_id),
            escape(&run.status),
            escape(&run.job_id),
            escape(&run.status),
            if job.is_some() { "read from the runtime in this tab" } else { "last saved status; refresh to read the runtime" },
            job.and_then(|j| j["created_at"].as_f64()).map_or(String::new(), |t| format!(" · started {}", a::utc(t)))
        );
        if let Some(j) = job {
            if let Some(e) = j["error"].as_str() {
                h.push_str(&warning(e));
            }
            if let Some(e) = j["persistence_error"].as_str() {
                h.push_str(&warning(&format!("This run could not be saved: {e}. Export the candidate before closing this page.")));
            }
        }
        let _ = write!(
            h,
            "{}{}{}{}</section>",
            button("refresh", "Refresh run", blocked || !connected),
            button("stop", "Stop search", blocked || !connected || !s.running()),
            button("follow", if s.follow { "Stop following" } else { "Follow progress" }, blocked || !connected || !s.running()),
            button("release-run", "Release run", blocked || s.running() && connected)
        );
    }
    h.push_str("</div>");
    h
}

/// Original `ProgressPanel`: counters and fitness reported by the runtime only.
pub fn progress(s: &Session) -> String {
    let mut h = String::from("<section id=\"filter-progress\" class=\"field-results\" aria-label=\"Search progress\"><h3>Closed loop · progress</h3>");
    let Some(job) = s.bound_job() else {
        h.push_str(&note("Run a search to see progress. Nothing runs until you press Start search."));
        h.push_str("</section>");
        return h;
    };
    let (progress, result) = (&job["progress"], &job["result"]);
    let in_controls = progress["phase"] == "controls";
    let num = a::finite;
    let evaluations = if in_controls { num(&progress["job_evaluations"]) } else { num(&progress["evaluations"]) }
        .or_else(|| num(&result["job_evaluations"]).or_else(|| num(&result["evaluations"])));
    let elapsed = num(&result["elapsed_s"]).or_else(|| num(&progress["job_elapsed_s"])).or_else(|| if in_controls { None } else { num(&progress["elapsed_s"]) });
    let best = if in_controls { num(&job["best"]["fitness"]) } else { num(&progress["best_fitness"]) }.or_else(|| num(&result["best"]["fitness"]));
    let stage = match a::text(&progress["phase"]) {
        "search" => "Population search".to_string(),
        "polish" => "Local polish".to_string(),
        "controls" => format!(
            "Negative controls{}",
            match (num(&progress["control_index"]), num(&progress["control_count"])) {
                (Some(i), Some(n)) => format!(" {} of {}", i + 1.0, n),
                _ => String::new(),
            }
        ),
        _ => "—".to_string(),
    };
    let _ = write!(
        h,
        "<p data-filter-progress-status=\"{}\"><strong>{}</strong></p><dl style=\"display:grid;grid-template-columns:150px 1fr;gap:6px\"><dt>{}</dt><dd>{} / {}</dd><dt>{}</dt><dd>{}</dd><dt>Elapsed</dt><dd>{}</dd><dt>Best fitness</dt><dd>{}</dd><dt>{}</dt><dd>{}</dd><dt>Stage</dt><dd>{}</dd></dl>",
        escape(text(&job["status"])),
        match text(&job["status"]) {
            "running" => "Running",
            "completed" => "Completed",
            "stopped" => "Stopped",
            _ => "Failed",
        },
        if in_controls { "Control generation" } else { "Generation" },
        a::fmt(num(&progress["generation"]), 0, ""),
        a::fmt(num(&progress["generations"]), 0, ""),
        if in_controls { "Job evaluations" } else { "Evaluations" },
        a::fmt(evaluations, 0, ""),
        a::seconds(elapsed),
        a::fmt(best, 3, ""),
        if in_controls { "Control feasible" } else if progress["grid"] == "coarse" { "Feasible (coarse grid)" } else { "Feasible" },
        num(&progress["feasible_fraction"]).map_or("—".into(), |v| format!("{:.0}%", 100.0 * v)),
        escape(&stage)
    );
    if result.is_object() {
        let conditions = num(&result["objective"]["conditions_per_evaluation"]);
        h.push_str(&note(&format!(
            "Headline search: {} evaluations{}.",
            a::fmt(num(&result["evaluations"]), 0, ""),
            match conditions {
                Some(n) if n > 1.0 => format!(", each solving the nominal board and {} tolerance corners", n - 1.0),
                _ => String::new(),
            }
        )));
        let warn = s.run.as_ref().and_then(|r| s.preset_for(&r.spec)).and_then(|p| p["evaluations_warning_below"].as_f64());
        if let (Some(limit), Some(done)) = (warn, num(&result["evaluations"]))
            && result["status"] == "completed"
            && done < limit
        {
            h.push_str(&warning(&format!(
                "This search finished after {done} evaluations, fewer than the {limit} this preset expects. A short search can miss the mask or end with little margin; on a slower or busy host, rerun with a longer time budget before reading the result."
            )));
        }
    }
    let history = result["history"].as_array().cloned().unwrap_or_default();
    let traces = if history.len() > 1 {
        vec![
            plots::Trace {
                label: "Best fitness".into(),
                color: "#187465",
                dashed: false,
                points: history.iter().map(|r| (r["generation"].as_f64().unwrap_or(f64::NAN), r["best_fitness"].as_f64().unwrap_or(f64::NAN))).collect(),
            },
            plots::Trace {
                label: "Population mean".into(),
                color: "#b0643a",
                dashed: true,
                points: history.iter().map(|r| (r["generation"].as_f64().unwrap_or(f64::NAN), r["mean_fitness"].as_f64().unwrap_or(f64::NAN))).collect(),
            },
        ]
    } else if s.samples.len() > 1 {
        vec![plots::Trace {
            label: "Best fitness (polled)".into(),
            color: "#187465",
            dashed: false,
            points: s.samples.iter().map(|p| (p.generation, p.best)).collect(),
        }]
    } else {
        Vec::new()
    };
    if traces.is_empty() {
        h.push_str(&note("The fitness history appears after two reported generations. Fitness 0 means the mask is met."));
    } else {
        h.push_str(&plots::line_chart(&traces, "Generation", "Fitness", Some(0.0), None));
    }
    if let Some(last) = history.iter().rfind(|r| r["grid"] == "coarse") {
        h.push_str(&note(&format!(
            "History rows up to generation {} were scored on the coarse grid (every other frequency point plus band edges); the population is re-scored on the full grid after that, so the curve can step there.",
            last["generation"]
        )));
    }
    h.push_str("</section>");
    h
}

/// Original `CandidateList`.
pub fn candidates(s: &Session, blocked: bool) -> String {
    let mut h = String::from("<section id=\"filter-candidates\" class=\"field-results\" aria-label=\"Candidates\"><h3>Candidates</h3>");
    let listed = s.listed();
    if listed.is_empty() {
        h.push_str(&note("Evaluate a design or run a search to see candidates."));
    }
    let shown_id = s.shown().map(|x| text(&x.candidate["id"]).to_string());
    for (tag, c) in &listed {
        let id = text(&c["id"]);
        let (tone, verdict) = a::verdict(c);
        let r = a::summary(c);
        let corner_word = if r.mode == "worst_case" { "worst corner" } else { "worst reported corner" };
        let margins = format!(
            "nominal {} · {}",
            if r.nominal.is_finite() { a::signed_db(r.nominal, 2) } else { "—".into() },
            if r.corner_count > 0 || r.mode == "worst_case" {
                format!(
                    "{corner_word} {}{}",
                    if r.worst.is_finite() { a::signed_db(r.worst, 2) } else { "—".into() },
                    if r.worst_corner == "nominal" { String::new() } else { format!(" ({})", r.worst_corner) }
                )
            } else {
                "no corners reported".into()
            }
        );
        let _ = write!(
            h,
            "<button data-action=\"filter-select\" data-id=\"{}\" aria-pressed=\"{}\"{} style=\"display:block;width:100%;text-align:left;margin:4px 0\"><strong>{}</strong> {}<br><span style=\"color:{}\">{}</span><br><small>{}</small></button>",
            escape(id),
            shown_id.as_deref() == Some(id),
            disabled(blocked),
            escape(source_label(tag)),
            escape(text(&c["label"])),
            a::tone_color(tone),
            escape(&verdict),
            escape(&margins)
        );
    }
    if listed.iter().any(|(tag, _)| *tag == "best") {
        h.push_str(&pressed("follow-best", "best", "Follow best so far", s.view.follow_best, blocked));
    }
    h.push_str("</section>");
    h
}

fn runtime_status(s: &Session) -> String {
    match &s.caps {
        None => note("Runtime not checked. Searches run only as jobs of the paired runtime; this page never starts one by itself."),
        Some(c) if c["available"] != true => warning(&format!("Runtime Filter Studio unavailable: {}", if c["reason"].is_string() { text(&c["reason"]) } else { "no reason given" })),
        Some(c) => note(&format!(
            "Runtime namespace {} · search {} · model {}{} · no full-wave solver.",
            text(&c["namespace_id"]),
            if c["search"]["available"] == true { "available".to_string() } else { format!("unavailable ({})", text(&c["search"]["reason"])) },
            text(&c["engine"]["model"]),
            match (c["engine"]["studio"].as_str(), c["engine"]["engine"].as_str()) {
                (Some(studio), Some(version)) if studio != engine::STUDIO_VERSION || version != engine::ENGINE_VERSION => {
                    format!(" (engine {studio} / {version} differs from this page's)")
                }
                _ => String::new(),
            }
        )),
    }
}

fn saved_runs(s: &Session, blocked: bool, connected: bool) -> String {
    let mut h = String::from("<h3>Saved runs</h3><label>Run<select id=\"filter-run\" data-filter-input=\"run\" style=\"width:100%\">");
    let _ = write!(h, "<option value=\"\">Choose a saved run</option>");
    let mut listed = false;
    for r in &s.runs {
        let id = text(&r["job_id"]);
        listed |= id == s.run_choice;
        let _ = write!(
            h,
            "<option value=\"{}\"{}>{} · {} · {} · {}</option>",
            escape(id),
            if id == s.run_choice { " selected" } else { "" },
            escape(&a::utc(r["created_at"].as_f64().unwrap_or(f64::NAN))),
            escape(text(&r["status"])),
            escape(if r["best"]["label"].is_string() { text(&r["best"]["label"]) } else { "No candidate yet" }),
            escape(id)
        );
    }
    if !listed && !s.run_choice.is_empty() {
        let _ = write!(h, "<option value=\"{0}\" selected>{0}</option>", escape(&s.run_choice));
    }
    let _ = write!(
        h,
        "</select></label>{}{}{}",
        button("open-run", "Open saved run", blocked || !connected || s.run_choice.is_empty() || s.locked()),
        button("runs", "Refresh runs", blocked || !connected),
        note(&format!(
            "Opening a run restores its specification, budget, candidates, controls and exports without starting a search. Runs belong to this runtime connection.{}",
            if s.runs_more { " More runs exist than the 50 listed." } else { "" }
        ))
    );
    h
}

fn export_panel(s: &Session, blocked: bool, connected: bool) -> String {
    let mut h = String::from("<h3>Hand-off · export</h3>");
    let Some(shown) = s.shown() else {
        h.push_str(&note("Exports are available for an evaluated or searched candidate."));
        return h;
    };
    let local = matches!(shown.tag, "manual" | "seed");
    for (format, label) in [("s2p", "Touchstone .s2p"), ("yaml", "Candidate YAML"), ("svg", "Layout SVG"), ("dxf", "Layout DXF")] {
        let off = blocked || if shown.exportable { !connected } else { !local };
        h.push_str(&item("export", format, label, off));
    }
    h.push_str(&button("export-csv", "Response CSV (all samples)", blocked));
    h.push_str(&note(&if shown.exportable {
        format!(
            "Exports {} from run {} through its runtime owner.",
            text(&shown.candidate["id"]),
            s.run.as_ref().map_or("", |r| r.job_id.as_str())
        )
    } else if local {
        "This page's engine writes the export: Touchstone re-solved from the exact design, YAML record, and SVG/DXF of its drawn geometry.".to_string()
    } else {
        "This earlier polled best is display-only; the runtime no longer holds it for export.".to_string()
    }));
    h
}

fn fidelity_box(s: &Session) -> String {
    let mut h = String::from("<h3>Claim limits · what this result is</h3>");
    let Some(shown) = s.shown() else {
        h.push_str(&note("No evaluated design yet."));
        return h;
    };
    let c = shown.candidate;
    let r = a::summary(c);
    let m = &c["metrics"];
    let _ = write!(
        h,
        "<p><strong>{}</strong></p><dl style=\"display:grid;grid-template-columns:150px 1fr;gap:6px\"><dt>Nominal margin</dt><dd>{}</dd><dt>{}</dt><dd>{}</dd><dt>Worst condition</dt><dd>{}</dd><dt>Model</dt><dd>{}</dd><dt>Full-wave validation</dt><dd style=\"color:#8b3c28\">{}</dd></dl>",
        escape(&if r.mode == "worst_case" {
            format!("Scored worst case: nominal board and {} substrate/etch corners", r.scored.saturating_sub(1))
        } else {
            format!("Scored on the drawn board only; {} corners reported, not scored", r.corner_count)
        }),
        a::fmt(Some(r.nominal), 2, "dB"),
        if r.mode == "worst_case" { "Worst-corner margin" } else { "Worst reported corner" },
        if r.corner_count > 0 || r.mode == "worst_case" { a::fmt(Some(r.worst), 2, "dB") } else { "—".into() },
        escape(&r.worst_corner),
        if text(&c["fidelity"]["model"]) == engine::MODEL_ID { "Quasi-static microstrip network solved from the drawn dimensions".to_string() } else { escape(text(&c["fidelity"]["model"])) },
        if c["fidelity"]["full_wave_validation"] == "not_run" { "Not run yet".to_string() } else { escape(text(&c["fidelity"]["full_wave_validation"])) }
    );
    h.push_str(&note("Treat the response as a design-stage estimate. Confirm with a full-wave simulation and a fabricated board before relying on the mask margin."));
    h.push_str("<details><summary>Loss, cancellation, corners and full claim limits</summary>");
    if let Some(scope) = c["fidelity"]["verdict_scope"].as_str() {
        h.push_str(&note(&format!("{scope}.")));
    }
    let mut facts = Vec::new();
    if let Some(d) = a::finite(&m["passband_max_dissipated_fraction"]) {
        facts.push(format!(
            "Passband power dissipated up to {:.0}%{}",
            100.0 * d,
            a::finite(&m["center_dissipated_fraction"]).map_or(String::new(), |x| format!(" ({:.0}% at band centre)", 100.0 * x))
        ));
    }
    if let Some(o) = a::finite(&m["stopband_strongest_path_over_limit_db"]) {
        facts.push(format!(
            "Stopband reliance on cancellation: strongest single path {:.1} dB {} the stopband limit at worst{}",
            o.abs(),
            if o >= 0.0 { "above" } else { "below" },
            a::finite(&m["stopband_cancellation_depth_db"]).map_or(String::new(), |x| format!("; cancellation up to {x:.1} dB at a notch"))
        ));
    }
    let split = a::floats(&c["divider"]["split_percent"]);
    let nominal_split = a::floats(&c["divider"]["nominal_split_percent_from_impedance"]);
    if split.len() > 1 && !nominal_split.is_empty() {
        facts.push(format!(
            "Divider share solved {} at band centre; impedance ratio alone {}",
            split.iter().map(|v| format!("{v:.1}%")).collect::<Vec<_>>().join(", "),
            nominal_split.iter().map(|v| format!("{v:.1}%")).collect::<Vec<_>>().join(", ")
        ));
    }
    if let Some(share) = a::finite(&m["passband_min_path_power_share"]) {
        facts.push(format!(
            "Weakest path anywhere in the passband {:.1}%{}{}",
            100.0 * share,
            a::finite(&m["passband_min_path_power_path"]).map_or(String::new(), |p| format!(" (path {}", p + 1.0)),
            match (a::finite(&m["passband_min_path_power_path"]), a::finite(&m["passband_min_path_power_share_hz"])) {
                (Some(_), Some(hz)) => format!(" at {} GHz)", a::ghz(hz, 4)),
                (Some(_), None) => ")".into(),
                _ => String::new(),
            }
        ));
    }
    for fact in facts {
        h.push_str(&note(&fact));
    }
    if let Some(corners) = c["robustness"]["corners"].as_array() {
        let _ = write!(h, "<h4>Tolerance corners{}</h4><ul>", if c["robustness"]["in_objective"] == true { " (scored)" } else { " (reported, not scored)" });
        for corner in corners {
            let short = a::corner_short(a::deltas(corner).unwrap_or((0.0, 0.0, 0.0)));
            let worst = corner["corner"] == c["robustness"]["worst_corner"];
            let _ = write!(
                h,
                "<li title=\"{}\"><span style=\"color:{}\">{}</span> {}{}</li>",
                escape(text(&corner["corner"])),
                if corner["meets_mask"] == true { "#187465" } else { "#b0362a" },
                a::finite(&corner["mask_margin_db"]).map_or("outside model".to_string(), |v| a::signed_db(v, 2)),
                escape(if short == "nominal" { text(&corner["corner"]) } else { &short }),
                if worst { " · worst" } else { "" }
            );
        }
        h.push_str("</ul>");
    }
    let preset = s.preset_for(shown.spec);
    let preset_claims = preset.and_then(|p| p["claim_limits"].as_array()).filter(|c| !c.is_empty());
    let claims = preset_claims.or_else(|| c["fidelity"]["claim_limits"].as_array());
    if let Some(claims) = claims {
        h.push_str("<h4>Claim limits</h4><ul>");
        for claim in claims {
            let _ = write!(h, "<li>{}</li>", escape(text(claim)));
        }
        h.push_str("</ul>");
        if let Some(evidence) = preset_claims.and(preset).and_then(|p| p["evidence"].as_str()) {
            h.push_str(&note(&format!("The numbers above are measured in the retained runs at {evidence}.")));
        }
    }
    if let Some(neglected) = c["fidelity"]["neglected"].as_array().filter(|n| !n.is_empty()) {
        h.push_str("<h4>Not modelled</h4><ul>");
        for item in neglected {
            let _ = write!(h, "<li>{}</li>", escape(text(item)));
        }
        h.push_str("</ul>");
    }
    h.push_str("</details>");
    h
}

fn run_panel(s: &Session, document: &str, blocked: bool, connected: bool, recovery: bool) -> String {
    let problems = s.start_problems();
    let mut h = format!(
        "<aside class=\"properties\" aria-label=\"Search run\"><h2>Runtime search</h2>{}{}{}",
        runtime_status(s),
        button("check", "Check runtime", blocked),
        button("start", "Start search", blocked || !connected || !problems.is_empty())
    );
    if !problems.is_empty() {
        h.push_str("<ul class=\"property-note\" role=\"status\">");
        for p in &problems {
            let _ = write!(h, "<li>{}</li>", escape(p));
        }
        h.push_str("</ul>");
    }
    h.push_str(&job(s, blocked, connected));
    h.push_str(&progress(s));
    h.push_str(&saved_runs(s, blocked, connected));
    h.push_str(&candidates(s, blocked));
    h.push_str(&export_panel(s, blocked, connected));
    h.push_str(&fidelity_box(s));
    let local_off = blocked || s.local_allowed().is_err();
    let readback = match s.report.as_ref().filter(|r| r.kind == "readback") {
        Some(r) => format!(
            "{}{}{}",
            report_view(r),
            if super::fingerprint(document) == r.design {
                String::new()
            } else {
                note("The pasted text changed after this readback; the report keeps the text it read.")
            },
            button(
                "adopt-readback",
                "Use the read-back design and spec as the draft",
                blocked || s.editable().is_err() || !s.pending.is_empty() || !s.design_pending.is_empty()
            )
        ),
        None => String::new(),
    };
    let _ = write!(
        h,
        "<details class=\"document\"><summary>Workspace document · paste to import, export to copy, CAD readback</summary><p>Paste a workspace document, an exported candidate YAML, a specification or a {{spec, design, search}} request, then Open. Paste exported YAML or DXF copper to read its design back from the polygons alone (DXF uses the draft specification). No file picker is used; recorded responses are never imported.</p><textarea id=\"filter-document\" data-filter-input=\"document\" aria-label=\"Filter Studio document\">{}</textarea><div>{}{}{}{}{}</div>{}</details></aside>",
        escape(document),
        button("export-work", "Export workspace", blocked),
        button("import", "Open pasted document", (blocked && !recovery) || (!recovery && s.editable().is_err())),
        button("readback-yaml", "Read back pasted YAML copper", local_off),
        button("readback-dxf", "Read back pasted DXF copper", local_off),
        button("copy-retained", "Export retained saved bytes", !recovery),
        readback
    );
    h
}

/// Regions refreshed alone while a followed search reports progress.
pub fn regions(s: &Session, blocked: bool, connected: bool) -> [(&'static str, String); 4] {
    [
        ("filter-views", views(s, blocked)),
        ("filter-job", job(s, blocked, connected)),
        ("filter-progress", progress(s)),
        ("filter-candidates", candidates(s, blocked)),
    ]
}

/// The complete Filter Studio page. `blocked` covers storage loading, refusal and any
/// pending request; `recovery` admits only retained-byte export and document import.
pub fn render(s: &Session, document: &str, message: &str, error: bool, blocked: bool, connected: bool, recovery: bool) -> String {
    let edit_off = blocked || s.editable().is_err();
    let shown_id = s.shown().map(|x| text(&x.candidate["id"]).to_string()).unwrap_or_default();
    let local_off = blocked || s.local_allowed().is_err() || !s.pending.is_empty();
    let mut h = format!(
        "<header class=\"titlebar\"><div class=\"brand\">MetaHz <span>Filter Studio</span><small>Split → shift → recombine · quasi-static circuit model, not a full-wave solve · draft revision {}</small></div></header><div class=\"notice{}\" role=\"status\">{}</div>",
        s.work.revision,
        if error { " error" } else { "" },
        escape(message)
    );
    let _ = write!(
        h,
        "<div class=\"ribbon\"><div><label>This page's engine</label>{}{}</div><div><label>Draft</label>{}{}{}</div><div><label>Runtime search</label>{}{}{}</div></div>",
        button("evaluate-seed", "Evaluate seed design", local_off),
        button("evaluate-design", "Evaluate edited design", local_off || edit_off || s.work.draft.design.is_none()),
        button("validate", "Validate pending", edit_off || s.pending.is_empty()),
        button("apply", "Apply pending", edit_off || s.pending.is_empty()),
        button("save", "Save now", blocked),
        button("check", "Check runtime", blocked),
        button("stop", "Stop search", blocked || !connected || !s.running()),
        button("refresh", "Refresh run", blocked || !connected || s.run.is_none())
    );
    let _ = write!(
        h,
        "<main class=\"workbench\" data-filter-revision=\"{}\" data-filter-spec=\"{}\" data-filter-shown=\"{}\" data-filter-run=\"{}\" data-filter-locked=\"{}\">{}{}{}</main>",
        s.work.revision,
        key(&s.work.draft.spec),
        escape(&shown_id),
        escape(s.run.as_ref().map_or("", |r| r.job_id.as_str())),
        s.locked(),
        spec_panel(s, blocked),
        center(s, blocked),
        run_panel(s, document, blocked, connected, recovery)
    );
    h
}
