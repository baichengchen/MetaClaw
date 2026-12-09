//! Saved analytical array inputs/results. No beam calculation runs in this UI.
use super::{Work, rows, text};
use crate::model::{Result, same_data};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct State {
    #[serde(default)]
    pub draft: crate::metasurface::Draft,
    pub pending: Option<Pending>,
    pub records: Vec<Record>,
    pub selected: Option<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pending {
    pub runtime_base: String,
    pub namespace_id: String,
    pub design_id: String,
    pub request: Value,
    pub job: Option<Value>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    pub project: Value,
    pub result: Value,
}
fn finite(v: &Value, what: &str) -> Result<f64> {
    v.as_f64()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("{what}: finite number required"))
}
fn run_id(v: &str) -> bool {
    v.len() == 12
        && v.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn key(v: &str) -> bool {
    !v.is_empty()
        && v.len() <= 128
        && v.as_bytes()[0].is_ascii_alphanumeric()
        && v.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b))
}
fn bits(v: &Value) -> Result<Vec<u8>> {
    let rows = v
        .as_array()
        .filter(|v| v.len() == 16)
        .ok_or("Exactly sixteen phase bits required")?;
    rows.iter()
        .map(|b| {
            b.as_u64()
                .filter(|b| *b <= 1)
                .map(|b| b as u8)
                .ok_or_else(|| "Phase bits must be integers zero or one".into())
        })
        .collect()
}
fn word(v: &[u8]) -> u64 {
    v.iter()
        .enumerate()
        .fold(0, |a, (i, b)| a | ((*b as u64) << i))
}
pub fn submission(v: &Value) -> Result<()> {
    metaclaw_rfdesign::records::closed(
        v,
        "beam submission",
        &[
            "revision_id",
            "phase_bits",
            "word",
            "mode",
            "operating_model",
            "request",
            "locked_bits",
            "idempotency_key",
        ],
        &[],
    )
    .map_err(|e| e.to_string())?;
    if !["evaluate_word", "find_word"].contains(&text(&v["mode"]))
        || v["operating_model"] != "analytical_array_factor"
        || v["locked_bits"] != json!({})
        || !key(text(&v["idempotency_key"]))
    {
        return Err("Unsupported array analytical request".into());
    }
    if !text(&v["revision_id"]).starts_with("rev_")
        || v["word"].as_u64() != Some(word(&bits(&v["phase_bits"])?))
    {
        return Err("Array word or revision differs".into());
    }
    let r = &v["request"];
    metaclaw_rfdesign::records::closed(
        r,
        "beam direction",
        &["theta_rad", "phi_rad", "frequency_hz"],
        &[],
    )
    .map_err(|e| e.to_string())?;
    let theta = finite(&r["theta_rad"], "Theta")?;
    finite(&r["phi_rad"], "Phi")?;
    if !(0.0..=std::f64::consts::FRAC_PI_2).contains(&theta)
        || finite(&r["frequency_hz"], "Frequency")? <= 0.0
    {
        return Err("Use a forward-hemisphere direction and positive frequency".into());
    }
    Ok(())
}
pub fn make_request(
    w: &Work,
    key: &str,
    mode: &str,
    theta_deg: f64,
    phi_deg: f64,
    frequency_ghz: f64,
) -> Result<Value> {
    let value = json!({"revision_id":w.revision(),"phase_bits":w.bits,"word":word(&w.bits),"mode":mode,"operating_model":"analytical_array_factor","request":{"theta_rad":theta_deg.to_radians(),"phi_rad":phi_deg.to_radians(),"frequency_hz":frequency_ghz*1e9},"locked_bits":{},"idempotency_key":key});
    submission(&value)?;
    Ok(value)
}
pub fn job(v: &Value, p: &Pending) -> Result<()> {
    if !run_id(text(&v["job_id"]))
        || v["run_id"] != v["job_id"]
        || v["design_id"] != p.design_id
        || v["design_revision_id"] != p.request["revision_id"]
        || v["operation"] != "beam"
        || v["job_kind"] != "beam"
        || v["state"] != v["status"]
        || ![
            "queued",
            "running",
            "cancelling",
            "cancelled",
            "succeeded",
            "failed",
            "blocked",
        ]
        .contains(&text(&v["state"]))
    {
        return Err("Analytical job belongs to a different owner or revision".into());
    }
    if let Some(prior) = &p.job
        && prior["job_id"] != v["job_id"]
    {
        return Err("Analytical request changed its job identity".into());
    }
    Ok(())
}
pub fn body(result: &Value) -> &Value {
    if result["schema"] == "metahz.rfdesign-analytical-word-search/v1" {
        &result["evaluation"]
    } else {
        result
    }
}
impl Record {
    pub fn validate(&self) -> Result<()> {
        if metaclaw_rfdesign::records::has_errors(&metaclaw_rfdesign::project::validate_project(
            &self.project,
        )) {
            return Err("Recorded beam project is invalid".into());
        }
        let r = &self.result;
        let b = body(r);
        if ![
            "metahz.rfdesign-analytical-beam/v1",
            "metahz.rfdesign-analytical-word-search/v1",
        ]
        .contains(&text(&r["schema"]))
            || b["schema"] != "metahz.rfdesign-analytical-beam/v1"
            || r["physical_rf_evidence"] != false
            || b["physical_rf_evidence"] != false
            || r["evidence_domain"] != "analytical"
            || b["evidence_domain"] != "analytical"
            || !run_id(text(&r["job_id"]))
            || r["result_id"] != format!("result_{}", text(&r["job_id"]))
        {
            return Err(
                "Array preview cannot be admitted as physical RF evidence or another result owner"
                    .into(),
            );
        }
        let provenance = metaclaw_rfdesign::products::provenance_for(
            &self.project,
            &["analytical_beam_preview"],
        )
        .map_err(|e| e.to_string())?;
        if !same_data(&b["provenance"], &provenance) {
            return Err("Beam result differs from its recorded project revision".into());
        }
        let bit_values = bits(&b["phase_bits"])?;
        let w = word(&bit_values);
        if b["register_word"].as_u64() != Some(w) || b["register_word_hex"] != format!("0x{w:04X}")
        {
            return Err("Beam word differs from its channel bits".into());
        }
        if r["schema"] == "metahz.rfdesign-analytical-word-search/v1"
            && (r["selected"]["phase_bits"] != b["phase_bits"]
                || r["selected"]["register_word"] != b["register_word"]
                || r["applies_to_project"] != false)
        {
            return Err("Search selection differs from its evaluated word".into());
        }
        let requested = &b["requested"];
        if !(0.0..=std::f64::consts::FRAC_PI_2)
            .contains(&finite(&requested["theta_rad"], "Recorded theta")?)
            || finite(&b["frequency_hz"], "Recorded frequency")? <= 0.0
        {
            return Err("Recorded analytical direction is invalid".into());
        }
        finite(&requested["phi_rad"], "Recorded phi")?;
        for name in [
            "requested_direction",
            "mirrored_direction",
            "requested_sector_peak",
            "mirrored_sector_peak",
            "global_peak",
        ] {
            metric(&b["metrics"][name]["response"])?;
        }
        metric(&b["metrics"]["requested_sector_pointing_error"])?;
        let cuts = b["cuts"]
            .as_array()
            .filter(|x| x.len() == 3)
            .ok_or("Three recorded signed-angle cuts are required")?;
        for (cut, name) in cuts.iter().zip(["x_cut", "y_cut", "target_phi_cut"]) {
            if cut["id"] != name
                || cut["count"] != 181
                || finite(&cut["signed_theta_step_rad"], "Cut step")? <= 0.0
                || cut["response"].as_array().is_none_or(|v| v.len() != 181)
            {
                return Err("Recorded pattern cut is incomplete".into());
            }
            finite(&cut["signed_theta_start_rad"], "Cut start")?;
            finite(&cut["phi_rad"], "Cut phi")?;
            for value in rows(cut, "response") {
                if finite(value, "Cut response")? < 0.0 {
                    return Err("Pattern response must be nonnegative".into());
                }
            }
        }
        Ok(())
    }
    pub fn request_matches(&self, p: &Pending) -> Result<()> {
        self.validate()?;
        let b = body(&self.result);
        let request = &p.request["request"];
        if self.project["design_id"] != p.design_id
            || self.project["revision"]["design_revision_id"] != p.request["revision_id"]
            || b["frequency_hz"].as_f64() != request["frequency_hz"].as_f64()
            || b["requested"]["theta_rad"].as_f64() != request["theta_rad"].as_f64()
            || b["requested"]["phi_rad"].as_f64()
                != Some(
                    request["phi_rad"]
                        .as_f64()
                        .unwrap()
                        .rem_euclid(std::f64::consts::TAU),
                )
            || (p.request["mode"] == "evaluate_word" && b["phase_bits"] != p.request["phase_bits"])
        {
            return Err("Saved result differs from the exact pending analytical request".into());
        }
        if p.job
            .as_ref()
            .is_none_or(|j| j["job_id"] != self.result["job_id"])
        {
            return Err("Result has no exact acknowledged job owner".into());
        }
        Ok(())
    }
}
fn metric(v: &Value) -> Result<()> {
    if !super::admission::id(text(&v["metric_id"])) {
        return Err("Recorded metric identity is invalid".into());
    }
    if v["validity"] == "valid" {
        super::admission::quantity(&v["value"])?;
    } else if !["invalid", "unavailable"].contains(&text(&v["validity"]))
        || !v["value"].is_null()
        || text(&v["reason_code"]).is_empty()
    {
        return Err("Unavailable metric needs an explicit reason and no number".into());
    }
    Ok(())
}
impl State {
    pub fn validate(&self, design_id: &str) -> Result<()> {
        if self.draft.len() > 8
            || self.draft.iter().any(|(k, v)| {
                !["theta_deg", "phi_deg", "frequency_ghz"].contains(&k.as_str()) || v.len() > 128
            })
        {
            return Err("Beam direction draft exceeds its bounds".into());
        }
        if self.records.len() > 500 {
            return Err("Saved analytical result count exceeds 500".into());
        }
        let mut known = std::collections::BTreeSet::new();
        for r in &self.records {
            r.validate()?;
            if r.project["design_id"] != design_id || !known.insert(text(&r.result["result_id"])) {
                return Err("Saved beam record has a duplicate or different design owner".into());
            }
        }
        if self
            .selected
            .as_deref()
            .is_some_and(|id| !known.contains(id))
        {
            return Err("Selected beam result is absent".into());
        }
        if let Some(p) = &self.pending {
            submission(&p.request)?;
            if p.design_id != design_id
                || p.runtime_base.len() > 256
                || !(p.runtime_base.starts_with("http://127.0.0.1:")
                    || p.runtime_base.starts_with("http://localhost:"))
                || p.namespace_id.len() != 32
                || !p.namespace_id.bytes().all(|b| b.is_ascii_hexdigit())
            {
                return Err("Saved analytical request has an invalid runtime namespace".into());
            }
            if let Some(j) = &p.job {
                job(j, p)?;
            }
        }
        Ok(())
    }
    pub fn selected(&self) -> Option<&Record> {
        self.selected
            .as_deref()
            .and_then(|id| self.records.iter().find(|r| r.result["result_id"] == id))
    }
    pub fn accept(&mut self, record: Record) -> Result<()> {
        let pending = self.pending.as_ref().ok_or("No saved analytical request")?;
        record.request_matches(pending)?;
        let id = text(&record.result["result_id"]).to_owned();
        if let Some(old) = self.records.iter().find(|r| r.result["result_id"] == id) {
            if !same_data(&old.result, &record.result) || !same_data(&old.project, &record.project)
            {
                return Err("Saved result identity already contains different data".into());
            }
        } else {
            if self.records.len() >= 500 {
                return Err("Export saved results before opening more than 500 records".into());
            }
            self.records.push(record);
        }
        self.selected = Some(id);
        self.pending = None;
        Ok(())
    }
}

fn csv(rows: Vec<Vec<String>>) -> String {
    rows.into_iter()
        .map(|r| {
            r.into_iter()
                .map(|s| {
                    if s.contains([',', '"', '\r', '\n']) {
                        format!("\"{}\"", s.replace('"', "\"\""))
                    } else {
                        s
                    }
                })
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect::<Vec<_>>()
        .join("\r\n")
        + "\r\n"
}
fn qualification(p: &Value) -> String {
    if p["development_label"]["process_qualified"] == true {
        return "Process-qualified technology".into();
    }
    let raw = p["development_label"]["technology_kind"]
        .as_str()
        .unwrap_or("development fixture")
        .replace('_', " ");
    let mut chars = raw.chars();
    let label = chars
        .next()
        .map(|c| c.to_uppercase().collect::<String>() + chars.as_str())
        .unwrap_or_default();
    format!("{label} · not process-qualified")
}
fn caption(p: &Value) -> String {
    format!(
        "4 × 4 binary-phase transmitter; design {}; architecture {}; revision {}; {}",
        text(&p["design_id"]),
        text(&p["architecture"]),
        text(&p["revision"]["design_revision_id"]),
        qualification(p)
    )
}
pub fn pattern_csv(record: &Record, cut_id: &str) -> Result<String> {
    record.validate()?;
    let r = &record.result;
    let b = body(r);
    let cut = rows(b, "cuts")
        .iter()
        .find(|c| c["id"] == cut_id)
        .ok_or("Unknown recorded pattern cut")?;
    let requested = &b["requested"];
    let bit_text = bits(&b["phase_bits"])?
        .iter()
        .map(u8::to_string)
        .collect::<String>();
    let degrees = (cut["phi_rad"].as_f64().unwrap().to_degrees() * 1000.0).round() / 1000.0;
    let label = format!(
        "{} (φ = {}° / {}°)",
        match cut_id {
            "x_cut" => "X cut",
            "y_cut" => "Y cut",
            _ => "Target phi cut",
        },
        degrees,
        ((degrees + 180.0) % 360.0 * 1000.0).round() / 1000.0
    );
    let mut lines = vec![
        vec![format!("# {}", caption(&record.project))],
        vec![format!(
            "# result {}; result revision {}; evidence analytical; not physical RF; scope Not a field bundle",
            text(&r["result_id"]),
            text(&record.project["revision"]["design_revision_id"])
        )],
        vec![format!(
            "# word {}; bits in channel order ch_00..ch_15 {}; frequency_hz {}; requested theta_rad {} phi_rad {}",
            text(&b["register_word_hex"]),
            bit_text,
            b["frequency_hz"].as_f64().unwrap(),
            requested["theta_rad"].as_f64().unwrap(),
            requested["phi_rad"].as_f64().unwrap()
        )],
        vec![format!(
            "# quantity Ideal array-factor response |AF|² / N²; unit linear power ratio; reference {}; cut {}; negative signed theta is the phi + pi side",
            text(&b["normalization"]["response"]),
            label
        )],
        vec![
            "signed_theta_rad".into(),
            "response_linear_power_ratio".into(),
        ],
    ];
    let start = cut["signed_theta_start_rad"].as_f64().unwrap();
    let step = cut["signed_theta_step_rad"].as_f64().unwrap();
    for (i, v) in rows(cut, "response").iter().enumerate() {
        lines.push(vec![
            (start + i as f64 * step).to_string(),
            v.as_f64().unwrap().to_string(),
        ]);
    }
    Ok(csv(lines))
}
fn result_metrics(b: &Value) -> Vec<Value> {
    let m = &b["metrics"];
    let mut out = Vec::new();
    for value in [
        &m["requested_direction"]["response"],
        &m["mirrored_direction"]["response"],
        &m["requested_sector_peak"]["response"],
        &m["mirrored_sector_peak"]["response"],
        &m["global_peak"]["response"],
        &m["requested_sector_pointing_error"],
    ] {
        let mut row = json!({"metric_id":value["metric_id"],"validity":value["validity"],"value":value["value"]});
        if value.get("reason_code").is_some() {
            row["reason_code"] = value["reason_code"].clone()
        }
        out.push(row);
    }
    out
}
fn peaks(b: &Value) -> Vec<Value> {
    [("requested_sector_peak","requested_sector","Sector peak"),("mirrored_sector_peak","mirrored_sector","Mirrored peak"),("global_peak","global","Global peak")].into_iter().filter_map(|(key,role,label)|{
        let p=&b["metrics"][key];(p["response"]["validity"]=="valid").then(||json!({"role":role,"label":label,"theta_rad":p["theta_rad"],"phi_rad":p["phi_rad"],"value":p["response"]["value"]["value"]}))
    }).collect()
}
pub fn codebook(project: &Value, state: &State) -> Result<Value> {
    state.validate(text(&project["design_id"]))?;
    Ok(
        json!({"schema":"metahz.rfic-array4x4-evaluated-words/1","design_id":project["design_id"],"architecture":project["architecture"],"qualification":qualification(project),"bit_order":{"logical_word":"sum(bits[i] << i)","bit_0":"ch_00","channel_index":"i = 4*row + column, row along +y, column along +x","serial_transmission_order":"not defined here; declared by the hardware interface","hardware_write":"none; no device was programmed"},"entries":state.records.iter().map(|record|{
        let r=&record.result;let b=body(r);let values=bits(&b["phase_bits"]).unwrap();
        json!({"result_id":r["result_id"],"design_revision_id":record.project["revision"]["design_revision_id"],"evidence_domain":"analytical","physical_rf_evidence":false,"operating_model":"analytical_array_factor","word":b["register_word"],"word_hex":b["register_word_hex"],"bits_channel_order":values.iter().map(u8::to_string).collect::<String>(),"bit_table":values.iter().enumerate().map(|(i,bit)|json!({"channel_id":format!("ch_{i:02}"),"row":i/4,"column":i%4,"bit":bit,"nominal_phase":if *bit==0{"0°"}else{"180°"}})).collect::<Vec<_>>(),"request":{"theta_rad":b["requested"]["theta_rad"],"phi_rad":b["requested"]["phi_rad"],"frequency_hz":b["frequency_hz"]},"quantity":{"name":"Ideal array-factor response |AF|² / N²","unit":"linear power ratio","reference":b["normalization"]["response"]},"peaks":peaks(b),"metrics":result_metrics(b)})
    }).collect::<Vec<_>>()}),
    )
}
