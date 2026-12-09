//! Read-only presentation of the original retained circuit study.
use super::{STUDY, Study, admit, db, stability};
use crate::view::escape;
use std::fmt::Write;
pub fn render(message: &str, error: bool) -> String {
    let header = format!(
        "<header class=\"titlebar\"><div class=\"brand\">MetaClaw <span>RFIC · 60 GHz circuit study</span></div></header><p role=\"status\" class=\"notice {}\">{}</p>",
        if error { "error" } else { "" },
        escape(message)
    );
    match admit(STUDY) {
        Ok(s) => header + &study(&s),
        Err(e) => {
            header
                + &format!(
                    "<section role=\"alert\"><h2>Retained study unavailable</h2><p>{}. No RF results loaded.</p></section>",
                    escape(&e)
                )
        }
    }
}
pub fn study(s: &Study) -> String {
    let mut h = format!(
        "<section class=\"notice\" aria-label=\"60 GHz experimental circuit preset\" data-rfic60-study=\"{}\"><h2>60 GHz SFT circuit study</h2><p><strong>Experimental circuit preset · unverified physical structure</strong></p><p>Native circuit execution and physical PNGF / HFSS qualification are separate evidence stages. This view is a circuit schematic, not an IC layout.</p><p>Study {} · recorded {}</p><p>Adapter {} · run {} · inference {}</p><details open class=\"document\"><summary>Original retained evidence</summary><div><button data-action=\"rfic60-study\">Download complete study JSON</button><button data-action=\"rfic60-evidence\">Download full native evidence ZIP</button></div></details><h3>Recorded findings and scope</h3><ul>",
        escape(&s.study_id),
        escape(&s.study_id),
        escape(&s.created_at),
        escape(&s.adapter.id),
        escape(&s.adapter.run_id),
        escape(&s.adapter.inference_id)
    );
    for a in &s.assumptions {
        let _ = write!(h, "<li>{}</li>", escape(a));
    }
    h.push_str("</ul><h3>Recorded physical blockers</h3>");
    for (name, g) in [
        ("PNGF", &s.physical_gates.pngf),
        ("HFSS", &s.physical_gates.hfss),
    ] {
        let _ = write!(
            h,
            "<p><strong>{name} · blocked · not executed:</strong> {}</p>",
            escape(&g.reason)
        );
    }
    h.push_str("<h3>Explicit circuit topology</h3><pre aria-label=\"Circuit block schematic\">RF_IN (50 Ω) ─ RCQ ─ CQ ─ MATCH ─ [R1 5 kΩ ∥ C13 100 fF] ─ BASE
                           │                               npn13G2 ×10
                           RLQ ─ LQ ─ VBIAS (AC ground)        │ COLLECTOR ─ C12 1 µF ─ RF_OUT (50 Ω)
                                                             └ L8 1 µH ─ VCC
EMITTER ─ 0.2 Ω ─ 2 pH ─ ground       SUBSTRATE ─ 10 Ω ─ ground</pre><p>C12 and L8 are ideal external DC-block/bias-tee elements. Emitter and substrate impedances are circuit qualification fixtures, not extracted physical structures. RCQ and RLQ use the recorded Q assumption; no routed die is implied.</p>");
    let selected = s
        .candidates
        .iter()
        .find(|c| c.id == s.selected_candidate_id)
        .expect("admitted selected candidate");
    let _ = write!(
        h,
        "<h3>Selected RLC / bias proposal</h3><dl><dt>CQ [fF]</dt><dd>{}</dd><dt>LQ [pH]</dt><dd>{}</dd><dt>VCC [V]</dt><dd>{}</dd><dt>VBIAS [V]</dt><dd>{}</dd></dl><p>Selected candidate: {}. Series losses follow the recorded Q assumptions.</p><h3>Native circuit samples</h3>",
        selected.proposal.cq_ff,
        selected.proposal.lq_ph,
        selected.proposal.vcc_v,
        selected.proposal.vbias_v,
        escape(&selected.id)
    );
    for c in &s.candidates {
        let _ = write!(
            h,
            "<section data-rfic60-candidate=\"{}\" aria-label=\"Circuit candidate {}\"><h4>{} · {}</h4><p>DC power {:.6} W · native model limits {}</p><table><thead><tr><th>Frequency · GHz</th><th>S11 · dB</th><th>S21 · dB</th><th>S12 · dB</th><th>S22 · dB</th><th>K</th><th>|Δ|</th><th>Stability criterion</th></tr></thead><tbody>",
            escape(&c.id),
            escape(&c.id),
            escape(&c.id),
            escape(&c.origin),
            c.pdc_w,
            if c.model_limits_passed {
                "passed"
            } else {
                "failed"
            }
        );
        for (i, f) in c.frequency_hz.iter().enumerate() {
            let result = stability(c.s_re[i], c.s_im[i]);
            let _ = write!(h, "<tr data-rfic60-frequency=\"{f}\"><th>{}</th>", f / 1e9);
            for (r, col) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let _ = write!(
                    h,
                    "<td data-rfic60-complex=\"{},{}\">{}</td>",
                    c.s_re[i][r][col],
                    c.s_im[i][r][col],
                    db(c.s_re[i][r][col], c.s_im[i][r][col])
                );
            }
            let _ = write!(
                h,
                "<td data-rfic60-k=\"{}\">{}</td><td data-rfic60-delta=\"{}\">{}</td><td data-rfic60-stability=\"{}\">{}</td></tr>",
                result.k.map(|v| v.to_string()).unwrap_or_default(),
                result
                    .k
                    .map(|v| format!("{v:.4}"))
                    .unwrap_or("Unknown".into()),
                result.abs_delta.map(|v| v.to_string()).unwrap_or_default(),
                result
                    .abs_delta
                    .map(|v| format!("{v:.4}"))
                    .unwrap_or("Unknown".into()),
                result.status,
                match result.status {
                    "passed" => "Passed at this frequency",
                    "failed" => "Failed at this frequency",
                    _ => "Unknown · singular / undefined",
                }
            );
        }
        let _ = write!(
            h,
            "</tbody></table><details><summary>Full complex matrices and circuit proposal</summary><pre>{}</pre></details></section>",
            escape(&serde_json::to_string_pretty(c).expect("finite admitted candidate"))
        );
    }
    let _ = write!(
        h,
        "<p>S21 is the recorded circuit transmission magnitude. The stability criterion passes only when K &gt; 1 and |Δ| &lt; 1; a singular denominator is unknown. Failed criteria do not establish actual oscillation. These three frequency-local checks do not establish continuous-band gain or stability, physical EM agreement or fabricated-device performance.</p><details><summary>Actual SFT raw proposal · unmodified</summary><pre>{}</pre></details></section>",
        escape(&s.raw_proposal)
    );
    h
}
