use serde_json::Value;
fn number(v: &Value) -> f64 {
    v.as_f64().expect("validated finite numeric field")
}
fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Distributed electrical schematic: every block is an actual circuit element, not an ideal splitter.
pub fn schematic(spec: &Value, candidate: &Value, design_id: &str) -> String {
    let paths = candidate["paths"].as_array().expect("paths");
    let cascade = candidate["topology_kind"] == "cascade";
    let rows = paths.len();
    let cross = spec["topology"]["cross_couplings"].as_array();
    let cross_count = cross.map_or(0, Vec::len);
    let extra_top = if cascade && cross_count > 0 { 47 } else { 0 };
    let base_y = 133 + extra_top;
    let height = 170 + rows * 174 + cross_count * 28 + extra_top;
    let mut out = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="{height}" viewBox="0 0 1320 {height}">
<rect width="1320" height="{height}" fill="#faf6ef"/>
<style>text{{font-family:Arial,sans-serif;fill:#362e27}}.wire{{stroke:#5b5147;stroke-width:2.5;fill:none}}.block{{fill:#fffdf9;stroke:#ab7644;stroke-width:1.6}}.small{{font-size:12px}}.dim{{font-size:11px;fill:#6d6155}}</style>
<text x="28" y="32" font-size="22" font-weight="700">Distributed electrical schematic · {}</text>
<text x="28" y="55" font-size="13">50 Ω loaded ports; globally solved junctions. Coupled-line sections are two-port reductions with open ends and fringing capacitance.</text>
<text x="28" y="76" font-size="13">N coupled sections form N−1 resonators. Display is electrical connectivity, not PCB placement. Dimensions: mm; w=strip width, g=gap, l=length.</text>"##,
        escape(design_id)
    );
    let center = base_y as f64 + (rows.saturating_sub(1) as f64) * 87.0;
    out.push_str(&format!(r##"<path class="wire" d="M 28 {center} H 180 M 1140 {center} H 1292"/>
<text x="28" y="{}" font-size="14">P1 · 50 Ω</text><text x="1195" y="{}" font-size="14">P2 · 50 Ω</text>
<text x="57" y="{}" class="small">feed 5 mm</text><text x="1180" y="{}" class="small">feed 5 mm</text>"##,center-14.0,center-14.0,center+21.0,center+21.0));
    if !cascade {
        out.push_str(&format!(r##"<path class="wire" d="M 180 {base_y} V {} M 1140 {base_y} V {}"/><text x="155" y="{}" font-size="13">J1</text><text x="1148" y="{}" font-size="13">J2</text>"##,base_y+(rows-1)*174,base_y+(rows-1)*174,center-12.0,center-12.0));
    }
    for (p, path) in paths.iter().enumerate() {
        let branch = candidate["geometry"]["elements"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|e| e["id"] == format!("path{p}.branch_in"));
        let y = base_y + p * 174;
        if !cascade {
            out.push_str(&format!(
                r##"<text x="195" y="{}" font-size="14" font-weight="700">Path {}</text>"##,
                y - 30,
                p + 1
            ));
        }
        out.push_str(&format!(r##"<path class="wire" d="M 180 {y} H 1140"/>"##));
        let sections = path["sections"].as_array().expect("sections");
        let has_phase = !cascade && number(&path["phase_line_length_mm"]) > 0.0;
        let slots = sections.len()
            + if cascade {
                0
            } else if has_phase {
                3
            } else {
                2
            };
        let width = 900.0 / slots as f64;
        let mut x = 207.0;
        let mut block = |label: &str, lines: &[String], fill: &str| {
            let coupled = label.starts_with("Coupled section");
            let top = if coupled { y - 39 } else { y - 26 };
            let block_height = if coupled { 96 } else { 56 };
            let label_y = if coupled { y - 24 } else { y - 7 };
            out.push_str(&format!(r##"<rect x="{x}" y="{top}" width="{}" height="{block_height}" rx="5" fill="{fill}" stroke="#ab7644" stroke-width="1.6"/><text x="{}" y="{label_y}" class="small" text-anchor="middle">{}</text>"##,width-15.0,x+(width-15.0)/2.0,escape(label)));
            if coupled {
                let left = x + 13.0;
                let right = x + width - 28.0;
                out.push_str(&format!(r##"<path class="wire" d="M {x} {y} H {left} V {} H {right} M {left} {} H {right} V {y} H {}"/><circle cx="{right}" cy="{}" r="2.5" fill="#faf6ef" stroke="#5b5147"/><circle cx="{left}" cy="{}" r="2.5" fill="#faf6ef" stroke="#5b5147"/>"##,y-5,y+7,x+width-15.0,y-5,y+7));
            }
            for (j, line) in lines.iter().enumerate() {
                out.push_str(&format!(
                    r##"<text x="{}" y="{}" class="dim" text-anchor="middle">{}</text>"##,
                    x + (width - 15.0) / 2.0,
                    y + if coupled { 28 } else { 9 } + j * 13,
                    escape(line)
                ));
            }
            x += width;
        };
        if !cascade {
            let branch_w = number(&branch.expect("drawn branch")["width_mm"]);
            let branch_l = number(&branch.expect("drawn branch")["length_mm"]);
            block(
                "Branch line",
                &[format!("w {branch_w:.4} · l {branch_l:.4}")],
                "#f9e6c6",
            );
            if has_phase {
                block(
                    "Phase line",
                    &[
                        format!(
                            "{:.3}° · l {:.4}",
                            number(&path["phase_line_deg_at_center"]),
                            number(&path["phase_line_length_mm"])
                        ),
                        format!("w {:.4}", number(&path["line_width_mm"])),
                    ],
                    "#e7eff4",
                );
            }
        }
        for (k, section) in sections.iter().enumerate() {
            block(
                &format!("Coupled section {}", k + 1),
                &[
                    format!(
                        "w {:.4} · g {:.4}",
                        number(&section["width_mm"]),
                        number(&section["gap_mm"])
                    ),
                    format!("l {:.4}", number(&section["length_mm"])),
                ],
                "#f5e2d3",
            );
        }
        if !cascade {
            block(
                "Branch line",
                &[format!(
                    "w {:.4} · l {:.4}",
                    number(&branch.expect("drawn branch")["width_mm"]),
                    number(&branch.expect("drawn branch")["length_mm"])
                )],
                "#f9e6c6",
            );
        }
        let resonators = path["resonators"].as_array().expect("resonators");
        let power_note = candidate["divider"]["split_frequency_hz"]
            .as_f64()
            .map(|f| {
                format!(
                    " · solved path share at {:.6} GHz: {:.3}%",
                    f / 1e9,
                    candidate["divider"]["split_percent"][p]
                        .as_f64()
                        .unwrap_or(100.0)
                )
            })
            .unwrap_or_default();
        out.push_str(&format!(r##"<text x="225" y="{}" class="small">{} resonators · globally loaded network{}</text>"##,y+80,resonators.len(),power_note));
        let taps: Vec<String> = resonators
            .iter()
            .enumerate()
            .filter_map(|(r, item)| {
                let length = item["tap_segment_mm"].as_f64().unwrap_or(0.0);
                (length > 0.0).then(|| {
                    format!(
                        "R{} tap segment {:.4}, offset {:.4}",
                        r + 1,
                        length,
                        item["tap_offset_mm"].as_f64().unwrap_or(0.0)
                    )
                })
            })
            .collect();
        if !taps.is_empty() {
            out.push_str(&format!(
                r##"<text x="225" y="{}" class="dim">{}</text>"##,
                y + 98,
                escape(&taps.join(" · "))
            ));
        }
    }
    // Cross-couplings connect the retained inter-section tap nodes. These are physical
    // transmission lines, solved inside the same admittance matrix as all the branches.
    for (c, edge) in candidate["cross_couplings"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let endpoint = |side: &str| {
            let path = edge[side]["path"].as_u64().expect("path") as usize;
            let resonator = edge[side]["resonator"].as_u64().expect("resonator") as usize;
            let n = paths[path]["sections"].as_array().expect("sections").len();
            let has_phase = !cascade && number(&paths[path]["phase_line_length_mm"]) > 0.0;
            let width = 900.0
                / (n + if cascade {
                    0
                } else if has_phase {
                    3
                } else {
                    2
                }) as f64;
            (
                207.0
                    + width
                        * (resonator
                            + if cascade {
                                1
                            } else if has_phase {
                                3
                            } else {
                                2
                            }) as f64
                    - 7.5,
                base_y + path * 174,
            )
        };
        let (ax, ay) = endpoint("a");
        let (bx, by) = endpoint("b");
        let route = if ay == by {
            ay as f64 - 52.0 - c as f64 * 10.0
        } else {
            (ay + by) as f64 / 2.0
        };
        out.push_str(&format!(r##"<path d="M {ax} {ay} V {route} H {bx} V {by}" fill="none" stroke="#8d4f9e" stroke-width="2.2"/><circle cx="{ax}" cy="{ay}" r="4" fill="#8d4f9e"/><circle cx="{bx}" cy="{by}" r="4" fill="#8d4f9e"/><text x="28" y="{}" class="small">X{}: path {} R{} ↔ path {} R{}, physical line w {:.4} · l {:.4} mm</text>"##,115+extra_top+rows*174+c*28,c+1,edge["a"]["path"].as_u64().unwrap()+1,edge["a"]["resonator"].as_u64().unwrap()+1,edge["b"]["path"].as_u64().unwrap()+1,edge["b"]["resonator"].as_u64().unwrap()+1,number(&edge["line_width_mm"]),number(&edge["line_length_mm"])));
    }
    out.push_str(&format!(r##"<text x="28" y="{}" font-size="13">Quasi-static circuit replay only. Junction/bend discontinuities, radiation, dispersion and stray coupling are unmodeled. Full-wave qualification: not run.</text></svg>"##,height-20));
    out
}
