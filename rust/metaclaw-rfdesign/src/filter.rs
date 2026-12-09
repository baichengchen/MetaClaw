//! Filter Studio engine port (`python/simulation/filterlib/branched_studio.py` on
//! `filterlib/branched_network.py`): a quasi-static microstrip network computed from the drawn
//! widths, gaps and lengths of branched multi-path and in-line edge-coupled bandpass filters.
//!
//! This is a component-level circuit model, not a Maxwell or full-wave solver.  Every response
//! comes from the same physical dimensions that the emitted geometry draws; junction, bend and
//! step discontinuities, radiation, dispersion and parasitic coupling between separate elements
//! are neglected exactly as the source declares in each candidate's `fidelity` record.
//!
//! Ported: `normalize_spec` (with robustness and seed hints), `tolerance_corners`,
//! `control_specs`, `presets` (including the Hydra-6 entry, whose mask is derived from the
//! order-6 generalized-Chebyshev transversal matrix projected with the stackup's material Q),
//! `_context`, `evaluate(spec, design)` for an explicit design and for the seed design
//! (`_seed_rows`, `_invert_modal`, `_sections_from_inverters`, `_fit_cross_lines`, `_score`,
//! `_seed_design`), the nodal solve, exact path-contribution decomposition, junction power split,
//! path power shares, tolerance-corner responses and report, metrics, violations and geometry.
//!
//! `search` owns the complete Hydra matrix seeds and bounded optimization;
//! `operations` owns exports, copper readback, ablation, tolerance Monte Carlo
//! and condition diagnostics. Optimizer endpoints can differ from SciPy/LAPACK;
//! retained original comparisons distinguish parameter and response agreement.
mod candidate;
mod complex;
mod context;
mod hydra;
mod layout;
mod model;
mod network;
mod pyfmt;
mod seed;
mod spec;
mod synthesis;
pub mod search;
pub mod operations;
pub mod discovery;

use serde_json::{json, Value};

pub use spec::{control_specs, normalize_spec, tolerance_corners};

/// Spec schema accepted and emitted by [`normalize_spec`].
pub const SPEC_SCHEMA: &str = spec::SPEC_SCHEMA;
/// Schema of the [`presets`] document.
pub const PRESETS_SCHEMA: &str = spec::PRESETS_SCHEMA;
/// Model identifier carried by every candidate's fidelity record.
pub const MODEL_ID: &str = candidate::MODEL_ID;
/// Studio engine version carried by every candidate.
pub const STUDIO_VERSION: &str = candidate::STUDIO_VERSION;
/// Network engine version carried by every candidate.
pub const ENGINE_VERSION: &str = network::ENGINE_VERSION;

/// `evaluate(spec, design)`: an explicit named physical design (`design = Some`) or the best
/// seed from the coupling-matrix design equations (`design = None`) as a studio candidate.
pub fn evaluate(spec: &Value, design: Option<&Value>) -> Result<Value, String> {
    let ctx = context::context(spec)?;
    match design {
        Some(design) => {
            let x = context::row_from_design(&ctx, design)?;
            candidate::candidate(&ctx, &x, "manual-0", "manual", "Evaluated design")
        }
        None => {
            let seeds = search::seed_design(&ctx)?;
            let x = seeds.first().ok_or_else(|| "no seed rows".to_string())?;
            candidate::candidate(&ctx, x, "seed-0", "seed", "Seed from coupling-matrix design equations")
        }
    }
}

/// `presets()`: the preset document (five engine-owned entries followed by the Hydra-6 entry).
pub fn presets() -> Result<Value, String> {
    let mut doc = engine_presets()?;
    let hydra = hydra::preset()?;
    if let Some(items) = doc["presets"].as_array_mut() {
        items.push(hydra);
    }
    Ok(doc)
}

const HEADLINE_PRESET_ID: &str = "three-path-divider-2g45";
const NOMINAL_ONLY_PRESET_ID: &str = "three-path-nominal-only-2g4";
const HEADLINE_MIN_EVALUATIONS: u64 = 14000;
const HEADLINE_ARTIFACT: &str = "research/filter_platform/artifacts/filter-studio-three-path-2g45";
const HEADLINE_STORY: &str = "Wi-Fi and Bluetooth share the 2.400-2.4835 GHz band. Here the signal splits three ways at a designable divider, \
and each path has its own delay line before two resonators. At the output the paths add inside the band and \
cancel outside it, placing notches near the 2.28 and 2.635 GHz stopband edges. The search accepts a design only \
if it meets the mask even with the board's permittivity, thickness and copper etching at their tolerance limits, \
alone or combined (loss held at its nominal value). In this circuit model, under this optimizer with the same \
six resonators and search time, this parallel-coupled in-line cascade fails that check by 1.8-2.6 dB, and the \
same three paths with a fixed equal 86.6-ohm divider and no delay lines fail by 6.1-7.1 dB.";
const HEADLINE_CLAIM_LIMITS: [&str; 11] = [
    "Computed, not built or measured: every response comes from a quasi-static circuit model of the drawn strip \
widths, gaps and lengths. No full-wave simulation or prototype exists.",
    "Not modelled: three-way junctions, bends, width steps, radiation, dispersion and stray coupling between separate \
traces. These shift path phases and could move the notches, so a full-wave check is required before fabrication.",
    "Tolerance limits means laminate permittivity +-0.05, thickness +-5 % and etch +-13 um, each alone and in all \
eight combinations (14 corners). Length, placement and discontinuity errors are not among the corners.",
    "In the 6 retained searches the margin at the worst corner was only +0.07 to +0.38 dB. This is not a yield \
estimate: 300 random boards inside that box all passed for every retained design, 97-100 % passed with random \
+-0.05 mm errors on every drawn length and 80-97 % with +-0.10 mm.",
    "Loss is not in the corners: conductor and dielectric loss stay nominal and copper is modelled as smooth, and the \
worst-corner margin is set by passband insertion loss or dissipation. Re-solving every corner with conductor loss \
scaled by a roughness factor K gives -0.10 to +0.24 dB at K=1.1 (1 of 6 designs fail), -0.26 to +0.10 dB at \
K=1.2 (2 of 6 fail) and -0.76 to -0.33 dB at K=1.5 (all fail); tan_d 10 % high gives -0.06 to +0.28 dB (1 of 6 \
fail). Low-profile copper is near K=1.1 at 2.4 GHz and standard foil can be rougher.",
    "The 10 % path power floor is enforced at band centre on the nominal board only; across the passband and all 15 \
conditions the weakest path carries 2.0-18.8 % of the power.",
    "Stopband rejection still relies on cancellation between paths: the strongest single path alone is 4.9-8.5 dB \
above the stopband limit, and unmodelled junction and bend phase errors directly reduce that cancellation.",
    "Several coupled gaps are 0.106-0.189 mm, close to the 0.10 mm fabrication floor.",
    "The search is time-limited (16,211-16,748 evaluations per 150 s search on the test machine); a slower host gets \
fewer evaluations and may miss the mask.",
    "The controls show that these two alternatives failed under this optimizer and budget, not that no expert design \
could pass. The in-line cascade misses by only 0.09-0.30 dB for the board as drawn, on passband insertion loss or \
dissipation, and at the corners on stopband rejection, so its separation from the headline depends on the \
-3.25 dB and 48 % loss limits. The equal-split control fixes the divider at three 86.6-ohm quarter-wave branches \
(impedance level and lengths as well as the split) with no phase lines and fails at its worst corner on passband \
match. Cross-coupled in-line, hairpin and stepped-impedance filters were not tried.",
    "With a nominal-only objective the same topology shows +0.71 to +1.18 dB of margin on paper but misses by 6.85 to \
14.36 dB at its worst corner, and the in-line cascade then also meets the mask on the drawn board.",
];

fn headline_search() -> Value {
    json!({"population": 64, "generations": 1500, "max_seconds": 150.0, "seed": 1, "include_controls": true})
}

fn substrate_without_label(index: usize) -> Value {
    let mut sub = spec::substrates()[index].clone();
    if let Some(map) = sub.as_object_mut() {
        map.remove("label");
    }
    sub
}

fn headline_spec() -> Value {
    json!({
        "schema": SPEC_SCHEMA, "f_start_hz": 2.10e9, "f_stop_hz": 2.80e9, "points": 176, "z0_ohm": 50.0,
        "substrate": substrate_without_label(0),
        "topology": {"kind": "parallel_paths", "paths": 3, "resonators_per_path": [2, 2, 2], "cross_couplings": [],
                     "divider": {"mode": "free", "split_percent": null}, "phase": {"mode": "free", "deg": null},
                     "min_path_power_fraction": 0.1},
        "mask": {
            "passbands": [{"start_hz": 2.40e9, "stop_hz": 2.4835e9, "min_s21_db": -3.25, "max_s11_db": -12.0,
                           "max_dissipated_fraction": 0.48}],
            "stopbands": [{"start_hz": 2.10e9, "stop_hz": 2.28e9, "max_s21_db": -25.0},
                          {"start_hz": 2.635e9, "stop_hz": 2.80e9, "max_s21_db": -25.0}]
        },
        "robustness": {"mode": "worst_case", "corners": tolerance_corners(true)}
    })
}

fn pla_spec() -> Value {
    json!({
        "schema": SPEC_SCHEMA, "f_start_hz": 2.10e9, "f_stop_hz": 2.80e9, "points": 176, "z0_ohm": 50.0,
        "substrate": substrate_without_label(1),
        "topology": {"kind": "parallel_paths", "paths": 2, "resonators_per_path": [2, 2],
                     "cross_couplings": [{"a": {"path": 0, "resonator": 1}, "b": {"path": 1, "resonator": 1}}],
                     "divider": {"mode": "free", "split_percent": null}, "phase": {"mode": "free", "deg": null}},
        "mask": {"passbands": [{"start_hz": 2.40e9, "stop_hz": 2.50e9, "min_s21_db": -8.0, "max_s11_db": -10.0}],
                 "stopbands": [{"start_hz": 2.10e9, "stop_hz": 2.30e9, "max_s21_db": -25.0},
                               {"start_hz": 2.60e9, "stop_hz": 2.80e9, "max_s21_db": -25.0}]}
    })
}

/// The five preset entries `branched_studio.presets()` builds itself (headline, its two negative
/// controls, the nominal-only contrast and the exploratory PLA spec), in source order, plus the
/// substrate list; [`presets`] appends the Hydra-6 entry.
pub fn engine_presets() -> Result<Value, String> {
    let head = normalize_spec(&headline_spec())?;
    let controls = control_specs(&head)?;
    let (cascade, ablation) = (controls[0].1.clone(), controls[1].1.clone());
    let mut nominal_only = head.clone();
    nominal_only["robustness"]["mode"] = json!("nominal");
    let corners = head["robustness"]["corners"].as_array().map_or(0, Vec::len);
    let with = |pairs: &[(&str, Value)]| {
        let mut s = headline_search();
        for (k, v) in pairs {
            s[*k] = v.clone();
        }
        s
    };
    let items = vec![
        json!({"id": HEADLINE_PRESET_ID, "label": "Three phased paths, designable divider (2.4 GHz ISM band)",
               "description": format!("Three edge-coupled two-resonator paths between a designable quarter-wave divider and combiner, \
each with its own designable phase line and no cross coupling, on RO4350B-like 0.508 mm \
laminate. The search scores the worst case over the nominal board and \
{corners} substrate/etch corners (er +-0.05, h +-5 %, etch +-13 um, alone and combined) \
against the 2.400-2.4835 GHz mask, with at most 48 % of passband power dissipated and at \
least 10 % of the net real power through every path at band centre on the nominal board."),
               "spec": head, "search": headline_search(), "story": HEADLINE_STORY,
               "claim_limits": HEADLINE_CLAIM_LIMITS, "evaluations_warning_below": HEADLINE_MIN_EVALUATIONS,
               "evidence": HEADLINE_ARTIFACT}),
        json!({"id": "cascade-baseline-2g45", "label": "In-line cascade, same six resonators (control)",
               "description": format!("Conventional parallel-coupled bandpass with the headline's six resonators, substrate, bounds, \
mask and worst-case objective over nominal plus {corners} corners (the headline's first \
negative control)."),
               "spec": cascade, "search": with(&[("include_controls", json!(false))])}),
        json!({"id": "three-path-equal-no-phase-2g45", "label": "Three paths, equal split, no phase lines (ablation)",
               "description": format!("The headline's three two-resonator paths with a fixed equal quarter-wave divider (three \
86.6-ohm quarter-wave branches, so impedance level and lengths are fixed too) and no phase \
lines, same mask and worst-case objective over nominal plus {corners} corners (the \
headline's second negative control)."),
               "spec": ablation, "search": with(&[("include_controls", json!(false))])}),
        json!({"id": NOMINAL_ONLY_PRESET_ID, "label": "Three phased paths, drawn board only (fragility contrast)",
               "description": format!("The headline spec with a nominal-only objective: the search scores the drawn board alone \
and the {corners} corners are reported but not scored, so its paper margin can hide a \
large miss at a tolerance corner."),
               "spec": nominal_only, "search": headline_search()}),
        json!({"id": "two-path-divider-pla", "label": "Two phased paths on printed PLA (exploratory, nominal only)",
               "description": "Exploratory two-path divider/combiner with a cross coupling on lossy 1.0 mm printed PLA, a \
relaxed mask and a nominal-only objective. Not a robustness demo: printed-PLA tolerances \
exceed er +-0.05 and 0.10 mm gaps are not printable.",
               "spec": pla_spec(),
               "search": with(&[("population", json!(48)), ("max_seconds", json!(60.0)), ("include_controls", json!(false))])}),
    ];
    Ok(json!({"schema": PRESETS_SCHEMA, "presets": items, "substrates": spec::substrates()}))
}
