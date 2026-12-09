"""Original Filter Studio operations oracle for the Rust port (bounded; no search, no vendor solver).

Usage: python filter-operations-original.py <output-dir>

Runs the canonical engine (python/simulation/filterlib/branched_studio.py on branched_network.py and
metaclaw_core/yaml_io.py) in the pinned repository environment and writes one JSON file per case plus INDEX.json:

* ``export``: ``export_candidate(spec, candidate, fmt)`` for s2p/yaml/svg/dxf (body text, content type, filename);
* ``readback`` / ``import``: ``read_candidate_geometry`` / ``import_candidate_geometry`` of exact exports, of
  tampered and malformed YAML/JSON/DXF documents and of non-UTF-8 bodies (``body_hex``);
* ``ablation``: ``cross_coupling_ablation(spec, design)``;
* ``diagnostics``: ``condition_diagnostics(spec, design, conductor_factors=..., tan_d_factor=...)``;
* ``monte_carlo``: small deterministic ``tolerance_monte_carlo(spec, design, samples=..., length_errors_mm=...,
  seed=...)`` runs, one crossing the 64-board ``_rows_s`` block boundary.

Candidates are evaluated by the engine and projected through ``filter_studio_service._json_safe`` before export,
exactly as the service exports a job's candidates.  Every rejection records ``error`` (``str(exc)``) and
``error_type``; the Rust consumer compares ``StudioSpecError`` / ``YamlError`` / ``NetworkModelError`` messages
exactly and other exception types by their ``"<type>: "`` prefix.  The consumer is
``tests/filter_operations.rs::original_python_filter_operations_differential`` (ignored unless
``METACLAW_FILTER_OPERATIONS_ORACLE`` points at this output directory).
"""
from __future__ import annotations

import copy
import json
import math
from numbers import Integral, Real
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO / "python" / "simulation"))

from filterlib import branched_studio as studio  # noqa: E402
from metaclaw_core import yaml_io  # noqa: E402

ARTIFACT = REPO / studio.HEADLINE_ARTIFACT


def json_safe(value):
    """Same projection as simulation.filter_studio_service._json_safe."""
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def small_cascade():
    return {"f_start_hz": 2.0e9, "f_stop_hz": 3.0e9, "points": 61,
            "topology": {"kind": "cascade", "resonators_per_path": [3]},
            "mask": {"passbands": [{"start_hz": 2.4e9, "stop_hz": 2.5e9}],
                     "stopbands": [{"start_hz": 2.0e9, "stop_hz": 2.2e9, "max_s21_db": -20.0}]}}


def two_path_fixed():
    spec = small_cascade()
    spec["topology"] = {"kind": "parallel_paths", "paths": 2, "resonators_per_path": [2, 2],
                        "divider": {"mode": "fixed", "split_percent": [40, 60]},
                        "phase": {"mode": "fixed", "deg": [0, 180]}, "min_path_power_fraction": 0.1}
    spec["mask"]["passbands"][0]["max_group_delay_ripple_ns"] = 5.0
    spec["mask"]["passbands"][0]["max_dissipated_fraction"] = 0.5
    spec["robustness"] = {"mode": "worst_case", "corners": [{"label": "thin board", "h_fraction": -0.05},
                                                            {"er_delta": 0.05, "etch_mm": 0.013}]}
    return spec


def pla_cross():
    return copy.deepcopy(studio._pla_spec())


def variant(spec, **changes):
    spec = copy.deepcopy(spec)
    spec.update(changes)
    return studio.normalize_spec(spec)


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    index = []

    def write(name, kind, payload):
        payload = dict(payload, name=name, kind=kind)
        (out / f"{name}.json").write_text(json.dumps(json_safe(payload), indent=1) + "\n", encoding="utf-8")
        index.append({"name": name, "kind": kind})

    def run(name, kind, inputs, call):
        try:
            write(name, kind, {"input": inputs, "output": call()})
        except Exception as exc:  # every original rejection is part of the contract
            write(name, kind, {"input": inputs, "error": str(exc), "error_type": type(exc).__name__})

    def export_case(name, spec, candidate, fmt):
        def call():
            body, content_type, filename = studio.export_candidate(spec, candidate, fmt)
            return {"body": body.decode("utf-8"), "content_type": content_type, "filename": filename}
        run(name, "export", {"spec": spec, "candidate": candidate, "fmt": fmt}, call)

    def body_input(body, fmt, spec):
        raw = body if isinstance(body, bytes) else body.encode("utf-8")
        try:
            text = {"body": raw.decode("utf-8")}
        except UnicodeDecodeError:
            text = {"body_hex": raw.hex()}
        return dict(text, fmt=fmt, spec=spec)

    def readback_case(name, body, fmt, spec=None, kind="readback"):
        function = studio.read_candidate_geometry if kind == "readback" else studio.import_candidate_geometry
        run(name, kind, body_input(body, fmt, spec), lambda: function(body, fmt, spec))

    headline = json.loads((ARTIFACT / "spec.json").read_text(encoding="utf-8"))
    best = json.loads((ARTIFACT / "best_candidate.json").read_text(encoding="utf-8"))
    cascade = studio.normalize_spec(small_cascade())
    fixed = studio.normalize_spec(two_path_fixed())
    pla = studio.normalize_spec(pla_cross())
    # A multi-line corner label: the YAML writer emits block scalars ("|2-") and the reader folds them back.
    multiline_spec = two_path_fixed()
    multiline_spec["robustness"]["corners"][0]["label"] = "thin\nboard"
    multiline = studio.normalize_spec(multiline_spec)
    candidates = {
        "cascade": (cascade, json_safe(studio.evaluate(cascade, None))),
        "fixed": (fixed, json_safe(studio.evaluate(fixed, None))),
        "multiline": (multiline, json_safe(studio.evaluate(multiline, None))),
        "pla": (pla, json_safe(studio.evaluate(pla, None))),
        "headline": (headline, json_safe(studio.evaluate(headline, best["design"]))),
        "headline-seed": (headline, json_safe(studio.evaluate(headline, None))),
    }

    # export_candidate: every format for every candidate.
    for label, (spec, candidate) in candidates.items():
        for fmt in ("s2p", "yaml", "svg", "dxf"):
            export_case(f"export-{label}-{fmt}", spec, candidate, fmt)
    cascade_candidate = candidates["cascade"][1]
    export_case("export-format-upper", cascade, cascade_candidate, "DXF")
    export_case("export-invalid-format", cascade, cascade_candidate, "gds")
    export_case("export-invalid-spec", dict(small_cascade(), points=5), cascade_candidate, "svg")
    no_design = {k: v for k, v in cascade_candidate.items() if k != "design"}
    export_case("export-invalid-no-design", cascade, no_design, "s2p")
    export_case("export-invalid-label", cascade, dict(cascade_candidate, label="Évalué"), "s2p")
    bad_points = copy.deepcopy(cascade_candidate)
    bad_points["geometry"]["polygons"][0]["points"][0] = ["x", 0.0]
    export_case("export-invalid-points-svg", cascade, bad_points, "svg")
    export_case("export-invalid-points-dxf", cascade, bad_points, "dxf")
    no_id = {k: v for k, v in cascade_candidate.items() if k != "id"}
    export_case("export-no-id-svg", cascade, no_id, "svg")
    # run_search's control best: label replaced in place, control_spec and budget_complete appended.
    control = dict(cascade_candidate, label="In-line cascade, same resonator count (3)", control_spec=pla,
                   budget_complete=True)
    export_case("export-control-yaml", cascade, control, "yaml")

    # read_candidate_geometry / import_candidate_geometry of exact exports.
    for label, (spec, candidate) in candidates.items():
        yaml_body = studio.export_candidate(spec, candidate, "yaml")[0]
        dxf_body = studio.export_candidate(spec, candidate, "dxf")[0]
        readback_case(f"readback-{label}-yaml", yaml_body, "yaml")
        readback_case(f"readback-{label}-yaml-spec", yaml_body, "yaml", spec)
        readback_case(f"readback-{label}-dxf", dxf_body, "dxf", spec)
        readback_case(f"import-{label}-yaml", yaml_body, "yaml", kind="import")
    spec, candidate = candidates["pla"]
    yaml_body = studio.export_candidate(spec, candidate, "yaml")[0]
    dxf_body = studio.export_candidate(spec, candidate, "dxf")[0]
    doc = yaml_io.loads(yaml_body.decode("utf-8"))
    readback_case("readback-json-flow", json.dumps(doc), "yaml")
    readback_case("readback-format-upper", yaml_body, "YAML")
    readback_case("readback-invalid-format", yaml_body, "svg")
    readback_case("readback-invalid-dxf-no-spec", dxf_body, "dxf")
    readback_case("readback-invalid-wrong-spec", yaml_body, "yaml", dict(copy.deepcopy(spec), z0_ohm=60.0))
    readback_case("readback-invalid-utf8", b"\xff\xfe" + yaml_body, "yaml")
    tampered = copy.deepcopy(doc)
    first = sorted(tampered["candidate"]["design"])[0]
    tampered["candidate"]["design"][first] += 0.25
    tampered["candidate"]["s21_db"] = [0.0] * len(tampered["candidate"]["s21_db"])
    readback_case("readback-tampered-record", yaml_io.dumps(tampered), "yaml")
    moved = copy.deepcopy(doc)
    strip = next(p for p in moved["candidate"]["geometry"]["polygons"] if p["role"] == "resonator")
    strip["points"] = [[x + 0.05, y] for x, y in strip["points"]]
    readback_case("readback-invalid-moved-strip", yaml_io.dumps(moved), "yaml")
    for case, mutate in (
            ("role", lambda polys: polys[0].update(role="copper")),
            ("three-points", lambda polys: polys[0].update(points=polys[0]["points"][:3])),
            ("skew", lambda polys: polys[0]["points"][0].__setitem__(0, polys[0]["points"][0][0] + 0.5)),
            ("path-text", lambda polys: polys[-1].update(path="one")),
            ("no-polygons", lambda polys: polys.clear()),
    ):
        broken = copy.deepcopy(doc)
        mutate(broken["candidate"]["geometry"]["polygons"])
        readback_case(f"readback-invalid-polygon-{case}", yaml_io.dumps(broken), "yaml")
    for case, mutate in (
            ("schema", lambda d: d["candidate"]["geometry"].update(schema="other")),
            ("infeasible", lambda d: d["candidate"]["geometry"].update(layout_feasible=False, layout_shortfall_mm=1.25)),
            ("no-candidate", lambda d: d.pop("candidate")),
            ("bad-spec", lambda d: d["spec"].update(points=7)),
    ):
        broken = copy.deepcopy(doc)
        mutate(broken)
        readback_case(f"readback-invalid-doc-{case}", yaml_io.dumps(broken), "yaml")
    text = yaml_body.decode("utf-8")
    malformed = {
        "list-root": "- 1\n- 2\n",
        "tab-indent": "spec:\n\tpoints: 1\n",
        "duplicate-key": "spec: {}\nspec: {}\n",
        "unterminated-quote": "spec: 'abc\n",
        "nonfinite": "spec: .nan\n",
        "anchor": "spec: &a 1\n",
        "unterminated-flow": "spec: [1, 2\n",
        "root-indent": "  spec: 1\n",
        "trailing": "spec: 1\n...\nmore: 2\n",
        "merge-key": "<<: 1\n",
        "bad-escape": "spec: \"\\q\"\n",
        "json-duplicate": '{"spec": 1, "spec": 2}',
        "json-nan": '{"spec": NaN, "candidate": {}}',
        "json-tab-tail": '{"spec": 1}\n\t\n',
        "control": "spec: \x01\n",
        "export-tab": text.replace("\n  ", "\n\t", 1),
        "export-truncated": text[: len(text) // 2],
    }
    for case, body in malformed.items():
        readback_case(f"readback-malformed-{case}", body, "yaml")
    dxf_text = dxf_body.decode("ascii")
    for case, body in (
            ("no-board", dxf_text.replace("\nBOARD\n", "\nOUTLINE\n")),
            ("unknown-layer", dxf_text.replace("TOP_FEED", "TOP_GROUND", 1)),
            ("bad-number", dxf_text.replace("\n10\n0.000000\n", "\n10\nzero\n", 1)),
            ("bad-path", dxf_text.replace("_PATH0", "_PATHX", 1)),
    ):
        readback_case(f"readback-malformed-dxf-{case}", body, "dxf", spec)

    # cross_coupling_ablation.
    pla_design = candidates["pla"][1]["design"]
    run("ablation-pla", "ablation", {"spec": pla, "design": pla_design},
        lambda: studio.cross_coupling_ablation(pla, pla_design))
    worst = variant(pla_cross(), robustness={"mode": "worst_case", "corners": None})
    run("ablation-pla-worst-case", "ablation", {"spec": worst, "design": pla_design},
        lambda: studio.cross_coupling_ablation(worst, pla_design))
    zero = variant(pla_cross(), robustness={"mode": "worst_case", "corners": [{"er_delta": 0.0}]})
    run("ablation-pla-zero-corner", "ablation", {"spec": zero, "design": pla_design},
        lambda: studio.cross_coupling_ablation(zero, pla_design))
    run("ablation-headline", "ablation", {"spec": headline, "design": best["design"]},
        lambda: studio.cross_coupling_ablation(headline, best["design"]))
    run("ablation-invalid-design", "ablation", {"spec": pla, "design": {"x": 1.0}},
        lambda: studio.cross_coupling_ablation(pla, {"x": 1.0}))

    # condition_diagnostics.
    def diagnostics_case(name, spec, design, factors=studio.LOSS_CONDUCTOR_FACTORS, tan_d=studio.LOSS_TAN_D_FACTOR):
        run(name, "diagnostics", {"spec": spec, "design": design, "conductor_factors": list(factors), "tan_d_factor": tan_d},
            lambda: studio.condition_diagnostics(spec, design, conductor_factors=factors, tan_d_factor=tan_d))

    diagnostics_case("diagnostics-headline", headline, best["design"])
    diagnostics_case("diagnostics-pla", pla, pla_design, (1.0, 1.3), 1.2)
    diagnostics_case("diagnostics-cascade", cascade, cascade_candidate["design"])
    diagnostics_case("diagnostics-fixed", fixed, candidates["fixed"][1]["design"], (2.0,), 1.5)
    diagnostics_case("diagnostics-invalid-zero-k", pla, pla_design, (0.0,))
    diagnostics_case("diagnostics-invalid-rough", pla, pla_design, (30.0,))
    diagnostics_case("diagnostics-invalid-tan-d", pla, pla_design, (1.1,), 100.0)
    diagnostics_case("diagnostics-invalid-negative-tan-d", pla, pla_design, (1.1,), -1.0)

    # tolerance_monte_carlo (small deterministic runs).
    def monte_carlo_case(name, spec, design, samples, errors, seed):
        run(name, "monte_carlo",
            {"spec": spec, "design": design, "samples": samples, "length_errors_mm": list(errors), "seed": seed},
            lambda: studio.tolerance_monte_carlo(spec, design, samples=samples, length_errors_mm=errors, seed=seed))

    monte_carlo_case("monte-carlo-headline", headline, best["design"], 12, (0.0, 0.05), 3)
    monte_carlo_case("monte-carlo-pla-blocks", pla, pla_design, 70, (0.1,), studio.MONTE_CARLO_SEED)
    monte_carlo_case("monte-carlo-cascade", cascade, cascade_candidate["design"], 5, (), 0)
    monte_carlo_case("monte-carlo-invalid-samples", pla, pla_design, 0, (), 1)
    monte_carlo_case("monte-carlo-invalid-error-high", pla, pla_design, 4, (1.5,), 1)
    monte_carlo_case("monte-carlo-invalid-error-low", pla, pla_design, 4, (-0.1,), 1)

    (out / "INDEX.json").write_text(json.dumps({"cases": index, "studio": studio.STUDIO_VERSION,
                                                "native_jobs": 0}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(index)}))


if __name__ == "__main__":
    main()
