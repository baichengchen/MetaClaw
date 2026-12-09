"""Canonical host imports must work without the historical flat module root."""
import json
from pathlib import Path
import subprocess
import sys

import pytest


ISOLATED_PROBE = r'''
import hashlib, importlib, json, sys
from pathlib import Path
from metaclaw_core import yaml_io
output = Path(sys.argv[2]); output.mkdir(parents=True, exist_ok=True)
prefix = "simulation." if sys.argv[3] == "canonical" else ""
builder = importlib.import_module(prefix + "simir.design_builders")
filters = importlib.import_module(prefix + "filterlib.canonical_hfss")
realization = importlib.import_module(prefix + "filterlib.realization")
synthesis = importlib.import_module(prefix + "filterlib.synthesis")
spec = importlib.import_module(prefix + "filterlib.spec").FilterSpec(
    f0_hz=2.44e9, bw_hz=200e6, order=4, return_loss_db=20,
    tx_zeros=[-1.8, 1.8], substrate=dict(realization.DEFAULT_SUBSTRATE))
matrix = synthesis.rotate_to_folded(synthesis.transversal_matrix(
    synthesis.generalized_chebyshev(spec.order, spec.return_loss_db, spec.tx_zeros)))
geometry = realization.design_open_loop_filter(spec, matrix)
geometry.pop("design_log"); geometry.pop("couplings")
docs = {
    "filter": filters.build_filter_simir(geometry, conductor_model="ideal_pec_sheet", sweep_points=9,
        created_at="2026-09-08T00:00:00Z")["simir"],
    "unit_cell": builder.build_hollow_cube_unit_cell(dict(frequency_ghz=77, edge_lambda=.5,
        void_lambda=.25, pitch_lambda=.6, material_name="PLA", eps_r=2.55,
        loss_tangent=.01, sweep_points=9), created_at="2026-09-08T00:00:00Z")["simir"],
}
adapter = importlib.import_module(prefix + "adapters.hfss_adapter").HfssPyaedtAdapter()
# The new native design host is a canonical-only API even when callers retain
# the old flat SimIR builder surface.
native = importlib.import_module("simulation.adapters.hfss_construction.canonical_design")
if prefix:
    # Import the actual host/campaign preparation closure, without running its
    # license or native operation. No tests or Flask composition are imported.
    import metaclaw_hfss.runtime.design_host
    import metaclaw_hfss.runtime.design_campaign
results = {}
for name, doc in docs.items():
    native.validate_design(doc, rebuild=True)
    assessment = adapter.assess(doc)
    assert assessment.compatible, [x.to_dict() for x in assessment.losses if str(x.severity.value) == "error"]
    translated = adapter.translate(doc, output / name)
    assert translated.success, translated.to_dict()
    source = output / name / "run_hfss.py"
    compile(source.read_text(encoding="utf-8"), str(source), "exec")
    retained = yaml_io.loads((output / name / "simir_input.yaml").read_bytes())
    assert retained == doc
    native.validate_design(retained, rebuild=True)
    results[name] = {"nodes": len(doc["nodes"]), "compatible": True, "translated": True,
                     "sweepPoints": doc["studies"][0]["sweeps"][0]["points"],
                     "runnerSha256": hashlib.sha256(source.read_bytes()).hexdigest()}
if prefix:
    assert not {"materials", "adapters", "simir"}.intersection(sys.modules), "Flat import leaked into canonical host"
assert "ansys.aedt.core" not in sys.modules, "Native PyAEDT imported during structural probe"
print(json.dumps({"passed": True, "mode": sys.argv[3], "nativeExecution": False,
                  "cases": results}, sort_keys=True))
'''


@pytest.mark.parametrize("mode", ["canonical", "legacy"])
def test_fresh_interpreter_rebuilds_and_translates_both_designs(tmp_path, mode):
    root = Path(__file__).resolve().parents[2]
    paths = [str(root / "python")]
    if mode == "legacy":
        paths.insert(0, str(root / "python/simulation"))
    script = "import sys; sys.path[:0]=" + repr(paths) + "\n" + ISOLATED_PROBE
    result = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(root), str(tmp_path), mode],
        cwd=tmp_path, capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report["passed"] is True
    assert report["nativeExecution"] is False
    assert report["cases"]["filter"]["nodes"] == 30
    assert all(row["sweepPoints"] == 9 for row in report["cases"].values())


def test_canonical_verification_phase_precedes_profile_work(tmp_path, monkeypatch):
    from simulation.modules.hfss_simir_integration import HfssSimirEngineBackend
    from simulation.simir.design_builders import build_hollow_cube_unit_cell
    from metaclaw_hfss.runtime import design_host
    doc = build_hollow_cube_unit_cell(dict(frequency_ghz=77, edge_lambda=.5, void_lambda=.25,
        pitch_lambda=.6, material_name="PLA", eps_r=2.55, loss_tangent=.01),
        created_at="2026-09-08T00:00:00Z")["simir"]
    events = []
    def no_launch(*args, **kwargs):
        assert events == [("Verifying HFSS runtime",
            "Checking the registered Python profile and exact design input before any license checkout or native launch.", 0.0)]
        return {"success": False, "stage": "fixture_no_launch"}
    monkeypatch.setattr(design_host, "run_registered_or_pinned", no_launch)
    backend = HfssSimirEngineBackend(reports_root=tmp_path)
    result = backend.simulate_skill("direct_request", {"simir": doc, "allow_launch": True},
        lambda _: None, lambda *event: events.append(event))
    assert result["stage"] == "fixture_no_launch"
