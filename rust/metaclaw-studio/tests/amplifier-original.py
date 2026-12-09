"""Read-only original project/layout compatibility; never probes or runs a solver."""
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "python"))
from metaclaw_core.rfic_amplifier_contract import validate_project
from metaclaw_solvers.rfic_amplifier.layout import resolve_layout, resolve_candidate_layout

directory = Path(sys.argv[1])
reference = json.loads((root / "rust/metaclaw-studio/src/amplifier/assets/reference.json").read_text(encoding="utf-8"))
work = json.loads((directory / "rust-amplifier-work.json").read_text(encoding="utf-8"))
validate_project(work["project"], reference)
actual = json.loads((directory / "rust-amplifier-source-layout.json").read_text(encoding="utf-8"))
assert actual == resolve_layout(work["project"]["physical_parameters"])
candidate = json.loads((directory / "rust-amplifier-routed-candidate.json").read_text(encoding="utf-8"))
assert candidate == resolve_candidate_layout()
print(json.dumps({"passed": True, "checks": ["original source project admission", "complete source layout equals original regeneration", "complete separate routed candidate equals original source"], "native_launches": 0}))
