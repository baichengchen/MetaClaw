"""No-launch check: the sealed model-preparation snapshot carries its import closure.

ADP-009 (2026-12-02): four MetaHawk finite guard preparations failed natively with
"No module named 'hfss_construction.quantities'" because staged modules import the
shared quantity parser that the snapshot did not carry.
"""
from pathlib import Path
import re

from simulation.adapters.hfss_construction import model_preparation_cli as cli

PACKAGE = Path(cli.__file__).resolve().parent
# Function-level imports on routes that model preparation never executes
# (cold batch worker body, saved length-mesh skin check, legacy backend loader).
NOT_ON_PREPARATION_ROUTE = {"batch_worker", "mesh_operations:antenna_skin_mesh",
                            "model_preparation_geometry:backend", "__init__:workflow"}


def _relative_imports(text):
    names = set(re.findall(r"^\s*from \.([a-z_0-9]+) import", text, re.M))
    for group in re.findall(r"^\s*from \. import ([a-z_0-9, ]+)$", text, re.M):
        names |= {part.strip().split(" ")[0] for part in group.split(",") if part.strip()}
    return names


def test_staged_preparation_modules_import_only_staged_siblings():
    staged = {name[:-3] for name in cli.MODULE_NAMES} | {"data_protocol", "batch_bootstrap", "__init__"}
    missing = []
    for module in sorted(staged):
        if module in NOT_ON_PREPARATION_ROUTE:
            continue
        path = PACKAGE / f"{module}.py"
        for dependency in sorted(_relative_imports(path.read_text(encoding="utf-8")) - staged):
            if f"{module}:{dependency}" not in NOT_ON_PREPARATION_ROUTE:
                missing.append(f"{module} -> {dependency}")
    assert missing == []


def test_quantity_parser_is_staged():
    assert "quantities.py" in cli.MODULE_NAMES


def test_process_scan_is_staged():
    assert "process_scan.py" in cli.MODULE_NAMES
