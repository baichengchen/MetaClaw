"""The shared material catalogue: parsing, lookup, solid-model records and parity with the antenna page."""
import copy
import json
import re
from pathlib import Path

import pytest

from metaclaw_core import materials as M

LIBRARY = Path(__file__).resolve().parents[4] / "demos/metaRayBan_antenna/site/lib/antenna-hfss/material-library.ts"
_TEXT = r"'((?:[^'\\]|\\.)*)'"
_NUMBER = r"([-+0-9.eE]+)"
ROW = re.compile(r"\{ id: " + _TEXT + r", label: " + _TEXT + r", category: " + _TEXT + r", epsilon_r: " + _NUMBER
                 + r", mu_r: " + _NUMBER + r", loss: \{ kind: " + _TEXT + r", (tan_delta|sigma_s_m): " + _NUMBER
                 + r" \}, source: " + _TEXT + r" \},")


def test_catalogue_parses_with_unique_ids():
    document = M.catalogue()
    rows = M.parse(document)
    ids = [r["id"] for r in rows]
    assert document["schema"] == M.SCHEMA and len(ids) == len(set(ids)) >= 16
    assert M.ids() == ids and "pec" in ids and "copper" in M.ids("conductor")
    assert all(M.record(i)["category"] == "dielectric" for i in M.ids("dielectric"))
    with pytest.raises(M.MaterialError):
        M.ids("metal")


def test_parse_refuses_bad_documents():
    good = M.catalogue()
    duplicate = copy.deepcopy(good)
    duplicate["materials"].append(copy.deepcopy(duplicate["materials"][0]))
    shared_name = copy.deepcopy(good)
    shared_name["materials"][1]["aliases"] = ["FR-4"]
    negative = copy.deepcopy(good)
    negative["materials"][2]["loss"]["tan_delta"] = -1
    for bad, text in ((duplicate, "duplicate material id"), (shared_name, "also names"), (negative, "at least 0"),
                      ({"schema": "x"}, "expected a"), ({"schema": M.SCHEMA, "materials": []}, "no materials")):
        with pytest.raises(M.MaterialError, match=text):
            M.parse(bad)


def test_resolve_ids_labels_and_aliases():
    assert M.resolve("ro4350") == "ro4350"
    assert M.resolve("Rogers RO4350 (tm)") == "ro4350"
    assert M.resolve("RO4350B") == "ro4350"
    assert M.resolve("fr-4") == "fr4_epoxy" and M.resolve("PTFE") == "teflon" and M.resolve("Cu") == "copper"
    assert M.resolve("unobtainium") is None and M.resolve(4) is None


def test_model_record_and_refusals():
    assert M.model_record("copper") == {"epsilon_r": 1.0, "mu_r": 1.0, "conductivity_s_m": 5.8e7}
    assert M.model_record("ro4350") == {"epsilon_r": 3.66, "mu_r": 1.0, "loss_tangent": 0.004}
    with pytest.raises(M.MaterialError, match="ideal conductor"):
        M.model_record("pec")
    with pytest.raises(M.MaterialError, match=r"unknown material 'nope'; the catalogue has: vacuum, air"):
        M.record("nope")
    assert M.line("ro4350") == "ro4350 (Rogers RO4350 (tm), dielectric): eps_r 3.66, loss tangent 0.004"
    assert M.line("pec").endswith("ideal conductor")


def test_records_are_copies():
    row = M.record("copper")
    row["epsilon_r"] = 99
    assert M.record("copper")["epsilon_r"] == 1.0


def test_the_antenna_page_library_reads_the_generated_catalogue():
    """The page's library carries no numbers of its own: it maps the generated catalogue module."""
    if not LIBRARY.is_file():
        pytest.skip("the antenna site source is not in this checkout")
    text = LIBRARY.read_text(encoding="utf-8")
    block = text[text.index("ANTENNA_MATERIAL_LIBRARY"):text.index("});", text.index("ANTENNA_MATERIAL_LIBRARY"))]
    assert "from '../materials/catalogue.generated'" in text and "MATERIAL_CATALOGUE.flatMap" in block
    assert not ROW.findall(block) and "{ id: '" not in block
    assert not re.search(r"(epsilon_r|mu_r|tan_delta|sigma_s_m): [-+.0-9]", block)
