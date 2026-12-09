"""Named variants of the material catalogue, the generated TypeScript module, and parity with every consumer.

The catalogue is the single material authority (SOL-005). Consumers that keep a retained historical number name
a variant of the base record; these tests prove each consumer's numbers equal the variant (or canonical record) it
is mapped to, so a drifted consumer number fails here instead of silently disagreeing with the catalogue.
"""
import copy
import importlib
import re
from pathlib import Path

import json

import pytest

from metaclaw_core import materials as M
from metaclaw_core.materials import typescript_module as T

REPOSITORY = Path(__file__).resolve().parents[4]
SITE_LIB = REPOSITORY / "demos/metaRayBan_antenna/site/lib"

# Every variant in the catalogue: (material id, variant name) -> (epsilon_r, mu_r, loss).
VARIANTS = {
    ("air", "simulation_common_seed_dry_air_20c"): (1.00059, 1.0, {"kind": "loss_tangent", "tan_delta": 0.0}),
    ("fr4_epoxy", "site_metamaterial_antenna_scene"): (4.3, 1.0, {"kind": "loss_tangent", "tan_delta": 0.02}),
    ("ro4350", "filterlib_ro4350b"): (3.66, 1.0, {"kind": "loss_tangent", "tan_delta": 0.0037}),
    ("pla", "filterlib_pla_2_45ghz"): (2.7, 1.0, {"kind": "loss_tangent", "tan_delta": 0.009}),
    ("pla", "site_metamaterial_antenna_scene"): (2.65, 1.0, {"kind": "loss_tangent", "tan_delta": 0.02}),
    ("copper", "simulation_common_seed_annealed_20c"): (1.0, 0.999991, {"kind": "conductivity", "sigma_s_m": 5.8e7}),
    ("sweat_film", "light"): (76.0, 1.0, {"kind": "conductivity", "sigma_s_m": 1.5}),
    ("sweat_film", "heavy"): (76.0, 1.0, {"kind": "conductivity", "sigma_s_m": 4.0}),
}
# Variants that are a level option of their record (HARP-054 sweat levels), not a retained historical number.
LEVEL_OPTIONS = {("sweat_film", "light"), ("sweat_film", "heavy")}

# Filter designer substrate id -> (catalogue id, variant or None for the canonical record).
FILTERLIB = {
    "ro4350b": ("ro4350", "filterlib_ro4350b"),
    "ro4003c": ("ro4003", None),
    "fr4": ("fr4_epoxy", None),
    "rt5880": ("rt5880", None),
    "pla": ("pla", "filterlib_pla_2_45ghz"),
}

# Simulation common-seed material id -> (catalogue id, variant or None). Seed materials that the catalogue has
# no record for (packaging, food, tissue and ITU building materials) are listed so a new one is noticed.
COMMON_SEED = {
    "air_dry_20c": ("air", "simulation_common_seed_dry_air_20c"),
    "copper_annealed_20c": ("copper", "simulation_common_seed_annealed_20c"),
    "fr4_generic_rf_estimate": ("fr4_epoxy", None),
}
COMMON_SEED_OUTSIDE_CATALOGUE = {
    "ldpe_plastic_bag_generic", "paper_cardboard_dry_generic", "water_rich_fruit_generic_2_45ghz",
    "human_body_tissue_generic_2_45ghz", "soda_lime_glass_itu_p2040_60ghz", "wood_itu_p2040_60ghz",
    "plasterboard_itu_p2040_60ghz",
}


def _numbers(material_id, variant=None):
    row = M.record(material_id, variant)
    return row["epsilon_r"], row["mu_r"], row["loss"]


def test_the_catalogue_carries_exactly_the_named_variants():
    found = {(ident, name) for ident in M.ids() for name in M.variants(ident)}
    assert found == set(VARIANTS)
    for (ident, name), numbers in VARIANTS.items():
        row = M.record(ident, name)
        assert _numbers(ident, name) == numbers
        assert row["variant"] == name and row["id"] == ident and row["provenance"].strip()
        assert ("Level option of" if (ident, name) in LEVEL_OPTIONS else "Retained historical value") in row["provenance"]


def test_canonical_records_are_unchanged_by_the_variants():
    assert _numbers("ro4350") == (3.66, 1.0, {"kind": "loss_tangent", "tan_delta": 0.004})
    assert _numbers("pla") == (2.7, 1.0, {"kind": "loss_tangent", "tan_delta": 0.01})
    assert _numbers("fr4_epoxy") == (4.4, 1.0, {"kind": "loss_tangent", "tan_delta": 0.02})
    assert all("variants" not in M.record(ident) for ident in M.ids())
    assert all("variants" not in row for row in M.catalogue()["materials"])
    assert sum("variants" in row for row in M.catalogue(with_variants=True)["materials"]) == 6
    assert _numbers("sweat_film") == (76.0, 1.0, {"kind": "conductivity", "sigma_s_m": 2.5})
    assert M.variants("sweat_film") == ["heavy", "light"]
    assert M.model_record("ro4350", "filterlib_ro4350b") == {"epsilon_r": 3.66, "mu_r": 1.0, "loss_tangent": 0.0037}
    assert M.variants("vacuum") == [] and M.variants("pla") == ["filterlib_pla_2_45ghz", "site_metamaterial_antenna_scene"]


def test_catalogue_record_copies_the_complete_source_without_changing_variant_selection():
    source = json.loads(M.PATH.read_text(encoding="utf-8"))["materials"]
    assert [M.catalogue_record(row["id"]) for row in source] == source
    full = M.catalogue_record("pla")
    full["variants"].clear()
    assert len(M.catalogue_record("pla")["variants"]) == 2
    assert "variants" not in M.record("pla")
    assert M.record("pla", "filterlib_pla_2_45ghz")["epsilon_r"] == 2.7
    with pytest.raises(M.MaterialError, match="unknown material"):
        M.catalogue_record("unknown")


def test_unknown_variants_are_refused_with_the_allowed_names():
    with pytest.raises(M.MaterialError, match="unknown variant 'nope' of pla; its variants are: filterlib_pla_2_45ghz, site"):
        M.record("pla", "nope")
    with pytest.raises(M.MaterialError, match="its variants are: none"):
        M.record("vacuum", "x")
    with pytest.raises(M.MaterialError, match="unknown material"):
        M.variants("unobtainium")


def test_parse_refuses_bad_variants():
    good = M.catalogue(with_variants=True)
    assert M.parse(good)
    pla = next(i for i, row in enumerate(good["materials"]) if row["id"] == "pla")

    def broken(change):
        document = copy.deepcopy(good)
        change(document["materials"][pla]["variants"])
        return document

    cases = (
        (lambda v: v.update({"Bad-Name": v["filterlib_pla_2_45ghz"]}), "bad variant name"),
        (lambda v: v["filterlib_pla_2_45ghz"].pop("provenance"), "exactly epsilon_r"),
        (lambda v: v["filterlib_pla_2_45ghz"].update(provenance=" "), "provenance is required"),
        (lambda v: v["filterlib_pla_2_45ghz"].update(epsilon_r=0.5), "at least 1.0"),
        (lambda v: v["filterlib_pla_2_45ghz"]["loss"].update(tan_delta=-1), "at least 0"),
        (lambda v: v["filterlib_pla_2_45ghz"].update(loss={"kind": "conductivity", "sigma_s_m": 1.0}), "as in the record"),
    )
    for change, text in cases:
        with pytest.raises(M.MaterialError, match=text):
            M.parse(broken(change))
    not_an_object = copy.deepcopy(good)
    not_an_object["materials"][pla]["variants"] = ["x"]
    with pytest.raises(M.MaterialError, match="variants must be an object"):
        M.parse(not_an_object)


def test_the_generated_typescript_module_is_current():
    if not SITE_LIB.is_dir():
        pytest.skip("the antenna site source is not in this checkout")
    assert T.is_current(), f"run `{T.COMMAND}` from python/"
    assert T.main(["--check"]) == 0
    text = T.OUTPUT.read_bytes().decode("utf-8")
    assert "\r" not in text and text.endswith("\n")
    assert text.startswith(f"// Generated by `{T.COMMAND}` from python/metaclaw_core/materials/catalogue.json; do not edit.\n")
    assert T.render(M.catalogue(with_variants=True)) == text


def test_the_check_reports_a_stale_module(tmp_path):
    stale = tmp_path / "catalogue.generated.ts"
    assert T.main(["--check", "--out", str(stale)]) == 1
    stale.write_text(T.expected().replace("tan_delta: 0.0037", "tan_delta: 0.004"), encoding="utf-8", newline="\n")
    assert T.main(["--check", "--out", str(stale)]) == 1
    stale.write_bytes(T.expected().encode("utf-8"))
    assert T.main(["--check", "--out", str(stale)]) == 0


def test_the_filter_designer_substrates_equal_their_catalogue_entries():
    try:
        substrates = importlib.import_module("simulation.filterlib.designer.substrates")
    except ImportError as error:
        pytest.skip(f"the filter designer is not importable here: {error}")
    rows = {row["id"]: row for row in substrates.list_substrates()}
    assert set(rows) == set(FILTERLIB), "a filter designer substrate has no catalogue mapping"
    for substrate, (ident, variant) in FILTERLIB.items():
        epsilon_r, mu_r, loss = _numbers(ident, variant)
        assert (rows[substrate]["eps_r"], rows[substrate]["tan_delta"]) == (epsilon_r, loss["tan_delta"]), substrate
        assert mu_r == 1.0
        assert rows[substrate]["conductivity_s_per_m"] == M.record("copper")["loss"]["sigma_s_m"], substrate


def test_the_simulation_common_seed_equals_its_catalogue_entries():
    try:
        seed = importlib.import_module("simulation.materials.common_seed")
    except ImportError as error:
        pytest.skip(f"the simulation material seed is not importable here: {error}")
    rows = {row["id"]: row["em"] for row in seed.common_material_seed_payload()["materials"]}
    assert set(rows) == set(COMMON_SEED) | COMMON_SEED_OUTSIDE_CATALOGUE
    for seed_id, (ident, variant) in COMMON_SEED.items():
        em, (epsilon_r, mu_r, loss) = rows[seed_id], _numbers(ident, variant)
        assert em["epsilon_r"]["value"] == epsilon_r, seed_id
        assert em.get("mu_r", {"value": 1.0})["value"] == mu_r, seed_id
        if loss["kind"] == "conductivity":
            assert em["conductivity"]["value"] == loss["sigma_s_m"], seed_id
        elif "loss_tangent" in em:
            assert em["loss_tangent"]["value"] == loss["tan_delta"], seed_id
        else:  # a lossless dielectric written as zero conductivity
            assert em["conductivity"]["value"] == 0.0 and loss["tan_delta"] == 0.0, seed_id


def test_the_antenna_scene_names_its_variants_and_carries_no_numbers():
    path = SITE_LIB / "antenna-scene.ts"
    if not path.is_file():
        pytest.skip("the antenna site source is not in this checkout")
    text = path.read_text(encoding="utf-8")
    line = next(row for row in text.splitlines() if row.strip().startswith("materials: [{ id: 'fr4'"))
    assert re.findall(r"catalogueDielectric\('([a-z0-9_]+)', '([a-z0-9_]+)'\)", line) == [
        ("fr4_epoxy", "site_metamaterial_antenna_scene"), ("pla", "site_metamaterial_antenna_scene")]
    # studioDraftScene keeps mu_r 1 for its user-authored substrate and plastic: a scene contract, not a table value.
    assert not re.search(r"(epsilon_r|tan_delta|sigma_s_m): [-+.0-9]", text)
