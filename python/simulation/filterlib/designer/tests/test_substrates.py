"""Tests for the filter designer substrates library and alias resolver."""
import pytest

from simulation.filterlib.designer.contracts import Substrate
from simulation.filterlib.designer.substrates import list_substrates, lookup


def test_lookup_ro4350b_aliases():
    for alias in ["RO4350B", "ro4350", "Rogers 4350B", "ro-4350b", "4350B"]:
        res = lookup(alias)
        assert res is not None, f"Failed to resolve alias {alias}"
        sub, notes = res
        assert isinstance(sub, Substrate)
        assert sub.id == "ro4350b"
        assert sub.eps_r == pytest.approx(3.66)
        assert sub.tan_delta == pytest.approx(0.0037)
        assert sub.height_m == pytest.approx(0.762e-3)
        assert sub.source == "library:ro4350b"


def test_lookup_fr4_and_dispersion_note():
    for alias in ["FR-4", "FR4", "fr 4", "fr-4 standard"]:
        res = lookup(alias)
        assert res is not None
        sub, notes = res
        assert sub.id == "fr4"
        assert sub.eps_r == pytest.approx(4.4)
        assert sub.tan_delta == pytest.approx(0.02)
        assert sub.height_m == pytest.approx(1.6e-3)
        # Check dispersion warning is included in notes
        assert any("FR-4 dispersion and loss warning" in n for n in notes)


def test_lookup_ro4003c():
    for alias in ["RO4003C", "ro4003", "Rogers 4003C"]:
        res = lookup(alias)
        assert res is not None
        sub, _ = res
        assert sub.id == "ro4003c"
        assert sub.eps_r == pytest.approx(3.55)
        assert sub.tan_delta == pytest.approx(0.0027)


def test_lookup_rt5880():
    for alias in ["RT/duroid 5880", "rt5880", "rt duroid 5880", "5880"]:
        res = lookup(alias)
        assert res is not None
        sub, _ = res
        assert sub.id == "rt5880"
        assert sub.eps_r == pytest.approx(2.20)
        assert sub.tan_delta == pytest.approx(0.0009)


def test_lookup_pla():
    for alias in ["PLA", "3D-printed PLA", "pla plastic"]:
        res = lookup(alias)
        assert res is not None
        sub, _ = res
        assert sub.id == "pla"
        assert sub.eps_r == pytest.approx(2.70)
        assert sub.tan_delta == pytest.approx(0.009)
        assert sub.height_m == pytest.approx(1.0e-3)


def test_lookup_unknown_returns_none_never_silent_default():
    assert lookup("unknown_material") is None
    assert lookup("Arlon 25N") is None
    assert lookup("") is None


def test_lookup_catalog_vs_non_catalog_height():
    # 0.508 mm is in RO4350B standard catalog
    res_cat = lookup("ro4350b", 0.508e-3)
    assert res_cat is not None
    sub_cat, notes_cat = res_cat
    assert sub_cat.height_m == pytest.approx(0.508e-3)
    assert any("catalog thickness" in n for n in notes_cat)

    # 0.8 mm is NOT in RO4350B catalog, but allowed as user stated value
    res_user = lookup("ro4350b", 0.8e-3)
    assert res_user is not None
    sub_user, notes_user = res_user
    assert sub_user.height_m == pytest.approx(0.8e-3)
    assert any("non-catalog height" in n for n in notes_user)


def test_list_substrates():
    catalog = list_substrates()
    assert len(catalog) == 5
    ids = [entry["id"] for entry in catalog]
    assert "ro4350b" in ids
    assert "ro4003c" in ids
    assert "fr4" in ids
    assert "rt5880" in ids
    assert "pla" in ids
