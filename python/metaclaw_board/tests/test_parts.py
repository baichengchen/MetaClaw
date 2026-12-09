"""Strict literal and manufacturer decoding, with explicit source provenance."""
from pathlib import Path

import pytest

from metaclaw_board.board import Board
from metaclaw_board.parts import decode_part, parts
from metaclaw_board.stackup import parse_value


@pytest.mark.parametrize("text,kind,value", [
    ("10nH", "L", 1e-8), ("2.2p", "C", 2.2e-12), ("4k7", "R", 4700),
    ("4R7", "R", 4.7), ("0R", "R", 0), ("R47", "R", .47),
    ("1.2 pF", "C", 1.2e-12), ("100n/16V", "C", 1e-7),
    ("1M", "R", 1e6), ("1m", "R", 1e-3), ("49.9 ohm", "R", 49.9),
    ("1 µF", "C", 1e-6), ("1 μF", "C", 1e-6), ("4n7F", "C", 4.7e-9),
    (".25H", "L", .25), ("1e-12F", "C", 1e-12), ("0F", "C", 0),
])
def test_strict_values(text, kind, value):
    assert parse_value(text, kind) == pytest.approx(value)
    assert parse_value(text) == pytest.approx(value)


@pytest.mark.parametrize("text", [
    "885012206046", "12V MAX.", "3.3V", "100", "0", "1.2", "1e3",
    "CRCW060349R9FKEA", "GRM033R61C104KE84D", "ATC530Z104KT10T",
    "10nH junk", "10nH DNP", "100n/16V/more", "100n/garbage", "1 0nF",
    "-4R7", "NaNF", "infH", "1e9999F", "1e-9999F", "1e-9999999F", "DNP", "DNF", "NP", "NC", "-", "", None, 123,
])
def test_refuse_non_values(text):
    assert parse_value(text) is None


@pytest.mark.parametrize("text,kind", [("1uF", "R"), ("1nH", "C"), ("1R", "L"), ("1ohm", "C"), ("1RF", "R")])
def test_refuse_wrong_kind(text, kind):
    assert parse_value(text, kind) is None


@pytest.mark.parametrize("text,reference,value,unit,family,package", [
    ("CRCW060349R9FKEA", "R1", 49.9, "ohm", "CRCW", "0603"),
    ("CRCW0603102RFKEA", "R1", 102, "ohm", "CRCW", "0603"),
    ("CRCW060318R0JNEA", "R1", 18, "ohm", "CRCW", "0603"),
    ("CRCW060318R2FKEA", "R1", 18.2, "ohm", "CRCW", "0603"),
    ("CRCW06031K00JNEA", "R1", 1000, "ohm", "CRCW", "0603"),
    ("CRCW0603330RJNEA", "R1", 330, "ohm", "CRCW", "0603"),
    ("CRCW060333R0JNEA", "R1", 33, "ohm", "CRCW", "0603"),
    ("CRCW06033R30JNEA", "R1", 3.3, "ohm", "CRCW", "0603"),
    ("CRCW060368R1FKEA", "R1", 68.1, "ohm", "CRCW", "0603"),
    ("CRCW06030000Z0EA", "R1", 0, "ohm", "CRCW", "0603"),
    ("CRCW02010000Z0ED", "R1", 0, "ohm", "CRCW", "0201"),
    ("GRM033R61C104KE84D", "C1", 100e-9, "F", "GRM", "0201"),
    ("GRM155R61E105KA12D", "C1", 1e-6, "F", "GRM", "0402"),
    ("GRM188R61A106KAALD", "C1", 10e-6, "F", "GRM", "0603"),
    ("ATC530Z104KT10T", "C1", 100e-9, "F", "ATC530Z", "0201"),
    ("530Z104KT10T", "C1", 100e-9, "F", "ATC530Z", "0201"),
    ("CGA3E3X7R1E474K080AB", "C1", 470e-9, "F", "CGA", "0603"),
])
def test_manufacturer_codes(text, reference, value, unit, family, package):
    row = decode_part(text, reference)
    assert row["value_si"] == pytest.approx(value)
    assert row["source"] == "part_number" and row["source_text"] == text
    assert row["unit"] == unit and row["family"] == family
    assert row["package"]["code"] == package and row["source_url"].startswith("https://")
    if family == "CGA":
        assert row["manufacturer"] == "TDK"


@pytest.mark.parametrize("value,reference", [
    ("885012006012", "C1"), ("885012206036", "C1"), ("885012206046", "C1"),
    ("885012206052", "C1"), ("885012206070", "C1"), ("12V MAX.", "J9"),
    ("CRCW060349R9FKEA", "C1"), ("GRM033R61C104KE84D", "R1"),
    ("CRCW06030000FKEA", "R1"), ("CRCW06031234FKEA", "R1"),
    ("ATC530Z999KT10T", "C1"), ("CRCW060349R9FKEAjunk", "R1"),
    ("CWX813-100.0M", "Y1"), ("LTST-C190GKT", "D1"), ("LMX2820", "U1"),
])
def test_unknown_is_not_a_model(value, reference):
    row = decode_part(value, reference)
    assert row["source"] == "unknown" and row["value_si"] is None
    assert row["limitations"] and row["source_url"] is None


def test_board_value_takes_priority_and_properties_preserve_provenance(tmp_path):
    path = tmp_path / "parts.kicad_pcb"
    path.write_text('''(kicad_pcb (version 20240108)
      (footprint "R_0603" (layer "F.Cu") (at 0 0) (uuid "first")
        (property "Reference" "R1") (property "Value" "10k")
        (property "MPN" "CRCW060349R9FKEA")
        (pad "1" smd rect (at -0.8 0) (size 0.9 1) (layers "F.Cu"))
        (pad "2" smd rect (at 0.8 0) (size 0.9 1) (layers "F.Cu")))
      (footprint "C_0201" (layer "F.Cu") (at 3 0) (uuid "second")
        (property "Reference" "C1") (property "Value" "unknown")
        (property "Manufacturer Part Number" "GRM033R61C104KE84D")
        (pad "1" smd rect (at -0.33 0) (size 0.42 0.46) (layers "F.Cu"))
        (pad "2" smd rect (at 0.33 0) (size 0.42 0.46) (layers "F.Cu")))
      (footprint "C_0201" (layer "F.Cu") (at 6 0) (uuid "third")
        (property "Reference" "C2") (property "Value" "885012206046")))''', encoding="utf-8")
    rows = parts(Board(path))
    assert [row["id"] for row in rows] == ["first", "second", "third"]
    assert rows[0]["value_si"] == 10000 and rows[0]["source"] == "board_value"
    assert rows[1]["value_si"] == pytest.approx(100e-9)
    assert rows[1]["source_field"] == "MPN" and rows[1]["value"] == "unknown"
    assert rows[1]["package_check"]["status"] == "plausible"
    assert rows[2]["source"] == "unknown" and rows[2]["value_si"] is None
    board = Board(path)
    board.footprints[1].pads[1].x = 100
    assert parts(board)[1]["package_check"]["status"] == "mismatch"


def test_real_board_parts_when_available():
    path = Path("D:/GitHub/metaclaw-board-kit/work/lmx2820/LMX2820.kicad_pcb")
    if not path.is_file():
        pytest.skip("Read-only LMX2820 source board is absent; it is never copied into this repository")
    rows = parts(Board(path))
    by_ref = {row["reference"]: row for row in rows}
    assert len(rows) == 127
    assert by_ref["C35"]["value_si"] == pytest.approx(100e-9)
    assert by_ref["R13"]["value_si"] == 102
    assert by_ref["C29"]["manufacturer"] == "TDK"
    assert by_ref["C29"]["value_si"] == pytest.approx(470e-9)
    assert all(row["source"] == "part_number" for row in rows if row["value"].startswith(("CRCW", "GRM", "ATC", "CGA")))
    assert all(row["source"] == "unknown" for row in rows if row["value"].startswith("885012"))
    assert all(row["package_check"]["status"] == "plausible" for row in rows if row["package_check"])
