"""Tests for the filter designer physical quantity units module."""
import pytest

from simulation.filterlib.designer.contracts import ContractError
from simulation.filterlib.designer.units import format_quantity, parse_quantity


def test_parse_frequency():
    assert parse_quantity("5.8 GHz", "frequency") == pytest.approx(5.8e9)
    assert parse_quantity("5.8GHz", "frequency") == pytest.approx(5.8e9)
    assert parse_quantity("200 MHz", "frequency") == pytest.approx(200.0e6)
    assert parse_quantity("10 kHz", "frequency") == pytest.approx(10.0e3)
    assert parse_quantity("60 GHz", "frequency") == pytest.approx(60.0e9)
    assert parse_quantity("1.5 THz", "frequency") == pytest.approx(1.5e12)
    assert parse_quantity("50 Hz", "frequency") == pytest.approx(50.0)


def test_parse_frequency_rejects_ambiguity_and_missing_unit():
    # Comma decimal separator is ambiguous
    with pytest.raises(ContractError, match="comma"):
        parse_quantity("5,8 GHz", "frequency")

    # Missing unit
    with pytest.raises(ContractError, match="Missing unit"):
        parse_quantity("5.8", "frequency")

    # Unknown unit
    with pytest.raises(ContractError, match="Unknown frequency unit"):
        parse_quantity("5.8 Furlongs", "frequency")

    # Non-positive frequency
    with pytest.raises(ContractError, match="strictly positive"):
        parse_quantity("-5.8 GHz", "frequency")
    with pytest.raises(ContractError, match="strictly positive"):
        parse_quantity("0 Hz", "frequency")


def test_parse_length():
    assert parse_quantity("0.8 mm", "length") == pytest.approx(0.8e-3)
    assert parse_quantity("0.762mm", "length") == pytest.approx(0.762e-3)
    assert parse_quantity("35 um", "length") == pytest.approx(35.0e-6)
    assert parse_quantity("35 µm", "length") == pytest.approx(35.0e-6)
    assert parse_quantity("20 mil", "length") == pytest.approx(20 * 25.4e-6)
    assert parse_quantity("50 thou", "length") == pytest.approx(50 * 25.4e-6)
    assert parse_quantity("1 in", "length") == pytest.approx(0.0254)
    assert parse_quantity('0.5"', "length") == pytest.approx(0.5 * 0.0254)
    assert parse_quantity("0.02 m", "length") == pytest.approx(0.02)


def test_parse_length_rejects():
    with pytest.raises(ContractError, match="Missing unit"):
        parse_quantity("20", "length")
    with pytest.raises(ContractError, match="comma"):
        parse_quantity("0,762 mm", "length")
    with pytest.raises(ContractError, match="strictly positive"):
        parse_quantity("-1 mm", "length")


def test_parse_impedance():
    assert parse_quantity("50 ohm", "impedance") == pytest.approx(50.0)
    assert parse_quantity("50 ohms", "impedance") == pytest.approx(50.0)
    assert parse_quantity("50 Ω", "impedance") == pytest.approx(50.0)
    assert parse_quantity("75", "impedance") == pytest.approx(75.0)

    with pytest.raises(ContractError, match="strictly positive"):
        parse_quantity("-50 ohm", "impedance")
    with pytest.raises(ContractError, match="Unknown impedance unit"):
        parse_quantity("50 V", "impedance")


def test_parse_db():
    assert parse_quantity("15 dB", "db") == pytest.approx(15.0)
    assert parse_quantity("0.5 dB", "db") == pytest.approx(0.5)
    assert parse_quantity("-15 dB", "db") == pytest.approx(-15.0)
    assert parse_quantity("20", "db") == pytest.approx(20.0)

    with pytest.raises(ContractError, match="comma"):
        parse_quantity("0,5 dB", "db")


def test_parse_time():
    assert parse_quantity("0.1 ns", "time") == pytest.approx(0.1e-9)
    assert parse_quantity("100 ps", "time") == pytest.approx(100.0e-12)
    assert parse_quantity("5 us", "time") == pytest.approx(5.0e-6)
    assert parse_quantity("5 µs", "time") == pytest.approx(5.0e-6)
    assert parse_quantity("10 ms", "time") == pytest.approx(10.0e-3)
    assert parse_quantity("1 s", "time") == pytest.approx(1.0)

    with pytest.raises(ContractError, match="Missing unit"):
        parse_quantity("0.1", "time")
    with pytest.raises(ContractError, match="cannot be negative"):
        parse_quantity("-1 ns", "time")


def test_parse_area():
    assert parse_quantity("400 mm²", "area") == pytest.approx(400.0e-6)
    assert parse_quantity("400 mm^2", "area") == pytest.approx(400.0e-6)
    assert parse_quantity("4 cm²", "area") == pytest.approx(4.0e-4)
    assert parse_quantity("0.01 m²", "area") == pytest.approx(0.01)

    # Dimension expressions
    assert parse_quantity("20x20 mm", "area") == pytest.approx(400.0e-6)
    assert parse_quantity("20 x 10 mm", "area") == pytest.approx(200.0e-6)
    assert parse_quantity("20mm x 10mm", "area") == pytest.approx(200.0e-6)
    assert parse_quantity("2 x 1 in", "area") == pytest.approx(2 * (0.0254 ** 2))

    with pytest.raises(ContractError, match="Missing units"):
        parse_quantity("20x20", "area")
    with pytest.raises(ContractError, match="comma"):
        parse_quantity("20,5 x 10 mm", "area")


def test_format_quantity():
    assert "GHz" in format_quantity(5.8e9, "frequency")
    assert "MHz" in format_quantity(200e6, "frequency")
    assert "mm" in format_quantity(0.762e-3, "length")
    assert "µm" in format_quantity(35e-6, "length")
    assert "Ω" in format_quantity(50.0, "impedance")
    assert "dB" in format_quantity(15.0, "db")
    assert "ns" in format_quantity(1.5e-9, "time")
    assert "ps" in format_quantity(100e-12, "time")
    assert "mm²" in format_quantity(400e-6, "area")
