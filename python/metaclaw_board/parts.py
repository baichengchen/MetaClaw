"""Nominal passive values from board text and explicitly supported part codes.

This is not a BOM lookup service or a component model. Decoded nominal values
carry their source; unknown values remain unknown and never imply open/short.
The rules below follow these manufacturer references (reviewed 2026-11-12):

* https://www.vishay.com/docs/20035/dcrcwe3.pdf (part number table, page 3)
* https://www.vishay.com/docs/20052/crcw0201e3.pdf (0201 part number table)
* https://search.murata.co.jp/Ceramy/image/img/A01X/G101/ENG/GRM033R61C104KE84-01.pdf
* https://product.tdk.com/en/search/capacitor/ceramic/mlcc/info?part_no=CGA3E3X7R1E474K080AB
* https://rfs.kyocera-avx.com/userFiles/uploads/pdfs/530z.pdf

CGA is a TDK family, not a Murata family. The 885012... catalogue order codes
are deliberately not interpreted numerically or assigned guessed table values.
"""
from __future__ import annotations

import math
import re

from .stackup import parse_value


_SOURCES = {
    "CRCW": "https://www.vishay.com/docs/20035/dcrcwe3.pdf",
    "CRCW0201": "https://www.vishay.com/docs/20052/crcw0201e3.pdf",
    "GRM": "https://search.murata.co.jp/Ceramy/image/img/A01X/G101/ENG/GRM033R61C104KE84-01.pdf",
    "CGA": "https://product.tdk.com/en/search/capacitor/ceramic/mlcc/info?part_no=CGA3E3X7R1E474K080AB",
    "ATC530Z": "https://rfs.kyocera-avx.com/userFiles/uploads/pdfs/530z.pdf",
}
_SIZES = {"0201": (0.6, 0.3), "0402": (1.0, 0.5), "0603": (1.6, 0.8),
          "0805": (2.0, 1.25), "1206": (3.2, 1.6), "1210": (3.2, 2.5),
          "1218": (3.2, 4.6), "2010": (5.0, 2.5), "2512": (6.3, 3.2)}
_GRM_SIZES = {"03": "0201", "15": "0402", "18": "0603", "21": "0805", "31": "1206", "32": "1210"}
_UNITS = {"R": "ohm", "C": "F", "L": "H"}


def _kind(reference):
    match = re.match(r"^([RCL])\d", reference or "", re.IGNORECASE)
    return match.group(1).upper() if match else None


def _package(code):
    size = _SIZES.get(code)
    return {"code": code, "system": "imperial", "body_mm": list(size) if size else None}


def _capacitance(code):
    """Manufacturer's three-position nominal code, expressed in pF."""
    if re.fullmatch(r"\d{3}", code):
        return int(code[:2]) * 10 ** int(code[2]) * 1e-12
    if re.fullmatch(r"\dR\d", code):
        return float(code.replace("R", ".")) * 1e-12
    return None


def _part_number(text):
    """Return only records admitted by a complete supported ordering pattern."""
    match = re.fullmatch(r"CRCW(\d{4})([0-9RKM]{4})([FJZ])([KNX0])(E[A-Z])", text)
    if match and match[1] in _SIZES:
        size, code, tolerance, tcr, _ = match.groups()
        if code == "0000" and (tolerance, tcr) == ("Z", "0"):
            value = 0.0
        elif tolerance != "Z" and tcr != "0" and sum(code.count(x) for x in "RKM") == 1:
            value = parse_value(code, "R")
        else:
            return None
        if value is not None:
            return value, "R", "Vishay", "CRCW", _package(size), _SOURCES["CRCW0201" if size == "0201" else "CRCW"]
    match = re.fullmatch(r"GRM(\d{2})[A-Z0-9][A-Z0-9]{2}[A-Z0-9]{2}([0-9R]{3})[BCDFGJKM][A-Z0-9]{3}[A-Z]", text)
    if match and match[1] in _GRM_SIZES:
        value = _capacitance(match[2])
        if value is not None:
            return value, "C", "Murata", "GRM", _package(_GRM_SIZES[match[1]]), _SOURCES["GRM"]
    # This is the CGA3 ordering form present on the board. Do not guess other
    # CGA generations/positions by finding any three digits in their strings.
    match = re.fullmatch(r"CGA3[A-Z0-9]{2}(?:X[578][RST]|C0G)[A-Z0-9]{2}([0-9R]{3})[BCDFGJKM]\d{3}[A-Z]{2}", text)
    if match:
        value = _capacitance(match[1])
        if value is not None:
            return value, "C", "TDK", "CGA", _package("0603"), _SOURCES["CGA"]
    # The published 530Z is specifically a 100 nF / 10 V part; other numeric
    # codes do not become supported products merely by matching the layout.
    if text in ("ATC530Z104KT10T", "530Z104KT10T"):
        return 100e-9, "C", "KYOCERA AVX / ATC", "ATC530Z", _package("0201"), _SOURCES["ATC530Z"]
    return None


def decode_part(value, reference="", part_number=None):
    """Decode a board Value first, then its supported manufacturer part number.

    ``part_number`` may come from an explicit footprint MPN property. It does
    not override a valid Value. R/C/L reference prefixes constrain the type;
    connectors and ICs are never inferred to be passive components.
    """
    kind = _kind(reference)
    row = {"reference": reference, "value": value, "value_si": None,
           "unit": _UNITS.get(kind), "kind": kind, "source": "unknown",
           "source_field": None, "source_text": None, "source_url": None,
           "manufacturer": None, "family": None, "package": None,
           "limitations": []}
    if kind and (parsed := parse_value(value, kind)) is not None:
        row.update(value_si=parsed, source="board_value", source_field="Value", source_text=value)
    else:
        candidates = [(value, "Value")]
        if part_number is not None and part_number != value:
            candidates.append((part_number, "MPN"))
        for candidate, field in candidates:
            decoded = _part_number(candidate.strip()) if isinstance(candidate, str) else None
            if decoded and kind == decoded[1]:
                parsed, _, manufacturer, family, package, url = decoded
                row.update(value_si=parsed, source="part_number", source_field=field,
                           source_text=candidate, source_url=url, manufacturer=manufacturer,
                           family=family, package=package)
                break
    if row["value_si"] is None:
        row["limitations"].append("No supported nominal R/L/C value; no model selected")
        if any(isinstance(x, str) and x.startswith("885012") for x in (value, part_number)):
            row["manufacturer"] = "Würth Elektronik"
            row["limitations"].append("Catalogue order code requires an explicit reviewed table entry")
    else:
        row["limitations"].append("Nominal value only; tolerance, bias, temperature and parasitics are not modelled")
    return row


# Integrated-circuit families that are not RF integrated circuits, read from the
# board Value (the manufacturer's part number). Only whole, well-known family
# prefixes are listed; an IC that matches none keeps the RF-IC default.
_NOT_RF_IC = (
    ("logic", re.compile(r"(?:SN|MC|NC|CD|NL)?74[A-Z]{0,8}\d", re.IGNORECASE)),   # 74-series logic and bus switches
    ("power", re.compile(r"(?:TPS\d|TLV7\d)", re.IGNORECASE)),                  # TI regulators, supervisors, eFuses
    ("protection", re.compile(r"TPD\d", re.IGNORECASE)),                        # TI ESD protection arrays
    ("sensor", re.compile(r"TMP1\d", re.IGNORECASE)),                           # TI digital temperature sensors
    ("memory", re.compile(r"W25Q\d", re.IGNORECASE)),                           # Winbond serial flash
    ("processor", re.compile(r"(?:STM32|LFE5U-)", re.IGNORECASE)),              # ST microcontrollers, Lattice ECP5 FPGAs
)


def ic_function(value):
    """``logic``, ``power``, ``protection``, ``sensor``, ``memory`` or ``processor`` for an IC
    whose Value names a known non-RF family; None otherwise (unknown is not "not RF")."""
    text = (value or "").strip()
    for function, pattern in _NOT_RF_IC:
        if pattern.match(text):
            return function
    return None


def _package_check(fp, package):
    """A declared, deliberately broad pitch screen, not footprint validation."""
    pads = [p for p in fp.pads if p.layers]
    if len(pads) != 2 or package["body_mm"] is None:
        return {"status": "not_checked", "reason": "Requires exactly two copper pads and known body dimensions"}
    pitch = math.hypot(pads[0].x - pads[1].x, pads[0].y - pads[1].y)
    length = package["body_mm"][0]
    lower, upper = 0.65 * length, 1.6 * length
    return {"status": "plausible" if lower <= pitch <= upper else "mismatch",
            "pad_pitch_mm": pitch, "accepted_pitch_mm": [lower, upper],
            "method": "Broad 0.65..1.6 times nominal body length screen; not land-pattern qualification"}


def parts(board):
    """Every footprint's value and provenance, using the component-view ids."""
    rows, used = [], set()
    nodes = board.root.find_all("footprint")
    for index, fp in enumerate(board.footprints):
        identifier = fp.uuid or f"component-{index}"
        if identifier in used:
            identifier = f"{identifier}-{index}"
        used.add(identifier)
        mpn = None
        for prop in nodes[index].find_all("property"):
            values = prop.vals()
            if len(values) >= 2 and re.sub(r"[^a-z]", "", values[0].lower()) in {
                    "mpn", "manufacturerpartnumber", "mfrpartnumber", "mfgpartnumber"}:
                mpn = values[1]
                break
        row = decode_part(fp.value, fp.ref, mpn)
        row["id"] = identifier
        row["package_check"] = _package_check(fp, row["package"]) if row["package"] else None
        if row["package_check"] and row["package_check"]["status"] == "mismatch":
            row["limitations"].append("Decoded package fails the broad pad-pitch screen")
        rows.append(row)
    return rows
