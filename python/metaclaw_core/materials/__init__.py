"""The shared material catalogue (`metaclaw.material-catalogue/1`).

One table of materials for every consumer: the solid model (`metaclaw_core.geometry`),
the board worker (`metaclaw_board`), the Rust runtime (`metaclaw_contracts::materials`
embeds the same `catalogue.json`) and the antenna page (its list is checked against this
one). A consumer names a material by its catalogue id and reads the numbers from here; it
does not carry its own permittivity or conductivity values.

Standard library only. Values are frequency-independent constants; `source` says where
each number comes from.

A record may carry named `variants`: retained historical numbers that a consumer keeps so
its old results and locked tests do not change (for example the filter designer's RO4350B
loss tangent 0.0037). Each variant has its own `epsilon_r`, `mu_r` and `loss` (of the same
kind as the record's) and a `provenance` naming the consumer and why it is kept. The
canonical numbers stay the record's own; `record(id)` and `catalogue()` return them without
the variants, and `record(id, variant=name)` returns the variant's numbers.
"""
from __future__ import annotations

import copy
import json
import math
import re
from functools import lru_cache
from pathlib import Path

SCHEMA = "metaclaw.material-catalogue/1"
CATEGORIES = ("dielectric", "conductor", "magnetic", "vacuum")
LOSS_KINDS = ("loss_tangent", "conductivity", "perfect_conductor")
PATH = Path(__file__).with_name("catalogue.json")
_ID = re.compile(r"^[a-z0-9][a-z0-9_]{0,63}$")


class MaterialError(ValueError):
    """A material id is unknown, or the catalogue file is not valid."""


def _finite(value, what, *, positive=False, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise MaterialError(f"{what} must be a finite number")
    if positive and value <= 0:
        raise MaterialError(f"{what} must be positive")
    if minimum is not None and value < minimum:
        raise MaterialError(f"{what} must be at least {minimum}")
    return float(value)


def key(text) -> str:
    """Comparison key of a material name: lower case, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def _loss(loss, what):
    if not isinstance(loss, dict) or loss.get("kind") not in LOSS_KINDS:
        raise MaterialError(f"{what}: loss.kind must be one of {LOSS_KINDS}")
    if loss["kind"] == "loss_tangent":
        _finite(loss.get("tan_delta"), f"{what}.loss.tan_delta", minimum=0.0)
    elif loss["kind"] == "conductivity":
        _finite(loss.get("sigma_s_m"), f"{what}.loss.sigma_s_m", positive=True)


def _variants(row, ident):
    variants = row.get("variants", {})
    if not isinstance(variants, dict):
        raise MaterialError(f"{ident}: variants must be an object of named variants")
    for name, variant in variants.items():
        what = f"{ident}.variants.{name}"
        if not isinstance(name, str) or not _ID.match(name):
            raise MaterialError(f"{ident}: bad variant name {name!r}")
        if not isinstance(variant, dict) or set(variant) != {"epsilon_r", "mu_r", "loss", "provenance"}:
            raise MaterialError(f"{what}: a variant has exactly epsilon_r, mu_r, loss and provenance")
        if not isinstance(variant["provenance"], str) or not variant["provenance"].strip():
            raise MaterialError(f"{what}: provenance is required")
        _finite(variant["epsilon_r"], f"{what}.epsilon_r", minimum=1.0)
        _finite(variant["mu_r"], f"{what}.mu_r", positive=True)
        _loss(variant["loss"], what)
        if variant["loss"]["kind"] != row["loss"]["kind"]:
            raise MaterialError(f"{what}: loss.kind must be {row['loss']['kind']}, as in the record")


def parse(document) -> tuple[dict, ...]:
    """Validate a catalogue document and return its records in file order."""
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise MaterialError(f"expected a {SCHEMA} document")
    rows = document.get("materials")
    if not isinstance(rows, list) or not rows:
        raise MaterialError("the catalogue has no materials")
    seen_ids, seen_keys, out = set(), {}, []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not _ID.match(row["id"]):
            raise MaterialError(f"bad material id in {row!r}")
        ident = row["id"]
        if ident in seen_ids:
            raise MaterialError(f"duplicate material id {ident}")
        seen_ids.add(ident)
        if row.get("category") not in CATEGORIES:
            raise MaterialError(f"{ident}: category must be one of {CATEGORIES}")
        for field in ("label", "source"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise MaterialError(f"{ident}: {field} is required")
        _finite(row.get("epsilon_r"), f"{ident}.epsilon_r", minimum=1.0)
        _finite(row.get("mu_r"), f"{ident}.mu_r", positive=True)
        _loss(row.get("loss"), ident)
        _variants(row, ident)
        aliases = row.get("aliases", [])
        if not isinstance(aliases, list) or any(not isinstance(a, str) or not a.strip() for a in aliases):
            raise MaterialError(f"{ident}: aliases must be a list of names")
        for name in (ident, row["label"], *aliases):
            owner = seen_keys.setdefault(key(name), ident)
            if owner != ident:
                raise MaterialError(f"the name {name!r} of {ident} also names {owner}")
        out.append(row)
    return tuple(out)


@lru_cache(maxsize=1)
def _table() -> tuple[tuple[dict, ...], dict, dict]:
    rows = parse(json.loads(PATH.read_text(encoding="utf-8")))
    by_id = {row["id"]: row for row in rows}
    names = {}
    for row in rows:
        for name in (row["id"], row["label"], *row.get("aliases", [])):
            names[key(name)] = row["id"]
    return rows, by_id, names


def _canonical(row: dict) -> dict:
    return {name: copy.deepcopy(value) for name, value in row.items() if name != "variants"}


def catalogue(*, with_variants: bool = False) -> dict:
    """The whole catalogue document (a copy); the named variants only when asked for."""
    rows = _table()[0]
    return {"schema": SCHEMA,
            "materials": [copy.deepcopy(row) if with_variants else _canonical(row) for row in rows]}


def ids(category: str | None = None) -> list[str]:
    """Material ids in catalogue order, optionally of one category."""
    if category is not None and category not in CATEGORIES:
        raise MaterialError(f"category must be one of {CATEGORIES}")
    return [row["id"] for row in _table()[0] if category is None or row["category"] == category]


def _row(material_id: str) -> dict:
    row = _table()[1].get(material_id)
    if row is None:
        raise MaterialError(f"unknown material {material_id!r}; the catalogue has: {', '.join(ids())}")
    return row


def variants(material_id: str) -> list[str]:
    """The names of one material's variants, sorted (an empty list when it has none)."""
    return sorted(_row(material_id).get("variants", {}))


def catalogue_record(material_id: str) -> dict:
    """The complete source record for display or provenance, including all named variants."""
    return copy.deepcopy(_row(material_id))


def record(material_id: str, variant: str | None = None) -> dict:
    """The catalogue record of one id (a copy). Unknown ids are refused with the allowed list.

    Without `variant` this is the canonical record (without the variants). With a variant
    name the record's `epsilon_r`, `mu_r` and `loss` are that variant's, `variant` names it
    and `provenance` says which consumer keeps it; an unknown name is refused with the list.
    """
    row = _row(material_id)
    out = _canonical(row)
    if variant is None:
        return out
    named = row.get("variants", {}).get(variant)
    if named is None:
        allowed = ", ".join(variants(material_id)) or "none"
        raise MaterialError(f"unknown variant {variant!r} of {material_id}; its variants are: {allowed}")
    out.update(copy.deepcopy(named))
    out["variant"] = variant
    return out


def resolve(name) -> str | None:
    """The catalogue id a free-text name refers to (id, label or alias; case and punctuation ignored)."""
    if not isinstance(name, str):
        return None
    return _table()[2].get(key(name))


def model_record(material_id: str, variant: str | None = None) -> dict:
    """The record in the solid model's own keys (`BrepModel.add_material` keyword arguments).

    `pec` has no record: the solid model treats it as the built-in ideal conductor. A
    `variant` name selects that variant's numbers.
    """
    row = record(material_id, variant)
    loss = row["loss"]
    if loss["kind"] == "perfect_conductor":
        raise MaterialError(f"{material_id} is the ideal conductor and has no material record")
    out = {"epsilon_r": row["epsilon_r"], "mu_r": row["mu_r"]}
    if loss["kind"] == "conductivity":
        out["conductivity_s_m"] = loss["sigma_s_m"]
    else:
        out["loss_tangent"] = loss["tan_delta"]
    return out


def line(material_id: str) -> str:
    """One short model-readable line for a material: id, label and its numbers with units."""
    row = record(material_id)
    loss = row["loss"]
    if loss["kind"] == "perfect_conductor":
        numbers = "ideal conductor"
    elif loss["kind"] == "conductivity":
        numbers = f"conductivity {loss['sigma_s_m']:.3g} S/m"
    else:
        numbers = f"eps_r {row['epsilon_r']:g}, loss tangent {loss['tan_delta']:g}"
    return f"{row['id']} ({row['label']}, {row['category']}): {numbers}"
