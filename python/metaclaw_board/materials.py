"""The board's stackup materials read through the shared material catalogue (SOL-004).

Each stack layer keeps the numbers the board file gives (or the parser's stated
default when the file gives none): those are the numbers the board's line
estimates and HARP requests use. The material text is resolved to a catalogue id
(``metaclaw_core.materials.resolve``) and any difference between the file's
numbers and the catalogue record is reported. Nothing is replaced.

The catalogue travels with the worker as a companion of the board closure
(``scripts/prepare-board-python.mjs``). Without it, ``available()`` is False and
every function here refuses with ``UNAVAILABLE``; the worker still starts.
"""
from __future__ import annotations

from .sexpr import Atom

try:
    import metaclaw_core.materials as catalogue
except ImportError:                   # the companion is absent from this installation
    catalogue = None

SCHEMA = "metaclaw.board-stack-materials/1"
UNAVAILABLE = "the material catalogue is not installed with this worker"
EPS_TOLERANCE = 1e-3                  # |eps_r(file) - eps_r(catalogue)| above this is reported
TAN_TOLERANCE = 1e-4                  # |tan_d(file) - tan_d(catalogue)| above this is reported


class CatalogueUnavailable(RuntimeError):
    """The shared material catalogue cannot be imported in this interpreter."""


def available():
    """True when the shared material catalogue can be read."""
    return catalogue is not None


def require():
    """Refuse with ``UNAVAILABLE`` when the catalogue is absent."""
    if catalogue is None:
        raise CatalogueUnavailable(UNAVAILABLE)
    return catalogue


def declared(board):
    """{stack layer name: set of the keys the file itself gives (material, epsilon_r, loss_tangent)}.

    Read from the board's own stackup node, so a value the parser filled in
    (``board.StackLayer`` defaults eps_r 4.5, tan_d 0.02 for a dielectric) is
    told apart from one the file states.
    """
    setup = board.root.find("setup")
    stack = setup.find("stackup") if setup is not None else None
    out = {}
    for layer in (stack.find_all("layer") if stack is not None else []):
        atoms = [a for a in layer.items[1:] if isinstance(a, Atom)]
        if atoms:
            out[atoms[0].value] = {key for key in ("material", "epsilon_r", "loss_tangent")
                                   if layer.find(key) is not None}
    return out


def _differences(eps, tan, row):
    loss = row["loss"]
    out = {}
    if row["category"] == "dielectric" and abs(eps - row["epsilon_r"]) > EPS_TOLERANCE:
        out["epsilon_r"] = {"file": eps, "catalogue": row["epsilon_r"], "difference": round(eps - row["epsilon_r"], 9)}
    if loss["kind"] == "loss_tangent" and abs(tan - loss["tan_delta"]) > TAN_TOLERANCE:
        out["loss_tangent"] = {"file": tan, "catalogue": loss["tan_delta"],
                               "difference": round(tan - loss["tan_delta"], 9)}
    return out


def stack_materials(board):
    """Every copper and dielectric stack layer with its material text, numbers and catalogue id.

    A row: ``name``, ``kind`` (copper | dielectric), ``thickness_mm``, ``z0_mm``/``z1_mm``
    (z up from the bottom face of the lowest copper), ``material_text`` (the file's, or
    None), ``eps_r`` and ``loss_tangent`` as the board path uses them (dielectrics only),
    ``values_from`` (file | parser default | assumed stack), ``catalogue_id`` (copper
    layers resolve to ``copper``; a dielectric whose text does not resolve has None),
    ``matches_catalogue`` and ``differences`` (absolute differences above the
    tolerances, file minus catalogue). ``assumed`` flags a stack the file does not give.
    """
    cat = require()
    given = declared(board)
    rows = []
    for s in board.stack:
        row = {"name": s.name, "kind": s.kind, "thickness_mm": s.thickness, "z0_mm": round(s.z0, 9),
               "z1_mm": round(s.z1, 9), "material_text": s.material or None}
        if s.kind == "copper":
            row.update(catalogue_id="copper", catalogue_line=cat.line("copper"), resolved_by="copper layer",
                       matches_catalogue=True, differences={})
            rows.append(row)
            continue
        keys = given.get(s.name, set())
        if board.stack_assumed:
            source = "assumed stack"
        elif {"epsilon_r", "loss_tangent"} <= keys:
            source = "file"
        else:
            missing = [k for k in ("epsilon_r", "loss_tangent") if k not in keys]
            source = "file, parser default for " + " and ".join(missing)
        ident = cat.resolve(s.material) if s.material else None
        record = cat.record(ident) if ident else None
        if record is not None and record["category"] != "dielectric":
            ident, record = None, None        # a dielectric named like a conductor is not that conductor
        row.update(eps_r=s.eps_r, loss_tangent=s.tan_d, values_from=source, catalogue_id=ident,
                   catalogue_line=cat.line(ident) if ident else None,
                   resolved_by="material text" if ident else None)
        diffs = _differences(s.eps_r, s.tan_d, record) if record else {}
        row.update(matches_catalogue=bool(record) and not diffs, differences=diffs)
        rows.append(row)
    notes = ["The board's numbers are what its line estimates and HARP requests use; a catalogue difference is "
             "reported, never applied."]
    if board.stack_assumed:
        notes.append("The file gives no complete stackup: the stack is assumed (FR4, eps_r 4.5, loss tangent 0.02, "
                     "35 um copper, board thickness split evenly).")
    return {"schema": SCHEMA, "assumed": bool(board.stack_assumed), "layers": rows,
            "tolerance": {"epsilon_r": EPS_TOLERANCE, "loss_tangent": TAN_TOLERANCE}, "notes": notes}
