"""Draft -> HARP scene request lowering and its per-part material table (numpy, no kernel)."""
import copy
import json

import numpy as np
import pytest

from metaclaw_core import materials
from metaclaw_core.geometry import scene_lowering
from metaclaw_core.geometry.harp_scene import LumpedPort
from metaclaw_core.geometry.model import box

BOX_TRIANGLES = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                          [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
GEOMETRY = {"ground": ((0, 0, -0.02), (2, 2, 0.0)), "slab": ((0, 0, 0), (2, 2, 0.5)),
            "cover": ((0, 0, 0.6), (2, 2, 0.9)), "patch": ((0.5, 0.5, 0.5), (1.5, 1.5, 0.52))}
PORT = LumpedPort("patch", "ground", (1.0, 1.0, 0.5), (1.0, 1.0, 0.0))


def box_mesh(low, high):
    (x0, y0, z0), (x1, y1, z1) = low, high
    points = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                       [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    return points, BOX_TRIANGLES


def part(part_id, role, material):
    low, high = GEOMETRY[part_id]
    return {"id": part_id, "role": role, "material": material,
            "shape": box(low, [h - l for l, h in zip(low, high)])}


def draft(ground="pec", local=None, slab="fr4_epoxy", cover="rt5880"):
    return {"name": "patch", "parts": [part("ground", "conductor", ground), part("slab", "dielectric", slab),
                                       part("cover", "dielectric", cover), part("patch", "conductor", "pec")],
            "local_materials": local or {}}


class FakeBuild:
    """Stands in for `BuiltGeometry`: manifest records and closed box meshes of a draft."""

    def __init__(self, d, drop=None):
        self.parts = [{"id": p["id"], "role": p["role"], "material": p["material"],
                       "volume_mm3": float(np.prod(np.subtract(GEOMETRY[p["id"]][1], GEOMETRY[p["id"]][0]))),
                       "index": i} for i, p in enumerate(d["parts"]) if p["id"] != drop]
        self._meshes = [box_mesh(*GEOMETRY[r["id"]]) for r in self.parts]

    def meshes(self):
        return self._meshes


def lower(d, **kw):
    return scene_lowering.lower_draft(d, scene_id="patch", frequencies_hz=[1e9, 2e9], port=PORT, cell_mm=0.1,
                                      built=FakeBuild(d), **kw)


def catalogue_scene_record(material_id):
    row = materials.record(material_id)
    return {"id": material_id, "epsilon_r": row["epsilon_r"], "mu_r": row["mu_r"], "loss": row["loss"]}


def test_scene_material_table_equals_catalogue_records_for_every_part():
    out = lower(draft())
    scene = out["request"]["scene"]
    assert out["status"] == "prepared_not_started" and out["physical_qualified"] is False
    assert scene["materials"] == [catalogue_scene_record("fr4_epoxy"), catalogue_scene_record("rt5880")]
    complete = {r["id"]: r for r in json.loads(materials.PATH.read_text(encoding="utf-8"))["materials"]}
    rows = {r["part_id"]: r for r in out["material_table"]["parts"]}
    for ident in ("slab", "cover"):
        assert rows[ident]["origin"] == "catalogue"
        assert rows[ident]["record"] == complete[rows[ident]["material_id"]]
    assert rows["ground"]["scene_representation"] == rows["patch"]["scene_representation"] == "pec"
    assert {d["material_id"] for d in scene["dielectrics"]} == {"fr4_epoxy", "rt5880"}
    assert scene["provenance"]["part_materials"] == {"ground": "pec", "slab": "fr4_epoxy", "cover": "rt5880",
                                                     "patch": "pec"}
    assert scene_lowering.verify_scene_materials(scene, out["material_table"]) == []
    assert len(scene["ports"]) == 1


def test_finite_conductor_is_refused_unless_the_pec_approximation_is_recorded():
    with pytest.raises(scene_lowering.LoweringError, match="finite conductor"):
        lower(draft(ground="copper"))
    out = lower(draft(ground="copper"), allow_pec_conductor_approximation=True)
    row = next(r for r in out["material_table"]["parts"] if r["part_id"] == "ground")
    assert row["scene_representation"] == "pec_approximation" and row["record"] == materials.catalogue_record("copper")
    assert out["material_table"]["pec_approximated_parts"] == ["ground"]
    assert out["request"]["scene"]["provenance"]["pec_approximated_parts"] == ["ground"]
    assert all(m["id"] != "copper" for m in out["request"]["scene"]["materials"])


def test_document_local_material_keeps_the_documents_own_numbers():
    local = {"board_core": {"epsilon_r": 3.66, "mu_r": 1.0, "loss_tangent": 0.0037, "origin": "document"}}
    out = lower(draft(local=local, slab="board_core"))
    assert out["request"]["scene"]["materials"][0] == {"id": "board_core", "epsilon_r": 3.66, "mu_r": 1.0,
                                                       "loss": {"kind": "loss_tangent", "tan_delta": 0.0037}}
    row = next(r for r in out["material_table"]["parts"] if r["part_id"] == "slab")
    assert row["origin"] == "document" and "origin" not in row["record"]


def test_verify_reports_every_kind_of_material_drift():
    out = lower(draft())
    table, scene = out["material_table"], out["request"]["scene"]
    edited = copy.deepcopy(scene)
    edited["materials"][0]["epsilon_r"] = 4.5
    assert any("source record" in p for p in scene_lowering.verify_scene_materials(edited, table))
    missing = copy.deepcopy(scene)
    missing["materials"].pop()
    assert any("missing" in p for p in scene_lowering.verify_scene_materials(missing, table))
    extra = copy.deepcopy(scene)
    extra["materials"].append(catalogue_scene_record("teflon"))
    assert any("no dielectric part uses" in p for p in scene_lowering.verify_scene_materials(extra, table))
    swapped = copy.deepcopy(scene)
    swapped["dielectrics"][0]["material_id"] = "rt5880" if swapped["dielectrics"][0]["material_id"] != "rt5880" else "fr4_epoxy"
    assert any("not its part's material" in p for p in scene_lowering.verify_scene_materials(swapped, table))


def test_refusals_are_explicit():
    with pytest.raises(scene_lowering.LoweringError, match="no parts"):
        scene_lowering.material_table({"parts": []})
    with pytest.raises(scene_lowering.LoweringError, match="conductor"):
        scene_lowering.material_table(draft(slab="copper"))
    with pytest.raises(scene_lowering.LoweringError, match="unknown material"):
        scene_lowering.material_table(draft(slab="unobtainium"))
    d = draft()
    with pytest.raises(scene_lowering.LoweringError, match="draft order"):
        scene_lowering.lower_draft(d, scene_id="s", frequencies_hz=[1e9], port=PORT, cell_mm=0.1,
                                   built=FakeBuild(d, drop="cover"))
    with pytest.raises(scene_lowering.LoweringError, match="strictly increasing"):
        scene_lowering.lower_draft(d, scene_id="s", frequencies_hz=[2e9, 1e9], port=PORT, cell_mm=0.1,
                                   built=FakeBuild(d))
    with pytest.raises(scene_lowering.LoweringError, match="out_dir"):
        scene_lowering.lower_draft(d, scene_id="s", frequencies_hz=[1e9], port=PORT, cell_mm=0.1)
    with pytest.raises(scene_lowering.LoweringError, match="no cells|voxel volume"):
        scene_lowering.lower_draft(d, scene_id="s", frequencies_hz=[1e9], port=PORT, cell_mm=0.7,
                                   built=FakeBuild(d))
    bad_port = LumpedPort("patch", "ground", (1.0, 1.0, 0.5), (1.2, 1.0, 0.0))
    with pytest.raises(scene_lowering.LoweringError, match="one grid axis"):
        scene_lowering.lower_draft(d, scene_id="s", frequencies_hz=[1e9], port=bad_port, cell_mm=0.1,
                                   built=FakeBuild(d))


def test_real_kernel_build_lowers_with_catalogue_materials(tmp_path):
    from metaclaw_core.geometry.service import GeometryService
    service = GeometryService()
    if not service.available():
        pytest.skip("no interpreter with usd_brep")
    out = scene_lowering.lower_draft(draft(), scene_id="patch", frequencies_hz=[1e9, 2e9], port=PORT, cell_mm=0.1,
                                     out_dir=tmp_path / "build", service=service)
    scene = out["request"]["scene"]
    assert scene["materials"] == [catalogue_scene_record("fr4_epoxy"), catalogue_scene_record("rt5880")]
    solids = [r for r in out["voxel_report"] if r["kind"] == "solid"]
    assert solids and all(abs(r["volume_relative_error"]) < 1e-6 for r in solids)
