"""Synthetic-only native API controls; these do not launch or qualify HFSS."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import hfss60_native as native
from metaclaw_solvers.rfic_inverse.tests.test_hfss60_native import (
    request, report, FakeBackend, FakeHfss, FakeLineFields,
)


def plan():
    return {"schema": "metahz.rfic60-electrode-observation-plan/1", "candidate_id": "synthetic_coupon",
        "controls": [{"port_id": "input", "samples": {"y-/feed": {
            "points_m": [[1.1e-6, .1e-6, 2.1e-6], [1.2e-6, .2e-6, 2.2e-6]],
            "conductivity_S_m": [0., 0.], "dielectric_loss_S_m": [0., 0.],
            "epsilon_real_F_m": [8.854e-12, 8.854e-12]}}}]}


def extended():
    simir = request()
    controls = simir["metadata"]["canonical_design"]["request"]["execution"]
    controls["budget"]["maximum_grid_points"] = 10
    controls["point_observations"] = native.point_roster_from_plan(plan(), plan_id="synthetic-frozen-plan")
    return simir, controls


class Reporter(FakeLineFields):
    def __init__(self, hfss, *, wrong_coordinates=False, fail=False):
        super().__init__(hfss.line_editor)
        self.hfss, self.wrong_coordinates, self.fail = hfss, wrong_coordinates, fail
        self.operations = []; self.calls = []
    def CalcStack(self, action):
        assert action == "clear"
        self.operations = []
    def EnterQty(self, quantity): self.operations.append(quantity)
    def CalcOp(self, operation): self.operations.append(operation)
    def ExportToFile(self, path, point_file, solution, variations, options):
        if self.fail: raise RuntimeError("synthetic point export failure")
        assert Path(point_file).read_text().splitlines()[0] == "Unit=meter"
        assert options == ["NAME:ExportOption", "IncludePtInOutput:=", True, "RefCSName:=", "Global",
                           "PtInSI:=", True, "FieldInRefCS:=", True]
        assert variations[0] == "Freq:=" and variations[2:] == ["Phase:=", "0deg"]
        assert self.operations[0] in ("E", "H")
        assert self.operations[1] in ("ScalarX", "ScalarY", "ScalarZ")
        assert self.operations[2] in ("Real", "Imag") and len(self.operations) == 3
        points = np.loadtxt(point_file, skiprows=1, ndmin=2)
        waves = np.array([np.sqrt(float(value[0][:-1])) * np.exp(1j*np.deg2rad(float(value[1][:-3])))
                          for value in self.hfss.assignment.values()])
        component = (0 if self.operations[0] == "E" else 3) + ("ScalarX", "ScalarY", "ScalarZ").index(self.operations[1])
        basis = np.array([[1+2j, 3-4j], [2-3j, 5+6j]]) * (component+1)
        values = basis @ waves
        values = values.real if self.operations[2] == "Real" else values.imag
        with Path(path).open("x") as stream:
            channel = self.operations[0] + self.operations[1][-1].lower() + "_" + self.operations[2].lower()
            stream.write(f'Scalar data "MCRFIC60_POINTS_{channel}"\n')
            np.savetxt(stream, np.c_[points*(1e6 if self.wrong_coordinates else 1), values])
        self.calls.append((list(self.operations), solution, variations))


class PointBackend(FakeBackend):
    def _register_complex_vector_named_expression(self, fields, quantity):
        assert quantity.startswith("MCRFIC60_POINTS_")


def fake_hfss(**options):
    hfss = FakeHfss()
    boundary = hfss.odesign.GetModule("BoundarySetup")
    fields = Reporter(hfss, **options)
    hfss.odesign.GetModule = lambda name: fields if name == "FieldsReporter" else boundary
    return hfss, fields


def test_point_roster_preserves_frozen_coordinates_ids_and_material_sides():
    value = plan(); original = deepcopy(value)
    roster = native.point_roster_from_plan(value, plan_id="frozen")
    assert value == original
    assert roster["points_m"] == value["controls"][0]["samples"]["y-/feed"]["points_m"]
    assert roster["point_ids"] == ["input/y-/feed/0", "input/y-/feed/1"]
    assert roster["material_coefficients"]["conductivity_S_m"] == [0., 0.]


@pytest.mark.parametrize("defect", ["budget", "candidate", "duplicate", "complex", "outside", "nan",
                                   "gain", "missing_material", "callback", "untyped_id"])
def test_closed_point_admission_rejects_unbound_nonfinite_or_excessive_data(defect):
    simir, controls = extended(); roster = controls["point_observations"]
    if defect == "budget": controls["budget"]["maximum_grid_points"] = 9
    elif defect == "candidate": roster["candidate_id"] = "other"
    elif defect == "duplicate": roster["point_ids"][1] = roster["point_ids"][0]
    elif defect == "complex": roster["points_m"] = np.array(roster["points_m"], complex) + 1j
    elif defect == "outside": roster["points_m"][0][0] = 1.
    elif defect == "nan": roster["points_m"][0][0] = float("nan")
    elif defect == "gain": roster["material_coefficients"]["conductivity_S_m"][0] = -1.
    elif defect == "missing_material": del roster["material_coefficients"]["epsilon_real_F_m"]
    elif defect == "callback": roster["callback"] = "arbitrary.module"
    else: roster["point_ids"][0] = {}
    with pytest.raises(ValueError): native.validate_controls(controls, simir)


def test_point_exports_preserve_complex_channels_and_coherent_sources(tmp_path):
    simir, controls = extended(); hfss, reporter = fake_hfss()
    result = native.export_results(hfss, simir, report=report(), output_dir=tmp_path,
        args=SimpleNamespace(checkpoint_dir=tmp_path/"checkpoints"), backend=PointBackend())
    assert len(reporter.calls) == 15*12
    assert result["point_observations"]["sample_count"] == 2
    assert result["point_observations"]["native_material_side_qualification_verified"] is False
    assert hfss.post_processing is False
    for field in ("e", "h"):
        assert max(result["coherent_reconstruction_relative_l2"][field]) < 1e-14
    with np.load(tmp_path/"rfic60/complex-fields.npz", allow_pickle=False) as data:
        assert data["e_basis"].shape == (5, 2, 10, 3)
        assert data["grid_sample_count"].item() == 8
        np.testing.assert_array_equal(data["coordinates_m"][8:], controls["point_observations"]["points_m"])
        np.testing.assert_array_equal(data["point_observation_ids"], controls["point_observations"]["point_ids"])
        np.testing.assert_allclose(data["e_basis"][0, 0, 8:],
            np.array([1+2j, 2-3j])[:, None] * np.array([1, 2, 3])[None])
        np.testing.assert_allclose(data["h_basis"][0, 1, 8:],
            np.array([3-4j, 5+6j])[:, None] * np.array([4, 5, 6])[None])


@pytest.mark.parametrize("defect", ["wrong_coordinates", "fail"])
def test_point_failure_restores_sources_and_retains_partial_diagnostic(tmp_path, defect):
    simir, _ = extended(); hfss, _ = fake_hfss(**{defect: True})
    with pytest.raises((ValueError, RuntimeError)):
        native.export_results(hfss, simir, report=report(), output_dir=tmp_path,
            args=SimpleNamespace(checkpoint_dir=tmp_path/"checkpoints"), backend=PointBackend())
    assert hfss.post_processing is False
    assert (tmp_path/"rfic60/failed-exports.yaml").exists()
    assert (tmp_path/"rfic60/restored-sources.yaml").exists()
    assert not (tmp_path/"rfic60/complex-fields.npz").exists()


def test_each_point_channel_observes_cancellation_before_native_export(tmp_path):
    simir, controls = extended(); hfss, fields = fake_hfss()
    point_file = tmp_path/"points.pts"
    native._write_point_file(point_file, controls["point_observations"]["points_m"])
    calls = []
    def checkpoint():
        calls.append(True)
        if len(calls) == 2: raise ValueError("synthetic cancellation")
    with pytest.raises(ValueError, match="cancellation"):
        native._export_point_fields(hfss, controls["point_observations"], "study : sweep", 60e9,
            tmp_path/"sample", point_file, backend=PointBackend(), checkpoint_call=checkpoint, byte_limit=10000)
    assert len(fields.calls) == 1


@pytest.mark.parametrize("defect", ["unit", "coordinates"])
def test_wrong_point_input_is_rejected_before_native_export(tmp_path, defect):
    _, controls = extended(); hfss, fields = fake_hfss()
    point_file = tmp_path/"points.pts"
    native._write_point_file(point_file, controls["point_observations"]["points_m"])
    value = point_file.read_text()
    if defect == "unit": value = value.replace("Unit=meter", "Unit=m")
    else:
        lines = value.splitlines(); coordinates = lines[1].split(); coordinates[0] = "1.1e-9"
        lines[1] = " ".join(coordinates); value = "\n".join(lines) + "\n"
    point_file.write_text(value)
    with pytest.raises(ValueError, match="unit|coordinates"):
        native._export_point_fields(hfss, controls["point_observations"], "study : sweep", 60e9,
            tmp_path/"sample", point_file, backend=PointBackend(), checkpoint_call=lambda: None, byte_limit=10000)
    assert not fields.calls
