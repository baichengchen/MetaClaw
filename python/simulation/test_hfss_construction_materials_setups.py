"""Focused no-Desktop tests of source material/setup construction boundaries."""
from __future__ import annotations

import copy
import types
from contextlib import contextmanager

import pytest

from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
from simulation.adapters.hfss_construction import materials, setups


@pytest.fixture(scope="module")
def backend():
    module = types.ModuleType("construction_material_setup_test_backend")
    module.__file__ = __file__
    exec(compile(render_hfss_pyaedt_script(), "<active-hfss-helper>", "exec"), module.__dict__)
    return module


@pytest.fixture
def simir():
    return {
        "units": {"length": "mm"},
        "metadata": {"intent": {"summary": "Explicit dielectric test structure"}},
        "frames": [{"id": "world", "parent": None, "transform": {"translation": [0, 0, 0], "scale": [1, 1, 1], "rotation": {"kind": "euler_xyz", "value": [0, 0, 0]}}}],
        "materials": [{"id": "substrate", "domains": {"em": {
            "relative_permittivity": {"kind": "constant", "value": 2.37},
            "loss_tangent": {"kind": "constant", "value": 0.012},
        }}}],
        "nodes": [{"id": "body", "frame": "world", "geometry": {"kind": "box", "parameters": {"size": [1, 2, 3]}},
                   "material_slots": [{"slot": "body", "material_id": "substrate"}]}],
        "boundaries": [], "excitations": [{"id": "port", "kind": "lumped_port"}], "relations": [],
        "studies": [{"id": "RF", "kind": "fem_frequency_domain", "frequency": {"value": 10.125, "unit": "GHz"},
                     "outputs": [], "sweeps": [{"id": "Band", "start": 9.25, "stop": 11.5, "unit": "GHz", "points": 101,
                                                "sweep_type": "Discrete", "save_fields": True, "save_rad_fields": False}],
                     "solver_hints": {"hfss_solution_type": "modal", "evidence_policy": {
                         "max_delta_s": 0.015, "minimum_passes": 2, "minimum_converged_passes": 2,
                         "maximum_passes": 8, "percent_refinement": 25, "basis_order": 1,
                         "current_adapter_applies_setup_policy": True,
                     }}}],
    }


class FakeMaterial:
    def __init__(self, corrupt=False, name=None):
        self.name = name
        self.permittivity = types.SimpleNamespace(value=1)
        self.permeability = types.SimpleNamespace(value=1)
        self.conductivity = types.SimpleNamespace(value=0)
        self.dielectric_loss_tangent = types.SimpleNamespace(value=0)
        self.update_count = 0
        self.corrupt = corrupt

    def update(self):
        self.update_count += 1
        if self.corrupt:
            self.permittivity.value = 99
        return True


class FakeMaterialStore:
    def __init__(self, corrupt=False):
        self.entries = {}
        self.corrupt = corrupt
        self.added = []

    def exists_material(self, name):
        return self.entries.get(name)

    def add_material(self, name):
        self.added.append(name)
        self.entries[name] = FakeMaterial(self.corrupt, name=name)
        return self.entries[name]


class FakeSetup:
    def __init__(self, name, behavior=None):
        self.name = name
        self.props = {}
        self.auto_update = True
        self.behavior = behavior

    def update(self):
        if self.behavior == "false":
            return False
        if self.behavior == "frequency_drift":
            self.props["Frequency"] = "1GHz"
        if self.behavior == "adaptive_drift":
            self.props["MaximumPasses"] = 3
        return True


class FakeHfss:
    def __init__(self, *, corrupt_material=False, setup_behavior=None):
        self.materials = FakeMaterialStore(corrupt_material)
        self.odefinition_manager = types.SimpleNamespace(GetProjectMaterialNames=lambda: list(self.materials.entries))
        def native_data(name):
            material = self.materials.entries[name]
            return ['NAME:'+name, *[item for prop in ('permittivity','permeability','conductivity','dielectric_loss_tangent')
                                   for item in (prop+':=', getattr(material, prop).value)]]
        self.omaterial_manager = types.SimpleNamespace(GetData=native_data)
        self.created_setups = []
        self.sweep_calls = []
        self.setup_behavior = setup_behavior
        self.oboundary = types.SimpleNamespace(GetExcitations=lambda: ["port:1", "Lumped Port"])

    def create_setup(self, *, name, setup_type):
        assert setup_type == "HFSSDriven"
        setup = FakeSetup(name, self.setup_behavior)
        self.created_setups.append(setup)
        return setup

    def create_linear_count_sweep(self, **kwargs):
        self.sweep_calls.append(kwargs)
        return types.SimpleNamespace(name=kwargs["name"])

    def analyze_setup(self, *args, **kwargs):
        raise AssertionError("Construction must not solve")


def context(simir):
    return {"frames": {f["id"]: f for f in simir["frames"]}, "length_unit": simir["units"]["length"],
            "objects": {}, "material_readbacks": {}}


def test_material_definitions_preserve_properties_and_reuse_project_registry(backend, simir):
    source = copy.deepcopy(simir)
    hfss, ctx = FakeHfss(), context(simir)
    report = materials.apply(hfss, simir, backend, ctx)
    repeated = materials.apply(hfss, simir, backend, ctx)
    assert simir == source
    assert hfss.materials.entries["substrate"].permittivity.value == 2.37
    assert hfss.materials.entries["substrate"].dielectric_loss_tangent.value == 0.012
    assert hfss.materials.entries["substrate"].update_count == 1
    assert repeated["reused_context_registry"] is True
    assert report["native_definitions_verified"] is True
    assert report["native_assignments_verified"] is False
    assert materials.resolve_native_material("substrate", simir["materials"][0], ctx) == "substrate"


def test_declared_unused_material_is_preserved(backend, simir):
    simir["materials"].append({"id": "unused_copper", "backend_names": {"hfss": "copper"}})
    hfss, ctx = FakeHfss(), context(simir)
    hfss.materials.entries["copper"] = FakeMaterial(name='copper')
    report = materials.apply(hfss, simir, backend, ctx)
    assert report["material_plan"]["unused_material_ids"] == ["unused_copper"]
    assert report["native_definition_count"] == 2
    assert "copper" not in hfss.materials.added


def test_missing_library_reference_never_creates_placeholder(backend, simir):
    simir["materials"] = [{"id": "substrate", "backend_names": {"hfss": "missing_library_material"}}]
    hfss = FakeHfss()
    with pytest.raises(RuntimeError, match="placeholder"):
        materials.apply(hfss, simir, backend, context(simir))
    assert hfss.materials.added == []


def test_material_property_readback_drift_is_rejected(backend, simir):
    with pytest.raises(RuntimeError, match="differs from the source"):
        materials.apply(FakeHfss(corrupt_material=True), simir, backend, context(simir))


def test_missing_material_reference_rejected_before_native_changes(backend, simir):
    simir["nodes"][0]["material_slots"][0]["material_id"] = "missing"
    hfss = FakeHfss()
    with pytest.raises(ValueError, match="not declared"):
        materials.apply(hfss, simir, backend, context(simir))
    assert hfss.materials.added == []


def test_changed_material_or_different_application_cannot_reuse_registry(backend, simir):
    hfss, ctx = FakeHfss(), context(simir)
    materials.apply(hfss, simir, backend, ctx)
    with pytest.raises(ValueError, match="cannot be reused"):
        materials.apply(FakeHfss(), simir, backend, ctx)
    altered = copy.deepcopy(simir["materials"][0])
    altered["domains"]["em"]["relative_permittivity"]["value"] = 3.0
    with pytest.raises(ValueError, match="binding"):
        materials.resolve_native_material("substrate", altered, ctx)


def test_sheet_without_volume_material_remains_explicit(simir):
    simir["nodes"].append({"id": "port_sheet", "geometry": {"kind": "plane"}, "material_slots": []})
    planned = materials.plan(simir)
    assert planned["assignments"][-1]["assignment_mode"] == "no_volume_material_for_source_sheet"
    assert planned["assignments"][-1]["slots"] == []
    assert planned["definition_count"] == 1


def test_setups_preserve_source_frequency_adaptation_sweep_and_phases(backend, simir):
    source = copy.deepcopy(simir)
    hfss, ctx, phases = FakeHfss(), context(simir), []

    @contextmanager
    def phase(name):
        phases.append(name)
        yield

    ctx["phase"] = phase
    report = setups.apply(hfss, simir, backend, ctx)
    assert simir == source
    assert hfss.created_setups[0].props["Frequency"] == "10.125GHz"
    assert hfss.created_setups[0].props["MaximumPasses"] == 8
    assert hfss.sweep_calls == [{"setup": "RF", "unit": "GHz", "start_frequency": 9.25, "stop_frequency": 11.5,
                                 "num_of_freq_points": 101, "name": "Band", "save_fields": True,
                                 "save_rad_fields": False, "sweep_type": "Discrete"}]
    assert phases == ["far_field_setups", "setup:RF"]
    assert report["solve_requested"] is False and report["convergence_verified"] is False
    assert report["setups"][0]["setup_policy"]["verified"] is False
    assert report["setups"][0]["setup_policy"]["cache_matches_requested"] is True


@pytest.mark.parametrize("behavior,match", [("false", "update did not return True"),
                                            ("frequency_drift", "cached frequency"),
                                            ("adaptive_drift", "cached property mismatch")])
def test_native_setup_failures_are_not_reported_as_success(backend, simir, behavior, match):
    hfss = FakeHfss(setup_behavior=behavior)
    with pytest.raises(RuntimeError, match=match):
        setups.apply(hfss, simir, backend, context(simir))
    assert hfss.sweep_calls == []


def test_invalid_later_study_blocks_all_native_setup_changes(backend, simir):
    bad = copy.deepcopy(simir["studies"][0])
    bad["id"] = "invalid_later"
    del bad["solver_hints"]["evidence_policy"]["maximum_passes"]
    simir["studies"].append(bad)
    hfss = FakeHfss()
    with pytest.raises(ValueError, match="invalid adaptive policy"):
        setups.apply(hfss, simir, backend, context(simir))
    assert hfss.created_setups == []


@pytest.mark.parametrize("frequency", [None, {}, {"value": 0, "unit": "GHz"}])
def test_missing_or_nonphysical_frequency_never_gets_defaulted(backend, simir, frequency):
    simir["studies"][0]["frequency"] = frequency
    hfss = FakeHfss()
    with pytest.raises(ValueError):
        setups.apply(hfss, simir, backend, context(simir))
    assert hfss.created_setups == []


def test_missing_adaptive_policy_remains_explicit_native_defaults(backend, simir):
    simir["studies"][0]["solver_hints"].pop("evidence_policy")
    hfss = FakeHfss()
    report = setups.apply(hfss, simir, backend, context(simir))
    assert hfss.created_setups[0].props == {"Frequency": "10.125GHz"}
    assert report["setups"][0]["setup_policy"]["present"] is False


def test_interpolating_setup_constructs_without_inventing_solve_admission(backend, simir):
    study = simir["studies"][0]
    study["sweeps"][0]["sweep_type"] = "Interpolating"
    study["solver_hints"]["evidence_policy"]["final_sweep_type"] = "Interpolating"
    original = copy.deepcopy(simir)
    assert backend.setup_evidence_policy_spec(study)["valid"] is False
    hfss = FakeHfss()
    report = setups.apply(hfss, simir, backend, context(simir))
    assert hfss.sweep_calls[0]["sweep_type"] == "Interpolating"
    readback = report["setups"][0]["setup_policy"]
    assert readback["source"]["final_sweep_type"] == "Interpolating"
    assert readback["solve_admission_evaluated"] is False
    assert backend.setup_evidence_policy_spec(study)["valid"] is False
    assert simir == original


def test_declared_final_sweep_mismatch_blocks_construction(backend, simir):
    simir["studies"][0]["solver_hints"]["evidence_policy"]["final_sweep_type"] = "Interpolating"
    hfss = FakeHfss()
    with pytest.raises(ValueError, match="final_sweep_type must exactly match"):
        setups.apply(hfss, simir, backend, context(simir))
    assert hfss.created_setups == []


def plane_wave_case(simir, hfss):
    simir["excitations"] = [{"id": "incident", "kind": "plane_wave"}]
    hfss.oboundary = types.SimpleNamespace(GetExcitations=lambda: ["incident", "Plane Incident Wave"])


def test_plane_wave_adopts_explicitly_different_energy_criterion_without_source_mutation(backend, simir):
    hfss = FakeHfss()
    plane_wave_case(simir, hfss)
    original = copy.deepcopy(simir)
    report = setups.apply(hfss, simir, backend, context(simir))
    props = hfss.created_setups[0].props
    assert props["MaxDeltaE"] == 0.015 and "MaxDeltaS" not in props
    policy = report["setups"][0]["setup_policy"]
    receipt = policy["convergence_criterion_receipt"]
    assert receipt["source_max_delta_s"] == receipt["native_value"] == 0.015
    assert receipt["native_property"] == "MaxDeltaE"
    assert receipt["adopted_criterion_assumption"] is True
    assert receipt["source_convergence_policy_preserved"] is False
    assert receipt["equivalent_conversion"] is False and receipt["original_input_modified"] is False
    assert policy["native_verified"] is False and "observed_props" not in policy
    assert report["setup_excitation_context"]["native_port_names"] == []
    assert report["setup_excitation_context"]["native_roster_verified"] is True
    assert simir == original


@pytest.mark.parametrize("with_old_delta_s", [False, True])
def test_explicit_energy_takes_precedence_over_old_delta_s(backend, simir, with_old_delta_s):
    hfss = FakeHfss(); plane_wave_case(simir, hfss)
    policy = simir["studies"][0]["solver_hints"]["evidence_policy"]
    policy["max_delta_energy"] = 0.006
    if not with_old_delta_s: policy.pop("max_delta_s")
    original = copy.deepcopy(simir)
    report = setups.apply(hfss, simir, backend, context(simir))
    assert hfss.created_setups[0].props["MaxDeltaE"] == 0.006
    receipt = report["setups"][0]["setup_policy"]["convergence_criterion_receipt"]
    assert receipt["adopted_criterion_assumption"] is False
    assert receipt["source_convergence_policy_preserved"] is (not with_old_delta_s)
    assert simir == original


def test_ported_delta_s_is_preserved_and_energy_is_rejected(backend, simir):
    hfss = FakeHfss()
    report = setups.apply(hfss, simir, backend, context(simir))
    assert hfss.created_setups[0].props["MaxDeltaS"] == 0.015
    assert "MaxDeltaE" not in hfss.created_setups[0].props
    assert report["setups"][0]["setup_policy"]["source_convergence_policy_preserved"] is True
    simir["studies"][0]["solver_hints"]["evidence_policy"]["max_delta_energy"] = 0.01
    with pytest.raises(ValueError, match="port-free plane-wave"):
        setups.apply(FakeHfss(), simir, backend, context(simir))


def unexcited_case(simir, hfss):
    simir['excitations'] = []
    hfss.oboundary = types.SimpleNamespace(GetExcitations=lambda: [])
    policy = simir['studies'][0]['solver_hints']['evidence_policy']
    policy['max_delta_energy'] = policy.pop('max_delta_s')


def test_unexcited_source_requires_and_preserves_explicit_energy_metric(backend, simir):
    hfss = FakeHfss(); unexcited_case(simir, hfss)
    original = copy.deepcopy(simir)
    report = setups.apply(hfss, simir, backend, context(simir))
    assert report['setup_excitation_context']['family'] == 'unexcited'
    assert hfss.created_setups[0].props['MaxDeltaE'] == .015
    assert 'MaxDeltaS' not in hfss.created_setups[0].props
    policy = report['setups'][0]['setup_policy']
    assert policy['source_convergence_policy_preserved'] is True
    receipt = policy['convergence_criterion_receipt']
    assert receipt['source_family'] == 'unexcited' and receipt['native_property'] == 'MaxDeltaE'
    assert receipt['adopted_criterion_assumption'] is False and receipt['criterion_changed'] is False
    assert receipt['solve_admission_evaluated'] is False and simir == original


@pytest.mark.parametrize('defect', ['missing_energy', 'conflicting_delta_s'])
def test_unexcited_wrong_or_missing_source_criterion_refuses_before_setup(backend, simir, defect):
    hfss = FakeHfss(); unexcited_case(simir, hfss)
    policy = simir['studies'][0]['solver_hints']['evidence_policy']
    if defect == 'missing_energy': policy.pop('max_delta_energy')
    else: policy['max_delta_s'] = .015
    with pytest.raises(ValueError, match='Unexcited setups require'):
        setups.apply(hfss, simir, backend, context(simir))
    assert hfss.created_setups == []


@pytest.mark.parametrize("roster", [["incident", "Wave Port"], ["other", "Plane Incident Wave"],
                                    ["incident"], ["incident", "Plane Incident Wave", "surprise:1", "Lumped Port"]])
def test_typed_native_source_roster_must_agree_before_setup_creation(backend, simir, roster):
    hfss = FakeHfss(); plane_wave_case(simir, hfss)
    hfss.oboundary = types.SimpleNamespace(GetExcitations=lambda: roster)
    with pytest.raises(RuntimeError, match="roster"):
        setups.apply(hfss, simir, backend, context(simir))
    assert hfss.created_setups == []


def test_multimode_floquet_context_is_ported(backend, simir):
    simir["excitations"] = [{"id": "top", "kind": "floquet_port"}]
    hfss = FakeHfss()
    hfss.oboundary = types.SimpleNamespace(GetExcitations=lambda: ["top:1", "Floquet Port", "top:2", "Floquet Port"])
    report = setups.apply(hfss, simir, backend, context(simir))
    assert report["setup_excitation_context"]["native_port_names"] == ["top"]
    assert hfss.created_setups[0].props["MaxDeltaS"] == 0.015


@pytest.mark.parametrize("value", [0, -1, True, float("nan"), float("inf")])
def test_invalid_energy_never_reaches_native_setup(backend, simir, value):
    hfss = FakeHfss(); plane_wave_case(simir, hfss)
    simir["studies"][0]["solver_hints"]["evidence_policy"]["max_delta_energy"] = value
    with pytest.raises(ValueError, match="invalid adaptive policy"):
        setups.apply(hfss, simir, backend, context(simir))
    assert hfss.created_setups == []


def saved_text(*, metric="MaxDeltaE", value="0.015", frequency="10.125GHz", extra="", appendix=b""):
    return ("$begin 'AnsoftProject'\n$begin 'HFSSModel'\n$begin 'AnalysisSetup'\n$begin 'SolveSetups'\n"
            "$begin 'RF'\nFrequency='"+frequency+"'\n"+metric+"="+value+"\nMinimumPasses=2\n"
            "MinimumConvergedPasses=2\nMaximumPasses=8\nPercentRefinement=25\nBasisOrder=1\n"+extra+
            "$begin 'Sweeps'\n$begin 'Band'\nIsEnabled=true\nType='Discrete'\nRangeType='LinearCount'\n"
            "RangeStart='9.25GHz'\nRangeEnd='11.5GHz'\nRangeCount=101\nSaveFields=true\nSaveRadFields=false\n"
            "$end 'Band'\n$end 'Sweeps'\n"+
            "$end 'RF'\n$end 'SolveSetups'\n$end 'AnalysisSetup'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n").encode()+appendix


def test_saved_native_metric_verified_separately_from_cache_and_appendix(backend, simir, tmp_path):
    hfss = FakeHfss(); plane_wave_case(simir, hfss)
    report = setups.apply(hfss, simir, backend, context(simir))
    path = tmp_path/"model.aedt"
    path.write_bytes(saved_text(frequency="10125MHz", appendix=b"\xff\x00MaxDeltaS=99"))
    verified = setups.verify_saved_setups(path, report["setups"])
    assert verified["verified"] is True
    assert verified["native_reopen_verified"] is False and verified["convergence_verified"] is False
    assert verified["setups"][0]["saved_convergence_properties"] == {"MaxDeltaE": "0.015"}
    assert report["setups"][0]["setup_policy"]["verified"] is False


def test_unexcited_saved_energy_accepts_equivalent_scientific_literal(backend, simir, tmp_path):
    hfss = FakeHfss(); unexcited_case(simir, hfss)
    simir['studies'][0]['solver_hints']['evidence_policy']['max_delta_energy'] = .01
    report = setups.apply(hfss, simir, backend, context(simir))
    path = tmp_path/'unexcited.aedt'; path.write_bytes(saved_text(value='1e-2', frequency='10125MHz'))
    result = setups.verify_saved_setups(path, report['setups'])
    assert result['verified'] is True and result['convergence_verified'] is False
    assert result['setups'][0]['saved_convergence_properties'] == {'MaxDeltaE': '1e-2'}


@pytest.mark.parametrize('raw', [saved_text(value='.02'), saved_text(metric='MaxDeltaS', value='.01'),
    saved_text(value='.01', extra='MaxDeltaS=.01\n'), saved_text(value='NaN'), saved_text(value='Infinity'),
    saved_text(value='1e-999'), saved_text(value='1e999'), saved_text(value='0.01furlong'),
    saved_text(value='.01').replace(b'MaxDeltaE=.01\n', b'')])
def test_unexcited_saved_missing_changed_conflicting_nonfinite_or_underflow_criterion_refuses(backend, simir, tmp_path, raw):
    hfss = FakeHfss(); unexcited_case(simir, hfss)
    simir['studies'][0]['solver_hints']['evidence_policy']['max_delta_energy'] = .01
    report = setups.apply(hfss, simir, backend, context(simir))
    path = tmp_path/'unexcited.aedt'; path.write_bytes(raw)
    with pytest.raises(RuntimeError, match='property mismatch'):
        setups.verify_saved_setups(path, report['setups'])


@pytest.mark.parametrize("raw", [saved_text(value="0.1"), saved_text(metric="MaxDeltaS"),
                                saved_text(frequency="9GHz"), saved_text(extra="MaxDeltaS=0.015\n"),
                                saved_text(extra="MaxDeltaE=0.015\n"),
                                saved_text(value="0.1", appendix=saved_text()),
                                saved_text().replace(b"$end 'AnsoftProject'", b"$end 'Other'")])
def test_saved_false_default_missing_wrong_duplicate_and_appendix_properties_fail(backend, simir, tmp_path, raw):
    hfss = FakeHfss(); plane_wave_case(simir, hfss)
    report = setups.apply(hfss, simir, backend, context(simir))
    path=tmp_path/"model.aedt"; path.write_bytes(raw)
    with pytest.raises(RuntimeError): setups.verify_saved_setups(path, report["setups"])


def test_empty_policy_does_not_adopt_implicit_energy_number(backend, simir, tmp_path):
    hfss=FakeHfss(); plane_wave_case(simir,hfss)
    simir["studies"][0]["solver_hints"].pop("evidence_policy")
    report=setups.apply(hfss,simir,backend,context(simir))
    assert hfss.created_setups[0].props == {"Frequency": "10.125GHz"}
    assert report["setups"][0]["setup_policy"]["convergence_criterion_receipt"] is None
    path=tmp_path/"model.aedt";path.write_bytes(saved_text(value="0.1"))
    result=setups.verify_saved_setups(path,report["setups"])
    assert result["setups"][0]["saved_convergence_properties"] == {"MaxDeltaE": "0.1"}
