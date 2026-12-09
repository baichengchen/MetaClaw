"""Conditioned source admission is explicit and checked before Desktop creation."""
from copy import deepcopy
import json
import math
from pathlib import Path

import pytest

from simulation.adapters.hfss_construction import data_protocol
from simulation.adapters.hfss_construction import model_preparation as worker
from simulation.adapters.hfss_construction import model_preparation_cli as cli
from simulation.adapters.hfss_construction import model_preparation_faceted_step as converter
from simulation.test_hfss_model_preparation_import_diagnostic import support, staging_fixture


@pytest.fixture
def staged_conditioning(support, monkeypatch):
    compilation, modules, descriptor, original = staging_fixture(support)
    root = support.root / "conditioned-stage"
    cli.stage_snapshot(compilation, root, module_directory=modules, helper_source="pass\n", native_diagnostic=descriptor)
    path = root / "runtime/prep-config.yaml"
    config = data_protocol.loads(path.read_bytes())
    config["native_diagnostic"]["construction_scale_power"] = 8
    config["component_probe_strategy"] = "native_duplicate_translate"
    proofs = []
    def proof(*args, **kwargs):
        proofs.append((args, kwargs))
        return {"static_derivative_validated": True, "length_unit": "mm", "source_to_construction_scale":256,"required_native_model_extent":10000,
                "source_components":[{"bounds_mm":[[-1.,-1.,0.],[1.,1.,1.]]}]}
    monkeypatch.setattr(converter, "validate_faceted_derivative", proof)
    def retain():
        path.write_text(data_protocol.dumps(config), encoding="utf-8")
    retain()
    return root, path, config, proofs, retain, original


def test_power8_descriptor_binds_staged_original_and_proof_before_native_launch(staged_conditioning):
    root, path, config, proofs, _, original = staged_conditioning
    original_bytes = original.read_bytes()
    result = worker.validate_snapshot_config(root)
    assert result == config and len(proofs) == 1
    args, options = proofs[0]
    canonical = json.loads((root / "runtime" / config["cases"][0]["canonical_path"]).read_text())
    asset = next(row for row in canonical["geometry_assets"] if row["asset_id"] == config["native_diagnostic"]["asset_id"])
    assert args[0].resolve() == Path(config["asset_paths"][asset["path"]]).resolve()
    assert options["source_authority_path"] == asset["path"] and options["construction_scale_power"] == 8
    assert all(Path(options[key]).is_file() for key in
               ("conversion_receipt_path", "facet_evidence_path", "independent_schema_receipt_path"))
    assert original.read_bytes() == original_bytes and not list(root.rglob("*.aedt"))


def test_invalid_conditioned_static_proof_refuses_before_any_native_file(staged_conditioning, monkeypatch):
    root, _, _, _, _, _ = staged_conditioning
    def fail(*args, **kwargs):
        raise ValueError("conditioned full-facet source proof differs")
    monkeypatch.setattr(converter, "validate_faceted_derivative", fail)
    with pytest.raises(ValueError, match="full-facet"):
        worker.validate_snapshot_config(root)
    assert not list(root.rglob("*.aedt"))


def test_conditioned_original_cannot_escape_the_bound_runtime(staged_conditioning):
    root, _, config, proofs, retain, _ = staged_conditioning
    original=next(iter(config["asset_paths"]))
    config["asset_paths"][original]=str(root.parent/"stage-source.stl")
    retain()
    with pytest.raises(RuntimeError,match="escapes the bound runtime"):
        worker.validate_snapshot_config(root)
    assert not proofs and not list(root.rglob("*.aedt"))


@pytest.mark.parametrize("coordinate",[200.,50000/256,-50000/256,float("inf")])
def test_actual_conditioned_bounds_at_or_beyond_native_limit_refuse_prelaunch(staged_conditioning,monkeypatch,coordinate):
    root,_,_,_,_,_=staged_conditioning
    def proof(*args,**kwargs):
        return {"static_derivative_validated":True,"length_unit":"mm","source_to_construction_scale":256,"required_native_model_extent":10000,
                "source_components":[{"bounds_mm":[[-1.,-1.,0.],[coordinate,1.,1.]]}]}
    monkeypatch.setattr(converter,"validate_faceted_derivative",proof)
    with pytest.raises(RuntimeError,match="within50000"):
        worker.validate_snapshot_config(root)
    assert not list(root.rglob("*.aedt"))


@pytest.mark.parametrize("extent",[10000,100])
def test_square_power8_bounds_are_admissible_only_for_default_extent_contract(staged_conditioning,monkeypatch,extent):
    root,_,_,_,_,_=staged_conditioning
    def proof(*args,**kwargs):
        return {"static_derivative_validated":True,"length_unit":"mm","source_to_construction_scale":256,
                "required_native_model_extent":extent,"source_components":[{"bounds_mm":[[-113.5,-92.0485,0.],[99.6023,113.5,13.2]]}]}
    monkeypatch.setattr(converter,"validate_faceted_derivative",proof)
    if extent==10000:
        assert worker.validate_snapshot_config(root)["native_diagnostic"]["construction_scale_power"]==8
    else:
        with pytest.raises(RuntimeError,match="extent10000"):
            worker.validate_snapshot_config(root)
    assert not list(root.rglob("*.aedt"))


@pytest.mark.parametrize("change", ["zero", "wrong_power", "old_power10", "bool", "float", "string", "extra", "mixed_extent", "missing", "legacy_native_probe"])
def test_unknown_or_implicit_conditioning_and_legacy_strategy_are_refused(staged_conditioning, change):
    root, _, config, proofs, retain, _ = staged_conditioning
    descriptor = config["native_diagnostic"]
    if change == "zero": descriptor["construction_scale_power"] = 0
    elif change == "wrong_power": descriptor["construction_scale_power"] = 9
    elif change == "old_power10": descriptor["construction_scale_power"] = 10
    elif change == "bool": descriptor["construction_scale_power"] = True
    elif change == "float": descriptor["construction_scale_power"] = 8.
    elif change == "string": descriptor["construction_scale_power"] = "8"
    elif change == "extra": descriptor["heal"] = False
    elif change == "mixed_extent": descriptor["native_model_extent"] = 100
    elif change == "missing": descriptor.pop("schema_receipt_path")
    elif change == "legacy_native_probe": descriptor.pop("construction_scale_power")
    retain()
    with pytest.raises(RuntimeError): worker.validate_snapshot_config(root)
    assert not proofs and not list(root.rglob("*.aedt"))


@pytest.mark.parametrize("role,model", [("tpu", False), ("conductive_pla", False), ("vacuum", True)])
def test_conditioning_is_limited_to_explicitly_modeled_conductive_pla(staged_conditioning, monkeypatch, role, model):
    root, _, config, proofs, _, _ = staged_conditioning
    path = root / "runtime" / config["cases"][0]["canonical_path"]
    canonical = json.loads(path.read_text())
    selected = next(row for row in canonical["geometry_assets"] if row["asset_id"] == config["native_diagnostic"]["asset_id"])
    selected.update(material_role=role, model=model)
    path.write_text(json.dumps(canonical))
    # Isolate this additional diagnostic-policy boundary from the general contract validator.
    monkeypatch.setattr(worker, "validate_preparation_contract", lambda canonical: None)
    with pytest.raises(RuntimeError, match="explicitly modeled conductive PLA"):
        worker.validate_snapshot_config(root)
    assert not proofs and not list(root.rglob("*.aedt"))


def test_legacy_faceted_source_path_keeps_its_existing_strategy_and_no_conditioning_admission(staged_conditioning):
    root, _, config, proofs, retain, _ = staged_conditioning
    config["native_diagnostic"].pop("construction_scale_power")
    config["component_probe_strategy"] = "clipboard_clone"
    before = deepcopy(config)
    retain()
    assert worker.validate_snapshot_config(root) == before and proofs == []


@pytest.fixture
def staged_extent100(staged_conditioning,monkeypatch):
    root,path,config,proofs,retain,original=staged_conditioning
    config["native_diagnostic"].pop("construction_scale_power")
    config["native_diagnostic"]["native_model_extent"]=100
    config["component_probe_strategy"]="clipboard_clone"
    bounds=[[-113.5,-92.04850006103516,0.],[99.6023178100586,113.5,13.199999809265137]]
    evidence={"static_derivative_validated":True,"length_unit":"mm","source_components":[{"bounds_mm":bounds}]}
    def proof(*args,**kwargs):
        proofs.append((args,kwargs))
        return evidence
    monkeypatch.setattr(converter,"validate_faceted_derivative",proof)
    retain()
    return root,path,config,proofs,retain,original,evidence


def test_extent100_preflight_keeps_unscaled_original_and_canonical_pose(staged_extent100):
    root,_,config,proofs,_,original,_=staged_extent100
    before=original.read_bytes();config_before=deepcopy(config)
    assert worker.validate_snapshot_config(root)==config_before and len(proofs)==1
    _,options=proofs[0]
    assert options.get("construction_scale_power",0)==0 and "construction_scale_power" not in options
    assert config["component_probe_strategy"]=="clipboard_clone"
    assert original.read_bytes()==before and not list(root.rglob("*.aedt"))


@pytest.mark.parametrize("change",["float","bool","string","default_extent","scale","native_probe","extra"])
def test_extent100_descriptor_is_exact_and_never_mixed_with_scaling_or_native_duplication(staged_extent100,change):
    root,_,config,proofs,retain,_,_=staged_extent100
    descriptor=config["native_diagnostic"]
    if change=="float":descriptor["native_model_extent"]=100.
    elif change=="bool":descriptor["native_model_extent"]=True
    elif change=="string":descriptor["native_model_extent"]="100"
    elif change=="default_extent":descriptor["native_model_extent"]=10000
    elif change=="scale":descriptor["construction_scale_power"]=8
    elif change=="native_probe":config["component_probe_strategy"]="native_duplicate_translate"
    elif change=="extra":descriptor["heal"]=False
    retain()
    with pytest.raises(RuntimeError):worker.validate_snapshot_config(root)
    assert not proofs and not list(root.rglob("*.aedt"))


@pytest.mark.parametrize("kind",["source_positive","source_negative","additional_component","nan","unit","scaled_proof"])
def test_extent100_uses_every_actual_source_component_and_unscaled_proof(staged_extent100,kind):
    root,_,_,_,_,_,evidence=staged_extent100
    if kind=="source_positive":evidence["source_components"][0]["bounds_mm"][1][0]=500.
    elif kind=="source_negative":evidence["source_components"][0]["bounds_mm"][0][0]=-500.
    elif kind=="additional_component":evidence["source_components"].append({"bounds_mm":[[501.,0.,0.],[502.,1.,1.]]})
    elif kind=="nan":evidence["source_components"][0]["bounds_mm"][1][1]=float("nan")
    elif kind=="unit":evidence["length_unit"]="cm"
    elif kind=="scaled_proof":evidence.update(construction_scale_power=8,source_to_construction_scale=256,construction_to_source_scale=0.00390625)
    with pytest.raises(RuntimeError):worker.validate_snapshot_config(root)
    assert not list(root.rglob("*.aedt"))


@pytest.mark.parametrize("kind",["translation","mixed_rotated_corner"])
def test_extent100_checks_all_eight_canonical_aabb_corners_before_native(staged_extent100,monkeypatch,kind):
    root,_,config,_,_,_,evidence=staged_extent100
    evidence["source_components"]=[{"bounds_mm":[[-1.,-1.,0.],[1.,1.,1.]]}]
    path=root/"runtime"/config["cases"][0]["canonical_path"]
    canonical=json.loads(path.read_text());asset=next(a for a in canonical["geometry_assets"] if a["asset_id"]==config["native_diagnostic"]["asset_id"])
    if kind=="translation":matrix=[[1,0,0,499],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
    else:
        c=math.sqrt(.5)
        matrix=[[c,-c,0,499],[c,c,0,0],[0,0,1,0],[0,0,0,1]]
        # The lower/lower and upper/upper corners fit, but the mixed X/Y corner does not.
        assert abs(matrix[0][0]*-1+matrix[0][1]*-1+499)<500
        assert abs(matrix[0][0]+matrix[0][1]+499)<500
    asset["transform_matrix4x4"]=matrix;path.write_text(json.dumps(canonical))
    monkeypatch.setattr(worker,"validate_preparation_contract",lambda canonical:None)
    with pytest.raises(RuntimeError,match="canonical placed bounds"):
        worker.validate_snapshot_config(root)
    assert not list(root.rglob("*.aedt"))


@pytest.mark.parametrize("role,model",[("tpu",False),("conductive_pla",False)])
def test_extent100_is_restricted_to_modeled_conductive_pla(staged_extent100,monkeypatch,role,model):
    root,_,config,proofs,_,_,_=staged_extent100
    path=root/"runtime"/config["cases"][0]["canonical_path"]
    canonical=json.loads(path.read_text());asset=next(a for a in canonical["geometry_assets"] if a["asset_id"]==config["native_diagnostic"]["asset_id"])
    asset.update(material_role=role,model=model);path.write_text(json.dumps(canonical))
    monkeypatch.setattr(worker,"validate_preparation_contract",lambda canonical:None)
    with pytest.raises(RuntimeError,match="modeled conductive PLA"):
        worker.validate_snapshot_config(root)
    assert not proofs and not list(root.rglob("*.aedt"))
