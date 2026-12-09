"""Synthetic receipt fixtures test admission only; they are never RF evidence."""
from copy import deepcopy

import pytest

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_inverse.design60 import compile_candidate60,export_gds60
from metaclaw_solvers.rfic_inverse.physical_checks60 import FILES,NOT_RUN,load_physical_checks
from metaclaw_solvers.rfic_inverse import study60


@pytest.fixture
def proof(tmp_path):
    pytest.importorskip("gdstk")
    root=tmp_path/"synthetic-proof";root.mkdir()
    scene=compile_candidate60()
    yaml_io.write_yaml(root/"candidate.yaml",scene,overwrite=False)
    export_gds60(scene,root/"layout.gds")
    (root/"intended-lvs.cir").write_text("Synthetic unit test schematic, not native evidence")
    executions=[]
    for mode in ("drc","lvs"):
        out=root/mode;out.mkdir()
        (out/"input.gds").write_bytes((root/"layout.gds").read_bytes())
        for name in ("stdout.log","stderr.log"):(out/name).write_text("")
        receipt=dict(id="test_"+mode,status="process_completed",exit_code=0,case="official_PDK_"+mode,
                     engine="KLayout 0.30.5",finished_at="2026-09-25T00:00:00.000+00:00")
        executions.append(receipt)
        options=dict(input=str(out/"input.gds"),topcell="rfic60")
        if mode=="drc":
            options.update(threads="2",tables="main",density="false",no_feol="false",no_beol="false",no_offgrid="false",no_angle="false",disable_extra_rules="false")
            (out/"native.log").write_text("KLayout DRC run for tables 'main' completed")
            (out/"result.lyrdb").write_text("<report-database><top-cell>rfic60</top-cell><items/></report-database>")
            extra=dict(violation_count=0,violating_categories={})
        else:
            options.update(no_simplify="true",top_lvl_pins="true",ignore_top_ports_mismatch="false",disable_tap_extraction="false",net_only="false")
            (out/"native.log").write_text("Starting SG13G2 LVS Comparison in strict port mode.\n[layout_netlist] purge_devices: SKIPPED\nCongratulations! Netlists match.")
            (out/"result.lvsdb").write_text("#%lvsdb-klayout\nSynthetic fixture")
            (out/"schematic.cir").write_bytes((root/"intended-lvs.cir").read_bytes())
            (out/"extracted.cir").write_text(".SUBCKT rfic60\nQ$1 npn13G2\nR$2 rhigh\nC$3 rfcmim\nC$4 rfcmim\nC$5 rfcmim\nR$6 ptap1\n.ENDS")
            extra=dict(comparison_requested=True,netlist_match=True,top_port_mismatch_ignored=False,tap_extraction_enabled=True)
        command=["test_klayout","-b"]
        for key,value in options.items():command.extend(["-rd",key+"="+value])
        yaml_io.write_yaml(out/"result.yaml",dict(schema="metahz.rfic-official-PDK-check/1",engine="KLayout 0.30.5",mode=mode,
            source_top="rfic60",source_layout=str(root/"layout.gds"),native_executed=True,passed=True,receipt=receipt,command=command,**extra),overwrite=False)
    yaml_io.write_yaml(root/"ledger-snapshot.yaml",dict(allocation={"synthetic":True},executions=executions),overwrite=False)
    yaml_io.write_yaml(root/"execution-intent.yaml",dict(allocation={"synthetic":True}),overwrite=False)
    return scene,root


def test_complete_same_candidate_proof_is_separate_from_rf_qualification(proof,tmp_path):
    scene,root=proof
    imported=load_physical_checks(scene,root)
    assert imported["status"]=="scoped_drc_lvs_passed"
    assert imported["physical_rf_qualified"] is False
    before=deepcopy(scene)
    specification=study60.frozen_specification(created_at="2026-09-25T00:00:00.000+00:00")
    ready=study60.readiness(scene,specification,physical_checks=root)
    assert ready["ready"] is False
    assert not any(NOT_RUN in b for b in ready["blockers"])
    assert any("PNGF" in b for b in ready["blockers"])
    assert scene==before
    out=tmp_path/"exported";study60.resolve(out,physical_checks=root)
    assert all((out/"physical-checks"/name).is_file() for name in FILES)
    assert study60.doctor(out)["physical_checks"]["status"]=="scoped_drc_lvs_passed"


@pytest.mark.parametrize("mutation",[
    lambda s:s.update(candidate_id="foreign"),
    lambda s:s["parameters"].update(input_line_width_um=2.5),
    lambda s:s["partition"]["devices"][0]["parameters"].update(Nx=8),
    lambda s:s["layout"]["flattened_shapes"][0]["outer_um"][0].__setitem__(0,123.),
])
def test_proof_never_transfers_to_renamed_or_changed_physical_candidate(proof,mutation):
    scene,root=proof;changed=deepcopy(scene);mutation(changed)
    with pytest.raises(ValueError,match="different candidate"):load_physical_checks(changed,root)


def test_pass_label_cannot_hide_failed_native_receipt(proof):
    scene,root=proof
    path=root/"drc/result.yaml";result=yaml_io.read_yaml(path);result["receipt"]["exit_code"]=1
    yaml_io.write_yaml(path,result,overwrite=True)
    with pytest.raises(ValueError,match="receipt"):load_physical_checks(scene,root)


def test_weakened_lvs_and_missing_raw_proof_are_rejected(proof):
    scene,root=proof
    path=root/"lvs/result.yaml";result=yaml_io.read_yaml(path)
    i=result["command"].index("ignore_top_ports_mismatch=false");result["command"][i]="ignore_top_ports_mismatch=true"
    yaml_io.write_yaml(path,result,overwrite=True)
    with pytest.raises(ValueError,match="Strict independent"):load_physical_checks(scene,root)
    (root/"drc/native.log").unlink()
    with pytest.raises(ValueError,match="missing"):load_physical_checks(scene,root)


def test_receipt_json_does_not_substitute_for_actual_gds_binding(proof):
    scene,root=proof
    import gdstk
    lib=gdstk.read_gds(root/"layout.gds");lib.top_level()[0].add(gdstk.rectangle((220,170),(221,171),layer=134));lib.write_gds(root/"layout.gds")
    with pytest.raises(ValueError,match="GDS polygons differ"):load_physical_checks(scene,root)
