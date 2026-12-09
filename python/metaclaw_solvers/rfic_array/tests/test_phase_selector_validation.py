"""Real validator transitivity: retain mask/port gates without duplicate traversal.

Expected call counts describe the proposed three-call cleanup. The production
cleanup is deliberately owned separately; this file does not replace validators.
"""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import json
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import phase_control_bus as pairs, phase_rf_output, phase_rf_bus, physical_design

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'


@pytest.fixture(scope='module')
def retained16():
    pytest.importorskip('pya')
    pointer=ROOT/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Retained actual16 unavailable')
    root=Path(pointer.read_text().strip())
    paths=[root/'phase-sel-output-readback-16/positive-summary.yaml',
        root/'phase-sel-output-readback-16/conductor-open-summary.yaml',
        root/'process-phase-sel-output-main_core-16/process-rule-result.yaml']
    if not all(p.is_file() for p in paths):pytest.skip('Actual16 positive/control/main_core not complete')
    positive,negative,drc=[yaml_io.read_yaml(p,max_bytes=64*1024**2) for p in paths]
    assert positive['expected_topology_observed'] is negative['expected_topology_observed'] is True
    assert positive['device_count']==negative['device_count']==48
    assert positive['diagnostic_open'] is False and negative['diagnostic_open'] is True
    assert drc['violation_count']==0 and drc['rule_status']=='NO_VIOLATIONS_IN_SELECTED_SCOPE'
    data=json.loads((root/'phase-sel-output-positive-16/process-geometry.json').read_text())
    return root,next(iter(data['masters'].values()))


def test_output_validation_runs_actual_upstream_chain_once(retained16):
    _,master=retained16;scene=deepcopy(master['scene']);manifest=deepcopy(master['manifest'])
    before=(deepcopy(scene),deepcopy(manifest))
    actual=phase_rf_output.validate_geometry
    with patch.object(phase_rf_output,'validate_geometry',wraps=actual) as calls:
        result=pairs.validate_output_geometry(scene,manifest,pdk_source=PDK)
    assert result['exact_selector_pair_route_control'] is True
    assert calls.call_count==1
    assert calls.call_args.args[0] is scene and calls.call_args.args[1] is manifest
    assert calls.call_args.kwargs=={'pdk_source':PDK}
    assert (scene,manifest)==before


def test_output_admission_runs_actual_input_and_upstream_chain_once(retained16,tmp_path):
    root,_=retained16;base=root/'phase-sel-input-positive-15';read=root/'phase-sel-input-readback-15'
    data=json.loads((base/'process-geometry.json').read_text());master=next(iter(data['masters'].values()))
    copy=physical_design.copy_master(master,base,tmp_path);gds=tmp_path/copy['gds_path'];before=gds.read_bytes()
    ob=json.loads((read/'positive-native-observation.json').read_text())
    positive=yaml_io.read_yaml(read/'positive-summary.yaml',max_bytes=64*1024**2)
    negative=yaml_io.read_yaml(read/'conductor-open-summary.yaml',max_bytes=64*1024**2)
    drc=yaml_io.read_yaml(root/'process-phase-sel-input-main_core-15/process-rule-result.yaml',max_bytes=64*1024**2)
    scene=copy['scene'];manifest=copy['manifest'];original=(deepcopy(scene),deepcopy(manifest));actual=phase_rf_output.validate_geometry
    with patch.object(phase_rf_output,'validate_geometry',wraps=actual) as calls:
        binding=pairs._require(scene,manifest,gds,ob,positive,drc,negative,PDK,row='output')
    assert binding==ob['request_binding'] and calls.call_count==1
    assert calls.call_args.args[0] is scene and calls.call_args.args[1] is manifest
    assert calls.call_args.kwargs=={'pdk_source':PDK}
    assert (scene,manifest)==original and gds.read_bytes()==before


@pytest.mark.parametrize('cell',[phase_rf_bus.CELL,phase_rf_output.CELL,pairs.CELL])
def test_actual_transitive_chain_rejects_old_mask_removal(retained16,cell):
    _,master=retained16;scene=deepcopy(master['scene']);manifest=deepcopy(master['manifest'])
    removed=[s for s in scene['flattened_shapes'] if s['cell_path'].rsplit(':',1)[-1]==cell]
    assert removed,'Required retained actual source mask absent'
    scene['flattened_shapes']=[s for s in scene['flattened_shapes'] if s not in removed]
    with pytest.raises(ValueError):pairs.validate_output_geometry(scene,manifest,pdk_source=PDK)


@pytest.mark.parametrize('location',['canonical','upstream_record','input_selector_record'])
def test_actual_transitive_chain_rejects_port_change(retained16,location):
    _,master=retained16;scene=deepcopy(master['scene']);manifest=deepcopy(master['manifest'])
    ports=(manifest['ports'] if location=='canonical' else manifest[phase_rf_output.KEY]['original_ports']
        if location=='upstream_record' else manifest[pairs.KEY]['original_ports'])
    ports[0]['reference_plane']['origin_m'][0]+=1e-6
    with pytest.raises(ValueError):pairs.validate_output_geometry(scene,manifest,pdk_source=PDK)
