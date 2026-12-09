"""Actual primitive cards and standalone geometry; never a solver launch."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import amplifier_cap_match as subject
from metaclaw_solvers.rfic_array.tests.test_amplifier_output_block import synthetic_part,PDK,REPO
from metaclaw_solvers.rfic_array.tests.test_amplifier_two_stage import source


def graph_and_input():
    old=subject.output.single.topology(source('baseline'),'baseline')
    seed=subject.output.topology(old,synthetic_part());part=synthetic_part()
    part.update(id=subject.INPUT,connections={'PLUS':'RF_IN','MINUS':'S1_MATCH'},model_parameters={'w':6e-6,'l':6e-6})
    return seed,part


def test_only_real_input_cmim_changes_after_physical_output_seed():
    seed,part=graph_and_input();before=deepcopy(seed);new=subject.topology(seed,part)
    assert seed==before and new['version']!=seed['version'] and len(new['leaves'])==21
    old={r['id']:r for r in seed['leaves']};now={r['id']:r for r in new['leaves']}
    assert set(old)==set(now) and [i for i in old if old[i]!=now[i]]==['XS1_CQ']
    assert now['XS1_CQ']['source_tail'][0]=='cap_cmim'
    assert {k:float(v) for k,v in (p.split('=') for p in now['XS1_CQ']['source_tail'][1:])}=={'w':6e-6,'l':6e-6}
    assert now['XS1_CQ']['terminals']==['RF_IN','S1_MATCH']
    assert now['LS1_L8']==old['LS1_L8'] and now['XC_INT']==old['XC_INT']
    assert 'output_seed/source_diagnostic/models/cornerCAP.lib' in subject._deck(new)
    assert subject._deck(new).count('\nac lin 1 ')==10


@pytest.mark.parametrize('defect',['roster','pin','model','dimension','source_pin','source_owner'])
def test_no_extra_stage_or_model_substitution(defect):
    seed,part=graph_and_input()
    if defect=='roster':seed['leaves'].pop()
    elif defect=='pin':part['connections']['MINUS']='0'
    elif defect=='model':part['model']='ideal_capacitor'
    elif defect=='dimension':part['model_parameters']['w']=True
    else:
        row=next(r for r in seed['leaves'] if r['id']==subject.INPUT)
        if defect=='source_pin':row['terminals'][1]='S2_MATCH'
        else:row['ownership']='unextracted_circuit_fixture'
    with pytest.raises(ValueError):subject.topology(seed,part)


@pytest.fixture(scope='module')
def actual_prepared(tmp_path_factory):
    task=Path((REPO/'tmp/rfic-codesign08/current-root.txt').read_text().strip())
    old=yaml_io.read_yaml(task/'pa-two-stage-band-comparison-01/baseline/source_diagnostic/request.yaml')
    capsule=Path(next(r['original'] for r in old['snapshots'] if r['path']=='source/capsule.yaml')).parent
    model=Path(next(r['original'] for r in old['snapshots'] if r['path']=='models/cornerCAP.lib')).parent.parent
    out=tmp_path_factory.mktemp('pa_cmim_match')/'prepared'
    subject.prepare(capsule,out,pdk_source=PDK,artifact_id='pa_match_test',input_capacitance_f=50e-15,
        maximum_output_reactance_ohm=5.,model_root=model,executable=old['command'][0])
    return out


def test_actual_source_preparation_reopens_both_process_cells_without_parent_reuse(actual_prepared):
    value=subject.validate_prepared(actual_prepared)
    assert value['temperature_c']==25. and value['reference_ohm']==[50.,50.]
    assert value['input_matching']['requested_f']==50e-15
    assert value['output_block']['source_estimate_f']>=1/(2*subject.output.math.pi*59e9*5.)
    assert value['matched_gain_requirement_db']==20. and value['parent_fit_verified'] is False
    assert all(not value[k] for k in ('physical_qualified','rf_qualified','adopted'))


@pytest.mark.parametrize('defect',['deck','input_mask','pin','seed_request'])
def test_actual_source_mismatch_refuses_readback(actual_prepared,defect):
    import pya
    path=actual_prepared/{'deck':'circuit.cir','input_mask':'input-matching.gds','pin':'input-matching.yaml','seed_request':'output_seed/request.yaml'}[defect]
    prior=path.read_bytes()
    try:
        if defect=='deck':path.write_text(path.read_text().replace('XS1_CQ RF_IN','XS1_CQ RF_OUT'))
        elif defect=='input_mask':
            layout=pya.Layout();layout.read(str(path));cell=layout.cell(subject.INPUT);layer=layout.layer(67,0)
            old=pya.Region(cell.begin_shapes_rec(layer));old.flatten();old.merge();bounds=cell.bbox()
            # The former(-5,-5;-4,-4)DBU box can lie inside the actual plate:
            # insertion then changes no mask union. Mutate beyond the complete
            # cell extent and prove a real polygon delta before validation.
            extra=pya.Box(bounds.right+10,bounds.top+10,bounds.right+12,bounds.top+12)
            assert (old&pya.Region(extra)).is_empty()
            cell.shapes(layer).insert(extra)
            changed=pya.Region(cell.begin_shapes_rec(layer)).merged()
            assert not (old^changed).is_empty() and (changed-old).area()==4
            layout.write(str(path))
        else:
            data=yaml_io.read_yaml(path)
            if defect=='pin':data['terminals'][0]['circuit_binding']['net']='invented'
            else:data['output_block']['requested_f']=100e-15
            yaml_io.write_yaml(path,data,overwrite=True)
        with pytest.raises(ValueError):subject.validate_prepared(actual_prepared)
    finally:path.write_bytes(prior)
