"""Independent nominal capacitor equation; native verification is never inferred."""
from copy import deepcopy
import math
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import amplifier_output_block as output

REPO=Path(__file__).resolve().parents[4]
PDK=REPO/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'


def test_actual_compact_equation_explains_retained_native_capacitance_not_pcell_estimate():
    source=output._compact_cap_source(output.cc.MODEL_ROOT)
    # Independent arithmetic from the reviewed raw-dimension cap_typ model,
    # not the PCell's extra10nm. This value was also observed natively.
    expected=(1.5e-15*18.905**2+40e-18*4*18.905)*(1+3.6e-6*(-2)+2e-9*4)
    assert output._compact_capacitance(source,{'w':18.905e-6,'l':18.905e-6})==pytest.approx(expected,rel=1e-14)
    assert expected==pytest.approx(5.391194601249565e-13,rel=1e-10)
    assert 1/(2*math.pi*59e9*expected)>5.
    assert source['temperature_c']==25. and source['nominal_temperature_c']==27.


def test_actual_new_policy_uses_next_legal_compact_size_without_changing_legacy():
    before=output.reactance_recipe(PDK,minimum_frequency_hz=59e9,maximum_series_reactance_ohm=5.)
    value=output.compact_reactance_recipe(PDK,minimum_frequency_hz=59e9,maximum_series_reactance_ohm=5.)
    assert value['recipe']['model_parameters']==pytest.approx({'w':18.915e-6,'l':18.915e-6},abs=1e-18)
    assert value['compact_estimate_f']>=1/(2*math.pi*59e9*5.)
    assert value['pcell_estimate_f']!=value['compact_estimate_f']
    assert value['native_two_drive_verification_required'] is True
    assert value['model_domain_qualified'] is value['physical_qualified'] is value['rf_qualified'] is value['adopted'] is False
    assert value['version']!=output.VERSION and value['matched_gain_requirement_db']==20.
    assert before==output.reactance_recipe(PDK,minimum_frequency_hz=59e9,maximum_series_reactance_ohm=5.)
    assert before['recipe']['model_parameters']['w']==pytest.approx(18.905e-6,abs=1e-18)
    source=value['compact_source'];smaller=18.91e-6
    assert output._compact_capacitance(source,dict(w=smaller,l=smaller))<value['required_capacitance_f']


@pytest.mark.parametrize('defect',['wrapper','core','corner','duplicate','unsupported_temperature'])
def test_changed_or_unimplemented_model_equation_rejected(tmp_path,defect):
    src=output._compact_cap_source(output.cc.MODEL_ROOT)
    for row in src['sources']:(tmp_path/Path(row['path']).name).write_text(row['text'],encoding='latin1')
    path=tmp_path/('cornerCAP.lib' if defect=='corner' else 'capacitors_mod.lib');text=path.read_text(encoding='latin1')
    if defect=='wrapper':text=text.replace('l=l/sf w=w/sf','l=(l+10n)/sf w=w/sf')
    elif defect=='core':text=text.replace('CJ=cap_carea','CJ=cap_carea*2')
    elif defect=='corner':text=text.replace('.param cap_carea = 1.5E-15','.param cap_carea = area_unknown',1)
    elif defect=='duplicate':text+='\n.model cmim_core C (TC1=3.6E-6 TC2=2E-9 TNOM=27 CJ=cap_carea CJSW=40E-18)\n'
    else:text=text.replace('TC1=3.6E-6','TC1=unknown')
    path.write_text(text,encoding='latin1')
    with pytest.raises(ValueError):output._compact_cap_source(tmp_path)


def observation(cap=540e-15,limit=5.):
    policy={'compact_estimate_f':cap,'maximum_series_reactance_ohm':limit}
    loading={'samples':[{'frequency_hz':f,'independent_drives':[
        {'intrinsic_capacitance_from_native_f':cap,'series_impedance_ohm_ri':[.055,-1/(2*math.pi*f*cap)]} for _ in range(2)]}
        for f in output.band.FREQUENCIES]}
    return policy,loading


def test_both_native_drives_at_every_sample_required_and_limit_has_no_acceptance_slack():
    policy,loading=observation();result=output._compact_loading_verdict(policy,loading)
    assert result['status']=='PASS'
    # The actual old x5 circuit has a real, small miss: it stays NOT_MET.
    policy,loading=observation(5.391194601249565e-13)
    assert output._compact_loading_verdict(policy,loading)['status']=='NOT_MET'


@pytest.mark.parametrize('defect',['missing_drive','missing_frequency','frequency_order','cap','nan','boolean','reactance','sign'])
def test_loading_mutations_never_become_estimated_acceptance(defect):
    policy,loading=observation();drive=loading['samples'][0]['independent_drives'][1]
    if defect=='missing_drive':loading['samples'][0]['independent_drives'].pop()
    elif defect=='missing_frequency':loading['samples'].pop()
    elif defect=='frequency_order':loading['samples'].reverse()
    elif defect=='cap':drive['intrinsic_capacitance_from_native_f']*=1.01
    elif defect=='nan':drive['series_impedance_ohm_ri'][1]=float('nan')
    elif defect=='boolean':drive['intrinsic_capacitance_from_native_f']=True
    elif defect=='reactance':drive['series_impedance_ohm_ri'][1]*=.5
    else:drive['series_impedance_ohm_ri'][1]*=-1
    with pytest.raises(ValueError):output._compact_loading_verdict(policy,loading)


@pytest.fixture(scope='module')
def actual_new_preparation(tmp_path_factory):
    task=Path((REPO/'tmp/rfic-codesign08/current-root.txt').read_text().strip())
    original=yaml_io.read_yaml(task/'pa-two-stage-band-comparison-01/baseline/source_diagnostic/request.yaml')
    capsule=Path(next(r['original'] for r in original['snapshots'] if r['path']=='source/capsule.yaml')).parent
    model=Path(next(r['original'] for r in original['snapshots'] if r['path']=='models/cornerCAP.lib')).parent.parent
    out=tmp_path_factory.mktemp('compact_sizing')/'prepared'
    output.prepare_compact_reactance_limited(capsule,out,pdk_source=PDK,artifact_id='compact_sizing_regression',
        maximum_series_reactance_ohm=5.,model_root=model,executable=original['command'][0])
    return out


def test_actual_new_preparation_is_explicit_and_unexecuted(actual_new_preparation):
    sizing=output.validate_compact_prepared(actual_new_preparation)
    request=output.validate_prepared(actual_new_preparation)
    assert request['version']==output.VERSION and sizing['version']==output.COMPACT_SIZING_VERSION
    assert request['output_block']==sizing['recipe'] and request['native_dispatched'] is False
    assert not (actual_new_preparation/'coupling-sizing.yaml').exists()
    with pytest.raises((ValueError,FileNotFoundError)):output.inspect_compact_loading(actual_new_preparation)


@pytest.mark.parametrize('field',['version','compact_estimate_f','pcell_estimate_f','temperature','source','native_two_drive_verification_required'])
def test_actual_policy_tampering_fails_closed(actual_new_preparation,field):
    path=actual_new_preparation/output.COMPACT_SIZING_FILE;old=path.read_bytes();value=yaml_io.read_yaml(path)
    try:
        if field=='temperature':value['compact_source']['temperature_c']=27.
        elif field=='source':value['compact_source']['sources'][0]['text']+='\n* invented\n'
        elif field=='version':value[field]='old'
        elif field=='native_two_drive_verification_required':value[field]=False
        else:value[field]*=1.01
        yaml_io.write_yaml(path,value,overwrite=True)
        with pytest.raises(ValueError):output.validate_compact_prepared(actual_new_preparation)
    finally:path.write_bytes(old)
