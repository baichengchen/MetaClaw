"""Synthetic parser/source-boundary tests; no native execution or qualification."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import learning_circuit as subject


def _json(path,value):
    path.write_text(json.dumps(value),encoding='utf-8')


@pytest.fixture
def prepared(tmp_path):
    models=tmp_path/'models';native=models/'ngspice';native.mkdir(parents=True)
    (models/'LICENSE').write_text('Synthetic source fixture; not IHP provenance')
    (native/'cornerCAP.lib').write_text('.lib cap_typ\n.include capacitors_mod.lib\n.endl cap_typ\n')
    (native/'capacitors_mod.lib').write_text('.subckt cap_cmim PLUS MINUS\n.param w=7u l=7u\n'
        'R1 PLUS 1 r=55m\nC1 1 MINUS cmim_core l=l/sf w=w/sf scale=1\n.ends cap_cmim\n')
    pdk=tmp_path/'pdk';pdk.mkdir()
    _json(pdk/'sg13g2_tech.json',{'techParams':{'cmim_model':'cap_cmim','cmim_minLW':'1.14u','cmim_maxLW':'1m'}})
    source=tmp_path/'component';source.mkdir()
    binding={'project_id':'fixture','design_id':'fixture','design_revision_id':'rev_0001',
        'architecture':'monolithic_on_die','job_id':'fixture','artifact_id':'learning_fixture','component_id':'C1'}
    target={'component_id':'C1','kind':'C','unit':'F','requested_value':75e-15}
    seed={'schema':'metahz.learning-physical-seed/1','targets':[target],'physical_qualified':False}
    scene={'fixture_only':True}
    terminals=[{'terminal':pin,'circuit_binding':{'device':'XC0','pin':pin,'net':net}}
        for pin,net in [('PLUS','P'),('MINUS','N')]]
    component={'schema':'metahz.learning-process-component/1','model':'cap_cmim','primitive':'cmim',
        'physical_qualified':False,'scene':scene,'seed':seed,'artifact_id':'learning_fixture',
        'design_binding':binding,'component_id':'C1','target':target,'terminals':terminals,
        'model_source':str(native/'capacitors_mod.lib'),'process_source':str(pdk),
        'pcell_parameters':{'w':'7.000000u','l':'7.000000u'},
        'sizing':{'width_m':7e-6,'length_m':7e-6,'desired_f':75e-15,'estimated_f':74.6e-15,'extracted_f':None}}
    for name,value in [('component.json',component),('scene.json',scene),('seed.json',seed)]:_json(source/name,value)
    (source/'geometry.gds').write_bytes(b'SYNTHETIC_NOT_VALID_GDS')
    (source/'component.cir').write_text('* Actual generated cmim; learning_fixture\n.subckt learning_cmim P N\n'
        'XC0 P N cap_cmim w=7e-06 l=7e-06 m=1\n.ends learning_cmim\n')
    exe=tmp_path/'never-run.exe';exe.write_bytes(b'NO_EXECUTION')
    dest=tmp_path/'run'
    subject.prepare(source,dest,model_root=models,executable=exe)
    return dest


def _raw(path,values):
    lines=['Title: Synthetic independent parser oracle','Flags: complex',
        f'No. Variables: {len(values)}','No. Points: 1','Variables:']
    lines.extend(f'{i}\t{name}\tvoltage' for i,name in enumerate(values))
    lines.append('Values:')
    for i,value in enumerate(values.values()):
        z=complex(value);lines.append(('0\t' if i==0 else '\t')+f'{z.real:.17g},{z.imag:.17g}')
    path.write_text('\n'.join(lines)+'\n')


def outputs(root):
    request=yaml_io.read_yaml(root/'request.yaml')
    (root/'native.log').write_text('Synthetic parser oracle only\n')
    _raw(root/'op.raw',{'v(p)':0,'i(vdrive)':0})
    for i,f in enumerate(request['frequencies_hz']):
        # Independent circuit oracle: 0.055 ohm in series with exactly 80 fF.
        current=1/complex(.055,-1/(2*3.141592653589793*f*80e-15))
        _raw(root/f'ac_{i}.raw',{'frequency':f,'v(p)':1,'i(vdrive)':-current})
    receipt={'schema':'metahz.rfic-engineering-worker/1','status':'PROCESS_COMPLETED',
        'family':'channel_rf','authority_ref':'received_campaign_authority',
        'command':request['command'],'cwd':str(root),'exit_code':0,
        'process_tree':{'scope':'windows_job_including_descendants','active_processes':0,
            'total_processes':1,'root_exit_code':0,'terminated_by_limit':0},
        'memory':{'scope':'windows_job_committed_memory_including_descendants'},
        'ledger_receipt':{'id':'synthetic_not_native','status':'process_completed',
            'worker_completion_status':'stopped','family':'channel_rf','resources':{
                'operation':'component_dc_ac','subject':'rfic_component','job_dir':str(root),
                'command':request['command']}}}
    yaml_io.write_yaml(root/'execution.yaml',receipt)


def test_actual_subcircuit_is_used_without_ideal_replacement_and_explicit_samples(prepared):
    request=subject.validate_prepared(prepared);text=(prepared/'circuit.cir').read_text()
    assert '.include source/component.cir' in text and '.lib models/cornerCAP.lib cap_typ' in text
    assert 'XDUT P 0 learning_cmim' in text and 'CIDEAL' not in text
    assert text.count('ac lin 1 ')==3
    assert request['physical_qualified'] is request['rf_qualified'] is False
    assert request['required_operation']=='component_dc_ac'


def test_independent_series_rc_parser_preserves_requested_snapped_and_native_values(prepared):
    outputs(prepared);result=subject.parse(prepared)
    assert result['requested_capacitance_F']==75e-15
    assert result['snapped_geometry_estimate_F']==74.6e-15
    assert result['extracted_capacitance_F'] is None
    for row in result['samples']:
        assert row['series_equivalent_capacitance_F']==pytest.approx(80e-15,rel=1e-12,abs=0)
        assert row['series_resistance_ohm']==pytest.approx(.055,rel=1e-10)
        assert row['parallel_equivalent_capacitance_F']<row['series_equivalent_capacitance_F']
    assert result['physical_qualified'] is result['rf_qualified'] is False
    assert result['model_domain_status']=='UNQUALIFIED_FREQUENCY_DOMAIN'


@pytest.mark.parametrize('defect',['source','model','gds','deck','frequency','snapshot','qualified'])
def test_changed_preparation_or_original_fails(prepared,defect):
    request=yaml_io.read_yaml(prepared/'request.yaml')
    if defect in ('source','model','gds','deck'):
        name={'source':'source/component.cir','model':'models/capacitors_mod.lib',
            'gds':'source/geometry.gds','deck':'circuit.cir'}[defect]
        path=prepared/name;path.write_bytes(path.read_bytes()+b'\nchanged')
    else:
        if defect=='frequency':request['frequencies_hz']=[1e9,9e9,60e9]
        elif defect=='qualified':request['physical_qualified']=True
        else:request['snapshots'].pop()
        yaml_io.write_yaml(prepared/'request.yaml',request,overwrite=True)
    with pytest.raises(ValueError):subject.validate_prepared(prepared)


@pytest.mark.parametrize('defect',['missing_receipt','wrong_subject','wrong_operation','bool_exit','live_tree',
    'unknown_completion','wrong_command','resource_kill','missing_sample','wrong_frequency','wrong_current','failure_log','duplicate_variable'])
def test_partial_wrong_or_unowned_native_output_refused(prepared,defect):
    outputs(prepared);path=prepared/'execution.yaml';receipt=yaml_io.read_yaml(path)
    if defect=='missing_receipt':path.unlink()
    elif defect=='missing_sample':(prepared/'ac_1.raw').unlink()
    elif defect=='failure_log':(prepared/'native.log').write_text('Error: unknown parameter\n')
    elif defect in ('wrong_frequency','wrong_current','duplicate_variable'):
        path=prepared/'ac_0.raw';text=path.read_text()
        if defect=='wrong_frequency':text=text.replace('1000000000,0','2000000000,0')
        elif defect=='wrong_current':
            _raw(path,{'frequency':1e9,'v(p)':1,'i(vdrive)':1j});text=path.read_text()
        else:text=text.replace('i(vdrive)','v(p)')
        path.write_text(text)
    else:
        if defect=='wrong_subject':receipt['ledger_receipt']['resources']['subject']='ch_00'
        elif defect=='wrong_operation':receipt['ledger_receipt']['resources']['operation']='component_nonlinear'
        elif defect=='bool_exit':receipt['exit_code']=False
        elif defect=='live_tree':receipt['process_tree']['active_processes']=1
        elif defect=='resource_kill':receipt['process_tree']['terminated_by_limit']=1
        elif defect=='wrong_command':receipt['command']=['arbitrary']
        else:receipt['ledger_receipt']['worker_completion_status']='unknown'
        yaml_io.write_yaml(path,receipt,overwrite=True)
    with pytest.raises((ValueError,FileNotFoundError,KeyError)):subject.parse(prepared)


@pytest.mark.parametrize('values',[[True],[0],[1e9,1e9],[float('nan')],[60e9,1e9]])
def test_invalid_frequency_cases_rejected(values):
    with pytest.raises(ValueError):subject.compile_deck(values,25)


def test_no_existing_attempt_overwrite(prepared):
    request=yaml_io.read_yaml(prepared/'request.yaml')
    with pytest.raises(FileExistsError):subject.prepare(request['component_root'],prepared,
        model_root=request['model_root'],executable=request['command'][0])
