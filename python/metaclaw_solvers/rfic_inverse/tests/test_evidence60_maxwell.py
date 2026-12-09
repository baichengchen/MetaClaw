"""Original-array corruption controls using a synthetic, nonphysical operator."""
from copy import deepcopy
from pathlib import Path
import struct

import numpy as np
import pytest
from scipy import sparse

from metaclaw_core import yaml_io
from metaclaw_solvers.pngf_reference import preparation_records, rfic_contract
from metaclaw_solvers.rfic_inverse import evidence60 as reader, pngf60


def csr_file(path, values, *, selected=0):
    a = sparse.csr_matrix(values,dtype=complex)
    header = (b'MCAPF001'+struct.pack('<QQQ',a.shape[0],a.nnz,selected) if selected else
              b'MCCSR001'+struct.pack('<QQQ',*a.shape,a.nnz))
    path.write_bytes(header+a.indptr.astype('<i8').tobytes()+a.indices.astype('<i8').tobytes()+
        a.data.astype('<c16').tobytes()+
        (np.arange(a.shape[0]-selected,a.shape[0],dtype='<i8').tobytes() if selected else b''))


def synthetic_maxwell(tmp_path,monkeypatch):
    # The low word is essential: without it the first source has residual1.
    a=np.array([[2.**54,2.**54],[0,1]],complex)
    b=np.array([[1,2.**54],[-1,1]],complex)
    c=np.eye(2,dtype=complex)
    high=np.array([[1,0],[-1,1]],complex);low=np.array([[2.**-54,0],[0,0]],complex)
    root=tmp_path/'run';root.mkdir();mat=root/'matrices';mat.mkdir()
    (mat/'states').mkdir();(mat/'field-operators').mkdir();(root/'build').mkdir()
    contract=dict(scene={'synthetic':True},projections={},factor_source_count=2,
        streamed_update_count=0,matrix_dimension=2,design_dofs=2,observation_count=0,
        grid={'maxwell_unknowns':2})
    scene=dict(candidate_id='synthetic-not-physics',ports=[dict(id='p1',reference_ohm=50),dict(id='p2',reference_ohm=50)])
    monkeypatch.setattr(rfic_contract,'validate_contract',lambda _:None)
    monkeypatch.setattr(pngf60,'lower_scene',lambda *a,**k:deepcopy(contract))
    yaml_io.write_yaml(root/'contract.yaml',contract)
    yaml_io.write_yaml(root/'build/build.yaml',dict(schema=preparation_records.BUILD,contract=contract))
    original='/native/synthetic/matrices'
    process=dict(schema=preparation_records.PROCESS,exit_code=0,process_completed=True,timed_out=False,
        command=['/native/synthetic/build/preparation-worker','--output-dir',original,'--stage-log',original+'/stages.yaml'])
    yaml_io.write_yaml(root/'matrices.process.yaml',process)
    apf=mat/'G-60000MHz.apf';csr_file(apf,np.block([[a,b],[c,np.zeros((2,2))]]),selected=2)
    (high+low).astype('<c16').flatten(order='F').tofile(mat/'G-60000MHz.bin')
    for col in range(2):
        prefix=f'column-1-{col}'
        meta=dict(schema='metaclaw.pngf-native-full-state/1',frequency_sequence=1,column=col,
            column_kind='port',source_port_column=col,augmented_unknowns=4,interior_unknowns=2,
            schur_dimension=2,state_representation='complex128_high_plus_low',state_low_required=True,
            vector_dtype='complex128_little_endian',residual_tolerance=1e-10,original_relative_residual=0.)
        for key,suffix,values in [('state_high_file','state-high',high),('state_low_file','state-low',low),('source_file','rhs',b)]:
            name=f'{prefix}.{suffix}.bin';meta[key]=name
            np.r_[values[:,col],[0j,0j]].astype('<c16').tofile(mat/'states'/name)
        yaml_io.write_yaml(mat/'states'/(prefix+'.yaml'),meta)
    fields=mat/'field-operators';stem='G-60000MHz'
    csr_file(fields/(stem+'.eh.csr'),np.vstack([np.eye(2),np.eye(2)]))
    for name in ('physical-epsr','physical-mur'):np.ones(2,dtype='<c16').tofile(fields/(stem+'.'+name+'.bin'))
    yaml_io.write_yaml(fields/(stem+'.yaml'),dict(schema='metaclaw.pngf-native-field-operator/1',
        frequency_hz=60e9,electric_unknowns=2,magnetic_unknowns=2,operator_file=stem+'.eh.csr',
        physical_epsilon_file=stem+'.physical-epsr.bin',physical_mu_file=stem+'.physical-mur.bin',
        material_arrays_include_PML=False,operator_includes_native_PML=True))
    events=[('optional_input_export',{'bytes':apf.stat().st_size}),
        ('matrix_output_admission',{'finite':True,'source_padding_zero':True}),
        ('matrix_output',{'path':original+'/'+stem+'.bin','bytes':64}),
        ('frequency_complete',{}),('campaign_complete',{'completed_frequencies':1,'cuda_teardown_checked':True})]
    records=[dict(schema=preparation_records.STAGE,stage=stage,frequency_hz=0 if stage=='campaign_complete' else 60e9,
        detail=detail) for stage,detail in events]
    (mat/'stages.yaml').write_text(''.join('---\n'+yaml_io.dumps(r) for r in records),encoding='utf-8')
    return scene,root


def read(scene,root):
    return reader.read_pngf_columns(scene,policy=None,frequency_hz=60e9,run_dir=root,
        memory_budget_bytes=16*2**20,timeout_seconds=20)


def test_original_arrays_replay_without_physical_promotion(tmp_path,monkeypatch):
    scene,root=synthetic_maxwell(tmp_path,monkeypatch)
    result=read(scene,root)
    assert max(result['original_equation_residual'])==0
    assert result['raw_data_reproduced'] and not result['physical_eligibility']
    assert not result['physical_source_normalization_verified']


@pytest.mark.parametrize('change',['drop_low','zero_low','source','high','projection','Schur',
    'metadata_redirect','raw_log_path','original_command','completion'])
def test_raw_mutations_cannot_be_hidden_by_success_labels(tmp_path,monkeypatch,change):
    scene,root=synthetic_maxwell(tmp_path,monkeypatch)
    prefix=root/'matrices/states/column-1-0'
    if change=='drop_low':Path(str(prefix)+'.state-low.bin').unlink()
    if change in ('zero_low','source','high','Schur'):
        suffix={'zero_low':'state-low','source':'rhs','high':'state-high','Schur':'state-high'}[change]
        path=Path(str(prefix)+'.'+suffix+'.bin');values=np.fromfile(path,dtype='<c16')
        if change=='zero_low':values[:]=0
        else:values[2 if change=='Schur' else 0]+=1
        values.tofile(path)
    if change=='projection':np.full(4,20+0j,dtype='<c16').tofile(root/'matrices/G-60000MHz.bin')
    if change=='metadata_redirect':
        path=Path(str(prefix)+'.yaml');meta=yaml_io.read_yaml(path);meta['state_low_file']='elsewhere.bin'
        yaml_io.write_yaml(path,meta,overwrite=True)
    if change in ('raw_log_path','completion'):
        path=root/'matrices/stages.yaml';text=path.read_text()
        text=text.replace('/native/synthetic/matrices/G','/native/other/matrices/G') if change=='raw_log_path' else text.replace('cuda_teardown_checked: true','cuda_teardown_checked: false')
        path.write_text(text)
    if change=='original_command':
        path=root/'matrices.process.yaml';value=yaml_io.read_yaml(path);value['command'][0]='/other/build/preparation-worker'
        yaml_io.write_yaml(path,value,overwrite=True)
    with pytest.raises((ValueError,FileNotFoundError)):read(scene,root)


def historical_log(root):
    (root/'matrices').mkdir(parents=True)
    rows=''
    for col in range(2):
        rows+='---\nschema: metaclaw.pngf-preparation-stage/2\nstage: "full_state_output"\ndetail:\n  schema: metaclaw.pngf-preparation-stage/2\n  frequency_sequence: 1\n  column: '+str(col)+'\n  schema: metaclaw.pngf-native-full-state/1\n  frequency_sequence: 1\n  value: 0.25\n'
    (root/'matrices/stages.yaml').write_bytes(rows.encode('utf-8'))
    return rows


@pytest.mark.parametrize('mutation',[None,'numeric','ordinary_schema','missing_event'])
def test_historical_recovery_cannot_change_numeric_content_or_coverage(tmp_path,mutation):
    root=tmp_path/'run';raw=historical_log(root);derived=tmp_path/'derived';derived.mkdir()
    fixed=raw.replace('  schema: metaclaw.pngf-native-full-state/1\n  frequency_sequence: 1\n',
        '  artifact_schema: metaclaw.pngf-native-full-state/1\n  artifact_frequency_sequence: 1\n')
    if mutation=='numeric':fixed=fixed.replace('value: 0.25','value: 0.5')
    if mutation=='ordinary_schema':fixed=fixed.replace('detail:\n  schema:', 'detail:\n  another_schema:')
    if mutation=='missing_event':fixed=fixed.split('---\n')[1];fixed='---\n'+fixed
    (derived/'stages.yaml').write_text(fixed,encoding='utf-8')
    if mutation is None:assert len(reader._recovered_full_state_stages(root,derived,source_count=2))==2
    else:
        with pytest.raises(ValueError):reader._recovered_full_state_stages(root,derived,source_count=2)
    assert (root/'matrices/stages.yaml').read_text()==raw
