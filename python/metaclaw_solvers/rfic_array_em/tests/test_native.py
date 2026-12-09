from copy import deepcopy
from datetime import datetime,timezone,timedelta
from pathlib import Path
import pytest
from metaclaw_core.rfdesign import create_project
from metaclaw_solvers.rfic_array_em import native
from simulation.adapters.hfss_construction import canonical_design
from simulation.adapters.hfss_adapter import HfssPyaedtAdapter,render_hfss_pyaedt_script
from simulation.simir.validate import validate_simir


def request(channels=(0,)):
    return native.build_request(create_project(),created_at='2026-10-02T14:12:00.000+00:00',channels=channels,
        execution={'purpose':'qualification','wall_seconds':1800,'memory_bytes':8*1024**3,
            'deadline_utc':(datetime.now(timezone.utc)+timedelta(seconds=1790)).isoformat(),
            'maximum_export_bytes':16*1024**2,'external_supervisor_required':True},theta_count=4,phi_count=8)


def test_canonical_array_source_complete_and_reconstructable():
    simir=request(tuple(range(16)))
    assert validate_simir(simir)==[]
    assessment=HfssPyaedtAdapter().assess(simir)
    assert assessment.compatible,[x.to_dict() for x in assessment.losses]
    assert native.validate_input(simir,require_native=True)['channels']==list(range(16))
    assert canonical_design.validate_design(simir,rebuild=True,family_hooks=native.family_hooks())['kind']=='rfic_array'
    assert canonical_design.purpose_for('rfic_array')=='canonical-rfic-array-solve-v1'
    assert len(simir['excitations'])==16
    from simulation.adapters.hfss_construction.backend import load_backend
    assert load_backend().inline_resource_policy_spec(simir['studies'][0])['valid']
    assert simir['studies'][0]['outputs'][0]['properties']['sweep']=='ArrayDiscrete'
    broken=deepcopy(simir);broken['nodes'][0]['geometry']['parameters']['size'][0]*=2
    with pytest.raises(ValueError,match='reconstruction'):native.validate_input(broken)
    wrong=deepcopy(simir['metadata']['canonical_design']['request']['resource_policy']);wrong['requested_cores']=8
    with pytest.raises(ValueError,match='resource allocation'):
        native.build_request(create_project(),created_at=simir['metadata']['created_at'],channels=[0],
            execution=simir['metadata']['canonical_design']['request']['execution'],resource_policy=wrong)


def test_native_hooks_cannot_use_request_callbacks_or_other_family(tmp_path):
    simir=request()
    with pytest.raises(ValueError,match='reviewed'):
        HfssPyaedtAdapter().translate(simir,tmp_path/'bad',runner_renderer=lambda s:s)
    assert HfssPyaedtAdapter().translate(simir,tmp_path/'array',runner_renderer=native.render_runner).success
    with pytest.raises(ValueError,match='Array requires'):
        canonical_design.require_array_hooks(canonical_design.Rfic60FamilyHooks(None,None,None,None))
    support=native.bound_support()
    assert all(Path(p).is_file() for p in support.values())
    assert 'hfss/metaclaw_solvers/rfic_array_em/readback.py' in support
    compiled=native.render_runner(render_hfss_pyaedt_script())
    compile(compiled,'array-runner','exec')


def test_budget_source_roster_and_cancel_fail_closed(tmp_path):
    simir=request()
    assert native.bind_sources(simir,['port_ant_ch_00:1','Lumped Port'])['native_source_order']==['port_ant_ch_00:1']
    with pytest.raises(ValueError,match='roster'):native.bind_sources(simir,['port_ant_ch_01:1','Lumped Port'])
    (tmp_path/'CANCEL').write_text('cancel')
    with pytest.raises(ValueError,match='cancellation'):
        native.checkpoint(simir,type('Paths',(),{'checkpoint_dir':tmp_path/'checkpoints'})(),'before_solve')
    bad=deepcopy(simir['metadata']['canonical_design']['request']['execution']);bad['external_supervisor_required']=False
    with pytest.raises(ValueError,match='allocation'):
        native.build_request(create_project(),created_at='2026-10-02T14:12:00.000+00:00',channels=[0],execution=bad)


def test_sampling_is_frozen_across_numeric_library_roundoff():
    simir=request();source=simir['metadata']['canonical_design']['request']
    sampling=deepcopy(source['sampling']);sampling['grid']['weights_sr'][0]+=1e-16
    restored=native.build_request(source['project'],created_at=simir['metadata']['created_at'],channels=source['channels'],
        execution=source['execution'],theta_count=source['theta_count'],phi_count=source['phi_count'],sampling=sampling)
    assert restored['metadata']['rfic_array']['export_plan']['grid']==sampling['grid']
    native.validate_input(restored)
    sampling['grid']['weights_sr'][0]+=.01
    with pytest.raises(ValueError,match='Gaussian'):
        native.build_request(source['project'],created_at=simir['metadata']['created_at'],channels=source['channels'],
            execution=source['execution'],theta_count=source['theta_count'],phi_count=source['phi_count'],sampling=sampling)


def test_array_job_memory_real_windows_limit_without_process():
    import os
    if os.name!='nt':pytest.skip('Windows Job limit test')
    from metaclaw_hfss.runtime.design_host import _array_job_memory
    from metaclaw_hfss.filter_pair.job import OwnedWindowsJob
    simir=request()
    with OwnedWindowsJob('0'*64,unnamed=True) as job:
        record=_array_job_memory(job,simir,configure=True)
        assert record['enforced_limit_bytes']==8*1024**3 and record['peak_job_committed_bytes']==0
        assert _array_job_memory(job,simir)==record


def test_early_dispatch_failure_is_retained_only_in_bound_root(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from metaclaw_core import yaml_io
    expected={'type':'ValueError','message':'inline resource policy differs'}
    monkeypatch.setattr(canonical_design,'dispatch',lambda *a,**kw:(2,{'stage':'validation','error':expected}))
    (tmp_path/'evidence').mkdir()
    writes=[]
    def write(path,data):
        writes.append(path)
        assert path==tmp_path/'evidence/array-dispatch-failure.yaml'
        yaml_io.write_yaml(path,data)
    code,report=native.dispatch(SimpleNamespace(run_id='failed_source'),
        bound_runtime={'root':str(tmp_path/'bound-runtime')},backend=SimpleNamespace(write_json_create_once=write),
        evidence_dir=tmp_path/'untrusted-output-argument')
    assert code==2 and len(writes)==1
    receipt=yaml_io.read_yaml(writes[0])
    assert receipt['error']==expected and receipt['solver_execution_verified'] is False
    assert not (tmp_path/'untrusted-output-argument').exists()


def test_array_renderer_preparation_failure_blocks_preflight_before_dispatch():
    from types import SimpleNamespace
    source='import types\ndef generated_runner_preflight(*args):\n    return {"success":True,"preflight":True}\ndef main():\n    raise AssertionError("No native entrypoint in this test")\nif __name__ == "__main__":\n    raise SystemExit(main())\n'
    scope={'__name__':'offline_renderer_test'}
    exec(compile(native.render_runner(source),'renderer_preflight','exec'),scope)
    def reject(*args,**kwargs):raise ValueError('closed resource policy differs')
    scope['rfic_array_bound_module']=lambda *args:SimpleNamespace(preflight=reject)
    result=scope['generated_runner_preflight'](None,None,None,None,None)
    assert result['success'] is False and result['preflight'] is True
    assert result['array_preparation']['message']=='closed resource policy differs'
    assert result['array_preparation']['solver_execution_verified'] is False
    scope['rfic_array_bound_module']=lambda *args:SimpleNamespace(preflight=lambda *a,**kw:{'canonical_preparation_verified':True})
    result=scope['generated_runner_preflight'](None,None,None,None,None)
    assert result['success'] is True and result['array_preparation']['canonical_preparation_verified']


def test_mesh_reopen_accepts_proven_empty_plan_and_rejects_missing_assignment_evidence():
    empty={'mesh_refinements':[],'saved_mesh_verification':{'verified':True,'operations':[]}}
    assert canonical_design.reopen_mesh_record(empty)=={'operations':[]}
    declared=deepcopy(empty);declared['mesh_refinements']=[{'name':'wire_length'}]
    with pytest.raises(ValueError,match='Missing native assignment'):canonical_design.reopen_mesh_record(declared)
    unverified=deepcopy(empty);unverified['saved_mesh_verification']['verified']=False
    with pytest.raises(ValueError,match='Missing native assignment'):canonical_design.reopen_mesh_record(unverified)
    explicit={'operations':[{'name':'wire_length','assignment_names':['wire']} ]}
    declared['native_mesh_readback']=explicit
    assert canonical_design.reopen_mesh_record(declared) is explicit


def test_adaptive_extension_changes_only_pass_cap_preserving_convergence_threshold():
    simir=request();r=simir['metadata']['canonical_design']['request']
    extended=native.build_request(r['project'],created_at=simir['metadata']['created_at'],channels=r['channels'],
        execution=r['execution'],theta_count=r['theta_count'],phi_count=r['phi_count'],sampling=r['sampling'],
        resource_policy=r['resource_policy'],adaptive_controls={'maximum_passes':16})
    native.validate_input(extended)
    assert extended['nodes']==simir['nodes'] and extended['excitations']==simir['excitations']
    before=simir['studies'][0]['solver_hints']['evidence_policy']
    after=extended['studies'][0]['solver_hints']['evidence_policy']
    assert {k:v for k,v in after.items() if k!='maximum_passes'}=={k:v for k,v in before.items() if k!='maximum_passes'}
    assert after['maximum_passes']==16 and after['max_delta_s']==.01 and after['minimum_converged_passes']==2
    with pytest.raises(ValueError,match='bounded adaptive'):
        native.build_request(r['project'],created_at=simir['metadata']['created_at'],channels=r['channels'],
            execution=r['execution'],adaptive_controls={'maximum_passes':16,'max_delta_s':.03})


def test_local_mesh_targets_only_port_and_feed_surfaces_with_unchanged_physics():
    from simulation.adapters.hfss_construction.backend import load_backend
    simir=request(tuple(range(16)));r=simir['metadata']['canonical_design']['request']
    local=native.build_request(r['project'],created_at=simir['metadata']['created_at'],channels=r['channels'],
        execution=r['execution'],theta_count=r['theta_count'],phi_count=r['phi_count'],sampling=r['sampling'],
        resource_policy=r['resource_policy'],mesh_controls={'profile':'port-feed-surface-v1'})
    native.validate_input(local)
    assert validate_simir(local)==[]
    assert HfssPyaedtAdapter().assess(local).compatible
    for field in ('nodes','frames','excitations','materials'):
        assert local[field]==simir[field]
    refinements=local['studies'][0]['mesh']['local_refinements']
    assert len(refinements)==32 and all(x['inside_selection'] is False for x in refinements)
    nodes={n['id']:n['label'] for n in local['nodes']}
    assert sum(nodes[x['target']].endswith('.port_sheet') and x['max_cell_size']['value']==.002 for x in refinements)==16
    assert sum(nodes[x['target']].endswith('.trace_antenna_side') and x['max_cell_size']['value']==.005 for x in refinements)==16
    assert local['studies'][0]['solver_hints']['evidence_policy']==simir['studies'][0]['solver_hints']['evidence_policy']
    with pytest.raises(ValueError,match='Reviewed local'):
        native.build_request(r['project'],created_at=simir['metadata']['created_at'],channels=r['channels'],
            execution=r['execution'],mesh_controls={'profile':'port-feed-surface-v1','inside_selection':True})
