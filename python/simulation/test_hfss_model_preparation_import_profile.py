"""Qualified extent100 is explicit, source-bound and preparation-only."""
from copy import deepcopy
import json

import pytest

from simulation.adapters.hfss_construction import model_preparation_import_profile as profile
from simulation.adapters.hfss_construction import model_preparation_cli as cli
from simulation.adapters.hfss_construction import model_preparation as worker
from simulation.adapters.hfss_construction import model_preparation_contract as contract
from simulation.test_hfss_model_preparation_asset_cache import write_tetra
from simulation.test_hfss_model_preparation_contract import finite
from simulation.test_hfss_model_preparation_cache_extent import extent_cache
from simulation.test_hfss_model_preparation_asset_cache import environment, clipboard_lock, import_asset
from simulation.test_hfss_model_preparation_cache_point_tolerance import raw_backend, ORDINARY
from simulation.test_hfss_model_preparation_transaction import model_transaction
from simulation.adapters.hfss_construction import units


@pytest.fixture
def qualified(tmp_path):
    source=tmp_path/'original.stl';write_tetra(source)
    native={'pid':123,'port':456}
    observed={'accepted':True,'full_geometry_verified':True,'connected_components_verified':True,'unmapped_native_objects':[],
        'assets':[{'objects':[{'object_type':'solid','material':'mh81_conductive_pla','model':True,'solve_inside':True}]}]}
    trace={'analyze_calls':0,'blocked_analysis_attempts':[]}
    receipt={'schema':'metaclaw.hfss.native-source-cache-diagnostic/1',
        **dict.fromkeys(('accepted','native_created','native_saved','native_reopened','retained_native_saved','retained_native_reopen_verified'),True),
        'diagnostic_coordinate_frame':'original_source_identity','material_role':'conductive_pla','canonical_model_flag':True,
        'canonical_solve_inside':True,'derivative_used':False,'raw_point_tolerance_override':False,'construction_scale_power':0,
        'source_authority_path':str(source),'reopened_geometry':observed,'retained_geometry':deepcopy(observed),
        'native_extent_readbacks':{str(i):{'model_extent':100,'units':'mm','native_setter_used_for_observation':False} for i in range(3)},
        'native_call_trace':trace,'source_geometry':{'triangle_count':4,'source_edge_count':6}}
    q={'schema':profile.SCHEMA,'accepted':True,'native_model_extent':100,'length_unit':'mm','raw_stl_only':True,
        'source_coordinate_frame':'original_source_identity','complete_native_api_facet_correspondence_verified':True,
        **dict.fromkeys(('derivative_used','native_scale_applied','raw_point_tolerance_override','parent_assembly_transform_qualified_here',
            'physical_condition_prepared','ordinary_default_changed','solve_authorized','rf_qualified','electrical_contacts_resolved'),False),
        'analyze_calls':0,'allowed_explicit_case_ids':['FINITE_SHAPE_SQUARE'],'source_case_id':'FINITE_SHAPE_SQUARE','source_asset_id':'NW_LOWER',
        'ordinary_target_once_placement_and_full_readback_required':True,'native_case_receipt':receipt,'source_authority_path':str(source),
        'native_terminal_trace':deepcopy(trace),'native_cleanup':dict.fromkeys(('accepted','api_returned_true','owned_process_exited','baseline_untouched'),True),
        'outer_dispatch':{'accepted':True,'returncode':0,'tree_before_close':{'active_processes':0}},
        'native_closure':{**dict.fromkeys(('all_original_actor_identities_absent','normal_native_api_release_verified','owned_job_empty_before_close_verified'),True),
            'actor_identities':{'native':native}},'api_phase_comparisons':{},'source_snapshot_path':str(source),
        'source_bytes':source.stat().st_size,'source_unchanged_direct_bytes_verified':True}
    q['native_cleanup']['forced_termination']=False
    for phase in profile.PHASES:
        q['api_phase_comparisons'][phase]={'schema':'metaclaw.hfss_native_api_full_facet_comparison/1','accepted':True,
            'full_native_api_facet_correspondence_verified':True,'native_hfss_called':False,'source_unchanged':True,'capture_unchanged':True,
            'binding':{'native_pid':123,'native_port':456,'phase':phase,'frame':'original_source_identity',
                'design_name':'SourceGeometry' if phase=='source-import' else 'Model'},
            'comparison':{'complete_triangle_count':4,'complete_edge_count':6,**dict.fromkeys(('vertex_bijection_verified',
                'edge_and_face_incidence_bijection_verified','all_original_triangles_verified','source_compatible_closed_orientation_derived',
                'finite_edge_samples_verified'),True)},'thresholds_frozen_before_read':{'coordinate_euclidean_distance_mm':1e-6,
                    'normal_one_minus_dot':1e-9,'volume_relative':1e-4,'volume_absolute_mm3':1e-6}}
    spec=finite();spec['model_id']='FINITE_SHAPE_SQUARE'
    for guard in spec['guard_instances']:guard['asset_path']=str(source)
    canonical=contract.compile_model_spec(spec,source_path=str(tmp_path/'MODEL_SPEC.json'))
    return q,canonical,source


def test_qualified_original_source_retains_whole_case_and_rf_pending(qualified):
    q,c,source=qualified
    result=profile.validate_extent100_case(c,q,source)
    assert result['native_model_extent']==100
    assert result['whole_physical_condition_qualified'] is False and result['analyze_calls']==0
    assert result['all_native_coordinates_strictly_within_500_mm'] is True


@pytest.mark.parametrize('fault',['rf','scale','trace','cleanup','job','missing_phase','wrong_actor','wrong_design','facets',
    'threshold','material','model','extent','bytes','wrong_case','source_changed','placed_range','air_range','sampling_range','mixed_role'])
def test_qualification_and_case_drift_refuses_before_any_native_call(qualified,fault):
    q,c,source=qualified
    p=q['api_phase_comparisons']['retained-reopen']
    if fault=='rf':q['rf_qualified']=True
    elif fault=='scale':q['native_scale_applied']=True
    elif fault=='trace':q['native_terminal_trace']['analyze_calls']=1
    elif fault=='cleanup':q['native_cleanup']['forced_termination']=True
    elif fault=='job':q['outer_dispatch']['tree_before_close']['active_processes']=1
    elif fault=='missing_phase':del q['api_phase_comparisons']['after-reopen']
    elif fault=='wrong_actor':p['binding']['native_pid']=999
    elif fault=='wrong_design':p['binding']['design_name']='Other'
    elif fault=='facets':p['comparison']['complete_triangle_count']=3
    elif fault=='threshold':p['thresholds_frozen_before_read']['coordinate_euclidean_distance_mm']=1e-4
    elif fault=='material':q['native_case_receipt']['retained_geometry']['assets'][0]['objects'][0]['material']='vacuum'
    elif fault=='model':q['native_case_receipt']['retained_geometry']['assets'][0]['objects'][0]['model']=False
    elif fault=='extent':q['native_case_receipt']['native_extent_readbacks']['2']['model_extent']=10000
    elif fault=='bytes':q['source_bytes']+=1
    elif fault=='wrong_case':c['model_id']='FINITE_OTHER'
    elif fault=='source_changed':
        changed=source.with_name('changed.stl');changed.write_bytes(source.read_bytes()+b'changed')
        return _source_drift(c,q,source,changed)
    elif fault=='placed_range':c['geometry_assets'][0]['transform_matrix4x4'][0][3]=500
    elif fault=='air_range':c['original_spec']['boundaries']['initial_air_padding_mm']=500
    elif fault=='sampling_range':c['original_spec']['interior_field_sampling']['diagnostic_z_planes_mm'][0]=500
    else:c['geometry_assets'][0]['material_role']='tpu'
    with pytest.raises(ValueError):profile.validate_extent100_case(c,q,source)


def _source_drift(c,q,source,changed):
    with pytest.raises(ValueError,match='bytes changed'):
        profile.validate_extent100_case(c,q,source,asset_paths={str(source):str(changed)})


def test_cli_freezes_qualified_source_and_profile_then_worker_revalidates(qualified,tmp_path):
    q,c,source=qualified
    output=tmp_path/'retained';output.mkdir();(output/'CANONICAL_INDEX.json').write_text('{}')
    cp=output/'canonical/FINITE_SHAPE_SQUARE.json';cp.parent.mkdir();cp.write_bytes(cli._json_bytes(c))
    qp=tmp_path/'qualification.json';qp.write_text(json.dumps(q))
    compilation={'canonical':[c],'output':str(output),'index_path':str(output/'CANONICAL_INDEX.json')}
    root=tmp_path/'run'
    cli.stage_snapshot(compilation,root,helper_source='"""Inert helper."""\n',native_asset_cache=True,
        native_model_extent=100,native_extent_qualification=qp)
    config=worker.validate_snapshot_config(root)
    assert config['native_import_profile']=={'native_model_extent':100,'qualification_path':'import-profile/qualification.json',
        'source_snapshot_path':'import-profile/qualified-original-source.stl'}
    assert (root/'runtime/import-profile/qualified-original-source.stl').read_bytes()==source.read_bytes()
    assert not list(root.rglob('*.aedt'))
    assert (root/'runtime/hfss_construction/model_preparation_import_profile.py').is_file()


@pytest.mark.parametrize('options',[{'native_model_extent':100},{'native_model_extent':True},
    {'native_model_extent':100,'component_probe_strategy':'native_duplicate_translate'},
    {'native_model_extent':100,'native_asset_cache':False}])
def test_cli_rejects_incomplete_or_mixed_profile_before_staging(qualified,tmp_path,options):
    q,c,_=qualified
    qp=tmp_path/'qualification.json';qp.write_text(json.dumps(q))
    compilation={'canonical':[c],'output':str(tmp_path/'retained'),'index_path':str(tmp_path/'retained/index.json')}
    options={**({'native_asset_cache':True,'native_extent_qualification':qp} if 'component_probe_strategy' in options or options.get('native_asset_cache') is False else {}),**options}
    root=tmp_path/'run'
    with pytest.raises(ValueError):cli.stage_snapshot(compilation,root,**options)
    assert not root.exists()


def test_ordinary_cache_saves_current_owned_projects_and_preserves_every_gate(extent_cache,monkeypatch):
    state=extent_cache;env=state.env
    calls=raw_backend(env,monkeypatch)
    for app in (env.support,env.target):
        original=app.save_project
        monkeypatch.setattr(app,'save_project',lambda path=None,app=app,original=original:original(str(app.saved_path) if path is None else path))
    def apply_current(app,extent,*,project_path,owned_run_root):
        assert extent==100 and Path(project_path)==app.saved_path and Path(owned_run_root)==env.root
        app.extent=100
        assert app.save_project() is True
        return units.observe_native_model_extent(app,100,project_path)
    from pathlib import Path
    monkeypatch.setattr(units,'apply_native_model_extent_current',apply_current)
    cache=env.make(native_model_extent=100,extent_owned_run_root=env.root)
    original_paths={app:app.saved_path for app in (env.support,env.target)}
    result=import_asset(cache,env)
    assert calls==[ORDINARY] and state.captures==[]
    assert result['source_connected_components_verified'] is True
    assert result['target_connected_components_verified'] is True
    assert result['actual_source_extent_observation']['model_extent']==100
    assert result['target_extent_observation']['model_extent']==100
    assert all(app.saved_path==path for app,path in original_paths.items())
    assert not list(env.root.glob('extent100-*.aedt'))


@pytest.mark.parametrize('fault',[None,'working','retained'])
def test_physical_transaction_retains_read_only_constructed_c_and_j_extent_proof(model_transaction,monkeypatch,fault):
    s=model_transaction;events=[]
    def apply(app,extent,*,project_path,owned_run_root):
        events.append(('apply',app,str(project_path)))
        return {'model_extent':100,'saved_project_path':str(project_path)}
    def observe(app,expected,project_path):
        from pathlib import Path
        events.append(('observe',app,str(project_path)))
        if (fault=='working' and Path(project_path).parent==s.root and app is not s.app) or (fault=='retained' and 'retained' in str(project_path)):
            raise RuntimeError('actual saved extent reset')
        return {'model_extent':100,'saved_project_path':str(project_path)}
    monkeypatch.setattr(units,'apply_native_model_extent_current',apply)
    monkeypatch.setattr(units,'observe_native_model_extent',observe)
    kwargs=dict(desktop=s.desktop,hfss_factory=s.factory,backend=object(),asset_paths={"original":"staged"},native_importer=lambda *a:None,
        native_import_profile={'native_model_extent':100},owned_run_root=s.root,delivery_path=s.root/'retained/model.aedt')
    if fault:
        with pytest.raises(RuntimeError,match='extent reset'):worker.prepare_one(s.app,s.canonical,s.root/'model.aedt',**kwargs)
    else:
        report=worker.prepare_one(s.app,s.canonical,s.root/'model.aedt',**kwargs)
        assert report['accepted'] is True and report['retained_native_reopen_verified'] is True
        assert list(report['native_extent_readbacks'])==['initial_owned_target','constructed_saved_target','working_reopen','retained_reopen']
    assert sum(event[0]=='apply' for event in events)==1
