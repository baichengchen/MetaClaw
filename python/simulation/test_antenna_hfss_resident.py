"""No-launch controls for clearing an owned resident solution before timing."""
from types import SimpleNamespace
import pytest
from simulation.adapters.hfss_construction.antenna_resident import clear_solutions, clear_fields_retain_mesh
from simulation.simir.antenna_scene import validate_hfss_numerics


def test_resident_reset_deletes_all_solution_data_and_verifies_native_absence():
    state = {'solved': True}; calls = []
    def delete(*args):
        calls.append(args); state['solved'] = False
    app = SimpleNamespace(odesign=SimpleNamespace(DeleteFullVariation=delete),
        osolution=SimpleNamespace(ListVariations=lambda name: [''] if state['solved'] else []))
    result = clear_solutions(app, 'study_design')
    assert calls == [(['All'], False)]
    assert result['verified'] and all(v == [] for v in result['after_variations'].values())
    assert not any(result['reuse'].values())


@pytest.mark.parametrize('has_before,does_clear', [(False, True), (True, False)])
def test_resident_reset_rejects_saved_answer_or_missing_initial_solve(has_before, does_clear):
    state = {'solved': has_before}
    def delete(*args):
        if does_clear: state['solved'] = False
    app = SimpleNamespace(odesign=SimpleNamespace(DeleteFullVariation=delete),
        osolution=SimpleNamespace(ListVariations=lambda name: [''] if state['solved'] else []))
    with pytest.raises(ValueError): clear_solutions(app, 'study_design')


@pytest.mark.parametrize('count', [0, -1, True, 1.2])
def test_repetition_is_explicit_and_is_not_a_convergence_condition(count):
    with pytest.raises(ValueError): validate_hfss_numerics({'resident_fresh_repeats': count,
        'execution_policy': 'isolated_readonly_dso_v1'})


def test_repetition_requires_owned_isolation_and_keeps_exact_count():
    with pytest.raises(ValueError): validate_hfss_numerics({'resident_fresh_repeats': 2})
    assert validate_hfss_numerics({'resident_fresh_repeats': 2,
        'execution_policy': 'isolated_readonly_dso_v1'})['resident_fresh_repeats'] == 2


@pytest.mark.parametrize('policy', ['rebuild', 'retain_mesh_clear_fields'])
def test_explicit_resident_policy_requires_fresh_repetitions(policy):
    with pytest.raises(ValueError): validate_hfss_numerics({'resident_mesh_policy': policy})
    accepted=validate_hfss_numerics({'resident_mesh_policy':policy,'resident_fresh_repeats':2,
        'execution_policy':'isolated_readonly_dso_v1'})
    assert accepted['resident_mesh_policy']==policy


def retained_app(*,delete_fields=True,delete_mesh=False):
    state={'fields':1,'mesh':1,'matrix':1}; calls=[]
    def delete(*args):
        calls.append(args)
        if delete_fields: state['fields']=0
        if delete_mesh: state['mesh']=0
    app=SimpleNamespace(odesign=SimpleNamespace(DeleteFieldVariation=delete,GetNominalVariation=lambda:''),
        osolution=SimpleNamespace(HasFields=lambda *a:state['fields'],HasMesh=lambda *a:state['mesh'],
                                  HasMatrixData=lambda *a:state['matrix']))
    return app,state,calls


def test_retained_mesh_explicit_native_flags_remove_fields_and_preserve_mesh():
    app,state,calls=retained_app()
    result=clear_fields_retain_mesh(app,'study_design')
    assert calls==[(['All'],False,False,False)]
    assert result['before_state']['mesh'] and result['after_state']['mesh']
    assert all(result['before_state']['fields'].values())
    assert not any(result['after_state']['fields'].values())
    assert result['reuse']['factorization'] is None
    assert result['reuse_allowed']['factorization'] is True
    assert result['fresh_solve_evidence_pending'] is True


@pytest.mark.parametrize('delete_fields,delete_mesh',[(False,False),(True,True)])
def test_field_reset_must_really_delete_fields_without_losing_mesh(delete_fields,delete_mesh):
    app,_,_=retained_app(delete_fields=delete_fields,delete_mesh=delete_mesh)
    with pytest.raises(ValueError): clear_fields_retain_mesh(app,'study_design')


def test_native_flag_never_accepts_a_string_or_missing_value():
    for value in ('1','false',None,2):
        app,state,_=retained_app();state['mesh']=value
        with pytest.raises(ValueError): clear_fields_retain_mesh(app,'study_design')


def fresh_profile():
    return '''  Solution Process        Start Time: 10/09/2026 12:00:02, Host: native
  Matrix Solve            00:00:02   00:00:04  1 G  Matrix size: 2000
  Field Recovery          00:00:01   00:00:02  1 G
  Stop Time: 10/09/2026 12:00:08, Status: Normal Completion
'''


def test_fresh_profile_rejects_old_answer_and_requires_current_matrix_work():
    from datetime import datetime
    from simulation.adapters.hfss_construction.antenna_isolation import fresh_profile_evidence
    before,after=datetime(2026,10,9,12,0,1),datetime(2026,10,9,12,0,9)
    text=fresh_profile()
    result=fresh_profile_evidence(text,before,after,prior_raw='an older solve')
    assert result['new_matrix_solve_and_field_recovery'] is True
    for raw,prior in [(text,text),(text.replace('12:00:02','11:59:58'),None),
                      (text.replace('Matrix Solve','Cached S Data'),None),
                      (text.replace('Field Recovery','Read Saved Fields'),None)]:
        with pytest.raises(ValueError):fresh_profile_evidence(raw,before,after,prior_raw=prior)


def test_project_definition_copy_survives_later_live_project_overwrite(tmp_path):
    from simulation.adapters.hfss_construction.antenna_resident import capture_project_definition
    source=tmp_path/'live.aedt';source.write_bytes(b'first native definition')
    target=tmp_path/'first-project-definition.aedt'
    receipt=capture_project_definition(SimpleNamespace(save_project=lambda:True),source,target)
    source.write_bytes(b'next native evaluation')
    assert target.read_bytes()==b'first native definition'
    assert receipt['native_field_tree_copied'] is False
    assert receipt['live_project_may_be_reused'] is True
    with pytest.raises(ValueError):capture_project_definition(SimpleNamespace(save_project=lambda:True),source,target)
