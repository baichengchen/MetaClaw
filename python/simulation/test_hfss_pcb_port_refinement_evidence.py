"""Analytic finite-error fixtures, not native data or a Maxwell solve."""
from copy import deepcopy
from pathlib import Path
import pytest
from simulation.adapters.hfss_construction import pcb_line_canonical as canonical
from simulation.adapters.hfss_construction import pcb_port_mesh_refinement as c
from simulation.test_hfss_pcb_port_observation import actual_summary


def records(tmp_path):
    values=[]
    for i,case in enumerate((c.COARSE,*c.CASES)):
        simir=canonical.bind_v2(case)if i==0 else canonical.bind_port_refinement(case)
        zo=actual_summary(tmp_path/str(i),source=simir['metadata']['canonical_design']['request_sha256'])
        for mode in zo['datasets'][0]['modes']:mode['real_ohm']=[50.+i*.001]
        gamma=dict(schema='metaclaw.pcb-line-port-spectrum/1',case=case,source=simir['metadata']['pcb_line'],
            native_run_id='analytic-inert-'+str(i),project_path=str(tmp_path/str(i)/'board.aedt'),frequency_hz=14.01e9,
            unit_context='alpha:Np/m;beta:rad/m;time:+jwt',modes=[dict(port=p,mode=m,native_expression=f'Gamma({p}:{m})',
                alpha_per_m=.01*m,beta_rad_per_m=300.*m)for p,m in c.MODES])
        values.append(dict(schema=c.MEASUREMENT,case=case,source_request=simir,run_id=gamma['native_run_id'],project_path=gamma['project_path'],
            closure_proof={k:True for k in('api_handles_listener_jobs_closed','source_binding_verified','fresh_P0_clean','artifact_seals_verified')},
            original_analyze_completed=True,fresh_analyze_completed=i!=0,native_2d_convergence_verified=False,
            native_stopping_reason_verified=False,physical_qualified=False,actual_triangle_counts={'P1':(3771,7900,15000)[i],
                'P2':(3799,7901,15001)[i]},Zo_observation=zo,Gamma_spectrum=gamma))
    return values


def test_all_twelve_mode_rows_both_consecutive_pairs_and_original_flags(tmp_path):
    result=c.compare_measurements(records(tmp_path))
    assert result['accepted']is True and result['independent_modal_mesh_refinement_verified']is True
    assert len(result['pairs'])==2 and all(len(pair['rows'])==6 for pair in result['pairs'])
    assert result['Zo_relative_tolerance']==.00025 and result['Gamma_relative_tolerance']==.005 and result['Gamma_floor_per_m']==1e-9
    assert all(result[k]is False for k in('native_2d_convergence_verified','native_stopping_reason_verified','physical_qualified'))


def test_coarse_query_keeps_its_retained_request_identity_without_rebinding_raw_values(tmp_path):
    from simulation.adapters.hfss_construction import pcb_retained_export as retained
    value=records(tmp_path)[0];original=value['source_request']
    query=retained.retained_source(original,tmp_path)
    value['source_request']=query
    value['Zo_observation']=actual_summary(tmp_path/'retained-query',source=query['metadata']['canonical_design']['request_sha256'])
    before=deepcopy(value)
    assert c._measurement(value,c.COARSE)is value and value==before
    assert query['metadata']['canonical_design']['request_sha256']!=original['metadata']['canonical_design']['request_sha256']
    assert value['fresh_analyze_completed']is False and value['native_2d_convergence_verified']is False


@pytest.mark.parametrize('index',[0,1,2])
def test_one_changed_mode_in_any_level_cannot_be_selected_away(tmp_path,index):
    values=records(tmp_path);values[index]['Zo_observation']['datasets'][0]['modes'][5]['real_ohm'][0]+=1.
    result=c.compare_measurements(values)
    assert result['accepted']is False and len(result['pairs'])==2
    assert sum(len(pair['rows'])for pair in result['pairs'])==12
    assert any(not pair['rows'][5]['accepted']for pair in result['pairs'])


def test_original_weak_Gamma_component_gate_remains_despite_small_complex_change(tmp_path):
    values=records(tmp_path);values[1]['Gamma_spectrum']['modes'][0]['alpha_per_m']+=.001
    result=c.compare_measurements(values);row=result['pairs'][0]['rows'][0]
    assert row['Gamma_complex_indicator']<.005 and row['alpha_indicator']>.005
    assert not row['accepted']and not result['accepted']


def test_floor_dominated_component_is_retained_as_absolute_indicator_not_loss_truth(tmp_path):
    values=records(tmp_path)
    for record in values:record['Gamma_spectrum']['modes'][0]['alpha_per_m']=1e-14
    values[1]['Gamma_spectrum']['modes'][0]['alpha_per_m']=1e-11
    result=c.compare_measurements(values);row=result['pairs'][0]['rows'][0]
    assert row['alpha_floor_dominated']is True and row['alpha_indicator']>.005
    assert not result['accepted']and 'never attenuation-loss'in result['floor_acceptance_meaning']


@pytest.mark.parametrize('fault',['missing_mode','mode_order','duplicate_gamma','wrong_SI_context','NaN','zero_Zo',
    'source_geometry','native_flag','same_run','bad_units','missing_closure','extra_record_field'])
def test_complete_source_identity_closure_and_finite_data_are_required(tmp_path,fault):
    values=records(tmp_path);row=values[1]
    if fault=='missing_mode':row['Zo_observation']['datasets'][0]['modes'].pop()
    elif fault=='mode_order':row['Zo_observation']['datasets'][0]['modes'].reverse()
    elif fault=='duplicate_gamma':row['Gamma_spectrum']['modes'][1]=deepcopy(row['Gamma_spectrum']['modes'][0])
    elif fault=='wrong_SI_context':row['Zo_observation']['SI_storage_authority']['siValue']=False
    elif fault=='NaN':row['Gamma_spectrum']['modes'][0]['beta_rad_per_m']=float('nan')
    elif fault=='zero_Zo':
        mode=row['Zo_observation']['datasets'][0]['modes'][0];mode['real_ohm']=[0.];mode['imag_ohm']=[0.]
    elif fault=='source_geometry':row['source_request']['nodes'][0]['geometry']['parameters']['size'][0]+=.01
    elif fault=='native_flag':row['native_stopping_reason_verified']=True
    elif fault=='same_run':
        row['run_id']=values[0]['run_id'];row['Gamma_spectrum']['native_run_id']=row['run_id']
    elif fault=='bad_units':row['Zo_observation']['datasets'][0]['modes'][0]['native_unit']='GHz'
    elif fault=='missing_closure':row['closure_proof']['artifact_seals_verified']=False
    else:row['correction']=1.
    with pytest.raises(ValueError):c.compare_measurements(values)


def test_equal_actual_counts_on_one_or_both_ports_do_not_establish_spatial_refinement(tmp_path):
    values=records(tmp_path)
    values[0]['actual_triangle_counts']={'P1':4000,'P2':4000}
    values[1]['actual_triangle_counts']={'P1':4000,'P2':4000}
    result=c.compare_measurements(values)
    assert not result['accepted']and not result['pairs'][0]['actual_triangles_strictly_increased_on_both_ports']
