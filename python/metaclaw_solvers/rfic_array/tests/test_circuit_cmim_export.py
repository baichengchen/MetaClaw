"""Author boundary with explicit nonexecuting parser doubles and exact bytes."""
from copy import deepcopy
import pytest
from metaclaw_core import rfdesign,yaml_io
from metaclaw_core.rfdesign.tests.test_circuit_cmim_candidates import supplied_cmim
from metaclaw_solvers.rfic_array import amplifier_cap_match as matching
from metaclaw_solvers.rfic_array import circuit_diagnostic_export as export


def fixture(tmp_path,monkeypatch):
    project,entry=supplied_cmim();candidate=entry.pop('cmim_candidates')[0]
    bundle=rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})
    root=tmp_path/candidate['case'];source=root/'output_seed/source_diagnostic/source';source.mkdir(parents=True)
    pdk=tmp_path/'pdk';pdk.mkdir();model=pdk/'source.py';model.write_text('# synthetic PCell source, never executed')
    executable=tmp_path/'NOT_EXECUTABLE';executable.write_bytes(b'never executed')
    original=tmp_path/'model.lib';original.write_text('* synthetic model, never executed')
    yaml_io.write_yaml(source/'project.yaml',project)
    yaml_io.write_yaml(source.parent/'request.yaml',dict(snapshots=[dict(original=str(original))],command=[str(executable)]))
    yaml_io.write_yaml(root/'request.yaml',dict(pdk_source=str(pdk)))
    report=dict(request=dict(source_binding=candidate['source_binding']),synthetic_only=True)
    retained=root.parent/(root.name+'-readback')/'diagnostic.yaml';retained.parent.mkdir();yaml_io.write_yaml(retained,report)
    calls=[]
    def parse(path):calls.append(path);return deepcopy(report)
    monkeypatch.setattr(matching,'parse',parse)
    monkeypatch.setattr(matching.output,'_pcell_files',lambda path:[('source.py',model)])
    monkeypatch.setattr(export,'_cmim_candidate',lambda value,path:deepcopy(candidate))
    return bundle,root,report,candidate,calls,original,model,retained


def test_author_replays_and_preserves_all_prior_fields_without_pruning(tmp_path,monkeypatch):
    bundle,root,_,candidate,calls,*_=fixture(tmp_path,monkeypatch);before=deepcopy(bundle)
    result=export.extend_cmim_candidates(bundle,candidate_roots=[root],comparison_id='synthetic_comparison')
    assert calls==[root] and bundle==before
    assert result['circuit_diagnostics']['synthetic_comparison'].pop('cmim_candidates')==[candidate]
    assert result==before


def test_retained_success_cannot_replace_fresh_parse(tmp_path,monkeypatch):
    bundle,root,report,_,_,_,_,retained=fixture(tmp_path,monkeypatch)
    yaml_io.write_yaml(retained,dict(report,forged=True),overwrite=True)
    with pytest.raises(ValueError,match='actual native/source replay'):
        export.extend_cmim_candidates(bundle,candidate_roots=[root],comparison_id='synthetic_comparison')


@pytest.mark.parametrize('mutation',['source_bytes','pcell_bytes','candidate_member','retained_bytes','project'])
def test_inputs_remain_current_through_parser_and_final_authoring(tmp_path,monkeypatch,mutation):
    bundle,root,report,_,_,original,model,retained=fixture(tmp_path,monkeypatch)
    def parse(path):
        if mutation=='source_bytes':original.write_text('* changed original native model')
        elif mutation=='pcell_bytes':model.write_text('# changed PCell bytes')
        elif mutation=='candidate_member':(root/'new-member.txt').write_text('changed membership')
        elif mutation=='retained_bytes':yaml_io.write_yaml(retained,dict(report,changed=True),overwrite=True)
        else:
            path=root/'output_seed/source_diagnostic/source/project.yaml';p=yaml_io.read_yaml(path);p['design_id']='other';yaml_io.write_yaml(path,p,overwrite=True)
        return deepcopy(report)
    monkeypatch.setattr(matching,'parse',parse)
    with pytest.raises(ValueError):export.extend_cmim_candidates(bundle,candidate_roots=[root],comparison_id='synthetic_comparison')


def test_duplicate_roots_rejected_before_any_parser(tmp_path,monkeypatch):
    bundle,root,_,_,calls,*_=fixture(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='Duplicate'):export.extend_cmim_candidates(bundle,candidate_roots=[root,root],comparison_id='synthetic_comparison')
    assert calls==[]


def test_final_portable_validation_cannot_change_captured_source(tmp_path,monkeypatch):
    bundle,root,_,_,_,original,*_=fixture(tmp_path,monkeypatch)
    real=export.contract.validate_entries
    def validate(value,**kwargs):
        result=real(value,**kwargs)
        if value and next(iter(value.values())).get('cmim_candidates'):original.write_text('* changed during final admission')
        return result
    monkeypatch.setattr(export.contract,'validate_entries',validate)
    with pytest.raises(ValueError,match='Evidence bytes changed'):
        export.extend_cmim_candidates(bundle,candidate_roots=[root],comparison_id='synthetic_comparison')


def parser_shaped_report(tmp_path,monkeypatch):
    """Synthetic algebraic report, with the actual parser's singleton vectors."""
    project,entry=supplied_cmim();candidate=entry.pop('cmim_candidates')[0]
    report=deepcopy(candidate);request=deepcopy(candidate)
    request.update(development_artifact_id=candidate['id'],schema=candidate['source_schema'],version=candidate['source_version'],
        case=candidate['source_case'],cwd=candidate['source_request_cwd'],topology={'leaves':deepcopy(candidate['source_leaves'])})
    report['request']=request
    for sample in report['samples']:
        for key in ('k_factor','delta_magnitude','unconditionally_stable'):
            sample['frequency_local_linear_stability'][key]=[sample['frequency_local_linear_stability'][key]]
    geometry={}
    for part,key,gds,metadata in zip(candidate['cmims'],('input_matching','output_block'),
        ('input-matching.gds','output_seed/output-block.gds'),('input-matching.yaml','output_seed/output-block.yaml'),strict=True):
        recipe=dict(id=part['id'],requested_f=part['requested_f'],source_estimate_f=part['pcell_estimate_f'],
            model_parameters=deepcopy(part['model_parameters']),ownership=deepcopy(part['ownership']))
        request[key]=recipe;path=tmp_path/metadata;path.parent.mkdir(parents=True,exist_ok=True)
        yaml_io.write_yaml(path,{'recipe':deepcopy(recipe)})
        geometry[tmp_path/gds]=deepcopy(part['geometry'])
    monkeypatch.setattr(export,'_cmim_mask_projection',lambda path,record:deepcopy(geometry[path]))
    return project,entry,candidate,report


def test_real_candidate_projection_preserves_numbers_and_reopens_singleton_stability(tmp_path,monkeypatch):
    project,entry,expected,report=parser_shaped_report(tmp_path,monkeypatch);before=deepcopy(report)
    actual=export._cmim_candidate(report,tmp_path)
    assert actual==expected and report==before
    entry['cmim_candidates']=[actual]
    bundle=rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})
    assert not export.has_errors(rfdesign.reopen_bundle(bundle)['issues'])


@pytest.mark.parametrize('field',('k_factor','delta_magnitude','unconditionally_stable'))
@pytest.mark.parametrize('defect',('empty','multiple','scalar','wrong_type'))
def test_candidate_projection_refuses_ambiguous_native_stability_vectors(tmp_path,monkeypatch,field,defect):
    _,_,_,report=parser_shaped_report(tmp_path,monkeypatch)
    stability=report['samples'][0]['frequency_local_linear_stability'];old=stability[field][0]
    stability[field]={'empty':[],'multiple':[old,old],'scalar':old,
        'wrong_type':[1 if field=='unconditionally_stable' else True]}[defect]
    with pytest.raises(ValueError,match='native stability'):
        export._cmim_candidate(report,tmp_path)


def test_projected_stability_still_requires_exact_s_matrix_consistency(tmp_path,monkeypatch):
    project,entry,_,report=parser_shaped_report(tmp_path,monkeypatch)
    report['samples'][0]['frequency_local_linear_stability']['k_factor'][0]+=1
    entry['cmim_candidates']=[export._cmim_candidate(report,tmp_path)]
    with pytest.raises(ValueError,match='Stability'):
        rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})


def compact_parser_report(tmp_path,monkeypatch):
    from metaclaw_core.rfdesign.tests.test_circuit_cmim_compact import supplied_compact
    project,entry,_,report=parser_shaped_report(tmp_path,monkeypatch)
    expected=supplied_compact()[1]['cmim_candidates'][0]
    report['request'].update(version=export.contract.CMIM_COMPACT_VERSION,
        output_coupling_policy=export.contract.CMIM_COUPLING_POLICY)
    report['output_coupling_policy']=dict(version=export.contract.CMIM_COUPLING_POLICY,
        maximum_series_reactance_ohm=5.,recipe=deepcopy(report['request']['output_block']),
        compact_source={'sources':[{'text':'SYNTHETIC PRIVATE MODEL TEXT MUST NOT BE EMBEDDED'}]})
    report['native_output_loading_constraint']=deepcopy(expected['native_output_loading_constraint'])
    return project,entry,expected,report


def test_compact_projection_keeps_actual_constraint_but_not_model_source_text(tmp_path,monkeypatch):
    import json
    project,entry,expected,report=compact_parser_report(tmp_path,monkeypatch);before=deepcopy(report)
    candidate=export._cmim_candidate(report,tmp_path)
    assert candidate==expected and report==before
    assert 'SYNTHETIC PRIVATE MODEL TEXT' not in json.dumps(candidate)
    entry['cmim_candidates']=[candidate]
    bundle=rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})
    assert not export.has_errors(rfdesign.reopen_bundle(bundle)['issues'])


@pytest.mark.parametrize('defect',('request_policy','sizing_policy','recipe','bound','status','maximum'))
def test_compact_author_cannot_substitute_policy_recipe_or_measured_outcome(tmp_path,monkeypatch,defect):
    project,entry,_,report=compact_parser_report(tmp_path,monkeypatch)
    if defect=='request_policy':report['request']['output_coupling_policy']='unreviewed'
    elif defect=='sizing_policy':report['output_coupling_policy']['version']='unreviewed'
    elif defect=='recipe':report['output_coupling_policy']['recipe']['model_parameters']['w']+=.005e-6
    elif defect=='bound':report['output_coupling_policy']['maximum_series_reactance_ohm']=6.
    elif defect=='status':report['native_output_loading_constraint']['status']='NOT_MET'
    else:report['native_output_loading_constraint']['maximum_observed_reactance_ohm']=4.
    with pytest.raises(ValueError):
        entry['cmim_candidates']=[export._cmim_candidate(report,tmp_path)]
        rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})
