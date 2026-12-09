"""Explicit subset retention keeps validation provenance and the full audit gate."""
from copy import deepcopy
from pathlib import Path
import pytest
from simulation.adapters.hfss_construction import generated_cohort as g
from test_hfss_construction_generated_cohort import fixture, write


def two_case_fixture(tmp_path):
    root, digest, bundle = fixture(tmp_path)
    run = bundle['root']; manifest = g.read_data(run/'runtime/input-manifest.json')
    jobs = g.read_data(run/'runtime/jobs.json')
    jobs[0].update(validation_only=True, validation_purpose='Mesh helper regression validation',
                   validation_origin_run='original_failed_worker', validation_origin_manifest_sha256='a'*64)
    second_case = g.read_data(root/'generation-manifest.json')['cases'][1]
    second_input = run/'runtime/inputs/002/simir_input.json'; second_input.parent.mkdir()
    second_input.write_bytes((root/second_case['input']['path']).read_bytes())
    job = {'source_identity':second_case['case_id'], 'input':'inputs/002/simir_input.json',
           'sha256':g.sha(second_input), 'output':'outputs/002/model.aedt', 'validation_only':True}
    jobs.append(job); write(run/'runtime/jobs.json',jobs)
    write(run/job['output'], {'another_native_fixture':True})
    item = {**job, 'input_sha256':job['sha256'], 'output_sha256':g.sha(run/job['output']),
            'status':'built_saved_reopened', 'saved_project_closed':True, 'fresh_native_open_returned_project':True}
    report = 'outputs/002/job-report.json'; write(run/report,item)
    manifest['files'].update({'jobs.json':g.sha(run/'runtime/jobs.json'),job['input']:job['sha256']})
    manifest['validation_only']=True; write(run/'runtime/input-manifest.json',manifest)
    manifest_sha = g.sha(run/'runtime/input-manifest.json')
    native = g.read_data(run/'native-report.json');native['input_sha256']=manifest_sha
    native['jobs'].append({**item,'report_path':report,'report_sha256':g.sha(run/report)})
    write(run/'native-report.json',native)
    audit = g.read_data(bundle['audit_path']);review=deepcopy(audit['rows'][0])
    review.update(source_identity=job['source_identity'],input_sha256=job['sha256'],output_sha256=item['output_sha256'],
                  job_report_binding={'report_path':report,'report_sha256':g.sha(run/report)})
    audit['rows'].append(review);audit.update(manifest_sha256=manifest_sha,native_report_sha256=g.sha(run/'native-report.json'))
    write(bundle['audit_path'],audit)
    return root,digest,g.completed_reviews(run,bundle['audit_path'],expected_manifest_sha256=manifest_sha,
                                          expected_audit_sha256=g.sha(bundle['audit_path']))


def test_selected_validation_reuses_actual_native_origin_only(tmp_path):
    root,digest,full=two_case_fixture(tmp_path)
    before=g.sha(full['root']/'native-report.json')
    selected=g.select_completed_reviews(full,['0'*64],selection_reason='Explicitly retain an already verified validation artifact')
    result=g.retain_selected_native(root,digest,selected,root.parent/'02-native-aedt')
    assert result['case_count']==1 and result['cases'][0]['case_id']=='0'*64
    provenance=result['cases'][0]['selected_completion_provenance']
    assert provenance['original_manifest_validation_only'] is True
    assert provenance['original_job_validation_only'] is True
    assert provenance['original_validation_purpose']=='Mesh helper regression validation'
    assert provenance['original_native_report_modified'] is False
    assert g.sha(full['root']/'native-report.json')==before and len(full['rows'])==2
    assert not (root.parent/'02-native-aedt/printed_patch'/('1'*20)).exists()
    assert g.retain_selected_native(root,digest,selected,root.parent/'02-native-aedt')==result


@pytest.mark.parametrize('identities',[[],['0'*64,'0'*64],['unknown'],'0'*64])
def test_selection_must_be_explicit_unique_and_completed(tmp_path,identities):
    _,_,full=two_case_fixture(tmp_path)
    with pytest.raises(ValueError,match='Explicit unique'):
        g.select_completed_reviews(full,identities,selection_reason='Explicit selected retention')


@pytest.mark.parametrize('mutation',['unselected_output','selected_rows','reason','full_manifest'])
def test_whole_original_bundle_remains_bound(tmp_path,mutation):
    root,digest,full=two_case_fixture(tmp_path)
    selected=g.select_completed_reviews(full,['0'*64],selection_reason='Explicit selection')
    if mutation=='unselected_output':(full['root']/'outputs/002/model.aedt').write_text('changed')
    elif mutation=='selected_rows':selected['rows']['1'*64]=deepcopy(full['rows']['1'*64])
    elif mutation=='reason':selected['selected_completion_scope']['full_audit_sha256']='0'*64
    else:selected['full_review_bundle']['manifest']['validation_only']=False
    with pytest.raises(ValueError):g.retain_selected_native(root,digest,selected,root.parent/'02-native-aedt')
    assert not (root.parent/'02-native-aedt/native-index.json').exists()


def test_selected_origin_cannot_overwrite_other_validation_history(tmp_path):
    root,digest,full=two_case_fixture(tmp_path)
    selected=g.select_completed_reviews(full,['0'*64],selection_reason='Explicit selection')
    target=root.parent/'02-native-aedt'
    result=g.retain_selected_native(root,digest,selected,target)
    result['cases'][0]['selected_completion_provenance']['original_job_validation_only']=False
    write(target/'native-index.yaml',result)
    with pytest.raises(ValueError,match='selection provenance'):
        g.retain_selected_native(root,digest,selected,target)
