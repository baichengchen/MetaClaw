"""Production CLI preparation and admission boundaries; no extractor dispatch."""
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import __main__ as cli, extraction_backend

ROOT=Path(__file__).resolve().parents[4]
EVIDENCE=ROOT/'research/artifacts/rfic-engineering-v4-20261002'


def test_fixture_cli_prepares_actual_masks_but_never_renews_allocation(tmp_path,monkeypatch):
    pytest.importorskip('pya')
    monkeypatch.setattr(extraction_backend.owned_process,'popen',lambda *a,**k:pytest.fail('Native launch forbidden'))
    job=tmp_path/'fixture'
    assert cli.main(['device-fixture-prepare','--fixture',str(EVIDENCE/'fixtures/cmim-pair-02/ihp_cmim_c0_complete_v1/fixture.json'),
        '--profile',str(EVIDENCE/'engine/profile-02/profile.yaml'),'--run-dir',str(job)])==2
    plan=yaml_io.read_yaml(job/'extraction-plan.yaml')
    assert plan['request']['source_binding']['architecture']=='process_fixture'
    assert plan['request']['authorization_ref'] is None
    extraction_backend._validate_staging(plan)
    assert cli.main(['device-extraction-run','--run-dir',str(job)])==1
    assert not (job/'execution.yaml').exists()
    assert cli.main(['device-fixture-check','--run-dir',str(job),'--oracle',
        str(EVIDENCE/'fixtures/cmim-pair-02/ihp_cmim_c0_complete_v1/oracle.json')])==1
    assert not (job/'fixture-assertion.yaml').exists()


def test_structural_cli_rejects_rf_budget(tmp_path):
    assert cli.main(['device-extraction-run','--run-dir',str(tmp_path/'job'),
                     '--campaign-root',str(tmp_path/'rf')])==1
    assert not (tmp_path/'job').exists()
    assert not (tmp_path/'rf').exists()


@pytest.mark.parametrize('flag,expected',[
    ('--gate-bias-routes',{'phase_gate_bias_routes':True,'phase_gate_escapes':False}),
    ('--gate-escapes',{'phase_gate_bias_routes':False,'phase_gate_escapes':True})])
def test_process_cli_routes_explicit_variant_into_existing_generator(tmp_path,monkeypatch,flag,expected):
    import json
    from metaclaw_solvers.rfic_array import physical_design
    request=tmp_path/'project.json';request.write_text('{"test":"synthetic_cli_only"}')
    output=tmp_path/'candidate';output.mkdir();seen={}
    def build(project,destination,**options):
        seen.update(options);assert project=={'test':'synthetic_cli_only'}
        assert destination==output
        return {'synthetic':True}
    monkeypatch.setattr(physical_design,'build',build)
    monkeypatch.setattr(physical_design,'geometry_projection',lambda result,**options:{'artifact_id':options['artifact_id'],'physical_qualified':False})
    assert cli.main(['process-build',flag,'--access-variant','parallel_fingers_v1',
        '--request',str(request),'--run-dir',str(output),'--pdk-source',str(tmp_path/'pdk'),
        '--artifact-id','synthetic_cli_candidate','--z-translation-m','0'])==0
    assert {k:seen[k] for k in expected}==expected
    assert seen['phase_access_variant']=='parallel_fingers_v1'
    assert not json.loads((output/'geometry-projection.json').read_text())['physical_qualified']


def test_gate_escape_cannot_silently_mix_repair_strategies(tmp_path):
    assert cli.main(['process-build','--gate-escapes','--gate-bias-routes'])==1
    assert cli.main(['phase-cell-build','--gate-escapes'])==1


def test_body_repair_cli_is_explicit_scoped_and_keeps_project_bytes(tmp_path,monkeypatch):
    import json
    from metaclaw_solvers.rfic_array import physical_design
    request=tmp_path/'project.json';request.write_text('{"revision":8}')
    original=request.read_bytes();output=tmp_path/'new_candidate';output.mkdir();seen={}
    def build(project,destination,**options):
        assert project=={'revision':8} and destination==output;seen.update(options);return {'synthetic':True}
    monkeypatch.setattr(physical_design,'build',build)
    monkeypatch.setattr(physical_design,'geometry_projection',lambda result,**options:{'artifact_id':options['artifact_id']})
    assert cli.main(['process-build','--access-variant','parallel_fingers_v1',
        '--gate-escapes','--gate-metal2-routes','--gate-metal3-bridge',
        '--body-variant','common_substrate_finite_return_v1','--body-escapes','--body-metal2-trunk','--body-metal3-bridge',
        '--component-id','pc_ch_00','--request',str(request),'--run-dir',str(output),
        '--pdk-source',str(tmp_path/'pdk'),'--artifact-id','new_body_candidate','--z-translation-m','0'])==0
    assert request.read_bytes()==original and seen['component_ids']==['pc_ch_00']
    assert seen['phase_body_variant']=='common_substrate_finite_return_v1'
    assert all(seen[k] is True for k in ('phase_body_escapes','phase_body_metal2_trunk','phase_body_metal3_bridge'))
    assert json.loads((output/'geometry-projection.json').read_text())['artifact_id']=='new_body_candidate'


@pytest.mark.parametrize('arguments',[
    ['describe','--body-variant','common_substrate_finite_return_v1'],
    ['process-build','--body-escapes'],['process-build','--body-metal2-trunk'],
    ['process-build','--body-metal3-bridge'],
    ['process-build','--body-variant','common_substrate_finite_return_v1','--body-escapes']])
def test_body_cli_refuses_missing_dependencies_before_reading_or_building(arguments,tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_array import physical_design
    monkeypatch.setattr(physical_design,'build',lambda *a,**kw:pytest.fail('Invalid body options reached generator'))
    assert cli.main(arguments+['--run-dir',str(tmp_path/'must_not_exist')])==1
    assert not (tmp_path/'must_not_exist').exists()


def test_family_fixture_cli_dispatch_is_exact_and_has_no_native_launch(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_array import extraction_device_fixtures,extraction_cap_variants
    calls=[]
    monkeypatch.setattr(extraction_backend.owned_process,'popen',lambda *a,**k:pytest.fail('Native launch forbidden'))
    monkeypatch.setattr(extraction_device_fixtures,'prepare_family_pair',lambda p,d,f:calls.append((p,d,f)))
    monkeypatch.setattr(extraction_cap_variants,'prepare_variants',lambda p,d:calls.append((p,d,'cmim_r90')))
    for family in ('npn13G2','rfnmos','rhigh'):
        assert cli.main(['extraction-fixtures','--fixture-family',family,'--pdk-root',str(tmp_path/'pdk'),
            '--run-dir',str(tmp_path/family)])==0
        assert calls[-1]==(tmp_path/'pdk',tmp_path/family,family)
    assert cli.main(['extraction-fixtures','--fixture-variant','cmim_r90','--pdk-root',str(tmp_path/'pdk'),
        '--run-dir',str(tmp_path/'rotated')])==0
    assert calls[-1][2]=='cmim_r90'
    assert cli.main(['extraction-fixtures','--fixture-family','rfnmos','--fixture-variant','cmim_r90',
        '--pdk-root',str(tmp_path/'pdk'),'--run-dir',str(tmp_path/'bad')])==1
    assert len(calls)==4
