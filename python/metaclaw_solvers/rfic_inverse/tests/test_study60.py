import json
import gzip
from pathlib import Path

import pytest

from metaclaw_solvers.rfic_inverse import study60


def test_foreign_gds_cannot_silently_become_canonical_export(tmp_path):
    out=tmp_path/"study";out.mkdir()
    (out/"layout.gds").write_bytes(b"unrelated old layout")
    (out/"README.md").write_text("Unrelated notes")
    with pytest.raises(FileExistsError,match="already exists"):study60.resolve(out)
    assert (out/"layout.gds").read_bytes()==b"unrelated old layout"
    assert (out/"README.md").read_text()=="Unrelated notes"
    assert not (out/"candidate.json").exists()


def test_missing_explicit_dependency_writes_nothing(tmp_path,monkeypatch):
    monkeypatch.setattr(study60.importlib.util,"find_spec",lambda name:None)
    with pytest.raises(ModuleNotFoundError,match="no partial study"):study60.resolve(tmp_path/"study")
    assert not list(tmp_path.iterdir())


def test_failed_export_is_not_published_as_complete_study(tmp_path,monkeypatch):
    monkeypatch.setattr(study60.importlib.util,"find_spec",lambda name:object())
    def fail(*args):raise RuntimeError("Actual GDS export failed")
    monkeypatch.setattr(study60,"export_gds60",fail)
    with pytest.raises(RuntimeError):study60.resolve(tmp_path/"study")
    assert not (tmp_path/"study").exists()
    assert len(list(tmp_path.glob(".rfic60-export-*")))==1


def test_complete_bundle_and_readonly_doctor(tmp_path):
    pytest.importorskip("gdstk")
    out=tmp_path/"study";receipt=study60.resolve(out)
    assert receipt["ready"] is False
    footprint=json.loads((out/"specification.json").read_text())["footprint"]
    assert footprint["status"]=="frozen_design_envelope"
    assert footprint["envelope_um"]==[0.,0.,240.,180.]
    assert "Each candidate" in footprint["physical_checks_scope"]
    before={p.name:p.read_bytes() for p in out.iterdir()}
    check=study60.doctor(out)
    assert check["candidate_id"]=="seed60"
    assert check["ready"] is False
    assert {p.name:p.read_bytes() for p in out.iterdir()}==before
    with pytest.raises(FileExistsError):study60.resolve(out)
    (out/"layout.gds").unlink()
    assert any("GDS is absent" in b for b in study60.doctor(out)["blockers"])


def test_retained_s1_resolution_preserves_geometry_and_causal_lineage(tmp_path,monkeypatch):
    pytest.importorskip('gdstk')
    with gzip.open(Path(__file__).parent/'fixtures/conditional_s1_source.json.gz','rt',encoding='utf-8') as stream:
        candidate=json.load(stream)
    def forbid_recompile(*a,**k):raise AssertionError('Retained S1 must not be relabeled as a new seed')
    monkeypatch.setattr(study60,'compile_candidate60',forbid_recompile)
    root=tmp_path/'retained'
    result=study60.resolve(root,candidate=candidate)
    assert json.loads((root/'candidate.json').read_text(encoding='utf-8'))==candidate
    assert result['candidate_id']==candidate['candidate_id'] and not result['ready']
    assert not result['completion']['complete'] and not any(result['completion']['outcomes'].values())
    assert not result['solver_launched']
    assert study60.doctor(root)['candidate_id']==candidate['candidate_id']
    with pytest.raises(ValueError,match='mutually exclusive'):
        study60.resolve(tmp_path/'mixed',candidate=candidate,parameters={})


def test_physical_cli_preserves_s1_without_loading_legacy_campaign(tmp_path,monkeypatch):
    import importlib,sys
    from metaclaw_core import yaml_io
    with gzip.open(Path(__file__).parent/'fixtures/conditional_s1_source.json.gz','rt',encoding='utf-8') as stream:
        candidate=json.load(stream)
    for name in ('campaign','evaluator','ado_adapter','report'):
        monkeypatch.setitem(sys.modules,'metaclaw_solvers.rfic_inverse.'+name,None)
    cli=importlib.import_module('metaclaw_solvers.rfic_inverse.__main__')
    source=tmp_path/'candidate.yaml';yaml_io.write_yaml(source,candidate,max_bytes=16*1024**2)
    output=tmp_path/'study'
    args=['--study',candidate['study_id'],'--out',str(output)]
    assert cli.main(['resolve',*args,'--candidate',str(source)])==0
    assert cli.main(['doctor',*args])==2
    # A saved projection cannot grant native eligibility on a later read.
    (output/'completion.json').write_text('{"complete": true}',encoding='utf-8')
    assert cli.main(['status',*args])==2
    assert not study60.doctor(output)['completion']['complete']
    assert json.loads((output/'candidate.json').read_text(encoding='utf-8'))==candidate
