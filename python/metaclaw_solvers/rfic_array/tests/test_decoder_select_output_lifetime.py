"""Real inner output guard and real outer publication; synthetic source only."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import phase_driver_parent as parent
from metaclaw_solvers.rfic_array import driver_output_access as access


@pytest.fixture
def subject():return parent


def actual_guard(subject,tmp_path,monkeypatch):
    pya=pytest.importorskip('pya')
    source=tmp_path/'parent';native=tmp_path/'native';readback=tmp_path/'readback';rules=tmp_path/'rules'
    for path in (source,native,readback,rules):path.mkdir()
    (source/'intended-parent.cir').write_bytes(b'* exact synthetic original\n')
    (source/'project.json').write_bytes(b'{}')
    report=dict(assessment=dict(expected_unrouted_baseline_observed=True,device_count=70,diagnostics=[]))
    selected=dict(execution_status='PROCESS_COMPLETED',rule_status='NO_VIOLATIONS_IN_SELECTED_SCOPE',violation_count=0)
    (readback/'native-observation.json').write_text(subject.json.dumps(report),encoding='utf-8')
    yaml_io.write_yaml(readback/'summary.yaml',dict(report['assessment'],selected_process_result=selected))
    yaml_io.write_yaml(rules/'process-rule-result.yaml',selected)
    owners=[]
    def original_admission(path,*,outputs=(),cancelled=None):
        assert path==source
        w=parent._InspectionInputs();w.tree(source)
        w.native=lambda p:w.tree(p);w.rules=lambda p:w.tree(p.parent)
        owner=SimpleNamespace(inputs=w,profile={'explicit':'synthetic'},outputs=list(outputs),cancelled=cancelled,
            base=SimpleNamespace(check=w.current),decoder_witnesses=[],access=SimpleNamespace(access=access))
        owner.check=lambda:parent._DecoderParentContext.check(owner)
        owners.append(owner)
        return dict(artifact_id='original70',source_binding={'design_revision_id':'rev8'}),owner
    monkeypatch.setattr(subject,'_verify_decoder_parent',original_admission)
    monkeypatch.setattr(subject,'inspect_decoder_parent',lambda *a,**k:deepcopy(report))
    monkeypatch.setattr(subject,'_collect_rule_result',lambda *a,**k:deepcopy(selected))
    def rendered(ctx,identity,case):
        kl=pya.Layout();kl.dbu=.001;top=kl.create_cell(subject.DECODER_SELECT_TOP)
        top.shapes(kl.layer(8,0)).insert(pya.Box(0,0,1000,1000))
        return dict(artifact_id=identity,case=case,plan={'status':'proposed'}),kl,top,b'* exact rendered circuit\n'
    monkeypatch.setattr(subject,'_decoder_select_render',rendered)
    return source,native,readback,rules/'process-rule-result.yaml',owners


def test_actual_parent_output_guard_accepts_owned_publication(subject,tmp_path,monkeypatch):
    source,native,readback,rules,owners=actual_guard(subject,tmp_path,monkeypatch)
    out=tmp_path/'published'
    result=subject.assemble_decoder_select_pair(source,native,readback,rules,out,artifact_id='candidate')
    assert result['plan']['status']=='proposed'
    assert (out/'parent.gds').is_file()
    assert len(owners)==1 and owners[0].outputs==[]
    owners[0].check()


@pytest.mark.parametrize('kind',['input_overlap','published_change','ignored_member'])
def test_fixed_output_lifetime_still_rejects_damage_after_valid_publication(subject,tmp_path,monkeypatch,kind):
    source,native,readback,rules,owners=actual_guard(subject,tmp_path,monkeypatch)
    baseline=tmp_path/'baseline'
    subject.assemble_decoder_select_pair(source,native,readback,rules,baseline,artifact_id='baseline')
    if kind=='input_overlap':
        with pytest.raises(ValueError):subject.assemble_decoder_select_pair(source,native,readback,rules,source/'nested',artifact_id='candidate')
        assert not (source/'nested').exists();return
    original=subject._decoder_select_outputs;fired=[]
    out=tmp_path/'candidate'
    def checking(ctx,root,expected):
        if root==out and root in ctx.publications and not fired:
            fired.append(True)
            if kind=='published_change':(out/'intended-parent.cir').write_bytes(b'changed')
            else:(out/'unknown.pyc').write_bytes(b'unknown')
        return original(ctx,root,expected)
    monkeypatch.setattr(subject,'_decoder_select_outputs',checking)
    with pytest.raises(ValueError):subject.assemble_decoder_select_pair(source,native,readback,rules,out,artifact_id='candidate')
    assert fired
