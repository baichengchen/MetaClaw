"""Software bridge/admission regressions. Synthetic logs are never proof evidence."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from metaclaw_core.rfic_control import formal_bridge as subject


def request():
    return {'schema':subject.SCHEMA,'version':subject.VERSION,
        'source_snapshot':subject.source_snapshot(),'lean_source':subject.rendered_proof(),
        'theorems':list(subject.THEOREMS),'allowed_axioms':sorted(subject.ALLOWED_AXIOMS),
        'lean_version':subject.LEAN_VERSION}


def axiom_log(axioms='propext, Quot.sound'):
    return '\n'.join(f"'RFICControl.{name}' depends on axioms: [{axioms}]" for name in subject.THEOREMS)


def test_actual_production_finite_bridge_covers_all_channels_and_phase_words():
    report=subject.production_conformance()
    assert report['status']=='PASS' and report['channels_checked']==16 and report['words_checked']==65536
    assert all(report['consumer_bindings'].values()) and report['physical_qualified'] is False


def test_model_has_nonempty_domains_and_independent_literal_statement_harness():
    text=subject.rendered_proof()
    assert '∃ word : Fin 65536, word.val = 0' in text
    assert 'example (w : Fin 65536) : 256 * (w.val / 256) + w.val % 256 = w.val' in text
    assert text.count('#print axioms RFICControl.')==len(subject.THEOREMS)


@pytest.mark.parametrize('axiom',['sorryAx','false_conclusion','RFICControl.assumed_goal','Lean.ofReduceBool'])
def test_sorry_custom_and_native_evaluation_axioms_rejected(axiom):
    with pytest.raises(ValueError,match='Unadmitted transitive axiom'):subject.audit_axioms(axiom_log(axiom))


def test_axiom_audit_requires_all_exact_declarations_once():
    parsed=subject.audit_axioms(axiom_log())
    assert len(parsed)==7 and parsed['RFICControl.payload_roundtrip']==['propext','Quot.sound']
    with pytest.raises(ValueError):subject.audit_axioms(axiom_log()+'\n'+axiom_log())
    with pytest.raises(ValueError):subject.audit_axioms(axiom_log().replace('RFICControl.payload_roundtrip','Teaching.unused'))


def test_zero_axiom_reports_remain_accepted():
    text='\n'.join(f"'RFICControl.{name}' does not depend on any axioms" for name in subject.THEOREMS)
    assert all(value==[] for value in subject.audit_axioms(text).values())


def test_changed_production_source_invalidates_previous_applicability():
    frozen=request();frozen['source_snapshot']['rfdesign/conventions.py']+='\n# synthetic mutation\n'
    result=subject.applicability(frozen)
    assert result['status']=='STALE' and result['changed_sources']==['rfdesign/conventions.py']


@pytest.mark.parametrize('field,value',[
    ('lean_source','theorem teaching : True := by trivial'),
    ('allowed_axioms',['propext','assumed_goal']),('theorems',['teaching']),('lean_version','changed')])
def test_changed_statement_assumption_or_toolchain_invalidates_applicability(field,value):
    frozen=request();frozen[field]=value
    assert subject.applicability(frozen)['status']=='STALE'


def test_column_major_mutation_is_caught_at_actual_production_function(monkeypatch):
    frozen=request();monkeypatch.setattr(subject.conventions,'channel_index',lambda r,c:4*c+r)
    result=subject.applicability(frozen)
    assert result['status']=='FAIL' and 'CHANNEL_MAPPING_MISMATCH:1' in result['bridge']['errors']


def test_serialized_byte_swap_is_caught_not_qualified_by_model_theorem(monkeypatch):
    frozen=request();original=subject.protocol.phase_word_request
    def swap(word):
        frame=original(word);return frame[:2]+bytes((frame[3],frame[2]))+frame[4:]
    monkeypatch.setattr(subject.protocol,'phase_word_request',swap)
    result=subject.applicability(frozen)
    assert result['status']=='FAIL' and result['bridge']['words_checked']==2
    assert result['physical_qualified'] is False


def test_unused_teaching_binding_remains_model_only(monkeypatch):
    monkeypatch.setattr(subject,'_called',lambda *args:False)
    assert subject.production_conformance()['status']=='MODEL_ONLY'


def test_prepare_only_does_not_claim_checker_or_installation_execution(tmp_path):
    exe=tmp_path/'lean.exe';exe.write_bytes(b'SYNTHETIC_NOT_EXECUTABLE')
    install=tmp_path/'installation.json'
    install.write_text(json.dumps({'version':'4.19.0','status':'extracted_version_check_pending',
        'source_url':'https://github.com/leanprover/lean4/releases/download/v4.19.0/lean-4.19.0-windows.zip',
        'lean':str(exe)}),encoding='utf-8')
    result=subject.prepare(tmp_path/'job',lean_executable=exe,installation_record=install)
    assert result['status']=='PREPARED_NOT_CHECKED' and result['physical_qualified'] is False
    assert not (tmp_path/'job/ControlMapping.olean').exists()
    with pytest.raises(ValueError,match='Fresh'):subject.prepare(tmp_path/'job',lean_executable=exe,installation_record=install)


def test_receipt_metadata_without_owned_tree_cannot_import_proof(tmp_path):
    from metaclaw_core import yaml_io
    yaml_io.write_yaml(tmp_path/'execution.yaml',{'status':'PROCESS_COMPLETED','exit_code':0})
    with pytest.raises(ValueError,match='owned checker'):subject._owned_receipt(tmp_path,['lean','proof.lean'],'formal')
