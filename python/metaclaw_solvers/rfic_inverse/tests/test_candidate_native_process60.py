import json
import subprocess
from pathlib import Path

import pytest

from metaclaw_solvers.rfic_inverse import candidate_native_process60 as native


def dispatch(tmp_path,maximum=12):
    exe=tmp_path/'ngspice_con.exe';exe.write_bytes(b'manufactured non-executable identity')
    calls=[]
    gate=native.NativeDispatch(exe,maximum=maximum,checkpoint=lambda:None,event=lambda *a:calls.append(a))
    root=tmp_path/'native';root.mkdir();deck='manufactured deck\n.end\n';(root/'circuit.cir').write_text(deck,encoding='ascii')
    gate.begin(root,deck)
    return gate,exe,root,calls


@pytest.mark.parametrize('quoted',[False,True])
def test_exact_windows_audit_forms_and_observed_version_before_native(tmp_path,monkeypatch,quoted):
    from metaclaw_solvers.rfic_amplifier import circuit
    gate,exe,root,calls=dispatch(tmp_path)
    def command(args):return subprocess.list2cmdline(args) if quoted else args
    gate.audit('subprocess.Popen',(None,command([str(exe),'-v']),None,{}))
    monkeypatch.setattr(circuit,'native_version',lambda:native.VERSION)
    assert gate.checked_version()==native.VERSION
    gate.audit('subprocess.Popen',(None,command([str(exe),'-n','-b','-o','native.log','circuit.cir']),str(root),{}))
    assert gate.end(successful=True)=={'version':1,'solve':1}
    assert [r[1]['kind'] for r in calls]==['version','solve']
    with pytest.raises(RuntimeError,match='outside issued'):gate.audit('subprocess.Popen',(None,[str(exe),'-v'],None,{}))


@pytest.mark.parametrize('wrong',['suffix','foreign_exe','shell','no_version','wrong_cwd','wrong_deck','repeat'])
def test_no_adjacent_or_unbound_native_launch(tmp_path,wrong):
    gate,exe,root,calls=dispatch(tmp_path);args=[str(exe),'-n','-b','-o','native.log','circuit.cir'];executable=None;cwd=str(root)
    gate.audit('subprocess.Popen',(None,[str(exe),'-v'],None,{}));gate.version_passed=True
    if wrong=='suffix':args[0]+='-foreign'
    if wrong=='foreign_exe':executable=str(tmp_path/'different.exe')
    if wrong=='shell':args=['cmd.exe','/c',subprocess.list2cmdline(args)]
    if wrong=='no_version':gate.version_passed=False
    if wrong=='wrong_cwd':cwd=str(tmp_path)
    if wrong=='wrong_deck':(root/'circuit.cir').write_text('changed')
    if wrong=='repeat':gate.audit('subprocess.Popen',(executable,args,cwd,{}))
    with pytest.raises(RuntimeError):gate.audit('subprocess.Popen',(executable,args,cwd,{}))


def test_wrong_version_stops_before_native_and_failed_attempt_stays_charged(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_amplifier import circuit
    gate,exe,root,calls=dispatch(tmp_path,maximum=1)
    gate.audit('subprocess.Popen',(None,[str(exe),'-v'],None,{}))
    monkeypatch.setattr(circuit,'native_version',lambda:'ngspice-46')
    with pytest.raises(ValueError,match='ngspice47'):gate.checked_version()
    assert gate.end(successful=False)=={'version':1,'solve':0}
    with pytest.raises(ValueError,match='exhausted'):gate.begin(root,'x')
    assert gate.total==1


@pytest.mark.parametrize('event',['socket.connect','socket.__new__','os.system','os.posix_spawn'])
def test_alternate_process_or_network_path_refused(tmp_path,event):
    gate,exe,root,calls=dispatch(tmp_path)
    with pytest.raises(RuntimeError,match='forbids'):gate.audit(event,())


def test_all_issued_attempts_including_unreadable_are_preserved(tmp_path):
    def write(name,value):
        with (tmp_path/name).open('x') as stream:json.dump(value,stream)
    for index in range(12):
        native.reserve_point(tmp_path,maximum=12,trial_id=f'trial-{index}',base_supply_V=.7,write=write)
    # There are deliberately no completed readbacks. They still consume all12.
    with pytest.raises(ValueError,match='All issued'):native.reserve_point(tmp_path,maximum=12,trial_id='retry',base_supply_V=.7,write=write)
    assert len(native.issued_history(tmp_path,maximum=12))==12
    (tmp_path/'issued-006.json').rename(tmp_path/'missing-observation-retained.json')
    with pytest.raises(ValueError,match='consecutive'):native.issued_history(tmp_path,maximum=12)


def test_duplicate_trial_does_not_create_a_fresh_slot(tmp_path):
    def write(name,value):(tmp_path/name).write_text(json.dumps(value))
    native.reserve_point(tmp_path,maximum=12,trial_id='same',base_supply_V=.7,write=write)
    with pytest.raises(ValueError,match='repeated'):native.reserve_point(tmp_path,maximum=12,trial_id='same',base_supply_V=.74,write=write)
    assert len(list(tmp_path.glob('issued-*.json')))==1


def test_model_name_collision_cannot_replace_original_hbt(tmp_path):
    hbt=tmp_path/'amplifier/ihp-20260921';pdk=tmp_path/'inverse/ihp-20260921/ngspice'
    (hbt/'ngspice').mkdir(parents=True);pdk.mkdir(parents=True)
    for name in ('cornerHBT.lib','sg13g2_hbt_mod.lib','sg13g2_hbt_mod_mismatch.lib','sg13g2_hbt_stat.lib'):
        (hbt/'ngspice'/name).write_bytes(b'original')
    (hbt/'LICENSE').write_bytes(b'license')
    for name in ('cornerCAP.lib','capacitors_mod.lib','cornerRES.lib','resistors_mod.lib','r3_cmc.osdi'):
        (pdk/name).write_bytes(b'passive')
    (pdk/'cornerHBT.lib').write_bytes(b'original')
    assert len(native.model_roster(tmp_path,checkpoint=lambda:None))==10
    (pdk/'cornerHBT.lib').write_bytes(b'changed!')
    with pytest.raises(ValueError,match='differ'):native.model_roster(tmp_path,checkpoint=lambda:None)
