from types import SimpleNamespace
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_inverse.native_bank import execution_profile


def test_campaign_profile_preserves_old_default_and_requires_measured_override(tmp_path):
    ledger=SimpleNamespace(store=SimpleNamespace(root=tmp_path),allocation={'campaign_id':'same-campaign'})
    original=execution_profile(ledger)
    assert original['host_index']==0 and original['memory_mode']=='device'
    with pytest.raises(ValueError,match='admission'):
        execution_profile(ledger,dict(original,memory_mode='hybrid'))
    measured=dict(original,host_index=1,device=1,memory_mode='hybrid',host_budget_gib=256,device_budget_gib=40)
    (tmp_path/'recovery').mkdir()
    yaml_io.write_yaml(tmp_path/'recovery/execution-profile-001.yaml',measured)
    assert execution_profile(ledger)==measured
    assert execution_profile(ledger,dict(measured,memory_mode='device'))['memory_mode']=='device'
    for invalid in (dict(measured,host_index=0),dict(measured,device=0),dict(measured,device_budget_gib=41),
                    dict(measured,host_budget_gib=257),dict(measured,campaign_id='another'),
                    dict(measured,python_executable='/different/python')):
        with pytest.raises(ValueError):execution_profile(ledger,invalid)


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),0,-1,True])
def test_invalid_native_limits_fail_before_connection(tmp_path,bad):
    ledger=SimpleNamespace(store=SimpleNamespace(root=tmp_path),allocation={'campaign_id':'same'})
    profile=execution_profile(ledger)
    with pytest.raises(ValueError):execution_profile(ledger,dict(profile,host_budget_gib=bad))


def test_wsl_profile_requires_exact_separately_admitted_transport(tmp_path):
    ledger=SimpleNamespace(store=SimpleNamespace(root=tmp_path),allocation={'campaign_id':'same'})
    original=execution_profile(ledger)
    (tmp_path/'recovery').mkdir()
    yaml_io.write_yaml(tmp_path/'recovery/execution-profile-001.yaml',original)
    local=dict(original,transport='wsl',wsl_distro='Ubuntu',memory_mode='hybrid',
               host_budget_gib=256,device_budget_gib=28,remote_base='/home/user/rfic',
               python_executable='/home/user/env/bin/python',retained_toolchain='/home/user/tools')
    with pytest.raises(ValueError):execution_profile(ledger,local)
    yaml_io.write_yaml(tmp_path/'recovery/execution-profile-002.yaml',local)
    assert execution_profile(ledger,local)==local
    assert execution_profile(ledger)==original
    selected=tmp_path/'recovery/execution-profile-current.yaml'
    pointer=dict(schema='metahz.rfic-native-execution-profile-selection/1',campaign_id='same',profile_file='execution-profile-002.yaml')
    yaml_io.write_yaml(selected,pointer)
    assert execution_profile(ledger)==local
    for invalid in (dict(pointer,campaign_id='foreign'),dict(pointer,profile_file='../execution-profile-002.yaml')):
        yaml_io.write_yaml(selected,invalid,overwrite=True)
        with pytest.raises(ValueError):execution_profile(ledger)
    yaml_io.write_yaml(selected,pointer,overwrite=True)
    for altered in (dict(local,wsl_distro='Other'),dict(local,device_budget_gib=29),
                    dict(local,transport='ssh'),dict(local,worker_environment={'LD_PRELOAD':'foreign'}),
                    dict(local,use_cuda_register_memory=False)):
        with pytest.raises(ValueError):execution_profile(ledger,altered)
    alternate=dict(local,use_cuda_register_memory=False)
    yaml_io.write_yaml(tmp_path/'recovery/execution-profile-003.yaml',alternate)
    assert execution_profile(ledger,alternate)==alternate


def test_wsl_file_transport_rejects_traversal_and_preserves_bytes(tmp_path):
    from metaclaw_solvers.rfic_inverse.native_wsl import WslFiles
    files=WslFiles('Ubuntu')
    for value in ('relative','/home/user/../other'):
        with pytest.raises(ValueError):files.path(value)
    assert 'wsl.localhost' in str(files.path('/home/user/work'))
    from pathlib import PureWindowsPath
    assert PureWindowsPath(str(files.path('/home/user/work'))).drive=='\\\\wsl.localhost\\Ubuntu'
    source=tmp_path/'source';source.write_bytes(b'actual source bytes')
    destination=tmp_path/'dest';progress=[]
    files.path=lambda _:source
    files.get('/absolute/source',destination,lambda current,total:progress.append((current,total)))
    assert destination.read_bytes()==source.read_bytes()
    assert progress==[(source.stat().st_size,source.stat().st_size)]
