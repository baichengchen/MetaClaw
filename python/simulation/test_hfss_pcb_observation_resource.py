"""Trusted-resource/actual Rust ABI checks; no HFSS, license or solver startup."""
from copy import deepcopy
import json,os
from pathlib import Path
import shutil
import pytest
from simulation.adapters.hfss_construction import pcb_line_observation_resource as r

HELPER=Path(__file__).parents[2]/'tmp/rust-target/release/examples/pcb3d-observation.exe'

def write(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value));return path

@pytest.fixture
def installed(tmp_path):
    root=tmp_path/'installation';profile=root/'python-runtime'/('a'*16);profile.mkdir(parents=True)
    suite=root/'metaclaw-suite';helper=suite/r.MEMBER;helper.parent.mkdir(parents=True);shutil.copyfile(HELPER,helper)
    package=dict(schema='metaclaw.suite-package/1',product='MetaClaw',version='suite-fixture',activation='inactive',
        profiles=[],allow_local=False,allow_remote=False,executables=['bin/metaclaw-hfss-native.exe'],resources=[r.MEMBER],learning=None,
        source_identity='receipts/SOURCE_IDENTITY.json',acceptance='receipts/ACCEPTANCE.json',files=[{'path':r.MEMBER,'bytes':helper.stat().st_size}])
    write(suite/'SUITE_PACKAGE.json',package)
    write(suite/'SUITE_INSTALL.json',dict(schema='metaclaw.suite-install/1',product='MetaClaw',version='suite-fixture',
        installed_at_utc='2026-11-05T00:00:00.000Z',slot=str(suite),enabled=False,profiles=[],allow_local=False,allow_remote=False,
        payload=[r.MEMBER,'SUITE_PACKAGE.json','bindings/suite-services.json']))
    write(suite/'bindings/suite-services.json',{'hfss_profile':{'worker':'@package/bin/metaclaw-hfss-native.exe'}})
    return root,{'profile_root':str(profile)},suite,helper

def test_actual_installed_resource_and_bound_support_caps_without_native(installed,tmp_path):
    root,descriptor,suite,helper=installed
    binding=r.installed_binding(root,descriptor)
    assets,proof=r.support(binding,managed_descriptor=descriptor,scratch=tmp_path/'probe')
    assert assets=={r.MEMBER:helper}and proof['accepted']is True and r.exact(proof['capabilities'],r.ABI)
    execution=proof['execution']
    assert execution['normal_tree_empty']is True and execution['terminal_tree']['active_processes']==0
    assert execution['forced_termination']is False
    expected={str(helper).casefold(),str(Path(os.environ['SYSTEMROOT'])/'System32'/'conhost.exe').casefold()}
    assert execution['observed_job_actors']
    assert all(a['executable'].casefold()in expected and a['actual_original_job_member']is True
        for a in execution['observed_job_actors'])
    assert execution['resources']['enforced_limit_bytes']==128<<20
    assert set(p.name for p in(tmp_path/'probe').iterdir())=={'stdout.json','stderr.log','execution.json'}
    assert proof['native_authority_verified']is False and proof['physical_qualified']is False

@pytest.mark.parametrize('change',['missing','size','owner','roster','slot','version','hardlink','profile'])
def test_installed_missing_mutated_wrong_owner_or_alias_refuses_before_probe(installed,change):
    root,descriptor,suite,helper=installed
    if change=='missing':helper.unlink()
    elif change=='size':
        with helper.open('ab')as out:out.write(b'changed')
    elif change=='owner':write(suite/'bindings/suite-services.json',{'whole_device_profile':{}})
    elif change=='roster':
        p=r.load(suite/'SUITE_PACKAGE.json',256<<10);p['resources']=[];write(suite/'SUITE_PACKAGE.json',p)
    elif change=='slot':
        p=r.load(suite/'SUITE_INSTALL.json',65536);p['slot']=str(root);write(suite/'SUITE_INSTALL.json',p)
    elif change=='version':
        p=r.load(suite/'SUITE_INSTALL.json',65536);p['version']='other';write(suite/'SUITE_INSTALL.json',p)
    elif change=='hardlink':os.link(helper,helper.with_name('alias.exe'))
    else:descriptor={'profile_root':str(suite)}
    with pytest.raises((ValueError,OSError)):r.installed_binding(root,descriptor)

def test_private_provider_is_explicit_and_no_environment_or_checkout_fallback(monkeypatch,tmp_path):
    chosen=tmp_path/'explicit-source.exe';shutil.copyfile(HELPER,chosen)
    private=r.private_binding(chosen)
    with pytest.raises(ValueError,match='trusted launcher'):r.validate_binding(private.record)
    assert r.validate_binding(private.record,allow_private=True)==chosen
    monkeypatch.setenv('METACLAW_PCB_HELPER',str(HELPER))
    with pytest.raises((ValueError,OSError)):r.installed_binding(tmp_path,{'profile_root':str(tmp_path)})
    for key,value in [('owner','other'),('member','hfss/other.exe'),('provider','arbitrary')]:
        bad=dict(private.record,**{key:value})
        with pytest.raises(ValueError):r.validate_binding(bad,allow_private=True)

def test_wrong_actual_executable_ABI_refuses_with_real_job_drained(tmp_path):
    old=Path('J:/MetaClaw/Experiments/nonlinear-rf-closure-20261104/circuit-source-current10-20261105T224617.900Z/bin/pcb3d-observation.exe')
    assert old.is_file()
    chosen=tmp_path/'original-ABI.exe';shutil.copyfile(old,chosen)
    with pytest.raises(ValueError,match='ABI helper returned failure'):r.describe(chosen,scratch=tmp_path/'wrong-abi')
    raw=json.loads((tmp_path/'wrong-abi'/'execution.json').read_text())
    assert raw['terminal_tree']['active_processes']==0 and raw['forced_termination']is False

@pytest.mark.parametrize('change',[{'physical_qualified':0},{'native_authority_verified':True},{'maximum_request_bytes':1},{'operations':[]}])
def test_capability_shape_and_boolean_semantics_are_exact(change):
    value=deepcopy(r.ABI);value.update(change);assert not r.exact(value,r.ABI)

def test_real_bound_member_hook_uses_exact_member_and_does_not_find_another_binary(tmp_path):
    chosen=tmp_path/'case-bound.exe';shutil.copyfile(HELPER,chosen)
    class Backend:
        def retained_bound_member(self,context,member):
            assert context=={'fixture':'actual-hook'}and member==r.MEMBER
            return chosen,b'bound by existing manifest'
    proof=r.verify_bound({'fixture':'actual-hook'},Backend(),scratch=tmp_path/'bound-probe')
    assert proof['accepted']is True

def test_normal_two_file_cli_retains_create_only_result_contract(tmp_path):
    from metaclaw_core.owned_process import WindowsOwnedProcess
    helper=tmp_path/'bound-helper.exe';shutil.copyfile(HELPER,helper)
    request=write(tmp_path/'request.json',{'schema':r.ABI['request_schema'],'operation':{'action':'initial_sources'}})
    result=tmp_path/'result.json'
    def invoke(label):
        with(tmp_path/(label+'-stdout.log')).open('wb')as out,(tmp_path/(label+'-stderr.log')).open('wb')as err:
            owner=WindowsOwnedProcess([str(helper),str(request),str(result)],cwd=tmp_path,stdout=out,stderr=err,
                max_memory_bytes=128<<20,creationflags=0x08000000)
            try:
                code=owner.wait(timeout=3)
                import time
                deadline=time.monotonic()+1
                while owner.tree_status()['active_processes']and time.monotonic()<deadline:time.sleep(.01)
                assert owner.tree_status()['active_processes']==0
                return code
            finally:
                if owner.poll()is None:owner.terminate();owner.wait(timeout=3)
                owner.close()
    assert invoke('normal')==0
    original=result.read_bytes();value=json.loads(original)
    assert value['schema']==r.ABI['result_schema']and value['physical_qualified']is False
    assert value['native_authority_verified']is False
    assert invoke('duplicate-result')!=0 and result.read_bytes()==original
