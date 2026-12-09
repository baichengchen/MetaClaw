"""Windows metadata/namespace observations only; no compiler/vendor/physics."""
import os
import json
import shutil
import ctypes
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from metaclaw_core import owned_storage as old
from metaclaw_core import owned_storage_directory as subject
from metaclaw_core.owned_process import WindowsOwnedProcess

pytestmark = pytest.mark.skipif(os.name != 'nt', reason='Windows128-bit file identities')


def roots(tmp_path):
    root=tmp_path/'case';root.mkdir();export=root/'exports';export.mkdir()
    return root,export


def limits(**kw):
    return old.StorageLimits(kw.get('case_bytes',1<<20),kw.get('case_files',100),
                             kw.get('export_bytes',1<<19),.02)


def scan(root,export,lim=None,rows=None,active=None):
    return subject.scan_owned_storage_directory_reconciled(root,export,lim or limits(),
        policy=old.native_io_complete_scan_policy(),record_attempt=(rows if rows is not None else []).append,
        active_check=active)


def test_quiescent_exact_bytes_files_exports_and_windows_identity(tmp_path):
    root,export=roots(tmp_path);(root/'a').write_bytes(b'ab');(export/'b').write_bytes(b'xyz')
    before=old.scan_owned_storage(root,export,limits());value=scan(root,export)
    assert value['complete']and value['sample']['files']==2 and value['sample']['bytes']==5
    assert value['sample']['export_bytes']==3 and len(value['sample']['root_identity'])==3
    assert value['max_attempts']==3 and value['max_seconds']==2 and len(value['attempts'])==1
    assert value['cached_counters_used']is False and value['filesystem_hard_quota']is False
    assert old.scan_owned_storage(root,export,limits())['bytes']==before['bytes']


@pytest.mark.parametrize(('phase', 'expected'), [('before', 11), ('after', 3)])
def test_writer_can_replace_destination_during_its_metadata_observation(monkeypatch, tmp_path, phase, expected):
    root, export = roots(tmp_path)
    target = root/'live.obj'
    source = tmp_path/'next.tmp'
    target.write_bytes(b'old')
    source.write_bytes(b'replacement')
    api = subject._api()
    original_open = api.CreateFileW
    original_stat = getattr(api, 'NtQueryInformationByName', None)
    observed = []

    def replace():
        os.replace(source, target)
        observed.append(phase)

    def open_file(path, *args):
        handle = original_open(path, *args)
        if Path(path) == target and not observed:
            try:
                replace()
            except BaseException:
                api.CloseHandle(handle)
                raise
        return handle

    def query(attrs, status, info, size, kind):
        destination = attrs._obj.name.contents.data == target.name and not observed
        if destination and phase == 'before':
            replace()
        result = original_stat(attrs, status, info, size, kind)
        if destination and phase == 'after':
            replace()
        return result

    monkeypatch.setattr(api, 'CreateFileW', open_file)
    if original_stat:
        monkeypatch.setattr(api, 'NtQueryInformationByName', query)
    monkeypatch.setattr(subject, '_api', lambda: api)
    value = scan(root, export)
    assert observed == [phase] and value['sample']['bytes'] == expected
    assert scan(root, export)['sample']['bytes'] == 11


def test_wide_by_name_stat_keeps_upper_identity_bits_and_refuses_other_volume(tmp_path):
    target = tmp_path/'member'
    file_id = (1 << 107) | 12345
    volume = [17]
    api = subject._api()

    def query(attrs, status, info, size, kind):
        assert kind == 77 and size == ctypes.sizeof(subject._FileStatBasic)
        assert attrs._obj.name.contents.data == target.name
        row = info._obj
        row.file_id[:] = file_id.to_bytes(16, 'little')
        row.volume, row.created, row.size, row.links = volume[0], 100, 53, 1
        status._obj.information = size
        return 0

    api.NtQueryInformationByName = query
    member = subject._DirectoryObservation(target.parent, 17, api, 1, 5, lambda: None).member
    args = (target.name, (file_id, 100))
    assert member(*args) == {
        'identity': (17, file_id, 100), 'directory': False, 'links': 1, 'bytes': 53}
    # An unidentified/non-NTFS volume still asks for full width when the previously
    # listed ID happened to fit in 64 bits. The native stat identifies the new object.
    assert member(target.name, (12345, 100))['identity'][1] == file_id
    volume[0] = 18
    with pytest.raises(ValueError, match='volume/file identity'):
        member(*args)


def test_only_an_unavailable_native_stat_class_uses_original_full_identity(tmp_path):
    path = tmp_path/'leaf'
    path.write_bytes(b'file content')
    api = subject._api()
    expected = subject._metadata(path, api)
    wide_hint = ((1 << 99) | expected['identity'][1], expected['identity'][2])
    member = subject._DirectoryObservation(path.parent, expected['identity'][0], api, 1, 5, lambda: None).member
    args = (path.name, wide_hint)
    api.NtQueryInformationByName = lambda *args: -1073741821  # STATUS_INVALID_INFO_CLASS
    assert member(*args) == expected
    api.NtQueryInformationByName = lambda *args: -1073741790  # STATUS_ACCESS_DENIED
    with pytest.raises(PermissionError):
        member(*args)



def test_unsupported_directory_listing_keeps_full_native_read_and_hardlink_refusal(monkeypatch, tmp_path):
    root, export = roots(tmp_path)
    leaf = root/'leaf'
    leaf.write_bytes(b'old')
    api = subject._api()
    original = api.GetFileInformationByHandleEx
    def unsupported_directory(handle, kind, *args):
        if kind == 20:
            ctypes.set_last_error(50)
            return False
        return original(handle, kind, *args)
    api.GetFileInformationByHandleEx = unsupported_directory
    api.NtQueryInformationByName = lambda *args: pytest.fail('by-name stat without native directory identity')
    monkeypatch.setattr(subject, '_api', lambda: api)
    assert scan(root, export)['sample']['bytes'] == 3
    os.link(leaf, tmp_path/'outside')
    with pytest.raises(old.StorageViolation, match='hardlink'):
        scan(root, export)


def test_vanished_entry_discards_entire_partial_directory_and_fresh_stats_every_member(monkeypatch,tmp_path):
    root,export=roots(tmp_path);d=root/'changing';d.mkdir();(d/'a').write_bytes(b'x'*100);(d/'b').write_bytes(b'y')
    names=subject._names;calls=[];did=[False]
    def racing(path,*native):
        result=names(path,*native);calls.append(path)
        if path==d and not did[0]:
            did[0]=True;(d/'a').unlink();(d/'b').write_bytes(b'z'*17);(d/'new').write_bytes(b'123')
        return result
    monkeypatch.setattr(subject,'_names',racing);rows=[];value=scan(root,export,rows=rows)
    assert value['sample']['bytes']==20 and value['sample']['files']==2
    assert value['global_generation']==2 and len(value['attempts'])==2
    assert sum(x==d for x in calls)==2
    refused=[x for x in rows if not x['complete']]
    assert len(refused)==1 and refused[0]['namespace_error']['type']=='FileNotFoundError'
    assert refused[0]['observed_partial']is not None


def test_three_attempts_are_global_across_different_directories(monkeypatch,tmp_path):
    root,export=roots(tmp_path);dirs=[]
    for name in ['a','b','c']:
        d=root/name;d.mkdir();(d/'vanish').write_text('x');dirs.append(d)
    names=subject._names;changed=set()
    def racing(path,*native):
        result=names(path,*native)
        if path in dirs and path not in changed:
            changed.add(path);(path/'vanish').unlink()
        return result
    monkeypatch.setattr(subject,'_names',racing)
    with pytest.raises(old.StorageViolation,match='Global three')as error:scan(root,export)
    value=error.value.sample
    assert value['complete']is False and len(value['attempts'])==3
    assert len([x for x in value['directory_windows']if not x['complete']])==3
    assert value['diagnostic_counts_are_admission']is False


@pytest.mark.parametrize('which',['case_bytes','case_files','export_bytes'])
def test_real_quotas_still_refuse(which,tmp_path):
    root,export=roots(tmp_path);(export/'a').write_bytes(b'123');(export/'b').write_bytes(b'45')
    value={'case_bytes':4}if which=='case_bytes'else{'case_files':1}if which=='case_files'else{'export_bytes':4}
    if which=='case_bytes':value['export_bytes']=4
    with pytest.raises(old.StorageViolation,match='budget exceeded')as error:scan(root,export,limits(**value))
    assert not error.value.sample['complete']and error.value.sample['directory_windows']


def test_growing_reconciled_directory_cannot_reuse_old_smaller_quota(monkeypatch,tmp_path):
    root,export=roots(tmp_path);(export/'a').write_bytes(b'x');names=subject._names;once=[False]
    def racing(path,*native):
        result=names(path,*native)
        if path==export and not once[0]:
            once[0]=True;(export/'a').unlink();(export/'replacement').write_bytes(b'0123456789')
        return result
    monkeypatch.setattr(subject,'_names',racing)
    with pytest.raises(old.StorageViolation,match='export byte budget'):scan(root,export,limits(export_bytes=4))


def test_file_move_duplicate_uses_native_identity_not_filename(monkeypatch,tmp_path):
    root,export=roots(tmp_path);a=root/'a';b=root/'b';a.mkdir();b.mkdir();(a/'payload').write_text('123')
    names=subject._names;calls=[0]
    def moving(path,*native):
        if path==b and (a/'payload').exists():os.rename(a/'payload',b/'renamed')
        result=names(path,*native)
        if path==root:result=dict(sorted(result.items()))
        calls[0]+=1;return result
    monkeypatch.setattr(subject,'_names',moving)
    with pytest.raises(old.StorageViolation,match='duplicate/moved Windows'):scan(root,export)


def _between_member_stats(monkeypatch, action):
    """Run action(name) once the native stat of each listed member has completed."""
    original = subject._DirectoryObservation.member
    def member(self, name, listed):
        info = original(self, name, listed)
        action(name)
        return info
    monkeypatch.setattr(subject._DirectoryObservation, 'member', member)


def test_rename_within_directory_after_source_stat_discards_partial_and_reconciles(monkeypatch, tmp_path):
    root, export = roots(tmp_path)
    (root/'113.tmp').write_bytes(b'new content')
    (root/'17.obj').write_bytes(b'old')
    done = []
    def rename(name):
        if name == '113.tmp' and not done:
            done.append(name)
            os.replace(root/'113.tmp', root/'17.obj')
    _between_member_stats(monkeypatch, rename)
    rows = []
    value = scan(root, export, rows=rows)
    assert done == ['113.tmp'] and value['global_generation'] == 2
    assert value['sample']['files'] == 1 and value['sample']['bytes'] == 11
    refused = [row for row in rows if not row['complete']]
    assert len(refused) == 1 and refused[0]['error'] == 'listed member renamed within its directory'
    assert refused[0]['identity_conflict'] == dict(
        earlier='113.tmp', name='17.obj', links=1, listed_names=['17.obj'])
    assert refused[0]['observed_partial']


def test_rename_within_directory_every_generation_exhausts_the_global_budget(monkeypatch, tmp_path):
    root, export = roots(tmp_path)
    (root/'a').write_bytes(b'0')
    (root/'b').write_bytes(b'1')
    turns = []
    def rename(name):
        if name == 'a':
            turns.append(name)
            os.replace(root/'a', root/'b')
        # After the conflicting stat, restore a source for the next generation. The
        # listing that proves the rename runs later, so it must not disturb 'b'.
        elif name == 'b':
            (root/'a').write_bytes(b'2')
    _between_member_stats(monkeypatch, rename)
    with pytest.raises(old.StorageViolation, match='Global three') as error:
        scan(root, export)
    rows = error.value.sample['directory_windows']
    assert len(turns) == 3 and error.value.sample['complete'] is False
    assert len(rows) == 3 and all(not row['complete'] for row in rows)
    assert error.value.sample['bytes'] == error.value.sample['files'] == 0


@pytest.mark.parametrize('case', ['hardlink', 'linked_out', 'directory', 'moved_out', 'moved_again'])
def test_unproven_or_real_duplicate_identity_within_directory_refuses(monkeypatch, tmp_path, case):
    root, export = roots(tmp_path)
    for name in ('a', 'b'):
        (root/name).mkdir() if case == 'directory' else (root/name).write_bytes(name.encode())
    done = []
    def change(name):
        if name == 'a' and not done:
            done.append(name)
            if case == 'directory':
                (root/'b').rmdir()
                (root/'a').rename(root/'b')
            elif case == 'hardlink':
                (root/'b').unlink()
                os.link(root/'a', root/'b')
            else:
                os.replace(root/'a', root/'b')
                if case == 'linked_out':
                    os.link(root/'b', tmp_path/'outside')
        elif name == 'b' and case == 'moved_out':
            os.replace(root/'b', tmp_path/'elsewhere')
        elif name == 'b' and case == 'moved_again':
            os.replace(root/'b', root/'c')
    _between_member_stats(monkeypatch, change)
    with pytest.raises(old.StorageViolation, match='duplicate/moved Windows') as error:
        scan(root, export)
    assert done == ['a'] and error.value.sample['global_generation'] == 1
    assert error.value.sample['directory_windows'][-1]['fatal'] is True


def test_persistent_native_duplicate_identity_refuses_without_another_generation(monkeypatch, tmp_path):
    root, export = roots(tmp_path)
    (root/'a').write_bytes(b'1')
    (root/'b').write_bytes(b'1')
    names = subject._names
    original = subject._DirectoryObservation.member
    def duplicate_names(path, *native):
        value = names(path, *native)
        if path == root:
            value['b'] = value['a']
        return value
    def duplicate_member(self, name, listed):
        # A single link and equal metadata: only the native ID shows the duplicate.
        return original(self, 'a' if name == 'b' and self.path == root else name, listed)
    monkeypatch.setattr(subject, '_names', duplicate_names)
    monkeypatch.setattr(subject._DirectoryObservation, 'member', duplicate_member)
    with pytest.raises(old.StorageViolation, match='duplicate/moved Windows') as error:
        scan(root, export)
    row = error.value.sample['directory_windows'][-1]
    assert error.value.sample['global_generation'] == 1 and row['fatal'] is True
    assert row['identity_conflict'] == dict(earlier='a', name='b', links=1, listed_names=['a', 'b'])


def test_directory_replacement_refuses_even_when_path_string_same(monkeypatch,tmp_path):
    root,export=roots(tmp_path);d=root/'a';d.mkdir();(d/'x').write_text('old');done=[False]
    def replace_after_identity_observed(row):
        if row['directory']==str(root)and row['complete']and not done[0]:
            done[0]=True;d.rename(root/'old-a');d.mkdir();(d/'x').write_text('new')
    with pytest.raises(old.StorageViolation,match='identity|replacement'):
        subject.scan_owned_storage_directory_reconciled(root,export,limits(),
            policy=old.native_io_complete_scan_policy(),record_attempt=replace_after_identity_observed)


def test_later_creation_is_next_poll_not_false_atomic_snapshot(monkeypatch,tmp_path):
    root,export=roots(tmp_path);names=subject._names;done=[False]
    def create_after_listing(path,*native):
        value=names(path,*native)
        if path==export and not done[0]:
            done[0]=True;(export/'later').write_bytes(b'123')
        return value
    monkeypatch.setattr(subject,'_names',create_after_listing)
    first=scan(root,export);second=scan(root,export)
    assert first['complete']and first['sample']['bytes']==0
    assert second['sample']['bytes']==3 and first['filesystem_hard_quota']is False


def test_hardlink_and_junction_refuse(tmp_path):
    root,export=roots(tmp_path);outside=tmp_path/'outside';outside.mkdir();(outside/'x').write_text('x')
    os.link(outside/'x',root/'link')
    with pytest.raises(old.StorageViolation,match='hardlink'):scan(root,export)
    (root/'link').unlink();junction=root/'junction'
    made=subprocess.run(['cmd','/c','mklink','/J',str(junction),str(outside)],capture_output=True,check=False)
    assert made.returncode==0
    try:
        with pytest.raises(old.StorageViolation,match='reparse'):scan(root,export)
    finally:os.rmdir(junction)


def test_unknown_io_and_recording_failure_remain_fatal(monkeypatch,tmp_path):
    root,export=roots(tmp_path);names=subject._names
    def denied(path,*native):raise PermissionError('independent denied-directory fixture')
    monkeypatch.setattr(subject,'_names',denied)
    with pytest.raises(old.StorageViolation,match='PermissionError|denied'):scan(root,export)
    monkeypatch.setattr(subject,'_names',names)
    with pytest.raises(old.StorageViolation,match='recording'):
        subject.scan_owned_storage_directory_reconciled(root,export,limits(),policy=old.native_io_complete_scan_policy(),
            record_attempt=lambda row:(_ for _ in ()).throw(OSError('retentionfailed')))


def test_unavailable_native_128bit_identity_has_no_path_or_legacy_fallback(monkeypatch,tmp_path):
    root,export=roots(tmp_path);api=subject._api()
    def unsupported(*args):
        ctypes.set_last_error(50)
        return False
    api.GetFileInformationByHandleEx=unsupported
    monkeypatch.setattr(subject,'_api',lambda:api)
    with pytest.raises(old.StorageViolation,match='OSError|supported')as error:scan(root,export)
    assert error.value.sample['complete']is False


@pytest.mark.parametrize('where',['enumeration','recording'])
def test_successful_slow_completion_refuses_after_fixed_two_seconds(monkeypatch,tmp_path,where):
    root,export=roots(tmp_path);clock=[0.];names=subject._names
    monkeypatch.setattr(subject,'time',SimpleNamespace(monotonic=lambda:clock[0],time_ns=time.time_ns))
    def slow(path,*native):
        value=names(path,*native)
        if where=='enumeration':clock[0]=2.000001
        return value
    monkeypatch.setattr(subject,'_names',slow)
    def record(row):
        if where=='recording':clock[0]=2.000001
    with pytest.raises(old.StorageViolation,match='deadline'):
        subject.scan_owned_storage_directory_reconciled(root,export,limits(),policy=old.native_io_complete_scan_policy(),record_attempt=record)


def test_active_cancellation_propagates_without_followon_enumeration(monkeypatch,tmp_path):
    root,export=roots(tmp_path);names=subject._names;calls=[]
    def recorded(path,*native):calls.append(path);return names(path,*native)
    monkeypatch.setattr(subject,'_names',recorded)
    with pytest.raises(KeyboardInterrupt):scan(root,export,active=lambda:(_ for _ in ()).throw(KeyboardInterrupt()))
    assert calls==[]


def test_exact_policy_only_and_default_remains_single_scan(monkeypatch,tmp_path):
    root,export=roots(tmp_path)
    with pytest.raises(ValueError,match='exact explicit'):
        subject.scan_owned_storage_directory_reconciled(root,export,limits(),policy=old.CompleteScanPolicy(),record_attempt=lambda x:None)
    monkeypatch.setattr(subject,'_names',lambda x:pytest.fail('new mode reached fromold API'))
    assert old.scan_owned_storage(root,export,limits())['complete']


class _GroupAffinity(ctypes.Structure):
    _fields_=[('Mask',ctypes.c_size_t),('Group',ctypes.c_ushort),('Reserved',ctypes.c_ushort*3)]


def _thread_affinity_api():
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentThread.restype=wintypes.HANDLE
    kernel.SetThreadGroupAffinity.argtypes=[wintypes.HANDLE,ctypes.POINTER(_GroupAffinity),ctypes.POINTER(_GroupAffinity)]
    kernel.SetThreadGroupAffinity.restype=wintypes.BOOL
    kernel.GetThreadGroupAffinity.argtypes=[wintypes.HANDLE,ctypes.POINTER(_GroupAffinity)]
    kernel.GetThreadGroupAffinity.restype=wintypes.BOOL
    return kernel


def _pin_current_thread(processor):
    kernel=_thread_affinity_api();wanted=_GroupAffinity(1<<processor,0);previous=_GroupAffinity();now=_GroupAffinity()
    if not kernel.SetThreadGroupAffinity(kernel.GetCurrentThread(),ctypes.byref(wanted),ctypes.byref(previous)):
        raise ctypes.WinError(ctypes.get_last_error())
    assert kernel.GetThreadGroupAffinity(kernel.GetCurrentThread(),ctypes.byref(now)) and (now.Mask,now.Group)==(1<<processor,0)
    return previous


def _restore_current_thread(previous):
    kernel=_thread_affinity_api()
    if not kernel.SetThreadGroupAffinity(kernel.GetCurrentThread(),ctypes.byref(previous),None):
        raise ctypes.WinError(ctypes.get_last_error())


def test_owned_live_rename_children_and_large_input_roster_are_completely_observed(tmp_path):
    import psutil
    root,export=roots(tmp_path);static=root/'inputs';static.mkdir()
    for i in range(2700):(static/f'{i}.h').write_bytes(b'declared-source-fixture\n')
    writer=tmp_path/'trusted_writer.py'
    writer.write_text('''from pathlib import Path
import os,sys,time,psutil
r=Path(sys.argv[1]);core=int(sys.argv[2]);assert psutil.Process().cpu_affinity()==[core];d=r/('writer'+str(core));d.mkdir()
(r/('ready'+str(core))).write_text(str(os.getpid()))
t=time.monotonic();n=0
while not(r/'STOP').exists()and time.monotonic()-t<35:
 p=d/(str(n)+'.tmp');p.write_bytes(bytes([core])*65536);os.replace(p,d/(str(n%32)+'.obj'));n+=1;time.sleep(.01)
raise SystemExit(0 if(r/'STOP').exists()else2)
'''.replace('else2','else 2'))
    # The scanner is this pytest thread, pinned to processor 0 of group 0; each writer is
    # placed on its own processor before it runs. The pytest process itself is not re-pinned:
    # once torch spreads it over both processor groups, Windows refuses a process mask (WinError 87).
    children=[];handles=[];previous=_pin_current_thread(0)
    try:
        for core in [1,2,3]:
            out=(tmp_path/f'writer{core}.stdout').open('wb');err=(tmp_path/f'writer{core}.stderr').open('wb');handles +=[out,err]
            child=WindowsOwnedProcess([sys.executable,'-B',str(writer),str(root),str(core)],
                cwd=str(tmp_path),env=dict(os.environ),stdout=out,stderr=err,max_memory_bytes=128<<20,cpu_affinity=[core])
            assert child.assigned_before_resume and child.cpu_affinity==[core];children.append(child)
        deadline=time.monotonic()+5
        while not all((root/f'ready{i}').exists()for i in [1,2,3]):
            assert time.monotonic()<deadline and all(c.poll()is None for c in children)
            time.sleep(.01)
        lim=old.StorageLimits(64<<20,4096,32<<20,.02);proof=[]
        for i in range(8):
            assert all(c.poll()is None for c in children)
            windows=[]
            try:
                value=scan(root,export,lim,windows)
            except old.StorageViolation as error:
                (tmp_path/f'LIVE_SCAN_{i}_REFUSED.json').write_text(json.dumps(
                    dict(reason=str(error), sample=error.sample, raw_windows=windows)))
                raise
            (tmp_path/f'LIVE_SCAN_{i}.json').write_text(json.dumps(dict(result=value,raw_windows=windows)))
            assert value['complete']and value['global_generation']<=3 and value['elapsed_seconds']<=2
            assert value['sample']['files']>=2703 and all(c.poll()is None for c in children)
            proof.append(dict(scan=i,seconds=value['elapsed_seconds'],attempts=len(value['attempts']),
                              windows=len(windows),files=value['sample']['files']))
        (tmp_path/'LIVE_SCAN_PROOF.json').write_text(json.dumps(proof))
        assert len(proof)==8
    finally:
        terminals=[]
        try:
            (root/'STOP').write_text('normal owned-child stop')
            for child in children:
                row = dict(pid=child.pid, creation=child.creation_time())
                try:
                    row['exit'] = child.wait(timeout=5)
                    until = time.monotonic() + 3
                    while child.tree_status()['active_processes'] and time.monotonic() < until:
                        time.sleep(.01)
                    row['terminal'] = child.tree_status()
                except (OSError, subprocess.TimeoutExpired) as error:
                    row['error'] = str(error)
                terminals.append(row)
            (tmp_path/'LIVE_CHILD_TERMINALS.json').write_text(json.dumps(terminals))
        finally:
            for child in children:
                child.close()
            for handle in handles:
                handle.close()
            _restore_current_thread(previous)
        assert all(row.get('exit') == 0 and row.get('terminal', {}).get('active_processes') == 0
                   for row in terminals), terminals
        if len(terminals)==3 and (tmp_path/'LIVE_SCAN_PROOF.json').is_file():
            assert root.resolve().parent==tmp_path.resolve()and root.name=='case'
            shutil.rmtree(root)
