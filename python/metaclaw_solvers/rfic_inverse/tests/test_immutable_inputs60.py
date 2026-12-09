"""Real Windows scratch-file lease controls; no solver or GPU execution."""
from pathlib import Path
import os
import pytest
from metaclaw_solvers.rfic_inverse.immutable_inputs60 import ReadOnlyInputs


def test_actual_windows_deny_write_delete_and_release(tmp_path):
    p=tmp_path/'original.bin';p.write_bytes(b'original-data')
    with ReadOnlyInputs([p],maximum_bytes=1024,checkpoint=lambda:None) as lease:
        record=lease.verify()
        assert record['write_and_delete_denied'] and record['total_bytes']==13
        assert p.read_bytes()==b'original-data'
        with pytest.raises(OSError):p.write_bytes(b'changed')
        with pytest.raises(OSError):p.unlink()
        with ReadOnlyInputs([p],maximum_bytes=1024,checkpoint=lambda:None,expected=record['files']) as other:
            assert other.verify()['files']==record['files']
    p.write_bytes(b'released');assert p.read_bytes()==b'released'


def test_actual_hardlink_under_read_lease_preserves_original_identity(tmp_path):
    p=tmp_path/'original.bin';q=tmp_path/'linked.bin';p.write_bytes(b'original-data')
    with ReadOnlyInputs([p],maximum_bytes=1024,checkpoint=lambda:None) as lease:
        os.link(p,q)
        with ReadOnlyInputs([q],maximum_bytes=1024,checkpoint=lambda:None) as second:
            a=lease.verify()['files'][0];b=second.verify()['files'][0]
            assert {k:v for k,v in a.items() if k!='path'}=={k:v for k,v in b.items() if k!='path'}
            with pytest.raises(OSError):q.write_bytes(b'changed')
        assert lease.verify()['files'][0]==a
    assert p.read_bytes()==q.read_bytes()


def test_partial_failure_releases_every_acquired_handle(tmp_path):
    a=tmp_path/'a';b=tmp_path/'b';a.write_bytes(b'12');b.write_bytes(b'345')
    with pytest.raises(MemoryError):
        with ReadOnlyInputs([a,b],maximum_bytes=3,checkpoint=lambda:None):pass
    a.write_bytes(b'x');b.write_bytes(b'y')


def test_changed_expected_identity_refused_and_release(tmp_path):
    p=tmp_path/'p';p.write_bytes(b'x')
    with ReadOnlyInputs([p],maximum_bytes=10,checkpoint=lambda:None) as lease:record=lease.verify()['files']
    record[0]['bytes']=2
    with pytest.raises(ValueError):
        with ReadOnlyInputs([p],maximum_bytes=10,checkpoint=lambda:None,expected=record):pass
    p.write_bytes(b'ok')


def test_existing_writer_prevents_lease(tmp_path):
    p=tmp_path/'p';p.write_bytes(b'x')
    with p.open('r+b'):
        with pytest.raises(OSError):
            with ReadOnlyInputs([p],maximum_bytes=10,checkpoint=lambda:None):pass
