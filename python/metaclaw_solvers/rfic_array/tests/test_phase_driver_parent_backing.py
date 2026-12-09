"""Synthetic exact-backing tests; no native inspection or physical generation."""
from pathlib import Path
import pytest

from metaclaw_solvers.rfic_array import phase_driver_parent as parent


def files(tmp_path,*values):
    paths=[]
    for i,value in enumerate(values):
        path=tmp_path/str(i);path.write_bytes(value);paths.append(path)
    return paths


def test_exact_duplicate_paths_retain_distinct_identity_with_one_immutable_backing(tmp_path):
    a,b=files(tmp_path,b'abcd',b'abcd');w=parent._InspectionInputs();w.MAX_BYTES=4
    w.add(a);w.add(b);w.add(a);w.tree(tmp_path)
    assert set(w.files)=={a,b} and w.size==8 and w.retained_size==4
    assert w.files[a] is w.files[b] and len(w._payloads[4])==1
    w.current()


def test_equal_length_is_only_index_not_equality_and_unique_exhaustion_precedes_allocation(tmp_path,monkeypatch):
    a,b=files(tmp_path,b'abcd',b'abce');w=parent._InspectionInputs();w.MAX_BYTES=4;w.add(a)
    original=w._bytes;seen=[]
    def bounded(path,limit):seen.append(limit);return original(path,limit)
    monkeypatch.setattr(w,'_bytes',bounded)
    with pytest.raises(ValueError,match='Bounded'):w.add(b)
    assert seen==[0] and set(w.files)=={a} and w.size==w.retained_size==4
    w.MAX_BYTES=8;w.add(b)
    assert w.retained_size==w.size==8 and w.files[a]!=w.files[b]


@pytest.mark.parametrize('member',[0,1])
@pytest.mark.parametrize('mutation',['same_size','grow','delete'])
def test_former_duplicate_retains_its_own_full_currentness(tmp_path,member,mutation):
    paths=files(tmp_path,b'abcd',b'abcd');w=parent._InspectionInputs();w.tree(tmp_path)
    path=paths[member]
    if mutation=='delete':path.unlink()
    else:path.write_bytes(b'wxyz' if mutation=='same_size' else b'abcde')
    with pytest.raises((ValueError,FileNotFoundError)):w.current()
    assert w.files[paths[0]]==w.files[paths[1]]==b'abcd'


def test_member_growth_and_file_count_remain_bounded_with_duplicate_payloads(tmp_path):
    a,b=files(tmp_path,b'abcd',b'abcd');w=parent._InspectionInputs();w.MAX_FILES=1;w.add(a)
    with pytest.raises(ValueError,match='file limit'):w.add(b)
    w=parent._InspectionInputs();w.tree(tmp_path);(tmp_path/'new').write_bytes(b'abcd')
    with pytest.raises(ValueError,match='membership'):w.current()


@pytest.mark.parametrize('limit',['MAX_FILE','MAX_MEMBERS','MAX_TREES','MAX_TOTAL_MEMBERS'])
def test_existing_caps_are_not_bypassed_by_equal_bytes(tmp_path,limit,monkeypatch):
    files(tmp_path,b'abcd',b'abcd');monkeypatch.setattr(parent._InspectionInputs,limit,0);w=parent._InspectionInputs()
    with pytest.raises(ValueError):w.tree(tmp_path)


def test_duplicate_comparison_reads_in_bounded_chunks_not_a_second_full_payload(tmp_path,monkeypatch):
    a,b=files(tmp_path,b'abcdefghij',b'abcdefghij');w=parent._InspectionInputs();w.COMPARE_CHUNK=3;w.add(a)
    opened=Path.open;reads=[]
    class Stream:
        def __init__(self,stream):self.stream=stream
        def __enter__(self):return self
        def __exit__(self,*args):self.stream.close()
        def read(self,n):reads.append(n);return self.stream.read(n)
    def tracked(path,*args,**kwargs):
        value=opened(path,*args,**kwargs);return Stream(value) if path==b else value
    monkeypatch.setattr(Path,'open',tracked)
    monkeypatch.setattr(w,'_bytes',lambda *a:pytest.fail('Exact duplicate may not allocate another full payload'))
    w.add(b);assert reads==[3,3,3,1,1] and w.files[a] is w.files[b]


def test_no_cross_operation_payload_or_acceptance_reuse(tmp_path):
    a,=files(tmp_path,b'abcd');first=parent._InspectionInputs();first.add(a)
    a.write_bytes(b'wxyz');second=parent._InspectionInputs();second.add(a)
    assert first._payloads is not second._payloads
    assert first.files[a]==b'abcd' and second.files[a]==b'wxyz'
    assert first.retained_size==second.retained_size==4
    with pytest.raises(ValueError):first.current()
    second.current()


def test_existing_batch_cancellation_still_wins_before_witness_check(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_array import driver_output_access
    a,=files(tmp_path,b'abcd');w=parent._InspectionInputs();w.add(a)
    batch=object.__new__(driver_output_access._Batch);batch.inputs=w;batch.cancelled=lambda:True
    monkeypatch.setattr(w,'current',lambda:pytest.fail('Cancelled batch must not continue reading'))
    with pytest.raises(InterruptedError):batch.check()


def test_ancestor_link_is_rejected_before_duplicate_comparison(tmp_path,monkeypatch):
    a,b=files(tmp_path,b'abcd',b'abcd');w=parent._InspectionInputs();w.add(a);plain=w.plain
    def reject(path):
        if Path(path)==b:raise ValueError('synthetic reparse ancestor')
        return plain(path)
    monkeypatch.setattr(w,'plain',reject)
    monkeypatch.setattr(w,'_equal_payload',lambda *args:pytest.fail('No comparison through reparse path'))
    with pytest.raises(ValueError,match='reparse'):w.add(b)
    assert set(w.files)=={a}
