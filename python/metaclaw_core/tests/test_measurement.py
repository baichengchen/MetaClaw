"""Resource census cache semantics, without native work or CUDA."""
from contextlib import nullcontext
from types import SimpleNamespace

import psutil
import pytest

from metaclaw_core import measurement as M


@pytest.fixture
def tree(monkeypatch):
    state=dict(now=10.,children=[2],discovery=0,threads={},processes={1:[100.,2,10.],2:[200.,3,3.]})
    class Process:
        def __init__(self,pid):
            if pid not in state['processes']:raise psutil.NoSuchProcess(pid)
            self.pid=pid
        def create_time(self):return state['processes'][self.pid][0]
        def children(self,recursive):
            state['discovery']+=1
            return [Process(pid) for pid in state['children'] if pid in state['processes']]
        def oneshot(self):return nullcontext()
        def memory_info(self):return SimpleNamespace(rss=100,private=150,peak_wset=200)
        def memory_full_info(self):return SimpleNamespace(uss=80)
        def cpu_times(self):return SimpleNamespace(user=state['processes'][self.pid][2],system=0.)
        def name(self):return 'fixture'
        def num_threads(self):
            state['threads'][self.pid]=state['threads'].get(self.pid,0)+1
            value=state['processes'][self.pid][1]
            if value is None:raise psutil.AccessDenied(self.pid)
            return value
    monkeypatch.setattr(psutil,'Process',Process)
    monkeypatch.setattr(M.time,'perf_counter',lambda:state['now'])
    state.update(root=Process(1),driver=SimpleNamespace(sample=lambda:{}))
    return state


def test_cached_census_still_reads_fresh_memory_and_cpu(tree):
    cache=M.ProcessTreeSampler()
    first=M.sample_tree(tree['root'],tree['driver'],census=cache)
    tree['now']+=.02;tree['processes'][2][2]=7
    second=M.sample_tree(tree['root'],tree['driver'],census=cache)
    assert tree['discovery']==1 and tree['threads']=={1:1,2:1}
    assert second['processes'][1]['cpu_seconds']==7 and second['rss_bytes']==200
    assert second['processes'][1]['threads_observation_age_s']==pytest.approx(.02)
    assert not second['processes'][1]['threads_refreshed']
    assert first['tree_discovery_refreshed'] and not second['tree_discovery_refreshed']
    tree['now']+=5
    M.sample_tree(tree['root'],tree['driver'],census=cache)
    assert tree['threads']=={1:2,2:2}


def test_pid_reuse_does_not_inherit_threads_or_membership(tree):
    cache=M.ProcessTreeSampler();M.sample_tree(tree['root'],tree['driver'],census=cache)
    tree['processes'][2]=[300.,9,0.];tree['now']+=.02
    value=M.sample_tree(tree['root'],tree['driver'],census=cache)
    assert [p['pid'] for p in value['processes']]==[1]
    tree['now']+=.5
    value=M.sample_tree(tree['root'],tree['driver'],census=cache)
    assert value['processes'][1]['threads']==9 and value['processes'][1]['created_at_seconds']==300.


def test_exited_child_is_removed_and_discovery_gap_is_explicit(tree):
    cache=M.ProcessTreeSampler();M.sample_tree(tree['root'],tree['driver'],census=cache)
    del tree['processes'][2];tree['processes'][3]=[400.,1,0.];tree['children']=[3];tree['now']+=.02
    value=M.sample_tree(tree['root'],tree['driver'],census=cache)
    assert [p['pid'] for p in value['processes']]==[1] and value['tree_discovery_age_s']>0
    tree['now']+=.5
    assert [p['pid'] for p in M.sample_tree(tree['root'],tree['driver'],census=cache)['processes']]==[1,3]


def test_reused_root_is_never_adopted(tree):
    cache=M.ProcessTreeSampler();M.sample_tree(tree['root'],tree['driver'],census=cache)
    tree['processes'][1]=[900.,1,0.]
    assert M.sample_tree(tree['root'],tree['driver'],census=cache)['processes']==[]


def test_unavailable_thread_count_preserves_memory_and_summary(tree):
    tree['processes'][2][1]=None
    value=M.sample_tree(tree['root'],tree['driver'],census=M.ProcessTreeSampler())
    assert value['rss_bytes']==200 and value['processes'][1]['threads'] is None
    assert value['processes'][1]['threads_unavailable']=='AccessDenied'
    summary=M.summarize_samples([value])
    assert summary['maximum_observed_threads']==2 and summary['thread_count_missing_process_samples']==1
    for process in value['processes']:process['threads']=None
    assert M.summarize_samples([value])['maximum_observed_threads'] is None


def test_process_high_water_roster_separates_reused_pids(tree):
    first=M.sample_tree(tree['root'],tree['driver'])
    tree['processes'][2][0]=500.
    second=M.sample_tree(tree['root'],tree['driver'])
    second['processes'][1]['peak_working_set_bytes']=50
    summary=M.summarize_samples([first,second])
    entries=[p for p in summary['process_peak_working_sets_by_identity'] if p['pid']==2]
    assert [(p['created_at_seconds'],p['peak_working_set_bytes']) for p in entries]==[(200.,200),(500.,50)]
    assert summary['process_peak_working_sets_bytes']['2']==200 # compatibility map, explicitly lossy
