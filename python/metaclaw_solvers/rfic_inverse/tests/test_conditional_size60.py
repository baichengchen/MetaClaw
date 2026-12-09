import copy
import math
from types import SimpleNamespace
import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.conditional_size60 import _DenseSize,OwnedSizeCallback,NativeQueryRecorder


def inputs():
    root=dict(kind='domain',id='D')
    box=dict(kind='conductor',id='B',bounds_um=[0.,0.,0.,1.,2.,3.],material=dict(role='conductor'))
    a=np.array([1.,1.,0.])/math.sqrt(2);b=np.array([0.,0.,1.]);q=np.array([5.,2.,3.])
    cap=dict(kind='cap',id='P',corners_um=[q.tolist(),(q+2*a).tolist(),(q+2*a+b).tolist(),(q+b).tolist()])
    return dict(ordered_inputs=[root,box,cap])


def oracle(expression,x,y,z):
    return eval(compile(expression.replace('^','**'),'<fixed expression>','eval'),
                {'__builtins__':{},'Min':min,'Max':max,'Sqrt':math.sqrt},dict(x=x,y=y,z=z))


@pytest.mark.parametrize('point',[(0.,0.,0.),(.3,.5,.4),(1.,2.,3.),(5.,2.,3.),(6.,3.,3.5),(-1300.,1480.,1466.),(5.,2.,3.001)])
def test_exact_box_tilt_corner_and_far_distance(point):
    e=_DenseSize(inputs());ref=oracle(e.expression,*point)
    assert abs(e(*point)-ref)<=128*np.finfo(float).eps*max(ref,e(*point))


@pytest.mark.parametrize('value',[float('nan'),float('inf'),1j,True,np.float32(1),np.float64(1)])
def test_finite_binary64_coordinate_contract(value):
    with pytest.raises((ValueError,FloatingPointError)):_DenseSize(inputs())(value,0.,0.)


@pytest.mark.parametrize('change',[
    lambda i:i['ordered_inputs'][1]['material'].update(role='dielectric'),
    lambda i:i['ordered_inputs'][1].update(bounds_um=[0.,0.,0.,-1.,2.,3.]),
    lambda i:i['ordered_inputs'][2]['corners_um'][0].__setitem__(0,complex(5)),
    lambda i:i['ordered_inputs'][2]['corners_um'][2].__setitem__(0,99.),
    lambda i:i['ordered_inputs'].append(copy.deepcopy(i['ordered_inputs'][1])),
])
def test_bad_original_support_refused(change):
    i=inputs();change(i)
    with pytest.raises(ValueError):_DenseSize(i)


class MockGmsh:
    def __init__(self,e):
        self.fields={7:('MathEval',e.expression)};self.events=[];self.options={};self.current='owned'
        field=SimpleNamespace(list=lambda:list(self.fields),getType=lambda t:self.fields[t][0],
            getString=lambda t,k:self.fields[t][1],remove=self.remove)
        mesh=SimpleNamespace(field=field,setSizeCallback=self.install,removeSizeCallback=self.uninstall)
        self.model=SimpleNamespace(mesh=mesh,getCurrent=lambda:self.current)
        self.option=SimpleNamespace(setNumber=lambda k,v:self.options.__setitem__(k,v))
    def remove(self,t):self.events.append('remove-field');del self.fields[t]
    def install(self,cb):self.events.append('install-callback');self.cb=cb
    def uninstall(self):self.events.append('remove-callback')


def test_callback_lifecycle_prior_size_and_clamp_factor_semantics(tmp_path):
    e=_DenseSize(inputs());g=MockGmsh(e);c=OwnedSizeCallback(g,e,expected_model='owned',failure_marker=tmp_path/'failure.json')
    assert g.events==['remove-field','install-callback'];assert not g.fields
    for lc in (.01,.025,.2,1000.):
        value=g.cb(1,10,0.,0.,0.,lc)
        assert value==min(lc,.8)
        assert max(.025,min(250.,value))*g.options['Mesh.MeshSizeFactor']==max(.025,min(250.,lc,.8))
    assert c.report()['calls']==4;c.close();c.close();assert g.events[-1]=='remove-callback'


@pytest.mark.parametrize('args',[(1,2,float('nan'),0.,0.,1.),(1,2,0.,0.,0.,-1.),([1],2,0.,0.,0.,1.)])
def test_ctypes_error_latch_has_finite_fallback_and_refuses_admission(args,tmp_path):
    e=_DenseSize(inputs());g=MockGmsh(e);c=OwnedSizeCallback(g,e,expected_model='owned',failure_marker=tmp_path/'failure.json')
    assert g.cb(*args)==.025;assert g.cb(1,2,0.,0.,0.,1.)==.025
    saved=(tmp_path/'failure.json').read_bytes();assert len(saved)<2048
    assert g.cb(1,2,0.,0.,0.,1.)==.025;assert (tmp_path/'failure.json').read_bytes()==saved
    with pytest.raises(RuntimeError):c.check()
    with pytest.raises(RuntimeError):c.close()
    assert g.events[-1]=='remove-callback';assert c.report()['latched_failure']


def test_unrelated_field_and_changed_model_are_refused_before_mutation(tmp_path):
    e=_DenseSize(inputs());g=MockGmsh(e);g.fields[7]=('MathEval','42')
    with pytest.raises(ValueError):OwnedSizeCallback(g,e,expected_model='owned',failure_marker=tmp_path/'failure.json')
    assert not g.events
    g=MockGmsh(e)
    with pytest.raises(ValueError):OwnedSizeCallback(g,e,expected_model='different',failure_marker=tmp_path/'failure.json')
    assert not g.events


def test_source_arrays_are_immutable_and_input_mutation_does_not_change_bound_values():
    i=inputs();e=_DenseSize(i);before=e(0.,0.,0.);i['ordered_inputs'][1]['bounds_um'][3]=.01
    assert e(0.,0.,0.)==before
    with pytest.raises(ValueError):e.boxes[0,0]=2


def test_pinned_null_geometry_query_preserves_lc_without_distance_field(tmp_path):
    e=_DenseSize(inputs());g=MockGmsh(e);c=OwnedSizeCallback(g,e,expected_model='owned',failure_marker=tmp_path/'failure.json')
    assert e(0.,0.,0.)==.8
    assert g.cb(-1,-1,0.,0.,0.,1e22)==1e22
    c.check();assert not (tmp_path/'failure.json').exists();c.close()


@pytest.mark.parametrize('pair',[(-1,1),(0,-1),(4,1)])
def test_only_pinned_null_sentinel_pair_is_admitted(pair,tmp_path):
    e=_DenseSize(inputs());g=MockGmsh(e);c=OwnedSizeCallback(g,e,expected_model='owned',failure_marker=tmp_path/'failure.json')
    assert g.cb(*pair,0.,0.,0.,1.)==.025
    assert (tmp_path/'failure.json').exists()
    with pytest.raises(RuntimeError):c.close()


def test_original_unreserved_row_pattern_loses_one_with_forced_interleaving():
    import threading
    from concurrent.futures import ThreadPoolExecutor
    rows=np.zeros((2,8));count=np.zeros(1,dtype=np.int64);barrier=threading.Barrier(2)
    lock=threading.Lock()
    def unsafe(value):
        index=int(count[0]);barrier.wait(timeout=1)
        rows[index]=value
        with lock:count[0]+=1
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(unsafe,[1.,2.]))
    assert count[0]==2 and np.count_nonzero(np.all(rows==0,axis=1))==1


def test_locked_reservations_keep_every_row_and_completed_write_under_two_threads():
    import threading
    from concurrent.futures import ThreadPoolExecutor
    rows=np.zeros((2,8));count=np.zeros(1,dtype=np.int64);flags=np.zeros(2,dtype=np.uint8)
    recorder=NativeQueryRecorder(rows,count,flags);barrier=threading.Barrier(2)
    def observe(value):
        index=recorder.reserve();barrier.wait(timeout=1)
        recorder.finish(index,np.full(8,value))
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(observe,[1.,2.]))
    actual=recorder.complete();assert sorted(actual[:,0])==[1.,2.];assert np.all(flags==1)
    with pytest.raises(ValueError):recorder.finish(0,np.ones(8))
    with pytest.raises(MemoryError):recorder.reserve()


def test_reserved_but_unfinished_query_can_never_pass_complete_gate():
    recorder=NativeQueryRecorder(np.zeros((2,8)),np.zeros(1,dtype=np.int64),np.zeros(2,dtype=np.uint8))
    first=recorder.reserve();second=recorder.reserve();recorder.finish(second,np.ones(8))
    with pytest.raises(ValueError):recorder.complete()
    recorder.finish(first,np.full(8,2.));assert len(recorder.complete())==2
