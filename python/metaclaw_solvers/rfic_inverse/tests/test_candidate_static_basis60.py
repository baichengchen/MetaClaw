import json
import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import candidate_static_basis60 as basis
from metaclaw_solvers.rfic_inverse import conditional_dc60 as dc
from metaclaw_solvers.rfic_inverse.tests.test_conditional_dc60 import slab


def system(count=1):
    nodes=[];cells=[];sigma=[];caps={}
    for index in range(count):
        n,t,s,c=slab((5.+index,10.+index),scale=1e-6)
        shift=len(nodes);n=n+np.array([index*2e-6,0.,0.])
        nodes.extend(n);cells.extend(t+shift);sigma.extend(s)
        caps.update({f'{index:02d}_{k}':v+shift for k,v in c.items()})
    return dc.assemble(np.array(nodes),np.array(cells,np.int64),np.array(sigma),caps,memory_budget_bytes=2**30)


def produce(s,tmp_path,**kw):
    return basis.produce_basis(s,(tmp_path/'basis').resolve(),factor_nnz_limit=2*s.interior_count**2,
        memory_budget_bytes=2**30,checkpoint=lambda:None,admit=lambda n:None,**kw)


@pytest.mark.parametrize('count',[1,13])
def test_fresh_complete_dynamic_columns_match_independent_layered_conductance(count,tmp_path):
    s=system(count);original=s.operator.data.copy();result=produce(s,tmp_path)
    with np.load(tmp_path/'basis/refined-reduction-arrays.npz') as z:g=z['G_S'];j=z['independent_joule_gram']
    expected=np.zeros((2*count,2*count))
    for i in range(count):
        value=1e-6/(.5/(5+i)+.5/(10+i));expected[2*i:2*i+2,2*i:2*i+2]=value*np.array([[1,-1],[-1,1]])
    np.testing.assert_allclose(g,expected,atol=1e-18,rtol=1e-12)
    np.testing.assert_allclose(j,expected,atol=1e-18,rtol=1e-12)
    np.testing.assert_array_equal(s.operator.data,original)
    with np.load(tmp_path/'basis'/result['final_state_file']) as z:
        assert z['high'].shape==(s.interior_count+2*count,2*count)
        np.testing.assert_array_equal(z['high'][s.interior_count:],np.eye(2*count))
        np.testing.assert_array_equal(z['low'][s.interior_count:],np.zeros((2*count,2*count)))
    assert result['numerical_gates_passed'] and not result['physical_qualification']
    assert result['factor']['factor_count']==1 and not result['old_states_consumed']
    assert result['native_compact_calls']==0


def test_defect_correction_preserves_low_pair_and_uses_one_factor(tmp_path,monkeypatch):
    s=system();original=basis.spla.splu;calls=[]
    def factory(*args,**kw):
        calls.append(kw);f=original(*args,**kw)
        class F:
            L=f.L;U=f.U;count=0
            def solve(self,b):
                self.count+=1;x=f.solve(b)
                if self.count==1:x[0,0]+=.0001
                return x
        return F()
    monkeypatch.setattr(basis.spla,'splu',factory)
    result=produce(s,tmp_path)
    assert len(calls)==1 and result['csr_correction_count']>0
    assert result['original_CSR_history'][0]['maximum']>1e-10
    with np.load(tmp_path/'basis'/result['final_state_file']) as z:assert np.any(z['low']!=0)
    assert max(result['metrics'].values())<=1e-10


def test_zero_or_noncontracting_factor_keeps_failure_and_cannot_pass(tmp_path,monkeypatch):
    s=system();f=basis.spla.splu(s.interior_operator.tocsc())
    class F:
        L=f.L;U=f.U
        def solve(self,b):return np.zeros_like(b)
    monkeypatch.setattr(basis.spla,'splu',lambda *a,**k:F())
    with pytest.raises(ValueError,match='noncontracting'):produce(s,tmp_path)
    assert not (tmp_path/'basis/basis-result.json').exists()
    failure=json.loads((tmp_path/'basis/basis-failure.json').read_text())
    assert len(failure['original_CSR_history'])==2


def test_material_gram_disagreement_is_not_a_basis_success(tmp_path,monkeypatch):
    s=system();original=dc.cell_variational_gram
    def altered(*a,**kw):
        result=original(*a,**kw);result['independent_joule_gram'][0,0]*=1.01;return result
    monkeypatch.setattr(dc,'cell_variational_gram',altered)
    with pytest.raises(ValueError,match='physical-cell'):produce(s,tmp_path)
    assert (tmp_path/'basis/state-00.npz').exists()
    assert not (tmp_path/'basis/basis-result.json').exists()


def test_budget_and_checkpoint_precede_any_factor_or_output(tmp_path,monkeypatch):
    s=system()
    def forbidden(*a,**k):raise AssertionError('factor must not run')
    monkeypatch.setattr(basis.spla,'splu',forbidden)
    with pytest.raises(MemoryError):basis.produce_basis(s,(tmp_path/'basis').resolve(),factor_nnz_limit=32,
        memory_budget_bytes=1,checkpoint=lambda:None,admit=lambda n:None)
    assert not (tmp_path/'basis').exists()
    with pytest.raises(InterruptedError):basis.produce_basis(s,(tmp_path/'basis').resolve(),factor_nnz_limit=32,
        memory_budget_bytes=2**30,checkpoint=lambda:(_ for _ in ()).throw(InterruptedError()),admit=lambda n:None)
    assert not (tmp_path/'basis').exists()


def test_actual_cap_rhs_mismatch_refused_before_factor(tmp_path,monkeypatch):
    s=system();s.terminal_rhs[0,0]*=1.1
    monkeypatch.setattr(basis.spla,'splu',lambda *a,**k:pytest.fail('factor should not run'))
    with pytest.raises(ValueError,match='RHS'):produce(s,tmp_path)
    assert not (tmp_path/'basis').exists()


def test_returned_factor_fill_is_bound_before_first_solve(tmp_path,monkeypatch):
    s=system()
    class Excess:
        class M:nnz=10000
        L=M();U=M()
        def solve(self,b):pytest.fail('excess factor cannot solve')
    monkeypatch.setattr(basis.spla,'splu',lambda *a,**k:Excess())
    with pytest.raises(MemoryError,match='fill'):produce(s,tmp_path)
    assert (tmp_path/'basis/factor-stats.json').exists()
    assert not (tmp_path/'basis/basis-result.json').exists()


def replay_fixture(tmp_path,monkeypatch):
    s=system(13);r=produce(s,tmp_path);root=(tmp_path/'basis').resolve()
    descriptor=dict(member='manufactured_routing_control',unique_caps=dict.fromkeys(s.contact_ids),
                    ports=[{'id':f'p{i}'} for i in range(16)])
    scene=dict(candidate_id='new_geometry_root')
    binding=dict(candidate_id=scene['candidate_id'],conditional_member=descriptor['member'],profile=dc.ROUTING_PROFILE,
        contact_ids=list(s.contact_ids),source_ids=[p['id'] for p in descriptor['ports']],
        all_original_arrays_reassembled_equal=True,old_states_consumed=False,physical_qualification=False)
    (root/'candidate-binding.json').write_text(json.dumps(binding))
    completion=dict(schema='metahz.rfic60-candidate-static-basis-operation/1',status='static_basis_completed',
        failure=None,returncode=0,cleanup=dict(reaped=True,remaining_owned_pids=[],cleanup_errors=[]),result_directory=str(root))
    path=tmp_path/'completion.json';path.write_text(json.dumps(completion))
    seen=[]
    def assemble(*args,**kwargs):
        seen.append((args,kwargs));return dict(system=s,estimated_combined_workspace_bytes=s.estimated_workspace_bytes)
    monkeypatch.setattr(dc,'assemble_candidate',assemble)
    monkeypatch.setattr(basis.spla,'splu',lambda *a,**k:pytest.fail('Replay cannot factor'))
    def replay():return basis.read_candidate_basis(None,None,None,descriptor,scene,root,
        completion_path=path,memory_budget_bytes=2**30,checkpoint=lambda:None,pdk_root=tmp_path/'explicit-pdk')
    return root,r,replay,seen


def test_independent_replay_consumes_all26_pairs_and_explicit_original_binding(tmp_path,monkeypatch):
    root,r,replay,seen=replay_fixture(tmp_path,monkeypatch);out=replay()
    assert out['high'].shape[1]==26 and out['complete_original_CSR_cell_Gram_replayed']
    assert not out['actual_operating_point'] and not out['current_margin_qualified']
    assert seen[0][1]['pdk_root']==tmp_path/'explicit-pdk'
    assert seen[0][1]['profile']==dc.ROUTING_PROFILE


def test_replay_rejects_last_cap_corruption(tmp_path,monkeypatch):
    root,r,replay,_=replay_fixture(tmp_path,monkeypatch);path=root/r['final_state_file']
    with np.load(path) as z:high=z['high'];low=z['low']
    low[-1,-1]=1e-15;np.savez(path,high=high,low=low)
    with pytest.raises(ValueError,match='Dirichlet'):replay()


def test_replay_rejects_changed_reduction_even_when_producer_passed(tmp_path,monkeypatch):
    root,_,replay,_=replay_fixture(tmp_path,monkeypatch);path=root/'refined-reduction-arrays.npz'
    with np.load(path) as z:a={k:z[k] for k in z.files}
    a['G_S'][-1,-1]*=1.001;np.savez(path,**a)
    with pytest.raises(ValueError,match='original replay'):replay()


def test_failed_owned_receipt_refused_before_geometry_reassembly(tmp_path,monkeypatch):
    _,_,replay,seen=replay_fixture(tmp_path,monkeypatch);path=tmp_path/'completion.json'
    c=json.loads(path.read_text());c['cleanup']['remaining_owned_pids']=[42];path.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='completion'):replay()
    assert not seen
