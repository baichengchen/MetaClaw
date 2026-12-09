"""No-factor controls for exact native factor-entry/return attribution."""
from types import SimpleNamespace
import numpy as np
import pytest
from scipy import sparse
from metaclaw_solvers.rfic_inverse import maxwell_solve as module


def test_factor_events_surround_only_the_native_entry_and_return(monkeypatch):
    records=[]
    def fake(*args,**kwargs):
        records.append(('inside',{}))
        return SimpleNamespace(L=SimpleNamespace(nnz=2),U=SimpleNamespace(nnz=2))
    monkeypatch.setattr(module,'splu',fake)
    callback=lambda stage,**details:records.append((stage,details))
    module._EquilibratedILU(sparse.eye(2,dtype=np.complex128,format='csr'),
        module.SolvePolicy(1024**2,1,preconditioner='equilibrated_lu_refinement'),lambda:None,
        event_callback=callback)
    assert [record[0] for record in records]==['native_factor_enter','inside','native_factor_return']
    assert records[0][1]['utc'].endswith('+00:00') and records[-1][1]['utc'].endswith('+00:00')


def test_factor_failure_preserves_enter_without_claiming_return(monkeypatch):
    records=[]
    def failure(*args,**kwargs):raise RuntimeError('simulated factor failure')
    monkeypatch.setattr(module,'splu',failure)
    with pytest.raises(module._SparseFactorFailure):
        module._EquilibratedILU(sparse.eye(2,dtype=np.complex128,format='csr'),
            module.SolvePolicy(1024**2,1,preconditioner='equilibrated_lu_refinement'),lambda:None,
            event_callback=lambda stage,**details:records.append(stage))
    assert records==['native_factor_enter']


@pytest.mark.parametrize('kind',['equilibrated_ilu','equilibrated_lu_refinement'])
def test_contained_timeout_labels_both_sparse_factor_kinds_without_launch(monkeypatch,tmp_path,kind):
    import os
    class FakeChild:
        pid=os.getpid()
        ended=False
        def poll(self):return -9 if self.ended else None
        def kill(self):self.ended=True
        def wait(self,timeout):return -9
    child=FakeChild()
    monkeypatch.setattr(module.subprocess,'Popen',lambda *args,**kwargs:child)
    ticks=iter([0.,2.,3.])
    monkeypatch.setattr(module.time,'monotonic',lambda:next(ticks))
    identity=sparse.eye(2,dtype=np.complex128,format='csr')
    with pytest.raises(module.MaxwellSolveFailure,match='native sparse factor setup') as failure:
        module.solve_selected_contained(identity,identity,identity,
            policy=module.SolvePolicy(1024**3,1,preconditioner=kind),
            workdir=tmp_path/'contained')
    assert failure.value.diagnostics['failure']['type']=='TimeoutError'
    assert failure.value.diagnostics['owned_process_exited'] and child.ended
    assert not failure.value.diagnostics['solver_completed']
