from contextlib import contextmanager
from types import SimpleNamespace
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_inverse.native_bank import OwnedNativeBank
from metaclaw_solvers.rfic_inverse import native_bank_worker as worker


@pytest.mark.parametrize('seconds,native,watchdog,transport',[(1200,1100,1150,1180),(600,500,550,580)])
def test_nested_deadlines_preserve_legacy_and_smaller_allocation(seconds,native,watchdog,transport):
    result=worker.worker_deadlines(seconds)
    assert result==dict(native_seconds=native,watchdog_seconds=watchdog,transport_seconds=transport,build_seconds=300)
    after=worker.worker_deadlines(seconds,17.5)
    assert after['native_seconds']==native-17.5
    assert after['watchdog_seconds']==watchdog-17.5
    assert after['transport_seconds']==transport-17.5


@pytest.mark.parametrize('seconds,elapsed',[(119,0),(1201,0),(True,0),(600.,0),(600,500),(600,float('nan')),(600,-1)])
def test_invalid_or_exhausted_budget_is_refused(seconds,elapsed):
    with pytest.raises(ValueError):worker.worker_deadlines(seconds,elapsed)


class Ledger:
    def __init__(self,remaining=600):
        self.allocation={'per_job_seconds':600};self.remaining=remaining;self.running=False;self.operations=[]
    def snapshot(self):return dict(remaining_seconds=self.remaining)
    @contextmanager
    def run(self,**values):
        self.operations.append(values);self.running=True;receipt=dict(resources={},status='running')
        try:yield receipt
        finally:self.running=False;receipt['status']='finished'


def test_operation_reservation_includes_staging_and_final_receipt(tmp_path):
    bank=object.__new__(OwnedNativeBank);bank.ledger=Ledger(577.9)
    def stage(scene,frequencies,destination,**options):
        assert bank.ledger.running
        assert options['timeout_seconds']==577
        assert options['operation_started']>0
        destination.mkdir();return destination
    bank._prepare=stage
    result=bank.prepare({},[60e9],tmp_path/'run')
    assert bank.ledger.operations[0]['timeout_seconds']==577
    assert yaml_io.read_yaml(result/'execution.yaml')['status']=='finished'


def test_insufficient_budget_refuses_before_staging(tmp_path):
    bank=object.__new__(OwnedNativeBank);bank.ledger=Ledger(119.9)
    bank._prepare=lambda *a,**k:pytest.fail('Insufficient allocation must not stage files')
    with pytest.raises(ValueError):bank.prepare({},[60e9],tmp_path/'run')
    assert bank.ledger.operations==[]
    assert not (tmp_path/'run').exists()


@pytest.mark.parametrize('operation,elapsed,expected_native',[(600,7.5,467.5),(1200,0,1075.)])
def test_worker_propagates_build_remainder_to_native(tmp_path,monkeypatch,operation,elapsed,expected_native):
    monkeypatch.chdir(tmp_path);retained=tmp_path/'toolchain';retained.mkdir()
    (retained/'contract.json').write_text('{}');(retained/'toolchain.json').write_text('{}')
    yaml_io.write_yaml(tmp_path/'request.yaml',dict(operation_timeout_seconds=operation,prelaunch_elapsed_seconds=elapsed,
        scene={},frequencies_Hz=[60e9],execution_profile=dict(retained_toolchain=str(retained),device=1,
        device_budget_gib=32,host_budget_gib=96,memory_mode='hybrid')))
    monkeypatch.setattr(worker,'create_contract',lambda *a:dict(design_dofs=3))
    times=iter([10.,35.]);monkeypatch.setattr(worker.time,'monotonic',lambda:next(times))
    observed={}
    monkeypatch.setattr(worker.native,'build',lambda *a,**kw:observed.update(build=kw['timeout_seconds']))
    def run(*a,**kw):observed.update(run=kw['timeout_seconds']);return dict(solver_completed=True)
    monkeypatch.setattr(worker.native,'run',run);worker.main()
    assert observed==dict(build=300.,run=expected_native)
