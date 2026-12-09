from pathlib import Path
import pytest
from metaclaw_core.rfic_control import register_spec as spec
from metaclaw_core.rfic_control.rtl import generate_rtl
from metaclaw_core.rfic_control.verification import generate_testbench,verify
from metaclaw_core.rfic_control.library import inspect_standard_cells


def test_generated_protocol_is_owned_by_register_spec(monkeypatch):
    original=generate_rtl()
    monkeypatch.setitem(spec.STATUS_CODES,'BAD_CRC',9)
    updated=generate_rtl()
    assert "RESP_BAD_CRC=8'h01" in original and "RESP_BAD_CRC=8'h09" in updated
    assert original!=updated and '@@' not in updated
    assert 'always @(posedge CTRL_CLK or negedge RESET_N)' in updated


def test_independent_package_crc_fixtures_are_exercised_in_hdl():
    bench=generate_testbench()
    for vector in ('0210000189','0210800038','021200015f','030000003a','01110000df','0000000000'):
        assert "40'h"+vector in bench
    assert '$fatal' in bench and 'CONTROL_RTL_PASS' in bench
    assert '@@' not in bench


def test_missing_hdl_tool_never_claims_native_success(tmp_path):
    with pytest.raises(FileNotFoundError): verify(tmp_path/'out',tools_directory=tmp_path/'missing')
    assert not (tmp_path/'out').exists()


def test_absent_standard_cells_stay_unavailable(tmp_path):
    record=inspect_standard_cells(tmp_path)
    assert record['status']=='missing_required_views'
    assert not any(record['needed_primitives'].values())
    assert record['fabrication_ready'] is False


def test_owned_native_cancellation_retains_cost_receipt(tmp_path):
    import os,sys,time
    from metaclaw_core import yaml_io
    from metaclaw_core.rfic_control.verification import _execute
    with pytest.raises(InterruptedError):
        _execute([sys.executable,'-c','import time; time.sleep(30)'],tmp_path,'cancelled',
                 dict(os.environ),time.monotonic()+5,cancel_check=lambda:True)
    result=yaml_io.read_yaml(tmp_path/'cancelled.receipt.yaml')
    assert result['failure']['type']=='InterruptedError'
    assert 0<=result['elapsed_seconds']<5
    assert result['exit_code'] is not None
