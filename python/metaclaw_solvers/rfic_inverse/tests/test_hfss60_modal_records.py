"""Modal caller records at the canonical result transport's logical bound.

An actual >16 MiB record goes through the production writer, the bounded reader
and sealed-release recovery with its original-owner checks; receipts keep only
a compact reference. Synthetic host fixtures: no native launch or license.
"""
import inspect
import stat

import pytest
from metaclaw_core import yaml_io

from metaclaw_solvers.hfss import result_transport as transport
from metaclaw_solvers.rfic_inverse import hfss60_modal_native as modal, hfss60_modal_receipts as receipts
from metaclaw_solvers.rfic_inverse.tests.test_hfss60_modal_receipts import fresh_reply, sealed_case


def rewrite(path, value):
    path.chmod(stat.S_IREAD | stat.S_IWRITE)
    path.unlink()
    modal.write_record(path, value)


def test_record_above_16_mib_is_written_read_recovered_and_owner_checked(tmp_path):
    request, report, record, identity = sealed_case(tmp_path, large=True)
    target = tmp_path / 'result-A.yaml'
    # The 16 MiB default writer refuses this record after its native run completed.
    with pytest.raises(yaml_io.YamlError, match='byte limit'):
        yaml_io.write_yaml(tmp_path / 'default-bound.yaml', record)
    rewrite(target, record)  # the production writer, not the fixture splice
    assert transport.INLINE_MAX_BYTES < target.stat().st_size <= transport.LOGICAL_MAX_BYTES
    assert receipts.run_record(tmp_path, 'result-A.yaml') == record
    life = receipts.case_lifecycle(tmp_path, 'A', request, report)
    assert life['host_result_transport'] == 'reference' and life['host_result_identity'] == identity
    assert life['canonical_api_reply_verified'] is True and life['native_run_id'] == 'fixed'
    # Another run's solve cannot own this case's admitted result, however large.
    rewrite(target, dict(record, hfss_api_reply=fresh_reply(run_id='design-other', solve_id='design-other')))
    with pytest.raises(ValueError, match='solve owner differs'):
        receipts.case_lifecycle(tmp_path, 'A', request, report)


def test_operation_receipt_references_the_one_retained_record(tmp_path, monkeypatch):
    from metaclaw_solvers.rfic_inverse import hfss60_native
    bulk = '0' + 'f' * (17 * 2**20)

    def run(value, root, **kwargs):
        return {'schema': 'metaclaw.hfss-simir-result/1', 'success': True, 'stage': 'native_sweep_complete',
                'execution_id': 'fixed', 'synthetic_no_native': True, 'bulk_fixture': bulk}
    monkeypatch.setattr(hfss60_native, 'run', run)
    root = tmp_path / 'only-A'
    result = modal.run_minimal(root, runtime_descriptor={'synthetic_only': True}, authorized=True)
    receipt = yaml_io.read_yaml(root / 'operation-receipt.yaml')
    size = (root / 'result-A.yaml').stat().st_size
    assert receipt['schema'] == 'metaclaw.hfss-modal-single-fixture-result/2' and receipt['case_B_launched'] is False
    assert receipt['result'] == {'path': 'result-A.yaml', 'written': True, 'size': size, 'execution_id': 'fixed',
                                 'success': True, 'stage': 'native_sweep_complete'}
    # One retained copy: the receipt stays small while the record exceeds the inline bound.
    assert size > transport.INLINE_MAX_BYTES and (root / 'operation-receipt.yaml').stat().st_size < 4096
    assert receipts.run_record(root, 'result-A.yaml') == result


def test_reference_reports_an_unwritten_record_without_inventing_one(tmp_path):
    assert modal.result_reference(tmp_path / 'result-A.yaml', None) is None
    assert modal.result_reference(tmp_path / 'result-A.yaml', {'success': False, 'stage': 'source_host_failed'}) == {
        'path': 'result-A.yaml', 'written': False, 'size': None, 'execution_id': None, 'success': False,
        'stage': 'source_host_failed'}


def test_native_report_reader_uses_the_declared_logical_bound():
    source = inspect.getsource(receipts.read_case)
    assert "run_record(root,case+'/evidence/hfss-run-report.yaml')" in source
    assert 'LOGICAL_MAX_BYTES' in inspect.getsource(receipts.run_record)
