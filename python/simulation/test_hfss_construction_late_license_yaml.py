"""No checkout or process calls: current admission and original identity only."""
import copy
import hashlib
import json

import pytest

from simulation.test_hfss_construction_late_license import exchange, late, worker, controller, NOW


def test_current_exchange_uses_exact_yaml_and_preserves_typed_state(exchange):
    ready, approval, gate = exchange
    assert ready['encoding'] == approval['encoding'] == late.data_protocol.ENCODING
    assert late.data_protocol.loads(late.data_protocol.dumps(ready)) == ready
    accepted=late.accept_approval(ready,approval,gate,assert_worker=worker,assert_controller=controller,now=NOW)
    assert accepted['schema']=='metaclaw.hfss-late-license-acceptance/2'
    assert accepted['encoding']==late.data_protocol.ENCODING
    assert not accepted['native_launched'] and not accepted['training_admitted']


def test_original_exchange_inspection_cannot_authorize_or_wait(exchange):
    ready, approval, gate = copy.deepcopy(exchange)
    ready.pop('encoding');approval.pop('encoding');gate.pop('encoding')
    ready['schema']='metaclaw.hfss-preflight-ready/1'
    approval['schema']='metaclaw.hfss-post-preflight-approval/1'
    ready['protocol']=approval['protocol']='metaclaw.hfss-late-license-admission/1'
    gate['schema']='metaclaw.hfss_v242_powershell_license_gate/1.0'
    def original(value):
        return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    approval['request_sha256']=original(ready);approval['license_sha256']=original(gate)
    before=copy.deepcopy((ready,approval,gate))
    checked=late.inspect_original_exchange(ready,approval,gate)
    assert checked['original_bindings_verified']
    assert not checked['current_authorization_granted'] and not checked['current_license_checked']
    assert (ready,approval,gate)==before
    with pytest.raises(ValueError,match='Exact preflight-ready'):
        late.make_approval(ready,gate,expected=ready,assert_worker=worker,assert_controller=controller,now=NOW)
    def forbidden(*args):
        pytest.fail('original exchange reached active wait/claim callback')
    with pytest.raises(ValueError,match='Current ready protocol'):
        late.wait_for_approval(ready,read_response=forbidden,assert_worker=forbidden,assert_controller=forbidden,
                              claim_launch=forbidden,stopped=forbidden)
    approval['nonce']='f'*64
    with pytest.raises(ValueError,match='binding differs'):
        late.inspect_original_exchange(ready,approval,gate)
