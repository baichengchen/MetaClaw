from copy import deepcopy
import pytest
from metaclaw_core.rfic_control import (SimulatedTarget, PhaseArrayHost, encode_request,
                                        decode_response, phase_word_request)
from metaclaw_core.rfic_control.register_spec import ADDRESS, STATUS_BITS


def exchange(target, operation, address=0, data=0):
    target.transfer(encode_request(operation, address, data))
    return decode_response(target.transfer(encode_request('NOP')))


@pytest.mark.parametrize('op,address,data,expected', [
    ('WRITE', 0x10, 1, '02 10 00 01 89'), ('WRITE', 0x10, 0x8000, '02 10 80 00 38'),
    ('WRITE', 0x12, 1, '02 12 00 01 5f'), ('COMMIT', 0, 0, '03 00 00 00 3a'),
    ('READ', 0x11, 0, '01 11 00 00 df'), ('NOP', 0, 0, '00 00 00 00 00')])
def test_independent_spec_vectors(op, address, data, expected):
    assert encode_request(op, address, data) == bytes.fromhex(expected)


def test_previous_response_and_shadow_no_output_change():
    t = SimulatedTarget()
    assert decode_response(t.transfer(phase_word_request(0x8001)))['address'] == 0
    reply = decode_response(t.transfer(encode_request('READ', 0x11)))
    assert reply['data'] == 0x8001 and reply['address'] == 0x10
    assert decode_response(t.transfer(encode_request('NOP')))['data'] == 0
    assert t.phase_sel == 0 and not t.rf_active


@pytest.mark.parametrize('bad,code', [
    (b'\0' * 4, 'BAD_LENGTH'), (b'\0' * 6, 'BAD_LENGTH'),
    (b'\0\0\0\0\1', 'BAD_CRC'), (encode_request(255), 'BAD_OPCODE'),
    (encode_request('READ', 0xFF), 'BAD_ADDRESS'),
    (encode_request('WRITE', 0x12, 2), 'RESERVED_BITS'),
    (encode_request('COMMIT', 0, 1), 'RESERVED_BITS')])
def test_malformed_frames_cannot_change_registers(bad, code):
    t = SimulatedTarget()
    before = deepcopy(t.registers)
    t.transfer(bad)
    assert decode_response(t.transfer(encode_request('NOP')))['status_name'] == code
    assert t.registers == before


def test_atomic_sequencer_mutes_breaks_settles_and_wraps():
    t = SimulatedTarget(mute_ticks=2, break_ticks=2, settle_ticks=3)
    t.registers[0x14] = 65535
    exchange(t, 'WRITE', 0x10, 0x8001)
    exchange(t, 'WRITE', 0x12, 1)
    assert exchange(t, 'COMMIT')['data'] == 65535
    assert exchange(t, 'WRITE', 0x10, 123)['status_name'] == 'BUSY'
    t.tick(2)
    assert t.phase_sel == t.phase_sel_n == 0 and not t.rf_active
    t.tick(2)
    assert t.phase_sel == 0x8001 and t.phase_sel_n == 0x7FFE
    assert t.registers[0x11] == 0 and not t.rf_active
    t.tick(3)
    assert t.registers[0x11] == 0x8001 and t.registers[0x14] == 0 and t.rf_active
    t.set_hw_mute(True)
    assert not t.rf_active
    t.set_hw_mute(False)
    assert t.rf_active
    t.reset()
    assert t.registers[0x11] == 0 and not t.rf_active


def test_fault_during_commit_aborts_without_sequence_completion():
    t = SimulatedTarget()
    exchange(t, 'WRITE', 0x10, 1)
    exchange(t, 'COMMIT')
    t.set_fault_input(True)
    t.tick(100)
    assert not t.busy and not t.rf_active and t.registers[0x14] == 0
    assert exchange(t, 'CLEAR_FAULTS', 0, 3)['data'] == 1
    assert exchange(t, 'COMMIT')['status_name'] == 'SEQUENCE_FAILURE'
    t.set_fault_input(False)
    assert exchange(t, 'CLEAR_FAULTS', 0, 3)['data'] == 0


def test_host_confirmed_commit_idempotence_and_channel_order():
    t = SimulatedTarget()
    host = PhaseArrayHost(t, progress=t.tick)
    for i in range(16):
        result = host.apply(1 << i, rf_enable=True, request_id=f'ch-{i}')
        assert result['state'] == 'applied'
        assert result['confirmed']['phase_word'] == 1 << i
        assert result['confirmed']['sequence'] == i + 1
        assert host.apply(1 << i, rf_enable=True, request_id=f'ch-{i}') == result
    with pytest.raises(ValueError):
        host.apply(0, request_id='ch-0')


def test_disconnect_after_commit_retains_last_confirmed_and_does_not_retry():
    t = SimulatedTarget()
    host = PhaseArrayHost(t, progress=t.tick)
    assert host.apply(1, request_id='first')['state'] == 'applied'
    class Disconnect:
        def transfer(self, frame):
            response = t.transfer(frame)
            if frame[0] == 3:
                raise OSError('link lost after transmission')
            return response
    host.transport = Disconnect()
    result = host.apply(0x8000, request_id='second')
    assert result['state'] == 'unknown' and result['confirmed']['phase_word'] == 1
    t.tick(100)
    assert t.registers[0x11] == 0x8000
    assert host.apply(0x8000, request_id='second') == result
    host.transport = t
    assert host.readback()['phase_word'] == 0x8000
    assert t.registers[0x14] == 2


def test_timeout_is_unknown_until_readback():
    t = SimulatedTarget()
    host = PhaseArrayHost(t, max_polls=2)
    result = host.apply(7, request_id='timeout')
    assert result['state'] == 'unknown' and result['confirmed'] is None
    t.tick(100)
    assert host.readback()['phase_word'] == 7
