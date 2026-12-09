"""Injected-transport host with readback-confirmed commits and no unsafe retries."""
from copy import deepcopy
import threading
from .register_spec import ADDRESS, STATUS_BITS
from .protocol import encode_request, decode_response


class PhaseArrayHost:
    def __init__(self, transport, *, max_polls=128, progress=None):
        if type(max_polls) is not int or max_polls < 1:
            raise ValueError('max_polls must be positive')
        self.transport, self.max_polls = transport, max_polls
        self.progress = progress or (lambda: None)
        self.last_confirmed = None
        self.trace, self.requests = [], {}
        self.lock = threading.Lock()

    def _exchange(self, operation, address=0, data=0):
        request = encode_request(operation, address, data)
        prior = self.transport.transfer(request)
        response = self.transport.transfer(encode_request('NOP'))
        self.trace.append({'request_hex': request.hex(' '), 'prior_hex': prior.hex(' '),
                           'response_hex': response.hex(' ')})
        decoded = decode_response(response)
        if decoded['status'] != 0 or decoded['address'] != address:
            raise RuntimeError(f'{operation} failed: {decoded["status_name"]}, address {decoded["address"]}')
        return decoded['data']

    def _readback(self):
        before = self._exchange('READ', ADDRESS['COMMIT_SEQUENCE'])
        phase = self._exchange('READ', ADDRESS['PHASE_ACTIVE'])
        control = self._exchange('READ', ADDRESS['CONTROL_ACTIVE'])
        status = self._exchange('READ', ADDRESS['STATUS'])
        after = self._exchange('READ', ADDRESS['COMMIT_SEQUENCE'])
        if before != after or status & (1 << STATUS_BITS['BUSY']):
            raise RuntimeError('Readback crossed an incomplete commit')
        return {'phase_word': phase, 'rf_enable': bool(control & 1),
                'rf_active': bool(status & (1 << STATUS_BITS['RF_ACTIVE'])),
                'fault_present': bool(status & (1 << STATUS_BITS['FAULT_PRESENT'])),
                'sequence': after, 'simulated': bool(getattr(self.transport, 'simulated', False))}

    def readback(self):
        with self.lock:
            result = self._readback()
            self.last_confirmed = deepcopy(result)
            return result

    def clear_faults(self, mask):
        with self.lock:
            return self._exchange('CLEAR_FAULTS', 0, mask)

    def apply(self, word, *, rf_enable=None, request_id):
        # Validate before touching the transport.
        encode_request('WRITE', ADDRESS['PHASE_SHADOW'], word)
        if rf_enable is not None and type(rf_enable) is not bool:
            raise ValueError('rf_enable must be boolean or absent')
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 128:
            raise ValueError('request_id required')
        with self.lock:
            inputs = {'word': word, 'rf_enable': rf_enable}
            if request_id in self.requests:
                previous = self.requests[request_id]
                if previous['inputs'] != inputs:
                    raise ValueError('request_id reused for different inputs')
                return deepcopy(previous['result'])
            result = {'state': 'updating', 'requested': inputs, 'written': None,
                      'confirmed': deepcopy(self.last_confirmed), 'request_id': request_id}
            # Even a disconnected attempt is retained. A retry never resends COMMIT.
            self.requests[request_id] = {'inputs': inputs, 'result': result}
            try:
                initial = self._readback()
                accepted = self._exchange('WRITE', ADDRESS['PHASE_SHADOW'], word)
                if accepted != word:
                    raise RuntimeError('Phase shadow write readback differs')
                result['written'] = accepted
                control = initial['rf_enable'] if rf_enable is None else rf_enable
                if self._exchange('WRITE', ADDRESS['CONTROL_SHADOW'], int(control)) != int(control):
                    raise RuntimeError('Control shadow write readback differs')
                if self._exchange('COMMIT') != initial['sequence']:
                    raise RuntimeError('Commit acceptance sequence differs')
                for _ in range(self.max_polls):
                    self.progress()
                    status = self._exchange('READ', ADDRESS['STATUS'])
                    if not status & (1 << STATUS_BITS['BUSY']):
                        confirmed = self._readback()
                        if (confirmed['phase_word'] != word or confirmed['rf_enable'] != control
                            or confirmed['sequence'] != (initial['sequence'] + 1) & 0xFFFF
                            or confirmed['fault_present']):
                            raise RuntimeError('Completed state did not confirm the requested commit')
                        self.last_confirmed = deepcopy(confirmed)
                        result.update(state='applied', confirmed=confirmed)
                        break
                else:
                    raise TimeoutError('Commit completion timed out; readback is required')
            except (OSError, RuntimeError, ValueError, TimeoutError) as error:
                result.update(state='unknown', error=str(error))
            return deepcopy(result)
