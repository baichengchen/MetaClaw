"""40-bit protocol codec; all constants come from register_spec."""
from .register_spec import (FRAME_BYTES, OPCODES, STATUS_NAMES, ADDRESS, crc8)


def frame(code, address, data):
    for value, maximum in ((code, 255), (address, 255), (data, 65535)):
        if type(value) is not int or not 0 <= value <= maximum:
            raise ValueError('Frame fields must be bounded unsigned integers')
    body = bytes((code, address, data >> 8, data & 255))
    return body + bytes((crc8(body),))


def encode_request(opcode, address=0, data=0):
    return frame(OPCODES[opcode] if isinstance(opcode, str) else opcode, address, data)


def decode_response(payload):
    if not isinstance(payload, bytes) or len(payload) != FRAME_BYTES:
        raise ValueError('Response must contain exactly five bytes')
    if crc8(payload[:-1]) != payload[-1]:
        raise ValueError('Response CRC mismatch')
    status, address, high, low, _ = payload
    if status not in STATUS_NAMES:
        raise ValueError('Unknown response status')
    return {'status': status, 'status_name': STATUS_NAMES[status],
            'address': address, 'data': high * 256 + low}


def phase_word_request(word):
    return encode_request('WRITE', ADDRESS['PHASE_SHADOW'], word)
