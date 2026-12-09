"""RFIC control protocol, generated RTL and explicit process evidence adapters."""
from .register_spec import register_map, control_interface_spec
from .protocol import encode_request, decode_response, phase_word_request
from .target import SimulatedTarget
from .host import PhaseArrayHost

__all__ = ['register_map', 'control_interface_spec', 'encode_request', 'decode_response',
           'phase_word_request', 'SimulatedTarget', 'PhaseArrayHost']
