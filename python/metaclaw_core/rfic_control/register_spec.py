"""Single register and protocol authority for the 4 x 4 phase-control interface.

Protocol version 1 of Command 09 sections 8 and 9. The frame codec, the
simulated target, the host driver, the generated RTL and the published
records all read this module; none of them restates a constant.

The CRC-8 below is the functional integrity field of the 40-bit SPI frame.
It is a wire-protocol element, not a content digest of any file or artifact.

Project-assigned items that Command 09 leaves open are marked
``project_assigned``: the DEVICE_ID value, the two sticky fault flags and the
address/data reported with a rejected frame. They describe this proposed
controller, not an existing commercial device.
"""
from __future__ import annotations
from copy import deepcopy

from metaclaw_core.rfdesign import conventions
from metaclaw_core.rfdesign.records import ARCHITECTURES, RfDesignError, identifier

PROTOCOL_VERSION = 1
REGISTER_MAP_SCHEMA = 'metahz.rfic-control-register-map/1'
INTERFACE_SCHEMA = 'metahz.rfic-control-interface-spec/1'

FRAME_BITS = 40
FRAME_BYTES = 5
CRC_POLYNOMIAL = 0x07
CRC_INITIAL = 0x00
CRC_COVERED_BYTES = 4
PHASE_BITS = conventions.CHANNEL_COUNT

OPCODES = {'NOP': 0x00, 'READ': 0x01, 'WRITE': 0x02, 'COMMIT': 0x03, 'CLEAR_FAULTS': 0x04}
OPCODES_ALLOWED_WHILE_BUSY = ('NOP', 'READ')
STATUS_CODES = {'OK': 0, 'BAD_CRC': 1, 'BAD_LENGTH': 2, 'BAD_OPCODE': 3, 'BAD_ADDRESS': 4,
                'BUSY': 5, 'RESERVED_BITS': 6, 'SEQUENCE_FAILURE': 7}
STATUS_NAMES = {value: name for name, value in STATUS_CODES.items()}
OPCODE_NAMES = {value: name for name, value in OPCODES.items()}

STATUS_BITS = {'BUSY': 0, 'RF_ACTIVE': 1, 'FAULT_PRESENT': 2, 'SHADOW_DIRTY': 3}
CONTROL_BITS = {'RF_ENABLE': 0}
# project_assigned: the command requires documented sticky flags and names none.
FAULT_BITS = {'EXTERNAL_FAULT': 0, 'COMMIT_ABORTED': 1}
FAULT_MASK = sum(1 << bit for bit in FAULT_BITS.values())
# The only flag tied to a physical input; CLEAR_FAULTS cannot clear it while that input is asserted.
PHYSICAL_FAULT_FLAG = 'EXTERNAL_FAULT'

DEVICE_ID_VALUE = 0x4D16  # project_assigned
SEQUENCER_STATES = ('RESET', 'IDLE_MUTED', 'APPLYING', 'SETTLING', 'ACTIVE', 'FAULT')
BUSY_STATES = ('APPLYING', 'SETTLING')

# name, address, access, writable mask, reset value, description
_REGISTERS = (
    ('DEVICE_ID', 0x00, 'ro', 0x0000, DEVICE_ID_VALUE, 'Project-assigned identifier of this controller'),
    ('PROTOCOL_VERSION', 0x01, 'ro', 0x0000, PROTOCOL_VERSION, 'Protocol version'),
    ('STATUS', 0x02, 'ro', 0x0000, 0x0000, 'BUSY, RF_ACTIVE, FAULT_PRESENT, SHADOW_DIRTY'),
    ('PHASE_SHADOW', 0x10, 'rw', 0xFFFF, 0x0000, 'Pending phase word; bit i belongs to ch_i'),
    ('PHASE_ACTIVE', 0x11, 'ro', 0x0000, 0x0000, 'Phase word driving the phase cells'),
    ('CONTROL_SHADOW', 0x12, 'rw', 0x0001, 0x0000, 'Pending control; RF_ENABLE in bit 0, others reserved zero'),
    ('CONTROL_ACTIVE', 0x13, 'ro', 0x0000, 0x0000, 'Committed control word'),
    ('COMMIT_SEQUENCE', 0x14, 'ro', 0x0000, 0x0000, 'Completed commits modulo 65536'),
    ('FAULT_FLAGS', 0x15, 'ro', 0x0000, 0x0000, 'Sticky fault flags; cleared only through CLEAR_FAULTS'),
)
REGISTERS = tuple({'name': name, 'address': address, 'access': access, 'writable_mask': mask,
                   'reset_value': reset, 'description': text}
                  for name, address, access, mask, reset, text in _REGISTERS)
ADDRESS = {row['name']: row['address'] for row in REGISTERS}
REGISTER_BY_ADDRESS = {row['address']: row for row in REGISTERS}

# Digital verification fixture of Command 09 section 9; not a PDK or static-timing result.
TIMING_FIXTURE = {
    'label': 'provisional_digital_verification_fixture_not_pdk_limits',
    'control_clock_hz': 40e6,
    'spi_clock_max_hz': 2e6,
    # Envelope of the oversampling design in control-clock periods (derived in rtl.py).
    'sclk_high_min_ctrl_periods': 5,
    'sclk_low_min_ctrl_periods': 5,
    'cs_setup_min_ctrl_periods': 5,
    'cs_hold_min_ctrl_periods': 5,
    'cs_high_gap_min_ctrl_periods': 6,
    'mosi_setup_min_ctrl_periods': 1,
    'mosi_hold_min_ctrl_periods': 3,
    'static_timing_analysis': 'not_run',
}
# Simulation parameters of the commit sequencer, in control-clock cycles. Unqualified:
# the real intervals come from the characterized switch and PA response.
SEQUENCER_FIXTURE = {
    'label': 'unqualified_simulation_parameter',
    'mute_ticks': 8, 'break_ticks': 2, 'settle_ticks': 16,
}

PINS = (
    {'name': 'CTRL_CLK', 'direction': 'input', 'role': 'external low-frequency control clock', 'pad': True},
    {'name': 'RESET_N', 'direction': 'input', 'role': 'asynchronous assert, synchronous release', 'pad': True},
    {'name': 'CS_N', 'direction': 'input', 'role': 'SPI frame select, active low', 'pad': True},
    {'name': 'SCLK', 'direction': 'input', 'role': 'SPI clock, mode 0', 'pad': True},
    {'name': 'MOSI', 'direction': 'input', 'role': 'SPI data in, MSB first', 'pad': True},
    {'name': 'MISO', 'direction': 'output', 'role': 'SPI data out, driven only while CS_N is low', 'pad': True},
    {'name': 'HW_MUTE', 'direction': 'input', 'pad': True, 'optional': True,
     'role': 'hardware mute; overrides software RF enable while high'},
    {'name': 'FAULT_IN', 'direction': 'input', 'pad': False,
     'role': 'on-die physical fault monitor input; its source circuit is unresolved'},
)

REGISTER_SPEC = {
    'protocol_version': PROTOCOL_VERSION,
    'transport': 'spi_mode_0', 'bit_order': 'msb_first',
    'frame': {'bits': FRAME_BITS,
              'request_fields': [['opcode', 8], ['address', 8], ['data', 16], ['crc', 8]],
              'response_fields': [['status', 8], ['address', 8], ['data', 16], ['crc', 8]],
              'data_byte_order': 'high_byte_first',
              'crc': {'kind': 'wire_protocol_crc8', 'polynomial': CRC_POLYNOMIAL, 'initial': CRC_INITIAL,
                      'reflect_in': False, 'reflect_out': False, 'final_xor': 0x00,
                      'covers': 'first four transmitted bytes'},
              'response_pipeline': 'MISO carries the response of the previous completed transaction'},
    'opcodes': OPCODES, 'status_codes': STATUS_CODES, 'registers': list(REGISTERS),
    'status_bits': STATUS_BITS, 'control_bits': CONTROL_BITS, 'fault_bits': FAULT_BITS,
    'phase_word_encoding': 'sum_bit_i_shift_i',
    'reset': {'phase_word': 0, 'rf_enabled': False, 'response': 'OK, address 0, data 0'},
}

BLOCKERS = (
    {'code': 'DIGITAL_PHYSICAL_IMPLEMENTATION_UNQUALIFIED',
     'explanation': 'SG13G2 mapping and development placement pilot exist; routed control is not bound to this design revision',
     'repair_action': 'Bind mapped geometry to this revision, route power/signals/clock and evaluate actual timing',
     'affected_scope': 'controller area, power, timing and same-die physical instance', 'owner': 'command_02'},
    {'code': 'LEVEL_SHIFTER_CELL_MISSING',
     'explanation': 'The logic-level SEL/SEL_N outputs are not the RF switch gate voltages of the phase cell',
     'repair_action': 'Select or design and characterize level-shifter cells from allowed devices',
     'affected_scope': 'physical switch driving, break-before-make timing', 'owner': 'command_07'},
    {'code': 'IO_PAD_CELL_MISSING',
     'explanation': 'No pad or ESD cell is bound for CTRL_CLK, RESET_N, CS_N, SCLK, MOSI, MISO and HW_MUTE',
     'repair_action': 'Bind process I/O and ESD cells or record wafer-probe-only access',
     'affected_scope': 'pin manifest, MISO tri-state pad, ESD ownership', 'owner': 'command_02'},
    {'code': 'SWITCH_TIMING_UNCHARACTERIZED',
     'explanation': 'Mute, break and settle intervals are unqualified simulation parameters',
     'repair_action': 'Derive the intervals from the characterized switch and PA transient response',
     'affected_scope': 'commit sequencer intervals', 'owner': 'command_07'},
    {'code': 'FAULT_SOURCE_UNRESOLVED',
     'explanation': 'FAULT_IN has no designed on-die monitor driving it',
     'repair_action': 'Define the supply/thermal monitor or tie the input inactive and record that decision',
     'affected_scope': 'EXTERNAL_FAULT flag', 'owner': 'command_09'},
)


def crc8(data):
    """Table-free CRC-8 (poly 0x07, init 0, no reflection, no final XOR) of a byte sequence."""
    crc = CRC_INITIAL
    for byte in bytes(data):
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ CRC_POLYNOMIAL) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def register_by_name(name):
    for row in REGISTERS:
        if row['name'] == name:
            return row
    raise RfDesignError('UNKNOWN_REFERENCE', 'unknown register ' + repr(name), 'register')


def _binding(design_revision_id, architecture):
    identifier(design_revision_id, 'design_revision_id')
    if architecture not in ARCHITECTURES:
        raise RfDesignError('ARCHITECTURE_MISMATCH', 'architecture must be one of ' + ', '.join(ARCHITECTURES),
                            'architecture')
    return {'design_revision_id': design_revision_id, 'architecture': architecture,
            'active_die_count': 1, 'hash_binding': 'not_computed'}


def channel_bit_map():
    """Row-major channel map: register bit i, ch_i, row and column, and the phase-cell control nets."""
    rows = []
    for index, channel in enumerate(conventions.CHANNEL_IDS):
        row, column = conventions.row_column(index)
        rows.append({'channel_id': channel, 'index': index, 'row': row, 'column': column,
                     'register_bit': index, 'driver_outputs': {'SEL': f'phase_sel[{index}]',
                                                               'SEL_N': f'phase_sel_n[{index}]'},
                     'phase_cell_terminal': f'{channel}.phase.ctrl'})
    return rows


def register_map(design_revision_id, architecture):
    return dict(_binding(design_revision_id, architecture), schema=REGISTER_MAP_SCHEMA,
                protocol_version=PROTOCOL_VERSION, registers=[dict(row) for row in REGISTERS],
                status_bits=dict(STATUS_BITS), control_bits=dict(CONTROL_BITS), fault_bits=dict(FAULT_BITS),
                channel_bits=channel_bit_map(),
                bit_meaning={'0': 'nominal reference phase', '1': 'nominal +pi relative phase',
                             'note': 'a phase state, not an element on/off control'},
                project_assigned=['DEVICE_ID value', 'FAULT_FLAGS bit names',
                                  'address 0 and data 0 in BAD_CRC/BAD_LENGTH responses'])


def control_interface_spec(design_revision_id, architecture):
    """ControlInterfaceSpec of Command 09 section 2, bound to one design revision."""
    return dict(
        _binding(design_revision_id, architecture), schema=INTERFACE_SCHEMA,
        control={'phase_bits': PHASE_BITS, 'transport': 'spi_mode_0', 'frame_bits': FRAME_BITS,
                 'bit_order': 'msb_first', 'phase_word_encoding': 'sum_bit_i_shift_i',
                 'update': 'shadow_then_atomic_commit', 'reset_phase_word': 0, 'reset_rf_enabled': False,
                 'control_clock_source': 'external_ctrl_clk_for_first_implementation'},
        protocol=deepcopy(REGISTER_SPEC), pins=[dict(pin) for pin in PINS],
        pin_count={'pads_required': sum(1 for pin in PINS if pin['pad'] and not pin.get('optional')),
                   'pads_optional': sum(1 for pin in PINS if pin.get('optional')),
                   'note': 'sixteen phase bits are loaded serially; they add no pads'},
        timing=dict(TIMING_FIXTURE), sequencer=dict(SEQUENCER_FIXTURE, states=list(SEQUENCER_STATES)),
        commit_rules=['A register write alone never changes the RF state',
                      'One COMMIT updates all sixteen phase bits on one control-clock edge',
                      'COMMIT acceptance is not completion; completion is BUSY clear and a sequence increment',
                      'The host keeps at most one outstanding commit',
                      'While BUSY only NOP and READ are served; other opcodes return BUSY and change nothing'],
        driver_interface={
            'outputs': ['phase_sel[15:0]', 'phase_sel_n[15:0]', 'rf_enable'],
            'truth_table': {'bit_0': {'SEL': 0, 'SEL_N': 1, 'selected_branch': 'reference'},
                            'bit_1': {'SEL': 1, 'SEL_N': 0, 'selected_branch': 'delay'},
                            'break_interval': {'SEL': 0, 'SEL_N': 0}},
            'levels': 'logic levels of the control domain; gate voltages require level shifters',
            'static_retention': 'outputs are registered and hold without a running CTRL_CLK'},
        same_die_instance={'component_id': 'ctrl_main', 'body_id': 'die', 'realization': 'future_device_insertion',
                           'area_m2': None, 'power_w': None,
                           'reason': 'no physical implementation evidence is bound to this design revision; pilot area is not this design area'},
        evidence={'domain': 'analytical', 'physical_qualified': False,
                  'scope': 'protocol and register behaviour of a behavioural model and generated RTL text'},
        blockers=[dict(row) for row in BLOCKERS])
