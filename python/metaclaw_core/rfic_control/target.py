"""Transaction-level simulation, not a physical chip or timing qualification."""
from .register_spec import (REGISTERS, ADDRESS, REGISTER_BY_ADDRESS, OPCODES,
                            STATUS_CODES, STATUS_BITS, FAULT_BITS, FAULT_MASK,
                            SEQUENCER_FIXTURE, crc8)
from .protocol import frame


class SimulatedTarget:
    simulated = True

    def __init__(self, *, mute_ticks=None, break_ticks=None, settle_ticks=None):
        self.intervals = tuple(SEQUENCER_FIXTURE[k] if value is None else value
                               for k, value in [('mute_ticks', mute_ticks),
                                                ('break_ticks', break_ticks),
                                                ('settle_ticks', settle_ticks)])
        if any(type(n) is not int or n < 1 for n in self.intervals):
            raise ValueError('Simulation intervals must be positive integer ticks')
        self.fault_input = self.hw_mute = False
        self.reset()

    def reset(self):
        self.registers = {r['address']: r['reset_value'] for r in REGISTERS}
        self.pending_response = frame(STATUS_CODES['OK'], 0, 0)
        self.state, self.elapsed, self.pending_commit = 'IDLE_MUTED', 0, None
        self.phase_sel = 0
        self.phase_sel_n = 0xFFFF
        if self.fault_input:
            self.set_fault_input(True)

    @property
    def busy(self):
        return self.pending_commit is not None

    @property
    def rf_active(self):
        return bool(self.state == 'ACTIVE' and not self.hw_mute and not self.fault_input
                    and self.registers[ADDRESS['CONTROL_ACTIVE']] & 1)

    def set_hw_mute(self, asserted):
        if type(asserted) is not bool:
            raise ValueError('Mute input must be boolean')
        self.hw_mute = asserted

    def set_fault_input(self, asserted):
        if type(asserted) is not bool:
            raise ValueError('Fault input must be boolean')
        self.fault_input = asserted
        if asserted:
            flags = self.registers[ADDRESS['FAULT_FLAGS']] | (1 << FAULT_BITS['EXTERNAL_FAULT'])
            if self.busy:
                flags |= 1 << FAULT_BITS['COMMIT_ABORTED']
            self.registers[ADDRESS['FAULT_FLAGS']] = flags
            self.pending_commit = None
            self.state = 'FAULT'
            self.phase_sel = self.phase_sel_n = 0

    def tick(self, count=1):
        if type(count) is not int or count < 0:
            raise ValueError('Tick count must be a nonnegative integer')
        mute, dead, settle = self.intervals
        for _ in range(count):
            if not self.busy:
                continue
            self.elapsed += 1
            if self.elapsed == mute:
                self.phase_sel = self.phase_sel_n = 0
            if self.elapsed == mute + dead:
                self.phase_sel = self.pending_commit[0]
                self.phase_sel_n = self.phase_sel ^ 0xFFFF
                self.state = 'SETTLING'
            if self.elapsed >= mute + dead + settle:
                phase, control = self.pending_commit
                self.registers[ADDRESS['PHASE_ACTIVE']] = phase
                self.registers[ADDRESS['CONTROL_ACTIVE']] = control
                seq = ADDRESS['COMMIT_SEQUENCE']
                self.registers[seq] = (self.registers[seq] + 1) & 0xFFFF
                self.pending_commit = None
                self.state = 'ACTIVE' if control & 1 else 'IDLE_MUTED'

    def _read(self, address):
        if address == ADDRESS['STATUS']:
            r = self.registers
            dirty = (r[ADDRESS['PHASE_SHADOW']] != r[ADDRESS['PHASE_ACTIVE']]
                     or r[ADDRESS['CONTROL_SHADOW']] != r[ADDRESS['CONTROL_ACTIVE']])
            values = {'BUSY': self.busy, 'RF_ACTIVE': self.rf_active,
                      'FAULT_PRESENT': bool(r[ADDRESS['FAULT_FLAGS']]), 'SHADOW_DIRTY': dirty}
            return sum(int(v) << STATUS_BITS[k] for k, v in values.items())
        return self.registers[address]

    def transfer(self, payload):
        """Return previous completed response; time advances only through tick()."""
        previous = self.pending_response
        code, address, data = self._process(payload)
        self.pending_response = frame(STATUS_CODES[code], address, data)
        return previous

    def _process(self, payload):
        if not isinstance(payload, bytes) or len(payload) != 5:
            return 'BAD_LENGTH', 0, 0
        if crc8(payload[:-1]) != payload[-1]:
            return 'BAD_CRC', 0, 0
        op, address, high, low, _ = payload
        data = high * 256 + low
        if op not in OPCODES.values():
            return 'BAD_OPCODE', address, 0
        if self.busy and op not in (OPCODES['NOP'], OPCODES['READ']):
            return 'BUSY', address, 0
        if op in (OPCODES['NOP'], OPCODES['COMMIT'], OPCODES['CLEAR_FAULTS']):
            if address != 0:
                return 'BAD_ADDRESS', address, 0
            mask = FAULT_MASK if op == OPCODES['CLEAR_FAULTS'] else 0
            if data & ~mask:
                return 'RESERVED_BITS', address, 0
        if op == OPCODES['NOP']:
            return 'OK', 0, 0
        if op == OPCODES['READ']:
            if data:
                return 'RESERVED_BITS', address, 0
            if address not in REGISTER_BY_ADDRESS:
                return 'BAD_ADDRESS', address, 0
            return 'OK', address, self._read(address)
        if op == OPCODES['WRITE']:
            register = REGISTER_BY_ADDRESS.get(address)
            if register is None or register['access'] != 'rw':
                return 'BAD_ADDRESS', address, 0
            if data & ~register['writable_mask']:
                return 'RESERVED_BITS', address, 0
            self.registers[address] = data
            return 'OK', address, data
        if op == OPCODES['CLEAR_FAULTS']:
            flags = self.registers[ADDRESS['FAULT_FLAGS']] & ~data
            if self.fault_input:
                flags |= 1 << FAULT_BITS['EXTERNAL_FAULT']
            self.registers[ADDRESS['FAULT_FLAGS']] = flags
            if not flags and self.state == 'FAULT':
                self.state = 'IDLE_MUTED'
            return 'OK', 0, flags
        if self.fault_input or self.registers[ADDRESS['FAULT_FLAGS']]:
            return 'SEQUENCE_FAILURE', 0, self.registers[ADDRESS['COMMIT_SEQUENCE']]
        self.pending_commit = (self.registers[ADDRESS['PHASE_SHADOW']],
                               self.registers[ADDRESS['CONTROL_SHADOW']])
        self.state, self.elapsed = 'APPLYING', 0
        return 'OK', 0, self.registers[ADDRESS['COMMIT_SEQUENCE']]
