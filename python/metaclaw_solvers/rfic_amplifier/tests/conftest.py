"""Deterministic in-process ngspice stand-in for T1 tests; never physical evidence.

The fake parses the real compiled deck, solves the fixture by nodal analysis
around a small-signal device model, and writes ngspice ASCII raw files. The
real native wrapper, ledger, parser, metrics, journal and controller run
unchanged; only process creation is replaced. Nothing here launches ngspice.
"""
from __future__ import annotations

import math
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from metaclaw_solvers.rfic_amplifier import circuit_t1, native_boundary

VT = 0.02585
IS = 1.3e-17
BETA = 450.0
VA = 50.0
FAKE_VERSION = 'ngspice-47 : fake in-process test harness'
LOGS = {
    'ok': 'Circuit: fake\nNote: fake analysis completed\n',
    'nonconvergence': ('Warning: Dynamic gmin stepping failed\nWarning: source stepping failed\n'
                       'doAnalyses: iteration limit reached\nop simulation(s) aborted\n'),
    'mixed': 'Warning: Dynamic gmin stepping failed\nUnknown model type npn13g2 - ignored\n',
    'doanalyses_only': 'doAnalyses: some analysis problem\n',
    'fatal_log': 'Error: unknown subckt: xq collector base emitter substrate npn13g2\n',
}


def _write_raw(path, vectors, *, complex_values):
    lines = ['Title: fake', 'Date: fake', 'Plotname: fake', f'Flags: {"complex" if complex_values else "real"}',
             f'No. Variables: {len(vectors)}', 'No. Points: 1', 'Variables:']
    lines += [f'\t{index}\t{name}\tvoltage' for index, name in enumerate(vectors)]
    lines.append('Values:')
    for index, value in enumerate(vectors.values()):
        text = f'{complex(value).real!r},{complex(value).imag!r}' if complex_values else repr(float(value))
        lines.append((' 0\t' if index == 0 else '\t') + text)
    Path(path).write_text('\n'.join(lines) + '\n', encoding='ascii')


def _currents(vbe, vce):
    ic = IS * math.exp(vbe / VT) * (1 + vce / VA)
    return ic, ic / BETA


def _device_y(ic, ib, frequency):
    """Indefinite admittance (c, b, e, bn): passive stamps plus a delayed VCCS."""
    w = 2 * math.pi * frequency
    gm, gpi = ic / VT, ib / VT
    y = np.zeros((4, 4), complex)

    def stamp(a, b, value):
        y[a, a] += value; y[b, b] += value; y[a, b] -= value; y[b, a] -= value
    stamp(1, 2, gpi + 1j * w * (gm * 0.8e-12 + 30e-15))
    stamp(1, 0, 1j * w * 8e-15)
    stamp(0, 2, ic / VA)
    stamp(0, 3, 1j * w * 12e-15)
    stamp(2, 3, 1e-3)
    g = gm * np.exp(-1j * w * 0.3e-12)
    y[0, 1] += g; y[0, 2] -= g; y[2, 1] -= g; y[2, 2] += g
    return y


class FakeNgspice:
    def __init__(self, tmp_path):
        self.executable = Path(tmp_path) / 'fake-ngspice.exe'
        self.executable.write_bytes(b'not an executable')
        self.calls, self.modes, self.hooks = [], {}, []
        self.thermal_resistance = 1300.0
        self.default_mode = 'ok'
        # Optional physical-landscape shaping: (elements, supplies, frequency, S) -> S.
        # Raws are then re-synthesized from the modified S, so every consumer stays
        # consistent (not used where an independent composition must match).
        self.s_modifier = None

    def mode_for(self, index, run_dir):
        for key, mode in self.modes.items():
            if key == index or (isinstance(key, str) and key in str(run_dir)):
                return mode
        return self.default_mode

    def popen(self, args, cwd, env, stdout, stderr, creationflags=0):
        run_dir = Path(cwd)
        index = len(self.calls)
        self.calls.append(run_dir)
        for hook in self.hooks:
            hook(index, run_dir)
        mode = self.mode_for(index, run_dir)
        deck = (run_dir / 'circuit.cir').read_text(encoding='ascii')
        if mode == 'hang':
            (run_dir / 'native.log').write_text('Circuit: fake\n', encoding='ascii')
            return FakeProcess(None)
        if mode == 'crash':
            raise SimulatedCrash('process creation crashed')
        if mode != 'ok':
            (run_dir / 'native.log').write_text(LOGS.get(mode, 'Error: fake failure\n'), encoding='ascii')
            return FakeProcess(1 if mode in ('exit_nonzero', 'fatal_log') else 0)
        self.simulate(deck, run_dir)
        (run_dir / 'native.log').write_text(LOGS['ok'], encoding='ascii')
        return FakeProcess(0)

    def simulate(self, deck, run_dir):
        elements, supplies, terminal, analyses = {}, {}, {}, []
        pending_frequency = None
        for line in deck.splitlines():
            parts = line.split()
            if not parts:
                continue
            name = parts[0]
            if name in ('VCC_SOURCE', 'VBIAS_SOURCE'):
                supplies[name[:-7]] = float(parts[3])
            elif re.fullmatch(r'VT[0-3]', name) and 'DC' in parts:
                terminal[int(name[2])] = float(parts[4])
            elif name[0] in 'RLC' and len(parts) == 4 and name not in ('RPORT1', 'RPORT2'):
                try:
                    elements[name] = (name[0], parts[1], parts[2], float(parts[3]))
                except ValueError:
                    pass
            elif line.startswith('ac lin 1 '):
                pending_frequency = float(parts[3])
            elif line.startswith('write ') and parts[1] != 'op.raw':
                label = parts[1][:-len('.raw')]
                prefix, fi, col = label.rsplit('_', 2)
                analyses.append((prefix, int(fi), int(col), pending_frequency, parts[1]))
        if terminal:
            voltages = [terminal[k] for k in range(4)]
            ic, ib = _currents(voltages[1] - voltages[2], voltages[0] - voltages[2])
            rise = self.thermal_resistance * (ic * (voltages[0] - voltages[2]) + ib * (voltages[1] - voltages[2]))
            _write_raw(run_dir / 'op.raw', {'v(c)': voltages[0], 'v(b)': voltages[1], 'v(e)': voltages[2],
                                            'v(bn)': voltages[3], 'v(xq.t)': rise, 'i(vt0)': -ic, 'i(vt1)': -ib,
                                            'i(vt2)': ic + ib, 'i(vt3)': 0.0}, complex_values=False)
            for prefix, fi, col, frequency, filename in analyses:
                y = _device_y(ic, ib, frequency)
                vectors = {'frequency': complex(frequency, 0)}
                for row, node in enumerate(('c', 'b', 'e', 'bn')):
                    vectors[f'v({node})'] = complex(float(row == col), 0)
                for row in range(4):
                    vectors[f'i(vt{row})'] = -y[row, col]
                _write_raw(run_dir / filename, vectors, complex_values=True)
            return
        vcc, vbias = supplies['VCC'], supplies['VBIAS']
        rb = elements['RLQ'][3] + elements['R1'][3]
        re_ohm = elements['RE'][3]
        low, high = 0.3, 1.2
        for _ in range(200):
            vbe = (low + high) / 2
            ic, ib = _currents(vbe, vcc)
            residual = vbias - ib * rb - (ic + ib) * re_ohm - vbe
            low, high = (vbe, high) if residual > 0 else (low, vbe)
        vbe = (low + high) / 2
        ve = None
        for _ in range(50):
            ic, ib = _currents(vbe, vcc - (0.0 if ve is None else ve))
            ve = (ic + ib) * re_ohm
        vb, vc = ve + vbe, vcc
        rise = self.thermal_resistance * (ic * (vc - ve) + ib * vbe)
        _write_raw(run_dir / 'op.raw', {'v(collector)': vc, 'v(base)': vb, 'v(emitter)': ve, 'v(substrate)': 0.0,
                                        'v(vcc)': vcc, 'v(vbias)': vbias, 'v(xq.t)': rise, 'i(vt0)': ic,
                                        'i(vt1)': ib, 'i(vcc_source)': -ic, 'i(vbias_source)': -ib},
                   complex_values=False)
        alias = {'VCC': '0', 'VBIAS': '0', 'COLLECTOR_FEED': 'COLLECTOR', 'BASE_FEED': 'BASE'}
        node = lambda name: alias.get(name, name)
        names = sorted({node(end) for _, a, b, _ in elements.values() for end in (a, b)} - {'0'}
                       | {'COLLECTOR', 'BASE', 'EMITTER', 'SUBSTRATE', 'RF_IN', 'RF_OUT'})
        index = {name: i for i, name in enumerate(names)}
        for prefix, fi, col, frequency, filename in analyses:
            w = 2 * math.pi * frequency
            matrix = np.zeros((len(names), len(names)), complex)

            def stamp(a, b, value):
                for x, sign_x in ((a, 1), (b, -1)):
                    for yy, sign_y in ((a, 1), (b, -1)):
                        if x != '0' and yy != '0':
                            matrix[index[x], index[yy]] += sign_x * sign_y * value
            for kind, a, b, value in elements.values():
                admittance = {'R': 1 / value, 'L': 1 / (1j * w * value), 'C': 1j * w * value}[kind]
                stamp(node(a), node(b), admittance)
            device = _device_y(ic, ib, frequency)
            terminals = ['COLLECTOR', 'BASE', 'EMITTER', 'SUBSTRATE']
            for r, a in enumerate(terminals):
                for c, b in enumerate(terminals):
                    matrix[index[a], index[b]] += device[r, c]
            rhs = np.zeros(len(names), complex)
            for port, name in enumerate(('RF_IN', 'RF_OUT')):
                matrix[index[name], index[name]] += 1 / 50
                if port == col:
                    rhs[index[name]] += 1 / 50
            if self.s_modifier is not None:
                s_matrix = np.zeros((2, 2), complex)
                for source in range(2):
                    excitation = np.zeros(len(names), complex)
                    excitation[index[('RF_IN', 'RF_OUT')[source]]] = 1 / 50
                    solved = np.linalg.solve(matrix, excitation)
                    voltages = np.array([solved[index['RF_IN']], solved[index['RF_OUT']]])
                    currents = (np.eye(2)[source] - voltages) / 50
                    incident = (voltages + 50 * currents) / (2 * math.sqrt(50))
                    s_matrix[:, source] = (voltages - 50 * currents) / (2 * math.sqrt(50)) / incident[source]
                s_matrix = self.s_modifier(elements, supplies, frequency, s_matrix)
                incident = np.eye(2)[col] / (2 * math.sqrt(50))
                outgoing = s_matrix @ incident
                voltages = math.sqrt(50) * (incident + outgoing)
                currents = (incident - outgoing) / math.sqrt(50)
                v_in, v_out, i_in, i_out = voltages[0], voltages[1], currents[0], currents[1]
            else:
                solution = np.linalg.solve(matrix, rhs)
                v_in, v_out = solution[index['RF_IN']], solution[index['RF_OUT']]
                i_in = ((1.0 if col == 0 else 0.0) - v_in) / 50
                i_out = ((1.0 if col == 1 else 0.0) - v_out) / 50
            _write_raw(run_dir / filename, {'frequency': complex(frequency, 0), 'v(rf_in)': v_in, 'v(rf_out)': v_out,
                                            'i(vp0)': -i_in, 'i(vp1)': -i_out}, complex_values=True)


class SimulatedCrash(BaseException):
    """Emulates abrupt process death; not an ordinary Exception."""


class FakeProcess:
    def __init__(self, returncode):
        self.pid = 987654321
        self.returncode = returncode
        self.killed = False

    def poll(self):
        return -9 if self.killed else self.returncode


def _fake_psutil():
    class NoSuchProcess(Exception):
        pass

    def process(pid):
        raise NoSuchProcess(pid)
    return SimpleNamespace(Process=process, NoSuchProcess=NoSuchProcess)


def make_model_root(base):
    root = Path(base) / 'fake-models'
    (root / 'ngspice').mkdir(parents=True)
    (root / 'academy').mkdir()
    (root / 'ngspice' / 'cornerHBT.lib').write_text('.LIB hbt_typ\n.include sg13g2_hbt_mod.lib\n.ENDL\n', encoding='ascii')
    (root / 'ngspice' / 'sg13g2_hbt_mod.lib').write_text('.subckt npn13G2 c b e bn\n* level = 9\n.ends\n', encoding='ascii')
    (root / 'ngspice' / 'sg13g2_hbt_mod_mismatch.lib').write_text('* mismatch\n', encoding='ascii')
    (root / 'ngspice' / 'sg13g2_hbt_stat.lib').write_text('* stat\n', encoding='ascii')
    (root / 'LICENSE').write_text('fake license\n', encoding='ascii')
    (root / 'academy' / 'input_matching.sch').write_text('fake schematic\n', encoding='ascii')
    (root / 'academy' / 'LICENSE').write_text('fake academy license\n', encoding='ascii')
    return root


def make_repo_root(base):
    """Copy the snapshot sources so drift tests can edit a private tree."""
    root = Path(base) / 'fake-repo'
    for relative in circuit_t1.SMOKE_SOURCES:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(circuit_t1.ROOT / relative, target)
    return root


def install_fake(monkeypatch, base):
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    fake = FakeNgspice(base)
    killed = []

    def kill(process):
        process.killed = True
        killed.append(process)
    fake.killed = killed
    fake.model_root = make_model_root(base)
    fake.repo_root = make_repo_root(base)
    fake.probe = lambda: (str(fake.executable), FAKE_VERSION)
    names = ('cornerHBT.lib', 'sg13g2_hbt_mod.lib', 'sg13g2_hbt_mod_mismatch.lib', 'sg13g2_hbt_stat.lib')
    # Fail closed: an unpatched path cannot discover the host's real ngspice.
    monkeypatch.setenv('METACLAW_RFIC_NGSPICE', str(Path(base) / 'no-real-ngspice' / 'ngspice_con.exe'))
    monkeypatch.setattr(native_boundary, 'native_executable', lambda: fake.executable)
    monkeypatch.setattr(native_boundary, 'native_version', lambda: FAKE_VERSION)
    monkeypatch.setattr(native_boundary, 'subprocess', SimpleNamespace(Popen=fake.popen, CREATE_NO_WINDOW=0))
    monkeypatch.setattr(native_boundary, 'psutil', _fake_psutil())
    monkeypatch.setattr(native_boundary, '_kill_owned', kill)
    # The legacy (non-snapshot) composition path copies "live" models: point it at the fake root.
    monkeypatch.setattr(native_boundary, 'admitted_models', lambda: tuple(fake.model_root / 'ngspice' / n for n in names))
    monkeypatch.setattr(native_boundary, 'MODEL_ROOT', fake.model_root)
    return fake


@pytest.fixture
def fake_native(tmp_path, monkeypatch):
    return install_fake(monkeypatch, tmp_path)


@pytest.fixture(scope='module')
def module_fake(tmp_path_factory):
    """One fake for expensive shared reference runs; function fakes layer on top."""
    with pytest.MonkeyPatch.context() as patch:
        fake = install_fake(patch, tmp_path_factory.mktemp('module-fake'))
        fake.base = tmp_path_factory.mktemp('module-runs')
        yield fake
