"""Passive sampled EM networks in exact, independent ngspice AC solves.

This is an AC-only coupling boundary. Each tabulated frequency gets its own
controlled-source stamp, not a broadband/transient macromodel. The network must
be externally DC-isolated: the solved DC voltage across every EM port is checked
to be zero. No DC response is inferred from an RF sample.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from collections.abc import Mapping
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np
import psutil

from metaclaw_solvers.rfic_amplifier.circuit import parse_raw, _kill_owned
from .contracts import ACAnalysis, OPAnalysis, CircuitRunSpec, NGSPICE, capability
from .netlist import Netlist, serialize
from .ngspice import BAD_LOG, compile_deck, environment
from .network import NetworkData, write_network

_NODE = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.]*\Z')


def _identity_value(value):
    if isinstance(value, Mapping):
        return tuple((k, _identity_value(v)) for k, v in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_identity_value(v) for v in value)
    return value


def scattering_to_admittance(scattering, reference_ohms):
    """RMS power waves, real positive unequal references, currents entering EM."""
    if np.iscomplexobj(reference_ohms):
        raise ValueError('Real positive reference impedances required')
    s = np.asarray(scattering, dtype=np.complex128)
    z = np.asarray(reference_ohms, dtype=np.float64)
    if (s.ndim != 2 or s.shape != (len(z), len(z)) or not len(z)
            or not np.isfinite(s).all() or not np.isfinite(z).all() or np.any(z <= 0)):
        raise ValueError('Finite square S and positive real reference impedances required')
    eye = np.eye(len(z), dtype=np.complex128)
    if np.linalg.cond(eye+s) > 1e12:
        raise ValueError('S-to-Y transform ill conditioned; direct wave formulation required')
    normalized = np.linalg.solve((eye+s).T, (eye-s).T).T
    roots = np.sqrt(z)
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        admittance = normalized/roots[:, None]/roots[None, :]
    if not np.isfinite(admittance).all():
        raise ValueError('Finite transformed admittance coefficients required')
    return admittance


@dataclass(frozen=True)
class PassiveEMBlock:
    network: NetworkData
    port_to_nodes: dict
    geometry_identity: str
    reciprocal: bool = True
    dc_policy: str = 'external_dc_blocked'

    def __post_init__(self):
        if not isinstance(self.network, NetworkData):
            raise TypeError('Explicit NetworkData required')
        if not isinstance(self.geometry_identity, str) or not self.geometry_identity.strip():
            raise ValueError('Explicit geometry identity required')
        if type(self.reciprocal) is not bool or self.dc_policy != 'external_dc_blocked':
            raise ValueError('Explicit reciprocity declaration and external DC isolation required')
        if set(self.port_to_nodes) != set(self.network.ports):
            raise ValueError('Port map must cover the exact named EM ports')
        mapping = {}
        for port in self.network.ports:
            pair = self.port_to_nodes[port]
            if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                    or any(not isinstance(n, str) or not _NODE.fullmatch(n) for n in pair)
                    or pair[0].casefold() == pair[1].casefold()):
                raise ValueError('Each EM port needs distinct safe positive/negative circuit nodes')
            mapping[port] = tuple(pair)
        # Identity and stamps must not change through caller-owned mutable mappings.
        from types import MappingProxyType
        object.__setattr__(self, 'port_to_nodes', MappingProxyType(mapping))
        sigma = float(np.linalg.svd(self.network.scattering, compute_uv=False).max())
        defect = float(np.max(abs(self.network.scattering-self.network.scattering.swapaxes(-1, -2))))
        if sigma > 1+1e-9:
            raise ValueError(f'Nonpassive EM network: maximum singular value {sigma}')
        if self.reciprocal and defect > 1e-6:
            raise ValueError(f'Declared reciprocal EM network has defect {defect}')
        for s in self.network.scattering:
            scattering_to_admittance(s, self.network.reference_ohms)

    @property
    def admission(self):
        s = self.network.scattering
        return dict(maximum_singular_value=float(np.linalg.svd(s, compute_uv=False).max()),
                    reciprocity_defect=float(np.max(abs(s-s.swapaxes(-1, -2)))),
                    passivity_tolerance=1e-9, reciprocity_tolerance=1e-6,
                    analysis_mode='sample-exact linear AC', source_engine='harp_v1' if
                    self.network.provenance.get('source_engine') == 'harp_v1' else
                    self.network.provenance.get('source_engine', 'declared network'))

    @property
    def identity(self):
        """Full immutable cache key, without checksums or circuit-bias parameters."""
        n = self.network
        return (self.geometry_identity, n.ports, tuple(n.reference_ohms), n.reference_plane,
                n.wave_convention, n.frequency_unit, tuple(n.frequency_hz), tuple(n.scattering.ravel()),
                _identity_value(n.provenance),
                tuple((port, self.port_to_nodes[port]) for port in n.ports),
                self.reciprocal, self.dc_policy)

    def admittance(self, frequency_hz):
        frequency_hz = float(frequency_hz)
        matches = np.flatnonzero(self.network.frequency_hz == frequency_hz)
        if len(matches) != 1:
            raise ValueError('AC frequency must exactly match a tabulated EM sample; no interpolation/extrapolation')
        return scattering_to_admittance(self.network.scattering[matches[0]], self.network.reference_ohms)

    def stamp(self, frequency_hz, prefix='em0'):
        if not isinstance(prefix, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', prefix):
            raise ValueError('Safe generated stamp prefix required')
        y = self.admittance(frequency_hz)
        pairs = [self.port_to_nodes[p] for p in self.network.ports]
        cards = []
        for j, control in enumerate(pairs):
            # An isolated voltage follower drives a sensing capacitor. It never
            # loads the control port; F sources copy its quadrature current.
            if np.any(y[:, j].imag != 0):
                a, b = f'{prefix}_a{j}', f'{prefix}_b{j}'
                cards += [f'E{prefix}_{j} {a} 0 {control[0]} {control[1]} 1',
                          f'V{prefix}_{j} {a} {b} 0',
                          f'C{prefix}_{j} {b} 0 {1/(2*np.pi*frequency_hz):.17g}']
            for i, output in enumerate(pairs):
                real, imag = y[i, j].real, y[i, j].imag
                if real != 0:
                    cards.append(f'G{prefix}_{i}_{j} {output[0]} {output[1]} '
                                 f'{control[0]} {control[1]} {real:.17g}')
                if imag != 0:
                    cards.append(f'F{prefix}_{i}_{j} {output[0]} {output[1]} V{prefix}_{j} {imag:.17g}')
        return cards


class EMBlockCache:
    """Exact full-identity lookup; a changed extraction request is a cache miss.

    The caller obtains a new block from Maxwell after a miss. This cache never
    relabels old numerical data as a newly extracted geometry. Circuit bias is
    intentionally outside the extraction identity for fixed linear materials.
    """
    def __init__(self):
        self._entries = {}

    def put(self, block):
        if not isinstance(block, PassiveEMBlock):
            raise TypeError('Only admitted PassiveEMBlock entries may be cached')
        self._entries[block.identity] = block
        return block.identity

    def get(self, expected_identity):
        block = self._entries[expected_identity]
        if block.identity != expected_identity:
            raise ValueError('Cached EM data changed after insertion')
        # Readmission is cheap for fixture-size networks and fails closed if
        # external code bypassed immutable-array protections.
        PassiveEMBlock(block.network, dict(block.port_to_nodes), block.geometry_identity,
                       block.reciprocal, block.dc_policy)
        return block


@dataclass
class CosimResult:
    state: str = 'failed'
    frequency_hz: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    vectors: dict = field(default_factory=dict)
    bias_vectors: dict = field(default_factory=dict)
    runs: list = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)


class ExactACRunner:
    """Narrow controlled-stamp compiler; reuses R1 validation and process helpers.

    R1's public parser deliberately refuses E/F/G. Generated cards are appended
    only here after validating a typed host circuit with its existing compiler.
    All launches remain closed-stdin isolated ngspice-47 processes with finite
    time, memory and artifact bounds, native diagnostics, and retained receipts.
    """
    def __init__(self, artifact_root, *, executable=NGSPICE):
        self.artifact_root = Path(artifact_root).resolve()
        self.executable = Path(executable).resolve()

    def run(self, netlist, blocks, frequencies_hz, *, model_manifest=(), temperature_k=300.15,
            options=None, required_outputs=(), limits=None, cancel_check=None):
        result = CosimResult()
        try:
            if not isinstance(netlist, Netlist):
                raise TypeError('Typed host Netlist required')
            blocks = (blocks,) if isinstance(blocks, PassiveEMBlock) else tuple(blocks)
            if not all(isinstance(b, PassiveEMBlock) for b in blocks):
                raise ValueError('Only admitted PassiveEMBlock entries accepted')
            if np.iscomplexobj(frequencies_hz):
                raise ValueError('Real AC frequencies required')
            f = np.asarray(frequencies_hz, dtype=np.float64)
            if f.ndim != 1 or not len(f) or len(f) > 10000 or not np.isfinite(f).all() or np.any(f <= 0) or np.any(np.diff(f) <= 0):
                raise ValueError('Bounded strictly increasing positive AC frequencies required')
            if any(capability(a).get('status') != 'supported' for a in (ACAnalysis(f[0], f[0], 1, 'lin'), OPAnalysis())):
                raise ValueError('R0 has not admitted ngspice OP and AC')
            known = {n.casefold() for n in netlist.nodes} | {'0'}
            for b in blocks:
                if any(n.casefold() not in known for pair in b.port_to_nodes.values() for n in pair):
                    raise ValueError('EM port map references an undeclared host node')
                for frequency in f:
                    b.admittance(frequency)
            # Prefix ownership excludes host-device/subcircuit/node collisions.
            if any(n.casefold().startswith(('em0_', 'em1_', 'em2_', 'em3_')) for n in known):
                raise ValueError('Host node collides with reserved generated EM namespace')
            if len(blocks) > 4:
                raise ValueError('At most four exact EM blocks per fixture')
            for scope in (netlist, *netlist.subcircuits):
                if any(d.name[1:].casefold().startswith(('em0_', 'em1_', 'em2_', 'em3_')) for d in scope.devices):
                    raise ValueError('Host device collides with reserved generated EM namespace')
            ceiling = dict(wall_seconds=30., memory_bytes=512*1024**2, artifact_bytes=64*1024**2)
            ceiling.update(limits or {})
            if any(not np.isfinite(v) or v <= 0 for v in ceiling.values()):
                raise ValueError('Finite positive native limits required')
            self.artifact_root.mkdir(parents=True, exist_ok=True)
            ac_rows, op_rows = [], []
            for frequency in f:
                ac, op, receipt = self._one(netlist, blocks, float(frequency), model_manifest,
                    temperature_k, options or {}, required_outputs, ceiling, cancel_check)
                result.runs.append(receipt)
                if receipt['state'] != 'accepted':
                    raise RuntimeError(receipt['diagnostics'])
                ac_rows.append(ac); op_rows.append(op)
            if any(set(row) != set(ac_rows[0]) for row in ac_rows) or any(set(row) != set(op_rows[0]) for row in op_rows):
                raise ValueError('Native output columns changed across frequency runs')
            result.frequency_hz = f.copy()
            result.vectors = {name: np.array([row[name][0] for row in ac_rows], dtype=np.complex128) for name in ac_rows[0]}
            result.bias_vectors = {name: np.array([row[name][0] for row in op_rows], dtype=np.complex128) for name in op_rows[0]}
            result.state = 'accepted'
            result.diagnostics = dict(code='sample_exact_ac_complete', source_engine='ngspice-47',
                analysis_mode='OP plus separate exact sampled AC', dc_policy='zero EM port DC voltage checked',
                evidence_layer='solver-native AC execution; EM qualification and PDK RF validity remain separate')
        except Exception as exc:
            result.state = 'failed'
            result.frequency_hz = np.empty(0, dtype=np.float64)
            result.vectors, result.bias_vectors = {}, {}
            result.diagnostics = dict(code='cosim_failed', message=str(exc), exception=type(exc).__name__)
        return result

    def _one(self, netlist, blocks, frequency, model_manifest, temperature, options, required, limits, cancel):
        root = Path(tempfile.mkdtemp(prefix='ac-', dir=self.artifact_root)); work = root/'work'; work.mkdir()
        started = time.monotonic(); process = None
        receipt = dict(state='failed', source_engine='ngspice-47', analysis_mode='sample-exact AC',
            frequency_hz=frequency, created_at=datetime.now().astimezone().isoformat(timespec='milliseconds'),
            engine_path=str(self.executable), blocks=[dict(geometry_identity=b.geometry_identity,
            ports=list(b.network.ports), reference_plane=list(b.network.reference_plane),
            port_to_nodes=dict(b.port_to_nodes), admission=b.admission) for b in blocks], raw_directory=str(root))
        ac, op = {}, {}
        try:
            def remaining():
                if cancel and cancel():
                    raise InterruptedError('Owned co-simulation cancelled')
                left = limits['wall_seconds']-(time.monotonic()-started)
                if left <= 0:
                    raise TimeoutError('Owned co-simulation wall-time limit exceeded')
                return left
            source = work/'source.cir'; source.write_text(serialize(netlist), encoding='ascii')
            for index, block in enumerate(blocks):
                path = write_network(root/f'em{index}.network.json', block.network)
                receipt['blocks'][index].update(network_file=str(path), network_file_bytes=path.stat().st_size,
                    wave_convention=block.network.wave_convention,
                    reference_ohms=block.network.reference_ohms.tolist())
            spec = CircuitRunSpec(ACAnalysis(frequency, frequency, 1, 'lin'), source,
                model_manifest=tuple(map(Path, model_manifest)), temperature_k=temperature, options=options)
            deck, manifest = compile_deck(spec)
            cards = [line for index, b in enumerate(blocks) for line in b.stamp(frequency, f'em{index}')]
            deck = deck.replace('.control\n', '\n'.join(cards)+'\n.control\n', 1)
            deck = deck.replace('ac lin 1 ', 'op\nwrite op.raw all\nac lin 1 ', 1)
            (work/'circuit.cir').write_text(deck, encoding='ascii')
            receipt['model_files'] = manifest
            env = environment(self.executable)
            flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            version = subprocess.run([str(self.executable), '--version'], cwd=work, env=env,
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=min(5., remaining()), creationflags=flags)
            version_text = version.stdout+version.stderr
            (work/'version.log').write_text(version_text, encoding='utf-8')
            if version.returncode or not re.search(r'\bngspice-47\b', version_text):
                raise RuntimeError('Engine does not identify as admitted ngspice-47')
            receipt.update(version_text=version_text, engine_bytes=self.executable.stat().st_size)
            args = [str(self.executable), '-n', '-b', '-o', 'native.log', 'circuit.cir']; receipt['command'] = args
            peak = 0
            with (work/'stdout.log').open('wb') as stdout, (work/'stderr.log').open('wb') as stderr:
                process = subprocess.Popen(args, cwd=work, env=env, stdin=subprocess.DEVNULL,
                    stdout=stdout, stderr=stderr, creationflags=flags)
                while process.poll() is None:
                    remaining()
                    try:
                        owner = psutil.Process(process.pid)
                        memory = sum(p.memory_info().rss for p in (owner, *owner.children(recursive=True)) if p.is_running())
                    except psutil.NoSuchProcess:
                        memory = 0
                    peak = max(peak, memory)
                    if memory > limits['memory_bytes']:
                        raise MemoryError('Owned co-simulation memory limit exceeded')
                    if sum(p.stat().st_size for p in work.iterdir() if p.is_file()) > limits['artifact_bytes']:
                        raise RuntimeError('Owned co-simulation artifact limit exceeded')
                    time.sleep(.01)
            remaining()
            receipt.update(exit_code=process.returncode, peak_rss_bytes=peak)
            log = '\n'.join(p.read_text(encoding='utf-8', errors='replace') for p in
                (work/'native.log', work/'stdout.log', work/'stderr.log') if p.exists())
            if process.returncode or BAD_LOG.search(log):
                raise RuntimeError('Native diagnostic rejected; inspect native.log')
            if sum(p.stat().st_size for p in work.iterdir() if p.is_file()) > limits['artifact_bytes']:
                raise RuntimeError('Owned co-simulation artifact limit exceeded')
            ac, op = parse_raw(work/'output.raw'), parse_raw(work/'op.raw')
            if (not ac or not op or any(len(v) != 1 for row in (ac, op) for v in row.values())
                    or any(name.lower() not in ac for name in required)
                    or abs(ac.get('frequency', np.array([0]))[0].real/frequency-1) > 1e-12):
                raise ValueError('Incomplete or mismatched native OP/AC output')
            dc_error = 0.
            for block in blocks:
                for p, n in block.port_to_nodes.values():
                    def voltage(node):
                        return 0. if node == '0' else op[f'v({node.lower()})'][0]
                    dc_error = max(dc_error, float(abs(voltage(p)-voltage(n))))
            receipt['maximum_em_port_dc_voltage_v'] = dc_error
            if dc_error > 1e-9:
                raise ValueError('EM RF sample cannot define DC: external DC isolation failed')
            receipt.update(state='accepted', diagnostics='native OP and sample-exact AC complete')
        except Exception as exc:
            if process is not None and process.poll() is None:
                _kill_owned(process)
            ac, op = {}, {}
            receipt['diagnostics'] = f'{type(exc).__name__}: {exc}'
        finally:
            receipt['wall_seconds'] = time.monotonic()-started
            for path in work.iterdir():
                if path.is_file():
                    shutil.copyfile(path, root/path.name)
            if receipt['state'] == 'accepted':
                shutil.rmtree(work)
            (root/'result.json').write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        return ac, op, receipt
