"""Typed standalone circuit requests; capability admission precedes execution."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np

CAPABILITIES = Path(__file__).resolve().parents[3]/'docs/harp/CIRCUIT_CAPABILITIES.json'
NGSPICE = Path('D:/MetaClaw/Dependencies/rfic-amplifier/ngspice-47/Spice64/bin/ngspice_con.exe')


@dataclass(frozen=True)
class OPAnalysis:
    kind: Literal['op'] = field(default='op', init=False)


@dataclass(frozen=True)
class DCAnalysis:
    source: str
    start: float
    stop: float
    step: float
    kind: Literal['dc'] = field(default='dc', init=False)


@dataclass(frozen=True)
class ACAnalysis:
    start_hz: float
    stop_hz: float
    points: int = 100
    sweep: Literal['dec', 'oct', 'lin'] = 'dec'
    kind: Literal['ac'] = field(default='ac', init=False)


@dataclass(frozen=True)
class NoiseAnalysis:
    output: str
    input_source: str
    start_hz: float
    stop_hz: float
    points: int = 100
    kind: Literal['noise'] = field(default='noise', init=False)


@dataclass(frozen=True)
class TransientAnalysis:
    step_s: float
    stop_s: float
    max_step_s: float
    start_s: float = 0.0
    kind: Literal['transient'] = field(default='transient', init=False)


@dataclass(frozen=True)
class HBAnalysis:
    kind: Literal['hb'] = field(default='hb', init=False)


@dataclass(frozen=True)
class PSSHBAnalysis:
    kind: Literal['pss_hb'] = field(default='pss_hb', init=False)


@dataclass(frozen=True)
class PSSShootingAnalysis:
    kind: Literal['pss_shooting'] = field(default='pss_shooting', init=False)


@dataclass(frozen=True)
class PACAnalysis:
    kind: Literal['pac'] = field(default='pac', init=False)


@dataclass(frozen=True)
class PNoiseAnalysis:
    kind: Literal['pnoise'] = field(default='pnoise', init=False)


CircuitAnalysis: TypeAlias = (OPAnalysis | DCAnalysis | ACAnalysis | NoiseAnalysis | TransientAnalysis |
                              HBAnalysis | PSSHBAnalysis | PSSShootingAnalysis | PACAnalysis | PNoiseAnalysis)


def capability(analysis: CircuitAnalysis, path=CAPABILITIES, engine='ngspice'):
    """Return the recorded R0 capability, retaining failed versus unsupported."""
    engines = json.loads(Path(path).read_text(encoding='utf-8'))
    matches = [row for row in engines if row['engine'] == engine]
    if len(matches) != 1:
        return {'status': 'unsupported', 'detail': 'Engine absent or ambiguous in capability record'}
    name = 'tran' if analysis.kind == 'transient' else analysis.kind
    return matches[0]['analyses'].get(name, {'status': 'unsupported', 'detail': 'Analysis absent from R0'})


@dataclass(frozen=True)
class CircuitRunSpec:
    analysis: CircuitAnalysis
    netlist_path: Path
    engine: str = 'ngspice'
    model_manifest: tuple[Path, ...] = ()
    temperature_k: float = 300.15
    corner: str = 'nominal'
    params: dict[str, float] = field(default_factory=dict)
    required_outputs: tuple[str, ...] = ()
    capability_requirements: tuple[str, ...] = ()
    limits: dict[str, float] = field(default_factory=lambda: {
        'wall_seconds': 30.0, 'memory_bytes': 512*1024**2, 'artifact_bytes': 64*1024**2})
    osdi_files: tuple[Path, ...] = ()
    options: dict[str, float | str] = field(default_factory=dict)


@dataclass
class CircuitRunResult:
    state: Literal['accepted', 'unsupported', 'failed', 'timeout']
    raw_artifacts: dict[str, str] = field(default_factory=dict)
    nodes: dict[str, np.ndarray] = field(default_factory=dict)
    ports: dict = field(default_factory=dict)
    spectra: dict[str, np.ndarray] = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    @property
    def vectors(self):
        return {**self.nodes, **self.spectra}
