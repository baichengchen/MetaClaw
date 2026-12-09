"""File-based client for the Rust comparator clock and grid compiler."""

from functools import lru_cache
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from metaclaw_core.antenna_scene import validate_scene
from metaclaw_solvers.circuit_engine.r6_native import build_example


_PYTHON_ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def _worker():
    return build_example(_PYTHON_ROOT.parent, 'harp_case_compile')


def compile_comparator_case(scene, settings, *, solver, mode='direct', device='cpu',
                            precision='float32', forward_frequency_hz=None):
    """Compile the declared grid and source settings without native edge allocation."""
    request = dict(schema='metaclaw.harp-case-compile-request/1',
                   scene=validate_scene(scene), settings=settings,
                   solver=solver, mode=mode, device=device, precision=precision)
    if forward_frequency_hz is not None:
        request['forward_frequency_hz'] = forward_frequency_hz
    executable = _worker()
    scratch = _PYTHON_ROOT / 'tmp'
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='harp-case-', dir=scratch) as directory:
        input_path = Path(directory) / 'request.json'
        output_path = Path(directory) / 'case.json'
        input_path.write_text(json.dumps(request, allow_nan=False), encoding='utf-8')
        result = subprocess.run([str(executable), str(input_path), str(output_path)],
                                capture_output=True, text=True, encoding='utf-8', timeout=60)
        try:
            reply = json.loads(result.stdout)
        except ValueError as exc:
            raise RuntimeError(f'Invalid Rust HARP compiler reply: {result.stderr[-2000:]}') from exc
        if result.returncode == 2 and isinstance(reply, dict):
            refusal = reply.get('refused')
            if isinstance(refusal, dict) and isinstance(refusal.get('message'), str):
                message = refusal['message']
                if refusal.get('type') == 'ValueError':
                    raise ValueError(message)
                if refusal.get('type') == 'MemoryError':
                    raise MemoryError(message)
                raise RuntimeError(f"Rust HARP case refused ({refusal.get('code') or refusal.get('type')}): {message}")
        if result.returncode or reply != {'ok': True} or not output_path.is_file():
            raise RuntimeError(f'Rust HARP case compiler failed ({result.returncode}): {result.stderr[-2000:]}')
        case = json.loads(output_path.read_text(encoding='utf-8'))
        if not isinstance(case, dict) or case.get('schema') != 'metaclaw.harp-case-compile/1':
            raise RuntimeError('Rust HARP case compiler returned an unexpected schema')
    return case
