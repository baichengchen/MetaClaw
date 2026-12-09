"""Circuit gate artifact writer retained independently of the archived Python solver (metahz.harp-gate-artifact/1).

Gate runners measure; this module only records. A check's status is derived
from its recorded comparison, so an artifact cannot claim pass for a value
that misses its threshold. Gate status itself is derived later by
scripts/harp_handover_status.py from these files and GATE_REQUIREMENTS.json.
"""
from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

SCHEMA = 'metahz.harp-gate-artifact/1'
_COMPARE = {'<=': lambda v, t: v <= t, '>=': lambda v, t: v >= t, '<': lambda v, t: v < t,
            '>': lambda v, t: v > t, '==': lambda v, t: v == t}


def compare(value, comparator, threshold):
    """True/False for the recorded comparison; bool comparator requires True."""
    if comparator == 'bool':
        return value is True
    if comparator not in _COMPARE:
        raise ValueError(f'unsupported comparator {comparator!r}')
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return False
    return bool(_COMPARE[comparator](value, threshold))


def check(check_id, value, comparator, threshold, detail, *, extra_conditions=(), blocked=None,
          series=None, raw=None, covered=(), units='relative'):
    """One check; pass only if the primary comparison and every extra condition hold.

    extra_conditions: iterable of (description, bool) recorded into detail.
    blocked: reason string when the check could not be executed (status blocked).
    """
    value = value.item() if isinstance(value, np.generic) else value
    threshold = threshold.item() if isinstance(threshold, np.generic) else threshold
    if comparator in _COMPARE and (isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or (isinstance(threshold, float) and not math.isfinite(threshold))):
        raise ValueError('arithmetic threshold must be a finite number')
    if blocked is not None:
        status, detail = 'blocked', f'{detail} BLOCKED: {blocked}'
    else:
        conditions = [(f'{value} {comparator} {threshold}', compare(value, comparator, threshold)),
                      *[(text, bool(ok)) for text, ok in extra_conditions]]
        status = 'pass' if all(ok for _, ok in conditions) else 'fail'
        if extra_conditions:
            detail += ' | conditions: ' + '; '.join(f'{t}={"ok" if ok else "FAILED"}' for t, ok in conditions)
    result = dict(id=check_id, status=status, value=value, threshold=threshold,
                  comparator=comparator, units=units, detail=detail)
    if series is not None: result['series'] = series
    if raw: result['raw'] = [str(p) for p in raw]
    if covered: result['covered_by_existing'] = list(covered)
    return result


def stamp(now=None):
    now = now or datetime.now().astimezone()
    return now.strftime('%Y%m%dT%H%M%S') + f'{now.microsecond//1000:03d}' + now.strftime('%z')


def git_identity(repo):
    def git(*command):
        return subprocess.check_output(['git', '-c', f'safe.directory={Path(repo).as_posix()}', *command],
                                       cwd=repo, text=True, stderr=subprocess.DEVNULL).strip()
    return git('rev-parse', 'HEAD'), bool(git('status', '--porcelain'))


def environment(*, device='cpu', precision='float64', gpu=None, driver=None):
    import scipy
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                platform=platform.platform(), device=device, precision=precision, gpu=gpu, driver=driver)


def write(gate, checks, out_root, *, started, env, peak_host_bytes=None, peak_device_bytes=None,
          blocked_reason=None, repo=None, name=None):
    """Write one new artifact; never overwrite. `started` is time.perf_counter()."""
    repo = Path(repo) if repo else Path(__file__).resolve().parents[3]
    sha, dirty = git_identity(repo)
    artifact = dict(schema=SCHEMA, gate=gate,
                    created_at=datetime.now().astimezone().isoformat(timespec='milliseconds'),
                    git_sha=sha, git_dirty=dirty,
                    command='PYTHONPATH=python ' + subprocess.list2cmdline([sys.executable, *sys.argv]),
                    environment=env, wall_seconds=time.perf_counter() - started,
                    peak_host_bytes=None if peak_host_bytes is None else int(peak_host_bytes),
                    peak_device_bytes=None if peak_device_bytes is None else int(peak_device_bytes),
                    checks=list(checks), blocked_reason=blocked_reason)
    directory = Path(out_root) / gate
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{name or stamp()}.json'
    content = json.dumps(artifact, indent=2, allow_nan=False) + '\n'
    with path.open('x', encoding='utf-8') as stream:
        stream.write(content)
    return path
