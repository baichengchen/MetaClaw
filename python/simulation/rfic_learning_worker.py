"""Owned Learning seed canonicalization and PCell generation; no native RF solve."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from metaclaw_core import yaml_io

LIMIT = 16 * 1024**2


def canonical_seed(root, seed, engine):
    """Run the shared JS authority inside the enclosing owned worker tree."""
    source = root / 'seed-input.json'
    target = root / 'seed-canonical.json'
    if source.exists() or target.exists():
        raise FileExistsError('Canonical seed validation never overwrites earlier artifacts')
    text = json.dumps(seed, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    if len(text.encode('utf-8')) > 1024**2:
        raise ValueError('Learning seed exceeds 1 MiB')
    source.write_text(text, encoding='utf-8')
    command = [engine['node_executable'], engine['canonical_cli'], 'validate-seed', str(source), str(target)]
    with (root / 'canonical-validation.log').open('xb') as log:
        completed = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, check=False)
    if completed.returncode != 0:
        raise ValueError('Canonical Learning seed validation failed; see canonical-validation.log')
    if target.is_symlink() or not target.is_file():
        raise ValueError('Canonical seed validator did not produce its required artifact')
    actual = yaml_io.read_yaml(target, max_bytes=1024**2)
    # The JS authority recomputes values; this equality also guards an accidental
    # invocation/output swap at the subprocess transport boundary.
    if actual != seed:
        raise ValueError('Canonical seed differs from the captured submission')
    yaml_io.write_yaml(root / 'canonical-validation.yaml', {
        'schema': 'metahz.learning-canonical-validation/1', 'command': command,
        'exit_code': completed.returncode, 'input': source.name, 'output': target.name,
        'method_id': actual['method_id'], 'method_version': actual['method_version'],
        'physical_qualified': False})
    return actual


def run(run_dir):
    root = Path(run_dir).resolve(strict=True)
    if (root / 'result.yaml').exists() or (root / 'physical').exists():
        raise FileExistsError('Learning worker never overwrites a retained attempt')
    request = yaml_io.read_yaml(root / 'request.yaml', max_bytes=LIMIT)
    if set(request)=={'job_id','project','geometry','geometry_engine'} and (root/'geometry-execution.yaml').is_file():
        command=[sys.executable,'-B','-m','metaclaw_solvers.rfic_array.process_geometry_execution',
                 '--run-dir',str(root)]
        with (root/'geometry-campaign.log').open('xb') as log:
            completed=subprocess.run(command,stdin=subprocess.DEVNULL,stdout=log,
                                     stderr=subprocess.STDOUT,check=False)
        if completed.returncode!=0:raise RuntimeError('Campaign geometry worker failed; see geometry-campaign.log')
        return None  # The existing geometry generator owns its result format.
    evaluation = set(request)=={'job_id','project','evaluation','evaluation_engine'}
    whole_filter = set(request)=={'job_id','project','learning_filter','learning_engine'}
    if not evaluation and not whole_filter and set(request) != {'job_id', 'project', 'learning', 'learning_engine'}:
        raise ValueError('Closed Learning worker request required')
    project = request['project']
    identity = {'job_id': request['job_id'], 'design_id': project['design_id'],
                'design_revision_id': project['revision']['design_revision_id']}
    started = time.monotonic()
    try:
        if (root / 'cancel.requested').exists():
            return None
        if evaluation:
            result_file=root/'evaluation-result.json'
            command=[sys.executable,'-B','-m','metaclaw_solvers.rfic_array.learning_evaluation',
                     '--request',str(root/'request.yaml'),'--out',str(result_file)]
            with (root/'evaluation.log').open('xb') as log:
                completed=subprocess.run(command,stdin=subprocess.DEVNULL,stdout=log,
                                         stderr=subprocess.STDOUT,check=False)
            if completed.returncode!=0:
                raise ValueError('Learning evaluation failed; see evaluation.log and retained campaign attempt')
            if result_file.is_symlink() or not result_file.is_file():
                raise ValueError('Learning evaluator did not produce its required result')
            result=yaml_io.read_yaml(result_file,max_bytes=LIMIT)
            if (root/'cancel.requested').exists():return None
            yaml_io.write_yaml(root/'result.yaml',dict(identity,result=result,
                              elapsed_seconds=time.monotonic()-started),max_bytes=LIMIT)
            return result
        engine = request['learning_engine']
        if set(engine) != {'node_executable', 'canonical_cli', 'geometry_engine'}:
            raise ValueError('Closed server-owned Learning engine required')
        learning = request['learning_filter'] if whole_filter else request['learning']
        if whole_filter and (set(learning) != {'seed', 'component_id'} or learning['component_id'] != 'filter_lp3'):
            raise ValueError('Whole-filter generation requires the fixed filter_lp3 source identity')
        seed = canonical_seed(root, learning['seed'], engine)
        if (root / 'cancel.requested').exists():
            return None
        # Preserve the runtime/solver import boundary. This child remains in
        # the enclosing Windows Job Object and inherits its memory/cancellation.
        generated = root / 'component-result.json'
        command = [sys.executable, '-B', '-m', 'metaclaw_solvers.rfic_array.learning_passive',
                   '--request', str(root/'request.yaml'), '--seed', str(root/'seed-canonical.json'),
                   '--out', str(root/'physical'), '--result', str(generated)]
        if whole_filter:
            generated = root / 'physical' / 'filter.json'
            command = [sys.executable, '-B', '-m', 'metaclaw_solvers.rfic_array.learning_filter',
                       '--request', str(root/'request.yaml'), '--seed', str(root/'seed-canonical.json'),
                       '--out', str(root/'physical')]
        with (root/'geometry-generation.log').open('xb') as log:
            completed = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, check=False)
        if completed.returncode != 0:
            raise ValueError('Process component generation failed; see geometry-generation.log')
        if generated.is_symlink() or not generated.is_file():
            raise ValueError('Component generator did not produce its required artifact')
        result = yaml_io.read_yaml(generated, max_bytes=LIMIT)
        yaml_io.write_yaml(root/'geometry-generation.yaml', {
            'schema':'metahz.learning-geometry-generation/1','command':command,
            'exit_code':completed.returncode,'result':generated.relative_to(root).as_posix(),'physical_qualified':False})
        if (root / 'cancel.requested').exists():
            return None
        yaml_io.write_yaml(root / 'result.yaml', dict(identity, result=result,
                           elapsed_seconds=time.monotonic()-started), max_bytes=LIMIT)
        return result
    except Exception as exc:
        yaml_io.write_yaml(root / 'result.yaml', dict(identity,
            failure={'type': type(exc).__name__, 'message': str(exc)},
            elapsed_seconds=time.monotonic()-started), max_bytes=LIMIT)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    run(parser.parse_args().run_dir)


if __name__ == '__main__':
    main()
