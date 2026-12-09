"""Bounded analytical RFIC array job; uses neutral contracts, no native solver."""
from __future__ import annotations
import argparse
from pathlib import Path
import time
from metaclaw_core import rfdesign, yaml_io


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    args = parser.parse_args()
    directory = Path(args.run_dir)
    request = yaml_io.read_yaml(directory / 'request.yaml', max_bytes=8 * 1024 * 1024)
    if (directory / 'cancel.requested').exists():
        return
    started = time.monotonic()
    project, beam = request['project'], request['beam']
    if request['mode'] == 'find_word':
        result = rfdesign.search_binary_word_analytical(project, beam)
    else:
        result = rfdesign.evaluate_beam_analytical(project, beam)
    # The parent owns publication and acknowledgement after the child exits.
    if (directory / 'cancel.requested').exists():
        return
    rfdesign.dumps(result)  # finite, serializable scientific boundary
    yaml_io.write_yaml(directory / 'result.yaml', {
        'job_id': request['job_id'], 'design_id': project['design_id'],
        'design_revision_id': project['revision']['design_revision_id'],
        'result': result, 'elapsed_seconds': time.monotonic() - started,
    }, max_bytes=16 * 1024 * 1024)


if __name__ == '__main__':
    main()
