"""Retired: private Python HARP preview wheel builder (historical, non-runtime).

HARP-033 makes Rust the sole HARP solver and archives the Python solver this
command packaged (docs/harp/PYTHON_SOLVER_ARCHIVE_20261029.md). The command
keeps its name and arguments so an old invocation gets a recorded refusal, but
it reads no source closure, builds no wheel and writes no file. The builder
itself is in git history; revision 8595ddbd carries it.
Exit 3 records retirement. There is no pass path.
"""
from __future__ import annotations

import argparse
import json
import sys

SCHEMA = 'metaclaw.harp-preview-wheel/2'
RETIREMENT_CODE = 'HARP_PYTHON_SOLVER_RETIRED'
EXIT_RETIRED = 3
MESSAGE = ('The Python HARP preview wheel is retired; HARP ships as Rust workers '
           'in the MetaClaw suite (rust/tools/SUITE_PACKAGING.md).')


def retired():
    """The only result this command produces."""
    return {'schema': SCHEMA, 'status': 'retired', 'code': RETIREMENT_CODE, 'message': MESSAGE,
            'wheel': None, 'source_read': False, 'dependency_installation': False,
            'numerical_execution': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('--source', '--output', '--package-id'):
        parser.add_argument(name)
    parser.add_argument('--overlay', action='append', default=[])
    parser.add_argument('--prepare-only', action='store_true')
    parser.parse_args(argv)
    print(json.dumps(retired()))
    return EXIT_RETIRED


if __name__ == '__main__':
    sys.exit(main())
