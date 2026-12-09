"""Retired: installed acceptance of the Python HARP antenna solver (historical, non-runtime).

HARP-033 makes Rust the sole HARP solver and archives the Python solver this
command imported from an installation (docs/harp/PYTHON_SOLVER_ARCHIVE_20261029.md).
An installed suite carries no Python HARP package, so there is nothing for this
check to exercise. The command keeps its name and arguments so an old invocation
gets a recorded refusal, but it imports no application module, changes no
environment variable, starts no job and writes no file. Installed antenna solves
run in the Rust scene worker; their acceptance is the suite's installed
acceptance (rust/tools/SUITE_PACKAGING.md). The old check is in git history;
revision ece1a64e carries it. Exit 3 records retirement. There is no pass path.
"""
from __future__ import annotations

import argparse
import json
import sys

SCHEMA = 'metaclaw.installed-antenna-acceptance/2'
RETIREMENT_CODE = 'HARP_PYTHON_SOLVER_RETIRED'
EXIT_RETIRED = 3
MESSAGE = ('The installed Python HARP acceptance is retired; installed antenna solves '
           'run in the Rust scene worker of the MetaClaw suite (rust/tools/SUITE_PACKAGING.md).')


def retired():
    """The only result this command produces."""
    return {'schema': SCHEMA, 'status': 'retired', 'code': RETIREMENT_CODE, 'message': MESSAGE,
            'job_id': None, 'application_import': False, 'environment_changed': False,
            'numerical_execution': False, 'files_written': False}


def verify(installation=None, scene_path=None, output=None):
    """Old programmatic entry: refuses before touching any path."""
    raise RuntimeError(RETIREMENT_CODE + ': ' + MESSAGE)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('--install-root', '--scene', '--output'):
        parser.add_argument(name)
    parser.parse_args(argv)
    print(json.dumps(retired()))
    return EXIT_RETIRED


if __name__ == '__main__':
    sys.exit(main())
