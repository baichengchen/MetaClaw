"""Retired: builder for the Python HARP solver's Windows CPU libraries (historical, non-runtime).

HARP-033 makes Rust the sole HARP solver and archives the Python solver whose
native sources this command compiled (docs/harp/PYTHON_SOLVER_ARCHIVE_20261029.md).
The command keeps its name and arguments so an old invocation gets a recorded
refusal, but it reads no source tree, looks for no compiler, compiles nothing
and writes no file. The builder itself is in git history; revision ece1a64e
carries it. Exit 3 records retirement. There is no pass path.
"""
from __future__ import annotations

import argparse
import json
import sys

SCHEMA = 'metaclaw.harp-windows-native/2'
RETIREMENT_CODE = 'HARP_PYTHON_SOLVER_RETIRED'
EXIT_RETIRED = 3
MESSAGE = ('The Python HARP CPU libraries are retired; HARP ships as Rust workers '
           'in the MetaClaw suite (rust/tools/SUITE_PACKAGING.md).')


def retired():
    """The only result this command produces."""
    return {'schema': SCHEMA, 'status': 'retired', 'code': RETIREMENT_CODE, 'message': MESSAGE,
            'libraries': [], 'source_read': False, 'compiler_discovery': False,
            'native_compilation': False, 'files_written': False}


def build(root=None, output=None):
    """Old programmatic entry: refuses before touching either path."""
    raise RuntimeError(RETIREMENT_CODE + ': ' + MESSAGE)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('--root', '--output'):
        parser.add_argument(name)
    parser.parse_args(argv)
    print(json.dumps(retired()))
    return EXIT_RETIRED


if __name__ == '__main__':
    sys.exit(main())
