"""Command-line interface for the MetaClaw Python SDK."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from . import __version__
from .aedt import inspect_aedt
from .client import MetaClawAPIError, MetaClawClient


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="metaclaw",
        description="CLI for the MetaClaw / MetaHz local Studio Runtime API and offline AEDT tools.",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Runtime base URL (default: METACLAW_RUNTIME_URL or http://127.0.0.1:5000)",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Optional runtime bearer token (default: METACLAW_RUNTIME_TOKEN)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("version", help="Print the installed metaclaw SDK version")
    sub.add_parser("health", help="Query GET /api/engine-health")
    sub.add_parser("suite-status", help="Query GET /api/suite/status")
    aedt_p = sub.add_parser("inspect-aedt", help="Inspect an Ansys .aedt project file offline")
    aedt_p.add_argument("path", help="Path to the .aedt file")

    args = parser.parse_args(argv)
    if args.command == "version":
        print(__version__)
        return 0
    if args.command == "inspect-aedt":
        print(json.dumps(inspect_aedt(args.path).to_dict(), indent=2))
        return 0

    client = MetaClawClient(base_url=args.url, token=args.token)
    try:
        if args.command == "health":
            result = client.health()
        elif args.command == "suite-status":
            result = client.suite_status()
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
    except MetaClawAPIError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Connection error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
