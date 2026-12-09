"""Dependency-free YAML CLI; use --help for source-checkout invocation."""

import argparse
from pathlib import Path
import sys

from metaclaw_core.yaml_io import YamlError, dumps, loads

from .api import InputError, describe, describe_catalog, evaluate, list_evaluators
from .http import MAX_BODY_BYTES, make_server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bounded analytic EM evaluators; SI, exp(j*omega*t), peak amplitudes")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List supported evaluator IDs as YAML")
    commands.add_parser("catalog", help="Export all schemas and source launch instructions as YAML")
    detail = commands.add_parser("describe", help="Describe inputs, equations, proof, limits and expansion directions")
    detail.add_argument("evaluator")
    calculation = commands.add_parser("evaluate", help="Evaluate one named model with a YAML input mapping")
    calculation.add_argument("evaluator")
    calculation.add_argument("--input", required=True, help="YAML input file; - reads bounded stdin")
    service = commands.add_parser("serve", help="Run the separate 127.0.0.1-only YAML HTTP adapter")
    service.add_argument("--port", type=int, default=8517)
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            result = {"evaluators": list_evaluators()}
        elif args.command == "catalog":
            result = describe_catalog()
        elif args.command == "describe":
            result = describe(args.evaluator)
        elif args.command == "evaluate":
            if args.input == "-":
                raw = sys.stdin.buffer.read(MAX_BODY_BYTES + 1)
            else:
                with Path(args.input).open("rb") as source:
                    raw = source.read(MAX_BODY_BYTES + 1)
            if len(raw) > MAX_BODY_BYTES:
                raise InputError("Input exceeds 16384 bytes")
            result = evaluate(args.evaluator, loads(raw.decode("utf-8"), max_bytes=MAX_BODY_BYTES, max_depth=8, max_nodes=128))
        else:
            if not 1 <= args.port <= 65535:
                raise InputError("port must be in [1, 65535]")
            with make_server(args.port) as server:
                print(f"Closed-form YAML API listening on http://127.0.0.1:{args.port}; stop with Ctrl+C", file=sys.stderr, flush=True)
                server.serve_forever()
            return 0
        sys.stdout.write(dumps(result))
        return 0
    except (InputError, YamlError, UnicodeError) as error:
        sys.stderr.write(dumps({"error": str(error)}))
        return 2
    except OSError:
        sys.stderr.write(dumps({"error": "Input file or loopback listener unavailable"}))
        return 2
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
