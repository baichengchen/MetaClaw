from __future__ import annotations

import argparse
from metaclaw_core.yaml_io import write_yaml
from pathlib import Path
from typing import Any, Dict, Iterable

from .registry import TerminologyRegistry


def iter_examples(registry: TerminologyRegistry) -> Iterable[Dict[str, Any]]:
    """Yield deterministic classification examples for a compact normalizer.

    The model's job is candidate selection only. Authoritative translation and
    ambiguity/loss handling remain in :class:`TerminologyRegistry`.
    """
    for solver in sorted(registry.solvers.values(), key=lambda item: item.id):
        for term in solver.terms:
            if not term.permits_to_canonical():
                continue
            for surface in (term.native, *term.aliases, term.native_path):
                if not surface:
                    continue
                yield {
                    "input": surface,
                    "solver": solver.id,
                    "context": {
                        "scope": term.scope,
                        "physics": term.physics,
                        "kind": term.kind,
                        "requirements": list(term.requires),
                    },
                    "canonical_id": term.canonical,
                    "equivalence": term.equivalence,
                    "mapping_version": solver.mapping_version,
                    "ontology_version": registry.ontology_version,
                    "since": term.since,
                    "until": term.until,
                }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export solver terminology examples as a YAML sequence.")
    parser.add_argument("output", type=Path, help="Output .yaml or .yml path")
    parser.add_argument("--mapping-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    registry = TerminologyRegistry(args.mapping_dir) if args.mapping_dir else TerminologyRegistry()
    write_yaml(args.output, list(iter_examples(registry)), overwrite=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
