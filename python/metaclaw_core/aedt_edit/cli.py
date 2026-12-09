"""Command line entry point for AEDT project-edit manifests."""

from __future__ import annotations

import argparse
from metaclaw_core.yaml_io import dumps as dump_yaml
import sys
from pathlib import Path
from typing import Sequence

from .document import AedtDocumentError
from .model import EditManifest, ManifestError
from .recipes import (
    RecipeRegistryError,
    apply_recipe_file,
    describe_recipe,
    plan_recipe_file,
    recipe_catalog,
)
from .service import apply_manifest, plan_manifest
from .transaction import (
    AedtEditRefusal,
    validate_yaml_target_absent,
    write_yaml_create_only,
)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan or apply a hash-bound, no-launch AEDT text edit."
    )
    parser.add_argument(
        "manifest",
        nargs="?",
        help="Closed YAML edit manifest, or a recipe request with --recipe",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--list-recipes",
        action="store_true",
        help="Print the reviewed recipe catalog without importing recipe modules",
    )
    mode.add_argument(
        "--describe-recipe",
        metavar="ID",
        help="Print the descriptor for one exact reviewed recipe ID",
    )
    mode.add_argument(
        "--recipe",
        metavar="ID",
        help="Treat the request as this exact reviewed recipe instead of a generic manifest",
    )
    parser.add_argument(
        "--apply", action="store_true", help="Create the target; default is dry-run only"
    )
    parser.add_argument(
        "--evidence", help="Create this YAML evidence file exclusively (apply only)"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    if args.list_recipes or args.describe_recipe:
        if args.manifest or args.apply or args.evidence:
            print(
                "AEDT edit refused: recipe introspection does not accept a request, "
                "--apply, or --evidence",
                file=sys.stderr,
            )
            return 2
        try:
            result = (
                recipe_catalog()
                if args.list_recipes
                else describe_recipe(args.describe_recipe)
            )
        except RecipeRegistryError as exc:
            print(f"AEDT edit refused: {exc}", file=sys.stderr)
            return 1
        print(dump_yaml(result, sort_keys=True), end="")
        return 0
    if args.manifest is None:
        print("AEDT edit refused: a manifest or recipe request is required", file=sys.stderr)
        return 2
    if args.evidence and not args.apply:
        print("AEDT edit refused: --evidence requires --apply", file=sys.stderr)
        return 2
    try:
        if args.evidence:
            validate_yaml_target_absent(Path(args.evidence))
        if args.recipe:
            result = (
                apply_recipe_file(args.recipe, args.manifest)
                if args.apply
                else plan_recipe_file(args.recipe, args.manifest)
            )
        else:
            manifest = EditManifest.from_yaml_file(args.manifest)
            result = apply_manifest(manifest) if args.apply else plan_manifest(manifest)
        if args.evidence:
            write_yaml_create_only(Path(args.evidence), result)
        print(dump_yaml(result, sort_keys=True), end="")
    except (
        ManifestError,
        AedtDocumentError,
        AedtEditRefusal,
        RecipeRegistryError,
    ) as exc:
        print(f"AEDT edit refused: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
