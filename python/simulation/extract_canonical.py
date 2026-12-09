"""Command-line entry point for deterministic HFSS canonical extraction."""

from __future__ import annotations

import argparse
from metaclaw_core import yaml_io
import os
import shutil
import sys
from pathlib import Path
from typing import Sequence

from simir.skill_converter import (
    CanonicalExtractionError,
    REPO_ROOT,
    extract_hfss_skill,
    validate_canonical_extraction,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract one production MetaClaw HFSS skill directly into a validated SimIR bundle."
    )
    parser.add_argument(
        "--skill",
        required=True,
        help="Skill key (for python/simulation/skills/<key>.yaml) or an explicit repository-relative profile import path.",
    )
    parser.add_argument(
        "--created-at",
        required=True,
        help="Explicit RFC 3339 extraction time, for example 2026-07-13T00:00:00Z.",
    )
    parser.add_argument(
        "--output",
        help="Repository-relative bundle path. Defaults to src/agents/ir/canonical/<key>.canonical-extraction.yaml.",
    )
    parser.add_argument(
        "--simir-output",
        help="Repository-relative SimIR sidecar path. Defaults beside the bundle as <key>.simir.yaml.",
    )
    parser.add_argument(
        "--repo-root",
        default=str(REPO_ROOT),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate and hash without writing an artifact.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.repo_root).resolve()
    source = _resolve_skill_argument(args.skill)
    try:
        bundle = extract_hfss_skill(source, created_at=args.created_at, repo_root=root)
        errors = validate_canonical_extraction(bundle)
        if errors:
            raise CanonicalExtractionError("bundle validation failed: " + "; ".join(errors))
        skill_key = bundle["source"]["skill_key"]
        bundle_output = _resolve_output(
            root,
            args.output or f"src/agents/ir/canonical/{skill_key}.canonical-extraction.yaml",
            argument="--output",
        )
        simir_default = bundle_output.with_name(f"{skill_key}.simir.yaml")
        simir_output = _resolve_output(
            root,
            args.simir_output or str(simir_default),
            argument="--simir-output",
        )
        if bundle_output == simir_output:
            raise CanonicalExtractionError("bundle and SimIR output paths must be different")
        if not args.check:
            _atomic_write_artifacts(bundle_output, simir_output, bundle, root)
    except (CanonicalExtractionError, OSError) as exc:
        print(f"canonical extraction failed: {exc}", file=sys.stderr)
        return 2

    adapter = bundle["validation"]["hfss_adapter"]
    summary = {
        "status": "validated" if args.check else "written",
        "skill_key": bundle["source"]["skill_key"],
        "source": bundle["source"]["path"],
        "canonical_sha256": bundle["canonical"]["sha256"],
        "simir_semantic_sha256": bundle["simir"]["semantic_sha256"],
        "content_sha256": bundle["metadata"]["content_sha256"],
        "hfss_compatible": adapter["compatible"],
        "hfss_compatibility_status": adapter["compatibility_status"],
        "adapter_loss_count": len(adapter["losses"]),
        "adapter_severity_counts": adapter["severity_counts"],
        "adapter_warning_codes": [
            loss["code"] for loss in adapter["losses"] if loss["severity"] == "warning"
        ],
        "extraction_status": bundle["validation"]["extraction"]["status"],
        "extraction_loss_count": len(bundle["validation"]["extraction"]["losses"]),
        "extraction_loss_codes": [
            loss["code"] for loss in bundle["validation"]["extraction"]["losses"]
        ],
        "bundle_output": bundle_output.relative_to(root).as_posix(),
        "simir_output": simir_output.relative_to(root).as_posix(),
    }
    print(yaml_io.dumps(summary, sort_keys=True), end="")
    return 0


def _resolve_skill_argument(value: str) -> str:
    candidate = value.strip()
    if not candidate:
        raise CanonicalExtractionError("--skill must not be empty")
    if "/" not in candidate and "\\" not in candidate and not candidate.lower().endswith((".json", ".yaml", ".yml")):
        return f"python/simulation/skills/{candidate}.yaml"
    return candidate.replace("\\", "/")


def _resolve_output(root: Path, value: str, *, argument: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    resolved = path.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise CanonicalExtractionError(f"{argument} must remain inside the repository") from exc
    if resolved.suffix.lower() != ".yaml":
        raise CanonicalExtractionError(f"{argument} must name a .yaml file")
    return resolved


def _atomic_write_artifacts(bundle_path: Path, simir_path: Path, bundle: dict, root: Path) -> None:
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    simir_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = root / "tmp" / "canonical-extraction"
    temp_dir.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}-{bundle['metadata']['content_sha256'][:12]}"
    staged_bundle = temp_dir / f"{token}-bundle.tmp"
    staged_simir = temp_dir / f"{token}-simir.tmp"
    payloads = {
        staged_bundle: yaml_io.dumps(bundle, sort_keys=True),
        staged_simir: yaml_io.dumps(bundle["simir"]["document"], sort_keys=True),
    }
    targets = [(simir_path, staged_simir), (bundle_path, staged_bundle)]
    backups: dict[Path, Path] = {}
    published: list[Path] = []
    try:
        for staged, payload in payloads.items():
            staged.write_text(payload, encoding="utf-8", newline="\n")
            yaml_io.read_yaml(staged)
        for index, (target, staged) in enumerate(targets):
            if target.exists():
                backup = temp_dir / f"{token}-{index}.backup"
                shutil.copy2(target, backup)
                backups[target] = backup
            staged.replace(target)
            published.append(target)
    except Exception:
        for target in reversed(published):
            backup = backups.get(target)
            if backup is not None and backup.exists():
                backup.replace(target)
            else:
                target.unlink(missing_ok=True)
        raise
    finally:
        for staged in payloads:
            staged.unlink(missing_ok=True)
        for backup in backups.values():
            backup.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
