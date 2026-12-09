"""Command-line entry points for native-suite release and publication gating."""

from __future__ import annotations

import argparse
from metaclaw_core import yaml_io
from . import data_protocol as data
import os
from pathlib import Path
import stat
import tempfile
from typing import Any, Mapping, Sequence

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from .publication_gate import (
    build_publication_attestation,
    evaluate_publication_gate,
)
from .publication_manifest import (
    load_publication_inventory,
    read_publication_manifest,
    verify_publication_manifest,
    write_publication_manifest,
)
from .publication_suite import write_publication_suite
from .native_ingest import ingest_native_dataset


def _read_regular_file(path: Path, *, maximum_bytes: int = 16 * 1024 * 1024) -> bytes:
    if path.is_symlink():
        raise ValueError(f"symbolic-link input rejected: {path}")
    resolved = path.resolve(strict=True)
    info = resolved.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > maximum_bytes:
        raise ValueError(f"invalid input file: {path}")
    return resolved.read_bytes()


def _read_data(path: Path) -> dict[str, Any]:
    value = yaml_io.loads(_read_regular_file(path))
    if not isinstance(value, dict):
        raise ValueError(f"Structured mapping required: {path}")
    return value


def _atomic_yaml(path: Path, value: Mapping[str, Any]) -> None:
    data.write(path, value)

def _load_private_key(path: Path) -> Ed25519PrivateKey:
    key = serialization.load_pem_private_key(_read_regular_file(path), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("an Ed25519 private key is required")
    return key


def _load_public_key(path: Path) -> Ed25519PublicKey:
    key = serialization.load_pem_public_key(_read_regular_file(path))
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError("an Ed25519 public key is required")
    return key


def _key_binding(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("trusted key must use key_id=path")
    key_id, path = value.split("=", 1)
    if not key_id or not path:
        raise argparse.ArgumentTypeError("trusted key must use key_id=path")
    return key_id, Path(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    suite = commands.add_parser("build-suite")
    suite.add_argument("--public", type=Path, required=True)
    suite.add_argument("--private", type=Path, required=True)
    suite.add_argument("--evaluator-seed-file", type=Path, required=True)

    sign = commands.add_parser("sign-report")
    sign.add_argument("--report", type=Path, required=True)
    sign.add_argument("--private-key", type=Path, required=True)
    sign.add_argument("--evidence-manifest", type=Path, required=True)
    sign.add_argument("--evaluator-id", required=True)
    sign.add_argument("--key-id", required=True)
    sign.add_argument("--output", type=Path, required=True)

    gate = commands.add_parser("gate")
    gate.add_argument("--report", type=Path, required=True)
    gate.add_argument("--attestation", type=Path)
    gate.add_argument("--trusted-key", type=_key_binding, action="append", default=[])
    gate.add_argument("--output", type=Path)

    ingest = commands.add_parser("ingest-native")
    ingest.add_argument("--manifest", type=Path, required=True)
    ingest.add_argument("--public-root", type=Path, required=True)
    ingest.add_argument("--private-root", type=Path, required=True)
    ingest.add_argument("--release-id", required=True)

    manifest_build = commands.add_parser("build-publication-manifest")
    manifest_build.add_argument("--inventory", type=Path, required=True)
    manifest_build.add_argument("--root", type=Path, required=True)
    manifest_build.add_argument("--output", type=Path, required=True)

    manifest_verify = commands.add_parser("verify-publication-manifest")
    manifest_verify.add_argument("--manifest", type=Path, required=True)
    manifest_verify.add_argument("--root", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "build-suite":
        seed = _read_regular_file(args.evaluator_seed_file, maximum_bytes=4096).decode("utf-8").strip()
        validation = write_publication_suite(args.public, args.private, evaluator_seed=seed)
        print(yaml_io.dumps(validation, sort_keys=True))
        return 0
    if args.command == "sign-report":
        report = _read_data(args.report)
        evidence = _read_data(args.evidence_manifest)
        attestation = build_publication_attestation(
            report,
            evaluator_id=args.evaluator_id,
            key_id=args.key_id,
            private_key=_load_private_key(args.private_key),
            evidence_sha256_by_kind=evidence,
        )
        _atomic_yaml(args.output, attestation)
        print(yaml_io.dumps({"output": str(args.output.resolve()), "key_id": args.key_id}, sort_keys=True))
        return 0
    if args.command == "ingest-native":
        result = ingest_native_dataset(
            args.manifest,
            public_root=args.public_root,
            private_root=args.private_root,
            release_id=args.release_id,
        )
        print(yaml_io.dumps(result, sort_keys=True))
        return 0
    if args.command == "build-publication-manifest":
        inventory = load_publication_inventory(args.inventory)
        manifest = write_publication_manifest(
            args.output,
            args.root,
            release_id=inventory["release_id"],
            items=inventory["items"],
        )
        print(
            yaml_io.dumps(
                {
                    "schema": manifest["schema"],
                    "output": str(args.output.resolve()),
                    "manifest_sha256": manifest["manifest_sha256"],
                    "item_count": manifest["item_count"],
                    "scope": manifest["scope"],
                },
                sort_keys=True,
            )
        )
        return 0
    if args.command == "verify-publication-manifest":
        result = verify_publication_manifest(
            read_publication_manifest(args.manifest),
            args.root,
        )
        print(yaml_io.dumps(result, sort_keys=True))
        return 0 if result["valid"] else 2
    report = _read_data(args.report)
    attestation = _read_data(args.attestation) if args.attestation else None
    trusted = {key_id: _load_public_key(path) for key_id, path in args.trusted_key}
    result = evaluate_publication_gate(
        report,
        attestation=attestation,
        trusted_public_keys=trusted,
    )
    if args.output:
        _atomic_yaml(args.output, result)
    print(yaml_io.dumps(result, sort_keys=True))
    return 0 if result["result_publication_authorized"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
