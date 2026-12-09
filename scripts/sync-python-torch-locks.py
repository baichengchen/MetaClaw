#!/usr/bin/env python3
"""Generate CUDA wheel locks/SBOMs from the unified CPU lock and build matrix.

This is an offline, deterministic substitution of the reviewed torch and
torchvision wheels. It does not resolve, download, install, or execute packages.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json as external_json  # CycloneDX/pip/npm required interchange.
import re
import sys
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

import python_supply_chain as supply_chain
try:
    from scripts.yaml_data import loads
except ImportError:
    from yaml_data import loads


ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "src/installer/online/torch-builds.yaml"
LOCKS = ROOT / "python/simulation/locks"
BASE_LOCK = LOCKS / "requirements-win-py311.lock"
BASE_SBOM = LOCKS / "metaclaw-python-win-py311.cdx.json"
PACKAGES = ("torch", "torchvision")


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def package_build(build: dict, name: str) -> dict:
    return build if name == "torch" else build[name]


def checked_wheel(build: dict, name: str, variant: str) -> tuple[str, str]:
    package = package_build(build, name)
    version, wheel = package["version"], package["wheel"]
    expected_suffix = "" if variant == "cpu" else f"+{variant}"
    if not re.fullmatch(r"\d+\.\d+\.\d+" + re.escape(expected_suffix), version):
        raise ValueError(f"Invalid {variant} {name} version")
    if not re.fullmatch(r"[a-f0-9]{64}", wheel["sha256"]):
        raise ValueError(f"Invalid {variant} {name} wheel hash")
    url = urlparse(wheel["url"])
    expected_host = "files.pythonhosted.org" if variant == "cpu" else "download.pytorch.org"
    filename = f"{name}-{version}-cp311-cp311-win_amd64.whl"
    if url.scheme != "https" or url.hostname != expected_host or url.username or url.password:
        raise ValueError(f"Unexpected {variant} {name} wheel origin")
    if not unquote(url.path).endswith("/" + filename) or url.query or url.fragment:
        raise ValueError(f"Unexpected {variant} {name} wheel identity")
    if variant != "cpu" and not url.path.startswith(f"/whl/{variant}/"):
        raise ValueError(f"Unexpected {variant} {name} wheel channel")
    return version, wheel["sha256"]


def generate() -> dict[Path, bytes]:
    matrix_bytes = MATRIX.read_bytes()
    matrix = loads(matrix_bytes)
    if matrix["schema"] != "metaclaw.windows-torch-builds/1" or matrix["python"] != "cp311" or matrix["platform"] != "win_amd64":
        raise ValueError("Unexpected Windows Torch build matrix contract")
    builds = matrix["builds"]
    variants = sorted(name for name in builds if name != "cpu")
    if "cpu" not in builds or not variants or any(not re.fullmatch(r"cu\d{3}", name) for name in variants):
        raise ValueError("Unexpected Torch build variants")
    base_bytes = BASE_LOCK.read_bytes()
    base = base_bytes.decode("utf-8")
    if "\r" in base or not base.endswith("\n"):
        raise ValueError("The canonical lock must use LF and one final newline")
    base_bom = external_json.loads(BASE_SBOM.read_text(encoding="utf-8"))
    properties = {p["name"]: p["value"] for p in base_bom["metadata"]["component"]["properties"]}
    if properties["metaclaw:lock:sha256"] != digest(base_bytes):
        raise ValueError("The canonical SBOM is stale")
    if any(re.match(r"--(?:extra-)?index-url(?:\s|=)", line) for line in base.splitlines()):
        raise ValueError("The canonical CPU lock must not override indexes")
    cpu_lines = {}
    for name in PACKAGES:
        version, wheel_hash = checked_wheel(builds["cpu"], name, "cpu")
        expected = f"{name}=={version} --hash=sha256:{wheel_hash}"
        actual = [line for line in base.splitlines() if re.match(rf"{name}(?:\s|[=<>!~@\[])", line, re.I)]
        if actual != [expected]:
            raise ValueError(f"The canonical {name} lock does not match the build matrix")
        cpu_lines[name] = expected
    outputs = {}
    for variant in variants:
        build = builds[variant]
        if build["indexUrl"] != f"https://download.pytorch.org/whl/{variant}":
            raise ValueError(f"Unexpected {variant} index")
        replacements, versions, hashes = {}, {}, {}
        for name in PACKAGES:
            version, wheel_hash = checked_wheel(build, name, variant)
            versions[name], hashes[name] = version, wheel_hash
            replacements[cpu_lines[name]] = f"{name}=={version} --hash=sha256:{wheel_hash}"
        lines = [
            f"# PyTorch variant: {variant}; official Windows CPython 3.11 wheel.",
            f"--extra-index-url {build['indexUrl']}",
            *[replacements.get(line, line) for line in base.split("\n")],
        ]
        lock = "\n".join(lines).encode("utf-8")
        bom = copy.deepcopy(base_bom)
        refs = {}
        found = set()
        for component in bom["components"]:
            name = component["name"].lower().replace("_", "-")
            if name not in PACKAGES:
                continue
            if name in found:
                raise ValueError(f"Duplicate {name} SBOM component")
            found.add(name)
            old_ref = component["bom-ref"]
            new_ref = f"pkg:pypi/{name}@{quote(versions[name], safe='.-_~')}"
            refs[old_ref] = new_ref
            component.update({"bom-ref": new_ref, "purl": new_ref, "version": versions[name], "hashes": [{"alg": "SHA-256", "content": hashes[name]}]})
        if found != set(PACKAGES):
            raise ValueError("The canonical SBOM is missing Torch components")
        for dependency in bom["dependencies"]:
            dependency["ref"] = refs.get(dependency["ref"], dependency["ref"])
            dependency["dependsOn"] = sorted(refs.get(ref, ref) for ref in dependency["dependsOn"])
        props = bom["metadata"]["component"]["properties"]
        for prop in props:
            if prop["name"] == "metaclaw:lock:sha256":
                prop["value"] = digest(lock)
        props.extend([
            {"name": "metaclaw:torch:variant", "value": variant},
            {"name": "metaclaw:torch:base-lock:sha256", "value": digest(base_bytes)},
            {"name": "metaclaw:input:src/installer/online/torch-builds.yaml:sha256", "value": digest(matrix_bytes)},
        ])
        outputs[LOCKS / f"requirements-win-py311-{variant}.lock"] = lock
        outputs[LOCKS / f"metaclaw-python-win-py311-{variant}.cdx.json"] = (external_json.dumps(bom, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if a generated lock or SBOM is stale")
    args = parser.parse_args()
    try:
        outputs = generate()
        stale = []
        for path, payload in outputs.items():
            if args.check:
                if not path.is_file() or path.read_bytes() != payload:
                    stale.append(path.relative_to(ROOT).as_posix())
            elif not path.is_file() or path.read_bytes() != payload:
                supply_chain._atomic_write_text(path, payload.decode("utf-8"))
                if path.suffix == ".lock":
                    print(f"Updated {path.name}")
        if stale:
            raise ValueError("Stale Torch lock artifacts: " + ", ".join(stale))
        return 0
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(f"sync-python-torch-locks: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
