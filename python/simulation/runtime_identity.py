"""Standard-library WebUI runtime identity shared with the Node bridge."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Iterable


WEBUI_RUNTIME_CONTRACT = "metaclaw.webui-runtime/1"
WEBUI_RUNTIME_STATIC_FILES = (
    "app.py",
    "canonical_gateway.py",
    "engine_ids.yaml",
    "static/control-auth.js",
)


def webui_runtime_relative_paths(root: Path) -> list[str]:
    template_files = [
        f"templates/{path.name}" for path in (root / "templates").glob("*.html")
    ]
    return sorted([*WEBUI_RUNTIME_STATIC_FILES, *template_files])


def compute_webui_runtime_fingerprint(root: Path) -> str:
    digest = hashlib.sha256()
    digest.update(f"{WEBUI_RUNTIME_CONTRACT}\n".encode("utf-8"))
    for relative_path in webui_runtime_relative_paths(root):
        content = (root / Path(relative_path)).read_bytes()
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(len(content)).encode("ascii"))
        digest.update(b"\0")
        digest.update(content)
        digest.update(b"\n")
    return digest.hexdigest()


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the MetaClaw WebUI runtime fingerprint.")
    parser.add_argument("root", nargs="?", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args(list(argv) if argv is not None else None)
    print(compute_webui_runtime_fingerprint(Path(args.root).resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
