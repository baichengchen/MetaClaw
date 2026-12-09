"""Export the configurator page as a static bundle for hosting on another origin.

The runtime serves ``/configurator`` itself for local use.  This tool writes the
same page, minus the per-response CSP nonce slots, into a directory that any
static host can serve (Cloudflare Pages, S3, an internal web server).  The
exported page talks to the runtime over HTTP from the browser, which the
runtime allows only for origins listed in ``METACLAW_CONFIGURATOR_ORIGINS`` and
only after a one-time pairing.

Usage::

    python export_configurator.py --out dist/configurator

Exporting is not a deployment and does not change what the runtime permits.
"""

from __future__ import annotations

import argparse
import hashlib
from html import escape
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The documented file entrypoint is also used from the staged site's cwd.
# Resolve only the sibling canonical package, independently of caller PYTHONPATH.
if not __package__ and str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from metaclaw_core import yaml_io

TEMPLATE = HERE / "templates" / "configurator.html"
STATIC = HERE / "static"
NONCE_SLOT = ' nonce="{{ csp_nonce }}"'
CHARSET_TAG = '<meta charset="UTF-8">'
HOSTED_MODE_TAG = '<meta name="metaclaw-configurator-mode" content="hosted">'
STATIC_ASSETS = (
    Path("metahz-theme.css"),
    Path("metahz-runtime-theme.css"),
    Path("metaclaw-nav.css"),
    Path("metaclaw-nav.js"),
    Path("control-auth.js"),
    Path("yaml-data.js"),
    Path("runtime-release.js"),
    Path("runtime-compatibility.js"),
    Path("simulation-planner-core.js"),
    Path("simulation-planner.js"),
    Path("simulation-planner.css"),
    Path("runtime-suite-models.js"),
    Path("runtime-setup.js"),
    Path("runtime-remote-llm.js"),
)


class ExportError(RuntimeError):
    """Raised when the configurator template cannot be exported safely."""


def public_skill_catalog() -> list[dict]:
    """Only public profile identity/scope; never embed solver defaults or paths."""
    result = []
    for path in sorted((HERE / "skills").glob("*.yaml")):
        data = yaml_io.read_yaml(path, max_bytes=1024 * 1024)
        if (data.get("catalog_schema_version") != "metaclaw.runtime-skill-profile/1.0"
                or data.get("key") != path.stem):
            continue
        result.append({
            "key": path.stem, "label": str(data.get("label") or path.stem)[:200],
            "description": str(data.get("description") or "")[:1200],
            "engine": str(data.get("engine") or "")[:80],
            "implemented": data.get("implemented") is True,
            "ui_enabled": data.get("ui_enabled") is True,
            "catalog_source": "bundled_snapshot",
        })
    return result


def render_static_page(source: str) -> str:
    """Return the template as a self-contained static page."""

    if NONCE_SLOT not in source:
        raise ExportError("configurator.html no longer carries the CSP nonce slot it must be exported from.")
    page = source.replace(NONCE_SLOT, "")
    catalog = escape(yaml_io.dumps(public_skill_catalog()), quote=False)
    marker = '<pre id="simulation-skill-catalog" hidden>[]</pre>'
    if page.count(marker) != 1:
        raise ExportError("Expected exactly one inert YAML catalog slot")
    page = page.replace(marker, '<pre id="simulation-skill-catalog" hidden>' + catalog + '</pre>')
    leftover = re.search(r"\{[{%#]", page)
    if leftover:
        raise ExportError("configurator.html contains template syntax beyond the CSP nonce slots; refusing to export.")
    page = re.sub(r'(src|href)="/static/', r'\1="./static/', page)
    # Pages caches ordinary static filenames for hours. Bind every shipped
    # asset URL to its content so returning visitors receive the same release
    # as the HTML, including authentication/navigation fixes.
    for asset in STATIC_ASSETS:
        version = hashlib.sha256((STATIC / asset).read_bytes()).hexdigest()[:16]
        page = page.replace('"./static/' + asset.as_posix() + '"',
                            '"./static/' + asset.as_posix() + '?v=' + version + '"')
    if CHARSET_TAG not in page:
        raise ExportError("configurator.html is missing its charset meta tag; refusing to export.")
    # The page decides between same-origin and paired cross-origin transport
    # from this tag, so a hosted copy on another loopback port still pairs.
    page = page.replace(CHARSET_TAG, CHARSET_TAG + "\n" + HOSTED_MODE_TAG, 1)
    return page


def export(out_dir: Path) -> list[Path]:
    """Write the static page and the assets it references; return written paths."""

    source = TEMPLATE.read_text(encoding="utf-8")
    page = render_static_page(source)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    index = out_dir / "index.html"
    index.write_text(page, encoding="utf-8", newline="\n")
    written.append(index)
    for asset in STATIC_ASSETS:
        target = out_dir / "static" / asset
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(STATIC / asset, target)
        written.append(target)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="output directory for the static bundle")
    args = parser.parse_args(argv)
    try:
        written = export(args.out.resolve())
    except (ExportError, OSError) as exc:
        print(f"export failed: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(path)
    print(
        "Serve this directory over HTTPS, then set METACLAW_CONFIGURATOR_ORIGINS to that origin "
        "on the runtime and restart it. The hosted page pairs with the code the runtime prints.",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
