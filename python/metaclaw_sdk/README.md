# MetaClaw Python SDK (`metaclaw`)

Official zero-dependency Python client, offline `.aedt` inspector, and CLI for the **MetaClaw / MetaHz** electromagnetic, HARP, RFIC, Board, Filter, Lens, and Virtual VNA runtime API.

- **GitHub**: https://github.com/baichengchen/MetaClaw
- **Website & Runtime Installer**: https://metahz.ai
- **License**: [MetaHz Community License 1.0](https://metahz.ai/license)
- **Contact**: cs@metahz.ai

## Installation

```bash
pip install metaclaw
```

## Quick Start

```python
from metaclaw import MetaClawClient, inspect_aedt

client = MetaClawClient()  # defaults to http://127.0.0.1:5000 (or METACLAW_RUNTIME_URL)

# Runtime & hardware readiness
print(client.health())
print(client.suite_status())

# EM / Antenna Studio & HARP unit-cell solver
workspace = client.em.workspace()
harp_caps = client.harp.capabilities()

# RFIC amplifier model & bound 9-port 50 GHz E/H field overlay
default_model = client.rfic.amplifier_model()
coupled_project = client.rfic.coupled_field_overlay_project(default_model["project"])
coupled_model = client.rfic.amplifier_model(coupled_project)

# Virtual VNA, Board Studio, Filter Designer, Lens Designer
vna = client.vna.analyze({"preset": "hydra6-p2-t5"})
boards = client.board.list_boards()
flt = client.filter.evaluate({"order": 3})
lens_caps = client.lens.capabilities()

# Offline .aedt inspection (no Ansys license or running runtime required)
summary = inspect_aedt("my_antenna.aedt")
print(summary.designs, summary.variables)
```

## CLI

```bash
metaclaw version
metaclaw health
metaclaw suite-status
metaclaw inspect-aedt my_antenna.aedt
```

## Environment Variables

- `METACLAW_RUNTIME_URL` — Base URL of the local MetaHz/MetaClaw Studio Runtime (default: `http://127.0.0.1:5000`).
- `METACLAW_RUNTIME_TOKEN` — Optional bearer token if the local runtime requires authentication.

## Status & Verification

- **Purpose**: Provide a zero-dependency Python client, offline `.aedt` inspector, and CLI for the local MetaClaw / MetaHz Studio Runtime HTTP APIs.
- **Works now**: `MetaClawClient` (`health`, `suite_status`, `vna`, `rfic`, `em`, `harp`, `board`, `filter`, `lens`), `inspect_aedt` / `parse_aedt_text`, and `metaclaw` CLI, published as `metaclaw 0.2.0` on PyPI via GitHub Actions Trusted Publishing (`baichengchen/MetaClaw`).
- **Entrypoints**: `python/metaclaw_sdk/pyproject.toml`, `metaclaw.client.MetaClawClient`, `metaclaw.aedt.inspect_aedt`, `metaclaw.cli:main`.
- **Outputs / evidence**: Wheel and sdist published on `https://pypi.org/project/metaclaw/`; stdlib HTTP & AEDT unit tests in `python/metaclaw_sdk/tests/test_client.py`.
- **Limitations**: Runtime methods connect to a local running MetaHz/MetaClaw runtime; does not bundle native solvers.
- **Future work / needs work**: Add live installed-runtime integration tests and streaming job-progress helpers.
- **Verification**: `PYTHONPATH=src python -m unittest discover -s tests -v` (from `python/metaclaw_sdk`).
