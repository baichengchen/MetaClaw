# MetaClaw / MetaHz

![MetaClaw banner](imgs/Banner.png)

[![Website](https://img.shields.io/badge/Website-metahz.ai-076b67)](https://metahz.ai)
[![PyPI](https://img.shields.io/pypi/v/metaclaw?color=126b9d)](https://pypi.org/project/metaclaw/)
[![License](https://img.shields.io/badge/License-MetaHz%20Community%201.0-536472)](https://metahz.ai/license)

**MetaClaw / MetaHz** is an electromagnetic, RFIC, antenna, PCB, filter, lens, and Virtual VNA simulation and design platform pairing a **Rust + CUDA HARP solver & local runtime** with web Studios at **[metahz.ai](https://metahz.ai)** and an official Python SDK on **[PyPI (`metaclaw`)](https://pypi.org/project/metaclaw/)**.

## System Architecture

![MetaClaw 5-tier system architecture](imgs/system-architecture.svg)

## Highlights

- **HARP Electromagnetic Solver (`rust/metaclaw-harp`, `rust/metaclaw-cuda`)**: GPU-accelerated FP64 Yee / conformal / CPML FDTD solver with L2-cache-aware auto-scheduling for RTX 5090 / A6000 GPUs.
- **MetaHz Web Studios (live at [metahz.ai](https://metahz.ai))**:
  - **EM & Antenna Studio (`/em`)**: 3D placement, HARP single-design evaluation & ADO discovery, smart-glasses body-loading workbench.
  - **RFIC & Board Studio (`/rfic`, `/board`)**: Schematic, KiCad WASM board editor, Rust RF math, and 9-port 50 GHz E/H physical field overlay.
  - **Virtual VNA (`/vna`)**: S-parameter traces, markers, TDR, limit masks, and Touchstone `.s1p`/`.s2p` export.
  - **Filter Studio, Lens Designer, Unit Cell & Learning Studio**.
- **MCWorld Community Hub (`sites/mcworld/`)**: Shared parts library and simulation community.
- **Python SDK & CLI (`python/metaclaw_sdk/`, `pip install metaclaw`)**: Zero-dependency Python client for the local Studio Runtime plus offline `.aedt` project inspection.

## Quick Start (Python SDK)

```bash
pip install metaclaw
```

```python
from metaclaw import MetaClawClient, inspect_aedt

client = MetaClawClient()  # connects to local MetaHz runtime (http://127.0.0.1:5000)

print(client.health())
print(client.em.workspace())
print(client.vna.analyze({"preset": "hydra6-p2-t5"}))

# Offline Ansys .aedt project summary (no license or runtime needed)
summary = inspect_aedt("my_antenna.aedt")
print(summary.designs, summary.variables)
```

## Repository Layout

| Path | Description |
| :--- | :--- |
| `rust/` | Rust HARP solver, CUDA kernels, RF arithmetic, circuit/amplifier services, and local Studio Runtime host |
| `sites/mcworld/` | MCWorld community hub (Cloudflare Worker + D1 + R2) |
| `python/metaclaw_sdk/` | Official `metaclaw` Python SDK & CLI published on PyPI |
| `python/metaclaw_hfss/` | Solver-neutral HFSS `.aedt` text-project tools and geometry guards |
| `python/` | Core contracts, board helpers, and solver integration utilities |

> **Scope note:** This public source repository omits the private `demos/` folder, private scientific evidence, native commercial solver project files, deployment credentials, and unreviewed assets.

## License & Contact

- **License**: [MetaHz Community License 1.0](LICENSE) (also published at [metahz.ai/license](https://metahz.ai/license))
- **Contact**: [cs@metahz.ai](mailto:cs@metahz.ai)

## Code Signing Policy

Free code signing provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/). See [CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md) and [LICENSE](LICENSE) (Apache-2.0).
