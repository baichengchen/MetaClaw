# MetaClaw / MetaHz

![MetaClaw banner](imgs/Banner.png)

[![Website](https://img.shields.io/badge/Website-metahz.ai-076b67)](https://metahz.ai)
[![PyPI](https://img.shields.io/pypi/v/metaclaw?color=126b9d)](https://pypi.org/project/metaclaw/)
[![License](https://img.shields.io/badge/License-MetaHz%20Community%201.0-536472)](https://metahz.ai/license)

**MetaClaw / MetaHz** is an electromagnetic, RFIC, antenna, PCB, filter, lens, and Virtual VNA simulation and design platform pairing a **Rust + CUDA HARP solver & local runtime** with a web Studio at **[metahz.ai](https://metahz.ai)** and an official Python SDK on **[PyPI (`metaclaw`)](https://pypi.org/project/metaclaw/)**.

## System Architecture

```mermaid
flowchart TD
    subgraph T1["Tier 1 · User Interfaces, Design Studios & MCWorld (metahz.ai · mcworld.metahz.ai)"]
        UI1["EM & Antenna Studio (/em)"]
        UI2["RFIC & Board Studio (/rfic, /board)"]
        UI3["Virtual VNA (/vna)"]
        UI4["Filter, Lens, Unit-Cell & Learning"]
        UI5["MCWorld Community Hub (Cloudflare Worker + D1 + R2)"]
    end

    subgraph T2["Tier 2 · Control Plane, Rust Runtime Host & Python API"]
        RT["Rust HTTP Runtime Host (rust/metaclaw-runtime)"]
        SDK["Python SDK & CLI (pip install metaclaw · python/metaclaw_sdk)"]
        AI["AI Design Assistants & Orchestration (rust/metaclaw-rfdesign)"]
    end

    subgraph T3["Tier 3 · Native Simulation Solvers, CAD & Board Core"]
        HARP["MetaHz HARP Single Solver (CPU / CUDA Yee, Conformal, CPML)"]
        FEM["Rust FEM, RF Circuit & Amplifier Field Overlay (metaclaw-amplifier)"]
        CAD["Shared BRep CAD, Unified Materials & KiCad Board Core"]
    end

    subgraph T4["Tier 4 · Commercial / External Solver Bridges"]
        HFSS["HFSS Text-Project & Geometry Tools (python/metaclaw_hfss)"]
        EXT["RIS Coverage (Sionna) & OpenEMS Bridges"]
    end

    subgraph T5["Tier 5 · Delivery & Release Pipeline"]
        REL["Windows Online Installer (R2) · Cloudflare Pages · PyPI Trusted Publishing"]
    end

    T1 -->|"HTTPS / CORS / Loopback Pairing"| T2
    SDK -->|"HTTP JSON API (127.0.0.1:5000)"| RT
    T2 -->|"JSON-lines IPC · Owned Workers"| T3
    T2 -->|"STEP / AEDT / KiCad CLI"| T4
    T5 -->|"Verified Releases"| T1
    T5 -->|"Suite & Wheel Builds"| T2
```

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

> **Scope note:** This public source repository omits the private `demos/` folder, private scientific evidence, native commercial solver project files, deployment credentials, and unreviewed assets. To configure optional account sign-in when building the Studio, supply your own Firebase web API key via `VITE_FIREBASE_API_KEY`.

## License & Contact

- **License**: [MetaHz Community License 1.0](LICENSE) (also published at [metahz.ai/license](https://metahz.ai/license))
- **Contact**: [cs@metahz.ai](mailto:cs@metahz.ai)