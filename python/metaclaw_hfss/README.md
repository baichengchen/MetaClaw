# metaclaw_hfss — canonical HFSS adapter (Phase 1)

## Purpose

One package for working with HFSS projects: read and edit `.aedt` text without
AEDT, diagnose and repair projects, create parametric projects, and run AEDT
behind one guarded interface. It is the intended single owner of these jobs;
existing modules (`simulation/adapters/hfss_adapter_v2.py`,
`metaclaw_core/aedt_edit`, `metaclaw_solvers/aedt_templates`) are unchanged and
their migration is tracked separately.

The Phase 1 text tools and engine have **structural/static evidence**. The
ingestion, filter-pair, batch and campaign subpackages document their own native prerequisites
and retained evidence.

## Works now

This selection includes the Phase 1 text tools. Additional worker and campaign packages and native evidence belong to the full project.

| Layer | Module | What it does |
|---|---|---|
| 1 | `aedt_doc.py` | Lossless `$begin`/`$end` block tree. `AedtDocument.parse(text).to_text() == text` for every character, including CRLF, blank lines, `$begin_cdata$` regions and backslash-continued blobs. `inspect()` lists AEDT version, designs and solution type, variables, materials, objects (material, `SolveInside`, model/non-model), boundaries, ports, setups and sweeps. Mutations: `set_variable`, `add_variable`, `set_material`, `add_material`, `set_object_model_flag`, `upsert_setup`, `upsert_sweep`. |
| 2 | `diagnose.py`, `repair.py` | `diagnose_project` returns a `DiagnosticReport` of issues with severity, code and a text-repairable / needs-AEDT classification. `plan_repairs` and `apply_text_repairs` apply the deterministic text fixes and return a `RepairReceipt`. |
| 3 | `create.py` | `create_patch_antenna_project`, `create_cavity_filter_project`, `create_unit_cell_project`, `create_from_scene_spec` write text projects; `emit_pyaedt_script` writes a PyAEDT script that builds the same scene through the AEDT kernel. |
| 4 | `engine.py` | `HfssEngineConfig`, `preflight_aedt_environment`, `acquire_hfss_lease`, `allocate_scratch`, `build_batch_command`, `run_managed_process`, `parse_touchstone_export`. |
| 5 | `adapter.py`, `cli.py` | `HfssAdapter` facade and the `python -m metaclaw_hfss` command. |

Diagnostic codes:

| Code | Severity | Fix |
|---|---|---|
| `FILE_MISSING`, `EMPTY_PROJECT`, `CORRUPT_PROJECT` | error | caller |
| `LEGACY_HFSS_PROJECT` (`.hfss`, convert in AEDT 2025 R2) | error | AEDT |
| `MISSING_DESIGN`, `DUPLICATE_DESIGN`, `MISSING_GEOMETRY` | error | AEDT |
| `MISSING_EXCITATION`, `MISSING_RADIATION_BOUNDARY` | error | AEDT |
| `NO_OPEN_BOUNDARY` | warning | AEDT |
| `UNDEFINED_MATERIAL` | error | text for the standard materials in `materials.py`, otherwise caller |
| `MISSING_SETUP` | error | text for driven designs when a frequency is known, otherwise caller or AEDT |
| `MISSING_SWEEP` | warning | text |
| `INVALID_SWEEP_RANGE` | error | text |
| `INVALID_SETUP_FREQUENCY`, `VARIABLE_EMPTY`, `VARIABLE_UNBALANCED` | error | caller |
| `VARIABLE_FORMAT`, `UNDEFINED_VARIABLE_REFERENCE`, `UNKNOWN_SOLUTION_TYPE`, `PROJECT_LOCKED` | warning | text for `VARIABLE_FORMAT`, otherwise caller |
| `STL_BUDGET_EXCEEDED`, `STL_INVALID`, `STL_PREFLIGHT_UNAVAILABLE` | error | caller |
| `KERNEL_GEOMETRY`, `ENCRYPTED_PROJECT` | info | AEDT |
| `NOT_NATIVE_SAVED`, `SWEEP_RANGE_NOT_LITERAL`, `STL_WITHIN_BUDGET` | info | none |

`MISSING_RADIATION_BOUNDARY` is raised when the design has an air region or a
far-field setup but no Radiation, PML or FE-BI boundary. Closed wave-port
structures and periodic cells do not need one and are not flagged.

The STL check uses the shared guard in
`simulation/adapters/hfss_construction/mesh_preflight.py` (20,000-triangle
budget), loaded by file so the heavy `simulation.adapters` package is not
imported.

Fail-closed rules:

- Mutations raise `RequiresAedtEngine` for an encrypted project, an operand
  object, an anisotropic or frequency-dependent material property, a
  non-driven setup, and a new setup in a design that is not driven.
- `AedtDocument.save` writes atomically and refuses an existing target, a
  project with a `.aedt.lock`, and a target with an `.aedtresults` folder
  (stored solutions would describe a different model).
- Repair never guesses the adaptive frequency of a missing setup. It uses the
  caller's value or a design variable that holds a frequency literal; with
  neither, the issue is returned under `requires_input`.
- `preflight_aedt_environment` fails on a missing executable, no license
  variable, an unusable scratch root, a running `ansysedt`, or a held lease.
  It reports which license variables are set and never their values.
- `run_managed_process` needs a held lease, an argument list and a finite
  timeout, never uses a shell, and kills the process tree on timeout.

## Entrypoints

```python
from metaclaw_hfss import AedtDocument, diagnose_project, apply_text_repairs, create_patch_antenna_project

doc = AedtDocument.load("project.aedt")
doc.set_variable(None, "patch_l", "28mm")        # None selects the only design
doc.upsert_sweep(None, "Setup1", "Sweep1", 2.2, 2.7, 101)
doc.save("project_edit.aedt")

report = diagnose_project("project.aedt", stl_paths=["part.stl"])
receipt = apply_text_repairs(doc, default_freq_ghz=2.45)
create_patch_antenna_project("patch.aedt", freq_ghz=2.45)
```

```text
python -m metaclaw_hfss inspect  PROJECT [--json]
python -m metaclaw_hfss diagnose PROJECT [--stl FILE ...] [--json]
python -m metaclaw_hfss repair   PROJECT --output OUT [--freq-ghz F] [--force] [--json]
python -m metaclaw_hfss create   patch|cavity|unitcell|scene --output OUT [--freq-ghz F] [--spec JSON] [--emit-script PY] [--force] [--json]
python -m metaclaw_hfss set-var  PROJECT NAME VALUE --output OUT [--design D] [--add] [--force] [--json]
```

Run from `python/` (or with `python/` on `PYTHONPATH`). Exit codes: 0 success,
1 the project still has errors, 2 the request failed. `repair` and `set-var`
always write a new file.

Scene files use schema `metaclaw.hfss-scene/1`: `design`, `solution_type`
(`DrivenModal` or `DrivenTerminal`), `units`, `variables`, `materials`,
`objects` (`box`, `rectangle`, `cylinder`), `boundaries` (`radiation`,
`perfect_e`, `perfect_h`, `lumped_port`, `wave_port`, `lattice_pair`,
`floquet_port`), `setup`, `sweep`. `patch_antenna_scene()` and the other
template functions return complete examples.

## Outputs and evidence

- `DiagnosticReport.to_dict()`, `RepairPlan.to_dict()`, `RepairReceipt.to_dict()`
  and `PreflightResult.to_dict()` are JSON-serializable. A receipt carries
  `evidence_level: "structural"` and a real-clock `completed_at` timestamp with
  milliseconds and timezone.
- Byte-identical round trip is verified on 11 `.aedt` files tracked in this
  repository (AEDT 2024 R2 saves of 188 kB to 343 kB, native fragments with
  CRLF line ends, and small hand-authored files).
- Member names and keywords used by the emitted PyAEDT script were checked
  against the installed PyAEDT 1.0.1 signatures by import only.

## Limitations

- The Phase 1 text-project creator and engine have only offline evidence. Text projects
  from `create.py` carry no kernel identity (`NOT_NATIVE_SAVED`); whether AEDT
  2025 R2 opens them is not established. `emit_pyaedt_script` is the route to a
  kernel-built project, and that script has not been executed either.
- Template dimensions come from closed-form formulas (transmission-line patch
  model, half-guide-wavelength cavities with equal irises, half-wavelength
  cell). They are starting points, not tuned or synthesized designs.
- Text boundaries are assigned to whole objects. The unit-cell text project
  uses wall and port sheets for its lattice pairs and Floquet port; the
  kernel script uses the air region's faces instead.
- Geometry cannot be created, moved or reshaped as text, and no face-level
  boundary or port can be added. Those are reported as needing AEDT.
- `set_variable` does not evaluate expressions or check that the new value
  keeps the geometry valid.
- Only `HfssDriven` setups and linear-count sweeps are written. Eigenmode,
  transient, SBR+ and layout (`PlanarEMCircuit`) designs are read for inventory
  where they share the block names, but are not edited.
- The license check does not test seat availability. The `ansysedt` batch
  flags produced by `build_batch_command` have not been run.
- `parse_touchstone_export` reads Touchstone 1.x S-parameters with one
  reference impedance; Touchstone 2 keyword files are refused.
- Frequencies need an explicit unit; a bare number is refused rather than
  assumed to be Hz.

## Future work

- Native gate: open each created project and each emitted script in AEDT 2025
  R2 under the lease and record open, validation-check and mesh evidence.
- Engine-side repairs for the issues classified as needing AEDT (radiation
  boundary, ports, geometry).
- Material-assignment and primitive-parameter edits with a native readback.
- Migrate existing callers behind compatibility facades, one at a time.

## Needs work

- The Windows installer source allowlist selects the ingestion modules and the filter-pair files used by runtime workers. The full filter-pair workflow remains source-only.
- `diagnose.py` finds the STL guard by its repository path; a packaged layout
  needs that module shipped beside it (the check fails closed if it is absent).
- Quantity parsing here is local. It should move to the shared parser named by
  `docs/architecture/native-quantity-readback.md` when this package gains a
  native readback caller.

## Verification

```powershell
python -m pytest --confcutdir=python/metaclaw_hfss python/metaclaw_hfss -v
python scripts/repo_context.py --check
```

The tests start no AEDT process. Managed-process teardown is exercised with a
Python child process, and the lease with a second Python process.
