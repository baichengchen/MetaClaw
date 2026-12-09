from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


PYTHON_ROOT = Path(__file__).resolve().parents[3]
SIMULATION_ROOT = PYTHON_ROOT / "simulation"


@pytest.mark.parametrize(
    ("import_root", "package_name"),
    (
        (SIMULATION_ROOT, "distillation"),
        (PYTHON_ROOT, "simulation.distillation"),
    ),
)
def test_non_ml_import_surface_does_not_require_or_load_torch(
    import_root: Path,
    package_name: str,
) -> None:
    """Exercise both supported import paths in a pristine, Torch-blocked process."""

    script = textwrap.dedent(
        f"""
        import importlib
        import importlib.abc
        import sys

        # Shared contracts are rooted at python/, including for the flat alias.
        sys.path.insert(0, {str(PYTHON_ROOT)!r})
        sys.path.insert(0, {str(import_root)!r})

        class BlockTorch(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "torch" or fullname.startswith("torch."):
                    raise AssertionError(f"eager PyTorch import attempted: {{fullname}}")
                return None

        sys.meta_path.insert(0, BlockTorch())

        package = importlib.import_module({package_name!r})
        for suffix in ("dataset", "resources", "scheduler", "comsol_runner", "cli_dataset"):
            importlib.import_module(f"{package_name}.{{suffix}}")

        for export in (
            "DistillationDataset",
            "ResourceInventory",
            "ResourcePlanner",
            "DOEGenerator",
            "SimulationScheduler",
        ):
            getattr(package, export)

        loaded = sorted(
            name for name in sys.modules
            if name == "torch" or name.startswith("torch.")
        )
        assert loaded == [], loaded
        """
    )

    completed = subprocess.run(
        [sys.executable, "-I", "-c", script],
        cwd=PYTHON_ROOT.parent,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, (
        f"Torch-free import subprocess failed for {package_name}:\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )


def test_lazy_pipeline_exports_preserve_package_api() -> None:
    if str(SIMULATION_ROOT) not in sys.path:
        sys.path.insert(0, str(SIMULATION_ROOT))

    import distillation
    from distillation.pipeline import DistillationTorchDataset, MeshBatchConfig

    assert distillation.DistillationTorchDataset is DistillationTorchDataset
    assert distillation.MeshBatchConfig is MeshBatchConfig
