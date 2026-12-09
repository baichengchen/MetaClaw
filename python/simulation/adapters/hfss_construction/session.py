"""Reuse a native blank template and Desktop while refreshing per-design caches."""
from __future__ import annotations
import hashlib
from pathlib import Path
import shutil
import time


class TemplateSession:
    """Open independent template copies in a caller-owned, already running Desktop.

    The caller owns executable/license/process verification and initial native
    proof that the template is empty. This class never starts or quits Desktop.
    A fresh public PyAEDT wrapper avoids carrying material/geometry/port caches
    between models. Only the expensive native initialization is reused.
    """

    def __init__(self, desktop, hfss_factory, template, template_sha256, owned_pid, *, version='2024.2'):
        self.desktop = desktop
        self.factory = hfss_factory
        self.template = Path(template).resolve(strict=True)
        self.template_sha256 = template_sha256
        self.owned_pid = owned_pid
        if version not in ('2024.2', '2025.2'):
            raise ValueError('Template session requires an explicit supported version')
        self.version = version
        self._check_identity()

    def _check_identity(self):
        if self.desktop.aedt_process_id != self.owned_pid:
            raise RuntimeError("Reusable Desktop ownership changed")
        if hashlib.sha256(self.template.read_bytes()).hexdigest() != self.template_sha256:
            raise RuntimeError("Reusable native template bytes changed")

    def open_design(self, working_directory, *, solution_type):
        self._check_identity()
        directory = Path(working_directory).resolve(strict=True)
        seed = directory / "seed.aedt"
        if seed.exists():
            raise FileExistsError("A template copy already exists in this model directory")
        started = time.perf_counter()
        shutil.copyfile(self.template, seed)
        if hashlib.sha256(seed.read_bytes()).hexdigest() != self.template_sha256:
            raise RuntimeError("Per-design native template copy differs")
        opened_at = time.perf_counter()
        project = self.desktop.odesktop.OpenProject(str(seed))
        if not project:
            raise RuntimeError("Native template copy did not open")
        opened_seconds = time.perf_counter() - opened_at
        bound_at = time.perf_counter()
        hfss = self.factory(version=self.version, project=project.GetName(), design="Model",
                            solution_type=solution_type, non_graphical=True, new_desktop=False,
                            close_on_exit=False, machine="127.0.0.1", port=self.desktop.port,
                            aedt_process_id=self.owned_pid)
        if hfss.desktop_class.aedt_process_id != self.owned_pid:
            raise RuntimeError("PyAEDT rebound to an unexpected Desktop")
        timing = {"template_sha256": self.template_sha256,
                  "template_open_seconds": opened_seconds,
                  "project_wrapper_seconds": time.perf_counter() - bound_at,
                  "template_copy_open_bind_seconds": time.perf_counter() - started,
                  "native_design_insert_performed": False}
        return hfss, timing
