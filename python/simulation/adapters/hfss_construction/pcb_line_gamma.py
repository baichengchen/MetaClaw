"""PCB-only source-bound six-mode Gamma observation, never a coax geometry claim."""
import json
from pathlib import Path
from . import pcb_line_contract as source, pcb_line_canonical as canonical


def export_gamma(hfss, simir, setup_name, destination, *, run_id, project_path):
    from .port_gamma import observe
    plain = canonical.require_ports_only(simir)
    source.require(setup_name == 'pcb_line' and type(run_id) is str and bool(run_id), 'PCB source/run/setup identity required')
    binding = canonical.source_registry(hfss,simir)
    destination = Path(destination)
    acquired = observe(hfss,setup_name,destination)
    output = dict(schema='metaclaw.pcb-line-port-spectrum/1',case=plain['metadata']['pcb_line']['case'],
        source=plain['metadata']['pcb_line'],frequency_hz=acquired['frequency_hz'],modes=acquired['modes'],
        unit_context=acquired['unit_context'],source_binding=binding,native_run_id=run_id,
        project_path=str(Path(project_path).resolve()),physical_qualified=False,
        limitations=['Native2D port eigenspectrum only; no3D scattering, solved fields, DC validity or coupled-model admission',
                     'Actual achieved DeltaZo, independent mode/refinement and physics assessment remain required'])
    with destination.open('x',encoding='utf-8') as stream:
        json.dump(output,stream,indent=2,allow_nan=False)
    return dict(accepted=True,spectrum_path=str(destination),native_files=[str(destination),*acquired['native_files']],
        physical_qualified=False,native_2d_convergence_verified=False)
