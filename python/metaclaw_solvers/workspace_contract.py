"""Import-light resource admission for the preset-independent native workers."""
from __future__ import annotations

import math
from metaclaw_core.antenna_scene import boundary_faces
from .workspace_geometry import lower_scene

DEFAULTS = {'seconds': 600, 'host_memory_bytes': 32*2**30, 'device_memory_bytes': 16*2**30,
            'storage_bytes': 64*2**30, 'time_steps': 500000, 'duration_ns': 20}
CEILINGS = {'seconds': 3600, 'host_memory_bytes': 256*2**30, 'device_memory_bytes': 192*2**30,
            'storage_bytes': 1024*2**30, 'time_steps': 500000, 'duration_ns': 200}


def settings(value=None):
    value = {} if value is None else value
    if not isinstance(value, dict) or set(value)-set(DEFAULTS):
        raise ValueError('Only bounded resource/time settings are accepted; server paths and devices are deployment-owned')
    result = dict(DEFAULTS, **value)
    for key, number in result.items():
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or not 0 < number <= CEILINGS[key]:
            raise ValueError(f'{key} must be positive and no greater than {CEILINGS[key]}')
        if key.endswith('_bytes') or key == 'time_steps':
            if type(number) is not int:
                raise ValueError(f'{key} must be an integer')
    return result


def require_pngf_native_scene(scene):
    """Reject declarations the legacy scalar, all-PML native matrix cannot build."""
    for material in scene['materials']:
        if ('epsilon_r_diagonal' in material or 'mu_r_diagonal' in material or
                material.get('mu_r') != 1):
            raise ValueError('PNGF native workspace requires scalar epsilon_r and mu_r=1')
    if any(kind != 'pml' for kind in boundary_faces(scene).values()):
        raise ValueError('PNGF native workspace requires PML on all six exterior faces')
    if scene.get('excitations'):
        raise ValueError('Legacy PNGF workspace does not implement independent scene.excitations')


def require_legacy_witwin_scene(scene):
    """Admit only the old worker's verified scalar, lossless material/source path."""
    for material in scene['materials']:
        if ('epsilon_r_diagonal' in material or 'mu_r_diagonal' in material or
                material.get('mu_r') != 1):
            raise ValueError('Legacy WiTwin workspace requires scalar epsilon_r and mu_r=1')
        loss = material['loss']
        if (loss['sigma_s_m'] if loss['kind'] == 'conductivity' else loss['tan_delta']) > 0:
            # This older worker cannot request the corrected Yee material/port
            # overlay: settings() admits resource budgets only.
            raise ValueError('Legacy WiTwin workspace cannot bind nonzero conductivity or loss tangent to its native port')
    if scene.get('excitations'):
        raise ValueError('Legacy WiTwin workspace does not qualify independent scene.excitations')


def describe(scene, solver, value=None):
    if solver not in ('pngf', 'witwin_maxwell'):
        raise ValueError('This native worker supports PNGF or WiTwin Maxwell')
    limits = settings(value)
    lowered = lower_scene(scene)
    if solver == 'pngf':
        require_pngf_native_scene(lowered['scene'])
    else:
        require_legacy_witwin_scene(lowered['scene'])
    frequencies = scene['frequencies_hz']
    if len(frequencies) > 121 or frequencies[0] < 1e6 or frequencies[-1] > 100e9:
        raise ValueError('Native workspace workers support 1..121 explicit samples between 1 MHz and 100 GHz')
    n = len(lowered['design_edges']); cells = lowered['grid_cells']
    full_bank_bytes=(n+2)**2*16*len(frequencies)
    full_device_bytes=cells*400+n*n*16*12
    direct=solver=='pngf' and (n>8192 or full_bank_bytes>limits['storage_bytes'] or full_device_bytes>limits['device_memory_bytes'])
    selected=len(lowered['port']['source_edges']) if direct else n
    dense_host=selected*selected*16*6 if solver=='pngf' else 0
    dense_device=selected*selected*16*12 if solver=='pngf' else 0
    dt = .8/(299792458.*math.sqrt(sum(1/min(b-a for a, b in zip(axis, axis[1:]))**2 for axis in lowered['axes_m'])))
    steps = math.ceil(limits['duration_ns']*1e-9/dt)
    multiple = any(m['loss']['kind'] == 'loss_tangent' and m['loss']['tan_delta'] > 0 for m in scene['materials'])
    forwards = len(frequencies) if multiple else 1
    # Admission estimates are conservative working-set estimates, not measured
    # peaks. Sparse cuDSS fill remains subject to native allocation budgets.
    resource = {'grid_cells': cells, 'declared_design_edges': n,'selected_edges':selected if solver=='pngf' else None,
                'protected_conductor_ids':lowered['protected_conductor_ids'],
                'selected_edge_limit':8192, 'native_selected_edge_ceiling':12000,
                'grid_cell_limit':4000000,
                'estimated_host_bytes': cells*600 + dense_host,
                'estimated_device_bytes': cells*400 + dense_device,
                'estimated_storage_bytes': (selected+2)**2*16*len(frequencies) if solver == 'pngf' else cells*32,
                'full_design_bank_bytes':full_bank_bytes if solver=='pngf' else None,
                'preparation_strategy':('candidate_specific_native' if direct else 'reusable_design_bank') if solver=='pngf' else 'native_fdtd',
                'matrix_reuse_scope':('exact scene and candidate' if direct else 'exact scene; candidate masks share the bank') if solver=='pngf' else None,
                'native_forward_evaluations': forwards if solver == 'witwin_maxwell' else len(frequencies),
                'constitutive_law': ('scalar epsilon_r and mu_r=1 with exact conductivity or '
                                     'per-frequency constant loss tangent' if solver == 'pngf'
                                     else 'lossless scalar epsilon_r and mu_r=1'),
                'dt_seconds': dt, 'required_time_steps_per_forward': steps,
                'duration_ns': limits['duration_ns'], 'estimates_are_measurements': False}
    if solver == 'witwin_maxwell' and steps > limits['time_steps']:
        raise ValueError(f'Declared {limits["duration_ns"]:g} ns requires {steps} steps, exceeding the requested {limits["time_steps"]}; horizon was not shortened')
    for field, budget in (('estimated_host_bytes','host_memory_bytes'),('estimated_device_bytes','device_memory_bytes'),('estimated_storage_bytes','storage_bytes')):
        if resource[field] > limits[budget]:
            raise ValueError(f'{field} exceeds the declared {budget}')
    return lowered, limits, resource
